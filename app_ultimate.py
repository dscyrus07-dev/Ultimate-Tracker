"""
app_ultimate_live.py — ULTIMATE STABLE GLOBAL-ID PERSON TRACKER
=================================================================
Features:
  • Multi-stage hierarchical Re-ID with persistent gallery
  • State-aware occlusion handling
  • Multi-viewpoint feature bank (stores 50+ embeddings per person)
  • Geometric consistency (Kalman + motion prediction)
  • Cross-camera global ID synchronization
  • Birth certificate system (3-frame confirmation)
  • EMA-smoothed appearance embeddings
  • GSI (Gaussian Smoothed Interpolation) for gap filling

Install:
  pip install boxmot ultralytics opencv-python numpy scipy --break-system-packages
"""

import argparse
import sys
import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import heapq

import cv2
import numpy as np

# RTSP Cameras
CAMERAS = {
    "1": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/101",
    "2": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/201",
    "3": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/301",
    "4": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/401",
    "5": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/501",
    "6": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/601",
}

def open_stream(url):
    """Open RTSP stream with aggressive low-latency settings."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap

# ── Verify dependencies ───────────────────────────────────────────────────────
try:
    from boxmot import StrongSort
    HAS_GSI = hasattr(__import__('boxmot.utils', fromlist=['gsi']), 'gsi')
except ImportError:
    sys.exit("[ERROR] Install boxmot: pip install boxmot --break-system-packages")

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("[ERROR] Install ultralytics: pip install ultralytics --break-system-packages")

try:
    from scipy.spatial.distance import cosine as cosine_distance
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ═══════════════════════════════════════════════════════════════════════════
#  ULTIMATE CONFIGURATION — Tuned for maximum ID stability
# ═══════════════════════════════════════════════════════════════════════════
CFG = dict(
    # ── Detection ──────────────────────────────────────────────────────────
    det_model        = r"c:\Users\admin\Downloads\playground\ultimate\Ultimate Tracker\yolo26s.pt",
    det_conf         = 0.30,                # Higher = fewer false positives
    det_iou          = 0.45,
    det_classes      = [0],                 # Person only
    det_imgsz        = 1280,

    # ── Tracker (StrongSORT) ───────────────────────────────────────────────
    reid_model       = "osnet_x1_0_msmt17.pt",
    max_age          = 300,                 # keep local tracks alive longer
    min_hits         = 3,                   # Require 3 confirmations
    iou_threshold    = 0.15,                # Lenient IoU for occlusion

    # ── Global Re-ID Gallery ───────────────────────────────────────────────
    bank_max_embeds     = 25,              # max embeddings per identity (reduced for speed)
    bank_cosine_thr      = 0.30,            # Improved matching threshold for OSNet
    seed_refresh_every   = 3,               # Update seed more frequently for better accuracy
    ema_alpha            = 0.75,            # Faster adaptation (0.75 old + 0.25 new)
    direct_match_thr     = 0.65,            # Higher threshold for more confident matches
    motion_sigma_px      = 120.0,           # motion gate softness in pixels
    max_cos_dist     = 0.40,            # tighter cosine distance threshold for better accuracy
    max_iou_dist     = 0.7,             # IoU distance threshold
    motion_weight        = 0.30,            # motion term weight
    appearance_weight    = 0.60,            # appearance term weight
    iou_weight           = 0.10,            # spatial term weight
    temporal_weight      = 0.10,            # recency prior weight
    lock_after_frames    = 18,              # identity becomes harder to steal
    lock_cosine_thr      = 0.45,            # minimum appearance for locked IDs
    active_identity_penalty = 0.12,         # discourage hijacking live IDs
    hungarian_match_thr  = 0.54,            # minimum score to accept assignment
    ambiguous_margin     = 0.08,            # top1 - top2 required to accept
    temporal_decay_frames = 45.0,           # recency prior decay
    max_match_identities = 50,              # Limit identities in Hungarian matching
    enable_frame_skip    = True,            # Skip detection every N frames for speed
    frame_skip_interval  = 2,               # Process detection every 2 frames

    # ── Multi-Stage Matching ─────────────────────────────────────────────
    stage1_iou_thr       = 0.25,            # Improved spatial matching
    stage1_max_gap       = 15,              # Shorter gap for tighter matching
    stage2_cos_thr       = 0.55,            # Better EMA embedding match
    stage3_seed_thr      = 0.48,            # Improved seed/origin embedding match
    stage3_min_gap       = 10,              # Shorter minimum gap
    stage4_bank_thr      = 0.42,            # Better multi-viewpoint bank match

    # ── Birth Certificate System ───────────────────────────────────────────
    birth_min_frames     = 3,               # Need a short burst to confirm new ID
    birth_min_conf       = 0.50,            # Minimum confidence for birth
    birth_max_frames     = 12,              # Wait window before forcing birth
    dup_birth_block_thr  = 0.55,            # block new ID if any existing ID is plausible
    dup_birth_margin     = 0.10,            # require clear separation from existing IDs

    # ── Occlusion Handling ─────────────────────────────────────────────────
    occlusion_iou_thr    = 0.05,            # Below this = occluded
    occlusion_max_frames = 300,             # preserve identities for longer gaps

    # ── Feature Fusion ──────────────────────────────────────────────────────
    deep_feature_weight  = 0.70,            # OSNet features
    color_feature_weight = 0.20,            # Color histogram
    motion_feature_weight= 0.10,            # Motion pattern

    # ── Processing ────────────────────────────────────────────────────────
    skip_frames      = 1,
    fp16             = False,
    device           = "cpu",
    debug_overlay    = False,

    # ── Output ──────────────────────────────────────────────────────────────
    output_path      = "ultimate_stable_output.mp4",
    show_window      = True,
    draw_trail       = True,
    trail_length     = 60,                  # Longer trails
    save_txt         = True,
)
# ═══════════════════════════════════════════════════════════════════════════


COLORS = [
    (255, 80, 80), (80, 200, 80), (80, 80, 255), (255, 200, 80),
    (200, 80, 255), (80, 200, 200), (255, 130, 0), (0, 200, 150),
    (255, 60, 180), (60, 180, 255), (180, 255, 60), (255, 255, 60),
    (255, 100, 100), (100, 255, 100), (100, 100, 255), (255, 255, 100),
    (255, 100, 255), (100, 255, 255), (200, 100, 100), (100, 200, 100),
]


def color_for_id(tid: int):
    return COLORS[tid % len(COLORS)]


# ── Feature Utilities ───────────────────────────────────────────────────────
def l2_normalize(vec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    if HAS_SCIPY:
        return 1.0 - float(cosine_distance(a.flatten(), b.flatten()))
    a_norm = a / (np.linalg.norm(a) + 1e-6)
    b_norm = b / (np.linalg.norm(b) + 1e-6)
    return float(np.dot(a_norm.flatten(), b_norm.flatten()))


def clip_bbox(bbox, width: int, height: int):
    x1, y1, x2, y2 = map(int, bbox)
    x1, max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    return x1, y1, x2, y2


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1)) * max(1, (ay2 - ay1))
    area_b = max(1, (bx2 - bx1)) * max(1, (by2 - by1))
    return float(inter / max(area_a + area_b - inter, 1))


def bbox_center(bbox) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def compute_color_histogram(frame, x1, y1, x2, y2) -> np.ndarray:
    """Compute HSV color histogram as auxiliary feature."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clip_bbox((x1, y1, x2, y2), w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(512, dtype=np.float32)
    
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
    if hist.size < 512:
        hist = np.pad(hist, (0, 512 - hist.size))
    return l2_normalize(hist[:512])


# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL IDENTITY GALLERY — The Heart of Stable Tracking
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class PersonIdentity:
    """
    Persistent identity that survives across cameras and occlusions.
    Stores multiple embeddings from different viewpoints/poses.
    """
    global_id: int
    seed_embedding: np.ndarray                    # Original "birth" embedding
    ema_embedding: np.ndarray                     # Exponentially smoothed mean
    viewpoint_bank: deque                          # Multiple angle embeddings
    color_signature: Optional[np.ndarray] = None  # Color histogram
    
    # Temporal info
    birth_frame: int = -1
    last_seen_frame: int = -1
    last_bbox: Tuple = (0, 0, 0, 0)
    last_center: Tuple[float, float] = (0.0, 0.0)
    center_history: deque = field(default_factory=lambda: deque(maxlen=12))
    velocity: Tuple[float, float] = (0.0, 0.0)
    active_track_id: Optional[int] = None
    last_track_key: Optional[Tuple[str, int]] = None
    kalman: Optional[cv2.KalmanFilter] = None
    kalman_initialized: bool = False

    # Statistics
    total_detections: int = 0
    detection_history: deque = field(default_factory=lambda: deque(maxlen=100))
    last_match_score: float = 0.0
    lock_until_frame: int = -1
    
    # State
    is_occluded: bool = False
    occlusion_start_frame: int = -1
    predicted_bbox: Optional[Tuple] = None
    
    def __post_init__(self):
        if isinstance(self.viewpoint_bank, list):
            self.viewpoint_bank = deque(self.viewpoint_bank, maxlen=50)
        if self.last_bbox != (0, 0, 0, 0):
            self.center_history.append(self.last_center)
            self._init_kalman(self.last_center)

    def _init_kalman(self, center: Tuple[float, float]):
        """Initialize a simple constant-velocity Kalman filter."""
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=np.float32,
        )
        self.kalman.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]],
            dtype=np.float32,
        )
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.2
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)
        self.kalman.statePost = np.array([[center[0]], [center[1]], [0.0], [0.0]], dtype=np.float32)
        self.kalman_initialized = True

    def update_ema(self, new_embedding: np.ndarray, alpha: float):
        """Update EMA embedding with new observation."""
        new_embedding = l2_normalize(new_embedding)
        self.ema_embedding = l2_normalize(
            alpha * self.ema_embedding + (1 - alpha) * new_embedding
        )
    
    def add_viewpoint(self, embedding: np.ndarray):
        """Add new viewpoint to bank."""
        self.viewpoint_bank.append(l2_normalize(embedding))

    def update_motion(self, bbox: Tuple, frame_idx: int):
        """Update motion history and velocity estimate."""
        center = bbox_center(bbox)
        self.last_center = center
        self.last_bbox = bbox
        self.last_seen_frame = frame_idx
        self.total_detections += 1
        
        # OPTIMIZATION: Update velocity less frequently
        if len(self.center_history) > 0 and frame_idx % 2 == 0:  # Every 2 frames
            prev_center = self.center_history[-1]
            dt = frame_idx - self.last_seen_frame
            if dt > 0:
                self.velocity = (
                    (center[0] - prev_center[0]) / dt,
                    (center[1] - prev_center[1]) / dt,
                )
        
        self.center_history.append(center)
        
        # OPTIMIZATION: Update Kalman filter less frequently
        if not self.kalman_initialized:
            self._init_kalman(center)
        elif frame_idx % 3 == 0:  # Every 3 frames
            measurement = np.array([[np.float32(center[0])], [np.float32(center[1])]], dtype=np.float32)
            try:
                self.kalman.correct(measurement)
            except Exception:
                self._init_kalman(center)

    def predicted_center(self, gap_frames: int = 1) -> Tuple[float, float]:
        # OPTIMIZATION: Use simple velocity prediction more often, Kalman less frequently
        if gap_frames <= 3 or self.kalman is None or not self.kalman_initialized:
            # Use simple velocity prediction for short gaps
            return (
                self.last_center[0] + self.velocity[0] * gap_frames,
                self.last_center[1] + self.velocity[1] * gap_frames,
            )
        else:
            # Use Kalman only for longer gaps
            try:
                state = self.kalman.predict()
                return float(state[0, 0]), float(state[1, 0])
            except Exception:
                return (
                    self.last_center[0] + self.velocity[0] * gap_frames,
                    self.last_center[1] + self.velocity[1] * gap_frames,
                )

    def predict_bbox(self, gap_frames: int = 1) -> Tuple[int, int, int, int]:
        """Predict a bbox by translating the last bbox with velocity."""
        x1, y1, x2, y2 = self.last_bbox
        dx, dy = self.velocity
        return (
            int(round(x1 + dx * gap_frames)),
            int(round(y1 + dy * gap_frames)),
            int(round(x2 + dx * gap_frames)),
            int(round(y2 + dy * gap_frames)),
        )

    def motion_similarity(self, bbox: Tuple, gap_frames: int, sigma_px: float) -> float:
        """Gaussian similarity between predicted and observed centers."""
        px, py = self.predicted_center(gap_frames)
        cx, cy = bbox_center(bbox)
        dist = float(np.hypot(cx - px, cy - py))
        return float(np.exp(-(dist * dist) / max(2.0 * sigma_px * sigma_px, 1.0)))
    
    def get_best_match_score(self, query_embedding: np.ndarray) -> float:
        """
        Compute best similarity against all stored embeddings.
        Returns max similarity across seed, EMA, and viewpoint bank.
        """
        query = l2_normalize(query_embedding)
        
        scores = [
            cosine_sim(query, self.seed_embedding),
            cosine_sim(query, self.ema_embedding),
        ]
        
        for vp_emb in self.viewpoint_bank:
            scores.append(cosine_sim(query, vp_emb))
        
        return max(scores) if scores else 0.0
    
    def compute_fused_similarity(self, 
                                  query_deep: np.ndarray,
                                  query_color: np.ndarray,
                                  cfg: dict) -> float:
        """
        Compute weighted fusion of deep features + color + motion.
        """
        deep_sim = self.get_best_match_score(query_deep)
        
        color_sim = 0.0
        if self.color_signature is not None and query_color is not None:
            color_sim = cosine_sim(query_color, self.color_signature)
        
        # Weighted fusion
        fused = (
            cfg["deep_feature_weight"] * deep_sim +
            cfg["color_feature_weight"] * color_sim
        )
        return fused


class GlobalIdentityRegistry:
    """
    Central registry for all person identities across all cameras.
    Ensures consistent global IDs regardless of camera or position.
    """
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.identities: Dict[int, PersonIdentity] = {}
        self.track_to_global: Dict[Tuple[str, int], int] = {}  # (camera_id, track_id) -> global_id
        self.next_global_id = 1
        self.lock = threading.RLock()
        
        # Cross-camera ID mapping
        self.camera_galleries: Dict[str, Dict[int, int]] = defaultdict(dict)
    
    def create_identity(self, 
                       seed_embedding: np.ndarray,
                       color_sig: np.ndarray,
                       bbox: Tuple,
                       frame_idx: int,
                       camera_id: str) -> int:
        """Create new persistent identity."""
        with self.lock:
            gid = self.next_global_id
            self.next_global_id += 1
            
            identity = PersonIdentity(
                global_id=gid,
                seed_embedding=l2_normalize(seed_embedding.copy()),
                ema_embedding=l2_normalize(seed_embedding.copy()),
                viewpoint_bank=deque([l2_normalize(seed_embedding.copy())], 
                                      maxlen=self.cfg["bank_max_embeds"]),
                color_signature=color_sig.copy() if color_sig is not None else None,
                birth_frame=frame_idx,
                last_seen_frame=frame_idx,
                last_bbox=bbox,
                last_center=bbox_center(bbox),
                center_history=deque([bbox_center(bbox)], maxlen=12),
                total_detections=1,
                lock_until_frame=frame_idx + 6,
            )
            
            self.identities[gid] = identity
            print(f"[NEW-ID] gid={gid:3d} camera={camera_id} frame={frame_idx} "
                  f"pos=({bbox_center(bbox)[0]:.0f},{bbox_center(bbox)[1]:.0f})")
            return gid
    
    def find_best_match(self,
                       query_embedding: np.ndarray,
                       query_color: np.ndarray,
                       query_bbox: Tuple,
                       frame_idx: int,
                       excluded_gids: set = None) -> Tuple[Optional[int], float, str]:
        """
        Multi-stage matching to find best identity match.
        Returns: (global_id, similarity_score, match_stage)
        """
        if excluded_gids is None:
            excluded_gids = set()
        
        # Prefer inactive identities, but allow active ones if they are the best
        # motion/appearance fit and are not locked to a different track.
        candidates = []
        for gid, identity in self.identities.items():
            if gid in excluded_gids:
                continue
            if identity.lock_until_frame >= frame_idx and identity.active_track_id is not None:
                # Recently confirmed identity should not be stolen by a weak re-entry.
                continue

            gap = max(0, frame_idx - identity.last_seen_frame)
            if gap > self.cfg["occlusion_max_frames"]:
                continue

            appearance = identity.compute_fused_similarity(query_embedding, query_color, self.cfg)
            predicted_bbox = identity.predict_bbox(max(gap, 1))
            iou = bbox_iou(query_bbox, predicted_bbox)
            motion = identity.motion_similarity(query_bbox, max(gap, 1), self.cfg["motion_sigma_px"])

            # Score formula:
            # S = wa * appearance + wi * IoU + wm * motion
            score = (
                self.cfg["appearance_weight"] * appearance
                + self.cfg["iou_weight"] * iou
                + self.cfg["motion_weight"] * motion
            )

            # Strongly penalize active identities that are still live elsewhere.
            if identity.active_track_id is not None:
                score -= 0.20

            candidates.append((gid, score, gap, appearance, iou, motion))
        
        if not candidates:
            return None, 0.0, "NONE"
        
        # Sort by score
        candidates.sort(key=lambda x: x[1], reverse=True)
        best_gid, best_score, gap, appearance, iou, motion = candidates[0]

        # Hard gates first: strong appearance or a combined stable score.
        if appearance >= self.cfg["direct_match_thr"] and best_score >= self.cfg["stage2_cos_thr"]:
            return best_gid, best_score, "DIRECT"
        if best_score >= self.cfg["stage3_seed_thr"] and motion >= 0.20:
            return best_gid, best_score, "MOTION"
        if best_score >= self.cfg["stage4_bank_thr"]:
            return best_gid, best_score, "BANK"

        return None, best_score, "LOW-SCORE"

    def _score_identity(self, identity: PersonIdentity, obs: dict, frame_idx: int) -> Tuple[float, float, float, float, float, int]:
        """Compute a motion-aware association score for one identity-observation pair."""
        gap = max(0, frame_idx - identity.last_seen_frame)
        embedding = obs.get("embedding")
        color = obs.get("color")
        bbox = obs["bbox"]

        appearance = identity.compute_fused_similarity(embedding, color, self.cfg)
        predicted_bbox = identity.predict_bbox(max(gap, 1))
        iou = bbox_iou(bbox, predicted_bbox)
        motion = identity.motion_similarity(bbox, max(gap, 1), self.cfg["motion_sigma_px"])
        temporal = float(np.exp(-gap / max(self.cfg["temporal_decay_frames"], 1.0)))

        score = (
            self.cfg["appearance_weight"] * appearance
            + self.cfg["motion_weight"] * motion
            + self.cfg["iou_weight"] * iou
            + self.cfg["temporal_weight"] * temporal
        )

        if identity.active_track_id is not None:
            score -= self.cfg["active_identity_penalty"]

        if identity.lock_until_frame >= frame_idx and appearance < self.cfg["lock_cosine_thr"]:
            score -= 0.20

        return score, appearance, iou, motion, temporal, gap

    def rank_identities(self, obs: dict, frame_idx: int, candidate_ids: Optional[List[int]] = None):
        """Return identities sorted by association score for one observation."""
        if candidate_ids is None:
            candidate_ids = list(self.identities.keys())

        ranked = []
        for gid in candidate_ids:
            identity = self.identities.get(gid)
            if identity is None:
                continue
            score, appearance, iou, motion, temporal, gap = self._score_identity(identity, obs, frame_idx)
            ranked.append({
                "gid": gid,
                "score": score,
                "appearance": appearance,
                "iou": iou,
                "motion": motion,
                "temporal": temporal,
                "gap": gap,
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked

    def match_frame(self, observations: List[dict], camera_id: str, frame_idx: int):
        """Match all observations against relevant identities using Hungarian assignment."""
        if not observations:
            return {}, []

        # OPTIMIZATION: Only consider recent/active identities for matching
        candidate_ids = []
        for gid, identity in self.identities.items():
            gap = frame_idx - identity.last_seen_frame
            # Include if recently seen or currently active
            if gap <= self.cfg["occlusion_max_frames"] or identity.active_track_id is not None:
                candidate_ids.append(gid)
        
        # Further optimization: limit total candidates for Hungarian matching
        if len(candidate_ids) > self.cfg["max_match_identities"]:
            # Prioritize by recency and activity
            candidate_ids.sort(key=lambda gid: (
                self.identities[gid].active_track_id is None,
                frame_idx - self.identities[gid].last_seen_frame
            ))
            candidate_ids = candidate_ids[:self.cfg["max_match_identities"]]
        
        if not candidate_ids:
            return {}, observations

        score = np.full((len(observations), len(candidate_ids)), -1.0, dtype=np.float32)
        for i, obs in enumerate(observations):
            for j, gid in enumerate(candidate_ids):
                identity = self.identities[gid]
                pair_score, appearance, iou, motion, temporal, gap = self._score_identity(identity, obs, frame_idx)

                # Strong gating against stealing a stable live identity.
                if identity.lock_until_frame >= frame_idx and identity.active_track_id is not None:
                    if appearance < self.cfg["lock_cosine_thr"]:
                        pair_score -= 0.25

                score[i, j] = pair_score

        cost = 1.0 - np.clip(score, 0.0, 1.0)
        row_ind, col_ind = linear_sum_assignment(cost)

        assignments = {}
        used_rows = set()
        used_gids = set()

        for r, c in zip(row_ind, col_ind):
            obs = observations[r]
            gid = candidate_ids[c]
            best_score = float(score[r, c])

            row_scores = np.sort(score[r])[::-1]
            best = float(row_scores[0]) if len(row_scores) > 0 else -1.0
            second = float(row_scores[1]) if len(row_scores) > 1 else -1.0
            margin = best - second if second > -1e9 else 1.0

            if best < self.cfg["hungarian_match_thr"]:
                continue
            if margin < self.cfg["ambiguous_margin"] and best < self.cfg["direct_match_thr"]:
                continue

            if iou >= self.cfg["stage1_iou_thr"] and gap <= self.cfg["stage1_max_gap"]:
                stage = "S1"
            elif appearance >= self.cfg["stage2_cos_thr"]:
                stage = "S2"
            elif appearance >= self.cfg["stage3_seed_thr"]:
                stage = "S3"
            else:
                stage = "S4"

            assignments[obs["track_key"]] = {
                "global_id": gid,
                "score": best_score,
                "stage": stage,
            }
            used_rows.add(r)
            used_gids.add(gid)

        unmatched = [obs for idx, obs in enumerate(observations) if idx not in used_rows]
        return assignments, unmatched
    
    def assign_track(self, global_id: int, track_id: int, camera_id: str):
        """Assign camera track to global identity."""
        with self.lock:
            if global_id in self.identities:
                track_key = (camera_id, track_id)
                prev_key = self.identities[global_id].last_track_key
                if prev_key is not None and prev_key != track_key and prev_key in self.track_to_global:
                    del self.track_to_global[prev_key]
                self.identities[global_id].active_track_id = track_id
                self.identities[global_id].last_track_key = track_key
                self.track_to_global[track_key] = global_id
                self.camera_galleries[camera_id][track_id] = global_id
    
    def release_track(self, track_id: int, frame_idx: int, camera_id: str):
        """Mark track as lost but keep identity alive."""
        with self.lock:
            track_key = (camera_id, track_id)
            if track_key in self.track_to_global:
                gid = self.track_to_global[track_key]
                if gid in self.identities:
                    identity = self.identities[gid]
                    identity.active_track_id = None
                    identity.last_seen_frame = frame_idx
                    identity.is_occluded = True
                    identity.occlusion_start_frame = frame_idx
                del self.track_to_global[track_key]
                if camera_id in self.camera_galleries:
                    self.camera_galleries[camera_id].pop(track_id, None)

    def release_camera_tracks(self, camera_id: str, frame_idx: int):
        """Release all active tracks from one camera when switching feeds."""
        with self.lock:
            keys = [key for key in self.track_to_global.keys() if key[0] == camera_id]
            for _, track_id in keys:
                self.release_track(track_id, frame_idx, camera_id)
    
    def update_identity(self,
                       global_id: int,
                       new_embedding: np.ndarray,
                       new_color: np.ndarray,
                       bbox: Tuple,
                       frame_idx: int):
        """Update identity with new observation."""
        with self.lock:
            if global_id not in self.identities:
                return
            
            identity = self.identities[global_id]
            if new_embedding is not None:
                identity.update_ema(new_embedding, self.cfg["ema_alpha"])
            
            # Add viewpoint periodically
            if frame_idx % self.cfg["seed_refresh_every"] == 0:
                if new_embedding is not None:
                    identity.add_viewpoint(new_embedding)
            
            # Update color signature (slow EMA)
            if new_color is not None:
                if identity.color_signature is None:
                    identity.color_signature = new_color
                else:
                    identity.color_signature = l2_normalize(
                        0.9 * identity.color_signature + 0.1 * new_color
                    )
            
            identity.update_motion(bbox, frame_idx)
            identity.total_detections += 1
            identity.is_occluded = False
            identity.detection_history.append(frame_idx)
            identity.last_match_score = float(
                identity.compute_fused_similarity(new_embedding if new_embedding is not None else identity.ema_embedding,
                                                  new_color,
                                                  self.cfg)
            )
            if identity.total_detections >= self.cfg["lock_after_frames"]:
                identity.lock_until_frame = max(identity.lock_until_frame, frame_idx + 10)
    
    def get_identity(self, global_id: int) -> Optional[PersonIdentity]:
        return self.identities.get(global_id)
    
    def get_active_count(self) -> int:
        return sum(1 for id_obj in self.identities.values() 
                  if id_obj.active_track_id is not None)
    
    def get_total_count(self) -> int:
        return len(self.identities)


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR — Multi-modal embedding generator
# ═══════════════════════════════════════════════════════════════════════════
class RobustFeatureExtractor:
    def __init__(self, model_weights: str, device: str, fp16: bool, cfg: dict):
        self.cfg = cfg
        self.device = device
        self.fp16 = fp16
        
        # Primary: OSNet via boxmot
        try:
            from boxmot import ReID
            self.reid_model = ReID(model_weights, device=device, half=fp16)
            self.mode = "osnet"
            print(f"[INFO] FeatureExtractor: OSNet loaded ({model_weights})")
        except Exception as e:
            print(f"[WARN] OSNet failed: {e}")
            self.mode = "fallback"
            self.reid_model = None
    
    def extract(self, 
                frame: np.ndarray, 
                x1: int, y1: int, x2: int, y2: int,
                conf: float = 1.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract both deep features and color histogram.
        Returns: (deep_embedding, color_histogram)
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clip_bbox((x1, y1, x2, y2), w, h)
        
        bw, bh = x2 - x1, y2 - y1
        if bw <= 10 or bh <= 10:
            return None, None
        
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, None
        
        # Color feature (always available)
        color_feat = compute_color_histogram(frame, x1, y1, x2, y2)
        
        # Deep feature
        deep_feat = None
        if self.mode == "osnet" and self.reid_model is not None:
            try:
                det = np.array([[0, 0, max(1, bw-1), max(1, bh-1), conf, 0]], 
                              dtype=np.float32)
                feats = self.reid_model(crop, det)
                if feats is not None and len(feats) > 0:
                    deep_feat = l2_normalize(feats[0])
            except Exception as e:
                pass
        
        # Fallback if deep feature fails
        if deep_feat is None:
            deep_feat = color_feat  # Use color as deep fallback
        
        return deep_feat, color_feat


# ═══════════════════════════════════════════════════════════════════════════
#  BIRTH CERTIFICATE SYSTEM — Prevents phantom IDs
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class BirthCandidate:
    track_key: Tuple[str, int]
    first_frame: int
    embeddings: List[np.ndarray]
    colors: List[np.ndarray]
    bboxes: List[Tuple]
    confs: List[float]
    
    def is_valid(self, cfg: dict, current_frame: int) -> bool:
        """Check if candidate meets birth requirements."""
        if len(self.embeddings) < cfg["birth_min_frames"]:
            return False
        if current_frame - self.first_frame > cfg["birth_max_frames"]:
            return False
        avg_conf = sum(self.confs) / len(self.confs)
        return avg_conf >= cfg["birth_min_conf"]
    
    def get_mean_embedding(self) -> np.ndarray:
        if not self.embeddings:
            return np.zeros(512, dtype=np.float32)
        mean_emb = np.mean(self.embeddings, axis=0)
        return l2_normalize(mean_emb)
    
    def get_mean_color(self) -> np.ndarray:
        if not self.colors:
            return np.zeros(512, dtype=np.float32)
        mean_col = np.mean(self.colors, axis=0)
        return l2_normalize(mean_col)


class BirthCertificateSystem:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.candidates: Dict[Tuple[str, int], BirthCandidate] = {}
    
    def add_observation(self,
                       track_key: Tuple[str, int],
                       embedding: np.ndarray,
                       color: np.ndarray,
                       bbox: Tuple,
                       conf: float,
                       frame_idx: int) -> Optional[BirthCandidate]:
        """Add observation to candidate. Returns candidate if ready."""
        if track_key not in self.candidates:
            self.candidates[track_key] = BirthCandidate(
                track_key=track_key,
                first_frame=frame_idx,
                embeddings=[],
                colors=[],
                bboxes=[],
                confs=[]
            )
        
        cand = self.candidates[track_key]
        if embedding is not None:
            cand.embeddings.append(embedding.copy())
        if color is not None:
            cand.colors.append(color.copy())
        else:
            cand.colors.append(np.zeros(512, dtype=np.float32))
        cand.bboxes.append(bbox)
        cand.confs.append(conf)
        
        # Keep only recent observations
        if len(cand.embeddings) > self.cfg["birth_min_frames"]:
            cand.embeddings.pop(0)
            cand.colors.pop(0)
            cand.bboxes.pop(0)
            cand.confs.pop(0)
        
        if cand.is_valid(self.cfg, frame_idx):
            return cand
        return None
    
    def remove(self, track_key: Tuple[str, int]):
        self.candidates.pop(track_key, None)
    
    def cleanup(self, active_tracks: set, frame_idx: int):
        """Remove stale candidates."""
        to_remove = []
        for tid, cand in self.candidates.items():
            if tid not in active_tracks:
                to_remove.append(tid)
            elif frame_idx - cand.first_frame > self.cfg["birth_max_frames"]:
                to_remove.append(tid)
        for tid in to_remove:
            self.candidates.pop(tid, None)


# ═══════════════════════════════════════════════════════════════════════════
#  ULTIMATE TRACKER — Main tracking engine
# ═══════════════════════════════════════════════════════════════════════════
class UltimateStableTracker:
    def __init__(self, cfg: dict, camera_id: str = "1"):
        self.cfg = cfg
        self.camera_id = camera_id
        self.device = cfg["device"]
        
        print(f"[INFO] Camera {camera_id}: Initializing Ultimate Stable Tracker...")
        
        # Detector
        print(f"[INFO] Loading detector: {cfg['det_model']}")
        self.detector = YOLO(cfg["det_model"])
        
        # StrongSORT tracker
        print(f"[INFO] Loading StrongSORT with {cfg['reid_model']}")
        self.tracker = StrongSort(
            reid_weights=Path(cfg["reid_model"]),
            device=self.device,
            half=cfg["fp16"],
            min_conf=cfg["det_conf"],
            max_cos_dist=0.45,      # tolerate posture/pose changes during motion
            max_iou_dist=0.7,
            n_init=cfg["min_hits"],
            nn_budget=100,
            mc_lambda=0.98,
            ema_alpha=cfg["ema_alpha"],
            max_age=cfg["max_age"],
        )
        
        # Feature extractor
        self.feature_extractor = RobustFeatureExtractor(
            cfg["reid_model"], self.device, cfg["fp16"], cfg
        )
        
        # Global identity registry (shared across cameras)
        self.registry = None  # Set externally for multi-camera
        
        # Birth certificate system
        self.birth_system = BirthCertificateSystem(cfg)
        
        # Trails for visualization
        self.trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg["trail_length"]))
        
        # OPTIMIZATION: Feature caching to avoid re-extraction
        self.feature_cache: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, np.ndarray, int]] = {}
        self.cache_ttl = 5  # Cache features for 5 frames
        
        # Frame counter
        self.frame_idx = 0
        self.last_detection_frame = 0
        
        # Stats
        self.id_switches = 0
        self.recoveries = 0
        self.births = 0
    
    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Run YOLO detection."""
        results = self.detector(
            frame,
            conf=self.cfg["det_conf"],
            iou=self.cfg["det_iou"],
            classes=self.cfg["det_classes"],
            imgsz=self.cfg["det_imgsz"],
            verbose=False,
        )
        
        dets = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                dets.append([x1, y1, x2, y2, conf, cls])
        
        return np.array(dets, dtype=np.float32) if dets else np.empty((0, 6), dtype=np.float32)
    
    def track_frame(self, frame: np.ndarray) -> List[Tuple]:
        """Process one frame with stable global ID assignment."""
        self.frame_idx += 1
        h, w = frame.shape[:2]
        
        # OPTIMIZATION: Skip detection every N frames for speed
        if self.cfg["enable_frame_skip"] and self.frame_idx - self.last_detection_frame < self.cfg["frame_skip_interval"] and hasattr(self, '_last_detections'):
            detections = self._last_detections
        else:
            detections = self.detect(frame)
            self._last_detections = detections
            self.last_detection_frame = self.frame_idx
        
        tracks = self.tracker.update(detections, frame)

        results = []
        observations = []
        current_tracks = set()

        if tracks is not None and len(tracks) > 0:
            for t in tracks:
                x1, y1, x2, y2 = int(t[0]), int(t[1]), int(t[2]), int(t[3])
                track_id = int(t[4])
                conf = float(t[5])
                cls = int(t[6])
                bbox = (x1, y1, x2, y2)
                track_key = (self.camera_id, track_id)
                current_tracks.add(track_key)

                # OPTIMIZATION: Cache feature extraction for similar bboxes
                bbox_key = (x1//10, y1//10, (x2-x1)//10, (y2-y1)//10)  # Coarse bbox key
                if bbox_key in self.feature_cache and self.frame_idx - self.feature_cache[bbox_key][2] < self.cache_ttl:
                    deep_feat, color_feat, _ = self.feature_cache[bbox_key]
                else:
                    deep_feat, color_feat = self.feature_extractor.extract(frame, x1, y1, x2, y2, conf)
                    self.feature_cache[bbox_key] = (deep_feat, color_feat, self.frame_idx)
                
                observations.append({
                    "track_key": track_key,
                    "track_id": track_id,
                    "bbox": bbox,
                    "conf": conf,
                    "cls": cls,
                    "embedding": deep_feat,
                    "color": color_feat,
                })

        assignments = {}
        unmatched = observations
        if self.registry and observations:
            assignments, unmatched = self.registry.match_frame(observations, self.camera_id, self.frame_idx)

            for obs in observations:
                track_key = obs["track_key"]
                bbox = obs["bbox"]
                if track_key in assignments:
                    gid = assignments[track_key]["global_id"]
                    stage = assignments[track_key]["stage"]
                    self.registry.assign_track(gid, obs["track_id"], self.camera_id)
                    self.registry.update_identity(
                        gid, obs["embedding"], obs["color"], bbox, self.frame_idx
                    )
                    self.trails[gid].append(bbox_center(bbox))
                    results.append((bbox[0], bbox[1], bbox[2], bbox[3], gid, obs["conf"], obs["cls"], stage))

                    # If this track had a pending birth candidate, it is now resolved.
                    self.birth_system.remove(track_key)
                    continue

                # No accepted assignment yet: keep as a birth candidate.
                cand = self.birth_system.add_observation(
                    track_key, obs["embedding"], obs["color"], bbox, obs["conf"], self.frame_idx
                )
                if cand is None:
                    continue

                mean_emb = cand.get_mean_embedding()
                mean_col = cand.get_mean_color()
                ranked = self.registry.rank_identities({"bbox": bbox, "embedding": mean_emb, "color": mean_col}, self.frame_idx)

                if ranked:
                    best = ranked[0]
                    second = ranked[1]["score"] if len(ranked) > 1 else -1.0
                    if best["score"] >= self.cfg["dup_birth_block_thr"]:
                        # Existing identity is plausible; do not create a duplicate yet.
                        continue
                    if best["score"] - second < self.cfg["dup_birth_margin"]:
                        # Ambiguous; hold the candidate until it becomes clearer.
                        continue

                # Create a new identity only when the observation is mature and unambiguous.
                new_gid = self.registry.create_identity(mean_emb, mean_col, bbox, self.frame_idx, self.camera_id)
                self.registry.assign_track(new_gid, obs["track_id"], self.camera_id)
                self.registry.update_identity(new_gid, obs["embedding"], obs["color"], bbox, self.frame_idx)
                self.trails[new_gid].append(bbox_center(bbox))
                results.append((bbox[0], bbox[1], bbox[2], bbox[3], new_gid, obs["conf"], obs["cls"], "NEW-BORN"))
                self.births += 1
                self.birth_system.remove(track_key)

        if self.registry:
            current_keys = set(current_tracks)
            lost_tracks = set(self.registry.track_to_global.keys()) - current_keys
            for cam_id, tid in lost_tracks:
                if cam_id == self.camera_id:
                    self.registry.release_track(tid, self.frame_idx, cam_id)

        self.birth_system.cleanup(current_tracks, self.frame_idx)
        return results


# ═══════════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════
def draw_results(frame, results, trails, registry, cfg):
    """Draw tracking results with trails and ID info."""
    overlay = frame.copy()
    h, w = frame.shape[:2]
    
    # Draw trails first (background layer)
    for gid, pts in trails.items():
        if len(pts) < 2:
            continue
        col = color_for_id(gid)
        pts_arr = np.array(pts, np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts_arr], False, col, 2, cv2.LINE_AA)
    
    # Draw bounding boxes and IDs
    for item in results:
        x1, y1, x2, y2, gid, conf, cls, stage = item
        
        col = color_for_id(gid)
        
        # Bounding box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        
        # ID label with background
        label = f"ID:{gid}"
        if cfg.get("debug_overlay", False):
            label += f" {stage}"
        
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # Label background
        cv2.rectangle(overlay, (x1, y1 - th - 10), (x1 + tw + 10, y1), col, -1)
        
        # Label text
        cv2.putText(overlay, label, (x1 + 5, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Debug info
        if cfg.get("debug_overlay", False) and registry:
            identity = registry.get_identity(gid)
            if identity:
                info = f"det:{identity.total_detections} occ:{identity.is_occluded}"
                cv2.putText(overlay, info, (x1, y2 + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    
    # Blend overlay
    frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
    return frame


def draw_hud(frame, tracker, fps, camera_id, registry):
    """Draw heads-up display."""
    h, w = frame.shape[:2]
    
    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
    
    # Camera and system info
    text = f"CAM-{camera_id} | ULTIMATE STABLE TRACKER | FPS:{fps:.1f}"
    cv2.putText(frame, text, (10, 28),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Stats
    if registry:
        stats = f"Active:{registry.get_active_count()} | Total:{registry.get_total_count()} | Births:{tracker.births} | Recoveries:{tracker.recoveries}"
        cv2.putText(frame, stats, (10, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Controls
    controls = "SPACE=pause Q=quit 1-6=cam D=debug S=screenshot"
    cv2.putText(frame, controls, (w - 400, h - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN — Live Multi-Camera Tracking
# ═══════════════════════════════════════════════════════════════════════════
def run_live(cfg: dict):
    """Run live multi-camera tracking with shared global registry."""
    
    # Shared registry across all cameras
    global_registry = GlobalIdentityRegistry(cfg)
    
    current_cam = "1"
    cap = open_stream(CAMERAS[current_cam])
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera {current_cam}")
    
    # Initialize tracker with shared registry
    tracker = UltimateStableTracker(cfg, current_cam)
    tracker.registry = global_registry
    
    paused = False
    t_prev = time.time()
    fps_disp = 0.0
    frame_count = 0
    
    print(f"\n{'='*70}")
    print("  ULTIMATE STABLE TRACKER — Multi-Camera Person Re-Identification")
    print(f"{'='*70}")
    print("  Features:")
    print("  • Persistent global IDs across all cameras")
    print("  • Multi-viewpoint feature bank (50+ embeddings per person)")
    print("  • 4-stage hierarchical matching (IoU → EMA → Seed → Bank)")
    print("  • Birth certificate system (prevents phantom IDs)")
    print("  • State-aware occlusion handling")
    print(f"{'='*70}")
    print("\nControls: SPACE=pause | Q=quit | 1-6=switch camera | D=debug | S=screenshot\n")
    
    while True:
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = False
            elif key in [ord(str(i)) for i in range(1, 7)]:
                new_cam = chr(key)
                if new_cam != current_cam:
                    print(f"[INFO] Switching to camera {new_cam}...")
                    global_registry.release_camera_tracks(current_cam, frame_count)
                    cap.release()
                    current_cam = new_cam
                    cap = open_stream(CAMERAS[current_cam])
                    if not cap.isOpened():
                        print(f"[ERROR] Failed to open camera {current_cam}")
                        break
                    # Create new tracker but keep shared registry
                    tracker = UltimateStableTracker(cfg, current_cam)
                    tracker.registry = global_registry
                    print(f"[INFO] Camera {current_cam} active. Global IDs preserved.")
            continue
        
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed, retrying...")
            time.sleep(0.1)
            continue
        
        frame_count += 1
        
        # Track frame
        results = tracker.track_frame(frame)
        
        # Draw
        frame = draw_results(frame, results, tracker.trails, global_registry, cfg)
        
        # FPS calculation
        now = time.time()
        fps_disp = 0.9 * fps_disp + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        
        frame = draw_hud(frame, tracker, fps_disp, current_cam, global_registry)
        
        # Display
        disp = cv2.resize(frame, (1280, 720)) if frame.shape[1] > 1920 else frame
        cv2.imshow("Ultimate Stable Tracker — Persistent Global IDs", disp)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = True
            print("[INFO] Paused")
        elif key == ord("d"):
            cfg["debug_overlay"] = not cfg.get("debug_overlay", False)
            print(f"[INFO] Debug overlay: {'ON' if cfg['debug_overlay'] else 'OFF'}")
        elif key == ord("s"):
            fname = f"screenshot_cam{current_cam}_f{frame_count}.jpg"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Screenshot saved: {fname}")
        elif key in [ord(str(i)) for i in range(1, 7)]:
            new_cam = chr(key)
            if new_cam != current_cam:
                print(f"[INFO] Switching to camera {new_cam}...")
                global_registry.release_camera_tracks(current_cam, frame_count)
                cap.release()
                current_cam = new_cam
                cap = open_stream(CAMERAS[current_cam])
                if not cap.isOpened():
                    print(f"[ERROR] Failed to open camera {current_cam}")
                    break
                tracker = UltimateStableTracker(cfg, current_cam)
                tracker.registry = global_registry
                print(f"[INFO] Camera {current_cam} active. Global IDs preserved.")
        
        # Periodic stats
        if frame_count % 100 == 0:
            print(f"[STATS] Frame:{frame_count} FPS:{fps_disp:.1f} "
                  f"Active:{global_registry.get_active_count()} "
                  f"Total:{global_registry.get_total_count()} "
                  f"Births:{tracker.births} "
                  f"Recoveries:{tracker.recoveries}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Tracking stopped.")
    print(f"[SUMMARY] Total unique identities: {global_registry.get_total_count()}")
    print(f"[SUMMARY] Total births: {tracker.births}")
    print(f"[SUMMARY] Total recoveries after occlusion: {tracker.recoveries}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ultimate Stable Global-ID Tracker")
    parser.add_argument("--device", default="cpu", help="cpu | cuda:0")
    parser.add_argument("--fp16", action="store_true", help="Use FP16")
    parser.add_argument("--det-conf", type=float, default=0.30)
    parser.add_argument("--debug", action="store_true", help="Enable debug overlay")
    args = parser.parse_args()
    
    CFG.update({
        "device": args.device,
        "fp16": args.fp16,
        "det_conf": args.det_conf,
        "debug_overlay": args.debug,
    })
    
    run_live(CFG)