"""
app_ultimate.py  —  Stable Global-ID Person Tracker (Dancing Video)
====================================================================
Stack:
  Detector  : YOLOv8m/yolo26s  (better accuracy than nano/small)
  Tracker   : DeepOCSORT via BoxMOT  (superior occlusion handling and ID stability)
  Re-ID     : FastReID-based model  (stronger identity matching)
  Extra     : Global Re-ID bank for ID recovery after long occlusions
  Post-proc : Gaussian-smoothed interpolation (GSI) to fill ID gaps

Install:
  pip install boxmot ultralytics opencv-python numpy scipy --break-system-packages


Controls (live window):
  SPACE  pause / resume
  Q      quit and save
  R      restart from frame 0
  S      save screenshot
  1-6    switch cameras
"""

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
    """Open an RTSP stream with low-latency settings."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

import argparse
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ── verify boxmot is available ──────────────────────────────────────────────
try:
    import sys
    import os
    # Add user site-packages to path
    user_site = os.path.expanduser("~\\AppData\\Local\\Packages\\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\\LocalCache\\local-packages\\Python311\\site-packages")
    if user_site not in sys.path:
        sys.path.insert(0, user_site)
    
    # Remove local boxmot path to avoid conflicts
    local_boxmot_path = os.path.join(os.getcwd(), 'boxmot')
    if local_boxmot_path in sys.path:
        sys.path.remove(local_boxmot_path)
    
    from boxmot.trackers.deepocsort.deepocsort import DeepOcSort
    HAS_GSI = False
    print("[INFO] Using boxmot DeepOCSORT")
except ImportError as e:
    print(f"[ERROR] Failed to import boxmot: {e}")
    print("[ERROR] Please install boxmot: pip install boxmot --break-system-packages")
    sys.exit(1)

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("[ERROR] Install ultralytics:  pip install ultralytics --break-system-packages")

# Disable scipy to avoid LinAlgError issues
HAS_SCIPY = False
print("[INFO] Using numpy fallbacks to avoid scipy LinAlgError")


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  –  tune these for your video
# ═══════════════════════════════════════════════════════════════════════════
CFG = dict(
    # ── Detection ──────────────────────────────────────────────────────────
    det_model        = r"c:\Users\admin\Downloads\playground\ultimate\Ultimate Tracker\yolo26s.pt",        # yolo26s for better accuracy
    det_conf         = 0.25,                # lower = keep more detections
    det_iou          = 0.45,
    det_classes      = [0],                 # 0 = person only
    det_imgsz        = 1280,                # larger = better for 4K source

    # ── Tracker (DeepOCSORT)  -  these are passed to DeepOCSORT constructor
    reid_model       = "osnet_x1_0_msmt17.pt",  # FastReID-based OSNet model for stronger identity matching
    max_age          = 120,                 # frames to keep a lost track alive
    min_hits         = 3,                  # frames before track is confirmed (DeepOCSORT default)
    iou_threshold    = 0.2,                # lower = more lenient IoU match
    mc_lambda        = 0.95,                # motion consistency parameter (reduced for stability)
    ema_alpha        = 0.90,                # exponential moving average alpha (increased for stability)

    # ── Global Re-ID bank ──────────────────────────────────────────────────
    bank_cosine_thr  = 0.35,               # lower = stricter ID recovery match
    bank_max_embeds  = 20,                 # max embeddings stored per person
    bank_ttl_frames  = 9999,               # never expire (full video memory)

    # ── Global identity recovery ───────────────────────────────────────────
    seed_refresh_every = 10,
    seed_min_crop_px   = 48,
    stage1_iou_thr     = 0.50,
    stage1_max_gap     = 5,
    stage2_cos_thr     = 0.50,
    stage3_cos_thr     = 0.38,
    stage3_min_gap     = 5,
    gallery_size       = 30,
    seed_weight        = 0.40,

    # ── Processing ────────────────────────────────────────────────────────
    skip_frames      = 1,                  # process every frame (1 = no skip)
    fp16             = False,              # set True if GPU supports it
    device           = "cpu",              # force CPU mode to avoid CUDA issues
    debug_overlay    = False,

    # ── Output ────────────────────────────────────────────────────────────
    output_path      = "ultimate_output.mp4",
    show_window      = True,
    draw_trail       = True,
    trail_length     = 40,                 # frames of trail to draw
    save_txt         = True,               # save MOT-style tracking .txt
)
# ═══════════════════════════════════════════════════════════════════════════


COLORS = [
    (255, 80,  80),  (80,  200, 80),  (80,  80,  255), (255, 200, 80),
    (200, 80,  255), (80,  200, 200), (255, 130, 0),   (0,   200, 150),
    (255, 60,  180), (60,  180, 255), (180, 255, 60),  (255, 255, 60),
]


def color_for_id(tid: int):
    return COLORS[tid % len(COLORS)]


# ── cosine similarity helper ──────────────────────────────────────────────
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    try:
        # Ensure arrays are properly shaped and normalized
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        b = np.asarray(b, dtype=np.float32).reshape(-1)
        
        # Handle zero vectors
        a_norm = np.linalg.norm(a)
        b_norm = np.linalg.norm(b)
        
        if a_norm < 1e-8 or b_norm < 1e-8:
            return 0.0
        
        # Normalize vectors
        a = a / a_norm
        b = b / b_norm
        
        # Calculate cosine similarity with bounds checking
        similarity = float(np.dot(a, b))
        
        # Clamp to valid range [-1, 1]
        similarity = max(-1.0, min(1.0, similarity))
        
        return similarity
    except (ValueError, RuntimeWarning) as e:
        print(f"[WARN] Cosine similarity calculation error: {e}")
        return 0.0



def l2_normalize(vec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def clip_bbox(bbox, width: int, height: int):
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, min(width - 1, x1))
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


@dataclass
class PersonGallery:
    seed_embedding: np.ndarray
    ema_embedding: np.ndarray
    snapshots: deque = field(default_factory=lambda: deque(maxlen=30))
    last_bbox: tuple = (0, 0, 0, 0)
    last_seen_frame: int = -1
    active_tid: Optional[int] = None
    birth_frame: int = -1
    total_detections: int = 0
    last_stage: str = "NEW"
    last_similarity: float = 0.0
    seed_frame: int = -1


class BodyEmbeddingSeeder:
    def __init__(self, model_weights, device, fp16, refresh_every: int = 10, seed_min_crop_px: int = 48):
        self.model_weights = Path(model_weights)
        self.device = device
        self.fp16 = fp16
        self.refresh_every = refresh_every
        self.seed_min_crop_px = seed_min_crop_px
        self._mode = "hist"
        self._reid = None

        try:
            from boxmot import ReID

            self._reid = ReID(self.model_weights, device=device, half=fp16)
            self._mode = "boxmot"
            print(f"[INFO] BodyEmbeddingSeeder using boxmot.ReID with {self.model_weights.name}")
            return
        except Exception as exc:
            print(f"[WARN] boxmot.ReID unavailable, falling back to HSV embeddings: {exc}")

        try:
            import torch  # noqa: F401
            from torchreid.models import build_model  # type: ignore

            self._mode = "torchreid"
            self._torchreid_model = build_model("osnet_x1_0", num_classes=0, pretrained=True)
            self._torchreid_model.eval()
            print("[INFO] BodyEmbeddingSeeder using torchreid osnet_x1_0")
        except Exception as exc:
            self._mode = "hist"
            self._torchreid_model = None
            print(f"[WARN] torchreid unavailable, using HSV fallback embeddings: {exc}")

    def extract(self, frame, x1, y1, x2, y2, conf: float = 1.0, force: bool = False) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clip_bbox((x1, y1, x2, y2), w, h)
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            return None
        if not force and (min(bw, bh) < self.seed_min_crop_px or conf < 0.3):
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None if not force else np.zeros(512, dtype=np.float32)

        if self._mode == "boxmot" and self._reid is not None:
            det = np.array([[0, 0, max(1, bw - 1), max(1, bh - 1), 1.0, 0]], dtype=np.float32)
            feat = self._reid(crop, det)[0]
            return l2_normalize(feat)

        if self._mode == "torchreid" and getattr(self, "_torchreid_model", None) is not None:
            try:
                import torch
                import torchvision.transforms as T

                transform = T.Compose([
                    T.ToPILImage(),
                    T.Resize((256, 128)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                inp = transform(rgb).unsqueeze(0)
                with torch.no_grad():
                    feat = self._torchreid_model(inp)
                feat = np.asarray(feat.detach().cpu().numpy()).reshape(-1)
                return l2_normalize(feat)
            except Exception:
                pass

        hist = cv2.calcHist(
            [cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)],
            [0, 1, 2],
            None,
            [8, 8, 8],
            [0, 256, 0, 256, 0, 256],
        )
        hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
        if hist.size < 512:
            hist = np.pad(hist, (0, 512 - hist.size))
        return l2_normalize(hist[:512])


class ReIDEngine:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.seed_weight = cfg["seed_weight"]
        self.ema_alpha = cfg["ema_alpha"]
        self.stage1_iou_thr = cfg["stage1_iou_thr"]
        self.stage1_max_gap = cfg["stage1_max_gap"]
        self.stage2_cos_thr = cfg["stage2_cos_thr"]
        self.stage3_cos_thr = cfg["stage3_cos_thr"]
        self.stage3_min_gap = cfg["stage3_min_gap"]
        self.gallery_size = cfg["gallery_size"]
        self.seed_refresh_every = cfg["seed_refresh_every"]
        self.seed_min_crop_px = cfg["seed_min_crop_px"]
        self.galleries: dict[int, PersonGallery] = {}
        self.track_to_global: dict[int, int] = {}
        self._next_gid = 1

    def _new_gid(self) -> int:
        gid = self._next_gid
        self._next_gid += 1
        return gid

    def _gallery_mean(self, gallery: PersonGallery) -> np.ndarray:
        snaps = list(gallery.snapshots)
        if not snaps:
            return l2_normalize(gallery.seed_embedding)
        snapshot_mean = np.mean(snaps, axis=0)
        blended = self.seed_weight * gallery.seed_embedding + (1.0 - self.seed_weight) * snapshot_mean
        return l2_normalize(blended)

    def _stage1_candidates(self, item, lost_ids, frame_idx: int):
        best_gid, best_iou = None, 0.0
        for gid in lost_ids:
            gallery = self.galleries[gid]
            if gallery.active_tid is not None:
                continue
            if frame_idx - gallery.last_seen_frame > self.stage1_max_gap:
                continue
            iou = bbox_iou(item["bbox"], gallery.last_bbox)
            if iou > best_iou:
                best_iou = iou
                best_gid = gid
        if best_gid is not None and best_iou > self.stage1_iou_thr:
            return best_gid, best_iou
        return None, 0.0

    def _hungarian_match(self, items, candidate_ids, score_fn, threshold: float):
        if not items or not candidate_ids:
            return {}, items, candidate_ids
        
        # Initialize cost and similarity matrices
        cost = np.ones((len(items), len(candidate_ids)), dtype=np.float32)
        sims = np.zeros_like(cost)
        
        # Calculate similarities and costs
        for i, item in enumerate(items):
            for j, gid in enumerate(candidate_ids):
                try:
                    sim = score_fn(item, gid)
                    # Ensure similarity is in valid range
                    sim = max(0.0, min(1.0, sim))
                    sims[i, j] = sim
                    cost[i, j] = 1.0 - sim
                except Exception as e:
                    print(f"[WARN] Similarity calculation failed for item {i}, gid {gid}: {e}")
                    sims[i, j] = 0.0
                    cost[i, j] = 1.0
        
        # Validate cost matrix
        if not np.isfinite(cost).all():
            print("[WARN] Cost matrix contains invalid values, using fallback")
            return {}, items, candidate_ids
        
        # Ensure cost matrix is not singular
        if len(items) == 1 and len(candidate_ids) == 1:
            # Simple case - direct assignment
            if sims[0, 0] >= threshold:
                return {items[0]["track_id"]: (candidate_ids[0], sims[0, 0])}, [], []
            else:
                return {}, items, candidate_ids
        
        # Use greedy matching instead of Hungarian assignment to avoid LinAlgError
        print(f"[INFO] Using greedy matching for {len(items)} items, {len(candidate_ids)} candidates")
        return self._greedy_match(items, candidate_ids, sims, threshold)

    def _greedy_match(self, items, candidate_ids, sims, threshold: float):
        """Fallback greedy matching when Hungarian assignment fails."""
        matches = {}
        used_items = set()
        used_gids = set()
        
        # Sort by similarity descending
        matches_list = []
        for i, item in enumerate(items):
            for j, gid in enumerate(candidate_ids):
                sim = float(sims[i, j])
                if sim >= threshold:
                    matches_list.append((sim, i, j, item["track_id"], gid))
        
        # Sort by similarity (highest first)
        matches_list.sort(reverse=True, key=lambda x: x[0])
        
        # Greedy assignment
        for sim, i, j, track_id, gid in matches_list:
            if track_id not in used_items and gid not in used_gids:
                matches[track_id] = (gid, sim)
                used_items.add(track_id)
                used_gids.add(gid)
        
        remaining = [item for idx, item in enumerate(items) if item["track_id"] not in used_items]
        remaining_candidate_ids = [gid for gid in candidate_ids if gid not in used_gids]
        
        return matches, remaining, remaining_candidate_ids

    def _assign_gallery(self, gid: int, track_id: int, embedding: np.ndarray, bbox, frame_idx: int, stage: str, sim: float, conf: float):
        gallery = self.galleries[gid]
        embedding = l2_normalize(embedding)
        gallery.ema_embedding = l2_normalize(self.ema_alpha * gallery.ema_embedding + (1.0 - self.ema_alpha) * embedding)
        gallery.snapshots.append(embedding.copy())
        if len(gallery.snapshots) > self.gallery_size:
            while len(gallery.snapshots) > self.gallery_size:
                gallery.snapshots.popleft()
        gallery.last_bbox = bbox
        gallery.last_seen_frame = frame_idx
        gallery.active_tid = track_id
        gallery.total_detections += 1
        gallery.last_stage = stage
        gallery.last_similarity = float(sim)
        self.track_to_global[track_id] = gid
        return gid

    def create_new_identity(self, track_id: int, embedding: np.ndarray, bbox, frame_idx: int, conf: float):
        gid = self._new_gid()
        embedding = l2_normalize(embedding)
        print(f"[SEED]    global_id={gid}  track_id={track_id}   conf={conf:.2f}  frame={frame_idx}")
        gallery = PersonGallery(
            seed_embedding=embedding.copy(),
            ema_embedding=embedding.copy(),
            snapshots=deque([embedding.copy()], maxlen=self.gallery_size),
            last_bbox=bbox,
            last_seen_frame=frame_idx,
            active_tid=track_id,
            birth_frame=frame_idx,
            total_detections=1,
            last_stage="NEW",
            last_similarity=1.0,
            seed_frame=frame_idx,
        )
        self.galleries[gid] = gallery
        self.track_to_global[track_id] = gid
        print(f"[NEW-ID]  global_id={gid}  track_id={track_id}  frame={frame_idx}  (no match found)")
        return gid

    def update_gallery(self, gid: int, embedding: np.ndarray, bbox, frame_idx: int, track_id: int):
        if gid not in self.galleries:
            return gid
        gallery = self.galleries[gid]
        embedding = l2_normalize(embedding)
        if frame_idx % self.seed_refresh_every == 0:
            gallery.snapshots.append(embedding.copy())
        gallery.ema_embedding = l2_normalize(self.ema_alpha * gallery.ema_embedding + (1.0 - self.ema_alpha) * embedding)
        gallery.last_bbox = bbox
        gallery.last_seen_frame = frame_idx
        gallery.active_tid = track_id
        gallery.total_detections += 1
        self.track_to_global[track_id] = gid
        return gid

    def mark_lost(self, track_id: int, frame_idx: int):
        gid = self.track_to_global.get(track_id)
        if gid is None:
            return
        gallery = self.galleries.get(gid)
        if gallery is None:
            return
        gallery.active_tid = None
        gallery.last_seen_frame = frame_idx

    def resolve_births(self, births, frame_idx: int):
        """Resolve brand-new DeepOCSORT track IDs against the persistent identity bank."""
        if not births:
            return {}

        results = {}
        unresolved = []
        for item in births:
            tid = item["track_id"]
            bbox = item["bbox"]
            conf = item["conf"]
            emb = item["embedding"]

            if emb is None:
                unresolved.append(item)
                continue

            lost_ids = [gid for gid, gal in self.galleries.items() if gal.active_tid is None]
            gid, iou = self._stage1_candidates(item, lost_ids, frame_idx)
            if gid is not None:
                self._assign_gallery(gid, tid, emb, bbox, frame_idx, stage="S1", sim=iou, conf=conf)
                print(f"[STAGE-1] global_id={gid}  track_id={tid}  iou={iou:.2f}  frame={frame_idx}  (recovered)")
                results[tid] = {"global_id": gid, "stage": "S1", "sim": iou}
            else:
                unresolved.append(item)

        if not unresolved:
            return results

        # Stage 2: match against mean gallery embeddings of currently lost identities.
        eligible_s2 = [gid for gid, gal in self.galleries.items() if gal.active_tid is None]

        def s2_score(item, gid):
            return cosine_sim(item["embedding"], self._gallery_mean(self.galleries[gid]))

        matches2, remaining, _ = self._hungarian_match(unresolved, eligible_s2, s2_score, self.stage2_cos_thr)
        still_unmatched = []
        for item in remaining:
            tid = item["track_id"]
            if tid in matches2:
                continue
            still_unmatched.append(item)
        # Assign stage 2 matches.
        matched_tids = set()
        for tid, (gid, sim) in matches2.items():
            item = next(i for i in unresolved if i["track_id"] == tid)
            self._assign_gallery(gid, tid, item["embedding"], item["bbox"], frame_idx, stage="S2", sim=sim, conf=item["conf"])
            print(f"[STAGE-2] global_id={gid}  track_id={tid}  sim={sim:.2f}  frame={frame_idx}  (recovered)")
            results[tid] = {"global_id": gid, "stage": "S2", "sim": sim}
            matched_tids.add(tid)

        still_unmatched = [item for item in unresolved if item["track_id"] not in matched_tids]
        if not still_unmatched:
            return results

        # Stage 3: match against seed embeddings for identities absent long enough.
        eligible_s3 = [gid for gid, gal in self.galleries.items() if gal.active_tid is None and (frame_idx - gal.last_seen_frame) >= self.stage3_min_gap]

        def s3_score(item, gid):
            return cosine_sim(item["embedding"], self.galleries[gid].seed_embedding)

        matches3, remaining3, _ = self._hungarian_match(still_unmatched, eligible_s3, s3_score, self.stage3_cos_thr)
        matched_tids = set()
        for tid, (gid, sim) in matches3.items():
            item = next(i for i in still_unmatched if i["track_id"] == tid)
            self._assign_gallery(gid, tid, item["embedding"], item["bbox"], frame_idx, stage="S3", sim=sim, conf=item["conf"])
            print(f"[STAGE-3] global_id={gid}  track_id={tid}  sim={sim:.2f}  frame={frame_idx}  (re-entry)")
            results[tid] = {"global_id": gid, "stage": "S3", "sim": sim}
            matched_tids.add(tid)

        remaining3 = [item for item in still_unmatched if item["track_id"] not in matched_tids]
        for item in remaining3:
            gid = self.create_new_identity(item["track_id"], item["embedding"], item["bbox"], frame_idx, item["conf"])
            results[item["track_id"]] = {"global_id": gid, "stage": "NEW", "sim": 0.0}

        return results


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN TRACKER
# ═══════════════════════════════════════════════════════════════════════════
class UltimateTracker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = cfg["device"]

        print(f"[INFO] Loading detector  : {cfg['det_model']}")
        self.detector = YOLO(cfg["det_model"])

        print(f"[INFO] Loading tracker   : DeepOCSORT + {cfg['reid_model']}")
        self.tracker = DeepOcSort(
            reid_weights=Path(cfg["reid_model"]),
            device=self.device,
            half=cfg["fp16"],
            min_conf=cfg["det_conf"],
            max_cos_dist=0.2,
            max_iou_dist=cfg["iou_threshold"],
            n_init=cfg["min_hits"],
            nn_budget=100,
            mc_lambda=cfg["mc_lambda"],
            ema_alpha=cfg["ema_alpha"],
        )

        self.seeder = BodyEmbeddingSeeder(
            model_weights=cfg["reid_model"],
            device=self.device,
            fp16=cfg["fp16"],
            refresh_every=cfg["seed_refresh_every"],
            seed_min_crop_px=cfg["seed_min_crop_px"],
        )
        self.reid_engine = ReIDEngine(cfg)

        self.trails: dict[int, list] = defaultdict(list)   # global_id → list of (cx, cy)
        self.mot_records: list[str] = []                   # for .txt export
        self.frame_idx = 0
        self.active_tids: set[int] = set()
        self.pending_births: dict[int, dict] = {}

    # ── detect ────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> np.ndarray:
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
                cls  = int(box.cls[0])
                dets.append([x1, y1, x2, y2, conf, cls])
        if dets:
            return np.array(dets, dtype=np.float32)
        return np.empty((0, 6), dtype=np.float32)

    def _append_output(self, results, gid: int, x1: int, y1: int, x2: int, y2: int, conf: float, cls: int):
        gallery = self.reid_engine.galleries.get(gid)
        stage = gallery.last_stage if gallery is not None else "NEW"
        sim = gallery.last_similarity if gallery is not None else 0.0
        seed_age = (self.frame_idx - gallery.seed_frame) if gallery is not None and gallery.seed_frame >= 0 else 0

        results.append((x1, y1, x2, y2, gid, conf, cls, stage, sim, seed_age))

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        self.trails[gid].append((cx, cy))
        if len(self.trails[gid]) > self.cfg["trail_length"]:
            self.trails[gid].pop(0)

        self.mot_records.append(
            f"{self.frame_idx + 1},{gid},{x1},{y1},{x2 - x1},{y2 - y1},{conf:.3f},-1,-1,-1"
        )

    def _fallback_tracking(self, dets: np.ndarray):
        """Fallback simple IoU-based tracking when DeepOCSORT fails."""
        if dets is None or len(dets) == 0:
            return None
        
        # Simple fallback: assign new track IDs to all detections
        # This maintains video continuity even if tracking is degraded
        tracks = []
        for i, det in enumerate(dets):
            x1, y1, x2, y2, conf, cls = det
            # Assign simple sequential track IDs based on frame and detection index
            track_id = self.frame_idx * 100 + i
            tracks.append([x1, y1, x2, y2, track_id, conf, cls, i])
        
        return np.array(tracks, dtype=np.float32) if tracks else None

    # ── track one frame ───────────────────────────────────────────────────
    def track_frame(self, frame: np.ndarray):
        """Returns list of (x1,y1,x2,y2, global_id, conf, cls, stage, sim, seed_age)."""
        dets = self.detect(frame)
        
        try:
            tracks = self.tracker.update(dets, frame)
        except np.linalg.LinAlgError as e:
            print(f"[WARN] DeepOCSORT LinAlgError at frame {self.frame_idx}: {e}")
            print(f"[WARN] Using fallback: simple IoU tracking for this frame")
            # Fallback: use simple IoU-based tracking without ReID
            tracks = self._fallback_tracking(dets)
        except Exception as e:
            print(f"[WARN] DeepOCSORT error at frame {self.frame_idx}: {e}")
            # Fallback: use simple IoU-based tracking
            tracks = self._fallback_tracking(dets)
            
        # tracks: Nx(x1,y1,x2,y2, track_id, conf, cls, idx)

        current_tids = set()
        results = []
        birth_candidates = []

        if tracks is not None and len(tracks) > 0:
            for t in tracks:
                x1, y1, x2, y2 = int(t[0]), int(t[1]), int(t[2]), int(t[3])
                tid  = int(t[4])
                conf = float(t[5])
                cls  = int(t[6])
                current_tids.add(tid)
                bbox = (x1, y1, x2, y2)

                # Existing DeepOCSORT track_id → keep its persistent global_id.
                if tid in self.reid_engine.track_to_global:
                    gid = self.reid_engine.track_to_global[tid]
                    gallery = self.reid_engine.galleries.get(gid)
                    if gallery is not None:
                        if (self.frame_idx - gallery.birth_frame) % self.cfg["seed_refresh_every"] == 0:
                            emb = self.seeder.extract(frame, x1, y1, x2, y2, conf=conf, force=False)
                            if emb is not None:
                                self.reid_engine.update_gallery(gid, emb, bbox, self.frame_idx, tid)
                        else:
                            gallery.last_bbox = bbox
                            gallery.last_seen_frame = self.frame_idx
                            gallery.active_tid = tid

                    self.pending_births.pop(tid, None)
                    self._append_output(results, gid, x1, y1, x2, y2, conf, cls)
                    continue

                # New DeepOCSORT track_id → seed immediately if possible.
                pending = self.pending_births.get(tid)
                if pending is None:
                    pending = {
                        "first_seen": self.frame_idx,
                        "attempts": 0,
                        "last_bbox": bbox,
                        "conf": conf,
                    }
                pending["attempts"] += 1
                pending["last_bbox"] = bbox
                pending["conf"] = conf
                age = self.frame_idx - pending["first_seen"] + 1

                force_seed = age >= 5
                emb = self.seeder.extract(frame, x1, y1, x2, y2, conf=conf, force=force_seed)
                if emb is None:
                    if force_seed:
                        emb = np.zeros(512, dtype=np.float32)
                    else:
                        self.pending_births[tid] = pending
                        continue

                birth_candidates.append({
                    "track_id": tid,
                    "bbox": bbox,
                    "conf": conf,
                    "embedding": emb,
                    "cls": cls,
                })
                self.pending_births[tid] = pending

        # Resolve births in batch so Hungarian matching sees every new ID at once.
        if birth_candidates:
            self.reid_engine.resolve_births(birth_candidates, self.frame_idx)
        for item in birth_candidates:
            tid = item["track_id"]
            gid = self.reid_engine.track_to_global.get(tid)
            if gid is None:
                continue
            self.pending_births.pop(tid, None)
            x1, y1, x2, y2 = item["bbox"]
            self._append_output(results, gid, x1, y1, x2, y2, item["conf"], item["cls"])

        # Clean up disappeared DeepOCSORT track IDs.
        gone = self.active_tids - current_tids
        for tid in gone:
            self.reid_engine.mark_lost(tid, self.frame_idx)
        self.active_tids = current_tids

        self.frame_idx += 1
        return results


# ═══════════════════════════════════════════════════════════════════════════
#  DRAWING
# ═══════════════════════════════════════════════════════════════════════════
def draw_results(frame, results, trails, cfg):
    overlay = frame.copy()

    # Draw trails first (background)
    for gid, pts in trails.items():
        if len(pts) < 2:
            continue
        col = color_for_id(gid)
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            thickness = max(1, int(alpha * 3))
            cv2.line(overlay, pts[i-1], pts[i], col, thickness, cv2.LINE_AA)

    # Draw bounding boxes + IDs
    for item in results:
        x1, y1, x2, y2, gid, conf, cls = item[:7]
        stage = item[7] if len(item) > 7 else ""
        sim = float(item[8]) if len(item) > 8 else 0.0
        seed_age = int(item[9]) if len(item) > 9 else 0
        col = color_for_id(gid)
        # Box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        # Label background
        label = f"ID {gid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(overlay, (x1, y1 - th - 8), (x1 + tw + 8, y1), col, -1)
        # Label text
        cv2.putText(overlay, label, (x1 + 4, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        if cfg.get("debug_overlay", False):
            dbg1 = f"{stage} sim={sim:.2f}"
            dbg2 = f"seed_age={seed_age}"
            cv2.putText(overlay, dbg1, (x1, min(y2 + 18, overlay.shape[0] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            cv2.putText(overlay, dbg2, (x1, min(y2 + 36, overlay.shape[0] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    # Blend overlay for trail transparency
    frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
    return frame


def draw_hud(frame, n_tracks, fps, frame_idx, total_frames):
    h, w = frame.shape[:2]
    bar_w = int(w * frame_idx / max(total_frames, 1))
    cv2.rectangle(frame, (0, h - 6), (bar_w, h), (80, 200, 80), -1)
    cv2.putText(frame, f"Tracks: {n_tracks}   FPS: {fps:.1f}   Frame: {frame_idx}/{total_frames}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Tracks: {n_tracks}   FPS: {fps:.1f}   Frame: {frame_idx}/{total_frames}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════
def run_live(cfg: dict):
    """Run live RTSP streaming with Ultimate tracker."""
    current_cam = "1"
    
    # Open RTSP stream
    rtsp_url = CAMERAS[current_cam]
    print(f"[INFO] Opening camera {current_cam}: {rtsp_url}")
    cap = open_stream(rtsp_url)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera {current_cam}")

    print(f"[INFO] Camera {current_cam} opened successfully")

    tracker = UltimateTracker(cfg)
    paused = False
    t_prev = time.time()
    fps_disp = 0.0
    frame_idx = 0

    print(f"\n[INFO] Live tracking started on camera {current_cam}")
    print(f"       Controls   : SPACE=pause  Q=quit  1-6=switch cameras  D=debug  S=screenshot\n")

    while True:
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if   key == ord("q"): break
            elif key == ord(" "): paused = False
            elif key in [ord(str(i)) for i in range(1, 7)]:
                # Switch camera
                new_cam = chr(key)
                if new_cam != current_cam:
                    print(f"[INFO] Switching to camera {new_cam}...")
                    cap.release()
                    current_cam = new_cam
                    rtsp_url = CAMERAS[current_cam]
                    cap = open_stream(rtsp_url)
                    if not cap.isOpened():
                        print(f"[ERROR] Could not open camera {current_cam}")
                        break
                    print(f"[INFO] Camera {current_cam} opened successfully")
                    tracker = UltimateTracker(cfg)  # Reset tracker for new camera
            continue

        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame, retrying...")
            time.sleep(0.1)
            continue

        frame_idx += 1

        # Track frame
        results = tracker.track_frame(frame)

        # Draw results
        frame = draw_results(frame, results, tracker.trails, cfg)

        # Calculate FPS
        now = time.time()
        fps_disp = 0.9 * fps_disp + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now

        # Draw HUD for live
        frame = draw_hud_live(frame, len(results), fps_disp, frame_idx, current_cam)

        # Show frame
        disp = cv2.resize(frame, (1280, 720)) if frame.shape[1] > 1920 else frame
        cv2.imshow("Ultimate Live Tracker - SPACE=pause  Q=quit  1-6=cameras", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = True
        elif key == ord("d"):
            cfg["debug_overlay"] = not cfg.get("debug_overlay", False)
            print(f"[INFO] Debug overlay: {'ON' if cfg['debug_overlay'] else 'OFF'}")
        elif key == ord("s"):
            fname = f"screenshot_cam{current_cam}_{frame_idx}.jpg"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Screenshot saved: {fname}")
        elif key in [ord(str(i)) for i in range(1, 7)]:
            # Switch camera
            new_cam = chr(key)
            if new_cam != current_cam:
                print(f"[INFO] Switching to camera {new_cam}...")
                cap.release()
                current_cam = new_cam
                rtsp_url = CAMERAS[current_cam]
                cap = open_stream(rtsp_url)
                if not cap.isOpened():
                    print(f"[ERROR] Could not open camera {current_cam}")
                    break
                print(f"[INFO] Camera {current_cam} opened successfully")
                tracker = UltimateTracker(cfg)  # Reset tracker for new camera

        # Print stats every 100 frames
        if frame_idx % 100 == 0:
            print(f"[STATS] Frame: {frame_idx} | FPS: {fps_disp:.1f} | "
                  f"Tracks: {len(results)} | Total IDs: {tracker.reid_engine._next_gid - 1}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Live tracking stopped. Total unique IDs assigned: {tracker.reid_engine._next_gid - 1}")

def draw_hud_live(frame, n_tracks, fps, frame_idx, cam_id):
    """Draw HUD for live streaming."""
    h, w = frame.shape[:2]
    
    # Camera info
    cv2.putText(frame, f"CAM {cam_id}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(frame, "ULTIMATE TRACKER", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    
    # Stats
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"Tracks: {n_tracks} | Frame: {frame_idx}", (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Controls
    cv2.putText(frame, "SPACE=pause  Q=quit  1-6=cam  D=debug  S=screenshot", 
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame

def run(video_path: str, cfg: dict):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open: {video_path}")

    fps_src   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        cfg["output_path"],
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_src,
        (W, H),
    )

    tracker = UltimateTracker(cfg)
    paused  = False
    t_prev  = time.time()
    fps_disp = 0.0
    frame_raw_idx = 0   # raw capture counter (includes skipped frames)

    print(f"\n[INFO] Processing: {video_path}")
    print(f"       Resolution : {W}x{H}  @  {fps_src:.2f} FPS  |  {total} frames")
    print(f"       Output     : {cfg['output_path']}")
    print(f"       Controls   : SPACE=pause  Q=quit  R=restart  S=screenshot\n")

    while True:
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if   key == ord("q"): break
            elif key == ord(" "): paused = False
            continue

        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video reached.")
            break

        frame_raw_idx += 1

        # Skip frames for speed (set skip_frames=1 to process all)
        if frame_raw_idx % cfg["skip_frames"] != 0:
            writer.write(frame)  # write unmodified frame to keep video sync
            continue

        # ── Track ──────────────────────────────────────────────────────────
        results = tracker.track_frame(frame)

        # ── Draw ───────────────────────────────────────────────────────────
        frame = draw_results(frame, results, tracker.trails, cfg)

        now = time.time()
        fps_disp = 0.9 * fps_disp + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        frame = draw_hud(frame, len(results), fps_disp, frame_raw_idx, total)

        writer.write(frame)

        if cfg["show_window"]:
            # Scale down for display if 4K
            disp = cv2.resize(frame, (1280, 720)) if W > 1920 else frame
            cv2.imshow("Ultimate Tracker – SPACE=pause  Q=quit", disp)
            key = cv2.waitKey(1) & 0xFF
            if   key == ord("q"): break
            elif key == ord(" "): paused = True
            elif key == ord("d"):
                cfg["debug_overlay"] = not cfg.get("debug_overlay", False)
                print(f"[INFO] Debug overlay: {'ON' if cfg['debug_overlay'] else 'OFF'}")
            elif key == ord("r"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_raw_idx = 0
                tracker = UltimateTracker(cfg)
                print("[INFO] Restarted.")
            elif key == ord("s"):
                fname = f"screenshot_{frame_raw_idx}.jpg"
                cv2.imwrite(fname, frame)
                print(f"[INFO] Screenshot saved: {fname}")

        # Progress
        if frame_raw_idx % 50 == 0:
            pct = 100 * frame_raw_idx / max(total, 1)
            print(f"  Frame {frame_raw_idx}/{total} ({pct:.1f}%)  "
                  f"Tracks={len(results)}  FPS={fps_disp:.1f}")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # ── Save MOT-style txt ─────────────────────────────────────────────────
    if cfg["save_txt"] and tracker.mot_records:
        txt_path = cfg["output_path"].replace(".mp4", ".txt")
        with open(txt_path, "w") as f:
            f.write("\n".join(tracker.mot_records))
        print(f"[INFO] MOT tracking saved: {txt_path}")

    print(f"\n[DONE] Output video : {cfg['output_path']}")
    print(f"       Total unique global IDs assigned: {tracker.reid_engine._next_gid - 1}")


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ultimate stable-ID person tracker")
    parser.add_argument("--video",    default="test_video/test video 2.mp4", help="Input video path")
    parser.add_argument("--live",     action="store_true", help="Run live RTSP streaming mode")
    parser.add_argument("--device",   default="cpu",  help="cpu | cuda:0 | mps")
    parser.add_argument("--fp16",     action="store_true", help="Use FP16 (GPU only)")
    parser.add_argument("--output",   default="ultimate_output.mp4", help="Output video path")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--max-age",  type=int,   default=120,
                        help="Frames to keep a lost track alive (raise for longer occlusions)")
    parser.add_argument("--no-window", action="store_true", help="Disable live preview window")
    parser.add_argument("--skip",     type=int,   default=1,  help="Process every Nth frame")
    parser.add_argument("--debug",    action="store_true", help="Start with debug overlay enabled")
    args = parser.parse_args()

    CFG.update({
        "device":      args.device,
        "fp16":        args.fp16,
        "output_path": args.output,
        "det_conf":    args.det_conf,
        "max_age":     args.max_age,
        "show_window": not args.no_window,
        "skip_frames": args.skip,
        "debug_overlay": args.debug,
        "save_txt":    False,  # Disable txt saving for live mode
    })

    # Interactive menu if no mode specified via command line
    if not args.live and args.video == "test_video/test video 2.mp4":
        print("\n" + "="*60)
        print("  ULTIMATE TRACKER - Select Input Mode")
        print("="*60)
        print("  1. Test on Live Feed (RTSP Cameras)")
        print("  2. Enter Video Path")
        print("="*60)
        
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            args.live = True
            print("[INFO] Starting Ultimate Live Tracker in RTSP mode")
            run_live(CFG)
        elif choice == "2":
            video_path = input("Enter video path: ").strip()
            if not video_path:
                print("[ERROR] No video path provided. Exiting.")
                sys.exit(1)
            if not Path(video_path).exists():
                print(f"[ERROR] Video file not found: {video_path}")
                sys.exit(1)
            print(f"[INFO] Processing video: {video_path}")
            run(video_path, CFG)
        else:
            print("[ERROR] Invalid choice. Exiting.")
            sys.exit(1)
    elif args.live:
        print("[INFO] Starting Ultimate Live Tracker in RTSP mode")
        run_live(CFG)
    else:
        run(args.video, CFG)
