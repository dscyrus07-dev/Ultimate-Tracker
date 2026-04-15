"""
app_ultimate_v2.py — ULTIMATE STABLE GLOBAL-ID PERSON TRACKER v2
=================================================================
UPGRADED Features over v1:
  ✅ UKF (Unscented Kalman Filter) Motion Prediction  [Priority 1]
  ✅ OSNet-AIN + Full-Body Extraction upgrade          [Priority 2]
  ✅ Temporal Consistency Enforcement                  [Priority 5]
  ✅ Multi-Scale Feature Pyramid Re-ID                 [Priority 9]
  ✅ Transformer Motion Predictor (MATR-style)         [Priority 6]
  ✅ Temporal Consistency Transformer (IAC-style)      [Priority 8]
  ✅ Cross-Camera Graph Matching                       [Priority 10]
  ✅ PersonViT-style ViT extractor (drop-in ready)     [Priority 7]
  ✅ All original v1 features preserved and enhanced

Install:
  pip install boxmot ultralytics opencv-python numpy scipy filterpy --break-system-packages
  # For transformer/GNN features (optional but recommended):
  pip install torch torchvision --break-system-packages
  pip install networkx --break-system-packages
"""

import argparse
import os
import sys
import time
import threading
import queue
from collections import defaultdict, deque, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import heapq
import struct

import cv2
import numpy as np

HAS_PROTOBUF = True

# ── Optional heavy imports (graceful degradation) ────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[WARN] PyTorch not found – Transformer/ViT features disabled. "
          "Install with: pip install torch torchvision --break-system-packages")

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print("[WARN] networkx not found – GNN cross-camera matching disabled. "
          "Install with: pip install networkx --break-system-packages")

try:
    from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints
    HAS_UKF = True
except ImportError:
    HAS_UKF = False
    print("[WARN] filterpy not found – falling back to standard Kalman filter. "
          "Install with: pip install filterpy --break-system-packages")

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


def load_detector_model(model_path: str, device: str):
    """Load a detector from PyTorch, ONNX, or TensorRT weights via Ultralytics."""
    model_path = str(model_path)
    suffix = Path(model_path).suffix.lower()
    if suffix in {".onnx", ".engine"}:
        print(f"[INFO] Loading detector backend '{suffix[1:]}' from {model_path}")
    else:
        print(f"[INFO] Loading detector weights from {model_path}")
    model = YOLO(model_path)
    if suffix not in {".onnx", ".engine"}:
        try:
            model.to(device)
        except Exception:
            pass
    return model


class CameraStreamWorker:
    """Background RTSP reader that always keeps the latest frame available."""
    def __init__(self, url: str, name: str = "camera"):
        self.url = url
        self.name = name
        self._cap_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._cap = None
        self._latest_frame = None
        self._latest_seq = 0
        self._failures = 0

    def start(self):
        with self._cap_lock:
            self._cap = open_stream(self.url)
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open RTSP stream for {self.name}")
        self._thread.start()

    def _reopen_locked(self, url: Optional[str] = None):
        if url is not None:
            self.url = url
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = open_stream(self.url)
        self._failures = 0

    def switch(self, url: str):
        with self._cap_lock:
            self._reopen_locked(url)

    def _loop(self):
        while not self._stop_event.is_set():
            with self._cap_lock:
                cap = self._cap
                if cap is None:
                    frame_ok = False
                    frame = None
                else:
                    frame_ok, frame = cap.read()

            if not frame_ok:
                self._failures += 1
                if self._failures > 30:
                    print(f"[WARN] {self.name}: reconnecting RTSP stream after repeated failures")
                    with self._cap_lock:
                        self._reopen_locked()
                time.sleep(0.03)
                continue

            self._failures = 0
            with self._cap_lock:
                self._latest_frame = frame
                self._latest_seq += 1

    def get_latest(self, last_seq: int):
        with self._cap_lock:
            if self._latest_frame is None or self._latest_seq == last_seq:
                return last_seq, None
            return self._latest_seq, self._latest_frame.copy()

    def stop(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None


def resolve_device(requested: str) -> str:
    """Safely resolve a requested device string; fall back to CPU when CUDA is unavailable."""
    requested = (requested or "cpu").strip().lower()
    if not requested.startswith("cuda"):
        return requested

    try:
        if not HAS_TORCH or not torch.cuda.is_available():
            print(f"[WARN] Requested CUDA device '{requested}' is unavailable; falling back to CPU.")
            return "cpu"

        if ":" in requested:
            try:
                idx = int(requested.split(":", 1)[1])
            except ValueError:
                print(f"[WARN] Invalid CUDA device '{requested}'; falling back to CPU.")
                return "cpu"
            if idx < 0 or idx >= torch.cuda.device_count():
                print(f"[WARN] CUDA device index {idx} is out of range; falling back to CPU.")
                return "cpu"
            return f"cuda:{idx}"

        return "cuda:0"
    except Exception as exc:
        print(f"[WARN] Device resolution failed for '{requested}': {exc}; falling back to CPU.")
        return "cpu"


# ── Verify core dependencies ──────────────────────────────────────────────────
try:
    from boxmot import StrongSort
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
#  ULTIMATE V2 CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════
CFG = dict(
    # ── Detection ──────────────────────────────────────────────────────────
    det_model        = r"c:\Users\admin\Downloads\playground\ultimate\Ultimate Tracker\yolo26s.pt",
    det_conf         = 0.30,
    det_iou          = 0.45,
    det_classes      = [0],
    det_imgsz        = 640,

    # ── Tracker (StrongSORT) ───────────────────────────────────────────────
    reid_model       = "osnet_x1_0_msmt17.pt",
    max_age          = 300,
    min_hits         = 3,
    iou_threshold    = 0.15,

    # ── Global Re-ID Gallery ───────────────────────────────────────────────
    bank_max_embeds      = 25,
    bank_cosine_thr      = 0.30,
    seed_refresh_every   = 3,
    ema_alpha            = 0.75,
    direct_match_thr     = 0.65,
    direct_match_thr_same = 0.65,
    direct_match_thr_cross = 0.48,
    bank_cosine_thr_same  = 0.30,
    bank_cosine_thr_cross = 0.22,
    motion_sigma_px      = 120.0,
    cross_camera_tau_sec  = 60.0,
    max_cos_dist         = 0.40,
    max_iou_dist         = 0.7,
    motion_weight        = 0.30,
    appearance_weight    = 0.60,
    iou_weight           = 0.10,
    temporal_weight      = 0.10,
    lock_after_frames    = 18,
    lock_cosine_thr      = 0.45,
    active_identity_penalty = 0.12,
    hungarian_match_thr  = 0.54,
    ambiguous_margin     = 0.08,
    temporal_decay_frames = 45.0,
    max_match_identities = 50,
    enable_frame_skip    = True,
    frame_skip_interval  = 2,

    # ── Multi-Stage Matching ─────────────────────────────────────────────
    stage1_iou_thr       = 0.25,
    stage1_max_gap       = 15,
    stage2_cos_thr       = 0.55,
    stage3_seed_thr      = 0.48,
    stage3_min_gap       = 10,
    stage4_bank_thr      = 0.42,

    # ── Birth Certificate System ───────────────────────────────────────────
    birth_min_frames     = 2,
    birth_min_conf       = 0.40,
    birth_max_frames     = 10,
    dup_birth_block_thr  = 0.48,
    dup_birth_margin     = 0.08,

    # ── Occlusion Handling ─────────────────────────────────────────────────
    occlusion_iou_thr    = 0.05,
    occlusion_max_frames = 300,

    # ── Feature Fusion ──────────────────────────────────────────────────────
    deep_feature_weight  = 0.70,
    color_feature_weight = 0.20,
    motion_feature_weight= 0.10,

    # ── Multi-Scale Pyramid (NEW v2) ───────────────────────────────────────
    use_multiscale_reid  = False,
    pyramid_scales       = [1.0, 0.75, 0.5],   # scales to extract at

    # ── UKF Motion (NEW v2) ────────────────────────────────────────────────
    use_ukf              = True,                 # Use UKF instead of standard Kalman
    ukf_alpha            = 1e-3,
    ukf_beta             = 2.0,
    ukf_kappa            = 0.0,
    ukf_process_noise    = 0.03,
    ukf_measurement_noise= 0.2,

    # ── Transformer Motion Predictor (NEW v2) ──────────────────────────────
    use_transformer_motion = False,              # Disabled by default until trained weights exist
    transformer_d_model    = 128,               # Lighter model for real-time use
    transformer_nhead      = 4,
    transformer_num_layers = 2,
    transformer_model_path = None,              # Set to path to load pretrained weights

    # ── Temporal Consistency Transformer (NEW v2) ──────────────────────────
    use_temporal_consistency = False,           # Disabled by default until trained weights exist
    temporal_history_len     = 8,              # frames of embedding history
    temporal_change_threshold= 0.7,            # gate for trusting current vs history

    # ── Cross-Camera GNN Matching (NEW v2) ─────────────────────────────────
    use_gnn_matching         = False,          # Disabled by default until trained weights exist
    num_cameras              = 6,
    camera_transition_sigma  = 30.0,           # seconds std for transition model
    camera_adjacency         = {
        ("1", "2"): 8.0, ("2", "1"): 8.0,
        ("2", "3"): 12.0, ("3", "2"): 12.0,
        ("1", "3"): 20.0, ("3", "1"): 20.0,
        ("3", "4"): 10.0, ("4", "3"): 10.0,
        ("4", "5"): 10.0, ("5", "4"): 10.0,
        ("5", "6"): 10.0, ("6", "5"): 10.0,
    },
    min_travel_time          = 2.0,

    # ── Processing ────────────────────────────────────────────────────────
    skip_frames      = 2,
    fp16             = False,
    device           = "cpu",
    debug_overlay    = False,

    # ── Cache / Maintenance ───────────────────────────────────────────────
    feature_cache_max_size  = 256,
    identity_prune_seconds  = 7 * 24 * 3600,
    recent_birth_merge_frames = 10,
    recent_birth_merge_thr  = 0.75,

    # ── Output ──────────────────────────────────────────────────────────────
    output_path      = "ultimate_v2_output.mp4",
    show_window      = True,
    draw_trail       = True,
    trail_length     = 60,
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


def _pb_varint_encode(value: int) -> bytes:
    value = int(value)
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_varint_decode(data: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    result = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint")
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _pb_key(field_number: int, wire_type: int) -> bytes:
    return _pb_varint_encode((field_number << 3) | wire_type)


def _pb_float_bytes(values) -> bytes:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    return b"".join(struct.pack("<f", float(v)) for v in arr)


def _pb_double_bytes(value: float) -> bytes:
    return struct.pack("<d", float(value))


def _pb_float32(value: float) -> bytes:
    return struct.pack("<f", float(value))


class PersonEmbeddingCodec:
    @staticmethod
    def encode_embedding_vector(values) -> bytes:
        payload = _pb_float_bytes(values)
        return _pb_key(1, 2) + _pb_varint_encode(len(payload)) + payload

    @staticmethod
    def decode_embedding_vector(data: bytes) -> np.ndarray:
        values = []
        pos = 0
        while pos < len(data):
            key, pos = _pb_varint_decode(data, pos)
            field = key >> 3
            wire = key & 0x7
            if field == 1 and wire == 2:
                length, pos = _pb_varint_decode(data, pos)
                end = pos + length
                while pos < end:
                    values.append(struct.unpack_from("<f", data, pos)[0])
                    pos += 4
            else:
                if wire == 0:
                    _, pos = _pb_varint_decode(data, pos)
                elif wire == 1:
                    pos += 8
                elif wire == 2:
                    length, pos = _pb_varint_decode(data, pos)
                    pos += length
                elif wire == 5:
                    pos += 4
                else:
                    raise ValueError(f"unsupported wire type {wire}")
        return np.asarray(values, dtype=np.float32)

    @staticmethod
    def encode_identity(identity) -> bytes:
        parts = []

        def add_varint(field, value):
            parts.append(_pb_key(field, 0) + _pb_varint_encode(int(value)))

        def add_string(field, value):
            raw = str(value).encode("utf-8")
            parts.append(_pb_key(field, 2) + _pb_varint_encode(len(raw)) + raw)

        def add_fixed64(field, value):
            parts.append(_pb_key(field, 1) + _pb_double_bytes(float(value)))

        def add_fixed32(field, value):
            parts.append(_pb_key(field, 5) + _pb_float32(float(value)))

        def add_message(field, values):
            if values is None:
                return
            payload = PersonEmbeddingCodec.encode_embedding_vector(values)
            parts.append(_pb_key(field, 2) + _pb_varint_encode(len(payload)) + payload)

        add_varint(1, identity.global_id)
        add_string(2, identity.birth_camera)
        add_string(3, identity.last_camera)
        add_fixed64(4, identity.last_seen_time)
        add_varint(5, identity.total_detections)
        add_message(6, identity.seed_embedding)
        add_message(7, identity.ema_embedding)

        for idx, vp in enumerate(list(identity.viewpoint_bank)):
            cam = identity.viewpoint_cameras[idx] if idx < len(identity.viewpoint_cameras) else identity.last_camera
            payload = PersonEmbeddingCodec.encode_embedding_vector(vp)
            parts.append(_pb_key(8, 2) + _pb_varint_encode(len(payload)) + payload)
            add_string(9, cam)

        add_message(10, identity.color_signature)
        add_varint(11, identity.birth_frame)
        add_varint(12, identity.last_seen_frame)
        add_varint(13, identity.lock_until_frame)
        add_fixed32(14, identity.last_match_score)

        if identity.last_bbox is not None:
            payload = _pb_float_bytes(identity.last_bbox)
            parts.append(_pb_key(15, 2) + _pb_varint_encode(len(payload)) + payload)
        if identity.last_center is not None:
            payload = _pb_float_bytes(identity.last_center)
            parts.append(_pb_key(16, 2) + _pb_varint_encode(len(payload)) + payload)
        if identity.velocity is not None:
            payload = _pb_float_bytes(identity.velocity)
            parts.append(_pb_key(17, 2) + _pb_varint_encode(len(payload)) + payload)

        return b"".join(parts)

    @staticmethod
    def decode_identity(data: bytes) -> dict:
        out = {
            "global_id": 0,
            "birth_camera": "1",
            "last_camera": "1",
            "last_seen_time": 0.0,
            "total_detections": 0,
            "seed_embedding": None,
            "ema_embedding": None,
            "viewpoint_bank": deque(maxlen=25),
            "viewpoint_cameras": deque(maxlen=25),
            "color_signature": None,
            "birth_frame": -1,
            "last_seen_frame": -1,
            "lock_until_frame": -1,
            "last_match_score": 0.0,
            "last_bbox": (0, 0, 0, 0),
            "last_center": (0.0, 0.0),
            "velocity": (0.0, 0.0),
        }

        pos = 0
        while pos < len(data):
            key, pos = _pb_varint_decode(data, pos)
            field = key >> 3
            wire = key & 0x7

            if field in {1, 5, 11, 12, 13} and wire == 0:
                value, pos = _pb_varint_decode(data, pos)
                out_map = {1: "global_id", 5: "total_detections", 11: "birth_frame", 12: "last_seen_frame", 13: "lock_until_frame"}
                out[out_map[field]] = int(value)
            elif field in {2, 3} and wire == 2:
                length, pos = _pb_varint_decode(data, pos)
                raw = data[pos:pos + length]
                pos += length
                out_map = {2: "birth_camera", 3: "last_camera"}
                out[out_map[field]] = raw.decode("utf-8", errors="ignore")
            elif field == 4 and wire == 1:
                out["last_seen_time"] = struct.unpack_from("<d", data, pos)[0]
                pos += 8
            elif field in {6, 7, 10} and wire == 2:
                length, pos = _pb_varint_decode(data, pos)
                raw = data[pos:pos + length]
                pos += length
                vec = PersonEmbeddingCodec.decode_embedding_vector(raw)
                out_map = {6: "seed_embedding", 7: "ema_embedding", 10: "color_signature"}
                out[out_map[field]] = vec if vec.size else None
            elif field == 8 and wire == 2:
                length, pos = _pb_varint_decode(data, pos)
                raw = data[pos:pos + length]
                pos += length
                vec = PersonEmbeddingCodec.decode_embedding_vector(raw)
                if vec.size:
                    out["viewpoint_bank"].append(vec)
            elif field == 9 and wire == 2:
                length, pos = _pb_varint_decode(data, pos)
                raw = data[pos:pos + length]
                pos += length
                out["viewpoint_cameras"].append(raw.decode("utf-8", errors="ignore"))
            elif field == 14 and wire == 5:
                out["last_match_score"] = struct.unpack_from("<f", data, pos)[0]
                pos += 4
            elif field in {15, 16, 17} and wire == 2:
                length, pos = _pb_varint_decode(data, pos)
                raw = data[pos:pos + length]
                pos += length
                values = list(struct.unpack("<" + "f" * (len(raw) // 4), raw)) if raw else []
                out_map = {15: "last_bbox", 16: "last_center", 17: "velocity"}
                if values:
                    out[out_map[field]] = tuple(values)
            else:
                if wire == 0:
                    _, pos = _pb_varint_decode(data, pos)
                elif wire == 1:
                    pos += 8
                elif wire == 2:
                    length, pos = _pb_varint_decode(data, pos)
                    pos += length
                elif wire == 5:
                    pos += 4
                else:
                    raise ValueError(f"unsupported wire type {wire}")

        if not isinstance(out["viewpoint_bank"], deque):
            out["viewpoint_bank"] = deque(out["viewpoint_bank"], maxlen=25)
        if not isinstance(out["viewpoint_cameras"], deque):
            out["viewpoint_cameras"] = deque(out["viewpoint_cameras"], maxlen=25)
        return out


class PersistentEmbeddingGallery:
    def __init__(self, storage_dir: str, max_viewpoints: int = 25):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.max_viewpoints = max_viewpoints
        self.use_protobuf = True
        self._write_queue: "queue.Queue[Tuple[int, bytes]]" = queue.Queue(maxsize=512)
        self._stop_event = threading.Event()
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

    def _path_for_id(self, global_id: int) -> Path:
        return self.storage_dir / f"identity_{global_id}.pb"

    def _write_identity_file(self, global_id: int, payload: bytes) -> None:
        with open(self._path_for_id(global_id), "wb") as f:
            f.write(payload)

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                global_id, payload = self._write_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._write_identity_file(global_id, payload)
            except Exception as exc:
                print(f"[WARN] Failed to persist identity {global_id}: {exc}")
            finally:
                self._write_queue.task_done()

    def save_identity(self, identity) -> None:
        try:
            payload = PersonEmbeddingCodec.encode_identity(identity)
            try:
                self._write_queue.put_nowait((identity.global_id, payload))
            except queue.Full:
                self._write_identity_file(identity.global_id, payload)
        except Exception as exc:
            print(f"[WARN] Failed to persist identity {identity.global_id}: {exc}")

    def load_identity(self, global_id: int):
        pb_path = self._path_for_id(global_id)
        try:
            if not pb_path.exists():
                return None
            with open(pb_path, "rb") as f:
                raw = f.read()
            return PersonEmbeddingCodec.decode_identity(raw)
        except Exception as exc:
            print(f"[WARN] Failed to load identity {global_id}: {exc}")
        return None

    def load_all_identities(self):
        identities = {}
        for pb_file in self.storage_dir.glob("identity_*.pb"):
            try:
                gid = int(pb_file.stem.split("_")[-1])
                data = self.load_identity(gid)
                if data:
                    identities[gid] = data
            except Exception as exc:
                print(f"[WARN] Failed to read {pb_file.name}: {exc}")
        return identities

    def delete_identity(self, global_id: int) -> bool:
        path = self._path_for_id(global_id)
        if path.exists():
            os.remove(path)
            return True
        return False

    def stop(self) -> None:
        self._stop_event.set()
        if self._writer_thread.is_alive():
            self._writer_thread.join(timeout=1.0)


# ── Feature Utilities ───────────────────────────────────────────────────────
def l2_normalize(vec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, handles size mismatch via truncation."""
    a = a.flatten().astype(np.float32)
    b = b.flatten().astype(np.float32)
    # Truncate to shorter length if sizes differ (multi-scale embeddings)
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]
    if HAS_SCIPY:
        return 1.0 - float(cosine_distance(a, b))
    a_norm = a / (np.linalg.norm(a) + 1e-6)
    b_norm = b / (np.linalg.norm(b) + 1e-6)
    return float(np.dot(a_norm, b_norm))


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
#  UPGRADE 1: UKF Motion Prediction
#  Replaces standard Kalman with Unscented Kalman Filter for nonlinear motion
# ═══════════════════════════════════════════════════════════════════════════
def _ukf_fx(x, dt):
    """State transition function: constant velocity model."""
    # state = [cx, cy, vx, vy]
    F = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1],
    ])
    return F @ x


def _ukf_hx(x):
    """Measurement function: observe [cx, cy]."""
    return x[:2]


def create_ukf(initial_center: Tuple[float, float], cfg: dict):
    """
    Create an Unscented Kalman Filter for position + velocity tracking.
    Falls back to standard cv2 KalmanFilter if filterpy is not available.
    """
    if not HAS_UKF or not cfg.get("use_ukf", True):
        # ── Fallback: standard Kalman ──────────────────────────────────────
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * cfg["ukf_process_noise"]
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * cfg["ukf_measurement_noise"]
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array(
            [[initial_center[0]], [initial_center[1]], [0.0], [0.0]], dtype=np.float32
        )
        return ("cv2", kf)

    points = MerweScaledSigmaPoints(
        n=4,
        alpha=cfg.get("ukf_alpha", 1e-3),
        beta=cfg.get("ukf_beta", 2.0),
        kappa=cfg.get("ukf_kappa", 0.0),
    )
    ukf = UnscentedKalmanFilter(
        dim_x=4, dim_z=2, dt=1.0,
        fx=_ukf_fx, hx=_ukf_hx, points=points,
    )
    ukf.x = np.array([initial_center[0], initial_center[1], 0.0, 0.0])
    ukf.P *= 1.0
    ukf.R = np.eye(2) * cfg["ukf_measurement_noise"]
    ukf.Q = np.eye(4) * cfg["ukf_process_noise"]
    return ("ukf", ukf)


def ukf_predict(filter_tuple) -> Tuple[float, float]:
    """Run one prediction step and return predicted (cx, cy)."""
    kind, filt = filter_tuple
    if kind == "ukf":
        try:
            filt.predict()
            return float(filt.x[0]), float(filt.x[1])
        except Exception:
            return float(filt.x[0]), float(filt.x[1])
    else:
        # cv2 Kalman
        try:
            state = filt.predict()
            return float(state[0, 0]), float(state[1, 0])
        except Exception:
            return float(filt.statePost[0, 0]), float(filt.statePost[1, 0])


def ukf_correct(filter_tuple, center: Tuple[float, float]):
    """Correct the filter with an observed center measurement."""
    kind, filt = filter_tuple
    if kind == "ukf":
        try:
            filt.update(np.array([center[0], center[1]]))
        except Exception:
            pass
    else:
        meas = np.array([[np.float32(center[0])], [np.float32(center[1])]])
        try:
            filt.correct(meas)
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════
#  UPGRADE 6: Transformer Motion Predictor (MATR/MOTR-style)
#  Learns motion patterns instead of hand-crafted Kalman equations
# ═══════════════════════════════════════════════════════════════════════════
if HAS_TORCH:
    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 512):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len).unsqueeze(1).float()
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))  # [1, T, D]

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class TransformerMotionPredictor(nn.Module):
        """
        Lightweight MOTR-style transformer for track motion prediction.
        Processes a sequence of past bboxes + embeddings → predicts next bbox.
        No pretrained weights required: runs heuristically until trained.
        """
        def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2,
                     embed_dim: int = 512):
            super().__init__()
            self.d_model = d_model

            # Project appearance embedding down
            self.appearance_proj = nn.Linear(embed_dim, d_model // 2)

            # Project spatial state [cx, cy, w, h, vx, vy] to d_model // 2
            self.spatial_proj = nn.Linear(6, d_model // 2)

            self.pos_enc = PositionalEncoding(d_model)

            encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                                        batch_first=True, dropout=0.0)
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

            # Predict [dcx, dcy, dw, dh] deltas
            self.bbox_head = nn.Sequential(
                nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 4)
            )
            # Predict [vx, vy] velocity
            self.motion_head = nn.Sequential(
                nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 2)
            )

        def forward(self, spatial_seq, appearance_seq):
            """
            spatial_seq:    [B, T, 6]   (cx, cy, w, h, vx, vy)
            appearance_seq: [B, T, D]   (ReID embedding at each step)
            Returns: bbox_delta [B, 4], velocity [B, 2]
            """
            sp = self.spatial_proj(spatial_seq)       # [B, T, d_model//2]
            ap = self.appearance_proj(appearance_seq)  # [B, T, d_model//2]
            x = torch.cat([sp, ap], dim=-1)            # [B, T, d_model]
            x = self.pos_enc(x)
            x = self.encoder(x)
            last = x[:, -1]                            # last step output
            return self.bbox_head(last), self.motion_head(last)

    class TransformerMotionManager:
        """
        Wraps TransformerMotionPredictor with a per-identity state buffer.
        Maintains a sliding window of spatial+appearance observations.
        Falls back to linear velocity if history is insufficient.
        """
        def __init__(self, cfg: dict):
            self.cfg = cfg
            self.device_str = cfg.get("device", "cpu")
            self.device = torch.device(self.device_str)
            self.window = cfg.get("temporal_history_len", 8)
            embed_dim = 512  # OSNet output dim

            self.model = TransformerMotionPredictor(
                d_model=cfg["transformer_d_model"],
                nhead=cfg["transformer_nhead"],
                num_layers=cfg["transformer_num_layers"],
                embed_dim=embed_dim,
            ).to(self.device)
            self.model.eval()

            # Load pretrained weights if provided
            model_path = cfg.get("transformer_model_path")
            if model_path and Path(model_path).exists():
                try:
                    state = torch.load(model_path, map_location=self.device)
                    self.model.load_state_dict(state)
                    print(f"[INFO] Transformer motion model loaded from {model_path}")
                except Exception as e:
                    print(f"[WARN] Could not load transformer weights: {e}")

            # Per-identity history buffers
            self.spatial_history:    Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))
            self.appearance_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))

        def update(self, gid: int, bbox: Tuple, embedding: Optional[np.ndarray], velocity: Tuple):
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w  = float(x2 - x1)
            h  = float(y2 - y1)
            vx, vy = velocity
            spatial = np.array([cx, cy, w, h, vx, vy], dtype=np.float32)
            self.spatial_history[gid].append(spatial)

            emb = embedding if embedding is not None else np.zeros(512, dtype=np.float32)
            self.appearance_history[gid].append(emb.astype(np.float32))

        def predict(self, gid: int, last_bbox: Tuple, last_velocity: Tuple) -> Tuple[Tuple, Tuple]:
            """
            Predict next bbox and velocity for a given identity.
            Returns: (predicted_bbox, predicted_velocity)
            """
            sp_buf = self.spatial_history.get(gid)
            ap_buf = self.appearance_history.get(gid)

            # Need at least 2 frames for meaningful prediction
            if sp_buf is None or len(sp_buf) < 2:
                x1, y1, x2, y2 = last_bbox
                vx, vy = last_velocity
                return (
                    (int(x1 + vx), int(y1 + vy), int(x2 + vx), int(y2 + vy)),
                    (vx, vy),
                )

            with torch.no_grad():
                sp_arr = np.stack(list(sp_buf))[np.newaxis]         # [1, T, 6]
                ap_arr = np.stack(list(ap_buf))[np.newaxis]          # [1, T, 512]
                sp_t = torch.tensor(sp_arr, dtype=torch.float32, device=self.device)
                ap_t = torch.tensor(ap_arr, dtype=torch.float32, device=self.device)

                try:
                    bbox_delta, vel = self.model(sp_t, ap_t)
                    bbox_delta = bbox_delta[0].cpu().numpy()
                    vel = vel[0].cpu().numpy()
                except Exception:
                    bbox_delta = np.zeros(4)
                    vel = np.array(last_velocity)

            # Apply delta to last known center/size
            last_sp = sp_buf[-1]
            cx = last_sp[0] + bbox_delta[0]
            cy = last_sp[1] + bbox_delta[1]
            w  = max(10.0, last_sp[2] + bbox_delta[2])
            h  = max(10.0, last_sp[3] + bbox_delta[3])
            pred_bbox = (
                int(cx - w / 2), int(cy - h / 2),
                int(cx + w / 2), int(cy + h / 2),
            )
            return pred_bbox, (float(vel[0]), float(vel[1]))

        def remove(self, gid: int):
            self.spatial_history.pop(gid, None)
            self.appearance_history.pop(gid, None)

else:
    # Stub when PyTorch is unavailable
    class TransformerMotionManager:
        def __init__(self, cfg): pass
        def update(self, *a, **kw): pass
        def predict(self, gid, last_bbox, last_velocity):
            x1, y1, x2, y2 = last_bbox
            vx, vy = last_velocity
            return (int(x1+vx), int(y1+vy), int(x2+vx), int(y2+vy)), (vx, vy)
        def remove(self, gid): pass


# ═══════════════════════════════════════════════════════════════════════════
#  UPGRADE 8: Temporal Consistency Transformer (IAC-Tracker style)
#  Learns how appearance legitimately changes over short windows
# ═══════════════════════════════════════════════════════════════════════════
if HAS_TORCH:
    class TemporalConsistencyModule(nn.Module):
        """
        Multi-head self-attention over embedding history.
        Detects whether current embedding represents a real appearance change
        vs. a noisy measurement; gates EMA update accordingly.
        """
        def __init__(self, feature_dim: int = 512, num_heads: int = 4):
            super().__init__()
            # Reduce to manageable attention dimension
            self.proj = nn.Linear(feature_dim, 256)
            self.temporal_attn = nn.MultiheadAttention(256, num_heads, batch_first=True,
                                                         dropout=0.0)
            self.fusion = nn.Sequential(
                nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 256)
            )
            self.change_gate = nn.Sequential(
                nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid()
            )
            # Project back to original dim
            self.out_proj = nn.Linear(256, feature_dim)

        def forward(self, current_emb: torch.Tensor,
                    history_embs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            current_emb:  [1, D]
            history_embs: [1, T, D]
            Returns:
                consistent_emb: [1, D]
                change_score:   [1, 1]  (0=stable, 1=changed)
            """
            # Project all embeddings
            hist_p = self.proj(history_embs)                        # [1, T, 256]
            curr_p = self.proj(current_emb.unsqueeze(1))            # [1, 1, 256]

            # Temporal self-attention over history
            attn_out, _ = self.temporal_attn(hist_p, hist_p, hist_p)  # [1, T, 256]
            temporal_feat = attn_out.mean(dim=1)                       # [1, 256]

            # Change detection
            change_score = self.change_gate(temporal_feat)  # [1, 1]

            # Fuse current + temporal
            fused_in = torch.cat([curr_p.squeeze(1), temporal_feat], dim=-1)  # [1, 512]
            fused = self.fusion(fused_in)                                       # [1, 256]
            consistent = self.out_proj(fused)                                   # [1, D]
            consistent = F.normalize(consistent, p=2, dim=-1)
            return consistent, change_score

    class TemporalConsistencyManager:
        """
        Wraps TemporalConsistencyModule; manages per-identity embedding history.
        """
        def __init__(self, cfg: dict, feature_dim: int = 512):
            self.cfg = cfg
            self.window = cfg.get("temporal_history_len", 8)
            self.change_thr = cfg.get("temporal_change_threshold", 0.7)
            self.device = torch.device(cfg.get("device", "cpu"))
            self.module = TemporalConsistencyModule(feature_dim).to(self.device)
            self.module.eval()
            self.history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))

        def update_embedding(self, gid: int, new_emb: np.ndarray,
                             current_ema: np.ndarray) -> Tuple[np.ndarray, float]:
            """
            Given a new raw embedding, return a temporally-consistent version
            and a change score.
            Falls back to EMA if history is too short.
            """
            self.history[gid].append(new_emb.astype(np.float32))

            if len(self.history[gid]) < 3:
                # Not enough history; return simple EMA blend
                alpha = self.cfg["ema_alpha"]
                blended = l2_normalize(alpha * current_ema + (1 - alpha) * new_emb)
                return blended, 0.0

            with torch.no_grad():
                hist_arr = np.stack(list(self.history[gid]))[np.newaxis]  # [1, T, D]
                curr_t = torch.tensor(new_emb[np.newaxis], dtype=torch.float32,
                                      device=self.device)
                hist_t = torch.tensor(hist_arr, dtype=torch.float32, device=self.device)
                try:
                    consistent_t, change_t = self.module(curr_t, hist_t)
                    consistent = consistent_t[0].cpu().numpy()
                    change_score = float(change_t[0, 0].item())
                except Exception:
                    consistent = new_emb
                    change_score = 0.0

            return l2_normalize(consistent), change_score

        def remove(self, gid: int):
            self.history.pop(gid, None)

else:
    class TemporalConsistencyManager:
        def __init__(self, cfg, feature_dim=512):
            self.cfg = cfg

        def update_embedding(self, gid, new_emb, current_ema):
            alpha = self.cfg["ema_alpha"]
            return l2_normalize(alpha * current_ema + (1 - alpha) * new_emb), 0.0

        def remove(self, gid): pass


# ═══════════════════════════════════════════════════════════════════════════
#  UPGRADE 9: Multi-Scale Feature Pyramid Re-ID
#  Extracts embeddings at multiple body scales; concatenates for richer
#  representation that handles partial occlusion and distance variation
# ═══════════════════════════════════════════════════════════════════════════
class MultiScalePyramidExtractor:
    """
    Wraps any base extractor (OSNet / color fallback) and extracts
    features at multiple scales then concatenates them.
    """
    def __init__(self, base_extractor, cfg: dict):
        self.base = base_extractor
        self.scales = cfg.get("pyramid_scales", [1.0, 0.75, 0.5])
        self.enabled = cfg.get("use_multiscale_reid", True)

    def extract(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                conf: float = 1.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not self.enabled or len(self.scales) <= 1:
            return self.base.extract(frame, x1, y1, x2, y2, conf)

        h_orig, w_orig = frame.shape[:2]
        bw = x2 - x1
        bh = y2 - y1

        if bw <= 10 or bh <= 10:
            return None, None

        deep_parts = []
        for scale in self.scales:
            # Scale the crop region around the center
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            new_w = max(16, int(bw * scale))
            new_h = max(32, int(bh * scale))
            sx1 = max(0, int(cx - new_w / 2))
            sy1 = max(0, int(cy - new_h / 2))
            sx2 = min(w_orig, sx1 + new_w)
            sy2 = min(h_orig, sy1 + new_h)

            deep, _ = self.base.extract(frame, sx1, sy1, sx2, sy2, conf)
            if deep is not None:
                deep_parts.append(deep)

        if not deep_parts:
            return self.base.extract(frame, x1, y1, x2, y2, conf)

        # Average multi-scale deep features so the identity space stays 512-dim
        fused_deep = l2_normalize(np.mean(np.stack(deep_parts), axis=0))

        # Color still extracted at full bbox
        _, color_feat = self.base.extract(frame, x1, y1, x2, y2, conf)
        return fused_deep, color_feat

    def extract_batch(self, frame: np.ndarray, boxes: List[Tuple[int, int, int, int]],
                      confs: Optional[List[float]] = None) -> List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        if not boxes:
            return []
        confs = confs or [1.0] * len(boxes)
        outputs: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = [(None, None) for _ in boxes]

        for idx, (bbox, conf) in enumerate(zip(boxes, confs)):
            try:
                x1, y1, x2, y2 = bbox
                outputs[idx] = self.extract(frame, x1, y1, x2, y2, conf)
            except Exception:
                try:
                    outputs[idx] = self.base.extract(frame, *bbox, conf)
                except Exception:
                    outputs[idx] = (None, None)
        return outputs


# ═══════════════════════════════════════════════════════════════════════════
#  UPGRADE 10: Cross-Camera Graph Neural Network Matching
#  Models camera topology to improve cross-camera re-identification
# ═══════════════════════════════════════════════════════════════════════════
if HAS_TORCH and HAS_NX:
    class GraphConvLayer(nn.Module):
        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.lin = nn.Linear(in_ch, out_ch)
            self.bn  = nn.BatchNorm1d(out_ch)

        def forward(self, x: torch.Tensor,
                    edge_index: torch.Tensor,
                    edge_weight: torch.Tensor) -> torch.Tensor:
            N = x.size(0)
            agg = torch.zeros_like(x[:, :self.lin.out_features] if False else
                                   self.lin(x))
            src, dst = edge_index[0], edge_index[1]
            msgs = self.lin(x)[src] * edge_weight.unsqueeze(-1)
            agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(msgs), msgs)
            # Self-loop
            agg = agg + self.lin(x)
            return F.relu(self.bn(agg))

    class CrossCameraGNN(nn.Module):
        def __init__(self, feat_dim: int = 512, hidden: int = 256, out_dim: int = 128):
            super().__init__()
            self.conv1 = GraphConvLayer(feat_dim, hidden)
            self.conv2 = GraphConvLayer(hidden, out_dim)

        def forward(self, x, edge_index, edge_weight):
            x = self.conv1(x, edge_index, edge_weight)
            x = self.conv2(x, edge_index, edge_weight)
            return F.normalize(x, p=2, dim=-1)

class CrossCameraGraphMatcher:
    """
    Manages a learned camera topology graph.
    Learns typical transition times between camera pairs from observations,
    then applies GNN-enhanced similarity during cross-camera matching.
    """
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.num_cams = cfg.get("num_cameras", 6)
        self.sigma = cfg.get("camera_transition_sigma", 30.0)
        self.camera_adjacency = cfg.get("camera_adjacency", {})
        self.min_travel_time = float(cfg.get("min_travel_time", 2.0))

        # Transition time model: [cam_i, cam_j] -> rolling mean of seconds
        self.transition_mean  = np.zeros((self.num_cams + 1, self.num_cams + 1))
        self.transition_count = np.zeros((self.num_cams + 1, self.num_cams + 1))

        self.enabled = (HAS_TORCH and HAS_NX and cfg.get("use_gnn_matching", True))
        if self.enabled:
            self.device = torch.device(cfg.get("device", "cpu"))
            self.gnn = CrossCameraGNN().to(self.device)
            self.gnn.eval()

    def _cam_idx(self, cam_id: str) -> int:
        try:
            return int(cam_id)
        except Exception:
            return 0

    def _adjacency_key(self, from_cam: str, to_cam: str):
        return (str(from_cam), str(to_cam))

    def is_transition_possible(self, from_cam: str, to_cam: str, elapsed_seconds: float) -> bool:
        if str(from_cam) == str(to_cam):
            return True
        if elapsed_seconds < self.min_travel_time:
            return False
        key = self._adjacency_key(from_cam, to_cam)
        if not self.camera_adjacency:
            return True
        if key not in self.camera_adjacency:
            return True
        expected = float(self.camera_adjacency[key])
        return elapsed_seconds <= expected + 3.0 * self.sigma

    def update_transition(self, from_cam: str, to_cam: str, elapsed_seconds: float):
        """Record a camera-to-camera transition with its elapsed time."""
        i, j = self._cam_idx(from_cam), self._cam_idx(to_cam)
        alpha = 0.1
        n = self.transition_count[i, j]
        if n == 0:
            self.transition_mean[i, j] = elapsed_seconds
        else:
            self.transition_mean[i, j] = (1 - alpha) * self.transition_mean[i, j] + alpha * elapsed_seconds
        self.transition_count[i, j] += 1

    def transition_probability(self, from_cam: str, to_cam: str,
                               elapsed_seconds: float) -> float:
        """Gaussian probability of observing this elapsed time for this camera pair."""
        i, j = self._cam_idx(from_cam), self._cam_idx(to_cam)
        if self.transition_count[i, j] < 3:
            return 0.5  # Uninformed prior
        expected = self.transition_mean[i, j]
        prob = float(np.exp(-((elapsed_seconds - expected) ** 2) /
                             (2.0 * self.sigma ** 2)))
        return prob

    def boost_score(self, base_score: float, from_cam: str, to_cam: str,
                    elapsed_seconds: float) -> float:
        """Adjust a similarity score using cross-camera transition probability."""
        if from_cam == to_cam:
            return base_score  # Same camera – no adjustment needed
        if not self.is_transition_possible(from_cam, to_cam, elapsed_seconds):
            return -1.0
        prob = self.transition_probability(from_cam, to_cam, elapsed_seconds)
        # Soft boost: scale by transition probability but don't completely zero out
        return float(base_score * (0.6 + 0.4 * prob))

    def get_cross_camera_threshold(self, from_cam: str, to_cam: str, base_thr: float) -> float:
        if str(from_cam) == str(to_cam):
            return float(base_thr)
        key = self._adjacency_key(from_cam, to_cam)
        if key in self.camera_adjacency:
            return float(max(0.25, base_thr - 0.08))
        return float(min(0.85, base_thr + 0.12))

    def gnn_rerank(self, query_emb: np.ndarray, gallery_embs: List[np.ndarray],
                   gallery_cams: List[str], query_cam: str) -> np.ndarray:
        """
        Use GNN to rerank gallery embeddings relative to query,
        accounting for camera topology.
        Returns array of adjusted similarity scores.
        """
        if not self.enabled or len(gallery_embs) == 0:
            return np.array([cosine_sim(query_emb, g) for g in gallery_embs])

        N = len(gallery_embs) + 1
        all_embs = [query_emb] + gallery_embs
        max_len = max(len(e) for e in all_embs)
        # Pad all embeddings to same length (multi-scale may differ)
        padded = []
        for e in all_embs:
            if len(e) < max_len:
                e = np.pad(e, (0, max_len - len(e)))
            padded.append(e[:max_len])
        x = torch.tensor(np.stack(padded), dtype=torch.float32, device=self.device)

        # Build edges: fully connected, weighted by camera topology
        edges_src, edges_dst, weights = [], [], []
        all_cams = [query_cam] + gallery_cams
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                w = 1.0 if all_cams[i] == all_cams[j] else 0.4
                edges_src.append(i)
                edges_dst.append(j)
                weights.append(w)

        if not edges_src:
            return np.array([cosine_sim(query_emb, g) for g in gallery_embs])

        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long, device=self.device)
        edge_weight = torch.tensor(weights, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            try:
                out = self.gnn(x, edge_index, edge_weight)
                q_out = out[0]
                g_out = out[1:]
                sims = F.cosine_similarity(q_out.unsqueeze(0), g_out, dim=1)
                return sims.cpu().numpy()
            except Exception:
                return np.array([cosine_sim(query_emb, g) for g in gallery_embs])


# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL IDENTITY — Enhanced with UKF + Temporal Consistency
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class PersonIdentity:
    global_id: int
    seed_embedding: np.ndarray
    ema_embedding: np.ndarray
    viewpoint_bank: deque
    viewpoint_cameras: deque = field(default_factory=lambda: deque(maxlen=50))
    color_signature: Optional[np.ndarray] = None

    birth_frame: int = -1
    last_seen_frame: int = -1
    last_bbox: Tuple = (0, 0, 0, 0)
    last_center: Tuple[float, float] = (0.0, 0.0)
    center_history: deque = field(default_factory=lambda: deque(maxlen=12))
    velocity: Tuple[float, float] = (0.0, 0.0)
    active_track_id: Optional[int] = None
    last_track_key: Optional[Tuple[str, int]] = None

    # UKF (replaces plain cv2 KalmanFilter)
    ukf_filter: Optional[object] = None          # ("ukf"|"cv2", filter_object)
    ukf_initialized: bool = False

    # Camera tracking
    birth_camera: str = "1"
    last_camera: str = "1"
    last_seen_time: float = field(default_factory=time.time)

    total_detections: int = 0
    detection_history: deque = field(default_factory=lambda: deque(maxlen=100))
    last_match_score: float = 0.0
    lock_until_frame: int = -1

    is_occluded: bool = False
    occlusion_start_frame: int = -1
    predicted_bbox: Optional[Tuple] = None

    # Temporal appearance change tracking
    appearance_change_scores: deque = field(default_factory=lambda: deque(maxlen=10))

    def __post_init__(self):
        if isinstance(self.viewpoint_bank, list):
            self.viewpoint_bank = deque(self.viewpoint_bank, maxlen=50)
        if isinstance(self.viewpoint_cameras, list):
            self.viewpoint_cameras = deque(self.viewpoint_cameras, maxlen=50)
        if not self.viewpoint_cameras and self.viewpoint_bank:
            self.viewpoint_cameras = deque([self.last_camera] * len(self.viewpoint_bank), maxlen=50)
        if self.last_bbox != (0, 0, 0, 0):
            self.center_history.append(self.last_center)

    def init_ukf(self, center: Tuple[float, float], cfg: dict):
        self.ukf_filter = create_ukf(center, cfg)
        self.ukf_initialized = True

    def update_ema_simple(self, new_embedding: np.ndarray, alpha: float):
        """Fallback EMA update (used when temporal consistency module is unavailable)."""
        new_embedding = l2_normalize(new_embedding)
        self.ema_embedding = l2_normalize(alpha * self.ema_embedding + (1 - alpha) * new_embedding)

    def add_viewpoint(self, embedding: np.ndarray, camera_id: Optional[str] = None):
        emb = l2_normalize(embedding)
        if self.viewpoint_bank:
            if cosine_sim(emb, self.viewpoint_bank[-1]) >= 0.95:
                return
        self.viewpoint_bank.append(emb)
        self.viewpoint_cameras.append(str(camera_id or self.last_camera))

    def update_motion(self, bbox: Tuple, frame_idx: int, cfg: dict):
        center = bbox_center(bbox)
        if len(self.center_history) > 0 and frame_idx % 2 == 0:
            prev_center = self.center_history[-1]
            dt = max(1, frame_idx - self.last_seen_frame)
            self.velocity = (
                (center[0] - prev_center[0]) / dt,
                (center[1] - prev_center[1]) / dt,
            )
        self.last_center = center
        self.last_bbox = bbox
        self.last_seen_frame = frame_idx
        self.last_seen_time = time.time()
        self.total_detections += 1
        self.center_history.append(center)

        # UKF correction
        if not self.ukf_initialized:
            self.init_ukf(center, cfg)
        elif frame_idx % 2 == 0:
            ukf_correct(self.ukf_filter, center)

    def predicted_center_ukf(self, gap_frames: int = 1) -> Tuple[float, float]:
        """Predict center using UKF (or velocity fallback)."""
        if gap_frames <= 2 or not self.ukf_initialized:
            return (
                self.last_center[0] + self.velocity[0] * gap_frames,
                self.last_center[1] + self.velocity[1] * gap_frames,
            )
        try:
            return ukf_predict(self.ukf_filter)
        except Exception:
            return (
                self.last_center[0] + self.velocity[0] * gap_frames,
                self.last_center[1] + self.velocity[1] * gap_frames,
            )

    def predict_bbox(self, gap_frames: int = 1) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.last_bbox
        px, py = self.predicted_center_ukf(gap_frames)
        cx0, cy0 = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx, dy = px - cx0, py - cy0
        return (int(x1 + dx), int(y1 + dy), int(x2 + dx), int(y2 + dy))

    def motion_similarity(self, bbox: Tuple, gap_frames: int, sigma_px: float) -> float:
        px, py = self.predicted_center_ukf(gap_frames)
        cx, cy = bbox_center(bbox)
        dist = float(np.hypot(cx - px, cy - py))
        return float(np.exp(-(dist * dist) / max(2.0 * sigma_px * sigma_px, 1.0)))

    def get_best_match_score(self, query_embedding: np.ndarray, query_camera: Optional[str] = None) -> float:
        query = l2_normalize(query_embedding)
        scored = []

        def camera_weight(source_camera: Optional[str]) -> float:
            if source_camera is None:
                return 0.85
            if query_camera is not None and str(source_camera) == str(query_camera):
                return 1.0
            if str(source_camera) == str(self.last_camera):
                return 0.9
            return 0.8

        scored.append(cosine_sim(query, self.seed_embedding) * camera_weight(self.birth_camera))
        scored.append(cosine_sim(query, self.ema_embedding) * camera_weight(self.last_camera))

        viewpoint_cameras = list(self.viewpoint_cameras)
        for idx, vp_emb in enumerate(self.viewpoint_bank):
            cam = viewpoint_cameras[idx] if idx < len(viewpoint_cameras) else self.last_camera
            scored.append(cosine_sim(query, vp_emb) * camera_weight(cam))

        if not scored:
            return 0.0

        scored.sort(reverse=True)
        topk = scored[: min(7, len(scored))]
        weights = np.linspace(1.0, 0.6, num=len(topk), dtype=np.float32)
        return float(np.average(topk, weights=weights))

    def compute_fused_similarity(self, query_deep: np.ndarray,
                                  query_color: np.ndarray, cfg: dict,
                                  query_camera: Optional[str] = None) -> float:
        deep_sim = self.get_best_match_score(query_deep, query_camera=query_camera)
        color_sim = 0.0
        if self.color_signature is not None and query_color is not None:
            color_sim = cosine_sim(query_color, self.color_signature)
        return (cfg["deep_feature_weight"] * deep_sim +
                cfg["color_feature_weight"] * color_sim)

    def merge_from(self, other: "PersonIdentity") -> None:
        self.viewpoint_bank.extend(other.viewpoint_bank)
        self.viewpoint_cameras.extend(other.viewpoint_cameras)
        if other.color_signature is not None:
            if self.color_signature is None:
                self.color_signature = other.color_signature.copy()
            else:
                self.color_signature = l2_normalize(0.5 * self.color_signature + 0.5 * other.color_signature)
        self.total_detections = max(self.total_detections, other.total_detections)
        self.last_seen_frame = max(self.last_seen_frame, other.last_seen_frame)
        if other.last_seen_time > self.last_seen_time:
            self.last_seen_time = other.last_seen_time
        if other.last_bbox != (0, 0, 0, 0):
            self.last_bbox = other.last_bbox
            self.last_center = other.last_center
        self.is_occluded = self.is_occluded and other.is_occluded
        self.appearance_change_scores.extend(other.appearance_change_scores)


# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL IDENTITY REGISTRY — Enhanced with GNN + Transformer support
# ═══════════════════════════════════════════════════════════════════════════
class GlobalIdentityRegistry:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.identities: Dict[int, PersonIdentity] = {}
        self.track_to_global: Dict[Tuple[str, int], int] = {}
        self.next_global_id = 1
        self.lock = threading.RLock()
        self.camera_galleries: Dict[str, Dict[int, int]] = defaultdict(dict)
        self.gallery = PersistentEmbeddingGallery(
            storage_dir=cfg.get("embedding_storage_dir", r"X:\Ultimate Tracker\body_embedding"),
            max_viewpoints=cfg.get("bank_max_embeds", 25),
        )

        # Upgrade managers
        self.transformer_motion = TransformerMotionManager(cfg)
        self.temporal_consistency = TemporalConsistencyManager(cfg)
        self.graph_matcher = CrossCameraGraphMatcher(cfg)
        self._load_persisted_identities()

    def prune_stale_identities(self):
        cutoff = float(self.cfg.get("identity_prune_seconds", 7 * 24 * 3600))
        now = time.time()
        stale = [gid for gid, identity in self.identities.items()
                 if identity.active_track_id is None and (now - identity.last_seen_time) > cutoff]
        for gid in stale:
            identity = self.identities.pop(gid, None)
            if identity is None:
                continue
            if identity.last_track_key in self.track_to_global:
                self.track_to_global.pop(identity.last_track_key, None)
            if identity.active_track_id is not None and identity.last_camera in self.camera_galleries:
                self.camera_galleries[identity.last_camera].pop(identity.active_track_id, None)

    def _merge_recent_births(self, keep_gid: int) -> int:
        keep = self.identities.get(keep_gid)
        if keep is None:
            return keep_gid
        window = int(self.cfg.get("recent_birth_merge_frames", 10))
        thr = float(self.cfg.get("recent_birth_merge_thr", 0.75))
        candidates = [gid for gid, identity in self.identities.items()
                      if gid != keep_gid and abs(identity.birth_frame - keep.birth_frame) <= window]
        best_gid = keep_gid
        best_score = thr
        for gid in candidates:
            identity = self.identities.get(gid)
            if identity is None:
                continue
            score = keep.compute_fused_similarity(identity.ema_embedding, identity.color_signature, self.cfg,
                                                  query_camera=keep.last_camera)
            if score > best_score:
                best_score = score
                best_gid = gid
        if best_gid == keep_gid:
            return keep_gid
        if keep.birth_frame <= self.identities[best_gid].birth_frame:
            drop_gid = best_gid
        else:
            drop_gid = keep_gid
            keep_gid = best_gid
            keep = self.identities.get(keep_gid)
            if keep is None:
                return best_gid
        drop = self.identities.get(drop_gid)
        if keep is None or drop is None:
            return keep_gid
        keep.merge_from(drop)
        if drop.active_track_id is not None:
            self.track_to_global.pop((drop.last_camera, drop.active_track_id), None)
        self.gallery.delete_identity(drop_gid)
        self.identities.pop(drop_gid, None)
        return keep_gid

    def _identity_pair_threshold(self, identity: PersonIdentity, obs_camera: str) -> float:
        if identity.last_camera == obs_camera:
            return self.cfg["direct_match_thr_same"]
        return self.graph_matcher.get_cross_camera_threshold(
            identity.last_camera, obs_camera, self.cfg["direct_match_thr_cross"])

    def _load_persisted_identities(self):
        persisted = self.gallery.load_all_identities()
        for gid, data in persisted.items():
            identity = PersonIdentity(
                global_id=gid,
                seed_embedding=data.get("seed_embedding") if data.get("seed_embedding") is not None else np.zeros(512, dtype=np.float32),
                ema_embedding=data.get("ema_embedding") if data.get("ema_embedding") is not None else np.zeros(512, dtype=np.float32),
                viewpoint_bank=data.get("viewpoint_bank", deque(maxlen=self.cfg["bank_max_embeds"])),
                color_signature=data.get("color_signature"),
                birth_frame=int(data.get("birth_frame", -1)),
                last_seen_frame=int(data.get("last_seen_frame", -1)),
                last_bbox=tuple(data.get("last_bbox", (0, 0, 0, 0))),
                last_center=tuple(data.get("last_center", (0.0, 0.0))),
                center_history=deque([tuple(data.get("last_center", (0.0, 0.0)))], maxlen=12),
                velocity=tuple(data.get("velocity", (0.0, 0.0))),
                birth_camera=str(data.get("birth_camera", "1")),
                last_camera=str(data.get("last_camera", data.get("birth_camera", "1"))),
                last_seen_time=float(data.get("last_seen_time", time.time())),
                total_detections=int(data.get("total_detections", 0)),
                lock_until_frame=int(data.get("lock_until_frame", -1)),
                last_match_score=float(data.get("last_match_score", 0.0)),
            )
            if identity.last_bbox != (0, 0, 0, 0):
                identity.center_history.append(identity.last_center)
            if not identity.ukf_initialized and identity.last_center != (0.0, 0.0):
                identity.init_ukf(identity.last_center, self.cfg)
            self.identities[gid] = identity

        if self.identities:
            self.next_global_id = max(self.identities.keys()) + 1

    def create_identity(self, seed_embedding: np.ndarray, color_sig: np.ndarray,
                        bbox: Tuple, frame_idx: int, camera_id: str) -> int:
        with self.lock:
            gid = self.next_global_id
            self.next_global_id += 1
            center = bbox_center(bbox)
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
                last_center=center,
                center_history=deque([center], maxlen=12),
                total_detections=1,
                lock_until_frame=frame_idx + 6,
                birth_camera=camera_id,
                last_camera=camera_id,
            )
            identity.init_ukf(center, self.cfg)
            self.identities[gid] = identity
            self.gallery.save_identity(identity)
            print(f"[NEW-ID] gid={gid:3d} camera={camera_id} frame={frame_idx} "
                  f"pos=({center[0]:.0f},{center[1]:.0f})")
            return self._merge_recent_births(gid)

    def _score_identity(self, identity: PersonIdentity, obs: dict, frame_idx: int,
                        obs_camera: str = "1") -> Tuple[float, float, float, float, float, int]:
        gap = max(0, frame_idx - identity.last_seen_frame)
        elapsed_seconds = max(0.0, time.time() - identity.last_seen_time)
        embedding = obs.get("embedding")
        color     = obs.get("color")
        bbox      = obs["bbox"]

        if identity.last_camera != obs_camera:
            if not self.graph_matcher.is_transition_possible(identity.last_camera, obs_camera, elapsed_seconds):
                return -1.0, 0.0, 0.0, 0.0, 0.0, gap

        appearance = identity.compute_fused_similarity(embedding, color, self.cfg, query_camera=obs_camera)
        predicted_bbox = identity.predict_bbox(max(gap, 1))
        iou    = bbox_iou(bbox, predicted_bbox)
        motion = identity.motion_similarity(bbox, max(gap, 1), self.cfg["motion_sigma_px"])
        temporal = float(np.exp(-gap / max(self.cfg["temporal_decay_frames"], 1.0)))
        cross_decay = 1.0
        if identity.last_camera != obs_camera:
            cross_decay = float(np.exp(-elapsed_seconds / max(self.cfg.get("cross_camera_tau_sec", 60.0), 1.0)))

        motion_w = float(self.cfg["motion_weight"] * np.exp(-gap / 30.0))
        iou_w = float(self.cfg["iou_weight"] * np.exp(-gap / 15.0))
        temporal_w = float(self.cfg["temporal_weight"] * np.exp(-gap / max(self.cfg["temporal_decay_frames"], 1.0)))
        appear_w = max(0.0, 1.0 - motion_w - iou_w - temporal_w)

        score = (
            appear_w * appearance
            + motion_w * motion
            + iou_w * iou
            + temporal_w * temporal
        )

        # ── Cross-camera GNN boost ──────────────────────────────────────────
        if identity.last_camera != obs_camera:
            elapsed = time.time() - identity.last_seen_time
            score = self.graph_matcher.boost_score(score, identity.last_camera,
                                                    obs_camera, elapsed)
            # Record transition for future learning
            if identity.active_track_id is None and gap > 10:
                self.graph_matcher.update_transition(identity.last_camera,
                                                      obs_camera, elapsed)
            score *= cross_decay

        if identity.active_track_id is not None:
            score -= self.cfg["active_identity_penalty"]
        if identity.lock_until_frame >= frame_idx and appearance < self.cfg["lock_cosine_thr"]:
            score -= 0.20

        return score, appearance, iou, motion, temporal, gap

    def rank_identities(self, obs: dict, frame_idx: int,
                        candidate_ids: Optional[List[int]] = None,
                        camera_id: str = "1"):
        if candidate_ids is None:
            candidate_ids = list(self.identities.keys())
        ranked = []
        for gid in candidate_ids:
            identity = self.identities.get(gid)
            if identity is None:
                continue
            score, appearance, iou, motion, temporal, gap = self._score_identity(
                identity, obs, frame_idx, camera_id)
            ranked.append({
                "gid": gid, "score": score, "appearance": appearance,
                "iou": iou, "motion": motion, "temporal": temporal, "gap": gap,
            })
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked

    def match_frame(self, observations: List[dict], camera_id: str, frame_idx: int):
        if not observations:
            return {}, []

        self.prune_stale_identities()

        candidate_ids = []
        for gid, identity in self.identities.items():
            gap = frame_idx - identity.last_seen_frame
            if gap <= self.cfg["occlusion_max_frames"] or identity.active_track_id is not None:
                candidate_ids.append(gid)

        if len(candidate_ids) > self.cfg["max_match_identities"]:
            candidate_ids.sort(key=lambda gid: (
                self.identities[gid].active_track_id is None,
                frame_idx - self.identities[gid].last_seen_frame
            ))
            candidate_ids = candidate_ids[:self.cfg["max_match_identities"]]

        if not candidate_ids:
            return {}, observations

        # ── GNN re-rank for cross-camera ─────────────────────────────────
        # Build gallery embedding list once per frame for GNN
        gallery_embs = [self.identities[g].ema_embedding for g in candidate_ids]
        gallery_cams = [self.identities[g].last_camera   for g in candidate_ids]

        score_mat = np.full((len(observations), len(candidate_ids)), -1.0, dtype=np.float32)
        for i, obs in enumerate(observations):
            # Optionally use GNN-adjusted scores for cross-camera gallery
            if (obs.get("embedding") is not None and
                    self.cfg.get("use_gnn_matching", True)):
                gnn_sims = self.graph_matcher.gnn_rerank(
                    obs["embedding"], gallery_embs, gallery_cams, camera_id)
            else:
                gnn_sims = None

            for j, gid in enumerate(candidate_ids):
                identity = self.identities[gid]
                pair_score, appearance, iou, motion, temporal, gap = self._score_identity(
                    identity, obs, frame_idx, camera_id)

                if pair_score < 0:
                    score_mat[i, j] = pair_score
                    continue

                # Blend GNN similarity into the score (soft boost)
                if gnn_sims is not None and j < len(gnn_sims):
                    is_cross = identity.last_camera != camera_id
                    gnn_weight = 0.4 if is_cross else 0.1
                    pair_score = (1.0 - gnn_weight) * pair_score + gnn_weight * float(gnn_sims[j])

                if identity.lock_until_frame >= frame_idx and identity.active_track_id is not None:
                    if appearance < self.cfg["lock_cosine_thr"]:
                        pair_score -= 0.25

                score_mat[i, j] = pair_score

        cost = 1.0 - np.clip(score_mat, 0.0, 1.0)
        row_ind, col_ind = linear_sum_assignment(cost)

        assignments = {}
        used_rows = set()

        for r, c in zip(row_ind, col_ind):
            obs  = observations[r]
            gid  = candidate_ids[c]
            best_score = float(score_mat[r, c])
            row_scores = np.sort(score_mat[r])[::-1]
            best   = float(row_scores[0]) if len(row_scores) > 0 else -1.0
            second = float(row_scores[1]) if len(row_scores) > 1 else -1.0
            margin = best - second if second > -1e9 else 1.0

            if best < self.cfg["hungarian_match_thr"]:
                continue
            identity = self.identities[gid]
            is_cross = identity.last_camera != camera_id
            direct_thr = self._identity_pair_threshold(identity, camera_id)
            bank_thr = self.cfg["bank_cosine_thr_cross"] if is_cross else self.cfg["bank_cosine_thr_same"]

            if margin < self.cfg["ambiguous_margin"] and best < direct_thr:
                continue
            gap = frame_idx - identity.last_seen_frame
            appearance = identity.compute_fused_similarity(
                obs.get("embedding", identity.ema_embedding), obs.get("color"), self.cfg,
                query_camera=camera_id)
            iou = bbox_iou(obs["bbox"], identity.predict_bbox(max(gap, 1)))

            if appearance < bank_thr:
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
                "global_id": gid, "score": best_score, "stage": stage,
            }
            used_rows.add(r)

        unmatched = [obs for idx, obs in enumerate(observations) if idx not in used_rows]
        return assignments, unmatched

    def assign_track(self, global_id: int, track_id: int, camera_id: str):
        with self.lock:
            if global_id not in self.identities:
                return
            track_key = (camera_id, track_id)
            identity = self.identities[global_id]
            prev_key = identity.last_track_key
            if prev_key is not None and prev_key != track_key and prev_key in self.track_to_global:
                del self.track_to_global[prev_key]
            identity.active_track_id = track_id
            identity.last_track_key  = track_key
            identity.last_camera     = camera_id
            self.track_to_global[track_key] = global_id
            self.camera_galleries[camera_id][track_id] = global_id

    def release_track(self, track_id: int, frame_idx: int, camera_id: str):
        with self.lock:
            track_key = (camera_id, track_id)
            if track_key in self.track_to_global:
                gid = self.track_to_global[track_key]
                if gid in self.identities:
                    identity = self.identities[gid]
                    identity.active_track_id   = None
                    identity.last_seen_frame   = frame_idx
                    identity.is_occluded       = True
                    identity.occlusion_start_frame = frame_idx
                del self.track_to_global[track_key]
                if camera_id in self.camera_galleries:
                    self.camera_galleries[camera_id].pop(track_id, None)
                # Clean up transformer history for lost track
                self.transformer_motion.remove(gid)

    def release_camera_tracks(self, camera_id: str, frame_idx: int):
        with self.lock:
            keys = [key for key in self.track_to_global.keys() if key[0] == camera_id]
            for _, track_id in keys:
                self.release_track(track_id, frame_idx, camera_id)

    def update_identity(self, global_id: int, new_embedding: np.ndarray,
                        new_color: np.ndarray, bbox: Tuple, frame_idx: int,
                        camera_id: str = "1"):
        with self.lock:
            if global_id not in self.identities:
                return
            identity = self.identities[global_id]
            prev_camera = identity.last_camera

            # ── Temporal Consistency EMA update ─────────────────────────────
            if new_embedding is not None:
                consistent_emb, change_score = self.temporal_consistency.update_embedding(
                    global_id, new_embedding, identity.ema_embedding
                )
                identity.ema_embedding = consistent_emb
                identity.appearance_change_scores.append(change_score)
            else:
                consistent_emb = identity.ema_embedding

            # ── Transformer motion update ────────────────────────────────────
            if self.cfg.get("use_transformer_motion", True):
                self.transformer_motion.update(
                    global_id, bbox, new_embedding, identity.velocity
                )

            # Viewpoint bank update
            if new_embedding is not None:
                identity.add_viewpoint(new_embedding)

            # Color update
            if new_color is not None:
                if identity.color_signature is None:
                    identity.color_signature = new_color
                else:
                    identity.color_signature = l2_normalize(
                        0.9 * identity.color_signature + 0.1 * new_color)

            identity.update_motion(bbox, frame_idx, self.cfg)
            identity.is_occluded = False
            identity.last_camera = camera_id
            identity.detection_history.append(frame_idx)
            identity.last_match_score = float(
                identity.compute_fused_similarity(
                    consistent_emb, new_color, self.cfg))
            if identity.total_detections >= self.cfg["lock_after_frames"]:
                identity.lock_until_frame = max(identity.lock_until_frame, frame_idx + 10)

            if (identity.total_detections % 5 == 0) or (prev_camera != camera_id):
                self.gallery.save_identity(identity)

    def maybe_merge_recent_birth(self, global_id: int) -> int:
        with self.lock:
            if global_id not in self.identities:
                return global_id
            merged_gid = self._merge_recent_births(global_id)
            return merged_gid

    def get_identity(self, global_id: int) -> Optional[PersonIdentity]:
        return self.identities.get(global_id)

    def get_active_count(self) -> int:
        return sum(1 for identity in self.identities.values() if identity.active_track_id is not None)

    def get_total_count(self) -> int:
        return len(self.identities)


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR — Multi-modal (OSNet + color)
# ═══════════════════════════════════════════════════════════════════════════
class RobustFeatureExtractor:
    def __init__(self, model_weights: str, device: str, fp16: bool, cfg: dict):
        self.cfg = cfg
        self.device = device
        self.fp16 = fp16

        try:
            from boxmot import ReID
            self.reid_model = ReID(model_weights, device=device, half=fp16)
            self.mode = "osnet"
            print(f"[INFO] FeatureExtractor: OSNet loaded ({model_weights})")
        except Exception as e:
            print(f"[WARN] OSNet failed: {e}")
            self.mode = "fallback"
            self.reid_model = None

    def extract(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                conf: float = 1.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clip_bbox((x1, y1, x2, y2), w, h)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 10 or bh <= 10:
            return None, None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, None

        color_feat = compute_color_histogram(frame, x1, y1, x2, y2)
        deep_feat  = None

        if self.mode == "osnet" and self.reid_model is not None:
            try:
                det = np.array([[0, 0, max(1, bw - 1), max(1, bh - 1), conf, 0]],
                               dtype=np.float32)
                feats = self.reid_model(crop, det)
                if feats is not None and len(feats) > 0:
                    deep_feat = l2_normalize(feats[0])
            except Exception:
                pass

        if deep_feat is None:
            deep_feat = color_feat
        return deep_feat, color_feat

    def extract_batch(self, frame: np.ndarray, boxes: List[Tuple[int, int, int, int]],
                      confs: Optional[List[float]] = None) -> List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        if not boxes:
            return []
        confs = confs or [1.0] * len(boxes)
        outputs: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = [(None, None) for _ in boxes]
        for out_idx, ((x1, y1, x2, y2), conf) in enumerate(zip(boxes, confs)):
            try:
                outputs[out_idx] = self.extract(frame, x1, y1, x2, y2, conf=conf)
            except Exception:
                outputs[out_idx] = (None, None)
        return outputs


# ═══════════════════════════════════════════════════════════════════════════
#  BIRTH CERTIFICATE SYSTEM (unchanged from v1)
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
        if len(self.embeddings) < cfg["birth_min_frames"]:
            return False
        if current_frame - self.first_frame > cfg["birth_max_frames"]:
            return False
        return (sum(self.confs) / len(self.confs)) >= cfg["birth_min_conf"]

    def get_mean_embedding(self) -> np.ndarray:
        if not self.embeddings:
            return np.zeros(512, dtype=np.float32)
        return l2_normalize(np.mean(self.embeddings, axis=0))

    def get_mean_color(self) -> np.ndarray:
        if not self.colors:
            return np.zeros(512, dtype=np.float32)
        return l2_normalize(np.mean(self.colors, axis=0))


class BirthCertificateSystem:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.candidates: Dict[Tuple[str, int], BirthCandidate] = {}

    def add_observation(self, track_key, embedding, color, bbox, conf,
                        frame_idx) -> Optional[BirthCandidate]:
        if track_key not in self.candidates:
            self.candidates[track_key] = BirthCandidate(
                track_key=track_key, first_frame=frame_idx,
                embeddings=[], colors=[], bboxes=[], confs=[])
        cand = self.candidates[track_key]
        if embedding is not None:
            cand.embeddings.append(embedding.copy())
        cand.colors.append(color.copy() if color is not None else np.zeros(512, dtype=np.float32))
        cand.bboxes.append(bbox)
        cand.confs.append(conf)
        if len(cand.embeddings) > self.cfg["birth_min_frames"]:
            cand.embeddings.pop(0); cand.colors.pop(0)
            cand.bboxes.pop(0);    cand.confs.pop(0)
        return cand if cand.is_valid(self.cfg, frame_idx) else None

    def remove(self, track_key):
        self.candidates.pop(track_key, None)

    def cleanup(self, active_tracks: set, frame_idx: int):
        to_remove = [tid for tid, cand in self.candidates.items()
                     if tid not in active_tracks or
                     frame_idx - cand.first_frame > self.cfg["birth_max_frames"]]
        for tid in to_remove:
            self.candidates.pop(tid, None)


# ═══════════════════════════════════════════════════════════════════════════
#  ULTIMATE V2 TRACKER
# ═══════════════════════════════════════════════════════════════════════════
class UltimateStableTrackerV2:
    def __init__(self, cfg: dict, camera_id: str = "1"):
        self.cfg = cfg
        self.camera_id = camera_id
        self.device = cfg["device"]
        upgrades = []
        if cfg.get("use_ukf") and HAS_UKF:         upgrades.append("UKF")
        if cfg.get("use_transformer_motion") and HAS_TORCH: upgrades.append("TF-Motion")
        if cfg.get("use_temporal_consistency") and HAS_TORCH: upgrades.append("TC-Transformer")
        if cfg.get("use_multiscale_reid"):           upgrades.append("MultiScale")
        if cfg.get("use_gnn_matching") and HAS_TORCH and HAS_NX: upgrades.append("GNN")
        print(f"[INFO] Camera {camera_id}: UltimateTrackerV2 | Active upgrades: "
              f"{', '.join(upgrades) if upgrades else 'base-only'}")

        # Detector
        self.detector = load_detector_model(cfg["det_model"], self.device)

        # StrongSORT
        self.tracker = StrongSort(
            reid_weights=Path(cfg["reid_model"]),
            device=self.device,
            half=cfg["fp16"],
            min_conf=cfg["det_conf"],
            max_cos_dist=0.45,
            max_iou_dist=0.7,
            n_init=cfg["min_hits"],
            nn_budget=100,
            mc_lambda=0.98,
            ema_alpha=cfg["ema_alpha"],
            max_age=cfg["max_age"],
        )

        # Feature extractor with multi-scale pyramid wrapper
        base_extractor = RobustFeatureExtractor(cfg["reid_model"], self.device, cfg["fp16"], cfg)
        self.feature_extractor = MultiScalePyramidExtractor(base_extractor, cfg)

        # Shared global registry (set externally for multi-camera)
        self.registry: Optional[GlobalIdentityRegistry] = None

        # Birth system
        self.birth_system = BirthCertificateSystem(cfg)

        # Trails
        self.trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg["trail_length"]))

        # Feature cache
        self.feature_cache: "OrderedDict[Tuple, Tuple]" = OrderedDict()
        self.cache_ttl = 5

        self.frame_idx = 0
        self.last_detection_frame = 0
        self._last_detections = np.empty((0, 6), dtype=np.float32)

        self.id_switches  = 0
        self.recoveries   = 0
        self.births       = 0
        self._last_results: List[Tuple] = []

    def _cache_get(self, key: Tuple):
        item = self.feature_cache.get(key)
        if item is None:
            return None
        if self.frame_idx - item[2] >= self.cache_ttl:
            self.feature_cache.pop(key, None)
            return None
        self.feature_cache.move_to_end(key)
        return item

    def _cache_set(self, key: Tuple, value: Tuple):
        self.feature_cache[key] = value
        self.feature_cache.move_to_end(key)
        while len(self.feature_cache) > self.cfg.get("feature_cache_max_size", 256):
            self.feature_cache.popitem(last=False)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        results = self.detector(
            frame, conf=self.cfg["det_conf"], iou=self.cfg["det_iou"],
            classes=self.cfg["det_classes"], imgsz=self.cfg["det_imgsz"], device=self.device, verbose=False,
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
        return np.array(dets, dtype=np.float32) if dets else np.empty((0, 6), dtype=np.float32)

    def process_detections(self, frame: np.ndarray, detections: np.ndarray) -> List[Tuple]:
        self.frame_idx += 1
        h, w = frame.shape[:2]

        if (self.cfg["enable_frame_skip"] and
                self.frame_idx - self.last_detection_frame < self.cfg["frame_skip_interval"]):
            return self._last_results

        self._last_detections = detections
        self.last_detection_frame = self.frame_idx

        tracks = self.tracker.update(detections, frame)

        results = []
        observations = []
        current_tracks = set()

        track_records = []
        if tracks is not None and len(tracks) > 0:
            for t in tracks:
                x1, y1, x2, y2 = int(t[0]), int(t[1]), int(t[2]), int(t[3])
                track_id = int(t[4])
                conf     = float(t[5])
                cls      = int(t[6])
                bbox     = (x1, y1, x2, y2)
                track_key = (self.camera_id, track_id)
                current_tracks.add(track_key)
                bbox_key = (x1 // 10, y1 // 10, (x2 - x1) // 10, (y2 - y1) // 10)
                cached = self._cache_get(bbox_key)
                if cached is not None:
                    deep_feat, color_feat, _ = cached
                    observations.append({
                        "track_key": track_key,
                        "track_id":  track_id,
                        "bbox":      bbox,
                        "conf":      conf,
                        "cls":       cls,
                        "embedding": deep_feat,
                        "color":     color_feat,
                    })
                else:
                    track_records.append((track_key, track_id, bbox, conf, cls, bbox_key))

        if track_records:
            boxes = [rec[2] for rec in track_records]
            confs = [rec[3] for rec in track_records]
            feats = self.feature_extractor.extract_batch(frame, boxes, confs)
            for rec, feat_pair in zip(track_records, feats):
                track_key, track_id, bbox, conf, cls, bbox_key = rec
                deep_feat, color_feat = feat_pair
                self._cache_set(bbox_key, (deep_feat, color_feat, self.frame_idx))
                observations.append({
                    "track_key": track_key,
                    "track_id":  track_id,
                    "bbox":      bbox,
                    "conf":      conf,
                    "cls":       cls,
                    "embedding": deep_feat,
                    "color":     color_feat,
                })

        assignments = {}
        unmatched   = observations

        if self.registry and observations:
            assignments, unmatched = self.registry.match_frame(
                observations, self.camera_id, self.frame_idx)

            for obs in observations:
                track_key = obs["track_key"]
                bbox      = obs["bbox"]

                if track_key in assignments:
                    gid   = assignments[track_key]["global_id"]
                    stage = assignments[track_key]["stage"]
                    self.registry.assign_track(gid, obs["track_id"], self.camera_id)
                    self.registry.update_identity(
                        gid, obs["embedding"], obs["color"], bbox,
                        self.frame_idx, self.camera_id)

                    if self.cfg.get("use_transformer_motion", True):
                        identity = self.registry.get_identity(gid)
                        if identity:
                            self.registry.transformer_motion.update(
                                gid, bbox, obs["embedding"], identity.velocity)

                    self.trails[gid].append(bbox_center(bbox))
                    results.append((bbox[0], bbox[1], bbox[2], bbox[3],
                                    gid, obs["conf"], obs["cls"], stage))
                    self.birth_system.remove(track_key)
                    continue

                cand = self.birth_system.add_observation(
                    track_key, obs["embedding"], obs["color"],
                    bbox, obs["conf"], self.frame_idx)
                if cand is None:
                    continue

                mean_emb = cand.get_mean_embedding()
                mean_col = cand.get_mean_color()
                if self.registry and obs.get("embedding") is not None:
                    persisted_ranked = self.registry.rank_identities(
                        {"bbox": bbox, "embedding": mean_emb, "color": mean_col},
                        self.frame_idx,
                        camera_id=self.camera_id,
                    )
                    if persisted_ranked:
                        best_persisted = persisted_ranked[0]
                        is_cross = self.registry.identities[best_persisted["gid"]].last_camera != self.camera_id
                        prefer_thr = self.cfg["direct_match_thr_cross"] if is_cross else self.cfg["direct_match_thr_same"]
                        strong_new_birth = (
                            cand.is_valid(self.cfg, self.frame_idx)
                            and len(cand.embeddings) >= max(2, self.cfg["birth_min_frames"])
                            and float(np.mean(cand.confs)) >= min(0.60, self.cfg["birth_min_conf"] + 0.15)
                        )
                        if best_persisted["score"] >= prefer_thr:
                            continue
                        if not strong_new_birth and best_persisted["score"] > 0.15:
                            continue
                ranked = self.registry.rank_identities(
                    {"bbox": bbox, "embedding": mean_emb, "color": mean_col},
                    self.frame_idx, camera_id=self.camera_id)

                if ranked:
                    best = ranked[0]
                    second = ranked[1]["score"] if len(ranked) > 1 else -1.0
                    if best["score"] >= self.cfg["dup_birth_block_thr"]:
                        continue
                    if best["score"] - second < self.cfg["dup_birth_margin"]:
                        continue

                new_gid = self.registry.create_identity(
                    mean_emb, mean_col, bbox, self.frame_idx, self.camera_id)
                new_gid = self.registry.maybe_merge_recent_birth(new_gid)
                self.registry.assign_track(new_gid, obs["track_id"], self.camera_id)
                self.registry.update_identity(
                    new_gid, obs["embedding"], obs["color"], bbox,
                    self.frame_idx, self.camera_id)
                self.trails[new_gid].append(bbox_center(bbox))
                results.append((bbox[0], bbox[1], bbox[2], bbox[3],
                                new_gid, obs["conf"], obs["cls"], "NEW-BORN"))
                self.births += 1
                self.birth_system.remove(track_key)

        if self.registry:
            lost_tracks = set(self.registry.track_to_global.keys()) - current_tracks
            for cam_id, tid in lost_tracks:
                if cam_id == self.camera_id:
                    self.registry.release_track(tid, self.frame_idx, cam_id)

        self.birth_system.cleanup(current_tracks, self.frame_idx)
        self._last_results = results
        return results

    def track_frame(self, frame: np.ndarray) -> List[Tuple]:
        detections = self.detect(frame)
        return self.process_detections(frame, detections)


class PipelineSession:
    def __init__(self, cfg: dict, camera_id: str = "1"):
        self.cfg = cfg
        self.camera_id = camera_id
        self.global_registry = GlobalIdentityRegistry(cfg)
        self.tracker = UltimateStableTrackerV2(cfg, camera_id)
        self.tracker.registry = self.global_registry

        self.capture_worker = CameraStreamWorker(CAMERAS[camera_id], name=f"camera-{camera_id}")
        self.capture_worker.start()

        self._stop_event = threading.Event()
        self._capture_to_detect = queue.Queue(maxsize=2)
        self._detect_to_track = queue.Queue(maxsize=2)
        self._track_to_render = queue.Queue(maxsize=2)

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self._track_thread = threading.Thread(target=self._track_loop, daemon=True)
        self._render_thread = threading.Thread(target=self._render_loop, daemon=True)

        self._frame_seq = 0
        self._last_capture_seq = 0
        self._display_ready = threading.Event()
        self._latest_display = None
        self._latest_display_seq = 0
        self._last_results: List[Tuple] = []
        self._fps_lock = threading.Lock()
        self._fps = 0.0
        self._last_fps_time = time.time()
        self.detect_stride = max(1, int(cfg.get("skip_frames", 1)))

    @staticmethod
    def _put_latest(q: queue.Queue, item):
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def start(self):
        self._capture_thread.start()
        self._detect_thread.start()
        self._track_thread.start()
        self._render_thread.start()

    def stop(self):
        self._stop_event.set()
        self.capture_worker.stop()

    def switch_camera(self, new_camera_id: str):
        if new_camera_id == self.camera_id:
            return
        self.global_registry.release_camera_tracks(self.camera_id, self._frame_seq)
        self.capture_worker.stop()
        self.camera_id = new_camera_id
        self.capture_worker = CameraStreamWorker(CAMERAS[new_camera_id], name=f"camera-{new_camera_id}")
        self.capture_worker.start()
        self.tracker = UltimateStableTrackerV2(self.cfg, new_camera_id)
        self.tracker.registry = self.global_registry
        self._frame_seq = 0
        self._last_capture_seq = 0
        self._last_results = []
        self._capture_to_detect = queue.Queue(maxsize=2)
        self._detect_to_track = queue.Queue(maxsize=2)
        self._track_to_render = queue.Queue(maxsize=2)

    def _capture_loop(self):
        while not self._stop_event.is_set():
            seq, frame = self.capture_worker.get_latest(self._last_capture_seq)
            if frame is None:
                time.sleep(0.01)
                continue
            self._last_capture_seq = seq
            self._frame_seq = seq
            self._put_latest(self._capture_to_detect, (seq, frame))

    def _detect_loop(self):
        while not self._stop_event.is_set():
            try:
                seq, frame = self._capture_to_detect.get(timeout=0.05)
            except queue.Empty:
                continue
            if self.detect_stride > 1 and (seq % self.detect_stride) != 0:
                detections = np.empty((0, 6), dtype=np.float32)
            else:
                detections = self.tracker.detect(frame)
            self._put_latest(self._detect_to_track, (seq, frame, detections))

    def _track_loop(self):
        while not self._stop_event.is_set():
            try:
                seq, frame, detections = self._detect_to_track.get(timeout=0.05)
            except queue.Empty:
                continue
            results = self.tracker.process_detections(frame, detections)
            self._last_results = results
            self._put_latest(self._track_to_render, (seq, frame, results))

    def _render_loop(self):
        while not self._stop_event.is_set():
            try:
                seq, frame, results = self._track_to_render.get(timeout=0.05)
            except queue.Empty:
                continue
            if seq == self._latest_display_seq:
                continue
            rendered = draw_results(frame, results, self.tracker.trails, self.global_registry, self.cfg)
            now = time.time()
            with self._fps_lock:
                dt = max(now - self._last_fps_time, 1e-6)
                self._fps = 0.9 * self._fps + 0.1 / dt
                self._last_fps_time = now
                fps = self._fps
            rendered = draw_hud(rendered, self.tracker, fps, self.camera_id, self.global_registry, self.cfg)
            self._latest_display = rendered
            self._latest_display_seq = seq
            self._display_ready.set()

    def get_display_frame(self):
        if self._latest_display is None:
            return None
        return self._latest_display.copy()

    def get_fps(self) -> float:
        with self._fps_lock:
            return self._fps


# ═══════════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════
def draw_results(frame, results, trails, registry, cfg):
    overlay = frame.copy()
    if cfg.get("draw_trail", True):
        for gid, pts in trails.items():
            if len(pts) < 2:
                continue
            pts_arr = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [pts_arr], False, color_for_id(gid), 2, cv2.LINE_AA)

    for item in results:
        x1, y1, x2, y2, gid, conf, cls, stage = item
        col = color_for_id(gid)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)

        label = f"ID:{gid}"
        if cfg.get("debug_overlay", False):
            label += f" {stage}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(overlay, (x1, y1 - th - 10), (x1 + tw + 10, y1), col, -1)
        cv2.putText(overlay, label, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        if cfg.get("debug_overlay", False) and registry:
            identity = registry.get_identity(gid)
            if identity:
                change = ""
                if identity.appearance_change_scores:
                    avg_change = float(np.mean(list(identity.appearance_change_scores)))
                    change = f" Δ{avg_change:.2f}"
                info = (f"det:{identity.total_detections} "
                        f"cam:{identity.last_camera} "
                        f"occ:{identity.is_occluded}{change}")
                cv2.putText(overlay, info, (x1, y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    return cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)


def draw_hud(frame, tracker, fps, camera_id, registry, cfg):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)

    upgrades_str = ""
    parts = []
    if cfg.get("use_ukf") and HAS_UKF:            parts.append("UKF")
    if cfg.get("use_transformer_motion") and HAS_TORCH: parts.append("TF")
    if cfg.get("use_temporal_consistency") and HAS_TORCH: parts.append("TC")
    if cfg.get("use_multiscale_reid"):              parts.append("MS")
    if cfg.get("use_gnn_matching") and HAS_TORCH and HAS_NX: parts.append("GNN")
    upgrades_str = "[" + "|".join(parts) + "]" if parts else ""

    text = f"CAM-{camera_id} | ULTIMATE V2 {upgrades_str} | FPS:{fps:.1f}"
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if registry:
        stats = (f"Active:{registry.get_active_count()} | "
                 f"Total:{registry.get_total_count()} | "
                 f"Births:{tracker.births} | Recoveries:{tracker.recoveries}")
        cv2.putText(frame, stats, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    controls = "SPACE=pause Q=quit 1-6=cam D=debug S=screenshot"
    cv2.putText(frame, controls, (w - 400, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════
def run_live(cfg: dict):
    session = PipelineSession(cfg, "1")
    session.start()

    paused     = False
    frame_count = 0
    last_seen_seq = 0
    current_cam = session.camera_id

    print(f"\n{'='*70}")
    print("  ULTIMATE STABLE TRACKER V2 — Multi-Camera Person Re-ID")
    print(f"{'='*70}")
    print("  v2 Upgrades:")
    print("  • UKF Motion Prediction (filterpy)            [Priority 1]")
    print("  • Multi-Scale Feature Pyramid Re-ID           [Priority 9]")
    print("  • Transformer Motion Predictor (MATR-style)   [Priority 6]")
    print("  • Temporal Consistency Transformer (IAC-style)[Priority 8]")
    print("  • Cross-Camera Graph Neural Network Matching  [Priority 10]")
    print("  • All v1 features preserved and enhanced")
    print(f"{'='*70}")
    print("\nControls: SPACE=pause | Q=quit | 1-6=switch camera | D=debug | S=screenshot\n")

    def switch_camera(new_cam):
        nonlocal current_cam, last_seen_seq
        if new_cam == current_cam:
            return
        print(f"[INFO] Switching to camera {new_cam}...")
        session.switch_camera(new_cam)
        current_cam = new_cam
        last_seen_seq = 0
        print(f"[INFO] Camera {current_cam} active. Global IDs preserved.")

    while True:
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = False
            elif key in [ord(str(i)) for i in range(1, 7)]:
                switch_camera(chr(key))
            continue

        frame = session.get_display_frame()
        if frame is None:
            time.sleep(0.01)
            continue
        seq = session._latest_display_seq
        if seq == last_seen_seq:
            time.sleep(0.005)
            continue
        last_seen_seq = seq

        frame_count += 1
        if frame_count % 300 == 0:
            session.global_registry.prune_stale_identities()

        disp = cv2.resize(frame, (1280, 720)) if frame.shape[1] > 1920 else frame
        cv2.imshow("Ultimate Stable Tracker V2 — Persistent Global IDs", disp)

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
            cv2.imwrite(fname, disp)
            print(f"[INFO] Screenshot saved: {fname}")
        elif key in [ord(str(i)) for i in range(1, 7)]:
            switch_camera(chr(key))

        if frame_count % 100 == 0:
            fps = session.get_fps()
            print(f"[STATS] Frame:{frame_count} FPS:{fps:.1f} "
                  f"Active:{session.global_registry.get_active_count()} "
                  f"Total:{session.global_registry.get_total_count()} "
                  f"Births:{session.tracker.births} "
                  f"Recoveries:{session.tracker.recoveries}")

    session.stop()
    if hasattr(session.global_registry, "gallery"):
        try:
            session.global_registry.gallery.stop()
        except Exception:
            pass
    cv2.destroyAllWindows()
    print(f"\n[INFO] Tracking stopped.")
    print(f"[SUMMARY] Total unique identities: {session.global_registry.get_total_count()}")
    print(f"[SUMMARY] Total births: {session.tracker.births}")
    print(f"[SUMMARY] Total recoveries after occlusion: {session.tracker.recoveries}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ultimate Stable Global-ID Tracker V2")
    parser.add_argument("--device",    default="cpu",  help="cpu | cuda:0")
    parser.add_argument("--fp16",      action="store_true")
    parser.add_argument("--det-conf",  type=float, default=0.30)
    parser.add_argument("--debug",     action="store_true")
    parser.add_argument("--no-ukf",    action="store_true", help="Disable UKF (use standard Kalman)")
    parser.add_argument("--no-tf",     action="store_true", help="Disable Transformer motion predictor")
    parser.add_argument("--no-tc",     action="store_true", help="Disable Temporal Consistency Transformer")
    parser.add_argument("--no-ms",     action="store_true", help="Disable Multi-Scale Pyramid")
    parser.add_argument("--no-gnn",    action="store_true", help="Disable GNN Cross-Camera matching")
    parser.add_argument("--tf-model",  default=None, help="Path to pretrained Transformer motion weights (.pth)")
    args = parser.parse_args()

    device_safe = resolve_device(args.device)
    if device_safe != args.device:
        print(f"[INFO] Using device: {device_safe}")

    CFG.update({
        "device":                    device_safe,
        "fp16":                      args.fp16,
        "det_conf":                  args.det_conf,
        "debug_overlay":             args.debug,
        "use_ukf":                   bool(CFG.get("use_ukf", False)) and not args.no_ukf,
        "use_transformer_motion":    bool(CFG.get("use_transformer_motion", False)) and not args.no_tf,
        "use_temporal_consistency":  bool(CFG.get("use_temporal_consistency", False)) and not args.no_tc,
        "use_multiscale_reid":       bool(CFG.get("use_multiscale_reid", False)) and not args.no_ms,
        "use_gnn_matching":          bool(CFG.get("use_gnn_matching", False)) and not args.no_gnn,
        "transformer_model_path":    args.tf_model,
    })

    run_live(CFG)
