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
import base64
import json
import math
import sqlite3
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

try:
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory, timestamp_pb2
    HAS_PROTOBUF = False  # Force-disable due to API compatibility issues
except Exception:
    HAS_PROTOBUF = False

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

def clip_float_bbox(bbox, width: int, height: int):
    x1, y1, x2, y2 = bbox
    x1 = float(max(0.0, min(float(width - 1), x1)))
    y1 = float(max(0.0, min(float(height - 1), y1)))
    x2 = float(max(0.0, min(float(width), x2)))
    y2 = float(max(0.0, min(float(height), y2)))
    return x1, y1, x2, y2

def embedding_quality_score(crop: np.ndarray, has_face: bool = False) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    h, w = crop.shape[:2]
    size_score = min(1.0, (h * w) / float(256 * 128))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = min(1.0, sharpness / 500.0)
    edge = cv2.Canny(gray, 50, 150)
    edge_score = min(1.0, float(np.count_nonzero(edge)) / float(max(1, edge.size) * 0.08))
    face_bonus = 0.15 if has_face else 0.0
    return float(np.clip(0.35 * size_score + 0.35 * sharpness_score + 0.15 * edge_score + face_bonus, 0.0, 1.0))

class UKFMotionPredictor:
    """Lightweight UKF for human motion without external dependencies."""

    def __init__(self, dt: float = 1.0 / 30.0):
        self.dim_x = 6
        self.dim_z = 2
        self.dt = float(dt)
        self.x = np.zeros(self.dim_x, dtype=np.float64)
        self.P = np.eye(self.dim_x, dtype=np.float64) * 10.0
        self.Q = np.eye(self.dim_x, dtype=np.float64) * 0.03
        self.R = np.eye(self.dim_z, dtype=np.float64) * 0.5
        self.alpha = 0.1
        self.beta = 2.0
        self.kappa = -1.0
        self._build_weights()

    def _build_weights(self):
        lam = self.alpha ** 2 * (self.dim_x + self.kappa) - self.dim_x
        self.lambda_ = lam
        n = self.dim_x
        self.gamma = math.sqrt(n + lam)
        self.Wm = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)), dtype=np.float64)
        self.Wc = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)), dtype=np.float64)
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = lam / (n + lam) + (1.0 - self.alpha ** 2 + self.beta)

    def copy(self):
        other = UKFMotionPredictor(self.dt)
        other.x = self.x.copy()
        other.P = self.P.copy()
        other.Q = self.Q.copy()
        other.R = self.R.copy()
        other.alpha = self.alpha
        other.beta = self.beta
        other.kappa = self.kappa
        other._build_weights()
        return other

    def state_transition(self, x: np.ndarray, dt: float) -> np.ndarray:
        x_new = x.copy()
        x_new[0] = x[0] + x[2] * dt + 0.5 * x[4] * dt * dt
        x_new[1] = x[1] + x[3] * dt + 0.5 * x[5] * dt * dt
        x_new[2] = x[2] + x[4] * dt
        x_new[3] = x[3] + x[5] * dt
        x_new[4] = x[4]
        x_new[5] = x[5]
        return x_new

    def measurement_function(self, x: np.ndarray) -> np.ndarray:
        return np.array([x[0], x[1]], dtype=np.float64)

    def sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        n = self.dim_x
        sigma = np.zeros((2 * n + 1, n), dtype=np.float64)
        sigma[0] = x
        try:
            U = np.linalg.cholesky((n + self.lambda_) * P)
        except np.linalg.LinAlgError:
            U = np.linalg.cholesky((n + self.lambda_) * (P + np.eye(n) * 1e-6))
        for k in range(n):
            sigma[k + 1] = x + U[k]
            sigma[n + k + 1] = x - U[k]
        return sigma

    def predict(self, dt: Optional[float] = None):
        dt = self.dt if dt is None else float(dt)
        sigma = self.sigma_points(self.x, self.P)
        sigma_f = np.array([self.state_transition(sp, dt) for sp in sigma], dtype=np.float64)
        x_pred = np.sum(self.Wm[:, None] * sigma_f, axis=0)
        P_pred = self.Q.copy()
        for i, sp in enumerate(sigma_f):
            d = (sp - x_pred).reshape(-1, 1)
            P_pred += self.Wc[i] * (d @ d.T)
        self.x = x_pred
        self.P = P_pred
        return self.x[:2].copy()

    def update(self, measurement: np.ndarray):
        z = np.asarray(measurement, dtype=np.float64).reshape(self.dim_z)
        sigma = self.sigma_points(self.x, self.P)
        Z = np.array([self.measurement_function(sp) for sp in sigma], dtype=np.float64)
        z_pred = np.sum(self.Wm[:, None] * Z, axis=0)
        S = self.R.copy()
        Pxz = np.zeros((self.dim_x, self.dim_z), dtype=np.float64)
        for i in range(Z.shape[0]):
            dz = (Z[i] - z_pred).reshape(-1, 1)
            dx = (sigma[i] - self.x).reshape(-1, 1)
            S += self.Wc[i] * (dz @ dz.T)
            Pxz += self.Wc[i] * (dx @ dz.T)
        K = Pxz @ np.linalg.inv(S)
        self.x = self.x + K @ (z - z_pred)
        self.P = self.P - K @ S @ K.T

def _build_person_embedding_message():
    if not HAS_PROTOBUF:
        return None
    pool = descriptor_pool.DescriptorPool()
    file_proto = descriptor_pb2.FileDescriptorProto()
    file_proto.name = "person_embedding.proto"
    file_proto.package = "employeetracking"
    file_proto.syntax = "proto3"

    embedding_msg = file_proto.message_type.add()
    embedding_msg.name = "EmbeddingVector"
    field = embedding_msg.field.add()
    field.name = "values"
    field.number = 1
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT
    field.options.packed = True
    field = embedding_msg.field.add()
    field.name = "dimension"
    field.number = 2
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_INT32

    person_msg = file_proto.message_type.add()
    person_msg.name = "PersonEmbedding"
    def add_field(name, number, ftype, label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, type_name=""):
        fld = person_msg.field.add()
        fld.name = name
        fld.number = number
        fld.label = label
        fld.type = ftype
        if type_name:
            fld.type_name = type_name
        return fld

    add_field("global_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field("employee_id", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field("full_body_osnet", 3, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".employeetracking.EmbeddingVector")
    add_field("face_embedding", 4, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".employeetracking.EmbeddingVector")
    add_field("clip_embedding", 5, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".employeetracking.EmbeddingVector")
    add_field("quality_score", 6, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT)
    add_field("camera_id", 7, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field("frame_idx", 8, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field("viewpoint_angle", 9, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT)
    add_field("distance_from_camera", 10, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT)
    add_field("color_histogram", 11, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT, label=descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED)
    add_field("detection_count", 12, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field("avg_similarity_score", 13, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT)
    add_field("timestamp_unix", 14, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)

    db_msg = file_proto.message_type.add()
    db_msg.name = "EmployeeDatabase"
    fld = db_msg.field.add()
    fld.name = "embeddings"
    fld.number = 1
    fld.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    fld.type = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    fld.type_name = ".employeetracking.PersonEmbedding"

    pool.Add(file_proto)
    factory = message_factory.MessageFactory(pool)
    return factory.GetPrototype(pool.FindMessageTypeByName("employeetracking.PersonEmbedding")), factory.GetPrototype(pool.FindMessageTypeByName("employeetracking.EmbeddingVector"))

PERSON_EMBEDDING_MSG, EMBEDDING_VECTOR_MSG = _build_person_embedding_message() if HAS_PROTOBUF else (None, None)

class ProtobufEmbeddingStore:
    def __init__(self, db_path: str = "employee_embeddings.db"):
        self.db_path = db_path
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        conn = self._connect()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                global_id INTEGER PRIMARY KEY,
                employee_id TEXT,
                protobuf_data BLOB NOT NULL,
                quality_score REAL,
                camera_id TEXT,
                frame_idx INTEGER,
                timestamp REAL,
                full_body_hash TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_employee ON embeddings(employee_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_quality ON embeddings(quality_score)")
        conn.commit()
        conn.close()

    def _make_vector(self, emb: Optional[np.ndarray]):
        if emb is None or PERSON_EMBEDDING_MSG is None:
            return None
        vec = EMBEDDING_VECTOR_MSG()
        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        vec.values.extend(float(x) for x in arr.tolist())
        vec.dimension = int(arr.size)
        return vec

    def save_embedding(self, global_id: int, employee_id: str, payload: dict):
        if PERSON_EMBEDDING_MSG is None:
            blob = json.dumps({
                "global_id": global_id,
                "employee_id": employee_id,
                "payload": {
                    "quality_score": float(payload.get("quality_score", 0.0)),
                    "camera_id": payload.get("camera_id", ""),
                    "frame_idx": int(payload.get("frame_idx", -1)),
                    "full_body": np.asarray(payload.get("full_body"), dtype=np.float32).reshape(-1).tolist() if payload.get("full_body") is not None else [],
                    "face": np.asarray(payload.get("face"), dtype=np.float32).reshape(-1).tolist() if payload.get("face") is not None else [],
                    "clip": np.asarray(payload.get("clip"), dtype=np.float32).reshape(-1).tolist() if payload.get("clip") is not None else [],
                    "color": np.asarray(payload.get("color"), dtype=np.float32).reshape(-1).tolist() if payload.get("color") is not None else [],
                },
            }).encode("utf-8")
        else:
            msg = PERSON_EMBEDDING_MSG()
            msg.global_id = int(global_id)
            msg.employee_id = str(employee_id)
            msg.quality_score = float(payload.get("quality_score", 0.0))
            msg.camera_id = str(payload.get("camera_id", ""))
            msg.frame_idx = int(payload.get("frame_idx", -1))
            msg.viewpoint_angle = float(payload.get("viewpoint_angle", 0.0))
            msg.distance_from_camera = float(payload.get("distance_from_camera", 0.0))
            msg.detection_count = int(payload.get("detection_count", 0))
            msg.avg_similarity_score = float(payload.get("avg_similarity_score", 0.0))
            msg.timestamp_unix = float(time.time())
            if payload.get("full_body") is not None:
                msg.full_body_osnet.CopyFrom(self._make_vector(payload.get("full_body")))
            if payload.get("face") is not None:
                msg.face_embedding.CopyFrom(self._make_vector(payload.get("face")))
            if payload.get("clip") is not None:
                msg.clip_embedding.CopyFrom(self._make_vector(payload.get("clip")))
            if payload.get("color") is not None:
                msg.color_histogram.extend(float(x) for x in np.asarray(payload.get("color"), dtype=np.float32).reshape(-1).tolist())
            blob = msg.SerializeToString()

        conn = self._connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO embeddings
            (global_id, employee_id, protobuf_data, quality_score, camera_id, frame_idx, timestamp, full_body_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(global_id),
                employee_id,
                sqlite3.Binary(blob),
                float(payload.get("quality_score", 0.0)),
                str(payload.get("camera_id", "")),
                int(payload.get("frame_idx", -1)),
                float(time.time()),
                payload.get("full_body_hash", ""),
            ),
        )
        conn.commit()
        conn.close()

    def query_similar_employees(self, query_embedding: np.ndarray, top_k: int = 5, min_quality: float = 0.6):
        conn = self._connect()
        cur = conn.execute(
            "SELECT global_id, employee_id, protobuf_data, quality_score FROM embeddings WHERE quality_score >= ?",
            (float(min_quality),),
        )
        results = []
        for global_id, employee_id, blob, quality_score in cur.fetchall():
            stored = None
            if PERSON_EMBEDDING_MSG is not None:
                msg = PERSON_EMBEDDING_MSG()
                msg.ParseFromString(blob)
                if msg.HasField("full_body_osnet") and msg.full_body_osnet.values:
                    stored = np.asarray(msg.full_body_osnet.values, dtype=np.float32)
            if stored is None:
                try:
                    raw = json.loads(blob.decode("utf-8"))
                    stored = np.asarray(raw.get("payload", {}).get("full_body", []), dtype=np.float32)
                except Exception:
                    stored = None

            if stored is None or stored.size == 0:
                continue
            sim = cosine_sim(l2_normalize(query_embedding), l2_normalize(stored))
            results.append({"global_id": global_id, "employee_id": employee_id, "similarity": sim, "quality_score": float(quality_score)})
        conn.close()
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

class CameraCalibration:
    def __init__(self):
        self.homographies: Dict[str, np.ndarray] = {}

    def load(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.homographies = {
                cam_id: np.asarray(mat, dtype=np.float64)
                for cam_id, mat in data.get("homographies", {}).items()
            }
        except Exception:
            self.homographies = {}

    def save(self, path: str):
        data = {"homographies": {cam_id: mat.tolist() for cam_id, mat in self.homographies.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def image_to_world(self, camera_id: str, image_point):
        H = self.homographies.get(camera_id)
        if H is None:
            return None
        pt = np.array([float(image_point[0]), float(image_point[1]), 1.0], dtype=np.float64)
        world = H @ pt
        if abs(world[2]) < 1e-6:
            return None
        world /= world[2]
        return float(world[0]), float(world[1])

    def spatial_similarity(self, camera_a: str, point_a, camera_b: str, point_b) -> float:
        world_a = self.image_to_world(camera_a, point_a)
        world_b = self.image_to_world(camera_b, point_b)
        if world_a is None or world_b is None:
            return 0.5
        dist = float(np.linalg.norm(np.asarray(world_a) - np.asarray(world_b)))
        return float(np.exp(-(dist * dist) / (2.0 * 5.0 * 5.0)))

class AdaptiveThresholdController:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.history = deque(maxlen=30)

    def update(self, observations: List[dict]):
        for obs in observations:
            self.history.append(float(obs.get("quality_score", 0.0)))

    def apply(self, cfg: dict):
        if not cfg.get("adaptive_thresholds", False) or not self.history:
            return cfg
        avg_q = float(np.mean(np.asarray(self.history, dtype=np.float32)))
        adjusted = dict(cfg)
        if avg_q < 0.40:
            adjusted["det_conf"] = min(0.45, cfg["det_conf"] + 0.05)
            adjusted["hungarian_match_thr"] = min(0.65, cfg["hungarian_match_thr"] + 0.03)
            adjusted["employee_match_thr"] = min(0.70, cfg["employee_match_thr"] + 0.03)
        elif avg_q > 0.70:
            adjusted["det_conf"] = max(0.20, cfg["det_conf"] - 0.03)
            adjusted["hungarian_match_thr"] = max(0.45, cfg["hungarian_match_thr"] - 0.02)
            adjusted["employee_match_thr"] = max(0.50, cfg["employee_match_thr"] - 0.02)
        return adjusted

class TemporalConsistencyEnforcer:
    def __init__(self, window_size: int = 10):
        self.trajectory_buffer = defaultdict(lambda: deque(maxlen=window_size))
        self.embedding_buffer = defaultdict(lambda: deque(maxlen=5))

    def enforce_temporal_consistency(self, global_id: int, new_embedding: np.ndarray, new_position, frame_idx: int):
        traj = self.trajectory_buffer[global_id]
        if len(traj) >= 3:
            recent = list(traj)
            frames = np.array([p[0] for p in recent], dtype=np.float64)
            xs = np.array([p[1][0] for p in recent], dtype=np.float64)
            ys = np.array([p[1][1] for p in recent], dtype=np.float64)
            try:
                z_x = np.polyfit(frames, xs, 2)
                z_y = np.polyfit(frames, ys, 2)
                p_x = np.poly1d(z_x)
                p_y = np.poly1d(z_y)
                predicted = (float(p_x(frame_idx)), float(p_y(frame_idx)))
                if np.linalg.norm(np.array(new_position, dtype=np.float64) - np.array(predicted, dtype=np.float64)) > 200:
                    return False, "POSITION_JUMP"
            except Exception:
                pass
        emb_buf = self.embedding_buffer[global_id]
        if len(emb_buf) >= 3 and new_embedding is not None:
            avg_emb = l2_normalize(np.mean(np.array(list(emb_buf), dtype=np.float32), axis=0))
            if cosine_sim(l2_normalize(new_embedding), avg_emb) < 0.5:
                return False, "APPEARANCE_CHANGE"
        traj.append((frame_idx, new_position))
        if new_embedding is not None:
            emb_buf.append(l2_normalize(new_embedding))
        return True, "OK"

class EmployeeRecognitionSystem:
    def __init__(self, store: ProtobufEmbeddingStore, calibration: Optional[CameraCalibration] = None):
        self.store = store
        self.calibration = calibration or CameraCalibration()
        self.min_quality = 0.60

    def recognize(self, full_body_embedding: Optional[np.ndarray], fallback_embedding: Optional[np.ndarray] = None):
        query = full_body_embedding if full_body_embedding is not None else fallback_embedding
        if query is None:
            return None, []
        matches = self.store.query_similar_employees(query, top_k=5, min_quality=self.min_quality)
        if not matches:
            return None, []
        best = matches[0]
        if best["similarity"] < 0.55:
            return None, matches
        return best, matches

# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR — Multi-modal (OSNet + color fallback)
# ═══════════════════════════════════════════════════════════════════════════
class RobustFeatureExtractor:
    def __init__(self, model_weights: str, device: str, fp16: bool, cfg: dict):
        self.cfg = cfg
        self.device = device
        self.fp16 = fp16
        self.reid_model = None
        self.model_name = model_weights
        self.mode = "fallback"

        self._load_model(model_weights, "osnet")
        if self.reid_model is None and cfg.get("reid_model_ain"):
            self._load_model(cfg["reid_model_ain"], "osnet_ain")

        if self.reid_model is None:
            print("[WARN] FeatureExtractor: no ReID model available; using color-histogram fallback.")

    def _load_model(self, weights: str, mode: str):
        if not weights:
            return
        try:
            from boxmot import ReID
            self.reid_model = ReID(weights, device=self.device, half=self.fp16)
            self.mode = mode
            print(f"[INFO] FeatureExtractor: {mode} loaded ({weights})")
        except Exception as exc:
            print(f"[WARN] FeatureExtractor: failed to load {mode} ({weights}): {exc}")

    def _extract_deep_feature(self, crop: np.ndarray, conf: float) -> Optional[np.ndarray]:
        if self.reid_model is None:
            return None
        try:
            h, w = crop.shape[:2]
            det = np.array([[0, 0, max(1, w - 1), max(1, h - 1), conf, 0]], dtype=np.float32)
            feats = self.reid_model(crop, det)
            if feats is not None and len(feats) > 0:
                return l2_normalize(np.asarray(feats[0], dtype=np.float32))
        except Exception:
            return None
        return None

    def extract_full_body(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, conf: float = 1.0) -> dict:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clip_bbox((x1, y1, x2, y2), w, h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return {
                "full_body": None,
                "face": None,
                "clip": None,
                "color": None,
                "quality_score": 0.0,
            }

        color_feat = compute_color_histogram(frame, x1, y1, x2, y2)
        deep_feat = self._extract_deep_feature(crop, conf)
        if deep_feat is None:
            deep_feat = color_feat

        return {
            "full_body": deep_feat,
            "face": None,
            "clip": None,
            "color": color_feat,
            "quality_score": embedding_quality_score(crop, has_face=False),
        }

    def extract(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, conf: float = 1.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        payload = self.extract_full_body(frame, x1, y1, x2, y2, conf)
        return payload.get("full_body"), payload.get("color")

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
    reid_model_ain   = "osnet_ain_x1_0_msmt17.pt",
    enable_clip_fallback = False,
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
    clip_feature_weight   = 0.15,
    adaptive_thresholds   = True,
    camera_calibration_path = "camera_calibration.json",
    cross_camera_thr      = 0.58,
    show_employee_labels  = True,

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
    quality_min_score    = 0.35,            # Minimum observation quality to persist
    employee_match_thr   = 0.55,            # Minimum recognition match score
    employee_db_path     = "employee_embeddings.db",
    protobuf_store_path  = "employee_embeddings.db",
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
    employee_id: Optional[str] = None
    employee_match_score: float = 0.0
    motion_predictor: Optional[UKFMotionPredictor] = None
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
        """Initialize UKF motion predictor for nonlinear motion tracking."""
        self.motion_predictor = UKFMotionPredictor(dt=1.0 / 30.0)
        self.motion_predictor.x[0] = float(center[0])
        self.motion_predictor.x[1] = float(center[1])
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
        prev_seen_frame = self.last_seen_frame
        prev_center = self.center_history[-1] if len(self.center_history) > 0 else center
        self.last_center = center
        self.last_bbox = bbox
        self.last_seen_frame = frame_idx
        self.total_detections += 1
        
        if len(self.center_history) > 0 and frame_idx % 2 == 0:
            dt = max(1, frame_idx - prev_seen_frame)
            if dt > 0:
                self.velocity = (
                    (center[0] - prev_center[0]) / dt,
                    (center[1] - prev_center[1]) / dt,
                )

        
        self.center_history.append(center)
        
        if not self.kalman_initialized:
            self._init_kalman(center)
        elif frame_idx % 2 == 0 and self.motion_predictor is not None:
            measurement = np.array([center[0], center[1]], dtype=np.float64)
            try:
                self.motion_predictor.update(measurement)
            except Exception:
                self._init_kalman(center)

    def predicted_center(self, gap_frames: int = 1) -> Tuple[float, float]:
        if self.motion_predictor is None or not self.kalman_initialized:
            return self.last_center

        try:
            temp = self.motion_predictor.copy()
            for _ in range(max(1, gap_frames)):
                temp.predict()
            return float(temp.x[0]), float(temp.x[1])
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
                                  quality_score: float,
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
        fused *= float(np.clip(0.5 + 0.5 * quality_score, 0.0, 1.0))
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
        self.calibration = CameraCalibration()
        if cfg.get("camera_calibration_path"):
            self.calibration.load(cfg["camera_calibration_path"])
        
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
                employee_id=None,
                employee_match_score=0.0,
            )
            
            self.identities[gid] = identity
            print(f"[NEW-ID] gid={gid:3d} camera={camera_id} frame={frame_idx} "
                  f"pos=({bbox_center(bbox)[0]:.0f},{bbox_center(bbox)[1]:.0f})")
            return gid

    def get_active_count(self) -> int:
        return sum(1 for identity in self.identities.values() if identity.active_track_id is not None)

    def get_total_count(self) -> int:
        return len(self.identities)
    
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

            appearance = identity.compute_fused_similarity(query_embedding, query_color, 1.0, self.cfg)
            predicted_bbox = identity.predict_bbox(max(gap, 1))
            iou = bbox_iou(query_bbox, predicted_bbox)
            motion = identity.motion_similarity(query_bbox, max(gap, 1), self.cfg["motion_sigma_px"])

            # Score formula:
            # S = wa * appearance + wi * IoU + wm * motion
            score = (
                self.cfg["appearance_weight"] * appearance
                + self.cfg["motion_weight"] * motion
                + self.cfg["iou_weight"] * iou
            )

            # Strongly penalize active identities that are still live elsewhere.
            if identity.active_track_id is not None:
                score -= 0.20

            if identity.last_track_key is not None and query_bbox is not None:
                prev_cam = identity.last_track_key[0]
                curr_cam = "1"  # Assuming only one camera for now
                if prev_cam != curr_cam:
                    spatial_sim = self.calibration.spatial_similarity(prev_cam, predicted_bbox[:2], curr_cam, query_bbox[:2])
                    score += 0.10 * spatial_sim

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
        quality = float(obs.get("quality_score", 0.0))
        bbox = obs["bbox"]

        appearance = identity.compute_fused_similarity(embedding, color, quality, self.cfg)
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

        if identity.last_track_key is not None and obs.get("track_key") is not None:
            prev_cam = identity.last_track_key[0]
            curr_cam = obs["track_key"][0]
            if prev_cam != curr_cam:
                spatial_sim = self.calibration.spatial_similarity(prev_cam, predicted_bbox[:2], curr_cam, bbox[:2])
                score += 0.10 * spatial_sim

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
        meta = [[None for _ in candidate_ids] for _ in observations]
        for i, obs in enumerate(observations):
            for j, gid in enumerate(candidate_ids):
                identity = self.identities[gid]
                pair_score, appearance, iou, motion, temporal, gap = self._score_identity(identity, obs, frame_idx)

                # Strong gating against stealing a stable live identity.
                if identity.lock_until_frame >= frame_idx and identity.active_track_id is not None:
                    if appearance < self.cfg["lock_cosine_thr"]:
                        pair_score -= 0.25

                score[i, j] = pair_score
                meta[i][j] = {
                    "appearance": appearance,
                    "iou": iou,
                    "motion": motion,
                    "temporal": temporal,
                    "gap": gap,
                }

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

            pair_meta = meta[r][c] or {}
            appearance = float(pair_meta.get("appearance", 0.0))
            iou = float(pair_meta.get("iou", 0.0))
            gap = int(pair_meta.get("gap", 0))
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
                                                  1.0,
                                                  self.cfg)
            )
            if identity.total_detections >= self.cfg["lock_after_frames"]:
                identity.lock_until_frame = max(identity.lock_until_frame, frame_idx + 10)
    
    def get_identity(self, global_id: int) -> Optional[PersonIdentity]:
        return self.identities.get(global_id)
    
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
#  BIRTH CERTIFICATE SYSTEM — Track maturation before identity creation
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

    def add_observation(
        self,
        track_key: Tuple[str, int],
        embedding: np.ndarray,
        color: np.ndarray,
        bbox: Tuple,
        conf: float,
        frame_idx: int,
    ) -> Optional[BirthCandidate]:
        """Add observation to candidate. Returns candidate if ready."""
        if track_key not in self.candidates:
            self.candidates[track_key] = BirthCandidate(
                track_key=track_key,
                first_frame=frame_idx,
                embeddings=[],
                colors=[],
                bboxes=[],
                confs=[],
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
        self.camera_calibration = CameraCalibration()
        if cfg.get("camera_calibration_path"):
            self.camera_calibration.load(cfg["camera_calibration_path"])

        self.embedding_store = ProtobufEmbeddingStore(cfg.get("protobuf_store_path", "employee_embeddings.db"))
        self.employee_recognition = EmployeeRecognitionSystem(self.embedding_store, self.camera_calibration)
        
        # Feature extractor
        self.feature_extractor = RobustFeatureExtractor(
            cfg["reid_model"], self.device, cfg["fp16"], cfg
        )
        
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
        if cfg.get("camera_calibration_path"):
            self.camera_calibration.load(cfg["camera_calibration_path"])
        self.employee_recognition.calibration = self.camera_calibration
        self.temporal_enforcer = TemporalConsistencyEnforcer(window_size=12)
        self.threshold_controller = AdaptiveThresholdController(cfg)
        
        # Global identity registry (shared across cameras)
        self.registry = None  # Set externally for multi-camera
        
        # Birth certificate system
        self.birth_system = BirthCertificateSystem(cfg)
        
        # Trails for visualization
        self.trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg["trail_length"]))
        
        # OPTIMIZATION: Feature caching to avoid re-extraction
        self.feature_cache: Dict[Tuple[int, int, int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], dict, int]] = {}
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
            device=self.device,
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
                if bbox_key in self.feature_cache and self.frame_idx - self.feature_cache[bbox_key][3] < self.cache_ttl:
                    deep_feat, color_feat, payload, _ = self.feature_cache[bbox_key]
                else:
                    payload = self.feature_extractor.extract_full_body(frame, x1, y1, x2, y2, conf)
                    deep_feat = payload.get("full_body")
                    color_feat = payload.get("color")
                    self.feature_cache[bbox_key] = (deep_feat, color_feat, payload, self.frame_idx)
                
                observations.append({
                    "track_key": track_key,
                    "track_id": track_id,
                    "bbox": bbox,
                    "conf": conf,
                    "cls": cls,
                    "embedding": deep_feat,
                    "color": color_feat,
                    "quality_score": float(payload.get("quality_score", 0.0)) if isinstance(payload, dict) else 0.0,
                    "full_body_payload": payload,
                })

        self.threshold_controller.update(observations)
        self.cfg = self.threshold_controller.apply(self.cfg)
        if self.registry:
            self.registry.cfg = self.cfg
        self.employee_recognition.min_quality = max(0.30, float(self.cfg.get("quality_min_score", 0.35)))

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
                    identity = self.registry.get_identity(gid)
                    if obs.get("embedding") is not None:
                        recognized_employee, matches = self.employee_recognition.recognize(
                            obs["embedding"], obs["embedding"]
                        )
                        if identity is not None and recognized_employee is not None and recognized_employee["similarity"] >= self.cfg["employee_match_thr"]:
                            identity.employee_id = recognized_employee["employee_id"]
                            identity.employee_match_score = float(recognized_employee["similarity"])
                    self.temporal_enforcer.enforce_temporal_consistency(
                        gid, obs["embedding"], bbox_center(bbox), self.frame_idx
                    )
                    if obs.get("quality_score", 0.0) >= self.cfg["quality_min_score"]:
                        employee_label = identity.employee_id if identity and identity.employee_id else str(gid)
                        self.embedding_store.save_embedding(
                            gid,
                            employee_label,
                            {
                                "full_body": obs["embedding"],
                                "face": obs.get("full_body_payload", {}).get("face") if obs.get("full_body_payload") else None,
                                "clip": None,
                                "color": obs["color"],
                                "quality_score": obs.get("quality_score", 0.0),
                                "camera_id": self.camera_id,
                                "frame_idx": self.frame_idx,
                                "detection_count": self.registry.get_identity(gid).total_detections if self.registry.get_identity(gid) else 0,
                                "avg_similarity_score": self.registry.get_identity(gid).last_match_score if self.registry.get_identity(gid) else 0.0,
                            },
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
                new_identity = self.registry.get_identity(new_gid)
                if obs.get("embedding") is not None:
                    recognized_employee, matches = self.employee_recognition.recognize(
                        obs["embedding"], obs["embedding"]
                    )
                    if new_identity is not None and recognized_employee is not None and recognized_employee["similarity"] >= self.cfg["employee_match_thr"]:
                        new_identity.employee_id = recognized_employee["employee_id"]
                        new_identity.employee_match_score = float(recognized_employee["similarity"])
                self.temporal_enforcer.enforce_temporal_consistency(new_gid, obs["embedding"], bbox_center(bbox), self.frame_idx)
                self.trails[new_gid].append(bbox_center(bbox))
                results.append((bbox[0], bbox[1], bbox[2], bbox[3], new_gid, obs["conf"], obs["cls"], "NEW-BORN"))
                self.births += 1
                self.birth_system.remove(track_key)
                continue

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
        if cfg.get("show_employee_labels", True) and registry:
            identity = registry.get_identity(gid)
            if identity and identity.employee_id:
                label += f" | EMP:{identity.employee_id}"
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
                if identity.employee_id:
                    info += f" emp:{identity.employee_id}({identity.employee_match_score:.2f})"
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


def resolve_device(requested: str) -> str:
    """Safely resolve device string; fall back to CPU if CUDA device not available."""
    if requested.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                if ":" in requested:
                    idx = int(requested.split(":")[1])
                    if idx < torch.cuda.device_count():
                        return requested
                else:
                    return "cuda:0"
        except Exception:
            pass
        print(f"[WARN] Requested CUDA device '{requested}' not available; falling back to CPU.")
        return "cpu"
    return requested


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ultimate Stable Global-ID Tracker")
    parser.add_argument("--device", default="cpu", help="cpu | cuda:0")
    parser.add_argument("--fp16", action="store_true", help="Use FP16")
    parser.add_argument("--det-conf", type=float, default=0.30)
    parser.add_argument("--debug", action="store_true", help="Enable debug overlay")
    args = parser.parse_args()
    
    device_safe = resolve_device(args.device)
    if device_safe != args.device:
        print(f"[INFO] Using device: {device_safe}")
    
    CFG.update({
        "device": device_safe,
        "fp16": args.fp16,
        "det_conf": args.det_conf,
        "debug_overlay": args.debug,
    })
    
    run_live(CFG)