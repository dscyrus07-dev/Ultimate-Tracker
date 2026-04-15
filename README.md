# Ultimate Stable Tracker V2 — Deep Dive

---

## What It Does

Multi-camera person tracker that assigns a **persistent global ID** to each person across 6 RTSP cameras. A person leaving camera 1 and walking into camera 3 keeps the same ID.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Detection | YOLOv8 (custom `yolo26s.pt`) |

| Per-Camera Tracking | StrongSORT (boxmot) |

| Appearance Features | OSNet-x1.0 (ReID) |

| Motion Prediction | UKF (filterpy) + Transformer |

| Cross-Camera Matching | Hungarian algorithm + GNN |

| Persistence | Custom protobuf binary files |

---

## Architecture Overview

```
RTSP Camera Feed
      │
      ▼
  YOLO Detector  ──►  raw bounding boxes + confidence
      │
      ▼
  StrongSORT     ──►  per-frame track IDs (local, resets on camera switch)
      │
      ▼
  Feature Extractor  ──►  deep embed (OSNet) + color histogram (HSV)
      │
      ▼
  Global Registry    ──►  match track → PersonIdentity → global ID
      │
      ▼
  Draw + Display
  
```

---

## Core Components

### 1. `CFG` — Configuration Dict
Single dict controlling every threshold, weight, and toggle. Key groups:

- **Detection** — confidence, IOU, image size, YOLO model path
- **Tracker** — StrongSORT params (max_age, min_hits, IOU threshold)
- **Re-ID Gallery** — EMA alpha, cosine thresholds (same-cam vs cross-cam), match stages
- **Motion** — UKF noise params, transformer model path
- **Birth System** — how many frames before a new person gets a global ID
- **Upgrades** — feature flags for each v2 module (UKF, transformer, GNN, etc.)

---

### 2. `PersonIdentity` — Data Model
One instance per globally tracked person. Stores:

- `seed_embedding` — first-seen OSNet feature vector (frozen reference)
- `ema_embedding` — exponential moving average, updated each detection
- `viewpoint_bank` — rolling deque of up to 25 embeddings from different poses/cameras
- `color_signature` — HSV histogram for quick rejection
- `ukf_filter` — motion state (position + velocity)
- `velocity`, `last_bbox`, `last_center` — spatial state
- `birth_camera`, `last_camera` — camera tracking for cross-cam logic
- `lock_until_frame` — prevents reassignment after a fresh birth
- `appearance_change_scores` — output from temporal consistency module

---

### 3. `GlobalIdentityRegistry` — The Brain
Manages all `PersonIdentity` objects and drives matching.

**Key methods:**

`match_frame(observations, camera_id, frame_idx)`
- Builds a score matrix: each observation × each candidate identity
- Runs Hungarian assignment on `1 - score`
- Returns `assignments` (track_key → global_id) and `unmatched` observations

`_score_identity(identity, obs, frame_idx, camera_id)`
Returns a blended float score:
```
score = 0.60 × appearance
      + 0.30 × motion
      + 0.10 × IOU
      + 0.10 × temporal_decay
```
Cross-camera observations go through GNN boost and transition probability check first.

`create_identity(...)` — allocates new global ID, saves to disk  
`update_identity(...)` — updates EMA, viewpoint bank, UKF, color sig  
`release_track(...)` — marks identity as occluded when track is lost

---

### 4. `RobustFeatureExtractor` + `MultiScalePyramidExtractor`

**Base extractor** crops the person bbox, runs it through OSNet, returns:
- `deep_feat` — 512-dim L2-normalized vector
- `color_feat` — 512-dim HSV histogram

**Multi-scale wrapper** runs the base extractor at scales `[1.0, 0.75, 0.5]` of the bbox, then **concatenates** the three deep features into a single longer vector. Helps with:
- Partially occluded detections (smaller scale catches upper body only)
- Distance variation (closer = larger crop, further = scaled down)

---

### 5. UKF Motion Prediction

Replaces standard linear Kalman with **Unscented Kalman Filter** for nonlinear motion.

State vector: `[cx, cy, vx, vy]`

Each `PersonIdentity` holds a `ukf_filter` tuple `("ukf"|"cv2", filter_object)`.

- `ukf_predict()` — called when scoring unmatched identities to get expected position
- `ukf_correct()` — called after successful match to update state

Falls back to `cv2.KalmanFilter` if `filterpy` is not installed.

---

### 6. Transformer Motion Predictor

`TransformerMotionPredictor` — a small transformer encoder that learns motion patterns from history.

Input per step: `[cx, cy, w, h, vx, vy]` + 512-dim OSNet embedding  
Output: `[Δcx, Δcy, Δw, Δh]` bbox delta + `[vx, vy]` velocity

`TransformerMotionManager` keeps a sliding window (default 8 frames) of spatial + appearance history per identity, runs inference, applies delta to predict next bbox.

Used as a **soft supplement** to UKF — not a hard replacement. Weights untrained by default (random init), so it starts as a weak predictor and improves if you train it.

---

### 7. Temporal Consistency Transformer

`TemporalConsistencyModule` — multi-head self-attention over the last N embedding observations.

Purpose: decide whether a new embedding represents a **real appearance change** (lighting, pose) vs. a **noisy measurement** (partial detection, blur).

Output:
- `consistent_emb` — gated blend of current + history-attended features
- `change_score` — 0 = stable appearance, 1 = changed

`TemporalConsistencyManager` wraps this and handles per-identity history. The consistent embedding replaces raw OSNet output before it goes into EMA.

Falls back to plain EMA blend if PyTorch is not available.

---

### 8. Cross-Camera Graph Matcher

`CrossCameraGNN` — two-layer graph conv network operating over a mini-graph where nodes = (query + gallery identities) and edges = camera-topology weights.

`CrossCameraGraphMatcher` does three things:

1. **Transition feasibility check** — blocks impossible camera hops (e.g., camera 1 → camera 6 in 2 seconds)
2. **Transition probability** — Gaussian probability over expected travel time between camera pairs (learned from observations)
3. **GNN re-rank** — runs all candidate embeddings through the GNN to get topology-aware similarity scores, blended into the final score matrix

Camera adjacency and expected travel times are configured in `CFG["camera_adjacency"]`.

---

### 9. Birth Certificate System

New detections don't get a global ID immediately. They enter a **birth pipeline**:

1. `BirthCandidate` accumulates N frames of embeddings, colors, bboxes, confidences
2. Once `birth_min_frames` met and mean confidence ≥ `birth_min_conf`, candidate is **valid**
3. Registry checks if any existing identity already matches → if yes, suppress birth
4. Otherwise → `create_identity()` is called, new global ID allocated

This prevents ID explosion from brief noise detections.

---

### 10. `PersonEmbeddingCodec` + `PersistentEmbeddingGallery`

Custom hand-rolled protobuf encoder/decoder (no `.proto` file needed).

Each identity serialized to `identity_{gid}.pb` binary file. Survives app restart — all identities reload on startup.

Encodes: embeddings as float32 arrays, strings as UTF-8, scalars as varints, timestamps as float64.

---

## Matching Pipeline — Step by Step

```
Frame arrives
    │
    ├─ 1. YOLO detect → bboxes
    ├─ 2. StrongSORT update → local track IDs
    ├─ 3. OSNet + MultiScale → deep + color features per track
    ├─ 4. registry.match_frame()
    │       ├─ Build candidate list (identities seen in last 300 frames)
    │       ├─ For each obs × candidate: _score_identity()
    │       │       ├─ Cross-cam transition feasibility check
    │       │       ├─ Appearance score (seed + EMA + viewpoint bank, top-7 weighted)
    │       │       ├─ Motion score (UKF predicted center vs observed center, Gaussian)
    │       │       ├─ IOU score (predicted bbox vs observed bbox)
    │       │       ├─ Temporal decay (exponential falloff with gap)
    │       │       └─ GNN boost (cross-cam only)
    │       └─ Hungarian assignment on cost matrix
    ├─ 5. Matched → update_identity() (EMA, viewpoint, UKF, transformer)
    ├─ 6. Unmatched → BirthCertificateSystem → maybe create_identity()
    └─ 7. Lost tracks → release_track() → mark occluded
```

---

## Multi-Stage Match Classification

After Hungarian assignment, each match is labelled with a stage for debugging:

| Stage | Condition |
|---|---|
| S1 | High IOU + small frame gap (short occlusion) |
| S2 | High cosine similarity (strong appearance match) |
| S3 | Medium cosine similarity (seed-level match) |
| S4 | Bank-level match (weakest accepted) |

Anything below `bank_cosine_thr` is rejected → goes to birth pipeline.

---

## Appearance Scoring Detail

`get_best_match_score(query_embedding, query_camera)`:

1. Score against `seed_embedding` (weighted by camera match)
2. Score against `ema_embedding`
3. Score against each viewpoint in bank (up to 25)
4. Sort descending, take top-7
5. Weighted average with linearly decaying weights `[1.0 → 0.6]`

Camera weight multipliers:
- Same camera as query → 1.0
- Last seen camera → 0.9
- Other cameras → 0.8

---

## Cross-Camera Flow

When a person moves from camera A to camera B:

1. Camera A track is lost → `release_track()` → identity marked occluded
2. Person appears on camera B → new local track
3. New track enters `match_frame()` with `camera_id="B"`
4. `_score_identity()` detects `identity.last_camera != "B"`
5. Checks `graph_matcher.is_transition_possible()` (time-based feasibility)
6. Applies `cross_camera_tau_sec` exponential decay to score
7. GNN re-rank applied using camera topology weights
8. If score passes `direct_match_thr_cross` (0.48) → matched to existing identity

---

## Feature Flags (CLI)

```bash
python app_ultimate_v2.py \
  --device cuda:0 \
  --fp16 \
  --no-ukf      # disable UKF, use standard Kalman
  --no-tf       # disable Transformer motion
  --no-tc       # disable Temporal Consistency module
  --no-ms       # disable Multi-Scale Pyramid
  --no-gnn      # disable GNN cross-camera matching
  --tf-model path/to/weights.pth   # load pretrained transformer
```

---

## Runtime Flow

```
run_live()
  ├─ Create GlobalIdentityRegistry (loads persisted identities from .pb files)
  ├─ Open RTSP stream
  ├─ Create UltimateStableTrackerV2 for current camera
  ├─ Loop:
  │     ├─ cap.read() → frame
  │     ├─ tracker.track_frame(frame) → results list
  │     ├─ draw_results() → trails + bboxes + labels
  │     ├─ draw_hud() → FPS, active count, controls
  │     └─ cv2.imshow()
  └─ Key handling: Q=quit, SPACE=pause, 1-6=switch camera, D=debug, S=screenshot
```

Camera switch preserves the global registry — all identities survive.

---

## Persistence Layer

```
X:\Ultimate Tracker\body_embedding\
  identity_1.pb
  identity_2.pb
  ...
```

Saved: every 5 detections, or on camera change, or on new identity creation.  
Loaded: at startup via `_load_persisted_identities()`.

Format: hand-written protobuf-compatible binary (field tag + wire type + value).

---

## Graceful Degradation

| Missing Package | Fallback |
|---|---|
| `filterpy` | cv2.KalmanFilter instead of UKF |
| `torch` | No Transformer, no GNN, plain EMA |
| `networkx` | No GNN graph operations |
| `scipy` | Manual cosine similarity via numpy |
| CUDA unavailable | Auto-falls back to CPU |

---

## Key Thresholds Cheat Sheet

| Param | Default | Meaning |
|---|---|---|
| `direct_match_thr_same` | 0.65 | Min score to accept same-camera match |
| `direct_match_thr_cross` | 0.48 | Min score to accept cross-camera match |
| `bank_cosine_thr_same` | 0.30 | Min appearance to not reject same-cam |
| `bank_cosine_thr_cross` | 0.22 | Min appearance to not reject cross-cam |
| `hungarian_match_thr` | 0.54 | Min score after Hungarian to accept |
| `ambiguous_margin` | 0.08 | Min gap between top-2 scores (anti-confusion) |
| `dup_birth_block_thr` | 0.48 | If existing ID scores this high, block new birth |
| `lock_after_frames` | 18 | Frames before identity is considered stable |
| `occlusion_max_frames` | 300 | How long to keep identity alive while hidden |

---