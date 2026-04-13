# Ultimate Stable-ID Tracker — Setup & Tuning Guide

## 1. Install dependencies
```bash
pip install boxmot ultralytics opencv-python numpy scipy --break-system-packages
```

## 2. Run the tracker
```bash
# Basic run (CPU)
python app_ultimate.py --video "test_video/test video 2.mp4"

# GPU (NVIDIA) – much faster
python app_ultimate.py --video "test_video/test video 2.mp4" --device cuda:0 --fp16

# Apple Silicon
python app_ultimate.py --video "test_video/test video 2.mp4" --device mps

# Headless (no window, e.g. server)
python app_ultimate.py --video "test_video/test video 2.mp4" --no-window
```

## 3. Key parameters to tune

| Parameter | Default | Effect |
|---|---|---|
| `--max-age 120` | 120 | Frames to keep a lost track alive. Raise to 180-240 if people disappear behind others for long periods |
| `--det-conf 0.25` | 0.25 | Lower → catch partial detections. Raise to 0.35 if too many false positives |
| `--skip 2` | 1 | Process every 2nd frame for 2× speed. For accuracy use 1 |
| `bank_cosine_thr` (in CFG) | 0.35 | Lower → stricter Re-ID recovery. Raise to 0.45 if IDs are NOT recovering after occlusion |
| `stage1_iou_thr` (in CFG) | 0.50 | IoU threshold for Stage 1 identity recovery (spatial matching) |
| `stage2_cos_thr` (in CFG) | 0.50 | Cosine similarity threshold for Stage 2 (mean embeddings) |
| `stage3_cos_thr` (in CFG) | 0.38 | Cosine similarity threshold for Stage 3 (seed embeddings) |
| `seed_refresh_every` (in CFG) | 10 | Refresh seed embeddings every N frames |
| `gallery_size` (in CFG) | 30 | Max embeddings stored per person in gallery |
| `ema_alpha` (in CFG) | 0.85 | Exponential moving average alpha for embedding updates |

## 4. Why IDs still switch (and fixes)

| Cause | Fix |
|---|---|
| Two people overlap for many frames | Increase `max_age` to 180 |
| People look very similar (same outfit) | Lower `bank_cosine_thr` to 0.25 |
| Fast spinning / motion blur | Set `det_imgsz=1280` in CFG (already default) |
| Person leaves frame and returns | The Global Re-ID bank handles this automatically |

## 5. Model choices

### Detector
- `yolo26s.pt` → **current default** (better accuracy than nano/small)
- `yolov8n.pt` → fastest, less accurate
- `yolov8s.pt` → balanced
- `yolov8m.pt` → most accurate, slower
- `yolov8l.pt` → most accurate, slowest

### Re-ID model
- `osnet_x1_0_msmt17.pt` → **current default** (full model, FastReID-compatible)
- `osnet_x0_25_msmt17.pt` → lightweight
- `clip_market1501.pt` → CLIP-based, very accurate but slow

## 6. Understanding the output

The terminal will print:
```
[Re-ID] track 7 → recovered global ID 2  (sim=0.847)
```
This means StrongSORT assigned track ID 7 to someone who re-entered the frame,
but the Global Re-ID bank recognized them as global person #2 and restored the original ID.

## 7. Performance expectations

| Hardware | Expected FPS on 4K video |
|---|---|
| CPU only | 1-3 FPS |
| NVIDIA GPU (RTX 3060+) | 15-25 FPS |
| NVIDIA GPU (RTX 4090) | 30+ FPS |

For real-time on CPU, use `--skip 3` and `yolo26s.pt` detector.

## 8. Why StrongSORT is the best choice for dancing

From the BoxMOT benchmark on MOT17 (measures ID stability):

| Tracker | IDF1 (ID F1 score) | ID Switches |
|---|---|---|
| ByteTrack | 79.157 | **1,265** |
| OC-SORT | 77.899 | 1,483 |
| DeepOCSORT | 80.514 | 12 |
| **StrongSORT** | **80.763** | **17** |

StrongSORT has 74× fewer ID switches than ByteTrack.

## 9. If IDs are STILL unstable

Try running with **BoostTrack** instead (new in BoxMOT, DanceTrack-optimized):
```python
# In app_ultimate.py, replace StrongSORT with:
from boxmot import BoostTrack
self.tracker = BoostTrack(
    model_weights=Path(cfg["reid_model"]),
    device=self.device,
    fp16=cfg["fp16"],
)
```
BoostTrack is specifically designed for DanceTrack scenarios (similar appearance + diverse motion).

## 10. How to create this tuning guide

This tuning guide is created by analyzing the `app_ultimate.py` configuration:

1. **Extract Configuration**: Review the `CFG` dictionary in `app_ultimate.py` to identify all tunable parameters
2. **Document Defaults**: Note the default values for each parameter in the configuration
3. **Explain Effects**: For each parameter, document how changing it affects tracking performance
4. **Test and Validate**: Run the tracker with different parameter values to understand their real-world impact
5. **Update Examples**: Ensure command-line examples match the actual script usage and file paths

The configuration in `app_ultimate.py` contains:
- Detection parameters (model, confidence, IoU, image size)
- Tracker parameters (ReID model, max age, min hits, IoU threshold)
- Global Re-ID bank parameters (cosine thresholds, gallery size, TTL)
- Identity recovery parameters (stage thresholds, seed refresh rates)
- Processing parameters (skip frames, device, FP16)
- Output parameters (video path, window display, trail drawing)

To create a custom tuning guide for your own tracker:
1. Identify all configuration parameters in your script
2. Group them logically (detection, tracking, Re-ID, processing, output)
3. Document each parameter with its default value and effect
4. Provide practical tuning advice based on real-world testing
5. Include performance expectations and model choices

## 11. Advanced Accuracy Enhancement Techniques

### 11.1 Detection Optimization
- **Increase detection image size**: Set `det_imgsz=1536` or `1920` for better small person detection
- **Lower detection confidence**: Try `--det-conf 0.15` to catch more partial/occluded detections
- **Use ensemble detection**: Run multiple YOLO models and combine results
- **Temporal smoothing**: Average detections across 3-5 frames to reduce flicker

### 11.2 Re-ID Model Upgrades
- **Use larger Re-ID models**: Upgrade to `osnet_x1_0_msmt17.pt` from lightweight versions
- **Fine-tune Re-ID model**: Train OSNet on your specific dataset for domain adaptation
- **Multi-scale Re-ID**: Extract embeddings at multiple scales and average them
- **Feature fusion**: Combine appearance features with motion features

### 11.3 Global Re-ID Bank Optimization
- **Increase gallery size**: Set `gallery_size=50` to store more embeddings per person
- **Lower cosine thresholds**: Try `bank_cosine_thr=0.25` for stricter matching
- **Enable stage 3 matching**: Ensure `stage3_cos_thr` is active for long-term identity recovery
- **Adaptive thresholds**: Dynamically adjust thresholds based on scene complexity

### 11.4 Post-Processing Enhancements
- **Enable GSI**: Gaussian Smoothed Interpolation fills ID gaps and smooths trajectories
- **Tracklet merging**: Merge short tracklets that likely belong to the same person
- **Occlusion handling**: Use Kalman filter predictions during occlusions
- **Re-identification after long gaps**: Increase `max_age` to 240 for very long occlusions

## 12. Speed Optimization Strategies

### 12.1 Hardware Acceleration
- **GPU utilization**: Use `--device cuda:0 --fp16` for 3-5x speedup on NVIDIA GPUs
- **TensorRT optimization**: Convert YOLO and Re-ID models to TensorRT for additional speedup
- **Multi-GPU processing**: Split video across multiple GPUs for parallel processing
- **Apple Silicon**: Use `--device mps` for optimized performance on M1/M2 chips

### 12.2 Frame Skipping Strategies
- **Adaptive skipping**: Use `--skip 2` for normal scenes, `--skip 1` for crowded scenes
- **Region-based processing**: Only process regions with detected persons
- **Keyframe processing**: Process every Nth frame and interpolate between them

### 12.3 Model Optimization
- **Model quantization**: Convert models to INT8 for faster inference with minimal accuracy loss
- **Model pruning**: Remove less important layers from neural networks
- **Knowledge distillation**: Train smaller models to mimic larger ones
- **ONNX optimization**: Convert PyTorch models to ONNX for better performance

### 12.4 Software Optimization
- **Multi-threading**: Use separate threads for detection, tracking, and visualization
- **Batch processing**: Process multiple frames simultaneously when possible
- **Memory pooling**: Reuse memory allocations to reduce overhead
- **JIT compilation**: Use PyTorch JIT compilation for frequently called functions

### 12.5 Configuration Tuning for Speed
```bash
# Maximum speed (lower accuracy)
python app_ultimate.py --video input.mp4 --skip 4 --det-conf 0.35 --no-window

# Balanced speed/accuracy
python app_ultimate.py --video input.mp4 --skip 2 --det-conf 0.25

# Maximum accuracy (slower)
python app_ultimate.py --video input.mp4 --skip 1 --det-conf 0.15 --det_imgsz 1536
```

## 13. Hardware-Specific Optimizations

### 13.1 NVIDIA GPU Optimization
```bash
# Enable TensorRT for maximum speed
python app_ultimate.py --video input.mp4 --device cuda:0 --fp16 --half

# Monitor GPU usage
nvidia-smi

# Set GPU memory growth to prevent OOM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 13.2 CPU Optimization
```bash
# Use all CPU cores
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Use Intel MKL for faster linear algebra
conda install mkl mkl-service

# Process in chunks for large videos
python app_ultimate.py --video input.mp4 --skip 3 --no-window
```

### 13.3 Memory Optimization
- **Reduce gallery size**: Set `gallery_size=15` to reduce memory usage
- **Limit embedding storage**: Reduce `bank_max_embeds` to 10 per person
- **Clear old embeddings**: Implement periodic cleanup of old embeddings
- **Use float16**: Store embeddings as float16 instead of float32

## 14. Advanced Configuration Options

### 14.1 Multi-Stage Identity Recovery
The system uses a 3-stage identity recovery process:

**Stage 1 (Spatial Matching)**: `stage1_iou_thr=0.50`
- Matches based on IoU with lost tracks
- Fast but less accurate
- Best for recent disappearances

**Stage 2 (Mean Embeddings)**: `stage2_cos_thr=0.50`
- Matches against mean embeddings of lost identities
- More accurate than Stage 1
- Good for medium-term disappearances

**Stage 3 (Seed Embeddings)**: `stage3_cos_thr=0.38`
- Matches against original seed embeddings
- Most accurate but slowest
- Best for long-term disappearances

### 14.2 Adaptive Threshold Configuration
```python
# In app_ultimate.py CFG, add adaptive thresholds:
adaptive_thresholds = {
    'low_density': {'det_conf': 0.20, 'bank_cosine_thr': 0.40},
    'medium_density': {'det_conf': 0.25, 'bank_cosine_thr': 0.35},
    'high_density': {'det_conf': 0.30, 'bank_cosine_thr': 0.30}
}
```

### 14.3 Track Quality Filtering
```python
# Add quality filters in configuration:
min_track_length = 10  # Minimum frames for valid track
min_detection_conf = 0.3  # Minimum confidence for valid detection
min_iou_match = 0.3  # Minimum IoU for track association
```

## 15. Performance Monitoring and Profiling

### 15.1 Built-in Performance Metrics
The tracker outputs:
- FPS (frames per second)
- Total unique global IDs assigned
- Processing time per frame
- Memory usage

### 15.2 Custom Performance Monitoring
```python
# Add to app_ultimate.py for detailed profiling:
import time
import psutil

frame_times = []
memory_usage = []

for frame in video:
    start_time = time.time()
    results = tracker.track_frame(frame)
    frame_time = time.time() - start_time
    frame_times.append(frame_time)
    memory_usage.append(psutil.Process().memory_info().rss)

print(f"Average FPS: {1/np.mean(frame_times):.2f}")
print(f"Peak Memory: {max(memory_usage)/1024/1024:.2f} MB")
```

### 15.3 Bottleneck Analysis
- **Detection bottleneck**: If detection > 50% of frame time, try smaller model or higher skip
- **Re-ID bottleneck**: If Re-ID > 30% of frame time, reduce gallery size or use lighter model
- **Tracking bottleneck**: If tracking > 20% of frame time, reduce max_age or simplify matching

## 16. Future Upgrade Paths

### 16.1 Model Upgrades
- **YOLOv9/YOLOv10**: Upgrade to latest YOLO versions for better accuracy/speed
- **Transformer-based Re-ID**: Use Vision Transformers for more robust identity matching
- **Neural Rendering**: Combine tracking with neural rendering for better occlusion handling
- **3D Tracking**: Extend to 3D tracking for better spatial understanding

### 16.2 Algorithm Improvements
- **Graph Neural Networks**: Use GNNs for better track association
- **Attention Mechanisms**: Add attention to focus on important features
- **Online Learning**: Continuously update models during tracking
- **Meta-Learning**: Learn to adapt quickly to new scenarios

### 16.3 System Architecture Upgrades
- **Distributed Processing**: Scale to multiple machines for large-scale processing
- **Real-time Streaming**: Optimize for live streaming scenarios
- **Edge Deployment**: Deploy on edge devices for low-latency applications
- **Cloud Integration**: Use cloud services for heavy computation

### 16.4 Integration Opportunities
- **Pose Estimation**: Add pose estimation for better person understanding
- **Action Recognition**: Combine tracking with action recognition
- **Face Recognition**: Add face recognition for additional identity verification
- **Multi-Camera Tracking**: Extend to multi-camera scenarios with person re-identification

## 17. Troubleshooting Common Issues

### 17.1 Low FPS Issues
- **Cause**: Model too large for hardware
- **Fix**: Use smaller model, increase skip frames, enable GPU acceleration

### 17.2 High ID Switch Rate
- **Cause**: Thresholds too strict or model too weak
- **Fix**: Lower cosine thresholds, use larger Re-ID model, increase max_age

### 17.3 Memory Overflow
- **Cause**: Gallery size too large or video too long
- **Fix**: Reduce gallery size, limit embedding storage, process in chunks

### 17.4 Poor Detection
- **Cause**: Detection confidence too high or model too small
- **Fix**: Lower detection confidence, use larger model, increase image size

## 18. Best Practices Summary

### For Maximum Accuracy:
1. Use largest available models (yolo26s.pt, osnet_x1_0_msmt17.pt)
2. Set detection confidence low (0.15-0.20)
3. Process every frame (skip=1)
4. Use large image size (det_imgsz=1536)
5. Enable all three identity recovery stages
6. Use GPU acceleration with FP16

### For Maximum Speed:
1. Use smaller models (yolov8n.pt, osnet_x0_25_msmt17.pt)
2. Increase frame skipping (skip=3-4)
3. Raise detection confidence (0.30-0.35)
4. Use smaller image size (det_imgsz=640)
5. Disable visualization window (--no-window)
6. Use TensorRT optimization

### For Balanced Performance:
1. Use medium models (yolo26s.pt, osnet_x1_0_msmt17.pt)
2. Moderate frame skipping (skip=2)
3. Standard detection confidence (0.25)
4. Standard image size (det_imgsz=1280)
5. Enable GPU when available
6. Monitor performance and adjust as needed
