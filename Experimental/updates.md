# Updates: app_ultimate_live.py vs app_ultimate.py

## Key Differences

### 1. **Tracker Algorithm**
- **app_ultimate_live.py**: Uses **DeepOCSORT** (superior occlusion handling and ID stability)
- **app_ultimate.py**: Uses **StrongSORT** (lowest ID-switch rate on occluded scenes)

### 2. **Live RTSP Streaming Support**
- **app_ultimate_live.py**: Full RTSP camera streaming support
  - Pre-configured RTSP cameras (1-6)
  - Camera switching on-the-fly (keys 1-6)
  - Low-latency stream settings
  - Live HUD with camera ID display
- **app_ultimate.py**: Video file processing only (no live streaming)

### 3. **Interactive Menu**
- **app_ultimate_live.py**: Interactive menu at startup to choose between:
  - Option 1: Test on Live Feed (RTSP Cameras)
  - Option 2: Enter Video Path
- **app_ultimate.py**: Command-line arguments only (no interactive menu)

### 4. **Scipy Handling**
- **app_ultimate_live.py**: Disables scipy to avoid LinAlgError issues, uses numpy fallbacks
- **app_ultimate.py**: Attempts to use scipy if available for cosine similarity and Hungarian matching

### 5. **Fallback Tracking**
- **app_ultimate_live.py**: Implements fallback IoU-based tracking when DeepOCSORT fails (LinAlgError or other exceptions)
- **app_ultimate.py**: No fallback mechanism

### 6. **HUD & Display**
- **app_ultimate_live.py**: Live streaming HUD with:
  - Camera ID display
  - Different layout optimized for live monitoring
  - Controls: SPACE=pause, Q=quit, 1-6=cameras, D=debug, S=screenshot
- **app_ultimate.py**: Video processing HUD with:
  - Progress bar
  - Frame counter
  - Controls: SPACE=pause, Q=quit, R=restart, S=screenshot

### 7. **DeepOCSORT Specific Configuration**
- **app_ultimate_live.py**: Additional DeepOCSORT parameters:
  - `mc_lambda`: 0.95 (motion consistency)
  - `ema_alpha`: 0.90 (exponential moving average)
  - `min_hits`: 3 (frames before track confirmation)
- **app_ultimate.py**: StrongSORT parameters:
  - `mc_lambda`: 0.98
  - `ema_alpha`: 0.85
  - `min_hits`: 1

### 8. **Output Settings**
- **app_ultimate_live.py**: 
  - `save_txt`: False by default (disabled for live mode)
  - No video output for live streaming (display only)
- **app_ultimate.py**: 
  - `save_txt`: True by default
  - Always outputs video file

### 9. **Path Configuration**
- Both files now use full absolute paths for models:
  - `det_model`: `c:\Users\admin\Downloads\playground\ultimate\Ultimate Tracker\yolo26s.pt`

## Use Cases

### Use app_ultimate_live.py when:
- You need real-time monitoring of RTSP camera feeds
- You want to switch between multiple cameras
- You need better occlusion handling with DeepOCSORT
- You want to test on live feeds without processing video files

### Use app_ultimate.py when:
- You're processing pre-recorded video files
- You need StrongSORT's specific tracking characteristics
- You want MOT-style .txt output files
- You need video output with tracking annotations
- You want to use scipy for optimized calculations
