# RADAR X VISION — Drone Radar Simulator & Trajectory Predictor

Course project built in **Python** using **YOLO (Ultralytics)**, **OpenCV (`cv2.KalmanFilter`)**, **NumPy**, and **Matplotlib**.

## Features
- **Military EO/IR Seeker HUD**: Matches tactical targeting displays (`BLACK-HOT`, `WHITE-HOT`, and `COLOR EO` modes) with center reticle, dynamic crosshairs, and a zoomed `SEEKER VIEW` inset.
- **Immediate Red Lock & Single Buzzer Alert**: Square bounding box turns **red immediately** upon drone detection and sounds a single lock-on buzzer (`[M]` to mute/unmute).
- **Kalman Filter Trajectory Prediction**: 6-state constant-acceleration OpenCV Kalman Filter (`[x, y, vx, vy, ax, ay]`) estimating speed (`m/s`, `km/h`), heading (`deg`), estimated range/altitude, future probable trajectory (`+2.5s`), and uncertainty cone.
- **Matplotlib Polar Radar Scope**: Live polar azimuth/range sweep + speed-vs-time telemetry graph embedded beside the HUD (`[R]` to toggle).
- **Projector Screen ROI Calibration**: Press `[B]` to draw a box around the projector screen so background room movement is ignored.

## Quick Start
Double-click `run.bat`, or run from PowerShell:
```powershell
& "C:\Users\Shruti V Giradkar\AppData\Local\Python\bin\python.exe" main.py
```

Or launch directly with a source:
```powershell
# Built-in synthetic projector demo video
& "C:\Users\Shruti V Giradkar\AppData\Local\Python\bin\python.exe" main.py --source demo

# Samsung phone via DroidCam / Iriun (webcam index 0 or 1)
& "C:\Users\Shruti V Giradkar\AppData\Local\Python\bin\python.exe" main.py --source 0
```

## Samsung Phone Webcam Setup
1. Install **Iriun Webcam** or **DroidCam** on your Samsung phone and the matching client on your Windows laptop (USB recommended for lowest latency).
2. Mount the phone facing the projector screen (or open sky for real drone testing).
3. Launch `run.bat`, choose **Option 1**, and press **`B`** to draw the **Projector ROI** box around the projected video area.

## Keyboard Controls
| Key | Action |
|---|---|
| `N` / `Tab` | Cycle Primary Target Lock across multiple drones |
| `H` | Cycle Sensor Mode (`BLACK-HOT` / `WHITE-HOT` / `COLOR EO`) |
| `D` | Cycle Detector Mode (`HYBRID` / `YOLO` / `MOTION`) |
| `M` | Toggle single lock-on Buzzer Sound (`ON` / `MUTED`) |
| `R` | Toggle Matplotlib Polar Radar & Speed Panel |
| `B` | Draw Projector Screen ROI bounding box |
| `C` | Clear ROI (use full frame) |
| `V` | Reset / cancel current target lock |
| `Q` / `Esc` | Quit |
