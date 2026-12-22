"""Configuration constants and runtime defaults for the Drone Radar Tracker."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


# BGR Color Palette (OpenCV uses BGR)
HUD_GREEN = (55, 255, 65)
HUD_GREEN_DIM = (35, 165, 45)
HUD_RED = (40, 40, 255)        # Immediate red lock box
HUD_RED_BRIGHT = (70, 70, 255)
HUD_CYAN = (255, 230, 50)      # Predicted path / radar accent
HUD_AMBER = (0, 200, 255)      # Uncertainty cone / warning
HUD_WHITE = (240, 245, 240)
HUD_BLACK = (10, 12, 10)
HUD_PANEL_BG = (16, 22, 18)


SENSOR_MODES = ("BLACK-HOT", "WHITE-HOT", "COLOR EO")
DETECTOR_MODES = ("HYBRID", "YOLO", "MOTION")


@dataclass
class AppConfig:
    """Runtime settings for detection, Kalman tracking, calibration, and HUD."""

    # Display resolution for unified HUD canvas
    project_name: str = "RADAR X VISION"
    frame_width: int = 1280
    frame_height: int = 720
    radar_panel_width: int = 400
    bottom_panel_height: int = 216

    # Detection settings
    yolo_model_path: str = "yolov8n.pt"
    yolo_conf_threshold: float = 0.15
    yolo_infer_interval: int = 10  # Run YOLO every N frames; Kalman + motion bridge gaps
    detector_mode: str = "HYBRID"  # HYBRID | YOLO | MOTION

    # COCO aerial/small-target classes + custom "drone" label support
    # COCO IDs: 4=airplane, 14=bird, 33=kite, 32=sports ball (small silhouette fallback)
    yolo_target_classes: Tuple[int, ...] = (4, 14, 33)

    # Motion detector thresholds (for tiny projector silhouettes)
    min_contour_area: int = 120
    max_contour_area: int = 25000

    # Virtual radar & pixel-to-world calibration
    # Represents the simulated airspace width spanned by the camera/projector ROI (meters)
    virtual_airspace_width_m: float = 250.0
    max_radar_range_m: float = 250.0
    reference_drone_px: float = 48.0  # Box size corresponding to ~120m nominal range
    nominal_range_m: float = 120.0

    # Kalman trajectory prediction
    prediction_horizon_s: float = 2.5
    prediction_steps: int = 10
    max_missed_frames: int = 18
    trail_length: int = 45

    # UI & Audio toggles
    sensor_mode_idx: int = 0  # Starts in BLACK-HOT (like EO/IR seeker reference)
    sound_enabled: bool = True
    buzzer_cooldown_s: float = 2.0
    show_radar_panel: bool = True

    # Optional Projector Screen ROI (x, y, w, h) in normalized [0..1] coordinates
    roi_norm: Optional[Tuple[float, float, float, float]] = field(default=None)
