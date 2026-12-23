"""RADAR X VISION Web Command Center Backend (Pure Python ThreadingHTTPServer).

Streams live YOLOv8 + OpenCV Kalman Filter HUD, Motion Mask, Matplotlib Polar Radar,
and real-time JSON telemetry to the browser Tactical Command Center UI.
"""

from __future__ import annotations

import os

os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ultralytics"))

import argparse
import base64
from collections import deque
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple, Union
import webbrowser

_MODS_LOADED = False
_MODS_LOCK = threading.Lock()


def _ensure_backend_modules() -> None:
    """Defer heavy CV/PyTorch/Matplotlib imports until after HTTP server binds its port."""
    global _MODS_LOADED
    if _MODS_LOADED:
        return
    with _MODS_LOCK:
        if _MODS_LOADED:
            return
        import cv2
        try:
            cv2.setNumThreads(2)
        except Exception:
            pass
        import numpy as np
        from config import AppConfig, DETECTOR_MODES, SENSOR_MODES
        from detector import DroneDetector
        from generate_demo_video import generate_projector_demo_video
        from hud_renderer import HUDRenderer
        from main import discover_cameras, open_capture
        from radar_plotter import RadarPlotter
        from sound_alert import SoundAlert
        from tracker import MultiTargetTracker, TrackState, compute_swarm_metrics

        globals().update(
            {
                "cv2": cv2,
                "np": np,
                "AppConfig": AppConfig,
                "DETECTOR_MODES": DETECTOR_MODES,
                "SENSOR_MODES": SENSOR_MODES,
                "DroneDetector": DroneDetector,
                "generate_projector_demo_video": generate_projector_demo_video,
                "HUDRenderer": HUDRenderer,
                "discover_cameras": discover_cameras,
                "open_capture": open_capture,
                "RadarPlotter": RadarPlotter,
                "SoundAlert": SoundAlert,
                "MultiTargetTracker": MultiTargetTracker,
                "TrackState": TrackState,
                "compute_swarm_metrics": compute_swarm_metrics,
            }
        )
        _MODS_LOADED = True


_BOOT_JPG: bytes = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAoHBwgHBgoICAgLCgoLDhgQDg0NDh0VFhEYIx8lJCIfIiEmKzcvJik0KSEiMEExNDk7Pj4+JS5ESUM8SDc9Pjv/2wBDAQoLCw4NDhwQEBw7KCIoOzs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozv/wAARCAAkAEADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDyCiiitSAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAP/Z"
)


def _booting_state_dict(source_key: str, error_msg: Optional[str] = None) -> Dict[str, Any]:
    return {
        "project": "RADAR X VISION",
        "status": f"ERROR: {error_msg}" if error_msg else "INITIALIZING ENGINE...",
        "swarm": {
            "active_count": 0,
            "spread_m": 0.0,
            "closest_m": None,
            "engagement": "INITIALIZING",
        },
        "paused": False,
        "frame": 0,
        "video_frame": 0,
        "total_frames": 0,
        "src_fps": 24.0,
        "resolution": "1280×720",
        "fps": 0.0,
        "source_key": source_key,
        "source_label": "BOOTING...",
        "yolo_status": "LOADING ML ENGINE...",
        "sensor_mode": "BLACK-HOT",
        "detector_mode": "HYBRID",
        "sound_enabled": True,
        "roi_norm": None,
        "tuning": {
            "min_contour_area": 120,
            "motion_threshold": 50,
            "yolo_conf": 0.30,
            "airspace_m": 250,
            "horizon_s": 2.5,
            "max_radar_range_m": 250,
        },
        "kpis": {
            "total_seen": 0,
            "active": 0,
            "lost": 0,
            "avg_speed_kmh": 0.0,
        },
        "primary_id": None,
        "targets": [],
    }


BASE_DIR = Path(__file__).parent
WEB_UI_DIR = BASE_DIR / "web_ui"
UPLOAD_DIR = BASE_DIR / "uploads"


def _encode_jpeg(img: np.ndarray, quality: int = 86) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def _fit_aspect(raw_frame: np.ndarray, target_w: int, target_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Scale proportionally without stretching; return (exact_prop_frame, centered_canvas)."""
    rh, rw = raw_frame.shape[:2]
    scale = min(target_w / max(1, rw), target_h / max(1, rh))
    nw = max(2, int(round(rw * scale)))
    nh = max(2, int(round(rh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    prop = raw_frame if (nw == rw and nh == rh) else cv2.resize(raw_frame, (nw, nh), interpolation=interp)
    if nw == target_w and nh == target_h:
        return prop, prop
    canvas = np.full((target_h, target_w, 3), (4, 10, 20), dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = prop
    return prop, canvas


def _track_to_dict(st: TrackState, is_primary: bool, frame_shape: Tuple[int, int]) -> Dict[str, Any]:
    fh, fw = frame_shape
    fx, fy = st.filtered_center
    return {
        "id": st.track_id,
        "label": st.label,
        "source": st.source,
        "is_primary": is_primary,
        "confidence": round(st.confidence * 100, 1),
        "x": round(fx, 1),
        "y": round(fy, 1),
        "u": round(fx / max(1, fw), 3),
        "v": round(fy / max(1, fh), 3),
        "vx": round(st.velocity_px[0], 1),
        "vy": round(st.velocity_px[1], 1),
        "ax": round(st.accel_px[0], 1),
        "ay": round(st.accel_px[1], 1),
        "speed_ms": round(st.speed_m_s, 1),
        "speed_kmh": round(st.speed_km_h, 1),
        "heading_deg": round(st.heading_deg, 1),
        "azimuth_deg": round(st.azimuth_deg, 1),
        "range_m": round(st.est_range_m, 1),
        "altitude_m": round(st.est_altitude_m, 1),
        "path_prob": round(st.prediction_prob * 100),
        "threat_score": st.threat_score,
        "threat_level": st.threat_level,
        "ttca_s": round(st.ttca_s, 2) if st.ttca_s is not None else None,
        "maneuver_state": st.maneuver_state,
        "g_load": round(st.g_load, 2),
        "turn_rate_dps": round(st.turn_rate_dps, 1),
        "lock_duration_s": round(st.lock_duration_s, 1),
        "kalman_err_px": round(st.kalman_error_px, 2),
        "cov_trace": round(st.cov_trace, 1),
        "error_history": [round(e, 2) for e in st.error_history[-24:]],
        "age_frames": st.age_frames,
        "missed_frames": st.missed_frames,
        "trail": [[round(px / max(1, fw), 3), round(py / max(1, fh), 3)] for px, py in st.trail[-30:]],
        "predicted": [
            {
                "u": round(px / max(1, fw), 3),
                "v": round(py / max(1, fh), 3),
                "x": int(px),
                "y": int(py),
                "t": round(t_s, 1),
                "rad": int(rad),
            }
            for (px, py), t_s, rad in zip(st.predicted_points, st.predicted_times, st.uncertainty_radii)
        ],
    }


class RadarEngine:
    """Background vision + Kalman loop feeding live JPEG streams and JSON telemetry."""

    def __init__(self, initial_source: str = "demo-multi") -> None:
        _ensure_backend_modules()
        self.cfg = AppConfig()
        self.detector = DroneDetector(self.cfg, async_yolo=True)
        self.tracker = MultiTargetTracker(self.cfg)
        self.hud_renderer = HUDRenderer(self.cfg)
        self.radar_plotter = RadarPlotter(self.cfg, width=500, height=500)
        self.sound_alert = SoundAlert(enabled=self.cfg.sound_enabled, cooldown_s=self.cfg.buzzer_cooldown_s)

        self._state_lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._source_spec: Union[int, str] = ""
        self._source_label: str = "STANDBY"
        self._source_key: str = initial_source
        self._is_video_file: bool = True

        self.paused: bool = False
        self._render_one_paused: bool = False
        self.running: bool = True
        self._frame_idx: int = 0
        self._video_pos_frame: int = 0
        self._fps_ema: float = 24.0
        self._src_fps: float = 24.0
        self._src_resolution: str = "1280×720"
        self._total_frames: int = 0
        self._meters_per_pixel: float = 0.0
        self._status_text: str = "ONLINE · SCANNING"
        self._telemetry_log: Deque[Dict[str, Any]] = deque(maxlen=2500)
        init_grace = time.monotonic() + 3.0
        self._raw_active_until: float = init_grace
        self._hud_active_until: float = init_grace
        self._raw_hd_until: float = 0.0
        self._hud_hd_until: float = 0.0
        self._mask_active_until: float = 0.0
        self._mpl_active_until: float = 0.0
        self._live_frame_lock = threading.Lock()
        self._live_frame_event = threading.Event()
        self._latest_live_frame: Optional[np.ndarray] = None
        self._latest_live_seq: int = 0
        self._consumed_live_seq: int = 0
        self._last_browser_seq: int = 0

        # Latest encoded JPEG buffers
        placeholder = np.full((self.cfg.frame_height, self.cfg.frame_width, 3), (8, 14, 24), dtype=np.uint8)
        self._raw_jpg: bytes = _encode_jpeg(placeholder)
        self._raw_hd_jpg: bytes = self._raw_jpg
        self._hud_jpg: bytes = _encode_jpeg(placeholder)
        self._hud_hd_jpg: bytes = self._hud_jpg
        self._mask_jpg: bytes = _encode_jpeg(placeholder)
        self._mpl_jpg: bytes = _encode_jpeg(self.radar_plotter.render([], None, (self.cfg.frame_height, self.cfg.frame_width), force=True))
        self._latest_state: Dict[str, Any] = self._build_state_dict([], None, (self.cfg.frame_height, self.cfg.frame_width))

        self.set_source(initial_source)
        self._grab_thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._grab_thread.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_source(self, source_key: str) -> Tuple[bool, str]:
        """Switch active input source ('demo', 'demo-multi', 'user-video', 'webcam:0', URL, or path)."""
        key = source_key.strip()
        if key == "demo":
            p = BASE_DIR / "demo_drone_flight.mp4"
            if not p.exists():
                generate_projector_demo_video(str(p))
            spec: Union[int, str] = str(p)
            label = "SINGLE-DRONE-DEMO"
            is_file = True
        elif key == "demo-multi":
            p = BASE_DIR / "demo_multi_drone.mp4"
            if not p.exists():
                generate_projector_demo_video(str(p), num_drones=3)
            spec = str(p)
            label = "MULTI-DRONE-SWARM"
            is_file = True
        elif key == "user-video":
            p = BASE_DIR / "gemini_drone_video_generated.mp4"
            if not p.exists():
                p = BASE_DIR / "demo_drone_flight.mp4"
            spec = str(p)
            label = p.name
            is_file = True
        elif key == "browser-cam":
            with self._cap_lock:
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                self._source_spec = "browser-cam"
                self._source_label = "BROWSER-CAM"
                self._source_key = "browser-cam"
                self._is_video_file = False
                self._frame_idx = 0
                self._video_pos_frame = 0
                self._src_fps = 12.0
                self._total_frames = 0
                self.paused = False
                self.cfg.sensor_mode_idx = SENSOR_MODES.index("COLOR EO")
                self.tracker.reset()
                self.detector.reset_motion_model()
            with self._live_frame_lock:
                self._latest_live_frame = None
                self._latest_live_seq = 0
                self._consumed_live_seq = 0
                self._last_browser_seq = 0
            self._live_frame_event.clear()
            with self._state_lock:
                self._status_text = "ACTIVE · BROWSER-CAM (ALLOW CAMERA)"
            return True, "BROWSER-CAM"
        elif key.startswith("webcam:"):
            idx = int(key.split(":", 1)[1])
            spec = idx
            label = f"PHONE-CAM-{idx}"
            is_file = False
        elif key.startswith(("http://", "https://", "rtsp://")):
            spec = key
            label = "IP-STREAM"
            is_file = False
        else:
            spec = key
            label = Path(key).name
            is_file = True

        # Release existing webcam first if switching between webcams (Windows exclusive lock)
        if isinstance(spec, int):
            with self._cap_lock:
                if self._cap is not None and isinstance(self._source_spec, int):
                    self._cap.release()
                    self._cap = None

        new_cap = open_capture(spec)
        if not new_cap.isOpened():
            new_cap.release()
            with self._state_lock:
                self._status_text = f"ERROR · CANNOT OPEN {label}"
            return False, f"Cannot open source: {label}"

        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = new_cap
            self._source_spec = spec
            self._source_label = label
            self._source_key = key
            self._is_video_file = is_file
            self._frame_idx = 0
            self._video_pos_frame = 0
            if is_file:
                try:
                    fps_val = float(new_cap.get(cv2.CAP_PROP_FPS) or 24.0)
                except Exception:
                    fps_val = 24.0
                self._src_fps = fps_val if (5.0 <= fps_val <= 120.0) else 24.0
                try:
                    self._total_frames = int(new_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                except Exception:
                    self._total_frames = 0
            else:
                self._src_fps = 30.0
                self._total_frames = 0
            self.paused = False
            if not is_file:
                # Default live phone camera to crisp COLOR EO (user can still toggle BLACK-HOT)
                self.cfg.sensor_mode_idx = SENSOR_MODES.index("COLOR EO")
            self.tracker.reset()
            self.detector.reset_motion_model()
        with self._live_frame_lock:
            self._latest_live_frame = None
            self._latest_live_seq = 0
            self._consumed_live_seq = 0

        with self._state_lock:
            self._status_text = f"ACTIVE · {label}"
        return True, label

    def push_browser_frame(self, jpg_bytes: bytes, seq: int = 0) -> bool:
        """Accept a live JPEG frame from any group member's browser camera."""
        if not jpg_bytes or self._source_key != "browser-cam" or self.paused:
            return False
        try:
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            raw_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            return False
        if raw_frame is None:
            return False
        rw, rh = raw_frame.shape[1], raw_frame.shape[0]
        self._src_resolution = f"{rw}×{rh}"
        self._src_fps = 20.0
        self._total_frames = 0
        with self._live_frame_lock:
            if seq > 0:
                if seq < self._last_browser_seq:
                    return True  # Drop stale out-of-order upload
                self._last_browser_seq = seq
            self._latest_live_frame = raw_frame
            self._latest_live_seq += 1
        self._live_frame_event.set()
        return True

    def restart_source(self) -> None:
        with self._cap_lock:
            if self._cap is not None and self._is_video_file:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._frame_idx = 0
            self._video_pos_frame = 0
            self.paused = False
            self.tracker.reset()
            self.detector.reset_motion_model()
        with self._live_frame_lock:
            self._latest_live_frame = None
            self._latest_live_seq = 0
            self._consumed_live_seq = 0

    def apply_control(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Handle live UI settings, modes, ROI selection, and target lock actions."""
        action = data.get("action")
        if action == "pause":
            self.paused = True
        elif action == "start":
            self.paused = False
        elif action == "stop":
            self.paused = True
            self.restart_source()
            self.paused = True
            self._render_one_paused = True
        elif action == "restart":
            self.restart_source()
        elif action == "seek" and "progress" in data:
            prog = float(np.clip(float(data["progress"]), 0.0, 0.995))
            with self._cap_lock:
                if self._cap is not None and self._is_video_file and self._total_frames > 0:
                    target_f = int(prog * self._total_frames)
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                    self._video_pos_frame = target_f
                    self.tracker.reset()
                    self.detector.reset_motion_model()
                    self._render_one_paused = True
        elif action == "reset_tracks":
            self.tracker.reset()
            self.detector.reset_motion_model()
            self._telemetry_log.clear()
        elif action == "next_target":
            self.tracker.cycle_primary_lock()
        elif action == "select_target" and "track_id" in data:
            self.tracker.select_primary_lock(int(data["track_id"]))
        elif action == "toggle_sound":
            self.cfg.sound_enabled = self.sound_alert.toggle()
        elif action == "clear_roi":
            self.cfg.roi_norm = None
            self.detector.reset_motion_model()
        elif action == "set_roi" and "roi" in data:
            r = data["roi"]
            self.cfg.roi_norm = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
            self.detector.reset_motion_model()
            self.tracker.reset()
        elif action == "set_source" and "source" in data:
            ok, msg = self.set_source(str(data["source"]))
            return {"ok": ok, "message": msg}

        if "sensor_mode" in data and data["sensor_mode"] in SENSOR_MODES:
            self.cfg.sensor_mode_idx = SENSOR_MODES.index(data["sensor_mode"])
        if "detector_mode" in data and data["detector_mode"] in DETECTOR_MODES:
            self.cfg.detector_mode = data["detector_mode"]
            self.detector.reset_motion_model()
        if "min_contour_area" in data:
            self.cfg.min_contour_area = int(np.clip(int(data["min_contour_area"]), 40, 4000))
        if "motion_threshold" in data:
            self.detector.set_motion_threshold(int(data["motion_threshold"]))
        if "yolo_conf" in data:
            self.cfg.yolo_conf_threshold = float(np.clip(float(data["yolo_conf"]), 0.08, 0.85))
        if "airspace_m" in data:
            self.cfg.virtual_airspace_width_m = float(np.clip(float(data["airspace_m"]), 50.0, 600.0))
        if "horizon_s" in data:
            self.cfg.prediction_horizon_s = float(np.clip(float(data["horizon_s"]), 0.5, 5.0))
        if "max_radar_range_m" in data:
            self.cfg.max_radar_range_m = float(np.clip(float(data["max_radar_range_m"]), 100.0, 500.0))
        if "meters_per_pixel" in data:
            mpp = max(0.0, float(data["meters_per_pixel"]))
            self._meters_per_pixel = mpp
            if mpp > 0.0:
                self.cfg.virtual_airspace_width_m = float(np.clip(mpp * self.cfg.frame_width, 20.0, 2000.0))
        if "sound_enabled" in data:
            self.cfg.sound_enabled = bool(data["sound_enabled"])
            self.sound_alert.enabled = self.cfg.sound_enabled

        return {"ok": True}

    def export_csv(self) -> str:
        buf = io.StringIO()
        fieldnames = [
            "frame", "track_id", "label", "source", "x", "y",
            "speed_ms", "speed_kmh", "heading_deg", "azimuth_deg",
            "range_m", "altitude_m", "threat_level", "threat_score",
            "kalman_err_px", "path_prob_pct",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in list(self._telemetry_log):
            writer.writerow(row)
        return buf.getvalue()

    def _build_state_dict(
        self,
        tracks: List[TrackState],
        primary: Optional[TrackState],
        frame_shape: Tuple[int, int],
    ) -> Dict[str, Any]:
        confirmed: List[TrackState] = []
        for st in tracks:
            is_pri = primary is not None and st.track_id == primary.track_id
            if not is_pri and st.source == "MOTION" and st.age_frames < 4:
                continue
            confirmed.append(st)

        targets_json = [
            _track_to_dict(st, primary is not None and st.track_id == primary.track_id, frame_shape)
            for st in confirmed
        ]
        avg_speed = round(sum(t["speed_kmh"] for t in targets_json) / len(targets_json), 1) if targets_json else 0.0
        swarm = compute_swarm_metrics(tracks, primary, frame_shape[1], self.cfg.virtual_airspace_width_m)

        return {
            "project": self.cfg.project_name,
            "status": self._status_text,
            "swarm": {
                "active_count": swarm.active_count,
                "spread_m": round(swarm.swarm_spread_m, 1),
                "closest_m": round(swarm.closest_pair_m, 1) if swarm.closest_pair_m is not None else None,
                "engagement": swarm.engagement_status,
            },
            "paused": self.paused,
            "frame": self._frame_idx,
            "video_frame": self._video_pos_frame,
            "total_frames": self._total_frames,
            "src_fps": round(self._src_fps, 1),
            "resolution": self._src_resolution,
            "fps": round(self._fps_ema, 1),
            "source_key": self._source_key,
            "source_label": self._source_label,
            "yolo_status": self.detector.yolo_status,
            "sensor_mode": SENSOR_MODES[self.cfg.sensor_mode_idx % len(SENSOR_MODES)],
            "detector_mode": self.cfg.detector_mode,
            "sound_enabled": self.cfg.sound_enabled,
            "roi_norm": list(self.cfg.roi_norm) if self.cfg.roi_norm else None,
            "tuning": {
                "min_contour_area": self.cfg.min_contour_area,
                "motion_threshold": self.detector.motion_threshold,
                "yolo_conf": round(self.cfg.yolo_conf_threshold, 2),
                "airspace_m": int(self.cfg.virtual_airspace_width_m),
                "horizon_s": round(self.cfg.prediction_horizon_s, 1),
                "max_radar_range_m": int(self.cfg.max_radar_range_m),
            },
            "kpis": {
                "total_seen": self.tracker.total_tracks_seen,
                "active": len(confirmed),
                "lost": self.tracker.lost_tracks_count,
                "avg_speed_kmh": avg_speed,
            },
            "primary_id": primary.track_id if primary else None,
            "high_threat_active": any(t["threat_level"] == "HIGH" for t in targets_json),
            "targets": targets_json,
        }

    def _grab_loop(self) -> None:
        """Continuously drain live camera/IP stream frames so latency stays near zero."""
        while self.running:
            if self.paused or self._is_video_file:
                time.sleep(0.04)
                continue
            with self._cap_lock:
                cap = self._cap
                if cap is None:
                    time.sleep(0.04)
                    continue
                try:
                    ok, raw_frame = cap.read()
                except Exception:
                    ok, raw_frame = False, None
                if ok and raw_frame is not None:
                    rw, rh = raw_frame.shape[1], raw_frame.shape[0]
                    self._src_resolution = f"{rw}×{rh}"
                    self._src_fps = 30.0
                    self._total_frames = 0
                    with self._live_frame_lock:
                        self._latest_live_frame = raw_frame
                        self._latest_live_seq += 1
                    self._live_frame_event.set()
            time.sleep(0.012)

    def _build_motion_mask_img(
        self,
        tracks: List[TrackState],
        primary: Optional[TrackState],
        frame_shape: Tuple[int, int],
    ) -> np.ndarray:
        """Render clean 640x360 Motion Mask aligned with Projector ROI and target boxes."""
        mw, mh = 640, 360
        fh, fw = frame_shape
        canvas = np.full((mh, mw, 3), (3, 10, 18), dtype=np.uint8)

        # Subtle tactical grid
        for gx in range(80, mw, 80):
            cv2.line(canvas, (gx, 0), (gx, mh), (12, 34, 24), 1)
        for gy in range(60, mh, 60):
            cv2.line(canvas, (0, gy), (mw, gy), (12, 34, 24), 1)

        if self.cfg.roi_norm is not None:
            nx, ny, nw, nh = self.cfg.roi_norm
            rx = int(np.clip(nx * mw, 0, mw - 4))
            ry = int(np.clip(ny * mh, 0, mh - 4))
            rw = int(np.clip(nw * mw, 4, mw - rx))
            rh = int(np.clip(nh * mh, 4, mh - ry))
        else:
            rx, ry, rw, rh = 0, 0, mw, mh

        if self.detector.last_fg_mask is not None and self.cfg.detector_mode != "YOLO":
            m = cv2.resize(self.detector.last_fg_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
            patch = canvas[ry : ry + rh, rx : rx + rw]
            patch[:, :, 1] = np.maximum(patch[:, :, 1], m)
            patch[:, :, 0] = np.maximum(patch[:, :, 0], (m * 0.45).astype(np.uint8))

        if self.cfg.roi_norm is not None:
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (0, 230, 110), 1, cv2.LINE_AA)

        # Overlay tracked boxes onto mask so operator sees locked silhouettes vs clutter
        sx, sy = mw / max(1, fw), mh / max(1, fh)
        for st in tracks:
            is_pri = primary is not None and st.track_id == primary.track_id
            if not is_pri and st.source == "MOTION" and st.age_frames < 4:
                continue
            bx, by, bw, bh = st.bbox
            x1, y1 = int(bx * sx), int(by * sy)
            x2, y2 = int((bx + bw) * sx), int((by + bh) * sy)
            col = (70, 70, 255) if is_pri else (40, 220, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2 if is_pri else 1, cv2.LINE_AA)
            cv2.putText(canvas, f"T{st.track_id}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        hdr = (
            f"MOG2 MOTION MASK | THRESH:{self.detector.motion_threshold} | MIN:{self.cfg.min_contour_area}px"
            if self.cfg.detector_mode != "YOLO"
            else "MOTION MASK PAUSED (MODE = YOLO ONLY)"
        )
        cv2.putText(canvas, hdr, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 130), 1, cv2.LINE_AA)
        return canvas

    def _loop(self) -> None:
        prev_t = time.monotonic()
        eof_failures = 0
        while self.running:
            if self.paused and not self._render_one_paused:
                time.sleep(0.05)
                continue
            self._render_one_paused = False
            loop_t0 = time.monotonic()

            try:
                src_fps = self._src_fps if self._is_video_file else 30.0
                if self._is_video_file:
                    with self._cap_lock:
                        cap = self._cap
                        if cap is None:
                            time.sleep(0.05)
                            continue
                        try:
                            ok, raw_frame = cap.read()
                        except Exception:
                            ok, raw_frame = False, None
                        if not ok or raw_frame is None:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            self._video_pos_frame = 0
                            self.tracker.reset()
                            self.detector.reset_motion_model()
                            eof_failures += 1
                            if eof_failures >= 4 and isinstance(self._source_spec, str):
                                # Reopen container if FFmpeg seek to 0 stalled on an uploaded file
                                cap.release()
                                self._cap = open_capture(self._source_spec)
                                eof_failures = 0
                            time.sleep(0.01)
                            continue
                        eof_failures = 0
                        self._video_pos_frame += 1
                        rw, rh = raw_frame.shape[1], raw_frame.shape[0]
                        self._src_resolution = f"{rw}×{rh}"
                else:
                    with self._live_frame_lock:
                        if self._latest_live_frame is None or self._latest_live_seq == self._consumed_live_seq:
                            raw_frame = None
                        else:
                            raw_frame = self._latest_live_frame
                            self._consumed_live_seq = self._latest_live_seq
                    if raw_frame is None:
                        self._live_frame_event.wait(timeout=0.03)
                        self._live_frame_event.clear()
                        continue

                now = time.monotonic()
                rh_raw, rw_raw = raw_frame.shape[:2]
                prop_frame, frame = _fit_aspect(raw_frame, self.cfg.frame_width, self.cfg.frame_height)

                raw_jpg = None
                raw_hd_jpg = None
                if now < self._raw_active_until:
                    if rw_raw > 426:
                        s_raw = 426.0 / float(rw_raw)
                        raw_send = cv2.resize(raw_frame, (426, max(16, int(rh_raw * s_raw))), interpolation=cv2.INTER_AREA)
                    else:
                        raw_send = raw_frame
                    raw_jpg = _encode_jpeg(raw_send, quality=54)
                if now < self._raw_hd_until:
                    if rw_raw > 960:
                        s_hd = 960.0 / float(rw_raw)
                        raw_hd = cv2.resize(raw_frame, (960, max(16, int(rh_raw * s_hd))), interpolation=cv2.INTER_AREA)
                    else:
                        raw_hd = raw_frame
                    raw_hd_jpg = _encode_jpeg(raw_hd, quality=70)

                dt_wall = max(1e-3, now - prev_t)
                prev_t = now
                self._fps_ema = 0.85 * self._fps_ema + 0.15 * (1.0 / dt_wall)
                dt = (1.0 / src_fps) if self._is_video_file else dt_wall

                detections = self.detector.detect(frame)
                tracks, primary, _ = self.tracker.update(detections, dt, frame.shape[:2])
                if self.tracker.last_high_threat_triggered:
                    self.sound_alert.trigger_lock_buzzer()

                self._frame_idx += 1

                hud_jpg = None
                hud_hd_jpg = None
                if now < self._hud_active_until or now < self._hud_hd_until:
                    hud_frame = self.hud_renderer.render(
                        raw_frame=frame,
                        tracks=tracks,
                        primary=primary,
                        fps=self._fps_ema,
                        source_label=self._source_label,
                        yolo_status=self.detector.yolo_status,
                    )
                    if now < self._hud_active_until:
                        hud_sd = cv2.resize(hud_frame, (768, 432), interpolation=cv2.INTER_AREA)
                        hud_jpg = _encode_jpeg(hud_sd, quality=58)
                    if now < self._hud_hd_until:
                        hud_hd_jpg = _encode_jpeg(hud_frame, quality=64)

                # Encode Motion Mask and Matplotlib streams only when a viewer tab is active (saves CPU)
                mask_jpg = None
                if now < self._mask_active_until:
                    mask_rgb = self._build_motion_mask_img(tracks, primary, frame.shape[:2])
                    mask_jpg = _encode_jpeg(mask_rgb, quality=70)

                mpl_jpg = None
                if now < self._mpl_active_until:
                    mpl_img = self.radar_plotter.render(tracks, primary, frame.shape[:2])
                    mpl_jpg = _encode_jpeg(mpl_img, quality=76)

                state_dict = self._build_state_dict(tracks, primary, frame.shape[:2])
                for t in state_dict["targets"]:
                    self._telemetry_log.append(
                        {
                            "frame": self._frame_idx,
                            "track_id": t["id"],
                            "label": t["label"],
                            "source": t["source"],
                            "x": t["x"],
                            "y": t["y"],
                            "speed_ms": t["speed_ms"],
                            "speed_kmh": t["speed_kmh"],
                            "heading_deg": t["heading_deg"],
                            "azimuth_deg": t["azimuth_deg"],
                            "range_m": t["range_m"],
                            "altitude_m": t["altitude_m"],
                            "threat_level": t["threat_level"],
                            "threat_score": t["threat_score"],
                            "kalman_err_px": t["kalman_err_px"],
                            "path_prob_pct": t["path_prob"],
                        }
                    )

                with self._state_lock:
                    if raw_jpg is not None:
                        self._raw_jpg = raw_jpg
                    if raw_hd_jpg is not None:
                        self._raw_hd_jpg = raw_hd_jpg
                    if hud_jpg is not None:
                        self._hud_jpg = hud_jpg
                    if hud_hd_jpg is not None:
                        self._hud_hd_jpg = hud_hd_jpg
                    if mask_jpg is not None:
                        self._mask_jpg = mask_jpg
                    if mpl_jpg is not None:
                        self._mpl_jpg = mpl_jpg
                    self._latest_state = state_dict

                # Pace video files cleanly up to 24 FPS so multiple concurrent viewers stay silky-smooth
                if self._is_video_file:
                    elapsed = time.monotonic() - loop_t0
                    target_dt = 1.0 / min(24.0, src_fps)
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)
                    else:
                        time.sleep(0.003)
                else:
                    time.sleep(0.003)
            except Exception as exc:
                print(f"[RadarEngine._loop] recovered from frame error: {exc}", flush=True)
                time.sleep(0.04)


def _detect_lan_ip() -> str:
    """Best-effort detection of the laptop's active Wi-Fi / hotspot LAN IPv4 address."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    finally:
        sock.close()
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip and not host_ip.startswith("127."):
            return host_ip
    except Exception:
        pass
    return "127.0.0.1"


class ShareTunnelManager:
    """Manages LAN & optional public SSH HTTPS tunnel URLs for group sharing."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.lan_ip = _detect_lan_ip()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._status: str = "OFF"
        self._public_url: Optional[str] = None
        self._error: Optional[str] = None

    def start_tunnel(self) -> Dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self.get_info()
            self._status = "STARTING"
            self._public_url = None
            self._error = None
            cmd = [
                "ssh",
                "-T",
                "-o", "StrictHostKeyChecking=no",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ConnectTimeout=8",
                "-o", "ServerAliveInterval=20",
                "-R", f"80:127.0.0.1:{self.port}",
                "nokey@localhost.run",
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                )
            except Exception as exc:
                self._proc = None
                self._status = "ERROR"
                self._error = f"SSH tunnel failed to start: {exc}"
                return self.get_info()

            threading.Thread(target=self._read_tunnel_output, args=(self._proc,), daemon=True).start()
        return self.get_info()

    def _read_tunnel_output(self, proc: subprocess.Popen) -> None:
        url_re = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")
        buf = ""
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while True:
                chunk = os.read(fd, 1024)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                m = url_re.search(buf)
                if m:
                    with self._lock:
                        if self._proc is proc:
                            self._public_url = m.group(0)
                            self._status = "LIVE"
                            print(f"PUBLIC GROUP SHARE LINK -> {self._public_url}/")
                    buf = ""
                elif len(buf) > 4096:
                    buf = buf[-1024:]
        except Exception as exc:
            with self._lock:
                if self._proc is proc and self._status != "LIVE":
                    self._status = "ERROR"
                    self._error = str(exc)
        finally:
            rc = proc.poll()
            with self._lock:
                if self._proc is proc:
                    if self._status in ("STARTING", "LIVE"):
                        self._status = "OFF" if rc in (0, None, -15, 1) else "ERROR"
                        if self._status == "ERROR" and not self._error:
                            self._error = f"Tunnel disconnected (code {rc})"
                    self._proc = None

    def stop_tunnel(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._status = "OFF"
            self._public_url = None
            self._error = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return self.get_info()

    def get_info(self) -> Dict[str, Any]:
        self.lan_ip = _detect_lan_ip()
        with self._lock:
            pub = self._public_url
            return {
                "lan_ip": self.lan_ip,
                "port": self.port,
                "local_url": f"http://127.0.0.1:{self.port}/",
                "lan_url": f"http://{self.lan_ip}:{self.port}/",
                "lan_view_url": f"http://{self.lan_ip}:{self.port}/?view=1",
                "public_status": self._status,
                "public_url": f"{pub}/" if pub else None,
                "public_view_url": f"{pub}/?view=1" if pub else None,
                "public_error": self._error,
            }


def make_handler(engine_or_ref: Union[RadarEngine, Dict[str, Any]], share_mgr: Optional[ShareTunnelManager] = None):
    """Create HTTP request handler bound to a shared RadarEngine (or lazy ref dict)."""

    def _get_engine() -> Optional[RadarEngine]:
        if isinstance(engine_or_ref, dict):
            return engine_or_ref.get("engine")
        return engine_or_ref

    def _is_running() -> bool:
        if isinstance(engine_or_ref, dict):
            if not engine_or_ref.get("running", True):
                return False
            eng = engine_or_ref.get("engine")
            return True if eng is None else eng.running
        return engine_or_ref.running

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep console clean

        def _send_json(self, obj: Any, status: int = 200) -> None:
            payload = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _serve_mjpeg(self, attr_name: str) -> None:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.request.settimeout(4.0)
            except Exception:
                pass
            use_hd = "hd=1" in self.path
            target_attr = attr_name
            if use_hd and attr_name == "_hud_jpg":
                target_attr = "_hud_hd_jpg"
            elif use_hd and attr_name == "_raw_jpg":
                target_attr = "_raw_hd_jpg"

            # Only throttle optional ?view=1 viewers; give full interactive website full FPS
            min_interval = 0.085 if "view=1" in self.path else 0.0
            last_sent_key = None
            last_send_t = 0.0
            boot_frame_sent = False
            try:
                while _is_running():
                    engine = _get_engine()
                    if engine is None:
                        if not boot_frame_sent:
                            jpg = _BOOT_JPG
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode()
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                            boot_frame_sent = True
                        time.sleep(0.1)
                        continue
                    now_s = time.monotonic()
                    if target_attr == "_raw_jpg":
                        engine._raw_active_until = now_s + 2.0
                    elif target_attr == "_raw_hd_jpg":
                        engine._raw_hd_until = now_s + 2.0
                    elif target_attr == "_hud_jpg":
                        engine._hud_active_until = now_s + 2.0
                    elif target_attr == "_hud_hd_jpg":
                        engine._hud_hd_until = now_s + 2.0
                    elif target_attr == "_mask_jpg":
                        engine._mask_active_until = now_s + 2.0
                    elif target_attr == "_mpl_jpg":
                        engine._mpl_active_until = now_s + 2.0
                    if min_interval > 0.0 and (now_s - last_send_t) < min_interval and last_sent_key is not None:
                        time.sleep(0.015)
                        continue
                    with engine._state_lock:
                        cur_key = (engine._source_key, engine._frame_idx)
                        jpg = getattr(engine, target_attr)
                    if cur_key == last_sent_key and last_sent_key is not None:
                        time.sleep(0.008)
                        continue
                    last_sent_key = cur_key
                    last_send_t = now_s
                    w_t0 = time.monotonic()
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode()
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.flush()
                    w_dt = time.monotonic() - w_t0
                    # If this single viewer's socket backpressures, pause slightly so stale frames don't buffer
                    if w_dt > 0.06:
                        time.sleep(min(0.18, w_dt))
                    else:
                        time.sleep(0.008)
            except (OSError, TimeoutError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            engine = _get_engine()
            if path in ("/", "/index.html"):
                html_path = WEB_UI_DIR / "index.html"
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                if engine is None:
                    src_k = engine_or_ref.get("source", "demo-multi") if isinstance(engine_or_ref, dict) else "demo-multi"
                    err = engine_or_ref.get("error") if isinstance(engine_or_ref, dict) else None
                    st = _booting_state_dict(src_k, err)
                    st["high_threat_active"] = False
                    self._send_json(st)
                    return
                with engine._state_lock:
                    st = dict(engine._latest_state)
                self._send_json(st)
            elif path == "/api/share":
                if share_mgr is None:
                    self._send_json({"lan_ip": _detect_lan_ip(), "public_status": "OFF"})
                else:
                    self._send_json(share_mgr.get_info())
            elif path == "/api/cameras":
                if engine is None:
                    self._send_json({"cameras": []})
                    return
                skip = (engine._source_spec,) if isinstance(engine._source_spec, int) else ()
                self._send_json({"cameras": discover_cameras(skip_indices=skip)})
            elif path == "/api/export.csv":
                if engine is None:
                    self._send_json({"ok": False, "error": "Engine initializing"}, status=503)
                    return
                csv_bytes = engine.export_csv().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="radar_x_vision_telemetry.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
            elif path == "/stream/raw":
                self._serve_mjpeg("_raw_jpg")
            elif path == "/stream/hud":
                self._serve_mjpeg("_hud_jpg")
            elif path == "/stream/mask":
                self._serve_mjpeg("_mask_jpg")
            elif path == "/stream/matplotlib":
                self._serve_mjpeg("_mpl_jpg")
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"

            if path == "/api/share":
                if share_mgr is None:
                    self._send_json({"public_status": "ERROR", "public_error": "Share manager unavailable"})
                    return
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    data = {}
                act = data.get("action")
                if act == "start_tunnel":
                    self._send_json(share_mgr.start_tunnel())
                elif act == "stop_tunnel":
                    self._send_json(share_mgr.stop_tunnel())
                else:
                    self._send_json(share_mgr.get_info())
                return

            if self.headers.get("X-View-Only") == "1":
                self._send_json({"ok": False, "error": "Read-only group viewer mode"}, status=403)
                return

            engine = _get_engine()
            if engine is None:
                self._send_json({"ok": False, "error": "Radar engine is still initializing..."}, status=503)
                return

            if path == "/api/control":
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._send_json({"ok": False, "error": "Invalid JSON"}, status=400)
                    return
                res = engine.apply_control(data)
                self._send_json(res)
            elif path == "/api/browser_frame":
                try:
                    seq = int(self.headers.get("X-Seq", "0") or "0")
                except ValueError:
                    seq = 0
                ok = engine.push_browser_frame(raw_body, seq=seq)
                self._send_json({"ok": ok})
            elif path == "/api/upload":
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                fname = Path(self.headers.get("X-Filename", "uploaded_drone.mp4")).name
                dest = UPLOAD_DIR / f"{int(time.time())}_{fname}"
                dest.write_bytes(raw_body)
                # Keep only the 3 most recent uploads so cloud disk never fills up
                try:
                    old_uploads = sorted(UPLOAD_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[3:]
                    for old_p in old_uploads:
                        old_p.unlink(missing_ok=True)
                except Exception:
                    pass
                ok, msg = engine.set_source(str(dest))
                self._send_json({"ok": ok, "message": msg})
            else:
                self.send_error(404)

    return Handler


class FastHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def main() -> None:
    env_port = int(os.environ.get("PORT", "8080"))
    parser = argparse.ArgumentParser(description="RADAR X VISION Web Command Center")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0 for LAN + localhost)")
    parser.add_argument("--port", type=int, default=env_port, help="Port (default $PORT or 8080)")
    parser.add_argument("--source", default="demo-multi", help="Initial video source")
    parser.add_argument("--share", action="store_true", help="Start public HTTPS share tunnel on launch")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    print(f"Starting RADAR X VISION Command Center on http://{args.host}:{args.port} ...")
    engine_ref: Dict[str, Any] = {
        "engine": None,
        "running": True,
        "source": args.source,
        "error": None,
    }
    share_mgr = ShareTunnelManager(args.port)
    server = FastHTTPServer((args.host, args.port), make_handler(engine_ref, share_mgr))
    url = f"http://127.0.0.1:{args.port}/"
    lan_url = f"http://{share_mgr.lan_ip}:{args.port}/"
    print(f"Command Center LIVE -> {url} | Group Wi-Fi/LAN -> {lan_url}")

    if args.share:
        share_mgr.start_tunnel()

    def _boot_engine() -> None:
        try:
            eng = RadarEngine(initial_source=args.source)
            engine_ref["engine"] = eng
            print("RadarEngine ONLINE (CV/Kalman pipeline active)")
        except Exception as exc:
            engine_ref["error"] = str(exc)
            print(f"RadarEngine boot failed: {exc}")

    threading.Thread(target=_boot_engine, daemon=True).start()

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine_ref["running"] = False
        share_mgr.stop_tunnel()
        if engine_ref["engine"] is not None:
            engine_ref["engine"].running = False
        server.server_close()


if __name__ == "__main__":
    main()
