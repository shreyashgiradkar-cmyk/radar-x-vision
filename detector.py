"""Hybrid YOLO + Motion-Silhouette Drone Detector for Projector & Live Camera Feeds."""

from pathlib import Path
from typing import List, Optional, Tuple
import os
import threading
import time

os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics"))

import cv2
import numpy as np

from config import AppConfig
from tracker import Detection

try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except Exception:
    YOLO = None
    HAS_ULTRALYTICS = False


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1, union)


class DroneDetector:
    """Detects drones using Ultralytics YOLO combined with OpenCV motion/silhouette filtering."""

    def __init__(self, cfg: AppConfig, async_yolo: bool = False) -> None:
        self.cfg = cfg
        self.async_yolo = async_yolo
        self.model = None
        self.yolo_status = "UNLOADED"
        self.yolo_class_names = {}
        self._frame_idx = 0
        self._cached_yolo_dets: List[Detection] = []
        self._yolo_lock = threading.Lock()
        self._yolo_busy = False
        self._yolo_fresh = False
        self._last_yolo_t = 0.0
        self._yolo_event = threading.Event()
        self._pending_yolo_job: Optional[Tuple[np.ndarray, int, int, float]] = None
        self.motion_threshold: int = 48
        self.last_fg_mask: Optional[np.ndarray] = None
        self._prev_gray_roi: Optional[np.ndarray] = None
        self._motion_lock = threading.Lock()

        try:
            cv2.setNumThreads(2)
        except Exception:
            pass

        # Background subtractor tuned for projector screen & sky motion (ignores gentle cloud drift)
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=180,
            varThreshold=self.motion_threshold,
            detectShadows=False,
        )
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        if self.async_yolo:
            self.yolo_status = "WARMING UP..."
            self._yolo_thread = threading.Thread(target=self._persistent_yolo_loop, daemon=True)
            self._yolo_thread.start()
        else:
            self._load_yolo()

    def _load_yolo(self) -> None:
        if not HAS_ULTRALYTICS:
            self.yolo_status = "UNAVAILABLE (MOTION FALLBACK)"
            return

        try:
            import torch
            torch.set_num_threads(1 if self.async_yolo else 2)
        except Exception:
            pass

        model_path = self.cfg.yolo_model_path
        try:
            self.model = YOLO(model_path)
            self.yolo_class_names = getattr(self.model, "names", {}) or {}
            # One-time warmup so live playback does not stall on first detection frame
            self.model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320, verbose=False)
            self.yolo_status = f"READY ({os.path.basename(model_path)})"
        except Exception as exc:
            self.model = None
            self.yolo_status = f"FALLBACK ({type(exc).__name__})"

    def reset_motion_model(self) -> None:
        """Reset MOG2 background history safely across threads."""
        with self._motion_lock:
            self._bg_sub = cv2.createBackgroundSubtractorMOG2(
                history=180,
                varThreshold=self.motion_threshold,
                detectShadows=False,
            )
            with self._yolo_lock:
                self._cached_yolo_dets.clear()
            self.last_fg_mask = None
            self._prev_gray_roi = None

    def set_motion_threshold(self, value: int) -> None:
        """Update MOG2 sensitivity live from UI controls."""
        val = int(np.clip(value, 12, 90))
        with self._motion_lock:
            if val != self.motion_threshold:
                self.motion_threshold = val
                self._bg_sub.setVarThreshold(float(val))

    def _roi_pixels(self, frame_shape: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        if self.cfg.roi_norm is None:
            return (0, 0, w, h)
        nx, ny, nw, nh = self.cfg.roi_norm
        x = int(np.clip(nx * w, 0, w - 10))
        y = int(np.clip(ny * h, 0, h - 10))
        rw = int(np.clip(nw * w, 10, w - x))
        rh = int(np.clip(nh * h, 10, h - y))
        return (x, y, rw, rh)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run configured detector pipeline inside the active ROI."""
        self._frame_idx += 1
        rx, ry, rw, rh = self._roi_pixels(frame.shape)
        roi_frame = frame[ry : ry + rh, rx : rx + rw]
        if roi_frame.size == 0:
            return []

        mode = self.cfg.detector_mode
        yolo_dets: List[Detection] = []
        motion_dets: List[Detection] = []

        if mode in ("HYBRID", "YOLO") and self.model is not None:
            if self.async_yolo:
                now_t = time.monotonic()
                yolo_period = 1.05 if (mode == "HYBRID" and self._cached_yolo_dets) else 0.60
                if (now_t - self._last_yolo_t) >= yolo_period and not self._yolo_busy:
                    self._yolo_busy = True
                    self._last_yolo_t = now_t
                    roi_h, roi_w = roi_frame.shape[:2]
                    if roi_w > 480:
                        y_scale = 480.0 / float(roi_w)
                        yolo_img = cv2.resize(roi_frame, (480, max(16, int(roi_h * y_scale))), interpolation=cv2.INTER_AREA)
                    else:
                        y_scale = 1.0
                        yolo_img = roi_frame.copy()
                    self._pending_yolo_job = (yolo_img, rx, ry, y_scale)
                    self._yolo_event.set()
                with self._yolo_lock:
                    if self._yolo_fresh or mode == "YOLO":
                        yolo_dets = list(self._cached_yolo_dets)
                        self._yolo_fresh = False
            else:
                if (self._frame_idx - 1) % max(1, self.cfg.yolo_infer_interval) == 0:
                    self._cached_yolo_dets = self._run_yolo(roi_frame, rx, ry)
                    yolo_dets = list(self._cached_yolo_dets)
                elif mode == "YOLO":
                    yolo_dets = list(self._cached_yolo_dets)

        if mode in ("HYBRID", "MOTION") or (mode == "YOLO" and self.model is None):
            motion_dets = self._run_motion(roi_frame, rx, ry)

        if mode == "YOLO" and self.model is not None:
            return yolo_dets
        if mode == "MOTION":
            return motion_dets

        # HYBRID fusion: prioritize fresh YOLO detections, add non-overlapping motion silhouettes
        fused = list(yolo_dets)
        for m_det in motion_dets:
            overlaps = any(_compute_iou(m_det.bbox, y_det.bbox) > 0.15 for y_det in yolo_dets)
            if not overlaps:
                fused.append(m_det)
        return fused

    def _persistent_yolo_loop(self) -> None:
        """Single long-lived YOLO worker thread (prevents PyTorch per-thread arena leaks)."""
        # Let HTTP server & initial UI render settle before running heavy one-time YOLO warmup
        time.sleep(1.0)
        self._load_yolo()
        while True:
            self._yolo_event.wait()
            self._yolo_event.clear()
            job = self._pending_yolo_job
            if job is None:
                self._yolo_busy = False
                continue
            roi_copy, ox, oy, y_scale = job
            self._pending_yolo_job = None
            try:
                dets = self._run_yolo(roi_copy, ox, oy, y_scale)
                with self._yolo_lock:
                    self._cached_yolo_dets = dets
                    self._yolo_fresh = True
            except Exception:
                pass
            finally:
                self._yolo_busy = False

    def _run_yolo(self, roi_frame: np.ndarray, offset_x: int, offset_y: int, scale: float = 1.0) -> List[Detection]:
        if self.model is None:
            return []

        # Determine if this is a custom drone model (fewer/custom classes) vs standard COCO (80 classes)
        is_custom_model = len(self.yolo_class_names) > 0 and len(self.yolo_class_names) < 20
        classes_arg = None if is_custom_model else list(self.cfg.yolo_target_classes)

        try:
            import torch
            with torch.inference_mode():
                results = self.model.predict(
                    source=roi_frame,
                    conf=self.cfg.yolo_conf_threshold,
                    classes=classes_arg,
                    imgsz=320,
                    verbose=False,
                )
        except Exception:
            return []

        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        inv_s = 1.0 / max(1e-6, scale)
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = [float(v) * inv_s for v in xyxy]
            bw = max(4, int(x2 - x1))
            bh = max(4, int(y2 - y1))
            bx = int(x1) + offset_x
            by = int(y1) + offset_y
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            raw_name = str(self.yolo_class_names.get(cls_id, "UAV")).upper()
            label = "DRONE" if raw_name in ("AIRPLANE", "BIRD", "KITE", "DRONE", "UAV") else raw_name
            detections.append(
                Detection(
                    bbox=(bx, by, bw, bh),
                    confidence=conf,
                    label=label,
                    source="YOLO",
                )
            )
        return detections

    def _run_motion(self, roi_frame: np.ndarray, offset_x: int, offset_y: int) -> List[Detection]:
        # Downscale large ROIs to <= 480px wide for fast MOG2, Sobel, and phase correlation
        orig_h, orig_w = roi_frame.shape[:2]
        if orig_h < 8 or orig_w < 8:
            return []
        scale = 1.0
        proc_frame = roi_frame
        if orig_w > 480:
            scale = 480.0 / float(orig_w)
            proc_frame = cv2.resize(roi_frame, (480, max(16, int(orig_h * scale))), interpolation=cv2.INTER_AREA)

        blurred = cv2.GaussianBlur(proc_frame, (3, 3), 0)
        gray_roi = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
        roi_h, roi_w = gray_roi.shape[:2]

        with self._motion_lock:
            fg_mask = self._bg_sub.apply(blurred)

            # Warm up background model during first few frames so whole screen isn't flagged
            if self._frame_idx <= 4:
                self._prev_gray_roi = gray_roi
                return []

            _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._morph_kernel, iterations=1)
            fg_mask = cv2.dilate(fg_mask, self._dilate_kernel, iterations=1)
            self.last_fg_mask = fg_mask

            prev_gray = self._prev_gray_roi
            self._prev_gray_roi = gray_roi

        roi_area = proc_frame.shape[0] * proc_frame.shape[1]
        # Reject global camera shake / flash frames where >22% of the scene changes at once
        if cv2.countNonZero(fg_mask) > roi_area * 0.22:
            return []

        # Global camera/sky pan compensation via fast phase correlation (thread-safe snapshot)
        comp_diff: Optional[np.ndarray] = None
        if prev_gray is not None and prev_gray.size > 0 and prev_gray.shape == gray_roi.shape:
            small_prev = cv2.resize(prev_gray, (160, 90)).astype(np.float32)
            small_curr = cv2.resize(gray_roi, (160, 90)).astype(np.float32)
            (sx, sy), _ = cv2.phaseCorrelate(small_prev, small_curr)
            dx = sx * (roi_w / 160.0)
            dy = sy * (roi_h / 90.0)
            if np.isfinite(dx) and np.isfinite(dy):
                m_shift = np.float32([[1, 0, dx], [0, 1, dy]])
                aligned_prev = cv2.warpAffine(prev_gray, m_shift, (roi_w, roi_h), borderMode=cv2.BORDER_REPLICATE)
                comp_diff = cv2.absdiff(gray_roi, aligned_prev)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []

        inv_s = 1.0 / scale
        min_area_scaled = self.cfg.min_contour_area * (scale * scale)
        max_area_scaled = self.cfg.max_contour_area * (scale * scale)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area_scaled or area > min(max_area_scaled, roi_area * 0.22):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w * inv_s < 14 or h * inv_s < 14:
                continue
            # Ignore static/panning ground or mountain silhouettes anchored to bottom frame edge
            if (y + h) >= (roi_h - 4) and w > 30:
                continue
            aspect = w / max(1.0, float(h))
            if aspect < 0.30 or aspect > 3.8:
                continue

            # Ignore sparse cloud/smoke wisps
            extent = area / max(1.0, float(w * h))
            if extent < 0.16:
                continue

            # Airborne isolation check: reject mountain/building/treeline crests connected to dark ground below
            if (y + h + 6) < roi_h:
                below_strip = gray_roi[y + h + 1 : y + h + 6, x : x + w]
                box_bottom = gray_roi[max(y, y + h - 6) : y + h, x : x + w]
                if below_strip.size > 0 and box_bottom.size > 0:
                    if float(np.mean(below_strip)) < 85.0 and abs(float(np.mean(below_strip)) - float(np.mean(box_bottom))) < 18.0:
                        continue

            # Camera-motion-compensated difference gate: rejects panning mountains/buildings/clouds
            if comp_diff is not None:
                diff_patch = comp_diff[y : y + h, x : x + w]
                if diff_patch.size == 0 or float(np.mean(diff_patch > 18)) < 0.04:
                    continue

            # Clutter gate: real drones have crisp local contrast & sharp edges vs soft clouds/fog
            patch = gray_roi[y : y + h, x : x + w]
            if patch.size == 0 or float(np.std(patch)) < 13.5:
                continue
            gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
            edge_density = float(np.mean((np.abs(gx) + np.abs(gy)) > 36.0))
            if edge_density < 0.06:
                continue

            conf = float(np.clip(0.56 + 0.25 * min(1.0, (area * inv_s * inv_s) / 900.0) + 0.18 * min(1.0, edge_density * 3.0), 0.52, 0.94))
            detections.append(
                Detection(
                    bbox=(int(x * inv_s) + offset_x, int(y * inv_s) + offset_y, int(w * inv_s), int(h * inv_s)),
                    confidence=conf,
                    label="UAV-SIG",
                    source="MOTION",
                )
            )

        # Keep strongest candidates for multi-drone tracking without clutter
        detections.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
        return detections[:8]
