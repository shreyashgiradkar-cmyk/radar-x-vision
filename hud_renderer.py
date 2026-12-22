"""Military EO/IR Seeker HUD Renderer matching the target-tracking HUD layout."""

from typing import List, Optional, Tuple
import cv2
import numpy as np

from config import (
    AppConfig,
    HUD_AMBER,
    HUD_BLACK,
    HUD_CYAN,
    HUD_GREEN,
    HUD_GREEN_DIM,
    HUD_RED,
    HUD_WHITE,
    SENSOR_MODES,
)
from tracker import TrackState


def _draw_outlined_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float = 0.55,
    color: Tuple[int, int, int] = HUD_GREEN,
    thickness: int = 1,
) -> None:
    """Draw crisp HUD text with a clean dark shadow so it stays legible over bright projector scenes."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    ox, oy = org
    cv2.putText(img, text, (ox + 1, oy + 1), font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_8)
    cv2.putText(img, text, (ox, oy), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_corner_box(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 16,
    draw_full_square: bool = True,
) -> None:
    """Draw a sharp square outline with reinforced tactical corner brackets."""
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    cl = min(corner_len, max(6, w // 3), max(6, h // 3))

    if draw_full_square:
        cv2.rectangle(img, (x, y), (x2, y2), color, 1, cv2.LINE_AA)

    # Reinforced corner brackets
    # Top-left
    cv2.line(img, (x, y), (x + cl, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y), (x, y + cl), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y), (x2 - cl, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y), (x2, y + cl), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x, y2), (x + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y2), (x, y2 - cl), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)


class HUDRenderer:
    """Draws EO/IR seeker view, center reticle, red target lock box, predicted path, and telemetry."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def apply_sensor_mode(self, frame: np.ndarray) -> np.ndarray:
        """Convert live camera/video frame according to active EO/IR sensor mode."""
        mode = SENSOR_MODES[self.cfg.sensor_mode_idx % len(SENSOR_MODES)]
        if mode == "COLOR EO":
            return frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if mode == "WHITE-HOT":
            gray = cv2.bitwise_not(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def render(
        self,
        raw_frame: np.ndarray,
        tracks: List[TrackState],
        primary: Optional[TrackState],
        fps: float,
        source_label: str,
        yolo_status: str,
    ) -> np.ndarray:
        """Render the complete HUD overlay on top of the processed sensor frame."""
        hud = self.apply_sensor_mode(raw_frame)
        h, w = hud.shape[:2]

        # Extract clean SEEKER VIEW crop before drawing HUD overlays onto hud
        seeker_patch = self._extract_seeker_patch(hud, primary, w, h)

        # 1. Projector ROI boundary (if set)
        if self.cfg.roi_norm is not None:
            nx, ny, nw, nh = self.cfg.roi_norm
            rx, ry, rw, rh = int(nx * w), int(ny * h), int(nw * w), int(nh * h)
            cv2.rectangle(hud, (rx, ry), (rx + rw, ry + rh), HUD_GREEN_DIM, 1, cv2.LINE_AA)
            _draw_outlined_text(hud, "PROJECTOR ROI", (rx + 6, max(18, ry - 6)), 0.45, HUD_GREEN_DIM, 1)

        # 2. Center Acquisition Reticle (corner brackets + T-crosshair)
        self._draw_center_reticle(hud, w, h)

        # 3. Draw confirmed tracked targets + primary RED lock box & crosshairs
        confirmed_tracks = []
        for st in tracks:
            is_primary = primary is not None and st.track_id == primary.track_id
            if not is_primary and st.source == "MOTION" and st.age_frames < 4:
                continue
            confirmed_tracks.append(st)
            self._draw_track_overlay(hud, st, is_primary, w, h)

        # 4. Top-Left Panel: TARGET SELECTOR & TARGET TRACKING
        self._draw_left_telemetry(hud, primary, confirmed_tracks)

        # 5. Top-Center Banner & Sensor Mode Status
        self._draw_center_banner(hud, primary, tracks, w, h)

        # 6. Top-Right Panel: TEST SETTINGS & TRACKER DATA
        self._draw_right_telemetry(hud, primary, fps, source_label, yolo_status, w)

        # 7. Bottom-Right Inset: SEEKER VIEW (zoomed crop of locked target)
        self._draw_seeker_inset(hud, seeker_patch, primary, w, h)

        # 8. Bottom-Left Bar: TRACKER COMMANDS
        self._draw_command_bar(hud, h)

        return hud

    def _draw_center_reticle(self, hud: np.ndarray, w: int, h: int) -> None:
        cx, cy = w // 2, h // 2
        bw, bh = 135, 92
        _draw_corner_box(
            hud,
            (cx - bw, cy - bh, bw * 2, bh * 2),
            HUD_GREEN,
            thickness=2,
            corner_len=24,
            draw_full_square=False,
        )
        # Center T-crosshair with small center circle (like reference HUD)
        cv2.circle(hud, (cx, cy), 4, HUD_GREEN, 1, cv2.LINE_AA)
        cv2.line(hud, (cx - 48, cy), (cx - 10, cy), HUD_GREEN, 2, cv2.LINE_AA)
        cv2.line(hud, (cx + 10, cy), (cx + 48, cy), HUD_GREEN, 2, cv2.LINE_AA)
        cv2.line(hud, (cx, cy + 10), (cx, cy + 32), HUD_GREEN, 2, cv2.LINE_AA)

    def _draw_track_overlay(
        self,
        hud: np.ndarray,
        st: TrackState,
        is_primary: bool,
        w: int,
        h: int,
    ) -> None:
        # Enforce square bounding box outline turning RED immediately on detection
        bx, by, bw, bh = st.bbox
        side = max(bw, bh, 26)
        cx, cy = int(st.filtered_center[0]), int(st.filtered_center[1])
        sq_box = (cx - side // 2, cy - side // 2, side, side)

        # Full-screen tracking crosshairs locked onto primary target center
        if is_primary:
            cv2.line(hud, (0, cy), (max(0, sq_box[0] - 4), cy), HUD_GREEN, 1, cv2.LINE_AA)
            cv2.line(hud, (min(w, sq_box[0] + side + 4), cy), (w, cy), HUD_GREEN, 1, cv2.LINE_AA)
            cv2.line(hud, (cx, 0), (cx, max(0, sq_box[1] - 4)), HUD_GREEN, 1, cv2.LINE_AA)
            cv2.line(hud, (cx, min(h, sq_box[1] + side + 4)), (cx, h), HUD_GREEN, 1, cv2.LINE_AA)

        # Flight history trail
        if len(st.trail) > 1:
            pts = np.array(st.trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(hud, [pts], False, HUD_GREEN_DIM if not is_primary else HUD_AMBER, 1, cv2.LINE_AA)

        # Kalman-predicted probable trajectory path + uncertainty cone (fast direct draw, zero frame copy)
        if st.predicted_points:
            prev_pt = (cx, cy)
            for idx, ((px, py), rad) in enumerate(zip(st.predicted_points, st.uncertainty_radii)):
                ipx, ipy = int(px), int(py)
                if idx % 2 == 1:
                    cv2.circle(hud, (ipx, ipy), int(rad), (130, 120, 30), 1, cv2.LINE_AA)
                if idx % 2 == 0:
                    cv2.line(hud, prev_pt, (ipx, ipy), HUD_CYAN, 2, cv2.LINE_AA)
                else:
                    cv2.circle(hud, (ipx, ipy), 3, HUD_CYAN, -1, cv2.LINE_AA)
                prev_pt = (ipx, ipy)

            # Arrowhead at predicted horizon endpoint
            end_x, end_y = int(st.predicted_points[-1][0]), int(st.predicted_points[-1][1])
            _draw_outlined_text(
                hud,
                f"PRED {self.cfg.prediction_horizon_s:.1f}s ({int(st.prediction_prob * 100)}%)",
                (min(w - 170, max(10, end_x + 8)), min(h - 20, max(20, end_y - 8))),
                0.42,
                HUD_CYAN,
                1,
            )

        # Immediate RED square box outline for ALL detected drones
        box_color = HUD_RED if is_primary else (30, 55, 255)
        _draw_corner_box(hud, sq_box, box_color, thickness=3 if is_primary else 2, corner_len=14, draw_full_square=True)

        tag = f"T{st.track_id} {st.label} {int(st.confidence * 100)}% | {st.speed_km_h:.0f}km/h"
        _draw_outlined_text(hud, tag, (max(8, sq_box[0]), max(18, sq_box[1] - 8)), 0.46, box_color, 1)

    def _draw_left_telemetry(self, hud: np.ndarray, primary: Optional[TrackState], confirmed_tracks: List[TrackState]) -> None:
        y = 28
        _draw_outlined_text(hud, "TARGET SELECTOR", (24, y), 0.54, HUD_GREEN, 1)
        y += 20
        _draw_outlined_text(hud, f"Detector: {self.cfg.detector_mode}", (24, y), 0.48, HUD_GREEN, 1)
        y += 19
        roster = " ".join(
            f"T{st.track_id}*" if (primary and st.track_id == primary.track_id) else f"T{st.track_id}"
            for st in confirmed_tracks[:5]
        ) or "NONE"
        _draw_outlined_text(hud, f"Drones ({len(confirmed_tracks)}): {roster}", (24, y), 0.48, HUD_GREEN, 1)
        y += 19
        _draw_outlined_text(hud, f"Airspace Scale: {int(self.cfg.virtual_airspace_width_m)}m", (24, y), 0.48, HUD_GREEN, 1)

        y += 30
        _draw_outlined_text(hud, "TARGET TRACKING", (24, y), 0.54, HUD_RED if primary else HUD_GREEN, 1)
        y += 20
        if primary is not None:
            _draw_outlined_text(hud, f"Lock ID: T-{primary.track_id:02d} [{primary.label}]", (24, y), 0.48, HUD_RED, 1)
            y += 19
            _draw_outlined_text(hud, f"Speed: {primary.speed_m_s:5.1f} m/s ({primary.speed_km_h:5.1f} km/h)", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, f"Heading: {primary.heading_deg:05.1f} deg", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, f"Est. Range: {primary.est_range_m:5.1f} m | Alt: {primary.est_altitude_m:4.1f} m", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, f"Maneuver: {primary.maneuver_state} ({primary.g_load:.1f}G)", (24, y), 0.46, HUD_AMBER, 1)
            y += 19
            _draw_outlined_text(hud, f"Path Prob: {int(primary.prediction_prob * 100)}%", (24, y), 0.48, HUD_CYAN, 1)
        else:
            _draw_outlined_text(hud, "Lock ID: NONE", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, "Speed: --- m/s", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, "Heading: --- deg", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, "Est. Range: --- m", (24, y), 0.48, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, "Path Prob: --- %", (24, y), 0.48, HUD_GREEN, 1)

    def _draw_center_banner(self, hud: np.ndarray, primary: Optional[TrackState], tracks: List[TrackState], w: int, h: int) -> None:
        title = f"{self.cfg.project_name} // EO-IR SEEKER"
        sub = ">>>>> YOLO + KALMAN PREDICTOR <<<<<"
        _draw_outlined_text(hud, title, (w // 2 - 175, 28), 0.58, HUD_GREEN, 2)
        _draw_outlined_text(hud, sub, (w // 2 - 170, 50), 0.48, HUD_GREEN, 1)

        if primary is not None:
            confirmed_n = sum(1 for st in tracks if (st.track_id == primary.track_id) or not (st.source == "MOTION" and st.age_frames < 4))
            mode_txt = f"SENSOR MODE: SWARM LOCK [{confirmed_n} TARGETS]" if confirmed_n >= 2 else "SENSOR MODE: TRACKING [TARGET LOCKED]"
            mode_col = HUD_RED
        else:
            mode_txt = "SENSOR MODE: SCANNING"
            mode_col = HUD_GREEN
        _draw_outlined_text(hud, mode_txt, (w // 2 - 175, int(h * 0.84)), 0.56, mode_col, 2)

    def _draw_right_telemetry(
        self,
        hud: np.ndarray,
        primary: Optional[TrackState],
        fps: float,
        source_label: str,
        yolo_status: str,
        w: int,
    ) -> None:
        rx = w - 315
        y = 28
        sensor_name = SENSOR_MODES[self.cfg.sensor_mode_idx % len(SENSOR_MODES)]
        snd_state = "ON (1x)" if self.cfg.sound_enabled else "MUTED"

        _draw_outlined_text(hud, "TEST SETTINGS", (rx, y), 0.54, HUD_GREEN, 1)
        y += 20
        src_disp = source_label if len(source_label) <= 22 else f"{source_label[:19]}..."
        _draw_outlined_text(hud, f"Source: {src_disp}", (rx, y), 0.46, HUD_GREEN, 1)
        y += 19
        _draw_outlined_text(hud, f"Sensor: {sensor_name} | FPS: {fps:.1f}", (rx, y), 0.46, HUD_GREEN, 1)
        y += 19
        _draw_outlined_text(hud, f"YOLO: {yolo_status[:24]}", (rx, y), 0.46, HUD_GREEN, 1)
        y += 19
        _draw_outlined_text(hud, f"Buzzer Alert: {snd_state}", (rx, y), 0.46, HUD_GREEN, 1)

        y += 28
        _draw_outlined_text(hud, "TRACKER DATA", (rx, y), 0.54, HUD_GREEN, 1)
        y += 20
        if primary is not None:
            tx, ty = int(primary.filtered_center[0]), int(primary.filtered_center[1])
            vx, vy = primary.velocity_px
            px, py = primary.predicted_points[-1] if primary.predicted_points else (tx, ty)
            _draw_outlined_text(hud, f"Target XY: {tx}, {ty}", (rx, y), 0.46, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, f"Pred XY (+{self.cfg.prediction_horizon_s:.1f}s): {int(px)}, {int(py)}", (rx, y), 0.46, HUD_CYAN, 1)
            y += 19
            _draw_outlined_text(hud, f"Vel (Vx,Vy): {vx:+.0f}, {vy:+.0f} px/s", (rx, y), 0.46, HUD_GREEN, 1)
        else:
            _draw_outlined_text(hud, "Target XY: ---, ---", (rx, y), 0.46, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, "Pred XY: ---, ---", (rx, y), 0.46, HUD_GREEN, 1)
            y += 19
            _draw_outlined_text(hud, "Vel (Vx,Vy): 0, 0 px/s", (rx, y), 0.46, HUD_GREEN, 1)

    def _extract_seeker_patch(
        self,
        sensor_frame: np.ndarray,
        primary: Optional[TrackState],
        fw: int,
        fh: int,
    ) -> np.ndarray:
        if primary is not None:
            cx, cy = int(primary.filtered_center[0]), int(primary.filtered_center[1])
            _, _, bw, bh = primary.bbox
            crop_half = max(48, int(max(bw, bh) * 1.45))
        else:
            cx, cy = fw // 2, fh // 2
            crop_half = 80
        crop_half = min(crop_half, min(fw, fh) // 2 - 2)
        cx = int(np.clip(cx, crop_half, fw - crop_half))
        cy = int(np.clip(cy, crop_half, fh - crop_half))
        return sensor_frame[cy - crop_half : cy + crop_half, cx - crop_half : cx + crop_half].copy()

    def _draw_seeker_inset(
        self,
        hud: np.ndarray,
        seeker_patch: np.ndarray,
        primary: Optional[TrackState],
        w: int,
        h: int,
    ) -> None:
        box_w, box_h = 260, 210
        x1 = w - box_w - 22
        y1 = h - box_h - 22
        zoomed = cv2.resize(seeker_patch, (box_w, box_h), interpolation=cv2.INTER_LINEAR)

        # Mini reticle inside SEEKER VIEW
        mcx, mcy = box_w // 2, box_h // 2
        ret_col = HUD_RED if primary is not None else HUD_GREEN_DIM
        cv2.line(zoomed, (mcx - 16, mcy), (mcx - 5, mcy), ret_col, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mcx + 5, mcy), (mcx + 16, mcy), ret_col, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mcx, mcy - 16), (mcx, mcy - 5), ret_col, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mcx, mcy + 5), (mcx, mcy + 16), ret_col, 1, cv2.LINE_AA)

        hud[y1 : y1 + box_h, x1 : x1 + box_w] = zoomed
        border_col = HUD_RED if primary is not None else HUD_GREEN_DIM
        cv2.rectangle(hud, (x1, y1), (x1 + box_w, y1 + box_h), border_col, 2, cv2.LINE_AA)
        _draw_outlined_text(hud, "SEEKER VIEW", (x1 + 8, y1 + 20), 0.52, HUD_GREEN, 1)

    def _draw_command_bar(self, hud: np.ndarray, h: int) -> None:
        _draw_outlined_text(hud, "TRACKER COMMANDS", (24, h - 46), 0.50, HUD_GREEN, 1)
        cmds = "[N] Next Drone   [H] Sensor Mode   [D] Detector   [M] Buzzer   [R] Radar Scope   [B] Screen ROI   [V] Reset   [Q] Quit"
        _draw_outlined_text(hud, cmds, (24, h - 22), 0.42, HUD_GREEN, 1)
