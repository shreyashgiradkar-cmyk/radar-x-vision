"""Bottom Tactical Analytics Dock for RADAR X VISION.

Displays Threat Matrix + TTCA, Predicted Trajectory Compass & Waypoints,
Spatial Coordinates + Mini Trajectory Map, and Kalman Filter Diagnostics
without altering the right-side Matplotlib Radar & Speed panel.
"""

from typing import List, Optional, Tuple
import math

import cv2
import numpy as np

from config import HUD_AMBER, HUD_CYAN, HUD_GREEN, HUD_GREEN_DIM, HUD_RED, HUD_WHITE
from tracker import TrackState, compute_swarm_metrics


def _txt(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: float = 0.45,
    color: Tuple[int, int, int] = HUD_GREEN,
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_card_frame(img: np.ndarray, x: int, y: int, w: int, h: int, title: str, accent: Tuple[int, int, int]) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), (13, 20, 15), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (35, 95, 48), 1, cv2.LINE_AA)
    # Header strip
    cv2.rectangle(img, (x, y), (x + w, y + 24), (18, 32, 22), -1)
    cv2.line(img, (x, y + 24), (x + w, y + 24), accent, 1, cv2.LINE_AA)
    _txt(img, title, x + 10, y + 17, 0.46, accent, 1)


def render_bottom_dock(
    total_width: int,
    height: int,
    tracks: List[TrackState],
    primary: Optional[TrackState],
    frame_shape: Tuple[int, int],
) -> np.ndarray:
    """Render the 4-card bottom tactical strip spanning total_width x height."""
    dock = np.full((height, total_width, 3), (8, 13, 9), dtype=np.uint8)
    pad = 8
    inner_h = height - 2 * pad
    # Four proportional columns: 24% | 26% | 26% | 24%
    w1 = int(total_width * 0.24) - pad
    w2 = int(total_width * 0.26) - pad
    w3 = int(total_width * 0.26) - pad
    w4 = total_width - (w1 + w2 + w3 + 5 * pad)

    x1 = pad
    x2 = x1 + w1 + pad
    x3 = x2 + w2 + pad
    x4 = x3 + w3 + pad

    _render_threat_card(dock, x1, pad, w1, inner_h, tracks, primary, frame_shape)
    _render_trajectory_card(dock, x2, pad, w2, inner_h, primary)
    _render_coordinates_card(dock, x3, pad, w3, inner_h, tracks, primary, frame_shape)
    _render_kalman_card(dock, x4, pad, w4, inner_h, primary)

    return dock


def _render_threat_card(
    dock: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    tracks: List[TrackState],
    primary: Optional[TrackState],
    frame_shape: Tuple[int, int],
) -> None:
    swarm = compute_swarm_metrics(tracks, primary, frame_shape[1], 250.0)
    accent = HUD_RED if (primary and primary.threat_level == "HIGH") else (HUD_AMBER if primary else HUD_GREEN)
    _draw_card_frame(dock, x, y, w, h, f"THREAT MATRIX // {swarm.engagement_status}", accent)

    if primary is None:
        _txt(dock, "STATUS: AIRSPACE CLEAR", x + 14, y + 60, 0.50, HUD_GREEN, 1)
        _txt(dock, "THREAT LEVEL: STANDBY", x + 14, y + 90, 0.46, HUD_GREEN_DIM, 1)
        _txt(dock, "TTCA: ---   |   LOCK: 0.0 s", x + 14, y + 120, 0.45, HUD_GREEN_DIM, 1)
        return

    lvl = primary.threat_level
    lvl_col = HUD_RED if lvl == "HIGH" else (HUD_AMBER if lvl == "MED" else HUD_GREEN)

    # Threat Level Badge
    cv2.rectangle(dock, (x + 12, y + 36), (x + 178, y + 72), lvl_col, 2, cv2.LINE_AA)
    _txt(dock, f"THREAT: {lvl}", x + 22, y + 60, 0.56, lvl_col, 2)
    _txt(dock, f"SCORE: {primary.threat_score}/100", x + 190, y + 59, 0.50, HUD_WHITE, 1)

    # Segmented LED Threat Severity Meter (14 bars)
    num_bars = 14
    lit_bars = int(round((primary.threat_score / 100.0) * num_bars))
    bar_w = max(8, (w - 32 - (num_bars - 1) * 4) // num_bars)
    bx0 = x + 12
    by0 = y + 86
    for i in range(num_bars):
        bx = bx0 + i * (bar_w + 4)
        if i < 5:
            col = HUD_GREEN
        elif i < 10:
            col = HUD_AMBER
        else:
            col = HUD_RED
        if i < lit_bars:
            cv2.rectangle(dock, (bx, by0), (bx + bar_w, by0 + 22), col, -1)
        else:
            cv2.rectangle(dock, (bx, by0), (bx + bar_w, by0 + 22), (28, 45, 32), 1)

    # TTCA Countdown Badge, Maneuver & Swarm Spread
    ttca_txt = f"{primary.ttca_s:.1f} s" if primary.ttca_s is not None else "DIVERGING"
    ttca_col = HUD_RED if (primary.ttca_s is not None and primary.ttca_s < 4.0) else HUD_CYAN
    _txt(dock, f"TTCA: {ttca_txt}  |  LOCK: {primary.lock_duration_s:4.1f}s", x + 12, y + 136, 0.44, ttca_col, 1)
    _txt(dock, f"MANEUVER: {primary.maneuver_state} ({primary.g_load:.1f}G)", x + 12, y + 160, 0.44, HUD_AMBER, 1)
    if swarm.active_count >= 2:
        sep_txt = f"{swarm.closest_pair_m:.0f}m" if swarm.closest_pair_m is not None else "--"
        _txt(dock, f"SWARM: {swarm.active_count} UAVs | SPREAD {swarm.swarm_spread_m:.0f}m (MIN {sep_txt})", x + 12, y + 184, 0.40, HUD_GREEN, 1)
    else:
        _txt(dock, f"TURN RATE: {primary.turn_rate_dps:+.0f} deg/s | PROB: {int(primary.prediction_prob * 100)}%", x + 12, y + 184, 0.40, HUD_CYAN, 1)


def _render_trajectory_card(
    dock: np.ndarray, x: int, y: int, w: int, h: int, primary: Optional[TrackState]
) -> None:
    _draw_card_frame(dock, x, y, w, h, "PREDICTED TRAJECTORY & COMPASS", HUD_CYAN)

    # Compass dial on left side of card
    cx = x + 68
    cy = y + 104
    radius = 48
    cv2.circle(dock, (cx, cy), radius, (35, 110, 50), 1, cv2.LINE_AA)
    cv2.circle(dock, (cx, cy), radius - 16, (22, 65, 32), 1, cv2.LINE_AA)
    _txt(dock, "N", cx - 5, cy - radius - 5, 0.40, HUD_GREEN, 1)
    _txt(dock, "S", cx - 5, cy + radius + 13, 0.40, HUD_GREEN_DIM, 1)
    _txt(dock, "W", cx - radius - 14, cy + 4, 0.40, HUD_GREEN_DIM, 1)
    _txt(dock, "E", cx + radius + 5, cy + 4, 0.40, HUD_GREEN_DIM, 1)

    if primary is None:
        _txt(dock, "NO PREDICTED WAYPOINTS", x + 138, y + 88, 0.46, HUD_GREEN_DIM, 1)
        _txt(dock, "AWAITING TARGET LOCK...", x + 138, y + 116, 0.43, HUD_GREEN_DIM, 1)
        return

    # Heading vector needle
    ang = math.radians(primary.heading_deg - 90.0)
    nx = int(cx + (radius - 6) * math.cos(ang))
    ny = int(cy + (radius - 6) * math.sin(ang))
    cv2.arrowedLine(dock, (cx, cy), (nx, ny), HUD_CYAN, 2, cv2.LINE_AA, tipLength=0.28)
    _txt(dock, f"{primary.heading_deg:05.1f} deg", cx - 28, cy + radius + 28, 0.40, HUD_CYAN, 1)

    # Waypoint Table on right side of card
    tx = x + 136
    _txt(dock, "HORIZON    PRED (X, Y)     UNCERT", tx, y + 48, 0.40, HUD_GREEN, 1)
    cv2.line(dock, (tx, y + 54), (x + w - 12, y + 54), (35, 90, 48), 1)

    pts = primary.predicted_points
    times = primary.predicted_times
    rads = primary.uncertainty_radii
    if pts and times and rads:
        sample_indices = sorted(set([min(2, len(pts) - 1), min(5, len(pts) - 1), len(pts) - 1]))
        row_y = y + 76
        for idx in sample_indices:
            px, py = pts[idx]
            t_s = times[idx]
            rad = rads[idx]
            row = f"T+{t_s:3.1f}s    ({int(px):4d}, {int(py):4d})   +/-{int(rad):2d}px"
            _txt(dock, row, tx, row_y, 0.42, HUD_WHITE if idx == sample_indices[-1] else HUD_CYAN, 1)
            row_y += 24

    # Confidence Gauge Bar
    bar_x, bar_y = tx, y + 158
    bar_w = max(80, w - (tx - x) - 16)
    fill_w = int(bar_w * primary.prediction_prob)
    _txt(dock, f"TRAJECTORY CONFIDENCE: {int(primary.prediction_prob * 100)}%", bar_x, bar_y - 6, 0.40, HUD_GREEN, 1)
    cv2.rectangle(dock, (bar_x, bar_y), (bar_x + bar_w, bar_y + 14), (25, 55, 32), -1)
    cv2.rectangle(dock, (bar_x, bar_y), (bar_x + fill_w, bar_y + 14), HUD_CYAN, -1)
    cv2.rectangle(dock, (bar_x, bar_y), (bar_x + bar_w, bar_y + 14), HUD_GREEN_DIM, 1)


def _render_coordinates_card(
    dock: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    tracks: List[TrackState],
    primary: Optional[TrackState],
    frame_shape: Tuple[int, int],
) -> None:
    _draw_card_frame(dock, x, y, w, h, "COORDINATES & SPATIAL MINIMAP", HUD_GREEN)

    # Mini tactical flight map on right half
    map_w = min(170, int(w * 0.42))
    map_h = int(map_w * 9 / 16) + 22
    mx = x + w - map_w - 12
    my = y + 40
    cv2.rectangle(dock, (mx, my), (mx + map_w, my + map_h), (8, 16, 10), -1)
    cv2.rectangle(dock, (mx, my), (mx + map_w, my + map_h), (40, 120, 55), 1)
    cv2.line(dock, (mx + map_w // 2, my), (mx + map_w // 2, my + map_h), (22, 55, 28), 1)
    cv2.line(dock, (mx, my + map_h // 2), (mx + map_w, my + map_h // 2), (22, 55, 28), 1)
    _txt(dock, "2D MULTI-DRONE MAP", mx + 2, my + map_h + 15, 0.35, HUD_GREEN_DIM, 1)

    fh, fw = frame_shape
    if primary is None:
        _txt(dock, "PIXEL XY: ---, ---", x + 12, y + 58, 0.44, HUD_GREEN_DIM, 1)
        _txt(dock, "NORM UV:  ---, ---", x + 12, y + 84, 0.44, HUD_GREEN_DIM, 1)
        _txt(dock, "POLAR:    ---m @ -- deg", x + 12, y + 110, 0.44, HUD_GREEN_DIM, 1)
        _txt(dock, "ALTITUDE: --- m", x + 12, y + 136, 0.44, HUD_GREEN_DIM, 1)
        _txt(dock, "SPEED:    --- m/s", x + 12, y + 162, 0.44, HUD_GREEN_DIM, 1)
        return

    fx, fy = primary.filtered_center
    u, v = fx / max(1, fw), fy / max(1, fh)
    _txt(dock, f"PIXEL XY: ({int(fx):4d}, {int(fy):4d})", x + 12, y + 58, 0.44, HUD_WHITE, 1)
    _txt(dock, f"NORM UV:  ({u:4.2f}, {v:4.2f})", x + 12, y + 84, 0.44, HUD_GREEN, 1)
    _txt(dock, f"POLAR:    {primary.est_range_m:5.1f}m @ {primary.azimuth_deg:+5.1f} deg", x + 12, y + 110, 0.44, HUD_GREEN, 1)
    _txt(dock, f"ALTITUDE: {primary.est_altitude_m:5.1f} m", x + 12, y + 136, 0.44, HUD_GREEN, 1)
    _txt(dock, f"SPEED:    {primary.speed_m_s:4.1f} m/s ({primary.speed_km_h:4.1f} km/h)", x + 12, y + 162, 0.43, HUD_CYAN, 1)

    # Plot ALL confirmed drones in minimap
    def _to_mini(px: float, py: float) -> Tuple[int, int]:
        sx = int(np.clip(mx + (px / max(1, fw)) * map_w, mx + 2, mx + map_w - 2))
        sy = int(np.clip(my + (py / max(1, fh)) * map_h, my + 2, my + map_h - 2))
        return (sx, sy)

    for st in tracks:
        is_pri = st.track_id == primary.track_id
        if not is_pri and st.source == "MOTION" and st.age_frames < 4:
            continue
        sx, sy = st.filtered_center
        if len(st.trail) > 1:
            t_pts = np.array([_to_mini(px, py) for px, py in st.trail], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(dock, [t_pts], False, HUD_AMBER if is_pri else (120, 180, 60), 1, cv2.LINE_AA)
        if st.predicted_points:
            p_pts = np.array([_to_mini(sx, sy)] + [_to_mini(px, py) for px, py in st.predicted_points], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(dock, [p_pts], False, HUD_CYAN if is_pri else (180, 200, 60), 1, cv2.LINE_AA)
        dot_pt = _to_mini(sx, sy)
        cv2.circle(dock, dot_pt, 4 if is_pri else 3, HUD_RED if is_pri else (30, 80, 255), -1, cv2.LINE_AA)
        _txt(dock, f"T{st.track_id}", min(mx + map_w - 18, dot_pt[0] + 4), max(my + 10, dot_pt[1] - 2), 0.32, HUD_WHITE, 1)


def _render_kalman_card(
    dock: np.ndarray, x: int, y: int, w: int, h: int, primary: Optional[TrackState]
) -> None:
    _draw_card_frame(dock, x, y, w, h, "KALMAN FILTER DIAGNOSTICS", HUD_GREEN)

    if primary is None:
        _txt(dock, "FILTER: 6-STATE CA KALMAN", x + 12, y + 56, 0.44, HUD_GREEN, 1)
        _txt(dock, "STATE:  IDLE / READY", x + 12, y + 84, 0.44, HUD_GREEN_DIM, 1)
        _txt(dock, "INNOVATION ERR: --- px", x + 12, y + 112, 0.44, HUD_GREEN_DIM, 1)
        _txt(dock, "COVARIANCE (P): ---", x + 12, y + 140, 0.44, HUD_GREEN_DIM, 1)
        return

    mode_str = "MEAS-CORRECT" if primary.missed_frames == 0 else f"COAST ({primary.missed_frames}f)"
    mode_col = HUD_GREEN if primary.missed_frames == 0 else HUD_AMBER
    _txt(dock, f"MODE: {mode_str}  |  SRC: {primary.source}", x + 12, y + 50, 0.42, mode_col, 1)
    _txt(dock, f"INNOVATION ERR: {primary.kalman_error_px:5.2f} px", x + 12, y + 74, 0.44, HUD_CYAN, 1)
    _txt(dock, f"POS COV TRACE:  {primary.cov_trace:5.1f} px^2", x + 12, y + 96, 0.43, HUD_GREEN, 1)

    sx, sy, svx, svy, sax, say = primary.state_vector
    _txt(dock, f"V=[{svx:+5.0f},{svy:+5.0f}]  A=[{sax:+5.0f},{say:+5.0f}]", x + 12, y + 120, 0.40, HUD_WHITE, 1)

    # Compact error spark-bars along bottom of Kalman card
    chart_x, chart_y = x + 12, y + 138
    chart_w, chart_h = w - 24, 46
    cv2.rectangle(dock, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h), (8, 16, 10), -1)
    cv2.rectangle(dock, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h), (30, 85, 42), 1)
    errs = primary.error_history[-28:]
    if errs:
        max_err = max(20.0, max(errs))
        step = max(4, (chart_w - 8) // max(1, len(errs)))
        for idx, err in enumerate(errs):
            bh = int(np.clip((err / max_err) * (chart_h - 8), 2, chart_h - 6))
            bx = chart_x + 4 + idx * step
            col = HUD_GREEN if err < 10.0 else (HUD_AMBER if err < 22.0 else HUD_RED)
            cv2.rectangle(dock, (bx, chart_y + chart_h - 3 - bh), (bx + max(2, step - 2), chart_y + chart_h - 3), col, -1)
    _txt(dock, "RESIDUAL ERROR (px)", chart_x + 4, chart_y + 12, 0.35, HUD_GREEN_DIM, 1)
