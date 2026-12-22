"""OpenCV Kalman Filter target tracker and NumPy trajectory predictor."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple
import math
import time

import cv2
import numpy as np

from config import AppConfig


@dataclass
class Detection:
    """Single frame object detection result."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    label: str
    source: str  # "YOLO" or "MOTION"

    @property
    def center(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w * 0.5, y + h * 0.5)


@dataclass
class TrackState:
    """Tracked drone state, kinematics, threat metrics, and Kalman diagnostics."""

    track_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    filtered_center: Tuple[float, float]
    velocity_px: Tuple[float, float]
    accel_px: Tuple[float, float]
    speed_px_s: float
    speed_m_s: float
    speed_km_h: float
    heading_deg: float
    azimuth_deg: float
    est_range_m: float
    est_altitude_m: float
    confidence: float
    prediction_prob: float
    predicted_points: List[Tuple[float, float]]
    predicted_times: List[float]
    uncertainty_radii: List[float]
    trail: List[Tuple[float, float]]
    missed_frames: int
    age_frames: int
    source: str
    lock_duration_s: float
    kalman_error_px: float
    cov_trace: float
    error_history: List[float]
    threat_score: int
    threat_level: str
    ttca_s: Optional[float]
    maneuver_state: str
    g_load: float
    turn_rate_dps: float
    state_vector: Tuple[float, float, float, float, float, float]


@dataclass
class SwarmMetrics:
    """Multi-drone formation & airspace density metrics."""

    active_count: int
    swarm_spread_m: float
    closest_pair_m: Optional[float]
    engagement_status: str


class KalmanTargetTrack:
    """Single target tracked via 6-state OpenCV KalmanFilter [x, y, vx, vy, ax, ay]."""

    def __init__(self, track_id: int, det: Detection, cfg: AppConfig, frame_shape: Tuple[int, int]) -> None:
        self.track_id = track_id
        self.cfg = cfg
        self.frame_h, self.frame_w = frame_shape
        self.label = det.label
        self.source = det.source
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.missed_frames = 0
        self.age_frames = 1
        self.last_update_t = time.monotonic()

        cx, cy = det.center
        self.raw_center = (cx, cy)
        self.trail: Deque[Tuple[float, float]] = deque(maxlen=cfg.trail_length)
        self.trail.append((cx, cy))

        # 6-state constant-acceleration Kalman Filter: [x, y, vx, vy, ax, ay]^T
        self.kf = cv2.KalmanFilter(6, 2)
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        self.kf.processNoiseCov = np.diag([2.0, 2.0, 12.0, 12.0, 25.0, 25.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([16.0, 16.0]).astype(np.float32)
        self.kf.errorCovPost = np.diag([50.0, 50.0, 150.0, 150.0, 250.0, 250.0]).astype(np.float32)
        self.kf.statePost = np.array([[cx], [cy], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
        self._set_dt(1.0 / 30.0)

        self._innovation_ema = 5.0
        self.speed_history: Deque[float] = deque(maxlen=60)
        self.error_history: Deque[float] = deque(maxlen=36)
        self.created_at = time.monotonic()
        self._prev_heading_deg: Optional[float] = None

    def _set_dt(self, dt: float) -> None:
        """Update Kalman state transition matrix A for variable frame delta time."""
        dt = float(np.clip(dt, 1.0 / 120.0, 0.25))
        half_dt2 = 0.5 * dt * dt
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, dt, 0, half_dt2, 0],
                [0, 1, 0, dt, 0, half_dt2],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 0.85, 0],   # Mild acceleration damping for smooth arcs
                [0, 0, 0, 0, 0, 0.85],
            ],
            dtype=np.float32,
        )

    def predict_step(self, dt: float) -> Tuple[float, float]:
        """Advance Kalman state one step forward."""
        self._set_dt(dt)
        pred = self.kf.predict()
        return float(pred[0, 0]), float(pred[1, 0])

    def update(self, det: Optional[Detection], dt: float) -> TrackState:
        """Predict and optionally correct with a matched detection."""
        pred_x, pred_y = self.predict_step(dt)

        if det is not None:
            cx, cy = det.center
            meas = np.array([[np.float32(cx)], [np.float32(cy)]])
            innovation = math.hypot(cx - pred_x, cy - pred_y)
            self._innovation_ema = 0.8 * self._innovation_ema + 0.2 * innovation
            self.error_history.append(innovation)

            self.kf.correct(meas)
            self.bbox = det.bbox
            self.raw_center = (cx, cy)
            self.confidence = 0.7 * self.confidence + 0.3 * det.confidence
            self.label = det.label
            self.source = det.source
            self.missed_frames = 0
            self.age_frames += 1
        else:
            self.missed_frames += 1
            self.age_frames += 1
            # Slide bounding box along predicted center when momentarily occluded
            _, _, w, h = self.bbox
            self.bbox = (int(pred_x - w * 0.5), int(pred_y - h * 0.5), w, h)
            self.raw_center = (pred_x, pred_y)

        state = self.kf.statePost.flatten()
        fx, fy = float(state[0]), float(state[1])
        vx, vy = float(state[2]), float(state[3])
        ax, ay = float(state[4]), float(state[5])

        self.trail.append((fx, fy))

        # Kinematics & calibrated radar conversion
        speed_px_s = math.hypot(vx, vy)
        meters_per_px = self.cfg.virtual_airspace_width_m / max(1, self.frame_w)
        speed_m_s = speed_px_s * meters_per_px
        speed_km_h = speed_m_s * 3.6
        self.speed_history.append(speed_km_h)

        # Navigation heading: 0 deg = North (up), 90 deg = East (right)
        heading_deg = (math.degrees(math.atan2(vx, -vy)) + 360.0) % 360.0
        # Azimuth relative to sensor centerline (-65..+65 deg forward radar sector)
        azimuth_deg = ((fx / max(1, self.frame_w)) * 2.0 - 1.0) * 65.0

        # Dynamic spatial + scale range estimate so targets sweep naturally across radar rings
        _, _, bw, bh = self.bbox
        box_diag = max(8.0, math.hypot(bw, bh))
        scale_range = self.cfg.nominal_range_m * (self.cfg.reference_drone_px / box_diag)
        rel_y = 1.0 - (fy / max(1, self.frame_h))
        elev_range = 30.0 + rel_y * (self.cfg.max_radar_range_m * 0.85)
        est_range_m = float(
            np.clip(
                0.35 * scale_range + 0.65 * elev_range,
                28.0,
                self.cfg.max_radar_range_m * 0.96,
            )
        )
        # Relative altitude estimate mapped from vertical screen position
        est_altitude_m = float(np.clip(rel_y * 140.0 + 15.0, 5.0, 180.0))

        # Future trajectory extrapolation using NumPy state propagation
        predicted_pts, pred_times, uncertainty_radii = self._extrapolate_trajectory(state)

        # Probability / prediction confidence based on innovation stability and misses
        miss_penalty = max(0.0, 1.0 - 0.05 * self.missed_frames)
        innov_penalty = math.exp(-self._innovation_ema / 45.0)
        age_bonus = min(1.0, self.age_frames / 8.0)
        prediction_prob = float(np.clip(0.97 * miss_penalty * innov_penalty * (0.65 + 0.35 * age_bonus), 0.15, 0.99))

        # Time-to-Closest-Approach (TTCA) to sensor center reticle
        cx0, cy0 = self.frame_w * 0.5, self.frame_h * 0.5
        rx, ry = fx - cx0, fy - cy0
        v_sq = vx * vx + vy * vy
        ttca_s: Optional[float] = None
        if v_sq > 25.0:
            t_closest = -(rx * vx + ry * vy) / v_sq
            if 0.05 <= t_closest <= 15.0:
                ttca_s = float(t_closest)

        # Threat scoring (0..100) from proximity, speed, and inbound trajectory
        range_factor = float(np.clip(1.0 - (est_range_m / self.cfg.max_radar_range_m), 0.0, 1.0))
        speed_factor = float(np.clip(speed_km_h / 75.0, 0.0, 1.0))
        inbound_bonus = 0.25 if ttca_s is not None else 0.0
        threat_score = int(np.clip((0.45 * range_factor + 0.35 * speed_factor + inbound_bonus) * 100.0, 5, 99))
        if threat_score >= 70:
            threat_level = "HIGH"
        elif threat_score >= 42:
            threat_level = "MED"
        else:
            threat_level = "LOW"

        cov_trace = float(np.trace(self.kf.errorCovPost[:2, :2]))
        lock_duration_s = max(0.0, time.monotonic() - self.created_at)

        # Turn rate (deg/s), G-load, and maneuver state classification
        turn_rate_dps = 0.0
        if self._prev_heading_deg is not None and dt > 1e-3:
            dh = (heading_deg - self._prev_heading_deg + 180.0) % 360.0 - 180.0
            turn_rate_dps = float(np.clip(dh / dt, -240.0, 240.0))
        self._prev_heading_deg = heading_deg

        accel_m_s2 = math.hypot(ax, ay) * meters_per_px
        g_load = float(np.clip(1.0 + accel_m_s2 / 9.81, 1.0, 6.5))

        if speed_m_s < 2.5:
            maneuver_state = "HOVER"
        elif abs(turn_rate_dps) > 48.0 or g_load > 2.2:
            maneuver_state = "EVASIVE TURN"
        elif abs(vy) > abs(vx) * 1.35 and speed_m_s > 4.5:
            maneuver_state = "CLIMBING" if vy < 0 else "DIVING"
        elif abs(turn_rate_dps) > 18.0:
            maneuver_state = "BANKING"
        elif accel_m_s2 > 4.5:
            maneuver_state = "ACCELERATING"
        else:
            maneuver_state = "CRUISING"

        return TrackState(
            track_id=self.track_id,
            label=self.label,
            bbox=self.bbox,
            center=self.raw_center,
            filtered_center=(fx, fy),
            velocity_px=(vx, vy),
            accel_px=(ax, ay),
            speed_px_s=speed_px_s,
            speed_m_s=speed_m_s,
            speed_km_h=speed_km_h,
            heading_deg=heading_deg,
            azimuth_deg=azimuth_deg,
            est_range_m=est_range_m,
            est_altitude_m=est_altitude_m,
            confidence=self.confidence,
            prediction_prob=prediction_prob,
            predicted_points=predicted_pts,
            predicted_times=pred_times,
            uncertainty_radii=uncertainty_radii,
            trail=list(self.trail),
            missed_frames=self.missed_frames,
            age_frames=self.age_frames,
            source=self.source,
            lock_duration_s=lock_duration_s,
            kalman_error_px=float(self._innovation_ema),
            cov_trace=cov_trace,
            error_history=list(self.error_history),
            threat_score=threat_score,
            threat_level=threat_level,
            ttca_s=ttca_s,
            maneuver_state=maneuver_state,
            g_load=g_load,
            turn_rate_dps=turn_rate_dps,
            state_vector=(fx, fy, vx, vy, ax, ay),
        )

    def _extrapolate_trajectory(self, state: np.ndarray) -> Tuple[List[Tuple[float, float]], List[float], List[float]]:
        """Project most probable future trajectory over prediction_horizon_s."""
        x, y, vx, vy, ax, ay = [float(v) for v in state]
        # Dampen acceleration aggressively over future horizon to avoid wild overshoot
        ax_damped = float(np.clip(ax, -180.0, 180.0))
        ay_damped = float(np.clip(ay, -180.0, 180.0))

        steps = self.cfg.prediction_steps
        times = np.linspace(0.25, self.cfg.prediction_horizon_s, steps)
        points: List[Tuple[float, float]] = []
        pred_times: List[float] = [float(t) for t in times]
        radii: List[float] = []

        pos_cov = float(np.sqrt(max(1.0, self.kf.errorCovPost[0, 0] + self.kf.errorCovPost[1, 1])))
        for t in times:
            decay = 1.0 - math.exp(-1.5 * float(t))
            px = x + vx * float(t) + 0.35 * ax_damped * (float(t) ** 2) * (1.0 - 0.5 * decay)
            py = y + vy * float(t) + 0.35 * ay_damped * (float(t) ** 2) * (1.0 - 0.5 * decay)
            points.append((px, py))
            radii.append(max(6.0, pos_cov * 0.35 + float(t) * (12.0 + 0.3 * self._innovation_ema)))

        return points, pred_times, radii


class MultiTargetTracker:
    """Manages multiple active Kalman tracks with global nearest-neighbor association."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._next_id = 1
        self.tracks: List[KalmanTargetTrack] = []
        self.primary_track_id: Optional[int] = None
        self.total_tracks_seen: int = 0
        self.lost_tracks_count: int = 0
        self._prev_high_ids: set[int] = set()
        self.last_high_threat_triggered: bool = False

    def reset(self) -> None:
        """Clear all active tracks and reset lock."""
        self.tracks.clear()
        self.primary_track_id = None
        self.total_tracks_seen = 0
        self.lost_tracks_count = 0
        self._prev_high_ids.clear()
        self.last_high_threat_triggered = False

    def select_primary_lock(self, track_id: int) -> bool:
        """Manually lock onto a specific track ID (e.g., clicked in UI table)."""
        if any(t.track_id == track_id for t in self.tracks):
            self.primary_track_id = track_id
            return True
        return False

    def cycle_primary_lock(self) -> Optional[int]:
        """Switch primary lock to the next confirmed drone in multi-target mode."""
        confirmed = [t.track_id for t in self.tracks if t.age_frames >= 2 or t.source == "YOLO"]
        if not confirmed:
            confirmed = [t.track_id for t in self.tracks]
        if not confirmed:
            self.primary_track_id = None
            return None
        if self.primary_track_id in confirmed:
            idx = (confirmed.index(self.primary_track_id) + 1) % len(confirmed)
            self.primary_track_id = confirmed[idx]
        else:
            self.primary_track_id = confirmed[0]
        return self.primary_track_id

    def update(
        self,
        detections: List[Detection],
        dt: float,
        frame_shape: Tuple[int, int],
    ) -> Tuple[List[TrackState], Optional[TrackState], bool]:
        """Update all active tracks with current detections.

        Returns:
            (all_track_states, primary_track_state, newly_acquired_flag)
        """
        had_primary = self.primary_track_id is not None and any(
            t.track_id == self.primary_track_id for t in self.tracks
        )

        # Global optimal pair matching using velocity-extrapolated positions (prevents ID swap on cross)
        candidate_pairs: List[Tuple[float, int, int]] = []
        for t_idx, track in enumerate(self.tracks):
            state = track.kf.statePost.flatten()
            pred_x = float(state[0]) + float(state[2]) * dt
            pred_y = float(state[1]) + float(state[3]) * dt
            for d_idx, det in enumerate(detections):
                cx, cy = det.center
                dist = math.hypot(cx - pred_x, cy - pred_y)
                if dist < 165.0:
                    candidate_pairs.append((dist, t_idx, d_idx))

        candidate_pairs.sort(key=lambda item: item[0])
        matched_track_indices = set()
        matched_det_indices = set()
        track_assignments: List[Optional[Detection]] = [None] * len(self.tracks)

        for _, t_idx, d_idx in candidate_pairs:
            if t_idx in matched_track_indices or d_idx in matched_det_indices:
                continue
            matched_track_indices.add(t_idx)
            matched_det_indices.add(d_idx)
            track_assignments[t_idx] = detections[d_idx]

        states: List[TrackState] = []
        surviving_tracks: List[KalmanTargetTrack] = []

        for track, det in zip(self.tracks, track_assignments):
            st = track.update(det, dt)
            if st.missed_frames <= self.cfg.max_missed_frames:
                surviving_tracks.append(track)
                states.append(st)
            elif track.age_frames >= 3 or track.source == "YOLO":
                self.lost_tracks_count += 1

        # Spawn new Kalman tracks only for genuinely distinct unmatched detections (avoid YOLO+Motion duplicates)
        new_confirmed = False
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det_indices:
                dcx, dcy = det.center
                duplicate = False
                for existing in surviving_tracks:
                    ex, ey, ew, eh = existing.bbox
                    ecx, ecy = ex + ew * 0.5, ey + eh * 0.5
                    gate = max(55.0, 0.75 * max(ew, eh, det.bbox[2], det.bbox[3]))
                    if math.hypot(dcx - ecx, dcy - ecy) < gate:
                        duplicate = True
                        break
                if duplicate:
                    continue
                new_track = KalmanTargetTrack(self._next_id, det, self.cfg, frame_shape)
                self._next_id += 1
                self.total_tracks_seen += 1
                st = new_track.update(det, dt)
                surviving_tracks.append(new_track)
                states.append(st)
                if det.source == "YOLO":
                    new_confirmed = True

        self.tracks = surviving_tracks

        # Choose primary target (prefer confirmed/YOLO highest threat, keep existing lock if alive)
        primary_state: Optional[TrackState] = None
        if states:
            for st in states:
                if st.track_id == self.primary_track_id:
                    primary_state = st
                    break
            if primary_state is None:
                confirmed = [s for s in states if s.source == "YOLO" or s.age_frames >= 3]
                pool = confirmed if confirmed else states
                primary_state = max(pool, key=lambda s: (s.source == "YOLO", s.threat_score, s.confidence))
                self.primary_track_id = primary_state.track_id
        else:
            self.primary_track_id = None

        confirmed_high_ids = {
            st.track_id
            for st in states
            if st.threat_level == "HIGH" and (st.source == "YOLO" or st.age_frames >= 2)
        }
        self.last_high_threat_triggered = bool(confirmed_high_ids - self._prev_high_ids)
        self._prev_high_ids = confirmed_high_ids

        newly_acquired = ((not had_primary) and (primary_state is not None)) or new_confirmed
        return states, primary_state, newly_acquired


def compute_swarm_metrics(
    tracks: List[TrackState],
    primary: Optional[TrackState],
    frame_width: int,
    airspace_width_m: float,
) -> SwarmMetrics:
    """Compute multi-drone formation spread, closest separation, and airspace alert."""
    confirmed = [
        st for st in tracks
        if (primary is not None and st.track_id == primary.track_id)
        or st.source == "YOLO"
        or st.age_frames >= 4
    ]
    n = len(confirmed)
    if n == 0:
        return SwarmMetrics(0, 0.0, None, "AIRSPACE CLEAR")
    if n == 1:
        return SwarmMetrics(1, 0.0, None, "SINGLE UAV LOCK")

    m_per_px = airspace_width_m / max(1, frame_width)
    dists: List[float] = []
    for i in range(n):
        x1, y1 = confirmed[i].filtered_center
        for j in range(i + 1, n):
            x2, y2 = confirmed[j].filtered_center
            dists.append(math.hypot(x2 - x1, y2 - y1) * m_per_px)

    spread = max(dists) if dists else 0.0
    closest = min(dists) if dists else None
    status = "MULTI-UAV SWARM ALERT" if n >= 3 else "DUAL UAV CONTACT"
    return SwarmMetrics(n, spread, closest, status)
