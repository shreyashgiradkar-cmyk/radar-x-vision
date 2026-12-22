"""Matplotlib-powered Polar Radar Scope and Speed Telemetry Side Panel (Multi-Target + Blit)."""

from collections import deque
from typing import Deque, List, Optional, Tuple
import math
import time

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from config import AppConfig
from tracker import TrackState


MAX_RADAR_LABELS = 6


class RadarPlotter:
    """Renders a live Matplotlib Polar Radar & Speed History panel into a BGR image."""

    def __init__(self, cfg: AppConfig, width: int = 400, height: int = 720) -> None:
        self.cfg = cfg
        self.width = width
        self.height = height
        self._sweep_deg = 0.0
        self._pulse_phase = 0.0
        self._speed_hist: Deque[float] = deque([0.0] * 60, maxlen=60)
        self._cached_panel: Optional[np.ndarray] = None
        self._last_render_t = 0.0
        self._last_max_r = self.cfg.max_radar_range_m

        dpi = 100
        self.fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#01050c")
        self.canvas = FigureCanvasAgg(self.fig)

        # Adapt layout cleanly for both square web scope (500x500) and tall desktop panel (400x720)
        if height <= 560:
            self.ax_polar = self.fig.add_axes([0.09, 0.35, 0.82, 0.56], projection="polar", facecolor="#040b16")
            self.ax_speed = self.fig.add_axes([0.14, 0.07, 0.80, 0.20], facecolor="#040b16")
        else:
            self.ax_polar = self.fig.add_axes([0.10, 0.39, 0.80, 0.52], projection="polar", facecolor="#0b140d")
            self.ax_speed = self.fig.add_axes([0.16, 0.07, 0.78, 0.22], facecolor="#0b140d")
        self._init_static_axes_and_artists()

    def _init_static_axes_and_artists(self) -> None:
        max_r = self.cfg.max_radar_range_m
        self._last_max_r = max_r

        # --- Static Polar Radar Grid (dynamic tactical scale + +/-65 deg FOV sector) ---
        ax = self.ax_polar
        ax.clear()
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, max_r)
        ticks = [round(max_r * f) for f in (0.25, 0.5, 0.75, 0.96)]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t}m" for t in ticks], color="#35aa45", fontsize=7)
        ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
        ax.set_xticklabels(["N", "45 deg", "E", "135 deg", "S", "225 deg", "W", "315 deg"], color="#45e055", fontsize=7.5)
        ax.grid(color="#1d5c27", linestyle="--", linewidth=0.7)
        ax.spines["polar"].set_color("#2fd446")
        ax.set_title("MATPLOTLIB RADAR SCOPE", color="#39ff5a", fontsize=10, fontweight="bold", pad=16)

        # Draw camera/sensor +/-65 deg FOV sector boundary lines on static background
        fov_rad = math.radians(65.0)
        ax.plot([-fov_rad, -fov_rad], [0, max_r], color="#2a8a3b", linestyle="-.", linewidth=1.0, alpha=0.75)
        ax.plot([fov_rad, fov_rad], [0, max_r], color="#2a8a3b", linestyle="-.", linewidth=1.0, alpha=0.75)
        arc_t = np.linspace(-fov_rad, fov_rad, 30)
        ax.fill_between(arc_t, 0, max_r, color="#17381d", alpha=0.28)

        # --- Static Speed Axes ---
        ax_s = self.ax_speed
        ax_s.clear()
        ax_s.set_ylim(0, 200)
        ax_s.set_xlim(0, 59)
        ax_s.grid(color="#1d5c27", linestyle=":", linewidth=0.6)
        ax_s.tick_params(colors="#45e055", labelsize=7)
        for spine in ax_s.spines.values():
            spine.set_color("#2fd446")
        ax_s.set_title("ESTIMATED TARGET SPEED (km/h)", color="#45e055", fontsize=8.5, fontweight="bold", pad=6)
        ax_s.set_ylabel("km/h", color="#45e055", fontsize=7.5)

        # Draw static background ONCE and snapshot pixel buffer for ultra-fast blitting
        self.canvas.draw()
        self._static_bg = self.canvas.copy_from_bbox(self.fig.bbox)

        # --- Dynamic Animated Artists ---
        (self._sweep_trail,) = ax.plot([], [], color="#1eff45", linewidth=7.0, alpha=0.14, animated=True)
        (self._sweep_line,) = ax.plot([], [], color="#39ff5a", linewidth=1.6, alpha=0.90, animated=True)

        # Trails & predicted arcs for primary + secondary targets (separated by NaN)
        (self._sec_trail_line,) = ax.plot([], [], color="#ffaa22", linewidth=1.1, alpha=0.65, animated=True)
        (self._sec_pred_line,) = ax.plot([], [], linestyle="--", color="#22ccdd", linewidth=1.2, alpha=0.80, animated=True)
        (self._trail_line,) = ax.plot([], [], color="#ff8833", linewidth=1.7, alpha=0.90, animated=True)
        (self._pred_line,) = ax.plot([], [], linestyle="--", color="#32e6ff", linewidth=2.0, alpha=0.98, animated=True)

        # Target markers + primary pulsing echo ring
        (self._sec_pts,) = ax.plot([], [], marker="o", linestyle="None", color="#ff6633", markersize=6.5, markeredgecolor="white", markeredgewidth=0.7, animated=True)
        (self._pri_echo,) = ax.plot([], [], marker="o", linestyle="None", color="None", markersize=16.0, markeredgecolor="#ff4444", markeredgewidth=1.4, animated=True)
        (self._pri_pt,) = ax.plot([], [], marker="o", linestyle="None", color="#ff2020", markersize=9.0, markeredgecolor="white", markeredgewidth=1.1, animated=True)

        # Pre-allocated target callout labels ("T1", "T2", ...)
        self._target_labels = [
            ax.text(0.0, 0.0, "", fontsize=7.5, fontweight="bold", color="#ffffff", ha="left", va="bottom", animated=True)
            for _ in range(MAX_RADAR_LABELS)
        ]

        self._status_txt = ax.text(0.5, 1.01, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=8, fontweight="bold", color="#39ff5a", animated=True)

        (self._speed_line,) = ax_s.plot(np.arange(60), np.zeros(60), color="#32e6ff", linewidth=1.8, animated=True)
        self._speed_val_txt = ax_s.text(0.98, 0.88, "0.0 km/h", transform=ax_s.transAxes, ha="right", va="top", fontsize=8, fontweight="bold", color="#32e6ff", animated=True)

    def render(
        self,
        tracks: List[TrackState],
        primary: Optional[TrackState],
        frame_shape: Tuple[int, int],
        force: bool = False,
    ) -> np.ndarray:
        """Render animated Matplotlib radar & speed panel via Agg blitting (~8-12ms)."""
        if abs(self.cfg.max_radar_range_m - self._last_max_r) > 1.0:
            self._init_static_axes_and_artists()
            force = True

        now = time.monotonic()
        if not force and self._cached_panel is not None and (now - self._last_render_t) < 0.14:
            return self._cached_panel

        self._last_render_t = now
        self._sweep_deg = (self._sweep_deg + 8.0) % 360.0
        self._pulse_phase = (self._pulse_phase + 0.45) % (2.0 * math.pi)

        if primary is not None:
            self._speed_hist.append(primary.speed_km_h)
        else:
            self._speed_hist.append(0.0)

        frame_h, frame_w = frame_shape
        max_r = self.cfg.max_radar_range_m

        # Update sweep lines
        sweep_rad = math.radians(self._sweep_deg)
        trail_rad = math.radians((self._sweep_deg - 8.0) % 360.0)
        self._sweep_line.set_data([sweep_rad, sweep_rad], [0, max_r])
        self._sweep_trail.set_data([trail_rad, trail_rad], [0, max_r])

        pri_t, pri_r = [], []
        sec_t, sec_r = [], []
        tr_t, tr_r = [], []
        pr_t, pr_r = [], []
        sec_tr_t, sec_tr_r = [], []
        sec_pr_t, sec_pr_r = [], []

        label_entries: List[Tuple[float, float, str, str]] = []
        confirmed_count = 0

        for st in tracks:
            is_primary = primary is not None and st.track_id == primary.track_id
            if not is_primary and st.source == "MOTION" and st.age_frames < 4:
                continue

            confirmed_count += 1
            theta, radius = self._screen_to_polar(st.filtered_center[0], st.est_range_m, frame_w)
            lbl_color = "#ff5555" if is_primary else "#ffaa44"
            label_entries.append((theta + 0.06, min(max_r * 0.94, radius + 12.0), f"T{st.track_id}", lbl_color))

            # Build trail & predicted trajectory in polar coords
            trail_thetas, trail_radii = self._trail_to_polar(st, frame_w, frame_h, max_r)
            pred_thetas, pred_radii = self._pred_to_polar(st, theta, radius, frame_w, frame_h, max_r)

            if is_primary:
                pri_t.append(theta)
                pri_r.append(radius)
                tr_t, tr_r = trail_thetas, trail_radii
                pr_t, pr_r = pred_thetas, pred_radii
            else:
                sec_t.append(theta)
                sec_r.append(radius)
                if trail_thetas:
                    sec_tr_t.extend(trail_thetas + [float("nan")])
                    sec_tr_r.extend(trail_radii + [float("nan")])
                if pred_thetas:
                    sec_pr_t.extend(pred_thetas + [float("nan")])
                    sec_pr_r.extend(pred_radii + [float("nan")])

        self._pri_pt.set_data(pri_t, pri_r)
        self._pri_echo.set_data(pri_t, pri_r)
        self._pri_echo.set_markersize(14.0 + 5.0 * math.sin(self._pulse_phase))
        self._sec_pts.set_data(sec_t, sec_r)
        self._trail_line.set_data(tr_t, tr_r)
        self._pred_line.set_data(pr_t, pr_r)
        self._sec_trail_line.set_data(sec_tr_t, sec_tr_r)
        self._sec_pred_line.set_data(sec_pr_t, sec_pr_r)

        # Update pre-allocated callout labels
        for idx, txt_artist in enumerate(self._target_labels):
            if idx < len(label_entries):
                lt, lr, lstr, lcol = label_entries[idx]
                txt_artist.set_position((lt, lr))
                txt_artist.set_text(lstr)
                txt_artist.set_color(lcol)
                txt_artist.set_visible(True)
            else:
                txt_artist.set_visible(False)

        if primary is not None:
            self._status_txt.set_text(f"[LOCKED T{primary.track_id} | {confirmed_count} TRACKS | {primary.est_range_m:.0f}m]")
            self._status_txt.set_color("#ff4444")
        else:
            self._status_txt.set_text("[SCANNING SECTOR +/-65 deg]")
            self._status_txt.set_color("#39ff5a")

        # Update speed curve
        ys = np.array(self._speed_hist, dtype=np.float32)
        self._speed_line.set_ydata(np.clip(ys, 0.0, 195.0))
        cur_spd = float(ys[-1]) if ys.size else 0.0
        self._speed_val_txt.set_text(f"{cur_spd:.1f} km/h")

        # Blit onto static Matplotlib background
        self.canvas.restore_region(self._static_bg)
        for artist in (
            self._sweep_trail,
            self._sweep_line,
            self._sec_trail_line,
            self._sec_pred_line,
            self._trail_line,
            self._pred_line,
            self._sec_pts,
            self._pri_echo,
            self._pri_pt,
            self._status_txt,
            *self._target_labels,
        ):
            self.ax_polar.draw_artist(artist)
        self.ax_speed.draw_artist(self._speed_line)
        self.ax_speed.draw_artist(self._speed_val_txt)
        self.canvas.blit(self.fig.bbox)

        rgba = np.asarray(self.canvas.buffer_rgba())
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
            bgr = cv2.resize(bgr, (self.width, self.height))
        self._cached_panel = bgr
        return bgr

    @staticmethod
    def _screen_to_polar(x_px: float, est_range_m: float, frame_w: int) -> Tuple[float, float]:
        """Map horizontal screen position to radar azimuth (-65..+65 deg) and range."""
        norm_x = (x_px / max(1, frame_w)) * 2.0 - 1.0
        azimuth_rad = math.radians(norm_x * 65.0)
        return azimuth_rad, est_range_m

    def _trail_to_polar(
        self, st: TrackState, frame_w: int, frame_h: int, max_r: float
    ) -> Tuple[List[float], List[float]]:
        """Project historical screen points to sweeping polar coordinates."""
        if len(st.trail) < 2:
            return [], []
        thetas: List[float] = []
        radii: List[float] = []
        cur_y = st.filtered_center[1]
        for tx, ty in st.trail[-26:]:
            th, _ = self._screen_to_polar(tx, st.est_range_m, frame_w)
            dy_m = (cur_y - ty) / max(1, frame_h) * (max_r * 0.65)
            r = float(np.clip(st.est_range_m + dy_m, 18.0, max_r * 0.96))
            thetas.append(th)
            radii.append(r)
        return thetas, radii

    def _pred_to_polar(
        self, st: TrackState, cur_theta: float, cur_r: float, frame_w: int, frame_h: int, max_r: float
    ) -> Tuple[List[float], List[float]]:
        """Project Kalman predicted path onto polar radar space."""
        if not st.predicted_points:
            return [], []
        thetas = [cur_theta]
        radii = [cur_r]
        cur_y = st.filtered_center[1]
        for px, py in st.predicted_points:
            th, _ = self._screen_to_polar(px, cur_r, frame_w)
            dy_m = (cur_y - py) / max(1, frame_h) * (max_r * 0.65)
            r = float(np.clip(cur_r + dy_m, 18.0, max_r * 0.96))
            thetas.append(th)
            radii.append(r)
        return thetas, radii
