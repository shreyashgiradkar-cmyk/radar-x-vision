"""Generates a realistic projector-friendly drone flight video for testing and demos."""

from pathlib import Path
import math

import cv2
import numpy as np


def generate_projector_demo_video(
    output_path: str = "demo_drone_flight.mp4",
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_s: float = 14.0,
    num_drones: int = 1,
) -> str:
    """Create a synthetic sky + single or multi-drone maneuvering flight video."""
    out_file = Path(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))

    total_frames = int(fps * duration_s)

    # Pre-generate realistic natural sky + clouds + optional distant horizon ridge (2x width)
    rng = np.random.default_rng(42)
    wide_w = width * 2
    noise_low = rng.normal(0.0, 1.0, (height // 18, wide_w // 18)).astype(np.float32)
    clouds = cv2.resize(noise_low, (wide_w, height), interpolation=cv2.INTER_CUBIC)
    clouds = cv2.GaussianBlur(clouds, (51, 51), 0)
    clouds = np.clip((clouds + 0.6) * 0.5, 0.0, 1.0)

    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    # Natural BGR sky gradient: deep atmospheric blue top -> warm misty horizon
    b_ch = np.clip(175 + 55 * y_norm + 35 * clouds, 0, 255)
    g_ch = np.clip(115 + 95 * y_norm + 55 * clouds, 0, 255)
    r_ch = np.clip(68 + 135 * y_norm + 65 * clouds, 0, 255)
    base_bg = cv2.merge([b_ch.astype(np.uint8), g_ch.astype(np.uint8), r_ch.astype(np.uint8)])

    # Add distant silhouetted mountain horizon along bottom 10% for realistic outdoor depth
    if num_drones > 1:
        ridge_pts = []
        for rx in range(0, wide_w + 40, 40):
            ry = int(height - 34 - 26 * abs(math.sin(rx * 0.0045)) - 14 * math.cos(rx * 0.011))
            ridge_pts.append((rx, ry))
        ridge_pts.extend([(wide_w, height), (0, height)])
        cv2.fillPoly(base_bg, [np.array(ridge_pts, dtype=np.int32)], (52, 56, 62))

    # Distinct flight profiles for up to 3 drones (crossing, climbing, swooping)
    profiles = [
        (0.50, 0.34, 0.62, -0.8, 0.46, 0.25, 1.10, 0.3, 0.90, 0.35),
        (0.52, 0.36, -0.48, 1.2, 0.34, 0.20, 0.78, -0.5, 0.75, 0.25),
        (0.48, 0.30, 0.72, 2.1, 0.62, 0.18, -0.95, 0.9, 1.05, 0.30),
    ]

    for f_idx in range(total_frames):
        t = f_idx / float(fps)
        shift_x = int(t * 14) % (wide_w - width)
        frame = base_bg[:, shift_x : shift_x + width].copy()

        for d_idx in range(max(1, min(num_drones, len(profiles)))):
            x0, ax, wx, px, y0, ay, wy, py, s0, sa = profiles[d_idx]
            cx = int(width * x0 + width * ax * math.sin(wx * t + px))
            cy = int(height * y0 + height * ay * math.sin(wy * t + py))
            vx = width * ax * wx * math.cos(wx * t + px)
            vy = height * ay * wy * math.cos(wy * t + py)
            heading_rad = math.atan2(vy, vx)
            scale = s0 + sa * math.sin(0.50 * t + d_idx)
            _draw_quadcopter(frame, cx, cy, heading_rad, scale, f_idx + d_idx * 7)

        writer.write(frame)

    writer.release()
    return str(out_file.resolve())


def _draw_quadcopter(
    frame: np.ndarray,
    cx: int,
    cy: int,
    heading_rad: float,
    scale: float,
    frame_idx: int,
) -> None:
    """Draw a crisp silhouette quadcopter with spinning rotors."""
    arm_len = int(24 * scale)
    body_r = max(5, int(7 * scale))
    rotor_r = max(6, int(10 * scale))

    # Four X-configuration arms rotated by heading
    for offset in (math.pi * 0.25, math.pi * 0.75, math.pi * 1.25, math.pi * 1.75):
        ang = heading_rad + offset
        rx = int(cx + arm_len * math.cos(ang))
        ry = int(cy + arm_len * math.sin(ang))
        cv2.line(frame, (cx, cy), (rx, ry), (28, 30, 32), max(2, int(3 * scale)), cv2.LINE_AA)
        # Motor hub
        cv2.circle(frame, (rx, ry), max(2, int(3 * scale)), (18, 18, 20), -1, cv2.LINE_AA)
        # Spinning rotor disc blur
        blade_ang = (frame_idx * 0.9 + offset)
        bx = int(rotor_r * math.cos(blade_ang))
        by = int(rotor_r * math.sin(blade_ang))
        cv2.line(frame, (rx - bx, ry - by), (rx + bx, ry + by), (45, 48, 52), 2, cv2.LINE_AA)
        cv2.circle(frame, (rx, ry), rotor_r, (70, 72, 75), 1, cv2.LINE_AA)

    # Central fuselage + nose indicator + tactical red strobe light
    cv2.ellipse(
        frame,
        (cx, cy),
        (int(body_r * 1.5), body_r),
        math.degrees(heading_rad),
        0,
        360,
        (20, 22, 24),
        -1,
        cv2.LINE_AA,
    )
    if (frame_idx % 12) < 4:
        cv2.circle(frame, (cx, cy), max(2, int(2.5 * scale)), (40, 45, 245), -1, cv2.LINE_AA)


if __name__ == "__main__":
    path = generate_projector_demo_video()
    print(f"Generated demo projector drone video at: {path}")
