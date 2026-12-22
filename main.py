"""Drone Radar & Trajectory Predictor - Course Project Main Application."""

import argparse
from pathlib import Path
import shutil
import subprocess
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from config import AppConfig, DETECTOR_MODES, SENSOR_MODES
from bottom_dock import render_bottom_dock
from detector import DroneDetector
from generate_demo_video import generate_projector_demo_video
from hud_renderer import HUDRenderer
from radar_plotter import RadarPlotter
from sound_alert import SoundAlert
from tracker import MultiTargetTracker


def discover_cameras(max_index: int = 5, skip_indices: Tuple[int, ...] = ()) -> list[int]:
    """Probe available webcam indices safely (including DroidCam / Iriun virtual cameras)."""
    available = list(skip_indices)
    for idx in range(max_index):
        if idx in skip_indices:
            continue
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        available.append(idx)
                        break
            except Exception:
                pass
            finally:
                if cap is not None:
                    cap.release()
    return sorted(set(available))


def prompt_video_source() -> Tuple[Union[int, str], str]:
    """Interactive startup menu to select phone webcam, IP stream, video file, or demo."""
    print("\n=== RADAR X VISION — DRONE TRACKER & PREDICTOR ===")
    print("1) Phone / Laptop Webcam (DroidCam / Iriun / USB Camera)")
    print("2) IP / RTSP / HTTP Stream URL (e.g. IP Webcam app)")
    print("3) Local Drone Video File (.mp4 / .avi)")
    print("4) Built-in Single-Drone Demo Video (auto-generated)")
    print("5) Built-in Multi-Drone Swarm Demo Video (3 drones, auto-generated)")

    choice = input("\nSelect video source [1-5, default=4]: ").strip() or "4"

    if choice == "1":
        cams = discover_cameras()
        print(f"Detected camera indices: {cams if cams else 'None auto-detected (try 0 or 1)'}")
        idx_str = input("Enter camera index [default=0]: ").strip() or "0"
        idx = int(idx_str)
        return idx, f"CAM-{idx}"

    if choice == "2":
        url = input("Enter stream URL (e.g. http://192.168.1.10:8080/video): ").strip()
        return url, "IP-STREAM"

    if choice == "3":
        fpath = input("Enter path to video file: ").strip().strip('"')
        return fpath, Path(fpath).name

    if choice == "5":
        multi_path = Path(__file__).parent / "demo_multi_drone.mp4"
        if not multi_path.exists():
            print("Generating synthetic multi-drone swarm flight video...")
            generate_projector_demo_video(str(multi_path), num_drones=3)
        return str(multi_path), "MULTI-DRONE-DEMO"

    demo_path = Path(__file__).parent / "demo_drone_flight.mp4"
    if not demo_path.exists():
        print("Generating synthetic demo drone flight video...")
        generate_projector_demo_video(str(demo_path))
    return str(demo_path), "DEMO-VIDEO"


def open_capture(source: Union[int, str]) -> cv2.VideoCapture:
    """Open webcam index (trying MSMF first for DroidCam compatibility) or video/stream."""
    if isinstance(source, int):
        for backend in (cv2.CAP_MSMF, cv2.CAP_ANY, cv2.CAP_DSHOW):
            cap = None
            try:
                cap = cv2.VideoCapture(source, backend)
                if cap.isOpened():
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return cap
            except Exception:
                pass
            if cap is not None:
                cap.release()
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source)


def select_projector_roi(frame: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Allow the user to draw a box around the projector screen so room clutter is ignored."""
    win = "Draw Projector Screen ROI & Press ENTER (or ESC to cancel)"
    rect = cv2.selectROI(win, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(win)
    x, y, w, h = rect
    if w < 20 or h < 20:
        return None
    fh, fw = frame.shape[:2]
    return (x / fw, y / fh, w / fw, h / fh)


def run_app(
    source: Union[int, str],
    source_label: str,
    cfg: AppConfig,
    headless_frames: int = 0,
    save_snapshot: Optional[str] = None,
    output_video: Optional[str] = None,
) -> None:
    """Main real-time detection, Kalman tracking, HUD, and Matplotlib radar loop."""
    cap = open_capture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    detector = DroneDetector(cfg)
    tracker = MultiTargetTracker(cfg)
    hud_renderer = HUDRenderer(cfg)
    radar_plotter = RadarPlotter(cfg, width=cfg.radar_panel_width, height=cfg.frame_height)
    sound_alert = SoundAlert(enabled=cfg.sound_enabled, cooldown_s=cfg.buzzer_cooldown_s)

    is_headless = headless_frames > 0 or output_video is not None
    window_name = "RADAR X VISION // EO-IR Seeker & Kalman Predictor"
    if not is_headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 24.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_writer: Optional[cv2.VideoWriter] = None

    prev_t = time.monotonic()
    fps_ema = src_fps
    frame_count = 0
    is_video_file = isinstance(source, str) and not source.startswith(("http://", "https://", "rtsp://"))

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                if is_video_file and output_video is None and headless_frames == 0:
                    # Loop video file smoothly for continuous projector testing
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    tracker.reset()
                    detector.reset_motion_model()
                    continue
                break

            frame = cv2.resize(raw_frame, (cfg.frame_width, cfg.frame_height))
            if output_video is not None or headless_frames > 0:
                # Use exact source frame period when rendering offline so physics/speed match real-time
                dt = 1.0 / src_fps
                fps_ema = src_fps
            else:
                now = time.monotonic()
                dt = max(1e-3, now - prev_t)
                prev_t = now
                fps_ema = 0.88 * fps_ema + 0.12 * (1.0 / dt)

            detections = detector.detect(frame)
            tracks, primary, _ = tracker.update(detections, dt, frame.shape[:2])

            if tracker.last_high_threat_triggered:
                sound_alert.trigger_lock_buzzer()

            hud_frame = hud_renderer.render(
                raw_frame=frame,
                tracks=tracks,
                primary=primary,
                fps=fps_ema,
                source_label=source_label,
                yolo_status=detector.yolo_status,
            )

            if cfg.show_radar_panel:
                radar_img = radar_plotter.render(
                    tracks,
                    primary,
                    frame.shape[:2],
                    force=(frame_count == 0 or (output_video is not None and frame_count % 2 == 0)),
                )
                top_row = np.hstack([hud_frame, radar_img])
            else:
                top_row = hud_frame

            bottom_bar = render_bottom_dock(
                total_width=top_row.shape[1],
                height=cfg.bottom_panel_height,
                tracks=tracks,
                primary=primary,
                frame_shape=frame.shape[:2],
            )
            display_frame = np.vstack([top_row, bottom_bar])

            if output_video is not None:
                if video_writer is None:
                    dh, dw = display_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(output_video, fourcc, src_fps, (dw, dh))
                video_writer.write(display_frame)

            frame_count += 1
            if save_snapshot and frame_count == min(max(1, headless_frames), 45):
                cv2.imwrite(save_snapshot, display_frame)

            if headless_frames > 0 and frame_count >= headless_frames:
                break
            if output_video is not None and total_src_frames > 0 and frame_count >= total_src_frames:
                break
            if is_headless:
                continue

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key in (ord("h"), ord("H")):
                cfg.sensor_mode_idx = (cfg.sensor_mode_idx + 1) % len(SENSOR_MODES)
            elif key in (ord("d"), ord("D")):
                cur = DETECTOR_MODES.index(cfg.detector_mode)
                cfg.detector_mode = DETECTOR_MODES[(cur + 1) % len(DETECTOR_MODES)]
                detector.reset_motion_model()
            elif key in (ord("m"), ord("M")):
                cfg.sound_enabled = sound_alert.toggle()
            elif key in (ord("r"), ord("R")):
                cfg.show_radar_panel = not cfg.show_radar_panel
            elif key in (ord("n"), ord("N"), 9):  # N or Tab to cycle target lock
                tracker.cycle_primary_lock()
            elif key in (ord("v"), ord("V")):
                tracker.reset()
            elif key in (ord("b"), ord("B")):
                roi = select_projector_roi(frame)
                cfg.roi_norm = roi
                detector.reset_motion_model()
                tracker.reset()
            elif key in (ord("c"), ord("C")):
                # Clear ROI back to full frame
                cfg.roi_norm = None
                detector.reset_motion_model()
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
            if output_video is not None:
                _transcode_to_h264(output_video)
        if not is_headless:
            cv2.destroyAllWindows()


def _transcode_to_h264(video_path: str) -> None:
    """Convert OpenCV mp4v output into universally playable H.264 (yuv420p) if ffmpeg is available."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return

    src = Path(video_path)
    tmp = src.with_suffix(".h264_tmp.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(src)
    elif tmp.exists():
        tmp.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visual Drone Radar Simulator & Kalman Trajectory Predictor")
    parser.add_argument("--source", type=str, default=None, help="Camera index (0,1..), stream URL, video path, or 'demo'")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model weights path (default: yolov8n.pt)")
    parser.add_argument("--mode", choices=DETECTOR_MODES, default="HYBRID", help="Detector mode")
    parser.add_argument("--sensor", choices=SENSOR_MODES, default="BLACK-HOT", help="Initial EO/IR sensor mode")
    parser.add_argument("--mute", action="store_true", help="Start with buzzer alert muted")
    parser.add_argument("--headless-frames", type=int, default=0, help="Run N frames without GUI (for automated verification)")
    parser.add_argument("--snapshot", type=str, default=None, help="Optional path to save verification screenshot")
    parser.add_argument("--output-video", type=str, default=None, help="Optional .mp4 path to record full HUD + radar output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig(
        yolo_model_path=args.model,
        detector_mode=args.mode,
        sensor_mode_idx=SENSOR_MODES.index(args.sensor),
        sound_enabled=not args.mute,
    )

    if args.source is None:
        source, label = prompt_video_source()
    elif args.source.lower() == "demo":
        demo_path = Path(__file__).parent / "demo_drone_flight.mp4"
        if not demo_path.exists():
            generate_projector_demo_video(str(demo_path))
        source, label = str(demo_path), "DEMO-VIDEO"
    elif args.source.lower() == "demo-multi":
        multi_path = Path(__file__).parent / "demo_multi_drone.mp4"
        if not multi_path.exists():
            generate_projector_demo_video(str(multi_path), num_drones=3)
        source, label = str(multi_path), "MULTI-DRONE-DEMO"
    elif args.source.isdigit():
        source, label = int(args.source), f"CAM-{args.source}"
    else:
        label = "IP-STREAM" if args.source.startswith(("http://", "https://", "rtsp://")) else Path(args.source).name
        source = args.source

    run_app(
        source=source,
        source_label=label,
        cfg=cfg,
        headless_frames=args.headless_frames,
        save_snapshot=args.snapshot,
        output_video=args.output_video,
    )


if __name__ == "__main__":
    main()
