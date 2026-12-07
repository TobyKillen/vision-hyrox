"""Command-line and OpenCV UI for the live wall-ball repetition counter."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import cv2

from wallball import CounterConfig, WallBallCounter
from wallball.vision import PoseEstimator

LOGGER = logging.getLogger("wallball")


def parse_source(value: str) -> int | str:
    """Convert a numeric camera selector while preserving video paths."""
    return int(value) if value.isdigit() else value


def arguments() -> argparse.Namespace:
    """Parse and validate command-line configuration."""
    parser = argparse.ArgumentParser(description="Side-on HYROX wall-ball rep counter")
    parser.add_argument("--source", default="0", help="Camera number or video path")
    parser.add_argument("--depth-margin", type=float, default=0.0, help="Extra depth as a fraction of thigh length")
    parser.add_argument("--output", help="Optional annotated MP4 output")
    parser.add_argument("--diagnostics", help="Optional per-frame CSV diagnostics")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args()
    if not 0.0 <= args.depth_margin <= 0.25:
        parser.error("--depth-margin must be between 0.0 and 0.25")
    return args


def main() -> int:
    """Run a camera/video session and return a process exit status."""
    args = arguments()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    source = parse_source(args.source)
    if isinstance(source, str) and not Path(source).exists():
        LOGGER.error("Video does not exist: %s", source)
        return 2
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        LOGGER.error("Could not open video source %r; check camera permission or path", source)
        return 2

    config = CounterConfig(depth_margin_ratio=args.depth_margin)
    counter = WallBallCounter(config)
    try:
        pose = PoseEstimator()
    except Exception:
        capture.release()
        LOGGER.exception("Failed to initialise the pose model")
        return 3
    writer = None
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    flash_until = 0.0
    missed_frames = 0
    is_camera = isinstance(source, int)
    diagnostics_file = None
    try:
        if args.diagnostics:
            diagnostics_path = Path(args.diagnostics)
            diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostics_file = diagnostics_path.open("w", newline="", encoding="utf-8")
    except OSError:
        capture.release()
        pose.close()
        LOGGER.exception("Could not create diagnostics file: %s", args.diagnostics)
        return 4
    diagnostics = csv.writer(diagnostics_file) if diagnostics_file else None
    if diagnostics:
        diagnostics.writerow(
            (
                "frame",
                "time_s",
                "state",
                "reps",
                "hip_y",
                "knee_y",
                "knee_angle",
                "hip_angle",
                "thigh_length",
                "visibility",
                "depth_score",
                "awarded",
            )
        )
    frame_number = 0
    LOGGER.info("Session started from %r", source)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                if is_camera and missed_frames < 30:
                    # AVFoundation commonly returns one or more empty frames
                    # while a newly-authorized camera warms up.
                    missed_frames += 1
                    cv2.waitKey(10)
                    continue
                break
            missed_frames = 0
            h, w = frame.shape[:2]
            pose_frame = pose.process(frame)
            awarded = counter.update(pose_frame.metrics)
            if awarded:
                flash_until = time.monotonic() + 0.35
                print("\a", end="", flush=True)

            m = pose_frame.metrics
            if diagnostics:
                diagnostics.writerow(
                    (
                        frame_number,
                        frame_number / fps,
                        counter.state.name,
                        counter.reps,
                        "" if m is None else m.hip_y,
                        "" if m is None else m.knee_y,
                        "" if m is None else m.knee_angle,
                        "" if m is None else m.hip_angle,
                        "" if m is None else m.thigh_length,
                        "" if m is None else m.visibility,
                        counter.depth_score,
                        int(awarded),
                    )
                )
            frame_number += 1

            pts = pose_frame.points
            if pts:
                chain = [pts[k] for k in ("shoulder", "hip", "knee", "ankle")]
                for a, b in zip(chain, chain[1:], strict=False):
                    cv2.line(frame, a, b, (80, 255, 100), 4)
                for point in (*chain, pts["wrist"]):
                    cv2.circle(frame, point, 6, (30, 30, 255), -1)
                m = pose_frame.metrics
                assert m is not None
                crease_y_normalized = m.hip_y + config.hip_crease_ratio * m.thigh_length
                at_depth = counter.is_at_depth()
                depth_color = (50, 230, 50) if at_depth else (80, 180, 255)
                crease_y = int(crease_y_normalized * h)
                cv2.circle(frame, (pts["hip"][0], crease_y), 7, depth_color, -1)
                cv2.line(
                    frame,
                    (pts["hip"][0] - 55, pts["knee"][1]),
                    (pts["hip"][0] + 55, pts["knee"][1]),
                    depth_color,
                    2,
                )
                depth_text = "DEPTH OK" if at_depth else counter.guidance.upper()
                cv2.putText(frame, depth_text, (20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, depth_color, 2)

            panel_color = (30, 140, 30) if time.monotonic() < flash_until else (20, 20, 20)
            cv2.rectangle(frame, (15, 15), (390, 150), panel_color, -1)
            cv2.putText(frame, f"REPS  {counter.reps}", (30, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3)
            cv2.putText(frame, counter.state.value, (30, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (110, 230, 255), 2)
            cv2.putText(frame, counter.guidance, (30, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            if counter.state.name == "CALIBRATING":
                bar_width = int(330 * counter.calibration_progress)
                cv2.rectangle(frame, (30, 140), (360, 146), (70, 70, 70), -1)
                cv2.rectangle(frame, (30, 140), (30 + bar_width, 146), (50, 220, 80), -1)
            if pose_frame.metrics is None:
                cv2.putText(
                    frame,
                    "MOVE FULL BODY INTO FRAME",
                    (20, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 80, 255),
                    2,
                )

            if args.output and writer is None:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise OSError(f"OpenCV could not create output video: {output_path}")
                LOGGER.info("Writing annotated video to %s", output_path)
            if writer:
                writer.write(frame)
            cv2.imshow("HYROX Wall Ball Counter", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                counter.reset()
                LOGGER.info("Counter reset and calibration restarted")
    except KeyboardInterrupt:
        LOGGER.info("Session interrupted")
    except (cv2.error, OSError, ValueError):
        LOGGER.exception("Session stopped because of a video or pose-processing error")
        return 5
    finally:
        capture.release()
        if writer:
            writer.release()
        if diagnostics_file:
            diagnostics_file.close()
        pose.close()
        cv2.destroyAllWindows()
        LOGGER.info("Session complete: %d reps across %d frames", counter.reps, frame_number)
    return 0


if __name__ == "__main__":
    sys.exit(main())
