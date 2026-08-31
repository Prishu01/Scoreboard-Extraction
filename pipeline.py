"""
pipeline.py — Orchestration: video → frames → detect → dedupe → extract → validate → output

Full pipeline:
  1. Open video with OpenCV, sample at configurable FPS.
  2. Run YOLO on each sampled frame; skip if no detection.
  3. Pass detected crops through ScoreboardExtractor (dedupe + cache + VLM).
  4. After all frames, flush the VLM batch queue.
  5. Temporal validation: discard readings with implausible score jumps.
  6. Write output to timestamped JSON and/or CSV.
  7. Optionally render an annotated debug video.

Usage:
    python pipeline.py --video path/to/game.mp4 --output results/
    python pipeline.py --video game.mp4 --fps 0.5 --weights custom.pt --overlay
    python pipeline.py --help
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2

from detect import ScoreboardDetector
from extract import ScoreboardExtractor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Temporal validation
# ---------------------------------------------------------------------------

# Maximum plausible score increase between consecutive readings within the
# same period.  If either team's score jumps more than this, the reading is
# treated as suspect.  Period transitions reset the guard.
MAX_SCORE_JUMP = int(os.environ.get("MAX_SCORE_JUMP", "30"))


def _to_int(value: Any) -> Optional[int]:
    """Safely coerce a value to int, returning None on failure."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def validate_temporal(
    readings: list[dict[str, Any]],
    max_jump: int = MAX_SCORE_JUMP,
) -> list[dict[str, Any]]:
    """
    Walk through chronologically sorted readings and discard any entry where
    home_score or away_score drops unexpectedly (unless the period changed,
    which signals a possible reset/OT) or jumps by more than ``max_jump``.

    Discarded entries are kept in the list but marked ``"valid": false`` so
    the downstream output can still log them for inspection.
    """
    valid_readings: list[dict[str, Any]] = []
    last_valid: Optional[dict[str, Any]] = None

    for entry in sorted(readings, key=lambda e: e.get("timestamp", 0)):
        if "error" in entry:
            entry["valid"] = False
            valid_readings.append(entry)
            continue

        if last_valid is None:
            entry["valid"] = True
            last_valid = entry
            valid_readings.append(entry)
            continue

        # Period change resets the score baseline
        period_changed = entry.get("period") != last_valid.get("period")

        h_now = _to_int(entry.get("home_score"))
        a_now = _to_int(entry.get("away_score"))
        h_prev = _to_int(last_valid.get("home_score"))
        a_prev = _to_int(last_valid.get("away_score"))

        anomalous = False
        if not period_changed and h_now is not None and h_prev is not None:
            if h_now < h_prev or (h_now - h_prev) > max_jump:
                anomalous = True
        if not period_changed and a_now is not None and a_prev is not None:
            if a_now < a_prev or (a_now - a_prev) > max_jump:
                anomalous = True

        if anomalous:
            logger.warning(
                "ts=%.2f  anomalous reading discarded (prev=%s/%s now=%s/%s period_changed=%s)",
                entry.get("timestamp", 0),
                h_prev, a_prev, h_now, a_now, period_changed,
            )
            entry["valid"] = False
        else:
            entry["valid"] = True
            last_valid = entry

        valid_readings.append(entry)

    return valid_readings


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

_FLAT_KEYS = [
    "timestamp", "valid", "source", "sport",
    "home_team", "away_team", "home_score", "away_score",
    "period", "game_clock",
]


def write_json(readings: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(readings, f, indent=2, default=str)
    logger.info("JSON output → %s", path)


def write_csv(readings: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FLAT_KEYS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(readings)
    logger.info("CSV output  → %s", path)


# ---------------------------------------------------------------------------
# Debug overlay
# ---------------------------------------------------------------------------

def _draw_overlay(
    frame: np.ndarray,  # type: ignore[name-defined]
    detection,  # Detection | None
    state: Optional[dict[str, Any]],
    timestamp: float,
) -> None:
    """Draw bbox + scoreboard state on ``frame`` in-place."""
    import numpy as np  # noqa: PLC0415  (lazy import keeps top-level lean)

    if detection is not None:
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    lines = [f"t={timestamp:.1f}s"]
    if state:
        lines += [
            f"{state.get('sport', '?')}  {state.get('period', '')}  {state.get('game_clock', '')}",
            f"{state.get('home_team', '?')} {state.get('home_score', '?')} "
            f"— {state.get('away_score', '?')} {state.get('away_team', '?')}",
        ]
    else:
        lines.append("no scoreboard data")

    y0 = 30
    for line in lines:
        cv2.putText(frame, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y0 += 30


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    video_path: str,
    output_dir: str = "results",
    sample_fps: float = 1.0,
    yolo_weights: str = "yolov8n.pt",
    yolo_conf: float = 0.35,
    yolo_classes: Optional[list[int]] = None,
    api_key: Optional[str] = None,
    overlay: bool = False,
    flush_interval: int = 50,
) -> list[dict[str, Any]]:
    """
    Run the full scoreboard extraction pipeline on a video file.

    Parameters
    ----------
    video_path      : Path to the input video.
    output_dir      : Directory for JSON/CSV output (created if absent).
    sample_fps      : Frames per second to sample (e.g. 1.0 = 1 frame/sec).
    yolo_weights    : YOLOv8 weights file path or name.
    yolo_conf       : YOLO confidence threshold.
    yolo_classes    : Optional list of YOLO class IDs to keep.
    api_key         : Anthropic API key (falls back to $ANTHROPIC_API_KEY).
    overlay         : If True, write an annotated debug video alongside output.
    flush_interval  : Flush the VLM queue every N sampled frames.

    Returns
    -------
    List of validated scoreboard state dicts with timestamps.
    """
    video_path = str(video_path)
    output_path = Path(output_dir)

    # -- Open video ---------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(round(native_fps / sample_fps)))

    logger.info(
        "Video: %s  |  native=%.1f fps  total=%d frames  "
        "sample every %d frames (%.2f fps)",
        video_path, native_fps, total_frames, frame_step, native_fps / frame_step,
    )

    # -- Initialise modules -------------------------------------------------
    # Skip YOLO detection for full-screen scoreboards (e.g. bowling) —
    # send every sampled frame directly to the VLM.
    # YOLO is still used when a specific bbox is needed (team sports overlays).
    MIN_BBOX_AREA_RATIO = float(os.environ.get("MIN_BBOX_AREA_RATIO", "0.10"))
    # If detected bbox covers less than 10% of frame area, treat as false
    # positive (e.g. bowling pin icon) and fall back to full frame.

    detector = ScoreboardDetector(
        weights=yolo_weights,
        conf_threshold=yolo_conf,
        target_classes=yolo_classes,
    )
    extractor = ScoreboardExtractor(api_key=api_key)

    # -- Optional overlay writer --------------------------------------------
    out_writer = None
    if overlay:
        video_name = Path(video_path).stem
        overlay_path = output_path / f"{video_name}_overlay.mp4"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(str(overlay_path), fourcc, native_fps, (width, height))
        logger.info("Overlay video → %s", overlay_path)

    # -- Frame loop ---------------------------------------------------------
    all_results: list[dict[str, Any]] = []
    frame_idx = 0
    sampled = 0
    detected = 0
    t_start = time.monotonic()
    last_state: Optional[dict[str, Any]] = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / native_fps

        if frame_idx % frame_step == 0:
            sampled += 1
            h, w = frame.shape[:2]
            frame_area = h * w
            detection = detector.detect(frame)

            # If YOLO found nothing, or the bbox is suspiciously small
            # (e.g. it caught a logo/icon instead of the scoreboard),
            # fall back to sending the full frame to the VLM.
            use_full_frame = False
            if detection is None:
                use_full_frame = True
            else:
                x1, y1, x2, y2 = detection.bbox
                bbox_area = (x2 - x1) * (y2 - y1)
                if bbox_area / frame_area < MIN_BBOX_AREA_RATIO:
                    logger.info(
                        "ts=%.1f  bbox too small (%.1f%% of frame) — using full frame",
                        timestamp, 100 * bbox_area / frame_area,
                    )
                    use_full_frame = True

            if use_full_frame:
                # Use entire frame as the "bbox"
                detected += 1
                full_bbox = (0, 0, w, h)
                immediate_result = extractor.process(frame, full_bbox, timestamp)
            else:
                detected += 1
                immediate_result = extractor.process(frame, detection.bbox, timestamp)

            if immediate_result:
                last_state = immediate_result
                all_results.append(immediate_result)

            # Periodic flush so we don't accumulate too many pending crops
            if sampled % flush_interval == 0:
                flushed = extractor.flush()
                if flushed:
                    last_state = flushed[-1]
                all_results.extend(flushed)

            if overlay and out_writer is not None:
                _draw_overlay(frame, detection, last_state, timestamp)

        if overlay and out_writer is not None:
            out_writer.write(frame)

        frame_idx += 1

    cap.release()
    if out_writer is not None:
        out_writer.release()

    # Final flush
    flushed = extractor.flush()
    all_results.extend(flushed)

    elapsed = time.monotonic() - t_start
    logger.info(
        "Done in %.1fs  |  sampled=%d  yolo_detections=%d  vlm_calls_queued=%d",
        elapsed, sampled, detected, len(flushed),
    )

    # -- Temporal validation ------------------------------------------------
    validated = validate_temporal(all_results)

    valid_count = sum(1 for r in validated if r.get("valid"))
    logger.info("Valid readings: %d / %d", valid_count, len(validated))

    # -- Write output -------------------------------------------------------
    video_stem = Path(video_path).stem
    write_json(validated, output_path / f"{video_stem}_scoreboard.json")
    write_csv(validated, output_path / f"{video_stem}_scoreboard.csv")

    return validated


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Universal scoreboard extraction pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--output", default="results", help="Output directory.")
    parser.add_argument(
        "--fps", type=float, default=float(os.environ.get("SAMPLE_FPS", "1.0")),
        help="Sampling rate in frames per second.",
    )
    parser.add_argument(
        "--weights", default=os.environ.get("YOLO_WEIGHTS", "yolov8n.pt"),
        help="YOLOv8 weights (.pt file or model name).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    parser.add_argument(
        "--classes", nargs="*", type=int, default=None,
        help="YOLO class IDs to keep (omit = all classes).",
    )
    parser.add_argument("--api-key", default=None, help="Anthropic API key.")
    parser.add_argument(
        "--overlay", action="store_true",
        help="Write an annotated debug video to the output directory.",
    )
    parser.add_argument(
        "--flush-interval", type=int, default=50,
        help="Flush VLM queue every N sampled frames.",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.getLogger().setLevel(args.log_level)

    results = run_pipeline(
        video_path=args.video,
        output_dir=args.output,
        sample_fps=args.fps,
        yolo_weights=args.weights,
        yolo_conf=args.conf,
        yolo_classes=args.classes,
        api_key=args.api_key,
        overlay=args.overlay,
        flush_interval=args.flush_interval,
    )

    valid = [r for r in results if r.get("valid")]
    print(f"\nExtracted {len(valid)} valid scoreboard readings from {len(results)} total.")
    if valid:
        print("\nSample (last 3 valid readings):")
        for r in valid[-3:]:
            print(
                f"  t={r.get('timestamp', '?'):>7.1f}s  "
                f"{r.get('sport', '?'):>12}  "
                f"period={r.get('period', '?')}  "
                f"{r.get('home_team', '?')} {r.get('home_score', '?')} "
                f"– {r.get('away_score', '?')} {r.get('away_team', '?')}"
            )


if __name__ == "__main__":
    # Needed for _draw_overlay's lazy numpy import on the type-checker side
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        pass
    main()
