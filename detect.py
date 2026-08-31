"""
detect.py — YOLOv8 scoreboard detection

Runs YOLOv8 inference on a single frame and returns the best scoreboard
bounding box (or None if nothing is detected above the confidence threshold).

The model can be:
  - A generic pretrained YOLOv8n (detects 80 COCO classes; class filtering
    is disabled by default so every high-confidence box is a candidate).
  - A custom fine-tuned model pointed to via --weights / the YOLO_WEIGHTS
    env variable, where class 0 == "scoreboard".

Usage (standalone test):
    python detect.py --source path/to/frame.jpg [--weights yolov8n.pt] [--conf 0.35]
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Lazy-import ultralytics so the rest of the project can import this module
# even if ultralytics isn't installed yet (e.g. during a dry-run / CI).
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO  # type: ignore
except ImportError:  # pragma: no cover
    YOLO = None  # type: ignore


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """A single scoreboard detection result."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    class_name: str

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2)."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> int:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class ScoreboardDetector:
    """
    Wraps a YOLOv8 model and exposes a simple `detect(frame)` interface.

    Parameters
    ----------
    weights : str
        Path to a `.pt` weights file, or a Ultralytics model name such as
        ``"yolov8n.pt"`` (auto-downloaded on first use).
    conf_threshold : float
        Minimum confidence to keep a detection.
    target_classes : list[int] | None
        If provided, only boxes whose class id is in this list are returned.
        Pass ``None`` (default) to keep all classes — useful when using a
        custom single-class model.
    device : str
        ``"cpu"``, ``"cuda"``, ``"mps"``, or ``""`` (auto).
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        target_classes: Optional[list[int]] = None,
        device: str = "",
    ) -> None:
        if YOLO is None:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install ultralytics"
            )
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes
        self._model = YOLO(weights)
        self._device = device or ("cuda" if self._cuda_available() else "cpu")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> Optional[Detection]:
        """
        Run inference on a single BGR frame (as returned by cv2.VideoCapture).

        Returns the *highest-confidence* Detection, or ``None`` if no
        qualifying box is found.
        """
        results = self._model.predict(
            source=frame,
            conf=self.conf_threshold,
            device=self._device,
            verbose=False,
        )

        detections: list[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                cls_id = int(box.cls[0].item())
                if self.target_classes is not None and cls_id not in self.target_classes:
                    continue

                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                cls_name = result.names.get(cls_id, str(cls_id))

                detections.append(
                    Detection(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        confidence=conf,
                        class_id=cls_id,
                        class_name=cls_name,
                    )
                )

        if not detections:
            return None

        # Return the detection with the highest confidence score.
        return max(detections, key=lambda d: d.confidence)

    def detect_batch(self, frames: list[np.ndarray]) -> list[Optional[Detection]]:
        """
        Run inference on a list of frames and return one Optional[Detection]
        per frame, preserving order.
        """
        return [self.detect(f) for f in frames]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch  # type: ignore
            return torch.cuda.is_available()
        except ImportError:
            return False


# ---------------------------------------------------------------------------
# CLI — quick sanity check on a single image or video frame
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test YOLOv8 scoreboard detection.")
    parser.add_argument("--source", required=True, help="Path to an image file.")
    parser.add_argument(
        "--weights",
        default=os.environ.get("YOLO_WEIGHTS", "yolov8n.pt"),
        help="YOLOv8 weights file (default: yolov8n.pt or $YOLO_WEIGHTS).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument(
        "--classes",
        nargs="*",
        type=int,
        default=None,
        help="Class IDs to keep. Omit to keep all.",
    )
    parser.add_argument("--show", action="store_true", help="Display annotated image.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    frame = cv2.imread(args.source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.source}")

    detector = ScoreboardDetector(
        weights=args.weights,
        conf_threshold=args.conf,
        target_classes=args.classes,
    )

    detection = detector.detect(frame)

    if detection is None:
        print("No scoreboard detected.")
    else:
        print(
            f"Detected: class='{detection.class_name}' conf={detection.confidence:.3f} "
            f"bbox={detection.bbox}"
        )

        if args.show:
            x1, y1, x2, y2 = detection.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Detection", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
