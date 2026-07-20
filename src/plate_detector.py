"""
plate_detector.py
------------------
Thin wrapper around an Ultralytics YOLO model for license-plate
DETECTION (finding *where* a plate is in a frame). Reading the text
on the plate is handled separately by plate_ocr.py.

You need a model whose weights were trained to detect the class
"license-plate" (COCO's pretrained yolov8n.pt does NOT include this
class). See the README for where to get / how to train one.
"""

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y1:self.y2, self.x1:self.x2]


class PlateDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.35, device: str = "cpu"):
        """
        weights_path: path to a .pt YOLO model trained for license-plate detection
        conf_threshold: minimum detection confidence to keep a box
        device: "cpu", "cuda", "cuda:0", "mps", etc.
        """
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.device = device

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                detections.append(Detection(x1, y1, x2, y2, conf))
        return detections

    @staticmethod
    def draw(frame: np.ndarray, detections: List[Detection], labels=None) -> np.ndarray:
        out = frame.copy()
        labels = labels or [None] * len(detections)
        for det, label in zip(detections, labels):
            cv2.rectangle(out, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
            text = label if label else f"{det.confidence:.2f}"
            cv2.putText(out, text, (det.x1, max(det.y1 - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return out
