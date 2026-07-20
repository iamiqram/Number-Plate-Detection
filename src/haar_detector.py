"""
haar_detector.py
-----------------
A zero-training fallback plate detector using OpenCV's bundled Haar
cascade (haarcascade_russian_plate_number.xml). It's not trained on
Indian plates specifically, but the rectangular-plate shape it looks
for is similar enough that it works as a quick way to test the OCR
and validation pipeline before you have YOLO weights trained.

Swap this out for PlateDetector (plate_detector.py) once you have a
real license-plate YOLO model -- it will be far more accurate,
especially at odd angles / partial occlusion / varied lighting.
"""

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from plate_detector import Detection  # reuse the same Detection dataclass


class HaarPlateDetector:
    def __init__(self, min_neighbors: int = 4, scale_factor: float = 1.05):
        cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
        self.min_neighbors = min_neighbors
        self.scale_factor = scale_factor

    def detect(self, frame: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors
        )
        detections = []
        for (x, y, w, h) in boxes:
            detections.append(Detection(int(x), int(y), int(x + w), int(y + h), confidence=1.0))
        return detections
