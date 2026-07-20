"""
plate_ocr.py
------------
Reads text off a cropped license-plate image using EasyOCR, then
validates/cleans it against Indian plate formats via plate_utils.
"""

from typing import Optional

import cv2
import easyocr
import numpy as np

from plate_utils import normalize_plate, format_plate


class PlateOCR:
    def __init__(self, gpu: bool = False):
        # 'en' is enough since Indian plates use Latin letters/digits
        self.reader = easyocr.Reader(["en"], gpu=gpu)

    @staticmethod
    def _preprocess(crop: np.ndarray) -> np.ndarray:
        """Upscale + grayscale + threshold to make OCR's life easier."""
        if crop.size == 0:
            return crop
        h, w = crop.shape[:2]
        if h < 60:  # upscale small crops
            scale = 60 / h
            crop = cv2.resize(crop, (int(w * scale), 60), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        return thresh

    def read(self, plate_crop: np.ndarray) -> Optional[dict]:
        """
        Returns a dict with raw OCR text, normalized/validated plate info,
        and a nicely spaced display string -- or None if nothing was read.
        """
        if plate_crop is None or plate_crop.size == 0:
            return None

        processed = self._preprocess(plate_crop)
        ocr_results = self.reader.readtext(processed, detail=1, paragraph=False)

        if not ocr_results:
            # fall back to the raw (non-thresholded) crop once
            ocr_results = self.reader.readtext(plate_crop, detail=1, paragraph=False)
            if not ocr_results:
                return None

        # Concatenate all detected text fragments (plates sometimes split
        # into two OCR boxes, e.g. state code vs number), weighted by conf.
        raw_text = "".join(text for (_, text, _) in ocr_results)
        avg_conf = sum(conf for (_, _, conf) in ocr_results) / len(ocr_results)

        info = normalize_plate(raw_text)
        display = format_plate(info["cleaned"]) if info["cleaned"] else raw_text

        return {
            "raw_text": raw_text,
            "ocr_confidence": round(avg_conf, 3),
            "cleaned": info["cleaned"],
            "valid_format": info["valid"],
            "plate_format": info["format"],
            "state": info["state"],
            "display": display,
        }
