"""
main.py
-------
End-to-end Indian license plate recognition pipeline.

Usage:
    # single image
    python main.py --source samples/car1.jpg --detector haar

    # video file
    python main.py --source samples/traffic.mp4 --detector yolo --weights ../models/plate_yolo.pt

    # webcam (device 0)
    python main.py --source 0 --detector yolo --weights ../models/plate_yolo.pt

    # save annotated output instead of showing a window (useful headless)
    python main.py --source samples/car1.jpg --detector haar --output out.jpg --no-show
"""

import argparse
import csv
import os
import time

import cv2

from haar_detector import HaarPlateDetector
from plate_ocr import PlateOCR


def build_detector(args):
    if args.detector == "haar":
        return HaarPlateDetector()
    else:
        from plate_detector import PlateDetector
        if not args.weights:
            raise ValueError("--weights is required when --detector yolo")
        return PlateDetector(args.weights, conf_threshold=args.conf, device=args.device)


def process_frame(frame, detector, ocr, log_rows, frame_idx, ocr_every_n, cache):
    detections = detector.detect(frame)
    labels = []

    for i, det in enumerate(detections):
        # OCR is the expensive step -- optionally skip frames on video to keep FPS up,
        # reusing the last read result for a given detection slot in the meantime.
        run_ocr = (frame_idx % ocr_every_n == 0) or (i not in cache)

        if run_ocr:
            crop = det.crop(frame)
            result = ocr.read(crop)
            cache[i] = result
        else:
            result = cache.get(i)

        if result and result["cleaned"]:
            label = result["display"] + (" OK" if result["valid_format"] else " ?")
            labels.append(label)
            log_rows.append({
                "frame": frame_idx,
                "raw_text": result["raw_text"],
                "plate": result["cleaned"],
                "display": result["display"],
                "valid_format": result["valid_format"],
                "format": result["plate_format"],
                "state": result["state"],
                "det_confidence": round(det.confidence, 3),
                "ocr_confidence": result["ocr_confidence"],
            })
        else:
            labels.append("...")

    annotated = detector.draw(frame, detections, labels) if hasattr(detector, "draw") else frame
    return annotated


def run_on_image(path, detector, ocr, args):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    log_rows = []
    annotated = process_frame(frame, detector, ocr, log_rows, 0, ocr_every_n=1, cache={})

    for row in log_rows:
        status = "VALID" if row["valid_format"] else "unverified"
        print(f"[{status}] {row['display']}  (raw='{row['raw_text']}', "
              f"det_conf={row['det_confidence']}, ocr_conf={row['ocr_confidence']}, "
              f"state={row['state']})")

    if not log_rows:
        print("No plates detected.")

    if args.output:
        cv2.imwrite(args.output, annotated)
        print(f"Saved annotated image to {args.output}")
    if not args.no_show:
        cv2.imshow("ANPR", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    _write_csv(args.csv, log_rows)


def run_on_video(source, detector, ocr, args):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    log_rows = []
    frame_idx = 0
    cache = {}
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        annotated = process_frame(frame, detector, ocr, log_rows, frame_idx,
                                   ocr_every_n=args.ocr_every_n, cache=cache)

        if writer:
            writer.write(annotated)
        if not args.no_show:
            cv2.imshow("ANPR", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    elapsed = time.time() - t0
    print(f"Processed {frame_idx} frames in {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-6):.1f} fps)")

    cap.release()
    if writer:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    _write_csv(args.csv, log_rows)


def _write_csv(path, rows):
    if not path or not rows:
        return
    fieldnames = list(rows[0].keys())
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Logged {len(rows)} plate reads to {path}")


def main():
    parser = argparse.ArgumentParser(description="Indian License Plate Recognition")
    parser.add_argument("--source", required=True,
                         help="Path to image/video file, or webcam index (e.g. 0)")
    parser.add_argument("--detector", choices=["haar", "yolo"], default="haar",
                         help="Plate detector backend (default: haar, no training needed)")
    parser.add_argument("--weights", help="Path to YOLO .pt weights (required if --detector yolo)")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO detection confidence threshold")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / cuda:0 / mps")
    parser.add_argument("--gpu-ocr", action="store_true", help="Run EasyOCR on GPU")
    parser.add_argument("--ocr-every-n", type=int, default=5,
                         help="For video: run OCR every N frames per detection slot (speed vs freshness)")
    parser.add_argument("--output", help="Path to save annotated image/video")
    parser.add_argument("--csv", default="results.csv", help="Path to append plate-read log as CSV")
    parser.add_argument("--no-show", action="store_true", help="Don't open a display window")
    args = parser.parse_args()

    detector = build_detector(args)
    ocr = PlateOCR(gpu=args.gpu_ocr)

    is_image = str(args.source).lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    if is_image:
        run_on_image(args.source, detector, ocr, args)
    else:
        run_on_video(args.source, detector, ocr, args)


if __name__ == "__main__":
    main()
