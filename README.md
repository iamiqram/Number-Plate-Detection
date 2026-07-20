# ANPR India — Indian Vehicle Number Plate Recognition

A learning-oriented pipeline: **YOLO (detection) → EasyOCR (reading) → regex
validation** against Indian plate formats. Works on images, video files, and
webcam.

## How it works

```
frame --> [Detector] --> plate bounding box --> crop
                                                   |
                                                   v
                                          [PlateOCR: EasyOCR]
                                                   |
                                                   v
                                   [plate_utils: clean + validate + format]
                                                   |
                                                   v
                                     "KA 01 AB 1234"  (VALID)
```

Two interchangeable detectors are included:

| Detector | File | Needs training? | Accuracy |
|---|---|---|---|
| `haar` | `haar_detector.py` | No — works immediately | Low/moderate, many false positives |
| `yolo` | `plate_detector.py` | Yes — you train/fine-tune it | High, this is the real deal |

Start with `haar` to confirm the OCR + validation stages work, then move to
`yolo` for real accuracy. **`haar` is a placeholder, not the end goal** —
COCO-pretrained YOLO doesn't know what a license plate looks like, so a
plate-specific model is genuinely necessary for good results.

## Project structure

```
anpr-india/
├── requirements.txt
├── models/              <- put your trained plate_yolo.pt here
├── samples/             <- put test images/videos here
└── src/
    ├── plate_utils.py    Indian plate regex validation + OCR-error correction
    ├── plate_detector.py YOLO plate detector wrapper
    ├── haar_detector.py  No-training fallback detector
    ├── plate_ocr.py      EasyOCR wrapper + preprocessing
    └── main.py           CLI: run the full pipeline
```

## Setup

```bash
cd anpr-india
python3 -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

First run will download EasyOCR's English recognition model (~65MB) and,
if using `--detector yolo`, whatever base YOLO checkpoint you point it at.

## Quick start (no training needed)

```bash
cd src
python main.py --source ../samples/car1.jpg --detector haar
```

This opens a window with the detected plate boxed and the OCR reading
overlaid, and appends a row to `results.csv` for every plate read.

On a headless machine (no display), add `--no-show --output out.jpg`.

## Training your own YOLO plate detector

The Haar cascade gets you started, but a YOLO model trained specifically on
license plates will be dramatically more accurate and robust to angle,
lighting, and partial occlusion.

1. **Get a dataset.** Options, roughly easiest first:
   - Roboflow Universe — search "license plate" or "Indian number plate";
     several datasets are pre-labeled in YOLO format and downloadable directly.
   - Kaggle — "Indian Vehicle Number Plates" and similar datasets exist,
     usually need manual conversion to YOLO label format.
   - Label your own with [LabelImg](https://github.com/heartexlabs/labelImg)
     or [Roboflow's annotator](https://roboflow.com) if you want plates from
     your own footage (e.g. your campus/city).

2. **Arrange it in YOLO format:**
   ```
   dataset/
   ├── images/{train,val}/*.jpg
   ├── labels/{train,val}/*.txt      # one line per box: "0 x_center y_center w h" (normalized)
   └── data.yaml
   ```
   `data.yaml`:
   ```yaml
   train: dataset/images/train
   val: dataset/images/val
   nc: 1
   names: ["license_plate"]
   ```

3. **Fine-tune a pretrained YOLOv8 (recommended over training from scratch):**
   ```bash
   pip install ultralytics
   yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=60 imgsz=640
   ```
   This starts from COCO-pretrained weights (`yolov8n.pt`, auto-downloaded)
   and fine-tunes just for the "license_plate" class. `yolov8n` (nano) trains
   fast on CPU/modest GPU and is plenty for plate detection since it's a
   single, fairly distinctive class.

4. **Use the trained weights:**
   ```bash
   cp runs/detect/train/weights/best.pt ../models/plate_yolo.pt
   python main.py --source ../samples/car1.jpg --detector yolo --weights ../models/plate_yolo.pt
   ```

## Usage reference

```bash
# Image
python main.py --source img.jpg --detector yolo --weights ../models/plate_yolo.pt

# Video file, save annotated output, skip display
python main.py --source traffic.mp4 --detector yolo --weights ../models/plate_yolo.pt \
    --output annotated.mp4 --no-show

# Webcam
python main.py --source 0 --detector yolo --weights ../models/plate_yolo.pt

# Tune how often OCR re-reads each tracked box in video (perf vs freshness)
python main.py --source traffic.mp4 --detector yolo --weights ../models/plate_yolo.pt --ocr-every-n 10
```

All plate reads are logged to `results.csv` (raw OCR text, cleaned/validated
plate, format type, state, and confidence scores) — handy for reviewing
accuracy or building a downstream lookup/alerts feature.

## Indian plate formats handled

- **Standard**: `KA 01 AB 1234` — state code, RTO code, series, number.
  `plate_utils.STATE_CODES` maps the 2-letter prefix to the state/UT name.
- **Bharat Series (BH)**: `22 BH 1234 AB` — introduced 2021 for vehicles
  that move across states.

`plate_utils.normalize_plate()` also attempts to auto-correct common OCR
confusions (`O`↔`0`, `I`↔`1`, `S`↔`5`, `B`↔`8`, `Z`↔`2`) at the positions
where the format expects a letter vs a digit, before giving up and marking
a read as unverified.

## Ideas to extend this (good next steps for a learning project)

- Plate tracking across frames (e.g. `ByteTrack`/`sort`) so a fast-moving
  vehicle's plate is only logged once, not once per frame.
- A small SQLite/CSV-backed "seen plates" log with timestamps, for a mini
  parking-log or toll-log demo.
- Fine-tune EasyOCR or swap in a plate-specific OCR model (many ANPR papers
  train a small CRNN specifically on plate crops — more accurate than
  general-purpose OCR).
- Perspective correction (warp skewed/angled plates to a front-on rectangle
  before OCR) using the four corner points instead of just the bounding box.
- A simple Streamlit/Gradio front-end so you can drag-and-drop an image
  and see the pipeline stages visually — nice for a project demo/viva.

## Limitations to be upfront about

- The Haar cascade fallback is not trained for Indian plates specifically —
  expect false positives and misses; it exists purely to unblock testing
  the OCR/validation stages before you have a real model.
- OCR accuracy on real-world footage depends heavily on plate condition,
  lighting, motion blur, and camera angle — expect to iterate on the
  `_preprocess()` step in `plate_ocr.py` once you're testing on your own data.
- This is a **learning project pipeline**, not a production ANPR system —
  a production system would also need proper plate tracking, deduplication,
  a real database, and handling of fancy/non-standard/decorative plates.
