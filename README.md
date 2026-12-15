# AI-Powered Smart Waste Classification & Recycling Assistant

Explainable deep learning and computer vision: upload or photograph a waste item,
get its category, a confidence score, disposal instructions and a Grad-CAM heatmap.

Categories: cardboard, glass, metal, paper, plastic, trash.

## Features

- Three models compared: SVM and Random Forest on HOG + colour features, and MobileNetV2 transfer learning
- Duplicate-aware stratified train/validation/test split (no near-copies across splits)
- Accuracy, macro precision/recall/F1, per-class report and confusion matrices
- Grad-CAM explanations
- OpenCV image-quality warnings (blur, exposure, contrast, resolution)
- Configurable local recycling rules (`config/recycling_rules.json`)
- Analytics dashboard (local SQLite; images are not stored)
- Responsive Streamlit interface with photo upload and camera capture
- Optional YOLO object detection, in the app and as a live webcam script

## Architecture

```
Image / camera -> quality check (OpenCV) -> [optional YOLO detection]
   -> classifier (MobileNetV2 | SVM | Random Forest)
   -> category + confidence -> recycling rules -> Grad-CAM + analytics
```

```
app.py                 Streamlit application
waste_ai/              library: data, features, models, Grad-CAM, rules, analytics
scripts/               prepare_data, train_classical, train_mobilenet, evaluate, webcam_detect
config/                recycling rules
tests/                 pytest tests
```

## Quick start (Windows PowerShell)

Install Python 3.11 (`winget install Python.Python.3.11`), open a new terminal in
the project folder, then:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pytest
```

```powershell
python -m scripts.prepare_data
```

```powershell
python -m scripts.train_classical
```

```powershell
python -m scripts.train_mobilenet
```

```powershell
python -m scripts.evaluate
```

```powershell
streamlit run app.py
```

`train_mobilenet` downloads the ImageNet MobileNetV2 weights (about 14 MB) on its
first run. It uses a CUDA GPU when PyTorch can see one, otherwise the CPU.
For a CUDA-capable card, install the matching PyTorch build from pytorch.org
instead of the CPU one in `setup.ps1`.

## Dataset

[TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang
(2,527 images). The scripts expect one folder per class in
`dataset_recycling/Garbage classification/Garbage classification/`.
Set `WASTE_DATASET_DIR` to use a different folder. The dataset is not committed.

`prepare_data` writes `data/splits.csv` and `data/inspection_report.csv`. Review
the flagged images (near-duplicates, conflicting labels, poor quality) before
training. Flags are hints, not proof that an image is wrong.

## Results

Not yet measured. Run `python -m scripts.evaluate` and copy the table from
`reports/comparison.csv` here, with the confusion matrices from `reports/`.

## Use on a phone

On the same trusted Wi-Fi network:

```powershell
streamlit run app.py --server.address 0.0.0.0
```

Open `http://<your-PC-IP>:8501` on the phone. This lets anyone on that network
use the app, including the history tab. Browsers allow the live camera only on
HTTPS or localhost, so over plain HTTP choose **Upload a photo**, which can open
the phone camera. For public access, deploy behind HTTPS.

## Optional: YOLO detection

```powershell
pip install -r requirements-yolo.txt
```

The app then shows a "Detect multiple objects" switch, and
`python -m scripts.webcam_detect` runs on a webcam. The first use downloads
`yolov8n.pt`.

This uses a COCO-pretrained detector, so it finds only objects it already knows
(bottles, cups, cutlery and similar). A waste-specific detector needs bounding-box
annotations, which TrashNet does not have.

## Limitations

- TrashNet photos show single items on plain backgrounds; accuracy on cluttered real-world photos will be lower.
- The models always choose one of six classes, even for a photo that is not waste.
- Confidence is a model score, not a calibrated guarantee.
- Recycling guidance is general. Local rules take priority.

## Future work

Own photographs in the training data, material identification (resin codes),
a waste-specific detection dataset, and a "not waste" class.
