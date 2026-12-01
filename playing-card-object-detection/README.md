# Playing Card Object Detection — YOLOv8 vs DETR

An experimental comparison of CNN-based and transformer-based object detectors for playing card recognition under varying augmentation intensity. Originally completed by **Ioannis Grepsios** at Maastricht University in December 2023; repository structure and runnable entry points refreshed in 2026.

## Research question

How do different levels of image augmentation affect detection performance for YOLOv8 and DETR? The original dataset contained 1,286 images, with variation in deck design, backgrounds and viewing angles. The study compared original, lite, medium and high augmentation settings (including grayscale, blur and cutout), and discussed counterfactual explanations of prediction behavior.

## Reported results

![Historical performance comparison](results/performance_comparison.png)

| Augmentation | YOLOv8 reported mAP50–95 | DETR reported mAP50–95 |
| --- | ---: | ---: |
| Original | 34.76% | 44.0% |
| Lite | 47.17% | 67.9% |
| Medium | 41.75% | 66.1% |
| High | 40.26% | 64.5% |

These are **historical reported results**, transcribed from Tables 2–3 of the original report, not independently reproduced. Both reported mAP series peak at lite augmentation. DETR's reported AP50 values are lower than its reported mAP50–95 values, indicating a likely metric-label or transcription problem. No corrected DETR values are asserted without original evaluation logs. The original YOLO notebook also does not specify the learning rate stated in the report. A common held-out test split across all variants is not established by the archive. Consequently, these values should not be treated as a verified head-to-head benchmark. Full reported values are in [metrics.csv](results/metrics.csv).

## Repository layout

- `src/`: portable dataset download, training and YOLO evaluation entry points.
- `configs/`: historical dataset identifiers and versions.
- `notebooks/`: sanitized historical notebooks (original Colab/Kaggle assumptions retained).
- `third_party/detr/`: historical modified DETR entry point with upstream license.
- `results/`: reported metrics and generated comparison chart.
- `tests/`: lightweight offline helper tests.

## Installation and YOLOv8 rerun

Python 3.10 is suggested. The dependency list is a proposed version-pinned starting point, not a fully tested historical lockfile. A compatible CUDA environment is recommended for training. Install the PyTorch build appropriate to your hardware if needed.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your own Roboflow API key. Never commit `.env`. If historical augmented datasets are no longer accessible, supply a locally exported dataset instead; do not silently substitute a different dataset for a benchmark.

```bash
python src/dataset.py --model yolo --variant lite --output data/yolo-lite
python src/train_yolo.py --data data/yolo-lite --name lite --epochs 40 --batch 32
python src/evaluate.py --weights runs/lite/weights/best.pt --data data/yolo-lite --split test
```

The training command follows the notebook's omitted explicit learning rate by default. To run a new explicit learning-rate experiment, pass `--lr 0.0001` (AdamW is a new explicit choice, not a verified historical optimizer setting). Adjust batch size and device as required. Ultralytics may choose a different output directory if the run name already exists. Add `--export-onnx` to evaluation for optional export. The historical notebooks used W&B; the portable workflow does not require W&B credentials or a team account.

## DETR rerun (experimental)

The original Facebook Research DETR project is archived and requires its own compatible environment. Clone it separately into `external/detr`, follow its upstream installation instructions, and download the trusted R50 checkpoint linked by the upstream README: https://github.com/facebookresearch/detr . Older dependencies may require NumPy 1.x or a compatible pycocotools release. Do not modify installed packages blindly. No upstream revision was recorded in the original submission.

```bash
python src/dataset.py --model detr --variant lite --output data/detr-lite
python src/train_detr.py --data data/detr-lite --prepared data/detr-lite-coco --upstream external/detr --weights weights/detr-r50-e632da11.pth --output runs/detr-lite
```

The launcher copies the COCO export to the expected directory layout without modifying the source data. It preserves original category IDs and uses the upstream COCO classifier capacity, as in the historical code. Verify checkpoint compatibility, category mapping and split integrity before training; upstream validation is not equivalent to a held-out test. For a fair new comparison, evaluate both models on exactly the same untouched images and consistent class mapping. The prepared directory must not already exist. The supplied historical modified main is archived for reference, not automatically installed.

## Explainable AI

The report describes manual counterfactual image manipulations to examine detector behavior. Standalone XAI code and original experiment logs were not supplied, so this repository does not claim an executable reproduction of those experiments.

## Verification

```bash
python -m pytest -q
```

The offline tests cover configuration and data path preparation only. Full dependency installation, Roboflow downloads, GPU training, ONNX export and reproduction of reported metrics were not performed during the cleanup.

## Attribution and licensing

Original repository code is released under [AGPL-3.0-only](LICENSE), subject to the author’s ownership of that code. The bundled historical DETR file retains its separate Apache-2.0 license and notices. The original playing-card dataset is credited in [third-party notices](THIRD_PARTY_NOTICES.md) under CC BY 4.0; augmented variants were generated for the historical experiments and their availability is not guaranteed. No weights, dataset images, original report or slides are distributed here.
