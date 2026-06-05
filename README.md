# Facade Damage Detection

YOLO11-based object detection of building facade damage. A trained model locates
and classifies four defect types — **algae, crack, peeling, spalling** — drawing a
bounding box around each. Packaged as a small CLI (`facade`) with three modes:
`prepare`, `train`, `detect`.

Current model: **YOLO11s**, trained on BD3-AUG, **mAP50 = 0.841** on the validation
set.

---

## Contents

- [Environment](#environment)
- [Install](#install)
- [Quick start](#quick-start)
- [Mode 1 — prepare (build the dataset)](#mode-1--prepare)
- [Mode 2 — train](#mode-2--train)
- [Mode 3 — detect (inference)](#mode-3--detect)
- [Mode 4 — ui (web interface)](#mode-4--ui)
- [The dataset (BD3-AUG)](#the-dataset-bd3-aug)
- [Results](#results)
- [Inference tips & the resolution gotcha](#inference-tips--the-resolution-gotcha)
- [Project layout](#project-layout)
- [Outputs](#outputs)
- [Troubleshooting](#troubleshooting)

---

## Environment

This machine has **multiple Python installs**, and only one of them has a GPU build
of PyTorch. Use the **Anaconda base** interpreter for everything:

| Interpreter | torch | Use it? |
|---|---|---|
| `C:\Users\mewie\anaconda3\python.exe` | 2.6.0+cu124, **CUDA ✓** | ✅ **yes** |
| `...\WindowsApps\...python.exe` (Store stub) | 2.x **+cpu** | ❌ no GPU |
| `...\Programs\Python\Python310` | none | ❌ no torch |

> ⚠️ Bare `python` / `pip` on this box resolves to the **Windows Store stub** (CPU-only
> torch). If you `pip install` or train with it you get no GPU. Always go through conda.

Hardware: **NVIDIA RTX 4050 Laptop, 6 GB VRAM**. All defaults below are tuned to fit
6 GB.

## Install

```powershell
conda activate base
pip install -r requirements.txt
```

`requirements.txt` pins `ultralytics` and `roboflow`. `ultralytics` + CUDA torch are
already present in the base env.

The Roboflow API key is read from a `.env` file in the project root:

```
ROBOFLOW_API_KEY = your_key_here
```

`.env`, `datasets/`, and `runs/` are git-ignored.

## Quick start

```powershell
conda activate base

# 1. Build the dataset (already done — version 1 of the BD3-AUG fork)
python -m facade prepare --roboflow --workspace mewie-tsegay --project bd3-aug-ac6k9 --version 1

# 2. Train (already done — best.pt is in runs/facade/weights/)
python -m facade train --epochs 100

# 3. Detect damage in a new image
python -m facade detect path\to\photo.jpg --imgsz 1280
```

---

## Mode 1 — prepare

Builds a YOLO dataset at `datasets/facade/` and writes a corrected `data.yaml`.
Two sources:

**A. Roboflow** (what this project uses):

```powershell
python -m facade prepare --roboflow --workspace WS --project PROJ --version N [--api-key KEY]
```

Downloads the dataset in YOLOv11 format. The API key comes from `--api-key`, the
`ROBOFLOW_API_KEY` env var, or `.env`. Requires that a **version has been generated**
in Roboflow first (a fresh fork has none — generate one in the Roboflow UI or via the
API).

**B. Your own labeled images** (YOLO `.txt` labels, normalized `class cx cy w h`):

```powershell
python -m facade prepare --from-folder path\to\images [--labels path\to\labels] [--val-split 0.2]
```

Splits images into train/val and writes `data.yaml` using the default class list
in `facade/config.py`.

> **Why prepare rewrites `data.yaml`:** Roboflow exports split paths as `../train/images`,
> which Ultralytics resolves against the current working directory, not the YAML file —
> so training fails with "images not found." `prepare` rewrites it with an absolute
> `path:` and `train/valid/test` subpaths. The fix lives in `_fix_data_yaml()`.

## Mode 2 — train

```powershell
python -m facade train [--epochs 100] [--model yolo11s.pt] [--imgsz 640] [--batch 8] [--data PATH] [--device 0]
```

Defaults (6 GB friendly): **yolo11s**, **imgsz 640**, **batch 8**, **patience 20**
(early-stop), output pinned to `runs/facade/` (`exist_ok=True`, so re-runs overwrite
rather than spawning `facade2`, `facade3`, …).

Best weights → `runs/facade/weights/best.pt`. On a clean finish the optimizer is
stripped (57 MB → ~19 MB) and the curve/plot set is written. If a run is interrupted,
regenerate those (see [Troubleshooting](#troubleshooting)).

Throughput on the RTX 4050: ~2.3 min/epoch at these settings (~3.5 h for 100 epochs).

## Mode 3 — detect

The inference mode. `source` can be an image, a folder, a glob, a video, or a webcam
index.

```powershell
python -m facade detect path\to\photo.jpg                 # single image
python -m facade detect path\to\folder                    # batch
python -m facade detect clip.mp4                          # video
python -m facade detect 0 --show                          # webcam, live window
python -m facade detect photo.jpg --imgsz 1280 --conf 0.25  # distant building
```

Options: `--weights` (default `runs/facade/weights/best.pt`), `--conf` (default 0.25),
`--imgsz` (default 640), `--device` (default 0), `--show`.

Annotated images are saved to `runs/detect/predict/`; a per-image class count is
printed (e.g. `photo.jpg: 3 peeling, 1 spalling`).

## Mode 4 — ui

A simple **Gradio web interface** for point-and-click detection — drag in a photo,
adjust confidence and resolution, see the boxes and a damage summary.

```powershell
python -m facade ui                       # opens http://127.0.0.1:7860 in your browser
python -m facade ui --port 8000 --share   # custom port / public shareable link
```

Options: `--weights` (default `runs/facade/weights/best.pt`), `--device` (default 0),
`--port` (default 7860), `--share` (creates a temporary public Gradio URL).

The resolution dropdown defaults to **1280 px** (see the resolution gotcha below) and
detection re-runs automatically when you change the image or sliders. Implemented in
`facade/app.py`.

---

## The dataset (BD3-AUG)

**BD3-AUG** is the augmented version of the **BD3: Building Defects Detection Dataset**
(Praveenkottari et al., ACM BuildSys 2024) — building/facade wall photos shot ~1 m from
the surface, indoors and outdoors across campus buildings. The original BD3 is
classification-only; the Roboflow copy is re-annotated for **bounding-box detection**.

It was **forked into the user's own Roboflow workspace** so a version could be
generated and downloaded:

| | |
|---|---|
| Workspace / project | `mewie-tsegay / bd3-aug-ac6k9` |
| Version | 1 (640px resize, no extra augmentation — already augmented) |
| Task | object detection |
| Classes (4) | `algae`, `crack`, `peeling`, `spalling` |
| Splits | **3208 train / 400 val / 400 test** |
| License | CC BY 4.0 |
| Local path | `datasets/facade/` |

Class instance counts (project-wide): algae 1107, crack 1071, spalling 1601, peeling 1047.

## Results

YOLO11s, trained to epoch 90 (the run was cut off before 100; the model had largely
plateaued). Validation set (400 images, 478 instances):

| Class | mAP50 |
|---|---|
| **Overall** | **0.841** (mAP50-95: 0.581) |
| algae | 0.951 |
| crack | 0.851 |
| peeling | 0.802 |
| spalling | 0.761 |

Training history and plots are in `runs/facade/`:
`results.png` (loss/metric curves), `confusion_matrix*.png`, `PR_curve.png`,
`F1_curve.png`, `P_curve.png`, `R_curve.png`, `val_batch*_pred.jpg`, `labels*.jpg`,
`train_batch*.jpg`. Raw per-epoch numbers are in `results.csv`.

Deployment artifacts in `runs/facade/weights/`: `best.pt` (19 MB, stripped) and
`best.onnx` (37 MB, cross-platform).

## Inference tips & the resolution gotcha

The training images are **close-ups of walls** (~1 m away), so the model is essentially
a close-range wall inspector. On **wide street photos** where a building is tens of
meters away, the default 640px inference downscales the facade until the damage is too
small to detect — you get "no damage detected" even on obviously degraded buildings.

**Fix: raise the inference resolution.** Measured on an Asmara street photo:

| Setting | Detections | Top confidence |
|---|---|---|
| conf 0.25, imgsz 640 (default) | 0 | — |
| conf 0.05, imgsz 640 | 7 | 0.23 |
| **conf 0.25, imgsz 1280** | 9 | **0.74** |
| conf 0.03, imgsz 1920 | 41 | 0.80 |

Guidance:
- **Close-up wall shots** (like the training data): default `--imgsz 640` is fine.
- **Distant / street-scene buildings**: use `--imgsz 1280` (or 1920). This is the real
  lever — lowering `--conf` alone just surfaces weak, noisy boxes.
- Crop out non-building borders/letterboxing; the model can fire on dark screenshot
  bars. Feed the actual photo, not a screenshot, when possible.

For reliable detection on genuinely distant buildings, the proper fix is training data
that matches that scale — BD3-AUG is close-range only.

## Project layout

```
sid/
├── facade/
│   ├── __init__.py
│   ├── __main__.py        # enables `python -m facade`
│   ├── cli.py             # argparse: prepare / train / detect
│   ├── config.py          # paths, class list, 6 GB defaults
│   ├── data.py            # dataset prep + .env loader + data.yaml fixer
│   ├── train.py           # YOLO training wrapper
│   ├── detect.py          # inference wrapper
│   └── app.py             # Gradio web interface (ui mode)
├── datasets/facade/       # (git-ignored) downloaded dataset + data.yaml
│   ├── train/ valid/ test/  (images/ + labels/)
│   └── data.yaml
├── runs/                  # (git-ignored) training + detection outputs
│   ├── facade/            # train run: weights/, plots, results.csv
│   └── detect/            # prediction outputs
├── .env                   # (git-ignored) ROBOFLOW_API_KEY
├── requirements.txt
└── README.md
```

## Outputs

| Path | What |
|---|---|
| `runs/facade/weights/best.pt` | best model (stripped, ~19 MB) |
| `runs/facade/weights/last.pt` | last epoch checkpoint |
| `runs/facade/weights/best.onnx` | ONNX export |
| `runs/facade/results.csv` | per-epoch metrics (full history) |
| `runs/facade/*.png`, `*.jpg` | curves, confusion matrix, batch previews |
| `runs/detect/predict/` | annotated detection images |

## Troubleshooting

**"No module named facade"** — run from the project root (`E:\projects\sid`) with the
anaconda interpreter.

**"Torch not compiled with CUDA enabled" / `cuda False`** — you're on the wrong Python.
Use anaconda base (see [Environment](#environment)).

**"Dataset ... images not found, missing path ...\valid\images"** — the `data.yaml`
has relative `../` paths. Re-run `prepare` (it auto-fixes) or set an absolute `path:`
in `datasets/facade/data.yaml`.

**Roboflow download fails with no version** — a forked project has 0 generated versions.
Generate one first (Roboflow UI → Generate, or `project.generate_version(...)` via the
API), then `prepare --version N`.

**Interrupted training — missing plots / 57 MB weights.** The end-of-run steps didn't
fire. Everything is recoverable from `results.csv` + `best.pt`:

```powershell
# regenerate the curve grid
python -c "from ultralytics.utils.plotting import plot_results; plot_results('runs/facade/results.csv')"

# strip the optimizer (57 MB -> ~19 MB)
python -c "from ultralytics.utils.torch_utils import strip_optimizer; strip_optimizer('runs/facade/weights/best.pt')"

# regenerate confusion matrix + PR/F1/P/R curves + val previews
python -c "from ultralytics import YOLO; YOLO('runs/facade/weights/best.pt').val(data='datasets/facade/data.yaml', split='val', plots=True)"
```

**Detect finds nothing on a distant building** — raise `--imgsz` to 1280/1920. See
[the resolution gotcha](#inference-tips--the-resolution-gotcha).
