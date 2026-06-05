import os
import random
import shutil
from pathlib import Path

import yaml

from . import config


def _load_env():
    env = config.ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def prepare_roboflow(workspace, project, version, api_key=None):
    """Download a Roboflow Universe dataset in YOLOv11 format.

    Find a facade/building-damage dataset on https://universe.roboflow.com,
    open its 'Download Dataset' dialog, choose the YOLOv11 format, and copy the
    workspace / project / version shown in the snippet. The API key is on your
    Roboflow account settings page.
    """
    from roboflow import Roboflow

    _load_env()
    api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set ROBOFLOW_API_KEY (env var or --api-key) to download from Roboflow."
        )

    config.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    ds = (
        rf.workspace(workspace)
        .project(project)
        .version(int(version))
        .download("yolov11", location=str(config.DATASETS_DIR / "facade"))
    )
    _fix_data_yaml(Path(ds.location))
    print(f"Dataset ready: {ds.location}")
    print(f"data.yaml: {config.DATA_YAML}")


def _fix_data_yaml(location):
    """Roboflow writes split paths as ../train/images, which Ultralytics
    resolves against the cwd, not the yaml. Rewrite with an absolute root.
    """
    yaml_path = location / "data.yaml"
    data = yaml.safe_load(yaml_path.read_text())
    data["path"] = str(location.resolve()).replace("\\", "/")
    for split, sub in (("train", "train/images"), ("val", "valid/images"), ("test", "test/images")):
        if (location / sub).exists():
            data[split] = sub
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False))


def prepare_from_folder(images_dir, labels_dir=None, val_split=0.2, classes=None, seed=0):
    """Build a YOLO dataset from your own images + YOLO-format .txt labels.

    labels_dir defaults to images_dir (Ultralytics' images/labels side-by-side
    layout also works). Each label file is `<class> <cx> <cy> <w> <h>` normalized.
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir) if labels_dir else images_dir
    classes = classes or config.DEFAULT_CLASSES

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in exts)
    if not images:
        raise SystemExit(f"No images found under {images_dir}")

    random.Random(seed).shuffle(images)
    n_val = max(1, int(len(images) * val_split)) if len(images) > 1 else 0
    splits = {"val": images[:n_val], "train": images[n_val:]}

    out = config.DATASETS_DIR / "facade"
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in items:
            shutil.copy2(img, out / "images" / split / img.name)
            label = labels_dir / f"{img.stem}.txt"
            if label.exists():
                shutil.copy2(label, out / "labels" / split / label.name)

    data = {
        "path": str(out),
        "train": "images/train",
        "val": "images/val",
        "names": {i: c for i, c in enumerate(classes)},
    }
    config.DATA_YAML.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"Prepared {len(splits['train'])} train / {len(splits['val'])} val images")
    print(f"data.yaml: {config.DATA_YAML}")
