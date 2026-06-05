from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
RUNS_DIR = ROOT / "runs"
DATA_YAML = DATASETS_DIR / "facade" / "data.yaml"

# Reference taxonomy for facade damage. The active class list is whatever the
# dataset's data.yaml defines; this is the default used by the from-folder path.
DEFAULT_CLASSES = [
    "crack",
    "spalling",
    "exposed_rebar",
    "corrosion_stain",
    "efflorescence",
    "vegetation",
    "peeling_paint",
]

# 6 GB VRAM (RTX 4050) friendly defaults.
DEFAULT_MODEL = "yolo11s.pt"
DEFAULT_IMGSZ = 640
DEFAULT_EPOCHS = 100
DEFAULT_BATCH = 8
