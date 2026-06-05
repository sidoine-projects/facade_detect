from ultralytics import YOLO

from . import config


def train(
    data=None,
    model=config.DEFAULT_MODEL,
    epochs=config.DEFAULT_EPOCHS,
    imgsz=config.DEFAULT_IMGSZ,
    batch=config.DEFAULT_BATCH,
    device=0,
    name="facade",
):
    data = str(data or config.DATA_YAML)
    yolo = YOLO(model)
    results = yolo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(config.RUNS_DIR),
        name=name,
        exist_ok=True,
        patience=20,
        cache=False,
    )
    best = config.RUNS_DIR / name / "weights" / "best.pt"
    print(f"Best weights: {best}")
    return results
