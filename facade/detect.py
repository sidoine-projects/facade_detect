from pathlib import Path

from ultralytics import YOLO

from . import config


def detect(source, weights=None, conf=0.25, imgsz=config.DEFAULT_IMGSZ, device=0, show=False):
    """Run facade-damage detection on an image, folder, video, or webcam index.

    `source` accepts a file path, a directory, a glob, a video file, or "0" for
    the default webcam. Annotated results are saved under runs/detect/.
    """
    weights = weights or (config.RUNS_DIR / "facade" / "weights" / "best.pt")
    if not Path(weights).exists():
        raise SystemExit(f"Weights not found: {weights}. Train first or pass --weights.")

    yolo = YOLO(str(weights))
    results = yolo.predict(
        source=source,
        conf=conf,
        imgsz=imgsz,
        device=device,
        save=True,
        project=str(config.RUNS_DIR / "detect"),
        name="predict",
        show=show,
    )

    names = yolo.names
    for r in results:
        counts = {}
        for c in r.boxes.cls.tolist():
            label = names[int(c)]
            counts[label] = counts.get(label, 0) + 1
        src = Path(r.path).name
        summary = ", ".join(f"{v} {k}" for k, v in counts.items()) or "no damage detected"
        print(f"{src}: {summary}")
    if results:
        print(f"Saved to: {results[0].save_dir}")
    return results
