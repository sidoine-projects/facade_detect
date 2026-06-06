from pathlib import Path

from . import config

CLASS_COLORS = {
    "algae": "#2e8b57",
    "crack": "#d62728",
    "peeling": "#ff7f0e",
    "spalling": "#1f77b4",
}


def _load_model(weights=None):
    from ultralytics import YOLO

    weights = weights or (config.RUNS_DIR / "facade" / "weights" / "best.pt")
    if not Path(weights).exists():
        raise SystemExit(f"Weights not found: {weights}. Train first or pass --weights.")
    return YOLO(str(weights))


def launch(weights=None, device=0, share=False, port=7860):
    import gradio as gr

    model = _load_model(weights)
    names = model.names

    def predict(image, conf, imgsz):
        if image is None:
            return None, "Upload an image to start."
        # `image` is a PIL.Image (RGB); Ultralytics reads PIL as RGB correctly.
        # Passing a NumPy array would be interpreted as BGR and wreck detection.
        res = model.predict(image, conf=conf, imgsz=int(imgsz), device=device, verbose=False)[0]
        annotated = res.plot()[:, :, ::-1].copy()  # BGR -> RGB, contiguous for display

        counts = {}
        for c in res.boxes.cls.tolist():
            label = names[int(c)]
            counts[label] = counts.get(label, 0) + 1
        if counts:
            lines = [f"**{n} × {lbl}**" for lbl, n in sorted(counts.items(), key=lambda x: -x[1])]
            summary = "### Detected damage\n" + "\n\n".join(lines)
        else:
            summary = "### No damage detected\nTry a higher resolution (1280/1920) or lower confidence for distant buildings."
        return annotated, summary

    with gr.Blocks(title="Facade Damage Detector") as demo:
        gr.Markdown(
            "# 🏚️ Facade Damage Detector\n"
            "Upload a building photo to detect **algae · crack · peeling · spalling . Stain**. "
            "For buildings shot from a distance, raise the resolution to 1280 or 1920."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Input image", sources=["upload", "clipboard"])
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                imgsz = gr.Dropdown([640, 1280, 1920], value=1280, label="Inference resolution (px)")
                btn = gr.Button("Detect damage", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(label="Detections")
                out_txt = gr.Markdown()

        btn.click(predict, inputs=[inp, conf, imgsz], outputs=[out_img, out_txt])
        inp.change(predict, inputs=[inp, conf, imgsz], outputs=[out_img, out_txt])

    demo.launch(share=share, server_port=port, inbrowser=True)
