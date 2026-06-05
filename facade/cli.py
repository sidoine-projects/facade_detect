import argparse

from . import config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="facade", description="Facade damage detection with YOLO")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_prep = sub.add_parser("prepare", help="Build a YOLO dataset")
    src = p_prep.add_mutually_exclusive_group(required=True)
    src.add_argument("--roboflow", action="store_true", help="Download from Roboflow Universe")
    src.add_argument("--from-folder", metavar="DIR", help="Use your own labeled images")
    p_prep.add_argument("--workspace")
    p_prep.add_argument("--project")
    p_prep.add_argument("--version")
    p_prep.add_argument("--api-key")
    p_prep.add_argument("--labels", help="Labels dir (from-folder; defaults to images dir)")
    p_prep.add_argument("--val-split", type=float, default=0.2)

    p_train = sub.add_parser("train", help="Train YOLO on the dataset")
    p_train.add_argument("--data", default=None)
    p_train.add_argument("--model", default=config.DEFAULT_MODEL)
    p_train.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    p_train.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    p_train.add_argument("--batch", type=int, default=config.DEFAULT_BATCH)
    p_train.add_argument("--device", default=0)

    p_ui = sub.add_parser("ui", help="Launch the web interface")
    p_ui.add_argument("--weights", default=None)
    p_ui.add_argument("--device", default=0)
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true", help="Create a public Gradio link")

    p_det = sub.add_parser("detect", help="Detect damage in images/video/webcam")
    p_det.add_argument("source", help="Image, folder, video, or webcam index (0)")
    p_det.add_argument("--weights", default=None)
    p_det.add_argument("--conf", type=float, default=0.25)
    p_det.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    p_det.add_argument("--device", default=0)
    p_det.add_argument("--show", action="store_true")

    args = parser.parse_args(argv)

    if args.mode == "prepare":
        from . import data

        if args.roboflow:
            if not (args.workspace and args.project and args.version):
                parser.error("--roboflow needs --workspace --project --version")
            data.prepare_roboflow(args.workspace, args.project, args.version, args.api_key)
        else:
            data.prepare_from_folder(args.from_folder, args.labels, args.val_split)

    elif args.mode == "train":
        from . import train

        train.train(
            data=args.data,
            model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
        )

    elif args.mode == "ui":
        from . import app

        app.launch(weights=args.weights, device=args.device, share=args.share, port=args.port)

    elif args.mode == "detect":
        from . import detect

        detect.detect(
            args.source,
            weights=args.weights,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            show=args.show,
        )


if __name__ == "__main__":
    main()
