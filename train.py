"""Train CoTERNet, the baseline, or a controlled variant on RGB-D pairs."""

import argparse
from functools import partial
from pathlib import Path

from ultralytics.models.yolo.detect.train import RGBDTrainer
from ultralytics.utils import LOGGER, YAML


def parse_args() -> argparse.Namespace:
    """Parse RGB-D training options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/models/coternet.yaml"), help="Model YAML.")
    parser.add_argument("--data", required=True, help="RGB-D dataset YAML.")
    parser.add_argument("--device", default="0", help="CUDA device, e.g. 0 or 0,1.")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", help="Run name, defaults to <model>_<dataset>.")
    parser.add_argument("--project", type=Path, default=Path.cwd() / "output")
    parser.add_argument("--resume", default=False, help="Path to last.pt from an unfinished run.")
    parser.add_argument("--exist-ok", action="store_true", help="Reuse an existing output directory.")
    parser.add_argument(
        "--clean-epochs",
        type=int,
        default=10,
        help="Disable random augmentation for the final N epochs (0 skips this stage).",
    )
    parser.add_argument("--close-mosaic", type=int, default=30, help="Disable mosaic for the final N epochs.")
    return parser.parse_args()


def disable_final_augmentation(trainer: RGBDTrainer, clean_epochs: int = 10) -> None:
    """Rebuild training transforms without randomness for the requested final epochs."""
    if not clean_epochs or trainer.epoch < trainer.epochs - clean_epochs or getattr(trainer, "_rgbd_clean_stage", False):
        return
    trainer._rgbd_clean_stage = True
    for key in (
        "mosaic",
        "mixup",
        "cutmix",
        "copy_paste",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "hsv_h",
        "hsv_s",
        "hsv_v",
    ):
        setattr(trainer.args, key, 0.0)
    trainer._close_dataloader_mosaic()
    trainer.train_loader.reset()
    LOGGER.info(f"RGB-D clean stage: disabled random augmentation for the final {clean_epochs} epochs")


def main() -> None:
    """Train an RGB-D model and record validation and COCO metrics after every epoch."""
    args = parse_args()
    project = args.project.expanduser().resolve()
    model = args.model.expanduser().resolve()
    if not args.resume and (not model.is_file() or model.suffix not in {".yaml", ".yml"}):
        raise FileNotFoundError(f"Pass a model YAML or use --resume with a training checkpoint: {model}")
    if args.resume and not Path(args.resume).is_file():
        raise FileNotFoundError(args.resume)
    overrides = {
        "model": str(model),
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "amp": False,
        "pretrained": False,
        "resume": args.resume,
        "epochs": args.epochs,
        "patience": 0,
        "seed": args.seed,
        "workers": args.workers,
        "plots": False,
        "save_json": True,
        "mosaic": 0.25,
        "close_mosaic": args.close_mosaic,
        "degrees": 0.0,
        "translate": 0.08,
        "scale": 0.25,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "hsv_h": 0.01,
        "hsv_s": 0.4,
        "hsv_v": 0.3,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "project": str(project),
        "name": args.name or f"{model.stem}_{Path(args.data).stem}",
        "exist_ok": args.exist_ok,
    }
    if not args.resume:
        layer_names = {layer[2] for layer in YAML.load(model)["neck"]}
        non_deterministic_layers = {
            "UniformNeighborhoodTransport",
            "DecoupledCorrespondenceRouting",
            "UniformNeighborhoodFusion",
            "DecoupledCorrespondenceFusion",
        }
        overrides["deterministic"] = layer_names.isdisjoint(non_deterministic_layers)
    trainer = RGBDTrainer(overrides=overrides)
    trainer.add_callback("on_train_epoch_start", partial(disable_final_augmentation, clean_epochs=args.clean_epochs))
    trainer.train()


if __name__ == "__main__":
    main()
