"""Validate an RGB-D checkpoint and report complete COCO detection metrics."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ultralytics.data.dataset import RGBDDataset
from ultralytics.data.utils import load_depth
from ultralytics.models.yolo.detect.val import RGBDValidator
from ultralytics.utils import LOGGER

DEPTH_MODES = {
    "normal": "Original paired encoded relative-depth channel.",
    "shuffle": "Depth maps paired by a deterministic half-dataset circular shift.",
    "constant": "Depth channel replaced by the neutral invalid-depth encoding 114.",
    "blur": "Encoded depth channel smoothed by a 31x31 Gaussian kernel.",
    "noise": "Deterministic zero-mean Gaussian noise with encoded-channel standard deviation 8.",
    "holes": "Eight deterministic rectangular missing-depth regions encoded with neutral value 114.",
    "shift_x4": "Depth translated right by approximately 4 pixels at 640 input scale with edge replication.",
    "shift_x12": "Depth translated right by approximately 12 pixels at 640 input scale with edge replication.",
    "shift_x_neg4": "Depth translated left by approximately 4 pixels at 640 input scale with edge replication.",
    "shift_y4": "Depth translated down by approximately 4 pixels at 640 input scale with edge replication.",
    "shift_y_neg4": "Depth translated up by approximately 4 pixels at 640 input scale with edge replication.",
    "mixed": "Combined 4-pixel right/down shift, Gaussian noise, and structured missing-depth regions.",
}


class DepthPerturbationDataset(RGBDDataset):
    """Apply deterministic validation-only perturbations to the depth channel."""

    depth_mode = "normal"

    @staticmethod
    def _shift(channel: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        """Translate encoded depth with edge replication and no wraparound."""
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(channel, matrix, (channel.shape[1], channel.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    def get_image_and_label(self, index: int) -> dict:
        """Return one sample with the requested diagnostic depth input."""
        label = super().get_image_and_label(index)
        if self.depth_mode == "normal":
            return label

        if self.depth_mode == "shuffle":
            source = (index + max(1, len(self.depth_files) // 2)) % len(self.depth_files)
            depth = load_depth(self.depth_files[source], self.depth_scale)
            height, width = label["img"].shape[:2]
            if depth.shape != (height, width):
                depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
            channel = self._encode_depth(depth)
        elif self.depth_mode == "constant":
            channel = np.full(label["img"].shape[:2], self.depth_invalid_value, dtype=np.uint8)
        elif self.depth_mode == "blur":
            channel = cv2.GaussianBlur(label["img"][..., 3], (31, 31), 0)
        else:
            channel = label["img"][..., 3].copy()
            height, width = channel.shape
            scale_x, scale_y = width / 640, height / 640
            shifts = {
                "shift_x4": (round(4 * scale_x), 0),
                "shift_x12": (round(12 * scale_x), 0),
                "shift_x_neg4": (-round(4 * scale_x), 0),
                "shift_y4": (0, round(4 * scale_y)),
                "shift_y_neg4": (0, -round(4 * scale_y)),
            }
            if self.depth_mode in shifts:
                channel = self._shift(channel, *shifts[self.depth_mode])
            if self.depth_mode in {"noise", "mixed"}:
                rng = np.random.default_rng(index)
                channel = np.clip(channel.astype(np.float32) + rng.normal(0, 8, channel.shape), 0, 255).astype(np.uint8)
            if self.depth_mode in {"holes", "mixed"}:
                rng = np.random.default_rng(index + 10_000)
                for _ in range(8):
                    hole_h = max(1, round(height * rng.uniform(0.08, 0.18)))
                    hole_w = max(1, round(width * rng.uniform(0.08, 0.18)))
                    y = rng.integers(0, max(1, height - hole_h + 1))
                    x = rng.integers(0, max(1, width - hole_w + 1))
                    channel[y : y + hole_h, x : x + hole_w] = self.depth_invalid_value
            if self.depth_mode == "mixed":
                channel = self._shift(channel, round(4 * scale_x), round(4 * scale_y))

        label["img"] = np.ascontiguousarray(np.concatenate((label["img"][..., :3], channel[..., None]), axis=-1))
        return label


class DepthPerturbationValidator(RGBDValidator):
    """Build an RGB-D validation dataset with a controlled depth perturbation."""

    def __init__(self, *args, depth_mode: str = "normal", **kwargs):
        """Store the validation-only depth perturbation mode."""
        super().__init__(*args, **kwargs)
        self.depth_mode = depth_mode

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None) -> RGBDDataset:
        """Build the normal dataset and attach the requested diagnostic mode."""
        dataset = DepthPerturbationDataset.from_config(self.args, img_path, batch, self.data, mode, self.stride)
        dataset.depth_mode = self.depth_mode
        return dataset


def parse_args() -> argparse.Namespace:
    """Parse RGB-D validation arguments."""
    parser = argparse.ArgumentParser(description="Validate an RGB-D checkpoint on the val or test split.")
    parser.add_argument("--model", required=True, type=Path, help="Checkpoint path, usually output/<run>/weights/best.pt.")
    parser.add_argument("--data", required=True, help="RGB-D dataset YAML.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="0", help="CUDA device, e.g. 0.")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="Keep 0 for reliable standalone RGB-D validation.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=Path, default=Path.cwd() / "output" / "validation")
    parser.add_argument("--name", help="Output name, defaults to <training-run>_<split>_<depth-mode>.")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--depth-mode",
        choices=(*DEPTH_MODES, "all"),
        default="normal",
        help="Validation-only depth perturbation; never changes the checkpoint or model structure.",
    )
    parser.add_argument("--no-save-json", action="store_false", dest="save_json")
    parser.set_defaults(save_json=True)
    return parser.parse_args()


def main() -> None:
    """Run four-channel validation and print the saved COCO summary."""
    args = parse_args()
    modes = DEPTH_MODES if args.depth_mode == "all" else [args.depth_mode]
    for mode in modes:
        evaluate(args, mode)


def evaluate(args: argparse.Namespace, mode: str) -> None:
    """Run one condition in a separate output directory."""
    model = args.model.expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model}")
    name = args.name or f"{model.parent.parent.name}_{args.split}"
    if not args.name or args.depth_mode == "all":
        name = f"{name}_{mode}"
    project = args.project.expanduser().resolve()
    validator = DepthPerturbationValidator(
        depth_mode=mode,
        args={
            "model": str(model),
            "data": args.data,
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": args.device,
            "amp": False,
            "plots": args.plots,
            "save_json": args.save_json,
            "project": str(project),
            "name": name,
            "exist_ok": False,
        }
    )
    validator()
    metrics_file = validator.save_dir / "coco_metrics.json"
    if args.save_json and not metrics_file.is_file():
        raise RuntimeError(f"No COCO summary for {mode}. Check detections and faster-coco-eval.")
    if args.save_json:
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        manifest = {
            "checkpoint": str(model),
            "data": args.data,
            "split": args.split,
            "depth_mode": mode,
            "definition": DEPTH_MODES[mode],
            "metrics_file": str(metrics_file),
        }
        (validator.save_dir / "depth_diagnostic.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        LOGGER.info(
            "COCO summary: "
            + ", ".join(f"{key}={metrics[key]:.5f}" for key in ("AP", "AP50", "AP75", "APs", "APm", "APl"))
        )
        LOGGER.info(f"COCO metrics JSON: {metrics_file}")


if __name__ == "__main__":
    main()
