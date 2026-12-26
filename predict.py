"""Run CoTERNet on an aligned RGB and depth pair and report boxes in original image coordinates."""

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import torch


def main() -> None:
    """Resize both modalities, encode depth, and return detections as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True, help="Float NPY or uint16 PNG depth map.")
    parser.add_argument("--depth-scale", type=float, default=256.0, help="PNG depth divisor.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Missing checkpoint: {args.model}")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    image = cv2.imread(str(args.rgb))
    if image is None:
        parser.error(f"Cannot open RGB image: {args.rgb}")
    with redirect_stdout(sys.stderr):
        boxes = predict(args, image)
    print(json.dumps(boxes))


@torch.inference_mode()
def predict(args: argparse.Namespace, image: np.ndarray) -> list[dict]:
    from ultralytics.data.utils import encode_depth, load_depth
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.torch_utils import select_device

    depth = load_depth(args.depth, args.depth_scale)
    height, width = image.shape[:2]
    scale = args.imgsz / max(height, width)
    resized_height, resized_width = (min(args.imgsz, math.ceil(dim * scale)) for dim in (height, width))
    rgb = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)[..., ::-1]
    depth = cv2.resize(depth, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    top, left = (args.imgsz - resized_height) // 2, (args.imgsz - resized_width) // 2
    canvas = np.full((args.imgsz, args.imgsz, 4), 114, dtype=np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = np.dstack((rgb, encode_depth(depth)))

    device = select_device(args.device, verbose=False)
    model, _ = load_checkpoint(str(args.model), device=device)
    rgbd = torch.from_numpy(canvas).permute(2, 0, 1).contiguous().unsqueeze(0).to(device).float() / 255
    detections = non_max_suppression(model(rgbd), args.conf, args.iou, nc=len(model.names))[0].cpu()
    detections[:, [0, 2]] = ((detections[:, [0, 2]] - left) * width / resized_width).clamp(0, width)
    detections[:, [1, 3]] = ((detections[:, [1, 3]] - top) * height / resized_height).clamp(0, height)
    return [{"xyxy": row[:4], "score": row[4], "class_id": int(row[5])} for row in detections.tolist()]


if __name__ == "__main__":
    main()
