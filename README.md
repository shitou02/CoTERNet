# CoTERNet

**Correspondence-Guided Transport and Evidence-Conditioned Routing for Selective Cross-Modal Feature Updating**

CoTERNet is an RGB-D object detector. It uses the same local correspondences to aggregate neighboring depth features and guide how they update RGB features at four scales (P2–P5).

[Model](configs/models/coternet.yaml) · [Core modules](ultralytics/nn/modules/coternet.py) · [Baseline](configs/models/baseline.yaml) · [Experiments](#experiments)

[![CoTERNet architecture showing the RGB and depth encoders, RGB reference construction, cross-modal interaction and four-scale detection head](assets/architecture.png)](assets/architecture.png)

## Installation

Use Python 3.10+ in a clean environment. This repository includes a modified copy of Ultralytics.

```bash
git clone https://github.com/shitou02/CoTERNet.git
cd CoTERNet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU training, install PyTorch and torchvision builds compatible with your CUDA environment before installing the remaining requirements.

## Prepare RGB-D data

Copy the [KFuji RGB-DS template](configs/datasets/kfuji.yaml) and set `path` to your dataset's absolute path. Keep `channels: 4`.

```bash
cp configs/datasets/kfuji.yaml configs/datasets/kfuji_local.yaml
```

Use the same layout for `train`, `val` and `test`.

```text
dataset/
├── train/
│   ├── images/sample_RGBhr.jpg
│   ├── depth/sample_DS.npy
│   └── labels/sample_RGBhr.txt
├── val/
└── test/
```

- **Pairing.** Align depth maps with RGB images. Adjust `depth_image_suffix` and `depth_suffix` in the YAML to match your filenames.
- **Depth.** Use 2D floating-point NPY or 16-bit unsigned PNG (`depth_scale` defaults to 256). Larger values indicate greater distance. KFuji uses relative depth in the range 0–255, with zero for missing values.
- **Labels.** Use normalized YOLO boxes (`class_id center_x center_y width height`) with class ID 0.

The KFuji image-level split contains 619 training, 155 validation and 193 test pairs. Acquisition groups can span splits. Datasets, split lists, checkpoints and the private Persimmon configuration are excluded.

## Train and evaluate

```bash
python train.py --model configs/models/coternet.yaml \
  --data configs/datasets/kfuji_local.yaml --name coternet_kfuji --device 0

python train.py --model configs/models/baseline.yaml \
  --data configs/datasets/kfuji_local.yaml --name baseline_kfuji --device 0
```

[Training defaults](train.py) are 100 epochs from scratch, seed 42, batch size 4, image size 640 and AMP off. Automatic optimizer selection chose AdamW (initial learning rate 0.002) on both datasets. Mosaic stops for the final 30 epochs and all random augmentation stops for the final 10.

<details>
<summary>Resume training or use multiple GPUs</summary>

```bash
python train.py --resume output/coternet_kfuji/weights/last.pt \
  --data configs/datasets/kfuji_local.yaml --device 0
```

For multiple GPUs, use `--device 0,1` and a global batch size divisible by the GPU count.

</details>

Validation box mAP50–95 selects `best.pt`. Evaluate on the test set below or use `--split val` for validation.

```bash
python val.py --model output/coternet_kfuji/weights/best.pt \
  --data configs/datasets/kfuji_local.yaml --split test --device 0
```

Read COCO AP as a fraction from the `AP` field in `output/validation/coternet_kfuji_test_normal/coco_metrics.json`.

## Predict on one RGB-D pair

```bash
python predict.py --model output/coternet_kfuji/weights/best.pt \
  --rgb sample_RGBhr.jpg --depth sample_DS.npy --device cpu
```

[Prediction](predict.py) returns JSON detections with box coordinates (`xyxy`), confidence scores and class IDs.

## Architecture

| Component | Implementation                   | Role                                                                                                                |
| --------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| CRR       | `ContextEnhancedRGBReference`    | Combines local RGB features with gated global context.                                                              |
| CLT       | `SelectiveCrossModalInteraction` | Aggregates depth features over a five-position neighborhood.                                                        |
| ESR       | `SelectiveCrossModalInteraction` | Uses correspondence and depth gradient cues to weight local and global candidates and regulate the residual update. |

## Experiments

<details>
<summary>Ablations and controlled comparisons</summary>

Pass any [ablation](configs/ablation) or [control](configs/controls) YAML to `--model`. The paper reports these experiments on Persimmon. This example uses KFuji.

```bash
python train.py --model configs/ablation/crr_clt.yaml \
  --data configs/datasets/kfuji_local.yaml --device 0
```

With ESR alone, local matching supplies routing cues and only the global candidate contributes to the update.

| Control                                                      | Change                                                                                                     |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| [Direct local updating](configs/controls/direct_local.yaml)  | Independent training run of the [CRR and CLT ablation](configs/ablation/crr_clt.yaml).                     |
| [Image-level routing](configs/controls/image_level.yaml)     | Averages routing logits across spatial positions.                                                          |
| [Preset routing](configs/controls/preset.yaml)               | Sets local and suppression priors from the center–neighbor score margin, with a global weight near `1e-6`. |
| [E1 · Uniform transport](configs/controls/e1_uniform.yaml)   | Averages neighboring values while retaining correspondence cues for routing.                               |
| [E2 · Decoupled routing](configs/controls/e2_decoupled.yaml) | Learns separate query and key projections for routing.                                                     |

CoTERNet used deterministic training on one GPU. E1 and E2 ran with deterministic execution disabled and resumed on two GPUs at epochs 75 and 71, respectively, keeping the global batch size at 4.

</details>

<details>
<summary>Depth perturbations</summary>

Evaluate the original input and 11 perturbations with one checkpoint. See [val.py](val.py) for individual modes.

```bash
python val.py --model output/coternet_kfuji/weights/best.pt \
  --data configs/datasets/kfuji_local.yaml --split val --depth-mode all --device 0
```

The script reports detection metrics. The paper's internal response statistics require separate feature extraction.

</details>

<details>
<summary>Model complexity</summary>

Parameter counts include only parameters used in each configuration's forward pass. THOP estimates GFLOPs on a `1 × 4 × 640 × 640` input with two operations per multiply–accumulate.

</details>

## Attribution

Adapted from [Ultralytics 8.4.174](https://github.com/ultralytics/ultralytics/tree/7f43c3eece58ffa0ed8297ed71c29ec860a50164) under the [AGPL-3.0 license](LICENSE). See [CITATION.cff](CITATION.cff) for software attribution.
