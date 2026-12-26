# CoTERNet

**Correspondence-Guided Transport and Evidence-Conditioned Routing for Selective Cross-Modal Feature Updating**

CoTERNet uses depth to update an RGB reference representation at four feature scales (P2–P5). The same local correspondence scores guide depth feature aggregation and provide cues for spatial routing. At each location, the router controls the balance between local and global candidates and the strength of the residual update.

[Model definition](configs/models/coternet.yaml) · [Core modules](ultralytics/nn/modules/coternet.py) · [Baseline](configs/models/baseline.yaml) · [Experiment configurations](#optional-experiments)

## Installation

Use Python 3.10 or later and a clean environment because this repository includes its own modified `ultralytics` package.

```bash
git clone https://github.com/shitou02/CoTERNet.git
cd CoTERNet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU training, install compatible PyTorch and torchvision builds for your CUDA environment before installing the remaining dependencies. Local CPU checks used Python 3.10, PyTorch 2.3.0, torchvision 0.18.0 and faster-coco-eval 1.7.1.

## Prepare RGB-D data

The repository provides a [KFuji RGB-DS configuration template](configs/datasets/kfuji.yaml). Datasets and checkpoints are not included. The private Persimmon dataset and its configuration are excluded from the release.

Create a local configuration and set its `path` to the absolute directory containing the prepared splits. Only the KFuji template is intended for version control under `configs/datasets/`.

```bash
cp configs/datasets/kfuji.yaml configs/datasets/kfuji_local.yaml
```

The loader expects paired files in the following layout. Prepare the same directory structure for `train`, `val` and `test`. Each split must already be defined.

```text
dataset/
├── train/
│   ├── images/   sample_RGBhr.jpg
│   ├── depth/    sample_DS.png
│   └── labels/   sample_RGBhr.txt
├── val/
│   ├── images/
│   ├── depth/
│   └── labels/
└── test/
    ├── images/
    ├── depth/
    └── labels/
```

- **Pairing.** The loader replaces `depth_image_suffix` in the RGB filename stem with `depth_suffix` and looks for a PNG, then an NPY file. Depth must be spatially aligned with RGB. Labels use the RGB stem.
- **Depth.** Supply a 2D floating-point NPY array in meters or a 16-bit unsigned PNG scaled by `depth_scale` (default 256). Per-image encoding maps the 2nd and 98th percentiles of valid depth to 255 and 114, respectively. Invalid depth and padding use 114.
- **Labels.** Use one YOLO box per line with normalized coordinates in the order `class_id center_x center_y width height`. The supplied models use one class with ID 0.

For another dataset, copy the template under a different filename. Adapt the RGB and depth split paths, suffixes and class name. Keep `channels: 4` and pass the local YAML explicitly with `--data`.

## Train and evaluate

Train CoTERNet and the baseline on the same split. The explicit run names below determine the paths used in the evaluation examples.

```bash
python train.py --model configs/models/coternet.yaml --data configs/datasets/kfuji_local.yaml --name coternet_kfuji --device 0
python train.py --model configs/models/baseline.yaml --data configs/datasets/kfuji_local.yaml --name baseline_kfuji --device 0
```

[Training defaults](train.py) use 100 epochs from scratch, seed 42, batch size 4, image size 640 and full precision. Mosaic is disabled for the last 30 epochs and random augmentation for the last 10. The optimizer is selected automatically. Each run records its settings in `output/<run>/args.yaml`. For multiple GPUs, use a device list such as `--device 0,1` and a total batch size divisible by the device count.

Resume an interrupted run with its training checkpoint and the same dataset configuration.

```bash
python train.py --resume output/coternet_kfuji/weights/last.pt --data configs/datasets/kfuji_local.yaml --device 0
```

Evaluate a trusted checkpoint on the held-out test split. For validation, use `--split val`.

```bash
python val.py --model output/coternet_kfuji/weights/best.pt --data configs/datasets/kfuji_local.yaml --split test --device 0
```

By default, [validation](val.py) writes `predictions.json`, `coco_metrics.json` and `depth_diagnostic.json` under `output/validation/<run>_<split>_<depth-mode>/`. COCO AP and AR are reported as fractions. The condition record identifies the checkpoint and the depth transformation.

## Predict on one RGB-D pair

```bash
python predict.py --model output/coternet_kfuji/weights/best.pt --rgb sample_RGBhr.jpg --depth sample_DS.png --device cpu
```

[Prediction](predict.py) prints JSON detections with `xyxy` coordinates in the original image, a confidence score and a class ID. The default confidence threshold is 0.25. Single-pair prediction uses square letterboxing. Use `val.py` for dataset metrics with rectangular batches.

## Implementation

The [core file](ultralytics/nn/modules/coternet.py) contains two main blocks. The [baseline](configs/models/baseline.yaml) uses feature concatenation at the same four scales.

| Paper component | Implementation | Role |
| --- | --- | --- |
| Context-enhanced RGB reference construction (CRR) | `ContextEnhancedRGBReference` | Gates pooled self-attention context into local RGB features. |
| Local correspondence-guided transport (CLT) | `SelectiveCrossModalInteraction` | Scores the center and four adjacent depth locations and aggregates their projected values. |
| Evidence-conditioned selective routing (ESR) | `SelectiveCrossModalInteraction` | Uses correspondence statistics and relative depth-feature gradients to route local and global candidates and suppress updates. |

CLT and ESR share a single interaction layer. The five transport weights describe where the local message comes from. The three routing weights control local contribution, global contribution and suppression. The applied residual also depends on the candidate features.

## Optional experiments

<details>
<summary>Ablations and controlled comparisons</summary>

All configurations use the same training and evaluation scripts. For example, the following command enables CRR and CLT with direct local updating.

```bash
python train.py --model configs/ablation/crr_clt.yaml --data configs/datasets/kfuji_local.yaml --device 0
```

| Ablation | Configuration |
| --- | --- |
| CRR only | [crr.yaml](configs/ablation/crr.yaml) |
| CLT only | [clt.yaml](configs/ablation/clt.yaml) |
| ESR only | [esr.yaml](configs/ablation/esr.yaml) |
| CRR and CLT | [crr_clt.yaml](configs/ablation/crr_clt.yaml) |
| CRR and ESR | [crr_esr.yaml](configs/ablation/crr_esr.yaml) |
| CLT and ESR | [clt_esr.yaml](configs/ablation/clt_esr.yaml) |

With ESR alone, local correspondence still supplies routing cues while the global candidate supplies the update. The CRR and CLT configuration and the direct local control share the same update rule and retain separate run names.

| Controlled comparison | Change to the full model |
| --- | --- |
| [Direct local updating](configs/controls/direct_local.yaml) | Uses the local candidate directly with a learned scale. |
| [Image-level routing](configs/controls/image_level.yaml) | Averages routing logits across spatial positions. |
| [Preset correspondence routing](configs/controls/preset.yaml) | Derives a fixed routing rule from the center-to-neighbor score margin. |
| [E1 · Uniform neighborhood transport](configs/controls/e1_uniform.yaml) | Averages local values while retaining learned correspondence cues for routing. |
| [E2 · Decoupled correspondence routing](configs/controls/e2_decoupled.yaml) | Uses independent query and key projections for routing. |

The original E1 and E2 runs resumed from intermediate checkpoints and changed GPU counts. Their configurations disable deterministic execution. A fresh run does not reproduce the interruption or the device schedule. Running these configurations on KFuji illustrates the workflow and does not reproduce results obtained on the private split.

</details>

<details>
<summary>Depth perturbations</summary>

Evaluate the same checkpoint with the original depth input and 11 perturbations. Each condition has its own output directory.

```bash
python val.py --model output/coternet_kfuji/weights/best.pt --data configs/datasets/kfuji_local.yaml --split val --depth-mode all --device 0
```

Use a single value for `--depth-mode` to evaluate one condition. Options include `normal`, `constant`, `shuffle`, `blur`, `noise`, `holes`, `shift_x4`, `shift_x12`, `shift_x_neg4`, `shift_y4`, `shift_y_neg4` and `mixed`. Keep the split, image size and batch size fixed when comparing models. Shuffle requires at least two samples to change the pairing.

</details>

## Attribution

The detection runtime is adapted from [Ultralytics 8.4.174](https://github.com/ultralytics/ultralytics/tree/7f43c3eece58ffa0ed8297ed71c29ec860a50164) and distributed under the [AGPL-3.0 license](LICENSE). See [CITATION.cff](CITATION.cff) for software attribution.
