# SpaceAI: Cislunar Debris Final-Region Prediction

Public Python implementation accompanying the conference paper **“AI-Assisted Graph-Based Prediction of Debris Distribution from Periodic-Orbit Fragmentation in the Cislunar Region”** and its presentation at IAA SpaceAI 2026.

This repository contains the machine-learning code used for:

- multilayer perceptron (MLP) final-region prediction;
- compact U-Net models with and without FTLE inputs;
- FTLE-teacher/no-FTLE-student knowledge distillation; and
- physically meaningful coarse-region prediction.

The original trajectory data, derived ML datasets, and MATLAB orbit/fragmentation code are maintained in a separate private repository and are not distributed here. Their expected interfaces are documented in [DATA_SCHEMA.md](DATA_SCHEMA.md).

## Repository layout

```text
scripts/
  prepare_data.py          Build MLP and compact U-Net datasets
  make_coarse_data.py      Build 3-class and 4-class coarse datasets
  train_mlp.py             Train baseline/large/class-weighted MLP models
  train_unet.py            Train the presentation's shallow U-Net
  train_distillation.py    Distill an FTLE teacher into a no-FTLE student
  evaluate_unet.py         Evaluate a saved U-Net checkpoint
results/                   Selected metrics and representative maps
examples/                  One representative animation
```

PINN, XGBoost, patch-CNN, hierarchical, proxy-feature, and unrelated exploratory experiments are intentionally excluded.

## Environment

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

All commands below assume the repository root is the current directory.

## Data availability

The ML scripts expect files under `ml_data/`, but that directory is intentionally excluded from the public repository. To reproduce the full experiments, obtain the underlying graph-label, DRO-state, and FTLE data from the authors, then follow [DATA_SCHEMA.md](DATA_SCHEMA.md).

If authorized source files are available locally, generate the datasets with:

```bash
python scripts/prepare_data.py
python scripts/make_coarse_data.py
```

The default private input paths are `data.mat`, `FT.mat`, and `dro_trajectory_output/DRO_spatial_locations_k_1_to_196.csv`. These paths are excluded by `.gitignore` so they cannot be committed accidentally.

## MLP experiments

```bash
python scripts/train_mlp.py \
  --dataset ml_data/physical_dataset.npz \
  --output-dir ml_runs/mlp_baseline \
  --model-size baseline \
  --loss-weight none

python scripts/train_mlp.py \
  --dataset ml_data/physical_dataset.npz \
  --output-dir ml_runs/mlp_large_weighted \
  --hidden-dims 512,256,128 \
  --loss-weight inverse \
  --epochs 200
```

PowerShell users may put each command on one line or replace Bash line continuations (`\`) with PowerShell backticks.

## Compact U-Net

```bash
# No-FTLE model
python scripts/train_unet.py \
  --dataset ml_data/compact13_no_FTLE.npz \
  --output-dir ml_runs/unet_no_ftle \
  --width 96 --conv-blocks 3 --epochs 1000 \
  --loss-weight sqrt --save-predictions

# FTLE-informed teacher
python scripts/train_unet.py \
  --dataset ml_data/compact_cnn_dataset.npz \
  --output-dir ml_runs/unet_ftle_teacher \
  --width 96 --conv-blocks 3 --epochs 1000 \
  --loss-weight sqrt --save-predictions
```

Evaluate a saved checkpoint:

```bash
python scripts/evaluate_unet.py \
  --run-dir ml_runs/unet_no_ftle \
  --dataset ml_data/compact13_no_FTLE.npz \
  --split test --save-predictions
```

## Knowledge distillation

```bash
python scripts/train_distillation.py \
  --student-dataset ml_data/compact13_no_FTLE.npz \
  --teacher-dataset ml_data/compact_cnn_dataset.npz \
  --teacher-run-dir ml_runs/unet_ftle_teacher \
  --student-init-run-dir ml_runs/unet_no_ftle \
  --output-dir ml_runs/unet_distilled \
  --temperature 4 --kd-weight 0.5 \
  --save-predictions
```

## Coarse-region prediction

```bash
python scripts/make_coarse_data.py

python scripts/train_unet.py \
  --dataset ml_data/coarse_compact13_no_FTLE.npz \
  --output-dir ml_runs/coarse_no_ftle \
  --width 96 --conv-blocks 3 --epochs 1000 \
  --loss-weight sqrt --save-predictions
```

The three-class mapping represents Moon vicinity (10), Earth vicinity (20), and exterior (30). The four-class variant retains Moon impact (19) separately.

## Results and reproducibility

Historical metrics and representative `k=151` maps are included under `results/`. Full checkpoints, per-frame CSVs, private inputs, and bulk training outputs are excluded.

- Dataset splits are made by DRO collision-location index `k`.
- Ejection angle is measured from the rotating-frame positive x-axis.
- Input channels are standardized using training-split statistics only.
- Fixed seeds reduce, but do not eliminate, variation across PyTorch/CUDA versions.

## Citation and license

Citation metadata is provided in `CITATION.cff`. Replace its placeholder repository URL and add the final proceedings DOI when available.

No open-source license has been selected yet. The current `LICENSE` reserves all rights until the coauthors and data contributors agree on public-release terms.
