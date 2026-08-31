# Private data interface

This public repository does not distribute the source or derived datasets. The scripts expect the following local files.

## Source inputs

### `data.mat`

- MATLAB variable: `data`
- Shape: `(73, 101, 196)`
- Axes: ejection angle, delta-v magnitude, DRO index `k`
- Values: graph-based final-region labels; `0` marks frames/cells without a populated label
- Populated conference frames: every fifth index from `k=1` through `k=196`

### `FT.mat`

- MATLAB variable: `FT`
- Accepted shape: `(101, 73, 196)` or `(73, 101, 196)`
- Values: FTLE values aligned with `data.mat`

### `dro_trajectory_output/DRO_spatial_locations_k_1_to_196.csv`

| Column | Meaning |
| --- | --- |
| `k` | DRO location index, 1 through 196 |
| `x`, `y` | rotating-frame nondimensional position |
| `vx`, `vy` | rotating-frame nondimensional velocity |

## Generated NPZ files

`prepare_data.py` creates `baseline_dataset.npz`, `physical_dataset.npz`, `compact13_no_FTLE.npz`, and `compact_cnn_dataset.npz`.

The U-Net datasets contain:

| Key | Shape or meaning |
| --- | --- |
| `X_images` | `(40, channels, 73, 101)` |
| `y_maps` | `(40, 73, 101)`, contiguous class indices |
| `raw_y_maps` | `(40, 73, 101)`, original graph labels |
| `valid_maps` | `(40, 73, 101)` boolean mask |
| `k_values` | 40 DRO indices |
| `class_labels` | mapping from class index to graph label |
| `feature_names` | ordered channel names |

The no-FTLE model uses 13 channels:

```text
x, y, vx, vy, sin_angle, cos_angle, r_moon,
phase_sin, phase_cos, delta_v_nd, vx_after, vy_after, jacobi_after
```

The FTLE model appends `ftle`, `log1p_ftle`, and `ftle_rank`.

`make_coarse_data.py` creates three additional datasets with label sets `(10, 20, 30)` and `(10, 19, 20, 30)`.

## Angle convention

Ejection angle is measured from the rotating-frame positive x-axis:

```text
dvx = delta_v_nd * cos(theta)
dvy = delta_v_nd * sin(theta)
```

Private data should not be copied into this repository. Its `.gitignore` excludes all paths listed above.
