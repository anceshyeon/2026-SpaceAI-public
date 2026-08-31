"""Build the MLP and compact U-Net datasets used in the conference work."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


MU = 0.012150585609624
EARTH_MOON_DISTANCE_M = 384400000.0
SIDEREAL_PERIOD_S = 27.321661 * 86400.0
VELOCITY_UNIT_MPS = EARTH_MOON_DISTANCE_M * 2.0 * np.pi / SIDEREAL_PERIOD_S
ANGLES = np.arange(0, 361, 5, dtype=np.float64)
DELTA_V = np.arange(0, 501, 5, dtype=np.float64)
ANGLE_GRID, DELTA_V_GRID = np.meshgrid(ANGLES, DELTA_V, indexing="ij")

BASELINE_NAMES = np.array(["x", "y", "vx", "vy", "sin_angle", "cos_angle", "delta_v_mps"])
PHYSICAL_NAMES = np.array(
    [
        "x", "y", "vx", "vy", "x_moon", "y_moon", "r_moon", "speed",
        "radial_velocity", "tangential_velocity", "sin_angle", "cos_angle",
        "delta_v_nd", "dvx", "dvy", "vx_after", "vy_after", "speed_after",
    ]
)
COMPACT_NAMES = np.array(
    [
        "x", "y", "vx", "vy", "sin_angle", "cos_angle", "r_moon",
        "phase_sin", "phase_cos", "delta_v_nd", "vx_after", "vy_after", "jacobi_after",
    ]
)


def load_inputs(data_mat: Path, dro_csv: Path) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    labels = np.asarray(loadmat(data_mat)["data"])
    if labels.shape != (73, 101, 196):
        raise ValueError(f"Expected label shape (73, 101, 196), got {labels.shape}")
    dro = pd.read_csv(dro_csv).set_index("k")
    missing = {"x", "y", "vx", "vy"}.difference(dro.columns)
    if missing:
        raise ValueError(f"Missing DRO columns: {sorted(missing)}")
    k_values = np.flatnonzero(np.any(labels != 0, axis=(0, 1))) + 1
    return labels, dro, k_values


def physical_features(state: pd.Series) -> np.ndarray:
    shape = ANGLE_GRID.shape
    x = np.full(shape, float(state["x"]))
    y = np.full(shape, float(state["y"]))
    vx = np.full(shape, float(state["vx"]))
    vy = np.full(shape, float(state["vy"]))
    angle_rad = np.deg2rad(ANGLE_GRID)
    sin_angle = np.sin(angle_rad)
    cos_angle = np.cos(angle_rad)
    delta_v_nd = DELTA_V_GRID / VELOCITY_UNIT_MPS
    dvx = delta_v_nd * cos_angle
    dvy = delta_v_nd * sin_angle
    x_moon = x - (1.0 - MU)
    y_moon = y
    r_moon = np.hypot(x_moon, y_moon)
    speed = np.hypot(vx, vy)
    radial_velocity = (x_moon * vx + y_moon * vy) / r_moon
    tangential_velocity = (x_moon * vy - y_moon * vx) / r_moon
    vx_after = vx + dvx
    vy_after = vy + dvy
    speed_after = np.hypot(vx_after, vy_after)
    return np.stack(
        [
            x, y, vx, vy, x_moon, y_moon, r_moon, speed, radial_velocity,
            tangential_velocity, sin_angle, cos_angle, delta_v_nd, dvx, dvy,
            vx_after, vy_after, speed_after,
        ]
    ).astype(np.float32)


def jacobi_after(features: np.ndarray) -> np.ndarray:
    x, y = features[0], features[1]
    vx_after, vy_after = features[15], features[16]
    r_earth = np.hypot(x + MU, y)
    r_moon = np.hypot(x - (1.0 - MU), y)
    omega = 0.5 * (x**2 + y**2) + (1.0 - MU) / r_earth + MU / r_moon
    return (2.0 * omega - vx_after**2 - vy_after**2).astype(np.float32)


def encode_maps(raw_maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    class_labels = np.array(sorted(np.unique(raw_maps[raw_maps != 0])), dtype=np.int64)
    encoded = np.full(raw_maps.shape, -1, dtype=np.int64)
    for index, label in enumerate(class_labels):
        encoded[raw_maps == label] = index
    return encoded, class_labels


def load_ftle(path: Path) -> np.ndarray:
    ftle = np.asarray(loadmat(path)["FT"], dtype=np.float32)
    if ftle.shape == (101, 73, 196):
        ftle = np.transpose(ftle, (1, 0, 2))
    if ftle.shape != (73, 101, 196):
        raise ValueError(f"Expected FTLE shape (73, 101, 196) or (101, 73, 196), got {ftle.shape}")
    if not np.isfinite(ftle).all():
        raise ValueError("FT.mat contains non-finite values")
    return ftle


def percentile_rank(values: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1)
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty(flat.size, dtype=np.float32)
    ranks[order] = np.arange(flat.size, dtype=np.float32) / (flat.size - 1)
    return ranks.reshape(values.shape)


def save_mlp_datasets(labels: np.ndarray, dro: pd.DataFrame, k_values: np.ndarray, output: Path) -> None:
    for feature_set in ("baseline", "physical"):
        feature_blocks = []
        label_blocks = []
        k_blocks = []
        names = BASELINE_NAMES if feature_set == "baseline" else PHYSICAL_NAMES
        for k in k_values:
            features = physical_features(dro.loc[k])
            if feature_set == "baseline":
                selected = np.stack(
                    [features[0], features[1], features[2], features[3], features[10], features[11], DELTA_V_GRID]
                )
            else:
                selected = features
            raw = labels[:, :, k - 1].astype(np.int64)
            valid = raw != 0
            feature_blocks.append(np.moveaxis(selected, 0, -1)[valid])
            label_blocks.append(raw[valid])
            k_blocks.append(np.full(np.count_nonzero(valid), k))
        X = np.vstack(feature_blocks).astype(np.float32)
        raw_y = np.concatenate(label_blocks).astype(np.int64)
        k_index = np.concatenate(k_blocks).astype(np.int64)
        class_labels = np.array(sorted(np.unique(raw_y)), dtype=np.int64)
        lookup = {label: index for index, label in enumerate(class_labels)}
        y = np.array([lookup[label] for label in raw_y], dtype=np.int64)
        np.savez_compressed(
            output / f"{feature_set}_dataset.npz",
            X=X,
            y=y,
            raw_y=raw_y,
            k_index=k_index,
            class_labels=class_labels,
            feature_names=names,
            populated_k=k_values.astype(np.int64),
            feature_set=np.array(feature_set),
            mu=np.array(MU),
            velocity_unit_mps=np.array(VELOCITY_UNIT_MPS),
        )


def save_unet_datasets(
    labels: np.ndarray, dro: pd.DataFrame, k_values: np.ndarray, ftle_path: Path, output: Path
) -> None:
    ftle_cube = load_ftle(ftle_path)
    images_no_ftle = []
    images_ftle = []
    raw_maps = np.stack([labels[:, :, k - 1] for k in k_values]).astype(np.int64)
    y_maps, class_labels = encode_maps(raw_maps)
    for k in k_values:
        features = physical_features(dro.loc[k])
        phase = ((int(k) - 1) % 195) / 195.0
        phase_sin = np.full(ANGLE_GRID.shape, np.sin(2.0 * np.pi * phase), dtype=np.float32)
        phase_cos = np.full(ANGLE_GRID.shape, np.cos(2.0 * np.pi * phase), dtype=np.float32)
        compact = np.stack(
            [
                features[0], features[1], features[2], features[3], features[10], features[11],
                features[6], phase_sin, phase_cos, features[12], features[15], features[16],
                jacobi_after(features),
            ]
        ).astype(np.float32)
        ftle = ftle_cube[:, :, k - 1]
        ftle_channels = np.stack([ftle, np.log1p(np.maximum(ftle, 0.0)), percentile_rank(ftle)])
        images_no_ftle.append(compact)
        images_ftle.append(np.concatenate([compact, ftle_channels]).astype(np.float32))

    common = {
        "y_maps": y_maps,
        "raw_y_maps": raw_maps,
        "valid_maps": raw_maps != 0,
        "k_values": k_values.astype(np.int64),
        "class_labels": class_labels,
        "angle_deg": ANGLES,
        "delta_v_mps": DELTA_V,
        "mu": np.array(MU),
        "velocity_unit_mps": np.array(VELOCITY_UNIT_MPS),
    }
    np.savez_compressed(
        output / "compact13_no_FTLE.npz",
        X_images=np.stack(images_no_ftle),
        feature_names=COMPACT_NAMES,
        feature_set=np.array("compact13_no_FTLE"),
        **common,
    )
    np.savez_compressed(
        output / "compact_cnn_dataset.npz",
        X_images=np.stack(images_ftle),
        feature_names=np.concatenate([COMPACT_NAMES, ["ftle", "log1p_ftle", "ftle_rank"]]),
        feature_set=np.array("compact16_FTLE"),
        **common,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-mat", type=Path, default=Path("data.mat"))
    parser.add_argument("--ftle-mat", type=Path, default=Path("FT.mat"))
    parser.add_argument(
        "--dro-csv", type=Path, default=Path("dro_trajectory_output/DRO_spatial_locations_k_1_to_196.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("ml_data"))
    parser.add_argument("--only", choices=["all", "mlp", "unet"], default="all")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels, dro, k_values = load_inputs(args.data_mat, args.dro_csv)
    if args.only in ("all", "mlp"):
        save_mlp_datasets(labels, dro, k_values, args.output_dir)
    if args.only in ("all", "unet"):
        save_unet_datasets(labels, dro, k_values, args.ftle_mat, args.output_dir)
    print(f"Wrote conference datasets to {args.output_dir}")


if __name__ == "__main__":
    main()
