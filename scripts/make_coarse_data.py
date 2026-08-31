"""Create the coarse label datasets used in the presentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def remap(raw_maps: np.ndarray, keep_moon_impact: bool) -> np.ndarray:
    coarse = np.zeros_like(raw_maps, dtype=np.int64)
    coarse[np.isin(raw_maps, [11, 12, 13, 14, 15, 19])] = 10
    coarse[np.isin(raw_maps, [21, 22, 23, 29])] = 20
    coarse[np.isin(raw_maps, [31, 32, 33, 34])] = 30
    if keep_moon_impact:
        coarse[raw_maps == 19] = 19
    unknown = sorted(set(np.unique(raw_maps)).difference({0, 11, 12, 13, 14, 15, 19, 21, 22, 23, 29, 31, 32, 33, 34}))
    if unknown:
        raise ValueError(f"Unmapped labels: {unknown}")
    return coarse


def create(source: Path, output: Path, keep_moon_impact: bool) -> None:
    data = np.load(source, allow_pickle=True)
    raw_maps = remap(data["raw_y_maps"].astype(np.int64), keep_moon_impact)
    class_labels = np.array(sorted(np.unique(raw_maps[raw_maps != 0])), dtype=np.int64)
    y_maps = np.full(raw_maps.shape, -1, dtype=np.int64)
    for index, label in enumerate(class_labels):
        y_maps[raw_maps == label] = index
    fields = {key: data[key] for key in data.files if key not in {"raw_y_maps", "y_maps", "class_labels", "feature_set"}}
    np.savez_compressed(
        output,
        **fields,
        raw_y_maps=raw_maps,
        y_maps=y_maps,
        class_labels=class_labels,
        feature_set=np.array("coarse19" if keep_moon_impact else "coarse"),
    )
    print(f"Wrote {output}: labels={class_labels.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("ml_data"))
    args = parser.parse_args()
    create(
        args.data_dir / "compact13_no_FTLE.npz",
        args.data_dir / "coarse_compact13_no_FTLE.npz",
        False,
    )
    create(
        args.data_dir / "compact_cnn_dataset.npz",
        args.data_dir / "coarse_compact16_FTLE.npz",
        False,
    )
    create(
        args.data_dir / "compact13_no_FTLE.npz",
        args.data_dir / "coarse19_compact13_no_FTLE.npz",
        True,
    )


if __name__ == "__main__":
    main()
