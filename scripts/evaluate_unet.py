"""Evaluate a trained conference U-Net checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_unet import load_model, metrics_for_maps, save_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    checkpoint = torch.load(args.run_dir / "model.pt", map_location="cpu", weights_only=False)
    metrics_path = args.run_dir / "metrics.json"
    stored_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    data = np.load(args.dataset, allow_pickle=True)
    images = data["X_images"].astype(np.float32)
    y_maps = data["y_maps"].astype(np.int64)
    raw_maps = data["raw_y_maps"].astype(np.int64)
    k_values = data["k_values"].astype(np.int64)
    class_labels = data["class_labels"].astype(np.int64)

    selected_k = np.asarray(stored_metrics[f"{args.split}_k"], dtype=np.int64)
    mask = np.isin(k_values, selected_k)
    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
    scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32).reshape(1, -1, 1, 1)
    images = ((images - mean) / scale).astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(images[mask]).float(), torch.from_numpy(y_maps[mask]).long()),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device)
    model.eval()
    true_maps = []
    pred_maps = []
    with torch.no_grad():
        for batch_images, batch_labels in loader:
            pred_maps.append(model(batch_images.to(device)).argmax(dim=1).cpu().numpy())
            true_maps.append(batch_labels.numpy())
    true_maps = np.concatenate(true_maps)
    pred_maps = np.concatenate(pred_maps)
    result = metrics_for_maps(true_maps, pred_maps, class_labels)
    print(f"accuracy={result['accuracy']:.4f}")
    print(f"balanced_accuracy={result['balanced_accuracy']:.4f}")
    if args.save_predictions:
        save_predictions(
            args.run_dir,
            args.split,
            k_values[mask],
            raw_maps[mask],
            class_labels[pred_maps],
            class_labels,
        )


if __name__ == "__main__":
    main()
