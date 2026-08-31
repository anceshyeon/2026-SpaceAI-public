"""Train the compact shallow U-Net used in the conference presentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import BoundaryNorm, ListedColormap
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ANGLE_DEG = np.arange(0, 361, 5)
DELTA_V_MPS = np.arange(0, 501, 5)

COLOR_TABLES = {
    (10, 20, 30): ["#1f77b4", "#d62728", "#edc924"],
    (10, 19, 20, 30): ["#1f77b4", "#9e9e9e", "#d62728", "#edc924"],
    (11, 12, 13, 14, 15, 19, 22, 23, 31, 32, 33, 34): [
        "#d1e6ff", "#85b8f0", "#54a6ed", "#2990e8", "#005cc7", "#9e9e9e",
        "#f28484", "#e01f24", "#fff79e", "#ffe045", "#efcc00", "#d1b300",
    ],
}


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, layers: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for index in range(layers):
            blocks.extend(
                [
                    nn.Conv2d(in_channels if index == 0 else out_channels, out_channels, 3, padding=1, bias=False),
                    nn.GroupNorm(8, out_channels),
                    nn.ReLU(),
                ]
            )
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShallowUNet(nn.Module):
    """Two-level U-Net used for the 73 x 101 region maps."""

    def __init__(self, in_channels: int, n_classes: int, width: int = 96, conv_blocks: int = 3) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, width, conv_blocks)
        self.enc2 = ConvBlock(width, 2 * width, conv_blocks)
        self.bottleneck = ConvBlock(2 * width, 4 * width, conv_blocks)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2)
        self.dec2 = ConvBlock(4 * width, 2 * width, conv_blocks)
        self.up1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.dec1 = ConvBlock(2 * width, width, conv_blocks)
        self.head = nn.Conv2d(width, n_classes, 1)

    @staticmethod
    def _resize(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == reference.shape[-2:]:
            return x
        return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        bottleneck = self.bottleneck(self.pool(enc2))
        dec2 = self.dec2(torch.cat([self._resize(self.up2(bottleneck), enc2), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self._resize(self.up1(dec2), enc1), enc1], dim=1))
        return self.head(dec1)


def split_by_k(k_values: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shuffled = k_values.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    n_test = max(1, round(0.2 * len(shuffled)))
    n_val = max(1, round(0.2 * (len(shuffled) - n_test)))
    test_k = shuffled[:n_test]
    val_k = shuffled[n_test : n_test + n_val]
    train_k = shuffled[n_test + n_val :]
    return np.isin(k_values, train_k), np.isin(k_values, val_k), np.isin(k_values, test_k)


def normalize_images(
    images: np.ndarray, train_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = images[train_mask].mean(axis=(0, 2, 3), keepdims=True)
    scale = images[train_mask].std(axis=(0, 2, 3), keepdims=True)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return ((images - mean) / scale).astype(np.float32), mean.reshape(-1), scale.reshape(-1)


def make_boundary_weights(y_maps: np.ndarray, radius: int, weight: float) -> np.ndarray:
    weights = np.ones(y_maps.shape, dtype=np.float32)
    if radius <= 0 or weight == 1.0:
        return weights
    labels = torch.from_numpy(y_maps).long().unsqueeze(1)
    boundary = torch.zeros_like(labels, dtype=torch.bool)
    boundary[:, :, :-1] |= labels[:, :, :-1] != labels[:, :, 1:]
    boundary[:, :, 1:] |= labels[:, :, 1:] != labels[:, :, :-1]
    boundary[:, :, :, :-1] |= labels[:, :, :, :-1] != labels[:, :, :, 1:]
    boundary[:, :, :, 1:] |= labels[:, :, :, 1:] != labels[:, :, :, :-1]
    boundary &= labels >= 0
    size = 2 * radius + 1
    dilated = F.max_pool2d(boundary.float(), size, stride=1, padding=radius)
    weights[dilated.squeeze(1).numpy() > 0] = weight
    return weights


def make_class_weights(
    y_train: np.ndarray, n_classes: int, mode: str, device: torch.device
) -> torch.Tensor | None:
    if mode == "none":
        return None
    labels = torch.from_numpy(y_train.reshape(-1)).long()
    labels = labels[labels >= 0]
    counts = torch.bincount(labels, minlength=n_classes).float()
    observed = counts > 0
    weights = torch.zeros(n_classes)
    weights[observed] = len(labels) / (observed.sum() * counts[observed])
    if mode == "sqrt":
        weights = torch.sqrt(weights)
    return weights.to(device)


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pixel_weight: torch.Tensor,
    class_weight: torch.Tensor | None,
    focal_gamma: float,
) -> torch.Tensor:
    valid = target >= 0
    loss = F.cross_entropy(logits, target, weight=class_weight, ignore_index=-1, reduction="none")
    if focal_gamma > 0:
        loss = (1.0 - torch.exp(-loss)) ** focal_gamma * loss
    effective_weight = pixel_weight * valid
    return (loss * effective_weight).sum() / effective_weight.sum().clamp_min(1e-8)


def make_loader(
    images: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.from_numpy(images[mask]).float(),
            torch.from_numpy(labels[mask]).long(),
            torch.from_numpy(weights[mask]).float(),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    true_maps: list[np.ndarray] = []
    pred_maps: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels, _ in loader:
            pred_maps.append(model(images.to(device)).argmax(dim=1).cpu().numpy())
            true_maps.append(labels.numpy())
    return np.concatenate(true_maps), np.concatenate(pred_maps)


def metrics_for_maps(
    true_maps: np.ndarray, pred_maps: np.ndarray, class_labels: np.ndarray
) -> dict:
    valid = true_maps.reshape(-1) >= 0
    true = true_maps.reshape(-1)[valid]
    pred = pred_maps.reshape(-1)[valid]
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "classification_report": classification_report(
            true,
            pred,
            labels=np.arange(len(class_labels)),
            target_names=[str(label) for label in class_labels],
            zero_division=0,
            output_dict=True,
        ),
    }


def plot_comparison(
    true_map: np.ndarray, pred_map: np.ndarray, class_labels: np.ndarray, k: int, output: Path
) -> None:
    labels = tuple(class_labels.astype(int))
    colors = COLOR_TABLES.get(labels, [plt.get_cmap("tab20")(i) for i in range(len(labels))])
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, len(labels) + 0.5), cmap.N)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    panels = [
        ("Ground truth", true_map, cmap, norm),
        ("Prediction", pred_map, cmap, norm),
        ("Correct", (true_map == pred_map).astype(int), ListedColormap(["#d62728", "#2ca02c"]), None),
    ]
    for axis, (title, image, panel_cmap, panel_norm) in zip(axes, panels):
        shown = axis.imshow(image.T, origin="lower", extent=[0, 360, 0, 500], aspect="auto", cmap=panel_cmap, norm=panel_norm)
        axis.set(title=f"{title}, k={k}", xlabel="angle (deg)", ylabel="delta-v (m/s)")
        ticks = [0, 1] if title == "Correct" else np.arange(len(labels))
        colorbar = fig.colorbar(shown, ax=axis, ticks=ticks)
        colorbar.ax.set_yticklabels(["Wrong", "Correct"] if title == "Correct" else labels)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def save_predictions(
    output_dir: Path,
    split_name: str,
    k_values: np.ndarray,
    true_raw: np.ndarray,
    pred_raw: np.ndarray,
    class_labels: np.ndarray,
) -> None:
    figure_dir = output_dir / f"{split_name}_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, k in enumerate(k_values.astype(int)):
        accuracy = float(np.mean(true_raw[index] == pred_raw[index]))
        rows.append({"k": k, "accuracy": accuracy})
        plot_comparison(true_raw[index], pred_raw[index], class_labels, k, figure_dir / f"comparison_k{k:03d}.png")
    import pandas as pd

    pd.DataFrame(rows).to_csv(output_dir / f"{split_name}_accuracy_by_k.csv", index=False)
    np.savez_compressed(
        output_dir / f"{split_name}_prediction_maps.npz",
        k_values=k_values,
        true_maps=true_raw,
        predicted_maps=pred_raw,
    )


def load_model(checkpoint: dict, device: torch.device) -> ShallowUNet:
    model = ShallowUNet(
        int(checkpoint["input_channels"]),
        len(checkpoint["class_labels"]),
        int(checkpoint["width"]),
        int(checkpoint["conv_blocks"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("ml_data/compact13_no_FTLE.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml_runs/unet_no_ftle"))
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--conv-blocks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--loss-weight", choices=["none", "inverse", "sqrt"], default="sqrt")
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument("--boundary-weight", type=float, default=3.0)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.dataset, allow_pickle=True)
    images = data["X_images"].astype(np.float32)
    y_maps = data["y_maps"].astype(np.int64)
    raw_maps = data["raw_y_maps"].astype(np.int64)
    k_values = data["k_values"].astype(np.int64)
    class_labels = data["class_labels"].astype(np.int64)
    feature_names = data["feature_names"].astype(str).tolist()

    train_mask, val_mask, test_mask = split_by_k(k_values, args.seed)
    images, mean, scale = normalize_images(images, train_mask)
    pixel_weights = make_boundary_weights(y_maps, args.boundary_radius, args.boundary_weight)
    train_loader = make_loader(images, y_maps, pixel_weights, train_mask, args.batch_size, True)
    val_loader = make_loader(images, y_maps, pixel_weights, val_mask, args.batch_size, False)
    test_loader = make_loader(images, y_maps, pixel_weights, test_mask, args.batch_size, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ShallowUNet(images.shape[1], len(class_labels), args.width, args.conv_blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    class_weights = make_class_weights(y_maps[train_mask], len(class_labels), args.loss_weight, device)

    history = []
    best_accuracy = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_maps = 0
        for batch_images, batch_labels, batch_weights in train_loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            batch_weights = batch_weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(
                model(batch_images), batch_labels, batch_weights, class_weights, args.focal_gamma
            )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_images)
            total_maps += len(batch_images)
        val_true, val_pred = predict(model, val_loader, device)
        val_accuracy = metrics_for_maps(val_true, val_pred, class_labels)["accuracy"]
        history.append(
            {"epoch": epoch, "train_loss": total_loss / total_maps, "val_accuracy": val_accuracy, "lr": optimizer.param_groups[0]["lr"]}
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} loss={total_loss / total_maps:.4f} val_accuracy={val_accuracy:.4f}")
        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    val_true, val_pred = predict(model, val_loader, device)
    test_true, test_pred = predict(model, test_loader, device)
    val_metrics = metrics_for_maps(val_true, val_pred, class_labels)
    test_metrics = metrics_for_maps(test_true, test_pred, class_labels)

    metrics = {
        "model": "ShallowUNet",
        "dataset": str(args.dataset),
        "feature_names": feature_names,
        "class_labels": class_labels.tolist(),
        "width": args.width,
        "conv_blocks": args.conv_blocks,
        "loss_weight": args.loss_weight,
        "focal_gamma": args.focal_gamma,
        "boundary_radius": args.boundary_radius,
        "boundary_weight": args.boundary_weight,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "train_k": k_values[train_mask].tolist(),
        "val_k": k_values[val_mask].tolist(),
        "test_k": k_values[test_mask].tolist(),
        "val_accuracy": val_metrics["accuracy"],
        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "classification_report": test_metrics["classification_report"],
        "history": history,
    }
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_labels": class_labels,
        "feature_names": feature_names,
        "scaler_mean": mean,
        "scaler_scale": scale,
        "input_channels": images.shape[1],
        "width": args.width,
        "conv_blocks": args.conv_blocks,
    }
    torch.save(checkpoint, args.output_dir / "model.pt")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    if args.save_predictions:
        save_predictions(
            args.output_dir, "test", k_values[test_mask], raw_maps[test_mask], class_labels[test_pred], class_labels
        )
    print(f"test_accuracy={test_metrics['accuracy']:.4f}")
    print(f"test_balanced_accuracy={test_metrics['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
