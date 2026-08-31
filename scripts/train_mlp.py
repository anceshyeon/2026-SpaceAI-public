"""Train the MLP final-region classifiers reported in the conference paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLPBaseline(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: list[int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def split_by_k(k_index: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    k_index: 값이 존재하는(0이 아닌) 유효한 k 번호들만 추출된 것
    k_index 기준으로 train/val/test를 나누는 함수
    """
    rng = np.random.default_rng(seed)
    unique_k = np.unique(k_index)
    shuffled = unique_k.copy()
    rng.shuffle(shuffled)

    n_test = max(1, round(0.2 * len(shuffled)))
    n_val = max(1, round(0.2 * (len(shuffled) - n_test)))

    test_k = shuffled[:n_test]
    val_k = shuffled[n_test : n_test + n_val]
    train_k = shuffled[n_test + n_val :]

    train_mask = np.isin(k_index, train_k)
    val_mask = np.isin(k_index, val_k)
    test_mask = np.isin(k_index, test_k)
    return train_mask, val_mask, test_mask


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def parse_hidden_dims(model_size: str, hidden_dims: str | None) -> list[int]:
    presets = {
        "baseline": [128, 128, 64],
        "medium": [256, 256, 128],
        "medium_deep": [256, 256, 128, 64],
        "wide": [512, 256, 128],
        "large": [1024, 1024, 512, 256],
    }
    if hidden_dims:
        return [int(dim.strip()) for dim in hidden_dims.split(",") if dim.strip()]
    return presets[model_size]


def make_loss(
    y_train: np.ndarray,
    n_classes: int,
    loss_weight: str,
    device: torch.device,
) -> nn.Module:
    if loss_weight == "none":
        return nn.CrossEntropyLoss()

    class_counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    class_weights = len(y_train) / (n_classes * class_counts)
    if loss_weight == "sqrt":
        class_weights = np.sqrt(class_weights)

    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    return nn.CrossEntropyLoss(weight=class_weights_tensor)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            targets.append(yb.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("ml_data/baseline_dataset.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml_runs/mlp_baseline"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=7373)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--model-size",
        choices=["baseline", "medium", "medium_deep", "wide", "large"],
        default="baseline",
    )
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default=None,
        help="Comma-separated hidden dimensions. Overrides --model-size, e.g. 256,256,128,64.",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--loss-weight", choices=["none", "inverse", "sqrt"], default="inverse")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.dataset, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    k_index = data["k_index"].astype(np.int64)
    class_labels = data["class_labels"].astype(np.int64)
    feature_names = data["feature_names"].astype(str).tolist()

    train_mask, val_mask, test_mask = split_by_k(k_index, args.seed)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_mask]).astype(np.float32)
    X_val = scaler.transform(X[val_mask]).astype(np.float32)
    X_test = scaler.transform(X[test_mask]).astype(np.float32)

    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    train_loader = make_loader(X_train, y_train, args.batch_size, shuffle=True)
    val_loader = make_loader(X_val, y_val, args.batch_size, shuffle=False)
    test_loader = make_loader(X_test, y_test, args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_dims = parse_hidden_dims(args.model_size, args.hidden_dims)
    model = MLPBaseline(
        input_dim=X.shape[1],
        n_classes=len(class_labels),
        hidden_dims=hidden_dims,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = make_loss(y_train, len(class_labels), args.loss_weight, device)

    print(f"device={device}")
    print(f"input_dim={X.shape[1]} hidden_dims={hidden_dims} n_classes={len(class_labels)}")
    print(f"loss_weight={args.loss_weight} dropout={args.dropout} weight_decay={args.weight_decay}")

    best_val_acc = -np.inf
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total_count += len(xb)

        val_true, val_pred = evaluate(model, val_loader, device)
        val_acc = accuracy_score(val_true, val_pred)
        train_loss = total_loss / total_count
        history.append({"epoch": epoch, "train_loss": train_loss, "val_accuracy": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:03d} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    test_true, test_pred = evaluate(model, test_loader, device)
    test_accuracy = accuracy_score(test_true, test_pred)
    test_balanced_accuracy = balanced_accuracy_score(test_true, test_pred)

    report = classification_report(
        test_true,
        test_pred,
        labels=np.arange(len(class_labels)),
        target_names=[str(label) for label in class_labels],
        zero_division=0,
        output_dict=True,
    )

    metrics = {
        "test_accuracy": test_accuracy,
        "test_balanced_accuracy": test_balanced_accuracy,
        "best_val_accuracy": best_val_acc,
        "class_labels": class_labels.tolist(),
        "feature_names": feature_names,
        "dataset": str(args.dataset),
        "model_size": args.model_size,
        "hidden_dims": hidden_dims,
        "dropout": args.dropout,
        "loss_weight": args.loss_weight,
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_k": sorted(np.unique(k_index[train_mask]).astype(int).tolist()),
        "val_k": sorted(np.unique(k_index[val_mask]).astype(int).tolist()),
        "test_k": sorted(np.unique(k_index[test_mask]).astype(int).tolist()),
        "classification_report": report,
        "history": history,
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_labels": class_labels,
            "feature_names": feature_names,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "input_dim": X.shape[1],
            "hidden_dims": hidden_dims,
            "dropout": args.dropout,
            "model": f"{X.shape[1]}-{'-'.join(map(str, hidden_dims))}-{len(class_labels)} ReLU MLP",
        },
        args.output_dir / "model.pt",
    )

    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"test_accuracy={test_accuracy:.4f}")
    print(f"test_balanced_accuracy={test_balanced_accuracy:.4f}")
    print(f"Wrote {args.output_dir / 'model.pt'}")
    print(f"Wrote {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
