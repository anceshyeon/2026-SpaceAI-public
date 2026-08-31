"""Distill an FTLE-informed U-Net into a no-FTLE U-Net."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from train_unet import (
    ShallowUNet,
    load_model,
    make_boundary_weights,
    make_class_weights,
    metrics_for_maps,
    normalize_images,
    predict,
    save_predictions,
    segmentation_loss,
    split_by_k,
)


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    student_log_probability = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probability = F.softmax(teacher_logits / temperature, dim=1)
    per_pixel = F.kl_div(student_log_probability, teacher_probability, reduction="none").sum(dim=1)
    return per_pixel.mean() * temperature**2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dataset", type=Path, default=Path("ml_data/compact13_no_FTLE.npz"))
    parser.add_argument("--teacher-dataset", type=Path, default=Path("ml_data/compact_cnn_dataset.npz"))
    parser.add_argument("--teacher-run-dir", type=Path, required=True)
    parser.add_argument("--student-init-run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("ml_runs/unet_distilled"))
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--conv-blocks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--loss-weight", choices=["none", "inverse", "sqrt"], default="sqrt")
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--kd-weight", type=float, default=0.5)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument("--boundary-weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    if not 0.0 <= args.kd_weight <= 1.0:
        raise ValueError("--kd-weight must be between 0 and 1")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    student_data = np.load(args.student_dataset, allow_pickle=True)
    teacher_data = np.load(args.teacher_dataset, allow_pickle=True)
    student_images = student_data["X_images"].astype(np.float32)
    teacher_images = teacher_data["X_images"].astype(np.float32)
    y_maps = student_data["y_maps"].astype(np.int64)
    raw_maps = student_data["raw_y_maps"].astype(np.int64)
    k_values = student_data["k_values"].astype(np.int64)
    class_labels = student_data["class_labels"].astype(np.int64)

    for key in ("y_maps", "k_values", "class_labels"):
        if not np.array_equal(student_data[key], teacher_data[key]):
            raise ValueError(f"Student and teacher datasets have different {key}")

    train_mask, val_mask, test_mask = split_by_k(k_values, args.seed)
    student_images, student_mean, student_scale = normalize_images(student_images, train_mask)
    pixel_weights = make_boundary_weights(y_maps, args.boundary_radius, args.boundary_weight)

    teacher_checkpoint = torch.load(args.teacher_run_dir / "model.pt", map_location="cpu", weights_only=False)
    teacher_mean = np.asarray(teacher_checkpoint["scaler_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
    teacher_scale = np.asarray(teacher_checkpoint["scaler_scale"], dtype=np.float32).reshape(1, -1, 1, 1)
    teacher_images = ((teacher_images - teacher_mean) / teacher_scale).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(student_images[train_mask]).float(),
            torch.from_numpy(teacher_images[train_mask]).float(),
            torch.from_numpy(y_maps[train_mask]).long(),
            torch.from_numpy(pixel_weights[train_mask]).float(),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    def evaluation_loader(mask: np.ndarray) -> DataLoader:
        return DataLoader(
            TensorDataset(
                torch.from_numpy(student_images[mask]).float(),
                torch.from_numpy(y_maps[mask]).long(),
                torch.from_numpy(pixel_weights[mask]).float(),
            ),
            batch_size=args.batch_size,
            shuffle=False,
        )

    val_loader = evaluation_loader(val_mask)
    test_loader = evaluation_loader(test_mask)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_model(teacher_checkpoint, device)
    teacher.eval()
    student = ShallowUNet(student_images.shape[1], len(class_labels), args.width, args.conv_blocks).to(device)
    if args.student_init_run_dir is not None:
        initial = torch.load(args.student_init_run_dir / "model.pt", map_location="cpu", weights_only=False)
        student.load_state_dict(initial["model_state_dict"])

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    class_weights = make_class_weights(y_maps[train_mask], len(class_labels), args.loss_weight, device)
    history = []
    best_accuracy = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        student.train()
        total_loss = 0.0
        total_maps = 0
        for student_x, teacher_x, labels, weights in train_loader:
            student_x = student_x.to(device)
            teacher_x = teacher_x.to(device)
            labels = labels.to(device)
            weights = weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            student_logits = student(student_x)
            with torch.no_grad():
                teacher_logits = teacher(teacher_x)
            hard_loss = segmentation_loss(
                student_logits, labels, weights, class_weights, args.focal_gamma
            )
            soft_loss = kd_loss(student_logits, teacher_logits, args.temperature)
            loss = (1.0 - args.kd_weight) * hard_loss + args.kd_weight * soft_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(student_x)
            total_maps += len(student_x)

        val_true, val_pred = predict(student, val_loader, device)
        val_accuracy = metrics_for_maps(val_true, val_pred, class_labels)["accuracy"]
        history.append(
            {"epoch": epoch, "train_loss": total_loss / total_maps, "val_accuracy": val_accuracy, "lr": optimizer.param_groups[0]["lr"]}
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {name: value.detach().cpu().clone() for name, value in student.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} loss={total_loss / total_maps:.4f} val_accuracy={val_accuracy:.4f}")
        scheduler.step()

    if best_state is not None:
        student.load_state_dict(best_state)
    val_true, val_pred = predict(student, val_loader, device)
    test_true, test_pred = predict(student, test_loader, device)
    val_metrics = metrics_for_maps(val_true, val_pred, class_labels)
    test_metrics = metrics_for_maps(test_true, test_pred, class_labels)

    metrics = {
        "model": "ShallowUNet distilled student",
        "student_dataset": str(args.student_dataset),
        "teacher_dataset": str(args.teacher_dataset),
        "teacher_run_dir": str(args.teacher_run_dir),
        "student_init_run_dir": None if args.student_init_run_dir is None else str(args.student_init_run_dir),
        "class_labels": class_labels.tolist(),
        "temperature": args.temperature,
        "kd_weight": args.kd_weight,
        "epochs": args.epochs,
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
        "model_state_dict": student.state_dict(),
        "class_labels": class_labels,
        "feature_names": student_data["feature_names"].astype(str).tolist(),
        "scaler_mean": student_mean,
        "scaler_scale": student_scale,
        "input_channels": student_images.shape[1],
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
