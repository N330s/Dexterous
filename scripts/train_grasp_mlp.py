from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.grasp_crops import load_feature_cache  # noqa: E402
from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


def metrics_from_scores(targets: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    binary_targets = (targets > 0).astype(np.float32)
    top1 = scores.argmax(axis=1)
    top2 = np.argsort(-scores, axis=1)[:, :2]
    top1_hits = [binary_targets[row, top1[row]] > 0 for row in range(len(targets))]
    top2_hits = [binary_targets[row, top2[row]].max() > 0 for row in range(len(targets))]
    binary_predictions = np.zeros_like(targets)
    binary_predictions[np.arange(len(targets)), top1] = 1.0

    aps = []
    for class_col in range(targets.shape[1]):
        if binary_targets[:, class_col].sum() > 0:
            aps.append(average_precision_score(binary_targets[:, class_col], scores[:, class_col]))

    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    bce = -(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped)).mean()
    return {
        "top1_accuracy": float(np.mean(top1_hits)),
        "top2_accuracy": float(np.mean(top2_hits)),
        "macro_f1_top1": float(f1_score(binary_targets, binary_predictions, average="macro", zero_division=0)),
        "mean_average_precision": float(np.mean(aps)) if aps else 0.0,
        "binary_cross_entropy": float(bce),
    }


def evaluate(model: nn.Module, features: torch.Tensor, targets: np.ndarray, device: str) -> tuple[float, dict[str, float]]:
    model.eval()
    with torch.inference_mode():
        logits = model(features.to(device)).cpu()
        scores = torch.sigmoid(logits).numpy()
        loss = nn.BCEWithLogitsLoss()(logits, torch.tensor(targets, dtype=torch.float32)).item()
    metrics = metrics_from_scores(targets, scores)
    metrics["loss"] = float(loss)
    return loss, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an MLP grasp head on cached visual features.")
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/features/dinov2_small_bop_ycbv_taxonomy9"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_taxonomy9"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_features, train_targets, _ = load_feature_cache(args.feature_dir / "train.npz")
    val_features, val_targets, _ = load_feature_cache(args.feature_dir / "val.npz")

    model = GraspMLP(train_features.shape[1], len(COARSE_CLASSES), args.hidden_dim, args.dropout).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    train_tensor = torch.tensor(train_features, dtype=torch.float32)
    target_tensor = torch.tensor(train_targets, dtype=torch.float32)
    loader = DataLoader(TensorDataset(train_tensor, target_tensor), batch_size=args.batch_size, shuffle=True)
    val_tensor = torch.tensor(val_features, dtype=torch.float32)

    best_score = -float("inf")
    best_metrics = None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for features, targets in loader:
            features = features.to(args.device)
            targets = targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        val_loss, val_metrics = evaluate(model, val_tensor, val_targets, args.device)
        score = val_metrics["mean_average_precision"]
        if score > best_score:
            best_score = score
            best_metrics = val_metrics
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_dim": train_features.shape[1],
                    "classes": COARSE_CLASSES,
                    "selection_metric": "mean_average_precision",
                    "metrics": best_metrics,
                },
                args.out_dir / "best.pt",
            )
        print(f"epoch={epoch} train_loss={np.mean(epoch_losses):.4f} val_loss={val_loss:.4f} mAP={val_metrics['mean_average_precision']:.4f}")

    summary = {
        "encoder": "dinov2_vits14",
        "feature_dir": str(args.feature_dir),
        "checkpoint": str(args.out_dir / "best.pt"),
        "selection_metric": "mean_average_precision",
        "best_metrics": best_metrics,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
