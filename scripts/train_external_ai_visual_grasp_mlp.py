from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


def read_labels(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [name for name in ["crop_path", *COARSE_CLASSES] if name not in frame.columns]
    if missing:
        raise ValueError(f"Label CSV is missing required columns: {missing}")
    existing = frame["crop_path"].map(lambda value: Path(str(value)).exists())
    if not existing.all():
        missing_paths = frame.loc[~existing, "crop_path"].head().tolist()
        raise ValueError(f"Some crop paths do not exist: {missing_paths}")
    return frame.reset_index(drop=True)


def split_by_primary(frame: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    val_indices = []
    primary = frame["primary_grasp"] if "primary_grasp" in frame.columns else frame[COARSE_CLASSES].idxmax(axis=1)
    for _, group in frame.groupby(primary):
        indices = group.index.to_numpy()
        rng.shuffle(indices)
        if len(indices) <= 2:
            take = 1 if len(frame) > 8 else 0
        else:
            take = max(1, int(round(len(indices) * val_fraction)))
        val_indices.extend(indices[:take].tolist())
    val_mask = frame.index.isin(val_indices)
    train = frame.loc[~val_mask].reset_index(drop=True)
    val = frame.loc[val_mask].reset_index(drop=True)
    if len(train) == 0 or len(val) == 0:
        raise ValueError("Train/val split is empty. Use a larger label CSV or smaller val fraction.")
    return train, val


def dinov2_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def extract_features(frame: pd.DataFrame, model: nn.Module, batch_size: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    transform = dinov2_transform()
    targets = frame[COARSE_CLASSES].astype(float).to_numpy(dtype=np.float32)
    tensors = []
    paths = frame["crop_path"].astype(str).tolist()
    model.eval()
    features = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(paths), batch_size), desc="extract"):
            batch_paths = paths[start : start + batch_size]
            images = [transform(Image.open(path).convert("RGB")) for path in batch_paths]
            pixel_values = torch.stack(images).to(device)
            features.append(model(pixel_values).cpu().numpy())
    return np.concatenate(features, axis=0).astype(np.float32), targets


def class_pos_weight(targets: np.ndarray, cap: float) -> torch.Tensor:
    positive = targets.sum(axis=0)
    negative = targets.shape[0] - positive
    weights = np.ones_like(positive, dtype=np.float32)
    mask = positive > 0
    weights[mask] = negative[mask] / np.clip(positive[mask], 1e-6, None)
    return torch.tensor(np.clip(weights, 1.0, cap), dtype=torch.float32)


def metrics_from_scores(targets: np.ndarray, scores: np.ndarray) -> dict:
    binary_targets = (targets > 0).astype(np.float32)
    top1 = scores.argmax(axis=1)
    top2 = np.argsort(-scores, axis=1)[:, :2]
    top1_hits = [binary_targets[row, top1[row]] > 0 for row in range(len(targets))]
    top2_hits = [binary_targets[row, top2[row]].max() > 0 for row in range(len(targets))]
    binary_predictions = np.zeros_like(binary_targets)
    binary_predictions[np.arange(len(targets)), top1] = 1.0

    aps = []
    per_class = {}
    for index, name in enumerate(COARSE_CLASSES):
        support = float(binary_targets[:, index].sum())
        ap = None
        if support > 0:
            ap = float(average_precision_score(binary_targets[:, index], scores[:, index]))
            aps.append(ap)
        per_class[name] = {
            "support": support,
            "average_precision": ap,
            "mean_score": float(scores[:, index].mean()),
        }

    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return {
        "num_samples": int(len(targets)),
        "top1_accuracy": float(np.mean(top1_hits)),
        "top2_accuracy": float(np.mean(top2_hits)),
        "macro_f1_top1": float(f1_score(binary_targets, binary_predictions, average="macro", zero_division=0)),
        "mean_average_precision": float(np.mean(aps)) if aps else 0.0,
        "binary_cross_entropy": float(-(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped)).mean()),
        "per_class": per_class,
    }


def evaluate(model: nn.Module, features: np.ndarray, targets: np.ndarray, device: str) -> dict:
    model.eval()
    with torch.inference_mode():
        tensor = torch.tensor(features, dtype=torch.float32, device=device)
        scores = torch.sigmoid(model(tensor)).cpu().numpy()
    return metrics_from_scores(targets, scores)


def train_head(train_features: np.ndarray, train_targets: np.ndarray, val_features: np.ndarray, val_targets: np.ndarray, args):
    model = GraspMLP(train_features.shape[1], len(COARSE_CLASSES), args.hidden_dim, args.dropout).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = class_pos_weight(train_targets, args.pos_weight_cap).to(args.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight if args.class_weighted else None)
    loader = DataLoader(
        TensorDataset(torch.tensor(train_features, dtype=torch.float32), torch.tensor(train_targets, dtype=torch.float32)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_score = -float("inf")
    best_state = None
    best_metrics = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for features, targets in loader:
            features = features.to(args.device)
            targets = targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        metrics = evaluate(model, val_features, val_targets, args.device)
        score = metrics["mean_average_precision"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mAP": score, "val_top1": metrics["top1_accuracy"]})
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            best_metrics = metrics
        print(f"epoch={epoch} train_loss={np.mean(losses):.4f} val_mAP={score:.4f} top1={metrics['top1_accuracy']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metrics, history, pos_weight.detach().cpu().numpy().tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DINOv2 grasp head from external AI-assisted visual labels.")
    parser.add_argument("--labels", type=Path, default=Path("outputs/manual_label_pack/external_ai_visual_mixed_v1/labels_ai_visual.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_external_ai_visual_v1"))
    parser.add_argument("--dinov2-model-name", default="dinov2_vits14")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--feature-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--class-weighted", action="store_true", default=True)
    parser.add_argument("--no-class-weighted", action="store_false", dest="class_weighted")
    parser.add_argument("--pos-weight-cap", type=float, default=12.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    frame = read_labels(args.labels)
    train_frame, val_frame = split_by_primary(frame, args.val_fraction, args.seed)

    encoder = torch.hub.load("facebookresearch/dinov2", args.dinov2_model_name).to(args.device)
    train_features, train_targets = extract_features(train_frame, encoder, args.feature_batch_size, args.device)
    val_features, val_targets = extract_features(val_frame, encoder, args.feature_batch_size, args.device)

    model, best_metrics, history, pos_weight = train_head(train_features, train_targets, val_features, val_targets, args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dim": train_features.shape[1],
            "classes": COARSE_CLASSES,
            "encoder": args.dinov2_model_name,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "label_source": str(args.labels),
            "metrics": best_metrics,
            "class_weighted": args.class_weighted,
        },
        args.out_dir / "best.pt",
    )
    train_frame.to_csv(args.out_dir / "train_rows.csv", index=False)
    val_frame.to_csv(args.out_dir / "val_rows.csv", index=False)
    summary = {
        "goal": "DINOv2 crop-only grasp head trained on external AI-assisted visual labels",
        "labels": str(args.labels),
        "checkpoint": str(args.out_dir / "best.pt"),
        "encoder": args.dinov2_model_name,
        "classes": COARSE_CLASSES,
        "num_rows": int(len(frame)),
        "num_train": int(len(train_frame)),
        "num_val": int(len(val_frame)),
        "primary_label_counts": frame["primary_grasp"].value_counts().to_dict() if "primary_grasp" in frame.columns else {},
        "best_metrics": best_metrics,
        "history": history,
        "pos_weight": pos_weight,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
