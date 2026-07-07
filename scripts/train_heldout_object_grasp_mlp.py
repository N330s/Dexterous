from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


DEFAULT_HELDOUT_OBJECTS = [
    "005_tomato_soup_can",
    "011_banana",
    "024_bowl",
    "025_mug",
    "037_scissors",
    "051_large_clamp",
    "061_foam_brick",
]


def load_combined_feature_cache(feature_dir: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    split_arrays = []
    target_arrays = []
    metadata_frames = []
    for split in ["train", "val"]:
        features, targets, metadata = load_feature_cache(feature_dir / f"{split}.npz")
        metadata = metadata.copy()
        metadata["source_split"] = split
        split_arrays.append(features)
        target_arrays.append(targets)
        metadata_frames.append(metadata)
    return (
        np.concatenate(split_arrays, axis=0),
        np.concatenate(target_arrays, axis=0),
        pd.concat(metadata_frames, ignore_index=True),
    )


def attach_manifest_metadata(metadata: pd.DataFrame, manifest_path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path, dtype={"scene_id": str})
    keep = ["crop_path", "object_name", "scene_id", "image_id", "instance_id"]
    merged = metadata.merge(manifest[keep], on="crop_path", how="left")
    if merged["object_name"].isna().any():
        missing = merged.loc[merged["object_name"].isna(), "crop_path"].head().tolist()
        raise ValueError(f"Feature metadata has crop paths missing from manifest: {missing}")
    return merged


def object_holdout_mask(metadata: pd.DataFrame, heldout_objects: list[str]) -> np.ndarray:
    return metadata["object_name"].isin(heldout_objects).to_numpy()


def class_pos_weight(targets: np.ndarray, cap: float = 20.0) -> np.ndarray:
    positive = targets.sum(axis=0)
    negative = targets.shape[0] - positive
    weights = negative / np.clip(positive, 1e-6, None)
    return np.clip(weights, 1.0, cap).astype(np.float32)


def metrics_from_scores(targets: np.ndarray, scores: np.ndarray) -> dict:
    binary_targets = (targets > 0).astype(np.float32)
    top1 = scores.argmax(axis=1)
    top2 = np.argsort(-scores, axis=1)[:, :2]
    top1_hits = [binary_targets[row, top1[row]] > 0 for row in range(len(targets))]
    top2_hits = [binary_targets[row, top2[row]].max() > 0 for row in range(len(targets))]

    binary_predictions = np.zeros_like(binary_targets)
    binary_predictions[np.arange(len(targets)), top1] = 1.0

    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    per_class = {}
    aps = []
    f1s = []
    for index, name in enumerate(COARSE_CLASSES):
        support = float(binary_targets[:, index].sum())
        target_mass = float(targets[:, index].sum())
        predictions = binary_predictions[:, index]
        f1 = float(f1_score(binary_targets[:, index], predictions, zero_division=0))
        ap = None
        if support > 0:
            ap = float(average_precision_score(binary_targets[:, index], scores[:, index]))
            aps.append(ap)
            f1s.append(f1)
        per_class[name] = {
            "support": support,
            "target_mass": target_mass,
            "average_precision": ap,
            "top1_f1": f1,
            "mean_score": float(scores[:, index].mean()),
        }

    return {
        "num_samples": int(len(targets)),
        "top1_accuracy": float(np.mean(top1_hits)),
        "top2_accuracy": float(np.mean(top2_hits)),
        "macro_f1_top1": float(np.mean(f1s)) if f1s else 0.0,
        "mean_average_precision": float(np.mean(aps)) if aps else 0.0,
        "binary_cross_entropy": float(-(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped)).mean()),
        "per_class": per_class,
    }


def evaluate(model: nn.Module, features: np.ndarray, targets: np.ndarray, device: str) -> dict:
    model.eval()
    with torch.inference_mode():
        logits = model(torch.tensor(features, dtype=torch.float32, device=device)).cpu()
    return metrics_from_scores(targets, torch.sigmoid(logits).numpy())


def repeated_scores(prior: np.ndarray, count: int) -> np.ndarray:
    return np.repeat(prior.reshape(1, -1), count, axis=0)


def train_model(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    args,
) -> tuple[GraspMLP, dict]:
    model = GraspMLP(train_features.shape[1], len(COARSE_CLASSES), args.hidden_dim, args.dropout).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pos_weight = torch.tensor(class_pos_weight(train_targets, args.pos_weight_cap), dtype=torch.float32, device=args.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight if args.class_weighted else None)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(train_features, dtype=torch.float32),
            torch.tensor(train_targets, dtype=torch.float32),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_score = -float("inf")
    best_state = None
    best_metrics = {}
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

        val_metrics = evaluate(model, val_features, val_targets, args.device)
        score = val_metrics["mean_average_precision"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mAP": score})
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            best_metrics = val_metrics
        print(f"epoch={epoch} train_loss={np.mean(losses):.4f} heldout_mAP={score:.4f} top1={val_metrics['top1_accuracy']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_metrics": best_metrics, "history": history, "pos_weight": pos_weight.detach().cpu().numpy().tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate crop-only grasp MLP on held-out object categories.")
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/features/dinov2_small_bop_ycbv_taxonomy9"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/reports/bop_ycbv_crops_full.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_taxonomy9_heldout_objects"))
    parser.add_argument("--heldout-object", action="append", dest="heldout_objects", default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--class-weighted", action="store_true", default=True)
    parser.add_argument("--no-class-weighted", action="store_false", dest="class_weighted")
    parser.add_argument("--pos-weight-cap", type=float, default=20.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    features, targets, metadata = load_combined_feature_cache(args.feature_dir)
    metadata = attach_manifest_metadata(metadata, args.manifest)
    heldout_objects = args.heldout_objects or DEFAULT_HELDOUT_OBJECTS
    val_mask = object_holdout_mask(metadata, heldout_objects)
    train_mask = ~val_mask
    if val_mask.sum() == 0:
        raise ValueError(f"No held-out samples found for objects: {heldout_objects}")
    if train_mask.sum() == 0:
        raise ValueError("Held-out split leaves no training samples.")

    train_features, train_targets = features[train_mask], targets[train_mask]
    val_features, val_targets = features[val_mask], targets[val_mask]
    train_metadata = metadata.loc[train_mask].reset_index(drop=True)
    val_metadata = metadata.loc[val_mask].reset_index(drop=True)

    model, training_summary = train_model(train_features, train_targets, val_features, val_targets, args)
    visual_metrics = evaluate(model, val_features, val_targets, args.device)
    global_prior = train_targets.mean(axis=0)
    global_prior_metrics = metrics_from_scores(val_targets, repeated_scores(global_prior, len(val_targets)))
    oracle_object_prior_metrics = metrics_from_scores(val_targets, val_targets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dim": train_features.shape[1],
            "classes": COARSE_CLASSES,
            "heldout_objects": heldout_objects,
            "metrics": visual_metrics,
            "class_weighted": args.class_weighted,
        },
        args.out_dir / "best.pt",
    )
    val_metadata.to_csv(args.out_dir / "heldout_rows.csv", index=False)
    train_metadata[["object_id", "object_name"]].drop_duplicates().sort_values("object_name").to_csv(
        args.out_dir / "train_objects.csv",
        index=False,
    )
    val_metadata[["object_id", "object_name"]].drop_duplicates().sort_values("object_name").to_csv(
        args.out_dir / "heldout_objects.csv",
        index=False,
    )

    summary = {
        "goal": "crop-only semantic grasp prior evaluated on held-out object categories",
        "feature_dir": str(args.feature_dir),
        "manifest": str(args.manifest),
        "checkpoint": str(args.out_dir / "best.pt"),
        "classes": COARSE_CLASSES,
        "heldout_objects": heldout_objects,
        "num_train_samples": int(train_mask.sum()),
        "num_heldout_samples": int(val_mask.sum()),
        "num_train_objects": int(train_metadata["object_name"].nunique()),
        "num_heldout_objects": int(val_metadata["object_name"].nunique()),
        "class_weighted": args.class_weighted,
        "visual_crop_only": visual_metrics,
        "global_train_prior_baseline": global_prior_metrics,
        "oracle_object_prior_upper_bound": oracle_object_prior_metrics,
        "training": training_summary,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
