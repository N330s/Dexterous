from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline  # noqa: E402
from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


def complete_labels(frame: pd.DataFrame) -> pd.DataFrame:
    labeled = frame.copy()
    for name in COARSE_CLASSES:
        labeled[name] = pd.to_numeric(labeled[name], errors="coerce")
    return labeled.dropna(subset=COARSE_CLASSES).reset_index(drop=True)


def attach_source_crop_paths(labels: pd.DataFrame, labels_path: Path) -> pd.DataFrame:
    if "source_crop_path" in labels.columns:
        labels["feature_crop_path"] = labels["source_crop_path"]
        return labels
    if "crop_path" in labels.columns:
        labels["feature_crop_path"] = labels["crop_path"]
        return labels

    source_rows_path = labels_path.parent / "selected_source_rows.csv"
    if not source_rows_path.exists():
        raise ValueError(
            "Manual labels need a source_crop_path or crop_path column, "
            f"or {source_rows_path} must exist."
        )
    source_rows = pd.read_csv(source_rows_path, dtype={"scene_id": str})
    if "label_id" not in source_rows.columns or "crop_path" not in source_rows.columns:
        raise ValueError(f"{source_rows_path} must contain label_id and crop_path columns.")
    crop_by_label = dict(zip(source_rows["label_id"], source_rows["crop_path"]))
    labels["feature_crop_path"] = labels["label_id"].map(crop_by_label)
    if labels["feature_crop_path"].isna().any():
        missing = labels.loc[labels["feature_crop_path"].isna(), "label_id"].tolist()
        raise ValueError(f"Could not find source crop paths for labels: {missing[:5]}")
    return labels


def metrics(targets: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    binary_targets = (targets > 0).astype(np.float32)
    top1 = scores.argmax(axis=1)
    top2 = np.argsort(-scores, axis=1)[:, :2]
    top1_hits = [binary_targets[row, top1[row]] > 0 for row in range(len(targets))]
    top2_hits = [binary_targets[row, top2[row]].max() > 0 for row in range(len(targets))]
    binary_predictions = np.zeros_like(binary_targets)
    binary_predictions[np.arange(len(targets)), top1] = 1.0
    aps = [
        average_precision_score(binary_targets[:, index], scores[:, index])
        for index in range(targets.shape[1])
        if binary_targets[:, index].sum() > 0
    ]
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    bce = -(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped)).mean()
    return {
        "num_samples": float(len(targets)),
        "top1_accuracy": float(np.mean(top1_hits)),
        "top2_accuracy": float(np.mean(top2_hits)),
        "macro_f1_top1": float(f1_score(binary_targets, binary_predictions, average="macro", zero_division=0)),
        "mean_average_precision": float(np.mean(aps)) if aps else 0.0,
        "binary_cross_entropy": float(bce),
    }


def prior_scores(frame: pd.DataFrame, prior_path: Path) -> np.ndarray:
    baseline = ObjectPriorBaseline.from_json(prior_path)
    return np.array(
        [[baseline.predict(row["object_id"])[name] for name in COARSE_CLASSES] for _, row in frame.iterrows()],
        dtype=np.float32,
    )


def dinov2_scores(frame: pd.DataFrame, feature_dir: Path, checkpoint_path: Path, device: str) -> np.ndarray:
    train = np.load(feature_dir / "train.npz", allow_pickle=True)
    val = np.load(feature_dir / "val.npz", allow_pickle=True)
    metadata = list(train["metadata"]) + list(val["metadata"])
    features = np.concatenate([train["features"], val["features"]]).astype(np.float32)
    feature_by_path = {dict(meta)["crop_path"]: features[index] for index, meta in enumerate(metadata)}

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = GraspMLP(checkpoint["input_dim"], len(COARSE_CLASSES)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    selected_features = np.stack([feature_by_path[path] for path in frame["feature_crop_path"]])
    with torch.inference_mode():
        logits = model(torch.tensor(selected_features, dtype=torch.float32, device=device)).cpu()
    return torch.sigmoid(logits).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate object-prior and DINOv2 models on filled manual labels.")
    parser.add_argument("--labels", type=Path, default=Path("outputs/manual_label_pack/grasp_crops_v1/labels_to_fill.csv"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/features/dinov2_small_bop_ycbv_taxonomy9"))
    parser.add_argument("--dinov2-checkpoint", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_taxonomy9/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/manual_label_eval.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    labels = complete_labels(pd.read_csv(args.labels, dtype={"scene_id": str}))
    if labels.empty:
        raise RuntimeError(f"No complete manual labels found in {args.labels}")
    labels = attach_source_crop_paths(labels, args.labels)

    targets = labels[COARSE_CLASSES].to_numpy(dtype=np.float32)
    result = {
        "object_prior": metrics(targets, prior_scores(labels, args.priors)),
        "dinov2_crop_only": metrics(targets, dinov2_scores(labels, args.feature_dir, args.dinov2_checkpoint, args.device)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
