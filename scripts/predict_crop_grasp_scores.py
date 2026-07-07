from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline  # noqa: E402
from src.datasets.grasp_crops import load_feature_cache  # noqa: E402
from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


def load_features(feature_dir: Path) -> dict[str, np.ndarray]:
    features_by_path: dict[str, np.ndarray] = {}
    for split in ["train", "val"]:
        features, _, metadata = load_feature_cache(feature_dir / f"{split}.npz")
        for index, row in metadata.iterrows():
            features_by_path[str(row["crop_path"])] = features[index]
    return features_by_path


def predict_dinov2_scores(
    frame: pd.DataFrame,
    feature_dir: Path,
    checkpoint_path: Path,
    device: str,
    batch_size: int,
) -> np.ndarray:
    features_by_path = load_features(feature_dir)
    missing = [path for path in frame["crop_path"].astype(str) if path not in features_by_path]
    if missing:
        raise ValueError(f"{len(missing)} crop paths are missing from feature cache. First missing: {missing[0]}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = GraspMLP(checkpoint["input_dim"], len(COARSE_CLASSES)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    features = np.stack([features_by_path[path] for path in frame["crop_path"].astype(str)]).astype(np.float32)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.tensor(features[start : start + batch_size], dtype=torch.float32, device=device)
            scores.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(scores, axis=0)


def predict_prior_scores(frame: pd.DataFrame, prior_path: Path | None) -> np.ndarray:
    if prior_path is None:
        return frame[COARSE_CLASSES].to_numpy(dtype=np.float32)
    baseline = ObjectPriorBaseline.from_json(prior_path)
    return np.array(
        [[baseline.predict(row["object_id"])[name] for name in COARSE_CLASSES] for _, row in frame.iterrows()],
        dtype=np.float32,
    )


def score_frame(frame: pd.DataFrame, prior_scores: np.ndarray, dinov2_scores: np.ndarray) -> pd.DataFrame:
    scored = frame.copy()
    for index, name in enumerate(COARSE_CLASSES):
        scored[f"prior_{name}"] = prior_scores[:, index]
        scored[f"dinov2_{name}"] = dinov2_scores[:, index]
        scored[f"abs_diff_{name}"] = np.abs(dinov2_scores[:, index] - prior_scores[:, index])

    clipped = np.clip(dinov2_scores, 1e-6, 1 - 1e-6)
    binary_entropy = -(clipped * np.log2(clipped) + (1 - clipped) * np.log2(1 - clipped))
    sorted_scores = np.sort(dinov2_scores, axis=1)
    scored["disagreement_l1"] = np.abs(dinov2_scores - prior_scores).sum(axis=1)
    scored["dinov2_entropy"] = binary_entropy.mean(axis=1)
    scored["dinov2_margin"] = sorted_scores[:, -1] - sorted_scores[:, -2]
    scored["dinov2_top1"] = [COARSE_CLASSES[index] for index in dinov2_scores.argmax(axis=1)]
    scored["prior_top1"] = [COARSE_CLASSES[index] for index in prior_scores.argmax(axis=1)]
    return scored


def write_summary(scored: pd.DataFrame, out_path: Path, manifest: Path, feature_dir: Path, checkpoint_path: Path) -> None:
    summary = {
        "manifest": str(manifest),
        "feature_dir": str(feature_dir),
        "dinov2_checkpoint": str(checkpoint_path),
        "out_csv": str(out_path),
        "num_rows": int(len(scored)),
        "mean_disagreement_l1": float(scored["disagreement_l1"].mean()),
        "mean_dinov2_entropy": float(scored["dinov2_entropy"].mean()),
        "top_disagreement_objects": scored.groupby("object_name")["disagreement_l1"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .to_dict(),
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach object-prior and DINOv2 grasp scores to each crop row.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/reports/bop_ycbv_crops_full.csv"))
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/features/dinov2_small_bop_ycbv_taxonomy9"))
    parser.add_argument("--dinov2-checkpoint", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_taxonomy9/best.pt"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/bop_ycbv_crop_model_scores_taxonomy9.csv"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    frame = pd.read_csv(args.manifest, dtype={"scene_id": str})
    prior = predict_prior_scores(frame, args.priors)
    dinov2 = predict_dinov2_scores(frame, args.feature_dir, args.dinov2_checkpoint, args.device, args.batch_size)
    scored = score_frame(frame, prior, dinov2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.out, index=False)
    write_summary(scored, args.out, args.manifest, args.feature_dir, args.dinov2_checkpoint)
    print(f"Wrote {len(scored)} scored crops to {args.out}")
    print(f"Mean disagreement_l1={scored['disagreement_l1'].mean():.4f}")


if __name__ == "__main__":
    main()
