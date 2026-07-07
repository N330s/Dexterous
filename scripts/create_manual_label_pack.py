from __future__ import annotations

import argparse
import html
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


def select_balanced_samples(frame: pd.DataFrame, per_object: int, max_total: int, seed: int) -> pd.DataFrame:
    samples = []
    for _, group in frame.groupby("object_name", sort=True):
        ordered = group.sort_values(["scene_id", "image_id", "instance_id"])
        take = min(per_object, len(ordered))
        samples.append(ordered.sample(n=take, random_state=seed))
    selected = pd.concat(samples, ignore_index=True)
    if len(selected) > max_total:
        selected = selected.sample(n=max_total, random_state=seed)
    return selected.sort_values(["object_name", "scene_id", "image_id", "instance_id"]).reset_index(drop=True)


def select_ranked_per_object(frame: pd.DataFrame, score_column: str, per_object: int, max_total: int) -> pd.DataFrame:
    if score_column not in frame.columns:
        raise ValueError(f"Manifest needs a {score_column!r} column for this selection strategy.")

    samples = []
    for _, group in frame.groupby("object_name", sort=True):
        ordered = group.sort_values(
            [score_column, "scene_id", "image_id", "instance_id"],
            ascending=[False, True, True, True],
        )
        samples.append(ordered.head(min(per_object, len(ordered))))
    selected = pd.concat(samples, ignore_index=True)
    if len(selected) > max_total:
        selected = selected.sort_values(score_column, ascending=False).head(max_total)
    return selected.sort_values(["object_name", score_column], ascending=[True, False]).reset_index(drop=True)


def select_mixed_samples(frame: pd.DataFrame, per_object: int, max_total: int, seed: int) -> pd.DataFrame:
    ranked = select_ranked_per_object(frame, "disagreement_l1", per_object, max_total)
    balanced = select_balanced_samples(frame, per_object, max_total, seed)
    target_ranked = max_total // 2
    combined = pd.concat([ranked.head(target_ranked), balanced], ignore_index=True)
    combined = combined.drop_duplicates(subset=["crop_path"]).head(max_total)
    return combined.sort_values(["object_name", "scene_id", "image_id", "instance_id"]).reset_index(drop=True)


def select_samples(frame: pd.DataFrame, strategy: str, per_object: int, max_total: int, seed: int) -> pd.DataFrame:
    if strategy == "balanced":
        return select_balanced_samples(frame, per_object, max_total, seed)
    if strategy == "disagreement":
        return select_ranked_per_object(frame, "disagreement_l1", per_object, max_total)
    if strategy == "uncertainty":
        return select_ranked_per_object(frame, "dinov2_entropy", per_object, max_total)
    if strategy == "mixed":
        return select_mixed_samples(frame, per_object, max_total, seed)
    raise ValueError(f"Unknown strategy: {strategy}")


def copy_crops(selected: pd.DataFrame, image_dir: Path) -> pd.DataFrame:
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in selected.iterrows():
        source = Path(row["crop_path"])
        label_id = f"{index:04d}_{row['object_name']}_{row['scene_id']}_{int(row['image_id']):06d}_{int(row['instance_id']):06d}"
        target = image_dir / f"{label_id}{source.suffix.lower()}"
        shutil.copy2(source, target)
        item = row.to_dict()
        item["label_id"] = label_id
        item["label_image_path"] = str(target)
        rows.append(item)
    return pd.DataFrame(rows)


def write_label_csv(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for _, row in frame.iterrows():
        source_crop_path = row["source_crop_path"] if "source_crop_path" in frame.columns else row["crop_path"]
        item = {
            "label_id": row["label_id"],
            "label_image_path": row["label_image_path"],
            "source_crop_path": source_crop_path,
            "object_name": row["object_name"],
            "object_id": row["object_id"],
            "scene_id": row["scene_id"],
            "image_id": int(row["image_id"]),
            "instance_id": int(row["instance_id"]),
            "notes": "",
        }
        for name in COARSE_CLASSES:
            item[name] = ""
            item[f"prior_{name}"] = row[f"prior_{name}"] if f"prior_{name}" in frame.columns else row[name]
            if f"dinov2_{name}" in frame.columns:
                item[f"dinov2_{name}"] = row[f"dinov2_{name}"]
        for name in ["disagreement_l1", "dinov2_entropy", "dinov2_margin", "dinov2_top1", "prior_top1"]:
            if name in frame.columns:
                item[name] = row[name]
        rows.append(item)

    columns = [
        "label_id",
        "label_image_path",
        "source_crop_path",
        "object_name",
        "object_id",
        "scene_id",
        "image_id",
        "instance_id",
        *COARSE_CLASSES,
        "notes",
        *[f"prior_{name}" for name in COARSE_CLASSES],
    ]
    columns += [f"dinov2_{name}" for name in COARSE_CLASSES if f"dinov2_{name}" in frame.columns]
    columns += [name for name in ["disagreement_l1", "dinov2_entropy", "dinov2_margin", "dinov2_top1", "prior_top1"] if name in frame.columns]
    pd.DataFrame(rows)[columns].to_csv(path, index=False)


def write_contact_sheet(frame: pd.DataFrame, path: Path, title: str) -> None:
    cards = []
    for _, row in frame.iterrows():
        rel_image = Path(row["label_image_path"]).name
        prior = " ".join(f"{name}={row.get(f'prior_{name}', row[name]):.2f}" for name in COARSE_CLASSES)
        dinov2 = " ".join(
            f"{name}={row[f'dinov2_{name}']:.2f}" for name in COARSE_CLASSES if f"dinov2_{name}" in frame.columns
        )
        diagnostics = []
        for name in ["disagreement_l1", "dinov2_entropy", "dinov2_margin", "dinov2_top1", "prior_top1"]:
            if name in frame.columns:
                value = row[name]
                diagnostics.append(f"{name}={value:.3f}" if isinstance(value, float) else f"{name}={value}")
        cards.append(
            f"""
            <article class="card">
              <img src="images/{html.escape(rel_image)}" alt="{html.escape(row['label_id'])}">
              <h2>{html.escape(row['object_name'])}</h2>
              <p>{html.escape(row['label_id'])}</p>
              <p class="prior">prior: {html.escape(prior)}</p>
              <p class="dinov2">{html.escape('dinov2: ' + dinov2 if dinov2 else '')}</p>
              <p class="diagnostics">{html.escape(' | '.join(diagnostics))}</p>
            </article>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f7f5; color: #222; }}
    h1 {{ font-size: 22px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 14px; }}
    .card {{ background: white; border: 1px solid #ddd; border-radius: 6px; padding: 10px; }}
    img {{ width: 100%; height: 160px; object-fit: contain; background: #111; }}
    h2 {{ font-size: 14px; margin: 8px 0 4px; }}
    p {{ font-size: 12px; margin: 4px 0; overflow-wrap: anywhere; }}
    .prior {{ color: #555; }}
    .dinov2 {{ color: #355; }}
    .diagnostics {{ color: #733; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p>Fill labels in labels_to_fill.csv using 1.0 for clearly valid, 0.5 for plausible secondary, 0.0 for not appropriate.</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a manual grasp-labeling pack from crop manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/reports/bop_ycbv_crops_full.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/manual_label_pack/grasp_crops_v1"))
    parser.add_argument("--per-object", type=int, default=5)
    parser.add_argument("--max-total", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--strategy",
        choices=["balanced", "disagreement", "uncertainty", "mixed"],
        default="balanced",
        help="balanced keeps object coverage; disagreement/uncertainty need a scored manifest.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.manifest, dtype={"scene_id": str})
    selected = select_samples(frame, args.strategy, args.per_object, args.max_total, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = copy_crops(selected, args.out_dir / "images")

    selected.to_csv(args.out_dir / "selected_source_rows.csv", index=False)
    write_label_csv(selected, args.out_dir / "labels_to_fill.csv")
    write_contact_sheet(selected, args.out_dir / "contact_sheet.html", f"Manual Grasp Labels ({args.strategy})")
    print(f"Wrote {len(selected)} samples to {args.out_dir}")
    print(f"Fill labels in {args.out_dir / 'labels_to_fill.csv'}")


if __name__ == "__main__":
    main()
