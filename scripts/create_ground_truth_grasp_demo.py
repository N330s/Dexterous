from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


def select_balanced_rows(frame: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    scored = frame.copy()
    scored["_top_label"] = scored[COARSE_CLASSES].astype(float).idxmax(axis=1)
    scored["_top_score"] = scored[COARSE_CLASSES].astype(float).max(axis=1)
    scored = scored[scored["_top_score"] > 0].copy()

    shuffled_groups = {
        label: group.sample(frac=1.0, random_state=seed).reset_index(drop=False)
        for label, group in scored.groupby("_top_label", sort=True)
    }
    cursors = {label: 0 for label in shuffled_groups}
    selected_indices = []

    while len(selected_indices) < max_samples:
        progressed = False
        for label in COARSE_CLASSES:
            group = shuffled_groups.get(label)
            if group is None:
                continue
            cursor = cursors[label]
            if cursor >= len(group):
                continue
            selected_indices.append(int(group.iloc[cursor]["index"]))
            cursors[label] += 1
            progressed = True
            if len(selected_indices) >= max_samples:
                break
        if not progressed:
            break

    selected = scored.loc[selected_indices]
    return selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def label_distribution(row: pd.Series) -> dict[str, float]:
    return {name: float(row[name]) for name in COARSE_CLASSES}


def top_label(labels: dict[str, float]) -> str:
    return max(labels, key=labels.get)


def draw_annotation(image: Image.Image, row: pd.Series, labels: dict[str, float]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1 = int(row["bbox_x"])
    y1 = int(row["bbox_y"])
    x2 = x1 + int(row["bbox_w"])
    y2 = y1 + int(row["bbox_h"])
    x1 = max(0, min(image.width - 1, x1))
    y1 = max(0, min(image.height - 1, y1))
    x2 = max(0, min(image.width, x2))
    y2 = max(0, min(image.height, y2))
    label = f"{row['object_name']} -> {top_label(labels)}"

    draw.rectangle((x1, y1, x2, y2), outline=(80, 180, 255), width=4)
    font = ImageFont.load_default()
    bbox = draw.textbbox((x1, y1), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    label_y = max(0, y1 - text_h - 8)
    draw.rectangle((x1, label_y, x1 + text_w + 8, label_y + text_h + 6), fill=(0, 0, 0))
    draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255), font=font)
    return annotated


def write_gallery(rows: list[dict], out_dir: Path) -> None:
    cards = []
    for row in rows:
        labels = " ".join(f"{key}={value:.2f}" for key, value in row["labels"].items())
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure>
                  <img src="{html.escape(row['original_rel'])}" alt="original photo">
                  <figcaption>original</figcaption>
                </figure>
                <figure>
                  <img src="{html.escape(row['annotated_rel'])}" alt="annotated photo">
                  <figcaption>dataset bbox + top label</figcaption>
                </figure>
                <figure>
                  <img src="{html.escape(row['crop_rel'])}" alt="crop">
                  <figcaption>dataset crop</figcaption>
                </figure>
              </div>
              <h2>{html.escape(row['object_name'])}</h2>
              <p><strong>Top GT grasp:</strong> {html.escape(row['top_label'])} ({row['top_score']:.2f})</p>
              <p><strong>Scene/image/instance:</strong> {html.escape(row['scene_id'])} / {row['image_id']} / {row['instance_id']}</p>
              <p class="labels">{html.escape(labels)}</p>
            </article>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Ground-Truth Grasp Annotation Demo</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f4f4f2; color: #202020; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ color: #666; margin: 0 0 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 14px; }}
    .card {{ background: #fff; border: 1px solid #d8d8d3; border-radius: 6px; padding: 12px; }}
    .media {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: 220px; object-fit: contain; background: #151515; border-radius: 4px; }}
    figcaption {{ color: #666; font-size: 12px; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; overflow-wrap: anywhere; }}
    .labels {{ color: #555; }}
  </style>
</head>
<body>
  <h1>Ground-Truth Grasp Annotation Demo</h1>
  <p class="subtle">These labels are GanHand/YCB-Affordance object-level grasp annotations joined to BOP YCB-V image crops. They are not pose-specific labels for the exact RGB frame.</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def write_distribution_report(rows: list[dict], out_dir: Path) -> None:
    frame = pd.DataFrame(rows)
    counts = frame["top_label"].value_counts().reindex(COARSE_CLASSES, fill_value=0)
    lines = [
        "# Ground-Truth Demo Class Distribution",
        "",
        f"Sample count: {len(frame)} object instances.",
        "",
        "These percentages are based on the highest-scoring ground-truth annotation class per sampled object.",
        "",
        "| Top ground-truth class | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for name, count in counts.items():
        percentage = 100.0 * count / len(frame) if len(frame) else 0.0
        lines.append(f"| `{name}` | {int(count)} | {percentage:.1f}% |")
    lines.append("")
    lines.append(
        "Note: the underlying labels are object-level GanHand/YCB-Affordance grasp annotations, "
        "not real-hand execution labels for these specific views."
    )
    (out_dir / "class_distribution_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a visual gallery of dataset grasp annotations.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/reports/bop_ycbv_crops_full.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demos/ground_truth_grasp_taxonomy9_v1"))
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    frame = pd.read_csv(args.manifest, dtype={"scene_id": str})
    selected = select_balanced_rows(frame, args.max_samples, args.seed)

    original_dir = args.out_dir / "originals"
    annotated_dir = args.out_dir / "annotated"
    crop_dir = args.out_dir / "crops"
    for directory in [original_dir, annotated_dir, crop_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, row in selected.iterrows():
        labels = label_distribution(row)
        image = Image.open(row["rgb_path"]).convert("RGB")
        original_path = original_dir / f"{index:04d}_{Path(row['rgb_path']).name}"
        annotated_path = annotated_dir / f"{index:04d}_{Path(row['rgb_path']).stem}_annotated.png"
        crop_path = crop_dir / f"{index:04d}_{Path(row['crop_path']).name}"

        shutil.copy2(row["rgb_path"], original_path)
        shutil.copy2(row["crop_path"], crop_path)
        draw_annotation(image, row, labels).save(annotated_path)

        row_payload = {
            "object_name": row["object_name"],
            "object_id": row["object_id"],
            "scene_id": str(row["scene_id"]),
            "image_id": int(row["image_id"]),
            "instance_id": int(row["instance_id"]),
            "rgb_path": row["rgb_path"],
            "crop_path": str(crop_path),
            "original_rel": str(original_path.relative_to(args.out_dir)).replace("\\", "/"),
            "annotated_rel": str(annotated_path.relative_to(args.out_dir)).replace("\\", "/"),
            "crop_rel": str(crop_path.relative_to(args.out_dir)).replace("\\", "/"),
            "labels": labels,
            "top_label": top_label(labels),
            "top_score": float(max(labels.values())),
        }
        rows.append(row_payload)

    pd.DataFrame(
        [{**row, "labels": json.dumps(row["labels"], sort_keys=True)} for row in rows]
    ).to_csv(args.out_dir / "annotations.csv", index=False)
    (args.out_dir / "annotations.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    write_gallery(rows, args.out_dir)
    write_distribution_report(rows, args.out_dir)
    print(f"Wrote {len(rows)} ground-truth annotation examples to {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
