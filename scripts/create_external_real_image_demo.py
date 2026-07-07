from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys
from pathlib import Path
from time import time

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline  # noqa: E402
from src.datasets.bop_ycbv import BOP_YCBV_OBJECTS, ganhand_object_id_from_bop  # noqa: E402
from src.taxonomy.rh56e2_templates import load_templates, select_template  # noqa: E402


COCO_TO_BOP = {
    "banana": 10,
    "cup": 14,
    "bowl": 13,
    "scissors": 17,
    "bottle": 5,
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def source_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def clamp_box(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    return x1, y1, x2, y2


def draw_annotation(image: Image.Image, row: dict) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = clamp_box(row["bbox_xyxy"], image.width, image.height)
    label = f"{row['detected_name']} -> {row['selected_grasp']}"
    draw.rectangle((x1, y1, x2, y2), outline=(0, 220, 120), width=4)
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((x1, y1), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    label_y = max(0, y1 - text_h - 8)
    draw.rectangle((x1, label_y, x1 + text_w + 8, label_y + text_h + 6), fill=(0, 0, 0))
    draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255), font=font)
    return annotated


def write_gallery(rows: list[dict], misses: list[dict], out_dir: Path) -> None:
    cards = []
    for row in rows:
        probabilities = " ".join(f"{key}={value:.2f}" for key, value in row["probabilities"].items())
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure><img src="{html.escape(row['original_rel'])}" alt="original"><figcaption>original</figcaption></figure>
                <figure><img src="{html.escape(row['annotated_rel'])}" alt="annotated"><figcaption>COCO detection + grasp</figcaption></figure>
                <figure><img src="{html.escape(row['crop_rel'])}" alt="crop"><figcaption>crop</figcaption></figure>
              </div>
              <h2>{html.escape(row['detected_name'])}</h2>
              <p><strong>Mapped YCB object:</strong> {html.escape(row['mapped_object_name'])}</p>
              <p><strong>Predicted grip:</strong> {html.escape(row['selected_grasp'])}</p>
              <p><strong>Detection:</strong> {row['confidence']:.3f}</p>
              <p class="prior">{html.escape(probabilities)}</p>
            </article>
            """
        )
    for miss in misses:
        cards.append(
            f"""
            <article class="card miss">
              <div class="media single">
                <figure><img src="{html.escape(miss['original_rel'])}" alt="missed original"><figcaption>original</figcaption></figure>
              </div>
              <h2>{html.escape(miss['image_name'])}</h2>
              <p><strong>Status:</strong> no supported COCO/YCB proxy detection</p>
            </article>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>External Real Image Grasp Demo</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f4f4f2; color: #202020; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ color: #666; margin: 0 0 20px; max-width: 980px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 14px; }}
    .card {{ background: #fff; border: 1px solid #d8d8d3; border-radius: 6px; padding: 12px; }}
    .miss {{ border-color: #d99; }}
    .media {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
    .single {{ grid-template-columns: 1fr; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: 220px; object-fit: contain; background: #151515; border-radius: 4px; }}
    figcaption {{ color: #666; font-size: 12px; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; overflow-wrap: anywhere; }}
    .prior {{ color: #555; }}
  </style>
</head>
<body>
  <h1>External Real Image Grasp Demo</h1>
  <p class="subtle">External web images, COCO-pretrained detector, then a simple COCO-to-YCB proxy map feeding the same object-prior grasp taxonomy. This is an out-of-dataset sanity check, not a final deployment pipeline.</p>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run external real images through COCO detection and grasp-prior mapping.")
    parser.add_argument("--source", type=Path, default=Path("data/external_demo_images"))
    parser.add_argument("--model", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--templates", type=Path, default=Path("configs/rh56e2_grasp_templates.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demos/external_real_images_taxonomy9_v2"))
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    baseline = ObjectPriorBaseline.from_json(args.priors)
    templates = load_templates(args.templates)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    original_dir = args.out_dir / "originals"
    annotated_dir = args.out_dir / "annotated"
    crop_dir = args.out_dir / "crops"
    for directory in [original_dir, annotated_dir, crop_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    misses = []
    for image_index, image_path in enumerate(source_images(args.source)):
        image = Image.open(image_path).convert("RGB")
        original_path = original_dir / f"{image_index:04d}_{image_path.name}"
        shutil.copy2(image_path, original_path)

        results = model.predict(str(image_path), imgsz=args.imgsz, conf=args.conf, verbose=False)
        result = results[0]
        candidates = []
        if result.boxes is not None:
            for box in result.boxes:
                class_index = int(box.cls.item())
                detected_name = str(model.names[class_index])
                if detected_name in COCO_TO_BOP:
                    candidates.append((float(box.conf.item()), detected_name, box.xyxy[0].tolist()))

        if not candidates:
            misses.append(
                {
                    "image_name": image_path.name,
                    "original_path": str(original_path),
                    "original_rel": str(original_path.relative_to(args.out_dir)).replace("\\", "/"),
                }
            )
            continue

        confidence, detected_name, bbox_xyxy = sorted(candidates, reverse=True)[0]
        bop_obj_id = COCO_TO_BOP[detected_name]
        object_id = ganhand_object_id_from_bop(bop_obj_id)
        probabilities = baseline.predict(object_id)
        selected_grasp = select_template(probabilities, templates)
        x1, y1, x2, y2 = clamp_box(bbox_xyxy, image.width, image.height)
        crop_path = crop_dir / f"{image_index:04d}_{image_path.stem}_{detected_name}.png"
        annotated_path = annotated_dir / f"{image_index:04d}_{image_path.stem}_annotated.png"

        row = {
            "image_name": image_path.name,
            "detected_name": detected_name,
            "mapped_bop_obj_id": bop_obj_id,
            "mapped_object_name": BOP_YCBV_OBJECTS[bop_obj_id],
            "object_id": object_id,
            "confidence": confidence,
            "bbox_xyxy": bbox_xyxy,
            "selected_grasp": selected_grasp,
            "probabilities": probabilities,
            "original_path": str(original_path),
            "crop_path": str(crop_path),
            "annotated_path": str(annotated_path),
            "original_rel": str(original_path.relative_to(args.out_dir)).replace("\\", "/"),
            "crop_rel": str(crop_path.relative_to(args.out_dir)).replace("\\", "/"),
            "annotated_rel": str(annotated_path.relative_to(args.out_dir)).replace("\\", "/"),
            "stamp": time(),
        }
        image.crop((x1, y1, x2, y2)).save(crop_path)
        draw_annotation(image, row).save(annotated_path)
        rows.append(row)

    pd.DataFrame(
        [{**row, "bbox_xyxy": json.dumps(row["bbox_xyxy"]), "probabilities": json.dumps(row["probabilities"], sort_keys=True)} for row in rows]
    ).to_csv(args.out_dir / "predictions.csv", index=False)
    (args.out_dir / "predictions.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    (args.out_dir / "misses.json").write_text(json.dumps(misses, indent=2, sort_keys=True), encoding="utf-8")
    write_gallery(rows, misses, args.out_dir)
    print(f"Wrote {len(rows)} external detections and {len(misses)} misses to {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
