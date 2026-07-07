from __future__ import annotations

import argparse
import html
import json
import os
import random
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
from src.inference.grasp_pipeline import select_messages, yolo_detections  # noqa: E402
from src.taxonomy.rh56e2_templates import load_templates  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def is_rgb_candidate(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    parent_names = {parent.name.lower() for parent in path.parents}
    if {"mask", "mask_visib", "depth"} & parent_names:
        return False
    return path.parent.name.lower() == "rgb" or "images" in parent_names


def source_images(source: Path, max_images: int, seed: int) -> list[Path]:
    if source.is_file():
        return [source]
    images = sorted(path for path in source.rglob("*") if is_rgb_candidate(path))
    if len(images) <= max_images:
        return images
    rng = random.Random(seed)
    return sorted(rng.sample(images, max_images))


def clamp_box(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    return x1, y1, x2, y2


def draw_annotation(image: Image.Image, message: dict) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = clamp_box(message["object"]["bbox_xyxy"], image.width, image.height)
    label = (
        f"{message['object']['object_name']} "
        f"{message['object']['confidence']:.2f} -> {message['grasp']['selected_type']}"
    )
    draw.rectangle((x1, y1, x2, y2), outline=(0, 220, 120), width=4)
    font = ImageFont.load_default()
    bbox = draw.textbbox((x1, y1), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    label_y = max(0, y1 - text_h - 8)
    draw.rectangle((x1, label_y, x1 + text_w + 8, label_y + text_h + 6), fill=(0, 0, 0))
    draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255), font=font)
    return annotated


def write_gallery(rows: list[dict], out_dir: Path, title: str) -> None:
    cards = []
    for row in rows:
        probabilities = " ".join(f"{key}={value:.2f}" for key, value in row["probabilities"].items())
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure>
                  <img src="{html.escape(row['original_rel'])}" alt="original photo">
                  <figcaption>original</figcaption>
                </figure>
                <figure>
                  <img src="{html.escape(row['annotated_rel'])}" alt="annotated original">
                  <figcaption>detection</figcaption>
                </figure>
                <figure>
                  <img src="{html.escape(row['crop_rel'])}" alt="detected crop">
                  <figcaption>crop</figcaption>
                </figure>
              </div>
              <h2>{html.escape(row['object_name'])}</h2>
              <p><strong>Predicted grip:</strong> {html.escape(row['selected_grasp'])}</p>
              <p><strong>Detection:</strong> {row['confidence']:.3f}</p>
              <p><strong>Image:</strong> {html.escape(row['image_name'])}</p>
              <p class="prior">{html.escape(probabilities)}</p>
            </article>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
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
    .prior {{ color: #555; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="subtle">Detector: YOLO YCB-V. Grasp prediction: object-prior RH56E2 template selection. No 6D pose is used.</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an HTML visual demo of detection + grasp-prior predictions.")
    parser.add_argument("--source", type=Path, default=Path("data/ycbv_bop/test"))
    parser.add_argument("--model", type=Path, default=Path("outputs/yolo/ycbv_bop19_yolo11n_e10/weights/best.pt"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--templates", type=Path, default=Path("configs/rh56e2_grasp_templates.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demos/object_prior_visual_v1"))
    parser.add_argument("--max-images", type=int, default=75)
    parser.add_argument("--max-detections-per-image", type=int, default=1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--frame-id", default="camera_color_optical_frame")
    args = parser.parse_args()

    from ultralytics import YOLO

    args.out_dir.mkdir(parents=True, exist_ok=True)
    original_dir = args.out_dir / "originals"
    annotated_dir = args.out_dir / "annotated"
    crop_dir = args.out_dir / "crops"
    for directory in [original_dir, annotated_dir, crop_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.model))
    baseline = ObjectPriorBaseline.from_json(args.priors)
    templates = load_templates(args.templates)

    rows = []
    for image_index, image_path in enumerate(source_images(args.source, args.max_images, args.seed)):
        image = Image.open(image_path).convert("RGB")
        detections = yolo_detections(model, str(image_path), args.imgsz, args.conf)
        messages = select_messages(
            detections,
            baseline,
            templates,
            frame_id=args.frame_id,
            max_detections=args.max_detections_per_image,
            stamp=time(),
        )
        if not messages:
            continue

        original_path = original_dir / f"{image_index:04d}_{image_path.name}"
        shutil.copy2(image_path, original_path)

        for detection_index, message in enumerate(messages):
            x1, y1, x2, y2 = clamp_box(message["object"]["bbox_xyxy"], image.width, image.height)
            if x2 <= x1 or y2 <= y1:
                continue

            stem = f"{image_index:04d}_{detection_index:02d}_{image_path.stem}"
            crop_path = crop_dir / f"{stem}_{message['object']['object_name']}.png"
            annotated_path = annotated_dir / f"{stem}_annotated.png"
            image.crop((x1, y1, x2, y2)).save(crop_path)
            draw_annotation(image, message).save(annotated_path)

            rows.append(
                {
                    "image_name": image_path.name,
                    "source_image_path": str(image_path),
                    "original_path": str(original_path),
                    "annotated_path": str(annotated_path),
                    "crop_path": str(crop_path),
                    "original_rel": str(original_path.relative_to(args.out_dir)).replace("\\", "/"),
                    "annotated_rel": str(annotated_path.relative_to(args.out_dir)).replace("\\", "/"),
                    "crop_rel": str(crop_path.relative_to(args.out_dir)).replace("\\", "/"),
                    "object_name": message["object"]["object_name"],
                    "object_id": message["object"]["object_id"],
                    "confidence": message["object"]["confidence"],
                    "bbox_xyxy": message["object"]["bbox_xyxy"],
                    "selected_grasp": message["grasp"]["selected_type"],
                    "probabilities": message["grasp"]["probabilities"],
                }
            )

    pd.DataFrame(
        [
            {
                **row,
                "bbox_xyxy": json.dumps(row["bbox_xyxy"]),
                "probabilities": json.dumps(row["probabilities"], sort_keys=True),
            }
            for row in rows
        ]
    ).to_csv(args.out_dir / "predictions.csv", index=False)
    (args.out_dir / "predictions.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    write_gallery(rows, args.out_dir, "Object-Prior Grasp Demo")
    print(f"Wrote {len(rows)} visual predictions to {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
