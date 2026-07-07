from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


COCO_VAL_IDS = [
    "000000000139",
    "000000000285",
    "000000000632",
    "000000000724",
    "000000000776",
    "000000000785",
    "000000000872",
    "000000000885",
    "000000001000",
    "000000001268",
    "000000001296",
    "000000001353",
    "000000001425",
    "000000001490",
    "000000001532",
    "000000001584",
    "000000001675",
    "000000001761",
    "000000001993",
    "000000002006",
    "000000002149",
    "000000002153",
    "000000002157",
    "000000002261",
    "000000002299",
    "000000002431",
    "000000002473",
    "000000002532",
    "000000002587",
    "000000002592",
    "000000002685",
    "000000002923",
    "000000003156",
    "000000003501",
    "000000003553",
    "000000003845",
    "000000003934",
    "000000004134",
    "000000004395",
    "000000004495",
]

GRASPABLE_COCO_CLASSES = {
    "apple",
    "backpack",
    "banana",
    "baseball bat",
    "baseball glove",
    "book",
    "bottle",
    "bowl",
    "cell phone",
    "cup",
    "fork",
    "frisbee",
    "handbag",
    "keyboard",
    "knife",
    "laptop",
    "mouse",
    "orange",
    "remote",
    "scissors",
    "skateboard",
    "spoon",
    "sports ball",
    "suitcase",
    "surfboard",
    "tennis racket",
    "tie",
    "toothbrush",
    "umbrella",
    "vase",
    "wine glass",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def download_coco_val_images(out_dir: Path, limit: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = COCO_VAL_IDS if limit is None else COCO_VAL_IDS[:limit]
    for image_id in ids:
        url = f"https://images.cocodataset.org/val2017/{image_id}.jpg"
        path = out_dir / f"{image_id}.jpg"
        if path.exists() and path.stat().st_size > 0:
            continue
        print(f"download {url}")
        urllib.request.urlretrieve(url, path)


def source_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def clamp_box(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def crop_with_padding(image: Image.Image, box: list[float], padding: float) -> tuple[Image.Image, tuple[int, int, int, int]]:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    padded = [
        x1 - width * padding,
        y1 - height * padding,
        x2 + width * padding,
        y2 + height * padding,
    ]
    clamped = clamp_box(padded, image.width, image.height)
    return image.crop(clamped), clamped


class Dinov2GraspPredictor:
    def __init__(self, checkpoint_path: Path, model_name: str, device: str):
        self.device = device
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.encoder = torch.hub.load("facebookresearch/dinov2", model_name).to(device)
        self.encoder.eval()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.classes = list(checkpoint.get("classes", COARSE_CLASSES))
        self.head = GraspMLP(checkpoint["input_dim"], len(self.classes)).to(device)
        self.head.load_state_dict(checkpoint["model_state"])
        self.head.eval()

    def predict(self, image: Image.Image) -> dict[str, float]:
        pixel_values = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.encoder(pixel_values)
            scores = torch.sigmoid(self.head(features)).squeeze(0).cpu().numpy()
        return {name: float(scores[index]) for index, name in enumerate(self.classes)}


def draw_annotation(image: Image.Image, row: dict) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = row["bbox_xyxy"]
    label = f"{row['detected_name']} -> {row['predicted_grip']} {row['predicted_score']:.2f}"
    draw.rectangle((x1, y1, x2, y2), outline=(0, 200, 120), width=4)
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((x1, y1), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    label_y = max(0, y1 - text_h - 8)
    draw.rectangle((x1, label_y, x1 + text_w + 8, label_y + text_h + 6), fill=(0, 0, 0))
    draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255), font=font)
    return annotated


def score_bar(name: str, value: float) -> str:
    return f"""
    <div class="bar-row">
      <span>{html.escape(name)}</span>
      <div class="bar"><i style="width:{max(0.0, min(1.0, value)) * 100:.1f}%"></i></div>
      <b>{value:.2f}</b>
    </div>
    """


def write_gallery(rows: list[dict], out_dir: Path, source: Path) -> None:
    cards = []
    for row in rows:
        top_scores = sorted(row["scores"].items(), key=lambda item: item[1], reverse=True)[:5]
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure><img src="{html.escape(row['original_rel'])}" alt="original"><figcaption>original</figcaption></figure>
                <figure><img src="{html.escape(row['annotated_rel'])}" alt="annotated"><figcaption>detection + predicted grasp</figcaption></figure>
                <figure><img src="{html.escape(row['crop_rel'])}" alt="crop"><figcaption>crop sent to DINOv2</figcaption></figure>
              </div>
              <h2>{html.escape(row['detected_name'])}</h2>
              <p><strong>Predicted grip:</strong> {html.escape(row['predicted_grip'])}</p>
              <p><strong>Detector confidence:</strong> {row['detection_confidence']:.3f}</p>
              <div class="scores">{''.join(score_bar(name, value) for name, value in top_scores)}</div>
            </article>
            """
        )

    distribution = pd.Series([row["predicted_grip"] for row in rows]).value_counts().to_dict()
    distribution_items = "".join(f"<li>{html.escape(k)}: {v}</li>" for k, v in distribution.items())
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>External COCO DINOv2 Grasp Demo</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f6f6f2; color: #1f2528; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ color: #5d666b; margin: 0 0 16px; max-width: 980px; line-height: 1.4; }}
    .summary {{ display: flex; flex-wrap: wrap; gap: 18px; margin: 0 0 18px; font-size: 13px; }}
    .summary ul {{ margin: 0; padding-left: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 14px; }}
    .card {{ background: #fff; border: 1px solid #d6d8d2; border-radius: 6px; padding: 12px; }}
    .media {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: 210px; object-fit: contain; background: #111; border-radius: 4px; }}
    figcaption {{ color: #667; font-size: 12px; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; }}
    .scores {{ margin-top: 8px; display: grid; gap: 5px; }}
    .bar-row {{ display: grid; grid-template-columns: 160px 1fr 36px; gap: 8px; align-items: center; font-size: 12px; }}
    .bar {{ height: 8px; background: #e6e6df; border-radius: 99px; overflow: hidden; }}
    .bar i {{ display: block; height: 100%; background: #1c8b6b; }}
  </style>
</head>
<body>
  <h1>External COCO DINOv2 Grasp Demo</h1>
  <p class="subtle">This gallery uses external COCO validation images. YOLO proposes a graspable object crop, then the crop-only DINOv2 grasp head predicts the taxonomy class. No YCB object-name prior is used for the grip prediction.</p>
  <div class="summary">
    <div><strong>Source:</strong> {html.escape(str(source))}</div>
    <div><strong>Examples:</strong> {len(rows)}</div>
    <div><strong>Predicted grip counts:</strong><ul>{distribution_items}</ul></div>
  </div>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def write_report(rows: list[dict], out_dir: Path, source: Path, checkpoint: Path) -> None:
    frame = pd.DataFrame(rows)
    grip_counts = frame["predicted_grip"].value_counts().to_dict() if len(frame) else {}
    detection_counts = frame["detected_name"].value_counts().to_dict() if len(frame) else {}
    grip_lines = "\n".join(f"- `{name}`: {count}" for name, count in grip_counts.items())
    detection_lines = "\n".join(f"- `{name}`: {count}" for name, count in detection_counts.items())
    report = f"""# External COCO DINOv2 Grasp Demo

- Gallery: `index.html`
- Predictions CSV: `predictions.csv`
- Source images: `{source}`
- DINOv2 grasp checkpoint: `{checkpoint}`
- Number of selected examples: {len(rows)}

This demo uses external COCO validation images. YOLO is used only to propose object crops; the grasp prediction comes from the crop-only DINOv2 grasp MLP, without a YCB object-name prior.

## Predicted Grip Counts

{grip_lines}

## Detected Object Counts

{detection_lines}

## Caveats

- These are weak-label model predictions, not hand-labeled external ground truth.
- The detector is COCO-trained, so the crop proposal quality depends on COCO categories.
- A strong `prismatic_grasp` bias is still visible here, which is consistent with the current training-label imbalance.
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a small external-image DINOv2 grasp prediction gallery.")
    parser.add_argument("--source", type=Path, default=Path("data/external_coco_val2017_demo"))
    parser.add_argument("--download-coco", action="store_true")
    parser.add_argument("--download-limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demos/external_coco_dinov2_taxonomy9_v1"))
    parser.add_argument("--detector", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_taxonomy9_heldout_objects_unweighted/best.pt"))
    parser.add_argument("--dinov2-model-name", default="dinov2_vits14")
    parser.add_argument("--target-count", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.download_coco:
        download_coco_val_images(args.source, args.download_limit)

    from ultralytics import YOLO

    detector = YOLO(str(args.detector))
    predictor = Dinov2GraspPredictor(args.checkpoint, args.dinov2_model_name, args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    original_dir = args.out_dir / "originals"
    annotated_dir = args.out_dir / "annotated"
    crop_dir = args.out_dir / "crops"
    for directory in [original_dir, annotated_dir, crop_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    candidates = []
    for image_path in source_images(args.source):
        image = Image.open(image_path).convert("RGB")
        results = detector.predict(str(image_path), imgsz=args.imgsz, conf=args.conf, verbose=False)
        result = results[0]
        if result.boxes is None:
            continue
        for box in result.boxes:
            detected_name = str(detector.names[int(box.cls.item())])
            if detected_name not in GRASPABLE_COCO_CLASSES:
                continue
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = clamp_box(box.xyxy[0].tolist(), image.width, image.height)
            area = (x2 - x1) * (y2 - y1)
            if area < 24 * 24:
                continue
            candidates.append(
                {
                    "image_path": image_path,
                    "detected_name": detected_name,
                    "detection_confidence": confidence,
                    "bbox_xyxy_raw": [float(v) for v in box.xyxy[0].tolist()],
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "area": area,
                }
            )

    candidates = sorted(candidates, key=lambda item: (-item["detection_confidence"], -item["area"]))
    selected = []
    used_classes = set()
    used_images = set()
    for candidate in candidates:
        if candidate["detected_name"] in used_classes or candidate["image_path"] in used_images:
            continue
        selected.append(candidate)
        used_classes.add(candidate["detected_name"])
        used_images.add(candidate["image_path"])
        if len(selected) >= args.target_count:
            break
    for candidate in candidates:
        if len(selected) >= args.target_count:
            break
        if candidate["image_path"] in used_images:
            continue
        selected.append(candidate)
        used_images.add(candidate["image_path"])

    rows = []
    for index, candidate in enumerate(selected):
        image_path = candidate["image_path"]
        image = Image.open(image_path).convert("RGB")
        crop, padded_box = crop_with_padding(image, candidate["bbox_xyxy_raw"], args.crop_padding)
        scores = predictor.predict(crop)
        predicted_grip, predicted_score = max(scores.items(), key=lambda item: item[1])

        original_path = original_dir / f"{index:04d}_{image_path.name}"
        crop_path = crop_dir / f"{index:04d}_{image_path.stem}_{candidate['detected_name'].replace(' ', '_')}.png"
        annotated_path = annotated_dir / f"{index:04d}_{image_path.stem}_annotated.png"
        shutil.copy2(image_path, original_path)
        crop.save(crop_path)

        row = {
            **candidate,
            "bbox_xyxy": list(padded_box),
            "predicted_grip": predicted_grip,
            "predicted_score": float(predicted_score),
            "scores": scores,
            "original_path": str(original_path),
            "crop_path": str(crop_path),
            "annotated_path": str(annotated_path),
            "original_rel": str(original_path.relative_to(args.out_dir)).replace("\\", "/"),
            "crop_rel": str(crop_path.relative_to(args.out_dir)).replace("\\", "/"),
            "annotated_rel": str(annotated_path.relative_to(args.out_dir)).replace("\\", "/"),
            "stamp": time(),
        }
        draw_annotation(image, row).save(annotated_path)
        rows.append(row)

    rows_for_disk = []
    for row in rows:
        serialized = row.copy()
        serialized["image_path"] = str(serialized["image_path"])
        rows_for_disk.append(serialized)
    (args.out_dir / "predictions.json").write_text(json.dumps(rows_for_disk, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "image_path": row["image_path"],
                "detected_name": row["detected_name"],
                "detection_confidence": row["detection_confidence"],
                "bbox_xyxy": json.dumps(row["bbox_xyxy"]),
                "predicted_grip": row["predicted_grip"],
                "predicted_score": row["predicted_score"],
                "scores": json.dumps(row["scores"], sort_keys=True),
            }
            for row in rows_for_disk
        ]
    ).to_csv(args.out_dir / "predictions.csv", index=False)
    write_gallery(rows_for_disk, args.out_dir, args.source)
    write_report(rows_for_disk, args.out_dir, args.source, args.checkpoint)
    print(f"Wrote {len(rows)} examples to {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
