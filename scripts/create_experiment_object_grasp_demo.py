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
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

from scripts.create_external_dinov2_demo import GRASPABLE_COCO_CLASSES, clamp_box, crop_with_padding  # noqa: E402
from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


TARGET_QUERIES = [
    "ping pong ball",
    "table tennis ball",
    "wooden stick object",
    "dowel rod",
    "ballpoint pen",
    "marker pen",
    "smartphone object",
    "mobile phone object",
    "coffee mug object",
    "plastic bottle object",
    "toothbrush object",
    "spoon utensil",
    "fork utensil",
    "scissors tool",
    "small bowl object",
    "apple fruit",
    "orange fruit",
    "tennis ball object",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_stem(text: str) -> str:
    safe = "".join(char if char.isalnum() else "_" for char in text.lower())
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")[:90] or "image"


def download_commons_targets(out_dir: Path, per_query: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for query in TARGET_QUERIES:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": query,
            "gsrlimit": max(per_query * 5, 8),
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": "900",
        }
        api_url = "https://commons.wikimedia.org/w/api.php?" + urlencode(params)
        request = urllib.request.Request(api_url, headers={"User-Agent": "DexterousGraspResearch/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError) as exc:
            print(f"skip query {query}: {exc}")
            continue

        pages = payload.get("query", {}).get("pages", {})
        downloaded = 0
        for page in pages.values():
            info = page.get("imageinfo", [{}])[0]
            url = info.get("thumburl") or info.get("url")
            mime = info.get("mime", "")
            if not url or mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            suffix = ".png" if mime == "image/png" else ".jpg"
            title = page.get("title", "commons_image").removeprefix("File:")
            path = out_dir / f"{safe_stem(query)}_{downloaded:02d}_{safe_stem(title)}{suffix}"
            if path.exists() and path.stat().st_size > 0:
                downloaded += 1
            else:
                print(f"download {url}")
                try:
                    image_request = urllib.request.Request(url, headers={"User-Agent": "DexterousGraspResearch/0.1"})
                    with urllib.request.urlopen(image_request, timeout=60) as response:
                        path.write_bytes(response.read())
                    downloaded += 1
                except Exception as exc:  # pragma: no cover - network edge cases
                    print(f"skip {url}: {exc}")
                    if isinstance(exc, HTTPError) and exc.code == 429:
                        break
                    continue
            records.append({"query": query, "title": title, "url": url, "path": str(path)})
            if downloaded >= per_query:
                break
    if records:
        pd.DataFrame(records).to_csv(out_dir / "downloads.csv", index=False)


def source_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def infer_object_hint(path: Path) -> str:
    stem = path.stem.lower()
    for query in TARGET_QUERIES:
        if safe_stem(query) in stem:
            return query
    return path.stem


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
        hidden_dim = int(checkpoint["model_state"]["net.1.weight"].shape[0])
        self.head = GraspMLP(checkpoint["input_dim"], len(self.classes), hidden_dim=hidden_dim).to(device)
        self.head.load_state_dict(checkpoint["model_state"])
        self.head.eval()

    def predict(self, image: Image.Image) -> dict[str, float]:
        pixel_values = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.encoder(pixel_values)
            scores = torch.sigmoid(self.head(features)).squeeze(0).cpu().numpy()
        return {name: float(scores[index]) for index, name in enumerate(self.classes)}


def select_crop(image_path: Path, detector, conf: float, imgsz: int, padding: float) -> tuple[Image.Image, tuple[int, int, int, int], str, float, str]:
    image = Image.open(image_path).convert("RGB")
    results = detector.predict(str(image_path), imgsz=imgsz, conf=conf, verbose=False)
    candidates = []
    result = results[0]
    if result.boxes is not None:
        for box in result.boxes:
            detected_name = str(detector.names[int(box.cls.item())])
            if detected_name not in GRASPABLE_COCO_CLASSES:
                continue
            x1, y1, x2, y2 = clamp_box(box.xyxy[0].tolist(), image.width, image.height)
            area = (x2 - x1) * (y2 - y1)
            candidates.append((float(box.conf.item()), area, detected_name, [float(value) for value in box.xyxy[0].tolist()]))
    if candidates:
        confidence, _, detected_name, raw_box = sorted(candidates, reverse=True)[0]
        crop, padded_box = crop_with_padding(image, raw_box, padding)
        return crop, padded_box, detected_name, confidence, "detector_crop"

    return image.copy(), (0, 0, image.width, image.height), infer_object_hint(image_path), 0.0, "whole_image_fallback"


def draw_annotation(image: Image.Image, row: dict) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = row["bbox_xyxy"]
    label = f"{row['object_hint']} -> {row['predicted_grip']} {row['predicted_score']:.2f}"
    draw.rectangle((x1, y1, x2, y2), outline=(0, 190, 120), width=4)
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


def write_gallery(rows: list[dict], out_dir: Path, checkpoint: Path) -> None:
    cards = []
    for row in rows:
        top_scores = sorted(row["scores"].items(), key=lambda item: item[1], reverse=True)[:5]
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure><img src="{html.escape(row['original_rel'])}" alt="original"><figcaption>original</figcaption></figure>
                <figure><img src="{html.escape(row['annotated_rel'])}" alt="annotated"><figcaption>{html.escape(row['crop_mode'])}</figcaption></figure>
                <figure><img src="{html.escape(row['crop_rel'])}" alt="crop"><figcaption>model crop</figcaption></figure>
              </div>
              <h2>{html.escape(row['object_hint'])}</h2>
              <p><strong>Predicted grip:</strong> {html.escape(row['predicted_grip'])}</p>
              <p><strong>Crop mode:</strong> {html.escape(row['crop_mode'])}</p>
              <p><strong>Detector confidence:</strong> {row['detection_confidence']:.3f}</p>
              <div class="scores">{''.join(score_bar(name, value) for name, value in top_scores)}</div>
            </article>
            """
        )
    counts = pd.Series([row["predicted_grip"] for row in rows]).value_counts().to_dict()
    count_items = "".join(f"<li>{html.escape(name)}: {count}</li>" for name, count in counts.items())
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Experiment Object Grasp Demo</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f5f5f1; color: #202426; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ color: #5d666a; line-height: 1.45; max-width: 980px; margin: 0 0 16px; }}
    .summary {{ display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 18px; font-size: 13px; }}
    .summary ul {{ margin: 0; padding-left: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 14px; }}
    .card {{ background: white; border: 1px solid #d7d8d2; border-radius: 6px; padding: 12px; }}
    .media {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: 210px; object-fit: contain; background: #111; border-radius: 4px; }}
    figcaption {{ color: #687176; font-size: 12px; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; }}
    .scores {{ display: grid; gap: 5px; margin-top: 8px; }}
    .bar-row {{ display: grid; grid-template-columns: 160px 1fr 36px; gap: 8px; align-items: center; font-size: 12px; }}
    .bar {{ height: 8px; background: #e6e6df; border-radius: 99px; overflow: hidden; }}
    .bar i {{ display: block; height: 100%; background: #1c8b6b; }}
  </style>
</head>
<body>
  <h1>Experiment Object Grasp Demo</h1>
  <p class="subtle">Targeted simple-object images scored by the DINOv2 grasp head trained on AI-assisted visual labels. Detector crops are used when available; otherwise the whole image is sent to the model.</p>
  <div class="summary">
    <div><strong>Checkpoint:</strong> {html.escape(str(checkpoint))}</div>
    <div><strong>Examples:</strong> {len(rows)}</div>
    <div><strong>Predicted grip counts:</strong><ul>{count_items}</ul></div>
  </div>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def write_report(rows: list[dict], out_dir: Path, checkpoint: Path) -> None:
    frame = pd.DataFrame(rows)
    grip_counts = frame["predicted_grip"].value_counts().to_dict() if len(frame) else {}
    mode_counts = frame["crop_mode"].value_counts().to_dict() if len(frame) else {}
    grip_lines = "\n".join(f"- `{name}`: {count}" for name, count in grip_counts.items())
    mode_lines = "\n".join(f"- `{name}`: {count}" for name, count in mode_counts.items())
    report = f"""# Experiment Object Grasp Demo

- Gallery: `index.html`
- Predictions: `predictions.csv`
- Checkpoint: `{checkpoint}`
- Number of examples: {len(rows)}

This demo uses the DINOv2 grasp head trained on the external AI-assisted visual label pack. It is meant for human review, especially on likely experiment objects such as pingpong balls, sticks, pens, and phones.

## Predicted Grip Counts

{grip_lines}

## Crop Modes

{mode_lines}

## Caveat

This model is trained from pseudo-labels, not reviewed real-hand ground truth. Use the gallery to decide which predictions are plausible before using it for robot actions.
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a demo on likely experiment objects.")
    parser.add_argument("--source", type=Path, default=Path("data/experiment_object_demo_images_v1"))
    parser.add_argument("--download-targets", action="store_true")
    parser.add_argument("--per-query", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demos/experiment_objects_external_ai_dinov2_v1"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_external_ai_visual_v1/best.pt"))
    parser.add_argument("--detector", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--dinov2-model-name", default="dinov2_vits14")
    parser.add_argument("--target-count", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.download_targets:
        download_commons_targets(args.source, args.per_query)

    from ultralytics import YOLO

    detector = YOLO(str(args.detector))
    predictor = Dinov2GraspPredictor(args.checkpoint, args.dinov2_model_name, args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    original_dir = args.out_dir / "originals"
    annotated_dir = args.out_dir / "annotated"
    crop_dir = args.out_dir / "crops"
    for directory in [original_dir, annotated_dir, crop_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, image_path in enumerate(source_images(args.source)[: args.target_count]):
        image = Image.open(image_path).convert("RGB")
        crop, bbox, object_hint, confidence, crop_mode = select_crop(image_path, detector, args.conf, args.imgsz, args.crop_padding)
        scores = predictor.predict(crop)
        predicted_grip, predicted_score = max(scores.items(), key=lambda item: item[1])

        original_path = original_dir / f"{index:04d}_{image_path.name}"
        crop_path = crop_dir / f"{index:04d}_{safe_stem(object_hint)}.png"
        annotated_path = annotated_dir / f"{index:04d}_{image_path.stem}_annotated.png"
        shutil.copy2(image_path, original_path)
        crop.save(crop_path)

        row = {
            "image_path": str(image_path),
            "object_hint": object_hint,
            "detection_confidence": confidence,
            "crop_mode": crop_mode,
            "bbox_xyxy": list(bbox),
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
        rows_for_disk.append({**row, "scores": json.dumps(row["scores"], sort_keys=True), "bbox_xyxy": json.dumps(row["bbox_xyxy"])})
    pd.DataFrame(rows_for_disk).to_csv(args.out_dir / "predictions.csv", index=False)
    (args.out_dir / "predictions.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    write_gallery(rows, args.out_dir, args.checkpoint)
    write_report(rows, args.out_dir, args.checkpoint)
    print(f"Wrote {len(rows)} examples to {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
