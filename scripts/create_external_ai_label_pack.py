from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys
import urllib.request
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from collections import Counter, defaultdict
from pathlib import Path
from time import time

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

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

COMMONS_QUERIES = [
    "banana fruit isolated",
    "apple fruit",
    "orange fruit",
    "bottle object",
    "coffee mug",
    "bowl object",
    "spoon utensil",
    "fork utensil",
    "knife utensil",
    "scissors tool",
    "toothbrush object",
    "tennis racket",
    "baseball bat",
    "umbrella object",
    "mobile phone object",
    "remote control object",
    "book object",
    "laptop computer",
    "suitcase object",
    "handbag object",
    "vase object",
    "wine glass",
    "sports ball",
    "frisbee disc",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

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

AFFORDANCE_RULES = {
    "apple": ("sphere_grasp", ["power_grasp", "tripod_grasp"], 0.85, "round fruit; enveloping spherical grasp is natural"),
    "orange": ("sphere_grasp", ["power_grasp", "tripod_grasp"], 0.85, "round fruit; enveloping spherical grasp is natural"),
    "sports ball": ("sphere_grasp", ["power_grasp"], 0.85, "ball-like object"),
    "banana": ("thumb_multi_finger_grasp", ["prismatic_grasp", "medium_wrap_grasp"], 0.65, "curved elongated object; thumb opposed to fingers is plausible"),
    "bottle": ("medium_wrap_grasp", ["prismatic_grasp", "power_grasp"], 0.8, "cylindrical body suited to wrap grasp"),
    "cup": ("medium_wrap_grasp", ["circular_grasp", "prismatic_grasp"], 0.75, "cup body/rim object; handle may be hidden"),
    "wine glass": ("medium_wrap_grasp", ["circular_grasp", "precision_grasp"], 0.65, "stem/cup object; visible grasp target may vary"),
    "vase": ("medium_wrap_grasp", ["prismatic_grasp", "circular_grasp"], 0.75, "cylindrical or rounded body"),
    "bowl": ("circular_grasp", ["sphere_grasp", "medium_wrap_grasp"], 0.75, "rim/circular object"),
    "frisbee": ("circular_grasp", ["precision_grasp"], 0.8, "disk-like object"),
    "baseball bat": ("power_grasp", ["medium_wrap_grasp", "light_tool_grasp"], 0.85, "long handle object"),
    "tennis racket": ("power_grasp", ["light_tool_grasp", "medium_wrap_grasp"], 0.8, "handled tool-like object"),
    "umbrella": ("power_grasp", ["light_tool_grasp", "medium_wrap_grasp"], 0.8, "handled object"),
    "toothbrush": ("light_tool_grasp", ["precision_grasp"], 0.85, "small light handle/tool"),
    "fork": ("light_tool_grasp", ["precision_grasp"], 0.85, "small light utensil handle"),
    "knife": ("light_tool_grasp", ["power_grasp"], 0.85, "tool handle object"),
    "spoon": ("light_tool_grasp", ["precision_grasp"], 0.85, "small light utensil handle"),
    "scissors": ("light_tool_grasp", ["precision_grasp", "thumb_multi_finger_grasp"], 0.7, "handled tool; use grasp depends on finger holes"),
    "cell phone": ("thumb_multi_finger_grasp", ["precision_grasp", "prismatic_grasp"], 0.75, "flat rectangular object often held against thumb"),
    "remote": ("thumb_multi_finger_grasp", ["precision_grasp", "prismatic_grasp"], 0.75, "small rectangular handheld object"),
    "mouse": ("thumb_multi_finger_grasp", ["precision_grasp"], 0.65, "hand-sized object with thumb/finger opposition"),
    "book": ("prismatic_grasp", ["precision_grasp", "thumb_multi_finger_grasp"], 0.75, "flat prismatic object"),
    "keyboard": ("prismatic_grasp", ["power_grasp"], 0.65, "large flat rectangular object"),
    "laptop": ("prismatic_grasp", ["power_grasp"], 0.65, "large flat rectangular object"),
    "suitcase": ("power_grasp", ["prismatic_grasp"], 0.65, "large object; handle visibility affects correct grasp"),
    "handbag": ("power_grasp", ["prismatic_grasp"], 0.65, "bag or handle grasp depends on visible handle"),
    "backpack": ("power_grasp", ["prismatic_grasp"], 0.65, "bag or strap grasp depends on visible handle"),
    "skateboard": ("power_grasp", ["prismatic_grasp"], 0.6, "large elongated object; grasp target is ambiguous"),
    "surfboard": ("power_grasp", ["prismatic_grasp"], 0.6, "large elongated object; grasp target is ambiguous"),
    "tie": ("precision_grasp", ["thumb_multi_finger_grasp"], 0.55, "thin deformable object; label is uncertain"),
    "baseball glove": ("power_grasp", ["thumb_multi_finger_grasp"], 0.55, "deformable object; label is uncertain"),
}


def download_coco_val_images(out_dir: Path, limit: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = COCO_VAL_IDS if limit is None else COCO_VAL_IDS[:limit]
    for image_id in ids:
        path = out_dir / f"{image_id}.jpg"
        if path.exists() and path.stat().st_size > 0:
            continue
        url = f"https://images.cocodataset.org/val2017/{image_id}.jpg"
        print(f"download {url}")
        urllib.request.urlretrieve(url, path)


def safe_stem(text: str) -> str:
    safe = "".join(char if char.isalnum() else "_" for char in text.lower())
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")[:90] or "image"


def download_commons_images(out_dir: Path, per_query: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = []
    for query in COMMONS_QUERIES:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": query,
            "gsrlimit": max(per_query * 4, 10),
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
            if not url or mime not in {"image/jpeg", "image/png"}:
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
                except Exception as exc:  # pragma: no cover - network/file edge cases
                    print(f"skip {url}: {exc}")
                    if isinstance(exc, HTTPError) and exc.code == 429:
                        break
                    continue
            metadata.append({"query": query, "title": title, "url": url, "path": str(path), "mime": mime})
            if downloaded >= per_query:
                break
    if metadata:
        pd.DataFrame(metadata).to_csv(out_dir / "commons_downloads.csv", index=False)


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
    padded = [x1 - width * padding, y1 - height * padding, x2 + width * padding, y2 + height * padding]
    clamped = clamp_box(padded, image.width, image.height)
    return image.crop(clamped), clamped


def suggested_label(detected_name: str, bbox: tuple[int, int, int, int], image_size: tuple[int, int]) -> dict:
    primary, secondary, confidence, note = AFFORDANCE_RULES.get(
        detected_name,
        ("prismatic_grasp", ["power_grasp"], 0.45, "fallback label; review required"),
    )
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    image_area = max(1, image_size[0] * image_size[1])
    crop_area_ratio = (width * height) / image_area

    if crop_area_ratio < 0.015:
        confidence = min(confidence, 0.55)
        note += "; small crop lowers confidence"
    if detected_name in {"handbag", "backpack", "suitcase", "wine glass", "tie", "skateboard", "surfboard"}:
        confidence = min(confidence, 0.65)

    values = {name: 0.0 for name in COARSE_CLASSES}
    values[primary] = 1.0
    for name in secondary:
        values[name] = max(values[name], 0.5)
    return {
        "primary_grasp": primary,
        "secondary_grasps": secondary,
        "label_confidence": confidence,
        "label_note": note,
        "label_values": values,
    }


def draw_annotation(image: Image.Image, bbox: tuple[int, int, int, int], title: str) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = bbox
    draw.rectangle((x1, y1, x2, y2), outline=(0, 180, 120), width=4)
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((x1, y1), title, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    label_y = max(0, y1 - text_h - 8)
    draw.rectangle((x1, label_y, x1 + text_w + 8, label_y + text_h + 6), fill=(0, 0, 0))
    draw.text((x1 + 4, label_y + 3), title, fill=(255, 255, 255), font=font)
    return annotated


def collect_candidates(args) -> list[dict]:
    from ultralytics import YOLO

    detector = YOLO(str(args.detector))
    candidates = []
    for image_path in source_images(args.source):
        image = Image.open(image_path).convert("RGB")
        result = detector.predict(str(image_path), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        if result.boxes is None:
            continue
        for box in result.boxes:
            detected_name = str(detector.names[int(box.cls.item())])
            if detected_name not in GRASPABLE_COCO_CLASSES:
                continue
            raw_box = [float(value) for value in box.xyxy[0].tolist()]
            bbox = clamp_box(raw_box, image.width, image.height)
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1)
            if area < args.min_box_area:
                continue
            candidates.append(
                {
                    "image_path": image_path,
                    "detected_name": detected_name,
                    "detection_confidence": float(box.conf.item()),
                    "bbox_xyxy_raw": raw_box,
                    "bbox_xyxy": bbox,
                    "area": area,
                    "image_width": image.width,
                    "image_height": image.height,
                }
            )
    return candidates


def select_balanced(candidates: list[dict], target_count: int, per_class_cap: int) -> list[dict]:
    candidates = sorted(candidates, key=lambda item: (-item["detection_confidence"], -item["area"]))
    selected = []
    counts = Counter()
    used_image_class = set()

    for candidate in candidates:
        key = (candidate["image_path"], candidate["detected_name"])
        if key in used_image_class or counts[candidate["detected_name"]] >= per_class_cap:
            continue
        selected.append(candidate)
        counts[candidate["detected_name"]] += 1
        used_image_class.add(key)
        if len(selected) >= target_count:
            return selected

    for candidate in candidates:
        if len(selected) >= target_count:
            break
        if candidate in selected:
            continue
        selected.append(candidate)
    return selected


def write_gallery(rows: list[dict], out_dir: Path) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["primary_grasp"]].append(row)

    cards = []
    for row in rows:
        label_values = " ".join(f"{name}={row[name]:.1f}" for name in COARSE_CLASSES if row[name] > 0)
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure><img src="{html.escape(row['annotated_rel'])}" alt="annotated"><figcaption>source + crop box</figcaption></figure>
                <figure><img src="{html.escape(row['crop_rel'])}" alt="crop"><figcaption>crop to label</figcaption></figure>
              </div>
              <h2>{html.escape(row['detected_name'])}</h2>
              <p><strong>Suggested primary:</strong> {html.escape(row['primary_grasp'])}</p>
              <p><strong>Secondary:</strong> {html.escape(row['secondary_grasps'])}</p>
              <p><strong>Confidence:</strong> {row['label_confidence']:.2f}</p>
              <p><strong>Labels:</strong> {html.escape(label_values)}</p>
              <p class="note">{html.escape(row['label_note'])}</p>
            </article>
            """
        )

    counts = Counter(row["primary_grasp"] for row in rows)
    count_items = "".join(f"<li>{html.escape(name)}: {count}</li>" for name, count in counts.items())
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>External AI Visual Grasp Label Pack</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #202426; background: #f5f5f1; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ max-width: 980px; color: #5d666a; line-height: 1.45; margin: 0 0 16px; }}
    .summary {{ display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 18px; font-size: 13px; }}
    .summary ul {{ margin: 0; padding-left: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }}
    .card {{ background: white; border: 1px solid #d7d8d2; border-radius: 6px; padding: 12px; }}
    .media {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: 220px; object-fit: contain; background: #111; border-radius: 4px; }}
    figcaption {{ color: #687176; font-size: 12px; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; overflow-wrap: anywhere; }}
    .note {{ color: #586267; }}
  </style>
</head>
<body>
  <h1>External AI Visual Grasp Label Pack</h1>
  <p class="subtle">These are AI-assisted visual affordance labels intended for review. They are not robot-trial ground truth. Use <code>labels_to_review.csv</code> for corrections before treating them as validation or fine-tuning data.</p>
  <div class="summary">
    <div><strong>Examples:</strong> {len(rows)}</div>
    <div><strong>Primary label counts:</strong><ul>{count_items}</ul></div>
  </div>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def write_report(rows: list[dict], out_dir: Path, args) -> None:
    label_counts = Counter(row["primary_grasp"] for row in rows)
    object_counts = Counter(row["detected_name"] for row in rows)
    label_lines = "\n".join(f"- `{name}`: {count}" for name, count in label_counts.items())
    object_lines = "\n".join(f"- `{name}`: {count}" for name, count in object_counts.items())
    report = f"""# External AI Visual Grasp Label Pack

- Gallery: `index.html`
- Review labels: `labels_to_review.csv`
- Machine-readable labels: `labels_ai_visual.csv`
- Source images: `{args.source}`
- Detector: `{args.detector}`
- Number of crops: {len(rows)}
- Label source: `ai_visual_affordance_rule`

These labels are created from visual/object affordance rules and should be treated as reviewable pseudo-labels, not true ground truth. They are useful for a first external validation/fine-tuning loop because they are independent from the current DINOv2 grasp predictions.

## Primary Grasp Counts

{label_lines}

## Detected Object Counts

{object_lines}

## Recommended Workflow

1. Open `index.html` and inspect the crop plus suggested label.
2. Edit `labels_to_review.csv`: set bad labels to `0.0`, correct the primary class to `1.0`, and keep plausible secondary classes at `0.5`.
3. Save the corrected file as `labels_reviewed.csv`.
4. Use the reviewed labels as the external validation set before fine-tuning.
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an external AI-assisted grasp-label review pack.")
    parser.add_argument("--source", type=Path, default=Path("data/external_coco_val2017_demo"))
    parser.add_argument("--download-coco", action="store_true")
    parser.add_argument("--download-limit", type=int, default=None)
    parser.add_argument("--download-commons", action="store_true")
    parser.add_argument("--commons-per-query", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/manual_label_pack/external_ai_visual_v1"))
    parser.add_argument("--detector", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--target-count", type=int, default=80)
    parser.add_argument("--per-class-cap", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--min-box-area", type=int, default=24 * 24)
    args = parser.parse_args()

    if args.download_coco:
        download_coco_val_images(args.source, args.download_limit)
    if args.download_commons:
        download_commons_images(args.source, args.commons_per_query)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    crop_dir = args.out_dir / "crops"
    annotated_dir = args.out_dir / "annotated"
    source_dir = args.out_dir / "source_images"
    for directory in [crop_dir, annotated_dir, source_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    candidates = collect_candidates(args)
    selected = select_balanced(candidates, args.target_count, args.per_class_cap)

    rows = []
    for index, candidate in enumerate(selected):
        image_path = candidate["image_path"]
        image = Image.open(image_path).convert("RGB")
        crop, padded_box = crop_with_padding(image, candidate["bbox_xyxy_raw"], args.crop_padding)
        label = suggested_label(candidate["detected_name"], padded_box, image.size)

        safe_name = candidate["detected_name"].replace(" ", "_")
        source_path = source_dir / f"{index:04d}_{image_path.name}"
        crop_path = crop_dir / f"{index:04d}_{image_path.stem}_{safe_name}.png"
        annotated_path = annotated_dir / f"{index:04d}_{image_path.stem}_{safe_name}.png"
        shutil.copy2(image_path, source_path)
        crop.save(crop_path)
        draw_annotation(image, padded_box, f"{candidate['detected_name']} -> {label['primary_grasp']}").save(annotated_path)

        row = {
            "sample_id": f"external_ai_{index:04d}",
            "source_image_path": str(source_path),
            "original_image_path": str(image_path),
            "crop_path": str(crop_path),
            "annotated_path": str(annotated_path),
            "crop_rel": str(crop_path.relative_to(args.out_dir)).replace("\\", "/"),
            "annotated_rel": str(annotated_path.relative_to(args.out_dir)).replace("\\", "/"),
            "detected_name": candidate["detected_name"],
            "detection_confidence": candidate["detection_confidence"],
            "bbox_xyxy": json.dumps(list(padded_box)),
            "primary_grasp": label["primary_grasp"],
            "secondary_grasps": ",".join(label["secondary_grasps"]),
            "label_confidence": label["label_confidence"],
            "label_source": "ai_visual_affordance_rule",
            "label_note": label["label_note"],
            "review_status": "needs_review",
            "stamp": time(),
        }
        row.update(label["label_values"])
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "labels_ai_visual.csv", index=False)
    frame.to_csv(args.out_dir / "labels_to_review.csv", index=False)
    (args.out_dir / "labels_ai_visual.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    write_gallery(rows, args.out_dir)
    write_report(rows, args.out_dir, args)
    print(f"Wrote {len(rows)} AI-assisted visual labels to {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
