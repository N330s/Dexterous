from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline  # noqa: E402
from src.datasets.bop_ycbv import BOP_YCBV_OBJECTS, ganhand_object_id_from_bop  # noqa: E402
from src.taxonomy.rh56e2_templates import select_template  # noqa: E402


def source_images(source: Path, limit: int | None = None) -> list[Path]:
    if source.is_file():
        return [source]
    images = sorted(
        path
        for path in source.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    return images[:limit] if limit is not None else images


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO detections and attach grasp priors/template selections."
    )
    parser.add_argument("--model", type=Path, default=Path("outputs/yolo/ycbv_bop19_smoke_abs/weights/best.pt"))
    parser.add_argument("--source", type=Path, default=Path("data/processed/yolo_ycbv_bop19_split/images/val"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/predictions/yolo_grasps"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    from ultralytics import YOLO

    args.out_dir.mkdir(parents=True, exist_ok=True)
    crop_dir = args.out_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    baseline = ObjectPriorBaseline.from_json(args.priors)
    model = YOLO(str(args.model))

    rows = []
    for image_path in source_images(args.source, args.limit):
        image = Image.open(image_path).convert("RGB")
        results = model.predict(str(image_path), imgsz=args.imgsz, conf=args.conf, verbose=False)
        result = results[0]
        if result.boxes is None:
            continue

        for detection_index, box in enumerate(result.boxes):
            class_index = int(box.cls.item())
            bop_obj_id = class_index + 1
            if bop_obj_id not in BOP_YCBV_OBJECTS:
                continue

            object_id = ganhand_object_id_from_bop(bop_obj_id)
            probabilities = baseline.predict(object_id)
            selected_template = select_template(probabilities)
            x1, y1, x2, y2 = [int(round(value)) for value in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.width, x2), min(image.height, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop_path = crop_dir / f"{image_path.stem}_{detection_index:03d}_{BOP_YCBV_OBJECTS[bop_obj_id]}.png"
            image.crop((x1, y1, x2, y2)).save(crop_path)

            row = {
                "image_path": str(image_path),
                "crop_path": str(crop_path),
                "detection_index": detection_index,
                "confidence": float(box.conf.item()),
                "bop_obj_id": bop_obj_id,
                "object_name": BOP_YCBV_OBJECTS[bop_obj_id],
                "object_id": object_id,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "selected_template": selected_template,
            }
            row.update(probabilities)
            rows.append(row)

    predictions = pd.DataFrame(rows)
    csv_path = args.out_dir / "predictions.csv"
    json_path = args.out_dir / "predictions.json"
    predictions.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} detections to {csv_path}")
    print(f"Wrote crops to {crop_dir}")


if __name__ == "__main__":
    main()
