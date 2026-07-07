from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.bop_ycbv import BOP_YCBV_OBJECTS  # noqa: E402


def yolo_line(row, image_width: int, image_height: int) -> str:
    class_id = int(row["bop_obj_id"]) - 1
    x_center = (float(row["bbox_x"]) + float(row["bbox_w"]) / 2.0) / image_width
    y_center = (float(row["bbox_y"]) + float(row["bbox_h"]) / 2.0) / image_height
    width = float(row["bbox_w"]) / image_width
    height = float(row["bbox_h"]) / image_height
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BOP YCB-V annotations in YOLO detection format.")
    parser.add_argument("--instances", type=Path, default=Path("outputs/reports/bop_ycbv_instances.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/yolo_ycbv_bop19"))
    parser.add_argument("--val-scenes", default="000058,000059")
    args = parser.parse_args()

    instances = pd.read_csv(args.instances, dtype={"scene_id": str})
    val_scenes = {scene.strip().zfill(6) for scene in args.val_scenes.split(",") if scene.strip()}

    image_rows = []
    for rgb_path, group in instances.groupby("rgb_path"):
        source = Path(rgb_path)
        scene_id = str(group.iloc[0]["scene_id"]).zfill(6)
        split = "val" if scene_id in val_scenes else "train"
        image_id = int(group.iloc[0]["image_id"])
        images_dir = args.out_dir / "images" / split
        labels_dir = args.out_dir / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        target_name = f"{scene_id}_{image_id:06d}{source.suffix.lower()}"
        target_image = images_dir / target_name
        shutil.copy2(source, target_image)

        with Image.open(source) as image:
            width, height = image.size

        lines = [yolo_line(row, width, height) for _, row in group.iterrows()]
        (labels_dir / f"{Path(target_name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        image_rows.append(
            {"source": str(source), "image": str(target_image), "split": split, "num_instances": len(group)}
        )

    names = [BOP_YCBV_OBJECTS[index] for index in sorted(BOP_YCBV_OBJECTS)]
    data_yaml = {
        "path": str(args.out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(names)},
    }
    (args.out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    pd.DataFrame(image_rows).to_csv(args.out_dir / "images.csv", index=False)
    counts = pd.DataFrame(image_rows)["split"].value_counts().to_dict()
    print(f"Wrote {len(image_rows)} images and YOLO labels to {args.out_dir}: {counts}")
    print(f"Wrote dataset YAML to {args.out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
