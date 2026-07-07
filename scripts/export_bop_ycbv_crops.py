from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def padded_box(x: int, y: int, width: int, height: int, image_width: int, image_height: int, pad: float):
    pad_x = int(round(width * pad))
    pad_y = int(round(height * pad))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(image_width, x + width + pad_x)
    bottom = min(image_height, y + height + pad_y)
    return left, top, right, bottom


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RGB object crops from BOP YCB-V bboxes.")
    parser.add_argument("--instances", type=Path, default=Path("outputs/reports/bop_ycbv_instances.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/crops/bop_ycbv"))
    parser.add_argument("--pad", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/reports/bop_ycbv_crops.csv"))
    args = parser.parse_args()

    instances = pd.read_csv(args.instances, dtype={"scene_id": str})
    if args.limit is not None:
        instances = instances.head(args.limit)

    rows = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for _, row in instances.iterrows():
        image = Image.open(row["rgb_path"]).convert("RGB")
        box = padded_box(
            int(row["bbox_x"]),
            int(row["bbox_y"]),
            int(row["bbox_w"]),
            int(row["bbox_h"]),
            image.width,
            image.height,
            args.pad,
        )
        crop = image.crop(box)
        crop_name = (
            f"{str(row['scene_id']).zfill(6)}_{int(row['image_id']):06d}_"
            f"{int(row['instance_id']):06d}_{row['object_name']}.png"
        )
        crop_path = args.out_dir / crop_name
        crop.save(crop_path)
        item = row.to_dict()
        item["crop_path"] = str(crop_path)
        rows.append(item)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.manifest, index=False)
    print(f"Wrote {len(rows)} crops to {args.out_dir}")
    print(f"Wrote crop manifest to {args.manifest}")


if __name__ == "__main__":
    main()
