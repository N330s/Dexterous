from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.taxonomy.mapping import COARSE_CLASSES


BOP_YCBV_OBJECTS = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}

BOP_TO_GANHAND_OBJECT_INDEX = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    7: 6,
    8: 7,
    9: 8,
    10: 9,
    11: 17,
    12: 18,
    13: 20,
    14: 21,
    15: 30,
    16: 31,
    17: 32,
    18: 34,
    19: 40,
    20: 41,
    21: 49,
}


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ganhand_object_id_from_bop(bop_obj_id: int) -> str:
    return f"ycb_object_{BOP_TO_GANHAND_OBJECT_INDEX[bop_obj_id]:02d}"


def build_bop_ycbv_index(
    test_root: str | Path,
    priors_path: str | Path | None = None,
    min_visible_pixels: int = 1,
) -> pd.DataFrame:
    test_root = Path(test_root)
    priors = load_json(priors_path) if priors_path else {}
    rows = []

    for scene_dir in sorted(path for path in test_root.iterdir() if path.is_dir()):
        scene_id = scene_dir.name
        scene_gt = load_json(scene_dir / "scene_gt.json")
        scene_gt_info = load_json(scene_dir / "scene_gt_info.json")

        for image_key, instances in scene_gt.items():
            image_id = int(image_key)
            rgb_path = scene_dir / "rgb" / f"{image_id:06d}.png"
            info_instances = scene_gt_info[image_key]
            for instance_id, instance in enumerate(instances):
                info = info_instances[instance_id]
                px_count_visib = int(info.get("px_count_visib", 0))
                if px_count_visib < min_visible_pixels:
                    continue

                bop_obj_id = int(instance["obj_id"])
                ycb_object_id = ganhand_object_id_from_bop(bop_obj_id)
                prior = priors.get(ycb_object_id, {})
                bbox = info.get("bbox_visib") or info.get("bbox_obj")
                mask_path = scene_dir / "mask_visib" / f"{image_id:06d}_{instance_id:06d}.png"
                row = {
                    "scene_id": scene_id,
                    "image_id": image_id,
                    "instance_id": instance_id,
                    "bop_obj_id": bop_obj_id,
                    "object_name": BOP_YCBV_OBJECTS[bop_obj_id],
                    "object_id": ycb_object_id,
                    "rgb_path": str(rgb_path),
                    "mask_path": str(mask_path),
                    "bbox_x": int(bbox[0]),
                    "bbox_y": int(bbox[1]),
                    "bbox_w": int(bbox[2]),
                    "bbox_h": int(bbox[3]),
                    "px_count_visib": px_count_visib,
                }
                row.update({name: float(prior.get(name, 0.0)) for name in COARSE_CLASSES})
                rows.append(row)

    return pd.DataFrame(rows)
