import pandas as pd

from src.datasets.grasp_crops import split_crop_manifest
from src.taxonomy.mapping import COARSE_CLASSES
from scripts.create_manual_label_pack import select_samples, write_label_csv


def test_split_crop_manifest_uses_scene_ids():
    frame = pd.DataFrame(
        {
            "scene_id": ["000048", "000058", "59"],
            "crop_path": ["a.png", "b.png", "c.png"],
            **{name: [1, 0, 0] if name == "power_grasp" else [0, 0, 0] for name in COARSE_CLASSES},
        }
    )

    train, val = split_crop_manifest(frame)

    assert list(train["scene_id"]) == ["000048"]
    assert list(val["scene_id"]) == ["000058", "59"]


def test_manual_label_csv_preserves_source_crop_path(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "label_id": "0000_demo",
                "label_image_path": "pack/images/0000_demo.png",
                "crop_path": "outputs/crops/source.png",
                "object_name": "demo",
                "object_id": "ycb_object_00",
                "scene_id": "000048",
                "image_id": 1,
                "instance_id": 0,
                **{name: 1.0 if name == "power_grasp" else 0.0 for name in COARSE_CLASSES},
            }
        ]
    )
    path = tmp_path / "labels.csv"

    write_label_csv(frame, path)
    labels = pd.read_csv(path)

    assert labels.loc[0, "source_crop_path"] == "outputs/crops/source.png"
    assert pd.isna(labels.loc[0, "power_grasp"])


def test_disagreement_selection_keeps_highest_per_object():
    rows = []
    for object_name in ["a", "b"]:
        for index, score in enumerate([0.1, 2.5, 0.8]):
            rows.append(
                {
                    "object_name": object_name,
                    "scene_id": "000001",
                    "image_id": index,
                    "instance_id": index,
                    "crop_path": f"{object_name}_{index}.png",
                    "disagreement_l1": score,
                }
            )
    frame = pd.DataFrame(rows)

    selected = select_samples(frame, "disagreement", per_object=1, max_total=10, seed=7)

    assert list(selected["crop_path"]) == ["a_1.png", "b_1.png"]
