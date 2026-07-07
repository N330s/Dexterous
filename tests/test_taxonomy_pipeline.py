import pandas as pd

from src.baselines.object_prior import ObjectPriorBaseline, evaluate_object_prior
from src.datasets.bop_ycbv import ganhand_object_id_from_bop
from src.datasets.ycb_affordance import normalize_annotation_table, object_prior_table
from src.taxonomy.mapping import distribution_from_labels, map_fine_label
from src.taxonomy.rh56e2_templates import select_template


def test_fine_labels_map_to_coarse_classes():
    assert map_fine_label("Large Diameter") == "prismatic_grasp"
    assert map_fine_label("Medium Wrap") == "medium_wrap_grasp"
    assert map_fine_label("Tripod") == "tripod_grasp"
    assert map_fine_label("Tip Pinch") == "precision_grasp"
    assert map_fine_label("Key grasp") == "thumb_multi_finger_grasp"
    assert map_fine_label("Spherical") == "sphere_grasp"
    assert map_fine_label("Light Tool") == "light_tool_grasp"
    assert map_fine_label("taxonomy_id_1") == "prismatic_grasp"
    assert map_fine_label("taxonomy_id_14") == "tripod_grasp"


def test_distribution_from_weighted_labels():
    distribution = distribution_from_labels(
        ["large_diameter", "tripod", "tip_pinch"],
        [7, 2, 1],
    )

    assert distribution["prismatic_grasp"] == 0.7
    assert distribution["tripod_grasp"] == 0.2
    assert distribution["precision_grasp"] == 0.1


def test_annotation_normalization_and_object_prior():
    raw = pd.DataFrame(
        {
            "object_name": ["bottle", "bottle", "card"],
            "grasp_type": ["Large Diameter", "Tripod", "Key"],
            "count": [8, 2, 5],
        }
    )

    labels = normalize_annotation_table(raw)
    priors = object_prior_table(labels).set_index("object_id")

    assert priors.loc["bottle", "prismatic_grasp"] == 0.8
    assert priors.loc["bottle", "tripod_grasp"] == 0.2
    assert priors.loc["card", "thumb_multi_finger_grasp"] == 1.0


def test_template_selection_uses_highest_available_probability():
    selected = select_template(
        {"power_grasp": 0.2, "tripod_grasp": 0.6, "precision_grasp": 0.1},
        templates={"power_grasp": {}, "tripod_grasp": {}, "precision_grasp": {}},
    )

    assert selected == "tripod_grasp"


def test_object_prior_baseline_predicts_and_evaluates(tmp_path):
    labels = pd.DataFrame(
        {
            "object_id": ["bottle", "bottle", "ball"],
            "coarse_label": ["prismatic_grasp", "tripod_grasp", "sphere_grasp"],
        }
    )
    labels_path = tmp_path / "labels.csv"
    labels.to_csv(labels_path, index=False)

    baseline = ObjectPriorBaseline(
        {
            "bottle": {
                "power_grasp": 0.0,
                "precision_grasp": 0.0,
                "circular_grasp": 0.0,
                "prismatic_grasp": 0.8,
                "medium_wrap_grasp": 0.0,
                "sphere_grasp": 0.0,
                "tripod_grasp": 0.2,
                "thumb_multi_finger_grasp": 0.0,
                "light_tool_grasp": 0.0,
            },
            "ball": {
                "power_grasp": 0.0,
                "precision_grasp": 0.0,
                "circular_grasp": 0.0,
                "prismatic_grasp": 0.0,
                "medium_wrap_grasp": 0.0,
                "sphere_grasp": 1.0,
                "tripod_grasp": 0.0,
                "thumb_multi_finger_grasp": 0.0,
                "light_tool_grasp": 0.0,
            },
        }
    )

    prediction = baseline.predict_with_template("bottle")
    metrics = evaluate_object_prior(baseline, labels_path)

    assert prediction["selected_template"] == "prismatic_grasp"
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["top2_accuracy"] == 1.0


def test_bop_object_ids_map_to_ganhand_object_ids():
    assert ganhand_object_id_from_bop(1) == "ycb_object_00"
    assert ganhand_object_id_from_bop(14) == "ycb_object_21"
    assert ganhand_object_id_from_bop(21) == "ycb_object_49"
