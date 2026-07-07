import numpy as np
import pandas as pd

from scripts.train_heldout_object_grasp_mlp import class_pos_weight, object_holdout_mask


def test_object_holdout_mask_uses_object_names():
    metadata = pd.DataFrame({"object_name": ["mug", "banana", "mug", "scissors"]})

    mask = object_holdout_mask(metadata, ["banana", "scissors"])

    assert mask.tolist() == [False, True, False, True]


def test_class_pos_weight_caps_rare_classes():
    targets = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    weights = class_pos_weight(targets, cap=5.0)

    assert weights[0] == 1.0
    assert weights[1] == 5.0
    assert weights[2] == 5.0
