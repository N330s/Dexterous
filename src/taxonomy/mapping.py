from __future__ import annotations

import re
from collections.abc import Iterable

COARSE_CLASSES = [
    "power_grasp",
    "precision_grasp",
    "circular_grasp",
    "prismatic_grasp",
    "medium_wrap_grasp",
    "sphere_grasp",
    "tripod_grasp",
    "thumb_multi_finger_grasp",
    "light_tool_grasp",
]

FINE_TO_COARSE = {
    "large_diameter": "prismatic_grasp",
    "small_diameter": "precision_grasp",
    "medium_wrap": "medium_wrap_grasp",
    "adducted_thumb": "thumb_multi_finger_grasp",
    "light_tool": "light_tool_grasp",
    "prismatic_4_finger": "prismatic_grasp",
    "prismatic_3_finger": "prismatic_grasp",
    "prismatic_2_finger": "prismatic_grasp",
    "palmar_pinch": "precision_grasp",
    "power_disk": "circular_grasp",
    "power_sphere": "sphere_grasp",
    "precision_disk": "circular_grasp",
    "precision_sphere": "sphere_grasp",
    "tripod": "tripod_grasp",
    "three_finger_precision": "tripod_grasp",
    "fixed_hook": "power_grasp",
    "lateral": "thumb_multi_finger_grasp",
    "lateral_pinch": "thumb_multi_finger_grasp",
    "key": "thumb_multi_finger_grasp",
    "index_finger_extension": "thumb_multi_finger_grasp",
    "extension_type": "thumb_multi_finger_grasp",
    "distal_type": "precision_grasp",
    "writing_tripod": "tripod_grasp",
    "tripod_variation": "tripod_grasp",
    "parallel_extension": "thumb_multi_finger_grasp",
    "adduction_grip": "thumb_multi_finger_grasp",
    "tip_pinch": "precision_grasp",
    "precision_pinch": "precision_grasp",
    "lateral_tripod": "tripod_grasp",
    "sphere_4_finger": "sphere_grasp",
    "quadpod": "tripod_grasp",
    "stick": "power_grasp",
    "palmar": "power_grasp",
    "ring": "thumb_multi_finger_grasp",
    "ventral": "power_grasp",
    "inferior_pincer": "precision_grasp",
    "spherical": "sphere_grasp",
    "sphere": "sphere_grasp",
    "spherical_enveloping": "sphere_grasp",
}

FEIX_ID_TO_NAME = {
    1: "large_diameter",
    2: "small_diameter",
    3: "medium_wrap",
    4: "adducted_thumb",
    5: "light_tool",
    6: "prismatic_4_finger",
    7: "prismatic_3_finger",
    8: "prismatic_2_finger",
    9: "palmar_pinch",
    10: "power_disk",
    11: "power_sphere",
    12: "precision_disk",
    13: "precision_sphere",
    14: "tripod",
    15: "fixed_hook",
    16: "lateral",
    17: "index_finger_extension",
    18: "extension_type",
    19: "distal_type",
    20: "writing_tripod",
    21: "tripod_variation",
    22: "parallel_extension",
    23: "adduction_grip",
    24: "tip_pinch",
    25: "lateral_tripod",
    26: "sphere_4_finger",
    27: "quadpod",
    28: "stick",
    29: "palmar",
    30: "ring",
    31: "ventral",
    32: "inferior_pincer",
    33: "unknown_33",
}

FEIX_ID_TO_COARSE = {
    1: "prismatic_grasp",
    2: "precision_grasp",
    3: "medium_wrap_grasp",
    4: "thumb_multi_finger_grasp",
    5: "light_tool_grasp",
    6: "prismatic_grasp",
    7: "prismatic_grasp",
    8: "prismatic_grasp",
    9: "precision_grasp",
    10: "circular_grasp",
    11: "sphere_grasp",
    12: "circular_grasp",
    13: "sphere_grasp",
    14: "tripod_grasp",
    15: "power_grasp",
    16: "thumb_multi_finger_grasp",
    17: "thumb_multi_finger_grasp",
    18: "thumb_multi_finger_grasp",
    19: "precision_grasp",
    20: "tripod_grasp",
    21: "tripod_grasp",
    22: "thumb_multi_finger_grasp",
    23: "thumb_multi_finger_grasp",
    24: "precision_grasp",
    25: "tripod_grasp",
    26: "sphere_grasp",
    27: "tripod_grasp",
    28: "power_grasp",
    29: "power_grasp",
    30: "thumb_multi_finger_grasp",
    31: "power_grasp",
    32: "precision_grasp",
}


def normalize_label(label: object) -> str:
    """Normalize taxonomy strings for robust matching across annotation formats."""
    text = str(label).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def map_fine_label(label: object) -> str | None:
    """Map one fine taxonomy label to a coarse RH56E2-compatible class."""
    if isinstance(label, int):
        return FEIX_ID_TO_COARSE.get(label)
    if isinstance(label, float) and label.is_integer():
        return FEIX_ID_TO_COARSE.get(int(label))

    normalized = normalize_label(label)
    if normalized.startswith("taxonomy_id_"):
        maybe_id = normalized.removeprefix("taxonomy_id_")
        if maybe_id.isdigit():
            return FEIX_ID_TO_COARSE.get(int(maybe_id))

    if normalized in FINE_TO_COARSE:
        return FINE_TO_COARSE[normalized]

    # Fall back to keyword matching for annotation names like "Large Diameter Grasp".
    if "medium" in normalized and "wrap" in normalized:
        return "medium_wrap_grasp"
    if "large" in normalized and "diameter" in normalized:
        return "prismatic_grasp"
    if "prismatic" in normalized:
        return "prismatic_grasp"
    if "small" in normalized and "diameter" in normalized:
        return "precision_grasp"
    if "light" in normalized and "tool" in normalized:
        return "light_tool_grasp"
    if "medium" in normalized and "wrap" in normalized:
        return "medium_wrap_grasp"
    if "disk" in normalized or "circular" in normalized:
        return "circular_grasp"
    if "sphere" in normalized or "spherical" in normalized:
        return "sphere_grasp"
    if "tripod" in normalized or "three_finger" in normalized:
        return "tripod_grasp"
    if "tip" in normalized or "pinch" in normalized or "pincer" in normalized:
        return "precision_grasp"
    if "thumb" in normalized or "lateral" in normalized or "key" in normalized or "adduction" in normalized:
        return "thumb_multi_finger_grasp"
    if "hook" in normalized or "stick" in normalized or "palmar" in normalized or "ventral" in normalized:
        return "power_grasp"
    return None


def distribution_from_labels(labels: Iterable[object], weights: Iterable[float] | None = None) -> dict[str, float]:
    """Aggregate fine labels into a normalized coarse multi-label distribution."""
    totals = {name: 0.0 for name in COARSE_CLASSES}
    weight_iter = list(weights) if weights is not None else None

    for index, label in enumerate(labels):
        coarse = map_fine_label(label)
        if coarse is None or coarse not in totals:
            continue
        weight = weight_iter[index] if weight_iter is not None else 1.0
        totals[coarse] += float(weight)

    denom = sum(totals.values())
    if denom <= 0:
        return totals
    return {name: value / denom for name, value in totals.items()}
