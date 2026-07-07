from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.taxonomy.mapping import COARSE_CLASSES, distribution_from_labels, map_fine_label


OBJECT_COLUMNS = ("object_id", "object", "object_name", "class", "category", "ycb_object")
LABEL_COLUMNS = ("fine_label", "grasp_label", "grasp_type", "taxonomy", "taxonomy_label", "label")
WEIGHT_COLUMNS = ("count", "weight", "score", "frequency")


def first_existing_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def normalize_annotation_table(frame: pd.DataFrame) -> pd.DataFrame:
    object_col = first_existing_column(list(frame.columns), OBJECT_COLUMNS)
    label_col = first_existing_column(list(frame.columns), LABEL_COLUMNS)
    weight_col = first_existing_column(list(frame.columns), WEIGHT_COLUMNS)

    if object_col is None or label_col is None:
        raise ValueError(
            "Expected an object column and a fine grasp label column. "
            f"Found columns: {list(frame.columns)}"
        )

    normalized = pd.DataFrame(
        {
            "object_id": frame[object_col].astype(str),
            "fine_label": frame[label_col].astype(str),
        }
    )
    normalized["coarse_label"] = normalized["fine_label"].map(map_fine_label)
    normalized["weight"] = frame[weight_col].astype(float) if weight_col else 1.0

    for optional in ("image_path", "image_id", "bbox", "mask_path"):
        col = first_existing_column(list(frame.columns), (optional,))
        if col:
            normalized[optional] = frame[col]

    return normalized


def object_prior_table(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    valid = labels.dropna(subset=["coarse_label"])
    for object_id, group in valid.groupby("object_id"):
        distribution = distribution_from_labels(group["fine_label"], group["weight"])
        row = {"object_id": object_id, "num_annotations": float(group["weight"].sum())}
        row.update({name: distribution.get(name, 0.0) for name in COARSE_CLASSES})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("object_id").reset_index(drop=True)


def read_annotation_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".json", ".jsonl"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    raise ValueError(f"Unsupported annotation file type: {path}")
