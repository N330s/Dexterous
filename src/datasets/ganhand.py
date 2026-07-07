from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.taxonomy.mapping import COARSE_CLASSES, FEIX_ID_TO_COARSE, FEIX_ID_TO_NAME


def taxonomy_id_label(taxonomy_id: int) -> str:
    name = FEIX_ID_TO_NAME.get(taxonomy_id, f"taxonomy_id_{taxonomy_id}")
    return f"taxonomy_id_{taxonomy_id}:{name}"


def summarize_object_taxonomies(path: str | Path) -> pd.DataFrame:
    matrix = np.load(path, allow_pickle=True)
    rows = []
    for object_index, flags in enumerate(matrix):
        active_ids = np.flatnonzero(flags) + 1
        for taxonomy_id in active_ids:
            taxonomy_id = int(taxonomy_id)
            rows.append(
                {
                    "object_id": f"ycb_object_{object_index:02d}",
                    "taxonomy_id": taxonomy_id,
                    "fine_label": taxonomy_id_label(taxonomy_id),
                    "coarse_label": FEIX_ID_TO_COARSE.get(taxonomy_id),
                    "weight": 1.0,
                    "source": "object_taxonomies",
                }
            )
    return pd.DataFrame(rows)


def count_scene_taxonomy_ids(root: str | Path, max_files: int | None = None) -> pd.DataFrame:
    root = Path(root)
    files = sorted(root.glob("mano_taxonomy_*.npy"))
    if max_files is not None:
        files = files[:max_files]

    counts: Counter[int] = Counter()
    for path in files:
        values = np.load(path, allow_pickle=True)
        for object_values in values:
            counts.update(int(value) for value in object_values)

    rows = []
    for taxonomy_id, count in sorted(counts.items()):
        rows.append(
            {
                "taxonomy_id": taxonomy_id,
                "fine_label": taxonomy_id_label(taxonomy_id),
                "coarse_label": FEIX_ID_TO_COARSE.get(taxonomy_id),
                "count": count,
            }
        )
    return pd.DataFrame(rows)


def object_prior_from_taxonomy_rows(rows: pd.DataFrame) -> pd.DataFrame:
    priors = []
    valid = rows.dropna(subset=["coarse_label"])
    for object_id, group in valid.groupby("object_id"):
        counts = group["coarse_label"].value_counts()
        total = float(counts.sum())
        row = {"object_id": object_id, "num_annotations": total}
        row.update({name: float(counts.get(name, 0.0) / total) for name in COARSE_CLASSES})
        priors.append(row)
    return pd.DataFrame(priors).sort_values("object_id").reset_index(drop=True)
