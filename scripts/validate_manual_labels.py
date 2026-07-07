from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.taxonomy.mapping import COARSE_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a manual grasp-label CSV.")
    parser.add_argument("--labels", type=Path, default=Path("outputs/manual_label_pack/grasp_crops_v1/labels_to_fill.csv"))
    args = parser.parse_args()

    frame = pd.read_csv(args.labels, dtype={"scene_id": str})
    valid_values = {0.0, 0.5, 1.0}
    errors = []
    for row_index, row in frame.iterrows():
        for name in COARSE_CLASSES:
            value = row[name]
            if pd.isna(value) or value == "":
                continue
            numeric = float(value)
            if numeric not in valid_values:
                errors.append(f"row {row_index + 2} {name}={value} is not one of 0.0, 0.5, 1.0")

    complete = frame[COARSE_CLASSES].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).sum()
    print(f"complete_rows={complete} total_rows={len(frame)}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
