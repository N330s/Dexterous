from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ycb_affordance import normalize_annotation_table, object_prior_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Build P(coarse grasp type | object_id).")
    parser.add_argument("--labels", type=Path, required=True, help="CSV with object_id and fine/coarse grasp labels.")
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/object_grasp_prior.json"))
    args = parser.parse_args()

    frame = pd.read_csv(args.labels)
    if "coarse_label" not in frame.columns:
        frame = normalize_annotation_table(frame)

    priors = object_prior_table(frame)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        row["object_id"]: {
            key: float(row[key])
            for key in priors.columns
            if key not in {"object_id", "num_annotations"}
        }
        for _, row in priors.iterrows()
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    priors.to_csv(args.out.with_suffix(".csv"), index=False)
    print(f"Wrote {len(payload)} object priors to {args.out}")


if __name__ == "__main__":
    main()
