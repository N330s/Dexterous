from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline, evaluate_object_prior  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate object-id grasp priors.")
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--labels", type=Path, default=Path("outputs/reports/normalized_labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/object_prior_metrics.json"))
    args = parser.parse_args()

    baseline = ObjectPriorBaseline.from_json(args.priors)
    metrics = evaluate_object_prior(baseline, args.labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
