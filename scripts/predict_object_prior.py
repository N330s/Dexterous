from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict grasp distribution from object ID.")
    parser.add_argument("object_id", help="Object id such as ycb_object_00.")
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    args = parser.parse_args()

    baseline = ObjectPriorBaseline.from_json(args.priors)
    print(json.dumps(baseline.predict_with_template(args.object_id), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
