from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.taxonomy.rh56e2_templates import select_template


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select an RH56E2 template from precomputed grasp probabilities."
    )
    parser.add_argument("--probabilities", type=Path, required=True, help="JSON object of grasp_type -> probability.")
    args = parser.parse_args()

    probabilities = json.loads(args.probabilities.read_text(encoding="utf-8"))
    selected_template = select_template(probabilities)
    print(json.dumps({"predicted_grasps": probabilities, "selected_template": selected_template}, indent=2))


if __name__ == "__main__":
    main()
