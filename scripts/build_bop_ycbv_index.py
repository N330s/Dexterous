from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.bop_ycbv import build_bop_ycbv_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an instance index for BOP YCB-V images.")
    parser.add_argument("--test-root", type=Path, default=Path("data/ycbv_bop/test"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/bop_ycbv_instances.csv"))
    parser.add_argument("--min-visible-pixels", type=int, default=64)
    args = parser.parse_args()

    frame = build_bop_ycbv_index(args.test_root, args.priors, args.min_visible_pixels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"Wrote {len(frame)} instances to {args.out}")


if __name__ == "__main__":
    main()
