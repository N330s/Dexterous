from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ganhand import (  # noqa: E402
    count_scene_taxonomy_ids,
    object_prior_from_taxonomy_rows,
    summarize_object_taxonomies,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reports from official GanHand/YCB-Affordance files.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("external/YCB_Affordance"),
        help="Official YCB_Affordance repository checkout.",
    )
    parser.add_argument(
        "--grasps-root",
        type=Path,
        default=Path("data/ycb_affordance/grasps/YCB_Affordance_grasps"),
        help="Extracted YCB_Affordance_grasps directory.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reports"))
    parser.add_argument(
        "--max-scene-files",
        type=int,
        default=None,
        help="Optional cap for scene taxonomy scan. Omit for the full extracted set.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    object_rows = summarize_object_taxonomies(args.repo_root / "grasp_taxonomy" / "object_taxonomies.npy")
    object_rows.to_csv(args.out_dir / "ganhand_object_taxonomy_labels.csv", index=False)
    object_rows.to_csv(args.out_dir / "normalized_labels.csv", index=False)
    object_rows["fine_label"].value_counts().rename_axis("fine_label").reset_index(name="count").to_csv(
        args.out_dir / "label_distribution.csv",
        index=False,
    )
    object_rows["coarse_label"].value_counts(dropna=False).rename_axis("coarse_label").reset_index(name="count").to_csv(
        args.out_dir / "coarse_label_distribution.csv",
        index=False,
    )

    object_priors = object_prior_from_taxonomy_rows(object_rows)
    object_priors.to_csv(args.out_dir / "ganhand_object_grasp_prior.csv", index=False)
    prior_payload = {
        row["object_id"]: {
            key: float(row[key])
            for key in object_priors.columns
            if key not in {"object_id", "num_annotations"}
        }
        for _, row in object_priors.iterrows()
    }
    (args.out_dir / "ganhand_object_grasp_prior.json").write_text(
        json.dumps(prior_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    scene_counts = count_scene_taxonomy_ids(args.grasps_root, args.max_scene_files)
    scene_counts.to_csv(args.out_dir / "ganhand_scene_taxonomy_distribution.csv", index=False)

    report = [
        "# GanHand / YCB-Affordance Report",
        "",
        f"Repo root: `{args.repo_root}`",
        f"Grasps root: `{args.grasps_root}`",
        f"Object taxonomy rows: {len(object_rows)}",
        f"Objects with mapped coarse priors: {len(object_priors)}",
        f"Scene taxonomy IDs observed: {len(scene_counts)}",
        "",
        "## Outputs",
        "",
        "- `ganhand_object_taxonomy_labels.csv`",
        "- `normalized_labels.csv`",
        "- `label_distribution.csv`",
        "- `coarse_label_distribution.csv`",
        "- `ganhand_object_grasp_prior.csv`",
        "- `ganhand_object_grasp_prior.json`",
        "- `ganhand_scene_taxonomy_distribution.csv`",
        "",
        "## Mapping Note",
        "",
        "The official repository stores Feix taxonomy IDs but does not ship the class-name table. "
        "Ambiguous numeric IDs are left unmapped in coarse reports until verified.",
    ]
    (args.out_dir / "ganhand_data_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote GanHand reports to {args.out_dir}")


if __name__ == "__main__":
    main()
