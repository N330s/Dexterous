from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ycb_affordance import normalize_annotation_table, read_annotation_file


def candidate_annotation_files(root: Path) -> list[Path]:
    suffixes = {".csv", ".json", ".jsonl"}
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in suffixes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect YCB-Affordance/GanHand annotation files.")
    parser.add_argument("--data-root", type=Path, default=Path("data/ycb_affordance"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = candidate_annotation_files(args.data_root)

    report_lines = [
        "# YCB-Affordance Data Report",
        "",
        f"Data root: `{args.data_root}`",
        f"Candidate annotation files: {len(files)}",
        "",
    ]

    normalized_frames = []
    for path in files:
        try:
            frame = read_annotation_file(path)
            report_lines.append(f"## {path}")
            report_lines.append("")
            report_lines.append(f"Rows: {len(frame)}")
            report_lines.append(f"Columns: {', '.join(map(str, frame.columns))}")
            try:
                normalized = normalize_annotation_table(frame)
                normalized["source_file"] = str(path)
                normalized_frames.append(normalized)
                matched = normalized["coarse_label"].notna().sum()
                report_lines.append(f"Matched coarse labels: {matched}/{len(normalized)}")
            except Exception as exc:
                report_lines.append(f"Could not normalize: {exc}")
            report_lines.append("")
        except Exception as exc:
            report_lines.append(f"## {path}")
            report_lines.append("")
            report_lines.append(f"Could not read: {exc}")
            report_lines.append("")

    if normalized_frames:
        labels = pd.concat(normalized_frames, ignore_index=True)
        labels.to_csv(args.out_dir / "normalized_labels.csv", index=False)
        labels["fine_label"].value_counts().rename_axis("fine_label").reset_index(name="count").to_csv(
            args.out_dir / "label_distribution.csv", index=False
        )
        labels["coarse_label"].value_counts(dropna=False).rename_axis("coarse_label").reset_index(name="count").to_csv(
            args.out_dir / "coarse_label_distribution.csv", index=False
        )
        report_lines.append("## Normalized Outputs")
        report_lines.append("")
        report_lines.append(f"- `{args.out_dir / 'normalized_labels.csv'}`")
        report_lines.append(f"- `{args.out_dir / 'label_distribution.csv'}`")
        report_lines.append(f"- `{args.out_dir / 'coarse_label_distribution.csv'}`")
    else:
        report_lines.append("No annotation files could be normalized yet.")

    (args.out_dir / "data_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Wrote report to {args.out_dir / 'data_report.md'}")


if __name__ == "__main__":
    main()
