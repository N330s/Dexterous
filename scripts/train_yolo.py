from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or validate a YOLO detector on prepared YCB-V data.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/yolo_ycbv_bop19_split/data.yaml"))
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", type=Path, default=Path("outputs/yolo"))
    parser.add_argument("--name", default="ycbv_bop19_smoke")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    project = args.project.resolve()
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(project),
        "name": args.name,
        "exist_ok": True,
        "workers": args.workers,
        "plots": False,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    result = model.train(**train_kwargs)
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, batch=args.batch, workers=args.workers)
    save_dir = Path(result.save_dir) if hasattr(result, "save_dir") else project / args.name
    summary = {
        "train_save_dir": str(save_dir),
        "model_path": str(save_dir / "weights" / "best.pt"),
        "metrics": getattr(metrics, "results_dict", {}),
    }
    output_path = save_dir / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
