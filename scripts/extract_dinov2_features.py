from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.grasp_crops import read_crop_manifest, split_crop_manifest  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402


class FeatureCropDataset(torch.utils.data.Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        image = Image.open(row["crop_path"]).convert("RGB")
        target = torch.tensor(row[COARSE_CLASSES].astype(float).to_numpy(), dtype=torch.float32)
        return {
            "pixel_values": self.transform(image),
            "target": target,
            "crop_path": row["crop_path"],
            "object_id": row["object_id"],
        }


def collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "targets": torch.stack([item["target"] for item in batch]),
        "metadata": [
            {"crop_path": item["crop_path"], "object_id": item["object_id"]}
            for item in batch
        ],
    }


def extract_split(model, dataset: FeatureCropDataset, batch_size: int, device: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    features = []
    targets = []
    metadata = []
    if len(dataset) == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, len(COARSE_CLASSES)), dtype=np.float32), metadata
    model.eval()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="extract"):
            pixel_values = batch["pixel_values"].to(device)
            output = model(pixel_values)
            cls_features = output.detach().cpu().numpy()
            features.append(cls_features)
            targets.append(batch["targets"].numpy())
            metadata.extend(batch["metadata"])
    return np.concatenate(features), np.concatenate(targets), metadata


def write_cache(path: Path, features: np.ndarray, targets: np.ndarray, metadata: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=features.astype(np.float32),
        targets=targets.astype(np.float32),
        metadata=np.array(metadata, dtype=object),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen DINOv2 features for grasp crop images.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/reports/bop_ycbv_crops_full.csv"))
    parser.add_argument("--model-name", default="dinov2_vits14")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/features/dinov2_small_bop_ycbv_taxonomy9"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    frame = read_crop_manifest(args.manifest)
    if args.limit is not None:
        frame = frame.head(args.limit).reset_index(drop=True)
    train_frame, val_frame = split_crop_manifest(frame)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    model = torch.hub.load("facebookresearch/dinov2", args.model_name).to(args.device)

    train_data = FeatureCropDataset(train_frame, transform)
    val_data = FeatureCropDataset(val_frame, transform)

    train_features, train_targets, train_metadata = extract_split(model, train_data, args.batch_size, args.device)
    val_features, val_targets, val_metadata = extract_split(model, val_data, args.batch_size, args.device)

    write_cache(args.out_dir / "train.npz", train_features, train_targets, train_metadata)
    write_cache(args.out_dir / "val.npz", val_features, val_targets, val_metadata)
    print(f"Wrote train features {train_features.shape} to {args.out_dir / 'train.npz'}")
    print(f"Wrote val features {val_features.shape} to {args.out_dir / 'val.npz'}")


if __name__ == "__main__":
    main()
