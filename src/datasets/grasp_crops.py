from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.taxonomy.mapping import COARSE_CLASSES


def read_crop_manifest(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"scene_id": str})
    missing = [name for name in ["crop_path", *COARSE_CLASSES] if name not in frame.columns]
    if missing:
        raise ValueError(f"Crop manifest is missing required columns: {missing}")
    return frame


def split_crop_manifest(frame: pd.DataFrame, val_scenes: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_scenes = val_scenes or {"000058", "000059"}
    scene_ids = frame["scene_id"].astype(str).str.zfill(6)
    val_mask = scene_ids.isin(val_scenes)
    return frame.loc[~val_mask].reset_index(drop=True), frame.loc[val_mask].reset_index(drop=True)


class GraspCropDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_processor=None):
        self.frame = frame.reset_index(drop=True)
        self.image_processor = image_processor

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        image = Image.open(row["crop_path"]).convert("RGB")
        target = torch.tensor(row[COARSE_CLASSES].astype(float).to_numpy(), dtype=torch.float32)

        item = {
            "target": target,
            "object_id": row["object_id"],
            "crop_path": row["crop_path"],
        }
        if self.image_processor is not None:
            item["pixel_values"] = self.image_processor(images=image, return_tensors="pt")["pixel_values"][0]
        else:
            item["image"] = image
        return item


def load_feature_cache(path: str | Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    data = np.load(path, allow_pickle=True)
    metadata = pd.DataFrame(data["metadata"].tolist())
    return data["features"].astype(np.float32), data["targets"].astype(np.float32), metadata
