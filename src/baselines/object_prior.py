from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, log_loss

from src.taxonomy.mapping import COARSE_CLASSES
from src.taxonomy.rh56e2_templates import select_template


class ObjectPriorBaseline:
    def __init__(self, priors: dict[str, dict[str, float]], fallback: dict[str, float] | None = None):
        self.priors = {
            object_id: {name: float(scores.get(name, 0.0)) for name in COARSE_CLASSES}
            for object_id, scores in priors.items()
        }
        self.fallback = fallback or self._global_prior()

    @classmethod
    def from_json(cls, path: str | Path) -> "ObjectPriorBaseline":
        priors = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(priors)

    def _global_prior(self) -> dict[str, float]:
        if not self.priors:
            return {name: 1.0 / len(COARSE_CLASSES) for name in COARSE_CLASSES}
        values = np.array([[scores[name] for name in COARSE_CLASSES] for scores in self.priors.values()])
        mean = values.mean(axis=0)
        total = float(mean.sum())
        if total <= 0:
            return {name: 1.0 / len(COARSE_CLASSES) for name in COARSE_CLASSES}
        return {name: float(value / total) for name, value in zip(COARSE_CLASSES, mean)}

    def predict(self, object_id: str) -> dict[str, float]:
        return dict(self.priors.get(object_id, self.fallback))

    def predict_with_template(self, object_id: str) -> dict:
        probabilities = self.predict(object_id)
        return {
            "object_id": object_id,
            "predicted_grasps": probabilities,
            "selected_template": select_template(probabilities),
        }


def load_label_targets(path: str | Path) -> tuple[list[str], np.ndarray]:
    labels = pd.read_csv(path)
    labels = labels.dropna(subset=["coarse_label"])

    object_ids = sorted(labels["object_id"].unique())
    target = np.zeros((len(object_ids), len(COARSE_CLASSES)), dtype=np.float32)
    index = {object_id: row for row, object_id in enumerate(object_ids)}
    class_index = {name: col for col, name in enumerate(COARSE_CLASSES)}

    for _, row in labels.iterrows():
        target[index[row["object_id"]], class_index[row["coarse_label"]]] = 1.0

    return object_ids, target


def evaluate_object_prior(baseline: ObjectPriorBaseline, labels_path: str | Path) -> dict[str, float]:
    object_ids, target = load_label_targets(labels_path)
    scores = np.array(
        [[baseline.predict(object_id)[name] for name in COARSE_CLASSES] for object_id in object_ids],
        dtype=np.float32,
    )

    top1 = scores.argmax(axis=1)
    top2 = np.argsort(-scores, axis=1)[:, :2]
    top1_hits = [target[row, top1[row]] > 0 for row in range(len(object_ids))]
    top2_hits = [target[row, top2[row]].max() > 0 for row in range(len(object_ids))]

    binary_predictions = np.zeros_like(target)
    binary_predictions[np.arange(len(object_ids)), top1] = 1.0

    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    average_precisions = []
    for class_col in range(target.shape[1]):
        if target[:, class_col].sum() > 0:
            average_precisions.append(average_precision_score(target[:, class_col], scores[:, class_col]))

    mean_average_precision = float(np.mean(average_precisions)) if average_precisions else 0.0

    return {
        "num_objects": float(len(object_ids)),
        "top1_accuracy": float(np.mean(top1_hits)),
        "top2_accuracy": float(np.mean(top2_hits)),
        "macro_f1_top1": float(f1_score(target, binary_predictions, average="macro", zero_division=0)),
        "mean_average_precision": mean_average_precision,
        "binary_cross_entropy": float(log_loss(target.ravel(), clipped.ravel(), labels=[0, 1])),
    }
