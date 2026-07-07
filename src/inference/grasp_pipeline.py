from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Any

from PIL import Image

from src.baselines.object_prior import ObjectPriorBaseline
from src.datasets.bop_ycbv import BOP_YCBV_OBJECTS, ganhand_object_id_from_bop
from src.taxonomy.rh56e2_templates import load_templates, select_template


@dataclass(frozen=True)
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_index: int


def yolo_detections(model: Any, image_source: str | Path | Image.Image, imgsz: int, conf: float) -> list[Detection]:
    results = model.predict(image_source, imgsz=imgsz, conf=conf, verbose=False)
    result = results[0]
    if result.boxes is None:
        return []

    detections = []
    for box in result.boxes:
        detections.append(
            Detection(
                bbox_xyxy=tuple(float(value) for value in box.xyxy[0].tolist()),
                confidence=float(box.conf.item()),
                class_index=int(box.cls.item()),
            )
        )
    return detections


def build_grasp_message(
    detection: Detection,
    baseline: ObjectPriorBaseline,
    templates: dict,
    frame_id: str,
    stamp: float | None = None,
) -> dict:
    bop_obj_id = detection.class_index + 1
    if bop_obj_id not in BOP_YCBV_OBJECTS:
        raise ValueError(f"Unsupported detector class index {detection.class_index}")

    object_id = ganhand_object_id_from_bop(bop_obj_id)
    probabilities = baseline.predict(object_id)
    selected_template = select_template(probabilities, templates)
    template = templates[selected_template]
    x1, y1, x2, y2 = detection.bbox_xyxy

    return {
        "stamp": stamp if stamp is not None else time(),
        "frame_id": frame_id,
        "object": {
            "bop_obj_id": bop_obj_id,
            "object_id": object_id,
            "object_name": BOP_YCBV_OBJECTS[bop_obj_id],
            "confidence": detection.confidence,
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_center_xy": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        },
        "grasp": {
            "selected_type": selected_template,
            "probabilities": probabilities,
            "template": template,
        },
        "limits": {
            "stage": "object_prior_only",
            "pose_aware": False,
            "note": "No 6D object pose is used in this first-stage inference message.",
        },
    }


def select_messages(
    detections: list[Detection],
    baseline: ObjectPriorBaseline,
    templates: dict | None = None,
    frame_id: str = "camera_color_optical_frame",
    max_detections: int = 1,
    stamp: float | None = None,
) -> list[dict]:
    templates = templates or load_templates()
    messages = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        try:
            messages.append(build_grasp_message(detection, baseline, templates, frame_id, stamp))
        except (KeyError, ValueError):
            continue
        if len(messages) >= max_detections:
            break
    return messages
