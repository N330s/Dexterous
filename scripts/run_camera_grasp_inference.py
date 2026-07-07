from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys
from pathlib import Path
from time import sleep, time

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

from src.models.grasp_mlp import GraspMLP  # noqa: E402
from src.taxonomy.mapping import COARSE_CLASSES  # noqa: E402
from src.taxonomy.rh56e2_templates import load_templates, select_template  # noqa: E402


GRASPABLE_COCO_CLASSES = {
    "apple",
    "backpack",
    "banana",
    "baseball bat",
    "baseball glove",
    "book",
    "bottle",
    "bowl",
    "cell phone",
    "cup",
    "fork",
    "frisbee",
    "handbag",
    "keyboard",
    "knife",
    "laptop",
    "mouse",
    "orange",
    "remote",
    "scissors",
    "skateboard",
    "spoon",
    "sports ball",
    "suitcase",
    "surfboard",
    "tennis racket",
    "tie",
    "toothbrush",
    "umbrella",
    "vase",
    "wine glass",
}


def import_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for camera mode. Install it with: python -m pip install opencv-python") from exc
    return cv2


def list_cameras(max_index: int, backend: str) -> list[dict]:
    cv2 = import_cv2()
    backend_id = camera_backend_id(cv2, backend)
    cameras = []
    for index in range(max_index + 1):
        capture = cv2.VideoCapture(index, backend_id) if backend_id is not None else cv2.VideoCapture(index)
        ok = capture.isOpened()
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if ok else 0
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if ok else 0
        capture.release()
        cameras.append({"index": index, "available": ok, "width": width, "height": height})
    return cameras


def camera_backend_id(cv2, backend: str):
    if backend == "auto":
        return None
    mapping = {
        "dshow": getattr(cv2, "CAP_DSHOW", None),
        "msmf": getattr(cv2, "CAP_MSMF", None),
        "v4l2": getattr(cv2, "CAP_V4L2", None),
    }
    return mapping[backend]


def clamp_box(box: list[float] | tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def crop_with_padding(image: Image.Image, box: list[float], padding: float) -> tuple[Image.Image, tuple[int, int, int, int]]:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    padded = [x1 - width * padding, y1 - height * padding, x2 + width * padding, y2 + height * padding]
    bbox = clamp_box(padded, image.width, image.height)
    return image.crop(bbox), bbox


class Dinov2GraspPredictor:
    def __init__(self, checkpoint_path: Path, model_name: str, device: str):
        self.device = device
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.encoder = torch.hub.load("facebookresearch/dinov2", model_name).to(device)
        self.encoder.eval()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.classes = list(checkpoint.get("classes", COARSE_CLASSES))
        hidden_dim = int(checkpoint["model_state"]["net.1.weight"].shape[0])
        self.head = GraspMLP(checkpoint["input_dim"], len(self.classes), hidden_dim=hidden_dim).to(device)
        self.head.load_state_dict(checkpoint["model_state"])
        self.head.eval()

    def predict(self, image: Image.Image) -> dict[str, float]:
        pixel_values = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.encoder(pixel_values)
            scores = torch.sigmoid(self.head(features)).squeeze(0).cpu().numpy()
        return {name: float(scores[index]) for index, name in enumerate(self.classes)}


def select_crop(image: Image.Image, detector, imgsz: int, conf: float, crop_padding: float) -> dict:
    results = detector.predict(image, imgsz=imgsz, conf=conf, verbose=False)
    candidates = []
    result = results[0]
    if result.boxes is not None:
        for box in result.boxes:
            detected_name = str(detector.names[int(box.cls.item())])
            if detected_name not in GRASPABLE_COCO_CLASSES:
                continue
            raw_box = [float(value) for value in box.xyxy[0].tolist()]
            x1, y1, x2, y2 = clamp_box(raw_box, image.width, image.height)
            area = (x2 - x1) * (y2 - y1)
            candidates.append(
                {
                    "detected_name": detected_name,
                    "detection_confidence": float(box.conf.item()),
                    "bbox_raw": raw_box,
                    "area": area,
                }
            )

    if candidates:
        candidate = sorted(candidates, key=lambda item: (item["detection_confidence"], item["area"]), reverse=True)[0]
        crop, bbox = crop_with_padding(image, candidate["bbox_raw"], crop_padding)
        return {
            "crop": crop,
            "bbox_xyxy": bbox,
            "object_hint": candidate["detected_name"],
            "detection_confidence": candidate["detection_confidence"],
            "crop_mode": "detector_crop",
        }

    return {
        "crop": image.copy(),
        "bbox_xyxy": (0, 0, image.width, image.height),
        "object_hint": "whole_image",
        "detection_confidence": 0.0,
        "crop_mode": "whole_image_fallback",
    }


def draw_annotation(image: Image.Image, row: dict) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = row["bbox_xyxy"]
    label = f"{row['object_hint']} -> {row['selected_grasp']} {row['selected_score']:.2f}"
    draw.rectangle((x1, y1, x2, y2), outline=(0, 190, 120), width=4)
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((x1, y1), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    label_y = max(0, y1 - text_h - 8)
    draw.rectangle((x1, label_y, x1 + text_w + 8, label_y + text_h + 6), fill=(0, 0, 0))
    draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255), font=font)
    return annotated


def make_ros_message(row: dict, templates: dict, frame_id: str, camera_info: dict) -> dict:
    probabilities = row["scores"]
    selected_grasp = row["selected_grasp"]
    template_name = select_template(probabilities, templates)
    template = templates.get(selected_grasp, templates.get(template_name, {}))
    x1, y1, x2, y2 = row["bbox_xyxy"]
    return {
        "stamp": row["stamp"],
        "frame_id": frame_id,
        "camera": camera_info,
        "object": {
            "name": row["object_hint"],
            "confidence": row["detection_confidence"],
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_center_xy": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
            "crop_mode": row["crop_mode"],
        },
        "grasp": {
            "selected_type": selected_grasp,
            "selected_score": row["selected_score"],
            "probabilities": probabilities,
            "template": template,
        },
        "limits": {
            "stage": "crop_only_dinov2_semantic_prior",
            "pose_aware": False,
            "depth_aware": False,
            "note": "This message gives a first-stage grasp type prior from one RGB camera frame. It does not include 6D pose or reach planning.",
        },
    }


def score_bar(name: str, value: float) -> str:
    return f"""
    <div class="bar-row">
      <span>{html.escape(name)}</span>
      <div class="bar"><i style="width:{max(0.0, min(1.0, value)) * 100:.1f}%"></i></div>
      <b>{value:.2f}</b>
    </div>
    """


def write_gallery(rows: list[dict], out_dir: Path) -> None:
    cards = []
    for row in rows:
        top_scores = sorted(row["scores"].items(), key=lambda item: item[1], reverse=True)[:5]
        cards.append(
            f"""
            <article class="card">
              <div class="media">
                <figure><img src="{html.escape(row['original_rel'])}" alt="frame"><figcaption>camera frame</figcaption></figure>
                <figure><img src="{html.escape(row['annotated_rel'])}" alt="annotated"><figcaption>{html.escape(row['crop_mode'])}</figcaption></figure>
                <figure><img src="{html.escape(row['crop_rel'])}" alt="crop"><figcaption>model crop</figcaption></figure>
              </div>
              <h2>{html.escape(row['selected_grasp'])}</h2>
              <p><strong>Object:</strong> {html.escape(row['object_hint'])}</p>
              <p><strong>Detector confidence:</strong> {row['detection_confidence']:.3f}</p>
              <p><strong>Frame:</strong> {row['frame_index']}</p>
              <div class="scores">{''.join(score_bar(name, value) for name, value in top_scores)}</div>
            </article>
            """
        )
    counts = pd.Series([row["selected_grasp"] for row in rows]).value_counts().to_dict() if rows else {}
    count_items = "".join(f"<li>{html.escape(name)}: {count}</li>" for name, count in counts.items())
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Camera Grasp Inference Gallery</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f5f5f1; color: #202426; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ max-width: 980px; line-height: 1.45; color: #5d666a; margin: 0 0 16px; }}
    .summary {{ display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 18px; font-size: 13px; }}
    .summary ul {{ margin: 0; padding-left: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 14px; }}
    .card {{ background: white; border: 1px solid #d7d8d2; border-radius: 6px; padding: 12px; }}
    .media {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: 210px; object-fit: contain; background: #111; border-radius: 4px; }}
    figcaption {{ color: #687176; font-size: 12px; margin-top: 4px; }}
    h2 {{ font-size: 16px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; }}
    .scores {{ display: grid; gap: 5px; margin-top: 8px; }}
    .bar-row {{ display: grid; grid-template-columns: 160px 1fr 36px; gap: 8px; align-items: center; font-size: 12px; }}
    .bar {{ height: 8px; background: #e6e6df; border-radius: 99px; overflow: hidden; }}
    .bar i {{ display: block; height: 100%; background: #1c8b6b; }}
  </style>
</head>
<body>
  <h1>Camera Grasp Inference Gallery</h1>
  <p class="subtle">Each row shows the captured frame, the selected object crop/fallback crop, and the DINOv2 grasp-prior scores. The ROS file contains the same selected grasp message as JSON.</p>
  <div class="summary">
    <div><strong>Examples:</strong> {len(rows)}</div>
    <div><strong>Predicted grasp counts:</strong><ul>{count_items}</ul></div>
  </div>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def save_outputs(row: dict, message: dict, out_dir: Path, ros_json_out: Path, ros_jsonl_out: Path | None) -> None:
    ros_json_out.parent.mkdir(parents=True, exist_ok=True)
    ros_json_out.write_text(json.dumps(message, indent=2, sort_keys=True), encoding="utf-8")
    if ros_jsonl_out is not None:
        ros_jsonl_out.parent.mkdir(parents=True, exist_ok=True)
        with ros_jsonl_out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message, sort_keys=True) + "\n")

    print(json.dumps(message, indent=2, sort_keys=True))
    print(
        f"frame={row['frame_index']} object={row['object_hint']} crop_mode={row['crop_mode']} "
        f"selected_grasp={row['selected_grasp']} score={row['selected_score']:.3f} ros_json={ros_json_out}"
    )


def process_image(image: Image.Image, frame_index: int, args, detector, predictor, templates: dict, camera_info: dict) -> tuple[dict, dict]:
    stamp = time()
    crop_info = select_crop(image, detector, args.imgsz, args.conf, args.crop_padding)
    scores = predictor.predict(crop_info["crop"])
    selected_grasp, selected_score = max(scores.items(), key=lambda item: item[1])

    frame_dir = args.out_dir / "frames"
    crop_dir = args.out_dir / "crops"
    annotated_dir = args.out_dir / "annotated"
    for directory in [frame_dir, crop_dir, annotated_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    original_path = frame_dir / f"{frame_index:04d}.jpg"
    crop_path = crop_dir / f"{frame_index:04d}_{selected_grasp}.png"
    annotated_path = annotated_dir / f"{frame_index:04d}_annotated.jpg"
    image.save(original_path)
    crop_info["crop"].save(crop_path)

    row = {
        "frame_index": frame_index,
        "stamp": stamp,
        "object_hint": crop_info["object_hint"],
        "detection_confidence": crop_info["detection_confidence"],
        "crop_mode": crop_info["crop_mode"],
        "bbox_xyxy": list(crop_info["bbox_xyxy"]),
        "selected_grasp": selected_grasp,
        "selected_score": float(selected_score),
        "scores": scores,
        "original_path": str(original_path),
        "crop_path": str(crop_path),
        "annotated_path": str(annotated_path),
        "original_rel": str(original_path.relative_to(args.out_dir)).replace("\\", "/"),
        "crop_rel": str(crop_path.relative_to(args.out_dir)).replace("\\", "/"),
        "annotated_rel": str(annotated_path.relative_to(args.out_dir)).replace("\\", "/"),
    }
    draw_annotation(image, row).save(annotated_path)
    message = make_ros_message(row, templates, args.frame_id, camera_info)
    return row, message


def run_image_mode(args, detector, predictor, templates: dict) -> list[dict]:
    source = Path(args.image)
    image = Image.open(source).convert("RGB")
    row, message = process_image(
        image,
        0,
        args,
        detector,
        predictor,
        templates,
        {"mode": "image", "source": str(source), "width": image.width, "height": image.height},
    )
    save_outputs(row, message, args.out_dir, args.ros_json_out, args.ros_jsonl_out)
    return [row]


def open_camera(args):
    cv2 = import_cv2()
    backend_id = camera_backend_id(cv2, args.camera_backend)
    capture = cv2.VideoCapture(args.camera_index, backend_id) if backend_id is not None else cv2.VideoCapture(args.camera_index)
    if args.camera_width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    if args.camera_height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    if args.camera_fps:
        capture.set(cv2.CAP_PROP_FPS, args.camera_fps)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}. Run --list-cameras to find the correct index.")
    return capture


def run_camera_mode(args, detector, predictor, templates: dict) -> list[dict]:
    cv2 = import_cv2()
    capture = open_camera(args)
    rows = []
    try:
        for _ in range(args.warmup_frames):
            capture.read()
            sleep(0.03)

        frame_index = 0
        while args.num_frames <= 0 or frame_index < args.num_frames:
            ok, frame = capture.read()
            if not ok:
                sleep(args.period_sec)
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            camera_info = {
                "mode": "camera",
                "camera_index": args.camera_index,
                "backend": args.camera_backend,
                "width": image.width,
                "height": image.height,
            }
            row, message = process_image(image, frame_index, args, detector, predictor, templates, camera_info)
            rows.append(row)
            save_outputs(row, message, args.out_dir, args.ros_json_out, args.ros_jsonl_out)
            frame_index += 1
            sleep(args.period_sec)
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
    return rows


def write_tables(rows: list[dict], out_dir: Path) -> None:
    serialized = []
    for row in rows:
        copy = row.copy()
        copy["bbox_xyxy"] = json.dumps(copy["bbox_xyxy"])
        copy["scores"] = json.dumps(copy["scores"], sort_keys=True)
        serialized.append(copy)
    pd.DataFrame(serialized).to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "predictions.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    write_gallery(rows, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera/image grasp inference -> console details, ROS JSON file, and gallery.")
    parser.add_argument("--mode", choices=["camera", "image"], default="camera")
    parser.add_argument("--image", type=Path, help="Image path for --mode image smoke tests.")
    parser.add_argument("--list-cameras", action="store_true", help="Probe local camera indices and exit.")
    parser.add_argument("--list-max-index", type=int, default=5)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-backend", choices=["auto", "dshow", "msmf", "v4l2"], default="dshow")
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--num-frames", type=int, default=1, help="Number of frames to process. Use 0 for continuous until Ctrl+C.")
    parser.add_argument("--period-sec", type=float, default=0.5)
    parser.add_argument("--detector", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/dinov2_grasp_mlp_external_ai_visual_v1/best.pt"))
    parser.add_argument("--templates", type=Path, default=Path("configs/rh56e2_grasp_templates.yaml"))
    parser.add_argument("--dinov2-model-name", default="dinov2_vits14")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--frame-id", default="camera_color_optical_frame")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/camera_grasp_inference/latest"))
    parser.add_argument("--ros-json-out", type=Path, default=Path("outputs/ros/latest_grasp_prediction.json"))
    parser.add_argument("--ros-jsonl-out", type=Path, default=Path("outputs/ros/grasp_predictions.jsonl"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.list_cameras:
        print(json.dumps(list_cameras(args.list_max_index, args.camera_backend), indent=2, sort_keys=True))
        return

    if args.mode == "image" and args.image is None:
        raise ValueError("--image is required when --mode image")

    from ultralytics import YOLO

    args.out_dir.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(args.detector))
    predictor = Dinov2GraspPredictor(args.checkpoint, args.dinov2_model_name, args.device)
    templates = load_templates(args.templates)

    if args.mode == "image":
        rows = run_image_mode(args, detector, predictor, templates)
    else:
        rows = run_camera_mode(args, detector, predictor, templates)

    write_tables(rows, args.out_dir)
    print(f"wrote_gallery={args.out_dir / 'index.html'}")
    print(f"wrote_predictions={args.out_dir / 'predictions.csv'}")
    print(f"wrote_ros_json={args.ros_json_out}")


if __name__ == "__main__":
    main()
