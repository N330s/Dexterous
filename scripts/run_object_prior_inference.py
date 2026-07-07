from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import sleep, time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))

from src.baselines.object_prior import ObjectPriorBaseline  # noqa: E402
from src.inference.grasp_pipeline import select_messages, yolo_detections  # noqa: E402
from src.inference.ros_publishers import ConsolePublisher, JsonlPublisher, Ros2StringPublisher  # noqa: E402
from src.taxonomy.rh56e2_templates import load_templates  # noqa: E402


def make_publisher(args):
    if args.ros2_topic:
        try:
            return Ros2StringPublisher(args.ros2_topic, args.ros2_node_name)
        except ImportError as exc:
            raise RuntimeError(
                "ROS2 publishing requested, but rclpy/std_msgs are not importable in this Python environment. "
                "Run this script inside your ROS2 environment, or omit --ros2-topic and bridge the JSONL output."
            ) from exc
    if args.jsonl_out:
        return JsonlPublisher(args.jsonl_out)
    return ConsolePublisher()


def run_once(args, model, baseline, templates, publisher) -> int:
    detections = yolo_detections(model, str(args.source), args.imgsz, args.conf)
    messages = select_messages(detections, baseline, templates, args.frame_id, args.max_detections, time())
    for message in messages:
        publisher.publish(message)
    return len(messages)


def run_camera(args, model, baseline, templates, publisher) -> None:
    import cv2

    camera_index = int(args.source)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                sleep(args.period_sec)
                continue

            detections = yolo_detections(model, frame, args.imgsz, args.conf)
            messages = select_messages(detections, baseline, templates, args.frame_id, args.max_detections, time())
            for message in messages:
                publisher.publish(message)
            sleep(args.period_sec)
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="First-stage camera/image inference: YOLO object detection -> object-prior RH56E2 grasp template."
    )
    parser.add_argument("--model", type=Path, default=Path("outputs/yolo/ycbv_bop19_yolo11n_e10/weights/best.pt"))
    parser.add_argument("--priors", type=Path, default=Path("outputs/reports/ganhand_object_grasp_prior.json"))
    parser.add_argument("--templates", type=Path, default=Path("configs/rh56e2_grasp_templates.yaml"))
    parser.add_argument("--source", required=True, help="Image path for --mode image, or camera index for --mode camera.")
    parser.add_argument("--mode", choices=["image", "camera"], default="image")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--max-detections", type=int, default=1)
    parser.add_argument("--frame-id", default="camera_color_optical_frame")
    parser.add_argument("--period-sec", type=float, default=0.2)
    parser.add_argument("--jsonl-out", type=Path, help="Append JSON messages here instead of printing to stdout.")
    parser.add_argument("--ros2-topic", help="Publish JSON messages as std_msgs/String to this ROS2 topic.")
    parser.add_argument("--ros2-node-name", default="rh56e2_grasp_prior_inference")
    args = parser.parse_args()

    from ultralytics import YOLO

    baseline = ObjectPriorBaseline.from_json(args.priors)
    templates = load_templates(args.templates)
    model = YOLO(str(args.model))
    publisher = make_publisher(args)

    try:
        if args.mode == "image":
            count = run_once(args, model, baseline, templates, publisher)
            print(f"published_messages={count}", file=sys.stderr)
        else:
            run_camera(args, model, baseline, templates, publisher)
    finally:
        close = getattr(publisher, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    main()
