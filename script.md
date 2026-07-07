# Fresh Device Setup And Run Script

Use this when the new device only has Python installed. These commands assume Windows PowerShell and a cloned/copied project folder.

## 1. Get The Code

If Git is installed:

```powershell
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

If Git is not installed, download the GitHub repo as a ZIP, extract it, then open PowerShell inside the extracted folder.

The repo must include these inference files:

```text
yolo11n.pt
outputs/checkpoints/dinov2_grasp_mlp_external_ai_visual_v1/best.pt
configs/rh56e2_grasp_templates.yaml
scripts/run_camera_grasp_inference.py
requirements.txt
```

## 2. Create Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## 3. Test With Any Local Image

This checks that Python, weights, DINOv2, YOLO, and gallery output work.

```powershell
python scripts\run_camera_grasp_inference.py --mode image --image C:\path\to\your\image.jpg --out-dir outputs\camera_grasp_inference\smoke_image --ros-json-out outputs\ros\smoke_latest_grasp_prediction.json --ros-jsonl-out outputs\ros\smoke_grasp_predictions.jsonl
```

Example:

```powershell
python scripts\run_camera_grasp_inference.py --mode image --image C:\Users\Admin\Pictures\test_object.jpg --out-dir outputs\camera_grasp_inference\smoke_image
```

Open the gallery:

```text
outputs/camera_grasp_inference/smoke_image/index.html
```

## 4. Find Camera Index

Try DirectShow first on Windows:

```powershell
python scripts\run_camera_grasp_inference.py --list-cameras --camera-backend dshow
```

If no camera appears, try MSMF:

```powershell
python scripts\run_camera_grasp_inference.py --list-cameras --camera-backend msmf
```

Use the camera index that reports `available: true`. Usually it is `0`.

## 5. Run One Camera Prediction

```powershell
python scripts\run_camera_grasp_inference.py --mode camera --camera-index 0 --camera-backend dshow --camera-width 1280 --camera-height 720 --num-frames 1 --out-dir outputs\camera_grasp_inference\camera_test --ros-json-out outputs\ros\latest_grasp_prediction.json --ros-jsonl-out outputs\ros\grasp_predictions.jsonl
```

Outputs:

```text
outputs/ros/latest_grasp_prediction.json
outputs/ros/grasp_predictions.jsonl
outputs/camera_grasp_inference/camera_test/index.html
outputs/camera_grasp_inference/camera_test/predictions.csv
```

## 6. Run Continuously

```powershell
python scripts\run_camera_grasp_inference.py --mode camera --camera-index 0 --camera-backend dshow --camera-width 1280 --camera-height 720 --num-frames 0 --period-sec 0.5 --out-dir outputs\camera_grasp_inference\live --ros-json-out outputs\ros\latest_grasp_prediction.json --ros-jsonl-out outputs\ros\grasp_predictions.jsonl
```

Stop with `Ctrl+C`.

## 7. ROS Usage

The script writes the latest prediction to:

```text
outputs/ros/latest_grasp_prediction.json
```

Your ROS node can read this file repeatedly, or consume appended messages from:

```text
outputs/ros/grasp_predictions.jsonl
```

Each JSON message includes:

```text
frame_id
object.name
object.bbox_xyxy
object.crop_mode
grasp.selected_type
grasp.selected_score
grasp.probabilities
grasp.template
limits.pose_aware = false
limits.depth_aware = false
```

## Notes

- First run may download DINOv2 model files through `torch.hub`, so internet is useful on the first device setup.
- CPU works but may be slow. CUDA GPU is used automatically if available.
- If camera capture fails, try `--camera-backend msmf` or lower the resolution to `--camera-width 640 --camera-height 480`.
- This is still a first-stage RGB grasp-type prior. It does not estimate 6D pose or hand approach trajectory.
