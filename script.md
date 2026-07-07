python scripts\run_camera_grasp_inference.py --list-cameras --camera-backend dshow

python scripts\run_camera_grasp_inference.py --list-cameras --camera-backend msmf

python scripts\run_camera_grasp_inference.py --mode camera --camera-index 0 --camera-backend dshow --camera-width 1280 --camera-height 720 --num-frames 1 --out-dir outputs\camera_grasp_inference\camera_test --ros-json-out outputs\ros\latest_grasp_prediction.json --ros-jsonl-out outputs\ros\grasp_predictions.jsonl

python scripts\run_camera_grasp_inference.py --mode camera --camera-index 0 --num-frames 0