# RH56E2 Grasp Taxonomy

First checkpoint for predicting coarse grasp-type probabilities from an RGB object image, then selecting an RH56E2 grasp template.

Current status:

- Project scaffold is in place.
- Nine-class grasp taxonomy and draft Feix/GRASP fine-to-coarse mapping are encoded.
- Dataset inspection and object-prior baseline scripts are available.
- YCB-Affordance / GanHand and BOP YCB-V data are available locally.

Current classes:

```text
power_grasp
precision_grasp
circular_grasp
prismatic_grasp
medium_wrap_grasp
sphere_grasp
tripod_grasp
thumb_multi_finger_grasp
light_tool_grasp
```

## Quick Start

Inspect an annotation directory:

```powershell
python scripts/inspect_ycb_affordance.py --data-root data/ycb_affordance --out-dir outputs/reports
```

Download the official YCB-Affordance grasp annotations:

```powershell
python scripts/download_ycb_affordance.py --component grasps --extract
```

Clone the official helper repository and build GanHand reports:

```powershell
git clone https://github.com/enriccorona/YCB_Affordance.git external/YCB_Affordance
python scripts/build_ganhand_reports.py
```

Download a small real-image YCB-V subset in BOP format:

```powershell
python scripts/download_bop_ycbv.py --component base --component test_bop19 --extract
```

Index BOP YCB-V instances and export ground-truth crops:

```powershell
python scripts/build_bop_ycbv_index.py
python scripts/export_bop_ycbv_crops.py --limit 100
python scripts/export_bop_ycbv_yolo.py --out-dir data/processed/yolo_ycbv_bop19_split
python scripts/train_yolo.py --epochs 1 --imgsz 320 --batch 8
python scripts/predict_yolo_grasps.py --limit 20
```

Extract DINOv2 features and train a crop-only grasp classifier:

```powershell
python scripts/extract_dinov2_features.py
python scripts/train_grasp_mlp.py
```

Create a manual validation label pack:

```powershell
python scripts/create_manual_label_pack.py
python scripts/validate_manual_labels.py
python scripts/eval_manual_labels.py
```

Create an active-labeling pack from DINOv2/object-prior disagreements:

```powershell
python scripts/predict_crop_grasp_scores.py
python scripts/create_manual_label_pack.py --manifest outputs/reports/bop_ycbv_crop_model_scores_taxonomy9.csv --out-dir outputs/manual_label_pack/grasp_crops_disagreement_v1 --strategy disagreement --per-object 5 --max-total 100
python scripts/validate_manual_labels.py --labels outputs/manual_label_pack/grasp_crops_disagreement_v1/labels_to_fill.csv
```

Run first-stage object-prior inference for ROS integration:

```powershell
python scripts/run_object_prior_inference.py --mode image --source data/processed/yolo_ycbv_bop19_split/images/val/000058_000030.png
python scripts/run_object_prior_inference.py --mode camera --source 0 --ros2-topic /rh56e2/grasp_prior_command
```

Without `--ros2-topic`, the script prints JSON grasp commands. With `--jsonl-out`, it appends the same messages to a JSONL file for a separate ROS bridge.

Create a quick visual inference gallery:

```powershell
python scripts/create_visual_inference_demo.py --max-images 75 --out-dir outputs/demos/object_prior_visual_taxonomy9_v1
```

Train/evaluate crop-only semantic grasp prediction on held-out object categories:

```powershell
python scripts/train_heldout_object_grasp_mlp.py --epochs 60 --no-class-weighted --out-dir outputs/checkpoints/dinov2_grasp_mlp_taxonomy9_heldout_objects_unweighted
```

Extract CLIP features and run the same held-out-object evaluation:

```powershell
python scripts/extract_clip_features.py --out-dir outputs/features/clip_vit_b32_bop_ycbv_taxonomy9
python scripts/train_heldout_object_grasp_mlp.py --feature-dir outputs/features/clip_vit_b32_bop_ycbv_taxonomy9 --epochs 60 --no-class-weighted --out-dir outputs/checkpoints/clip_vit_b32_grasp_mlp_taxonomy9_heldout_objects_unweighted
```

Build an object-prior baseline from a normalized labels CSV:

```powershell
python scripts/baseline_object_prior.py --labels outputs/reports/normalized_labels.csv --out outputs/reports/object_grasp_prior.json
```

Evaluate and query the GanHand object-prior baseline:

```powershell
python scripts/eval_object_prior.py
python scripts/predict_object_prior.py ycb_object_00
```

The normalized labels CSV should contain at least:

```text
object_id,fine_label
```

Optional columns such as `image_path`, `image_id`, `count`, or `weight` are preserved when possible.
