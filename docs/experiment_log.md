# Experiment Log

## Checkpoint 1

- Project scaffold created.
- Downloaded and extracted official YCB-Affordance grasp annotations under `data/ycb_affordance/`.
- Cloned official helper repo under `external/YCB_Affordance`.
- Generated GanHand taxonomy reports in `outputs/reports/`.
- Built object-prior baseline:
  - labels: `outputs/reports/normalized_labels.csv`
  - priors: `outputs/reports/ganhand_object_grasp_prior.json`
  - metrics: `outputs/reports/object_prior_metrics.json`

Note: current metrics evaluate the object-prior artifact against the same object-level taxonomy source used to build it. This is a sanity check, not a held-out generalization result.

## YCB-V Image Subset

- Full original YCB-Video dataset is about 265 GB, which is larger than the currently available local free space.
- Downloaded BOP YCB-V `base` and `test_bop19` subset from Hugging Face instead.
- Built BOP instance index:
  - `outputs/reports/bop_ycbv_instances.csv`
  - 4,125 visible object instances
- Exported clean RGB crop set:
  - `outputs/crops/bop_ycbv_full`
  - `outputs/reports/bop_ycbv_crops_full.csv`
  - 4,125 crops
- Exported YOLO-format detection dataset:
  - `data/processed/yolo_ycbv_bop19`
  - 900 RGB images
  - 900 YOLO label files

## YOLO Smoke Detector

- Exported scene split YOLO dataset:
  - `data/processed/yolo_ycbv_bop19_split`
  - 750 train images
  - 150 validation images
- Installed Ultralytics and trained `yolo11n.pt` for one smoke epoch.
- Checkpoint:
  - `outputs/yolo/ycbv_bop19_smoke_abs/weights/best.pt`
- Validation summary:
  - precision: 0.162
  - recall: 0.395
  - mAP50: 0.209
  - mAP50-95: 0.166

## YOLO Detector V1

- Trained `yolo11n.pt` for 10 epochs on `data/processed/yolo_ycbv_bop19_split`.
- Checkpoint:
  - `outputs/yolo/ycbv_bop19_yolo11n_e10/weights/best.pt`
- Validation summary:
  - precision: 0.707
  - recall: 0.625
  - mAP50: 0.676
  - mAP50-95: 0.528
- Ran detection-to-grasp-template pipeline on the first 20 validation images:
  - `outputs/predictions/yolo_grasps_e10_conf025/predictions.csv`
  - 60 detections at confidence >= 0.25
  - crops saved under `outputs/predictions/yolo_grasps_e10_conf025/crops`

## DINOv2 Crop-Only Grasp Classifier

- Extracted frozen DINOv2 ViT-S/14 features from `outputs/reports/bop_ycbv_crops_full.csv`.
- Feature cache:
  - `outputs/features/dinov2_small_bop_ycbv/train.npz`
  - `outputs/features/dinov2_small_bop_ycbv/val.npz`
- Trained crop-only MLP grasp head on weak object-prior labels.
- Checkpoint:
  - `outputs/checkpoints/dinov2_grasp_mlp/best.pt`
- Validation summary:
  - top1: 0.899
  - top2: 0.900
  - mAP: 0.843
  - BCE: 0.432

Note: because labels are object-level grasp priors copied onto crops, the object-prior baseline scores 1.0 top1/top2/mAP on this validation set. The DINOv2 crop-only model is useful as a visual weak-label baseline, not yet evidence of surpassing object identity.

## Manual Label Pack V1

- Created a balanced manual crop-labeling pack:
  - `outputs/manual_label_pack/grasp_crops_v1/contact_sheet.html`
  - `outputs/manual_label_pack/grasp_crops_v1/labels_to_fill.csv`
  - `outputs/manual_label_pack/grasp_crops_v1/images`
  - 100 crops across the 21 BOP YCB-V object classes
- Added labeling guide:
  - `docs/manual_labeling_guide.md`
- Added validation/evaluation scripts:
  - `scripts/validate_manual_labels.py`
  - `scripts/eval_manual_labels.py`
- Smoke-tested evaluation on three filled rows:
  - `outputs/manual_label_pack/grasp_crops_v1/labels_smoke.csv`
  - `outputs/reports/manual_label_eval_smoke.json`

## Manual Disagreement Label Pack V1

- Scored all BOP YCB-V crops with both object-prior and DINOv2 crop-only grasp probabilities:
  - `outputs/reports/bop_ycbv_crop_model_scores.csv`
  - `outputs/reports/bop_ycbv_crop_model_scores.summary.json`
  - 4,125 scored crops
  - mean prior/DINOv2 L1 disagreement: 0.161
- Created an active-labeling pack from the highest prior-vs-DINOv2 disagreements per object:
  - `outputs/manual_label_pack/grasp_crops_disagreement_v1/contact_sheet.html`
  - `outputs/manual_label_pack/grasp_crops_disagreement_v1/labels_to_fill.csv`
  - `outputs/manual_label_pack/grasp_crops_disagreement_v1/images`
  - 100 crops across the 20 represented BOP YCB-V object classes
  - mean selected disagreement: 0.510
- Validation command reported `complete_rows=0 total_rows=100`, as expected for an unfilled label pack.

## First-Stage Real-Hand Inference Skeleton

- Added object-prior inference pipeline:
  - `src/inference/grasp_pipeline.py`
  - `src/inference/ros_publishers.py`
  - `scripts/run_object_prior_inference.py`
- Added real-hand next-step plan:
  - `docs/real_hand_next_steps.md`
- Current inference path:
  - RGB image or camera frame
  - YOLO YCB object detection
  - object id to GanHand/YCB-Affordance prior
  - RH56E2 template selection
  - console/JSONL output or optional ROS2 `std_msgs/String`

## Taxonomy-9 Retrain

- Replaced the previous 5-class coarse taxonomy with the requested 9-class taxonomy:
  - `power_grasp`
  - `precision_grasp`
  - `circular_grasp`
  - `prismatic_grasp`
  - `medium_wrap_grasp`
  - `sphere_grasp`
  - `tripod_grasp`
  - `thumb_multi_finger_grasp`
  - `light_tool_grasp`
- Updated draft Feix/GRASP numeric mapping:
  - `src/taxonomy/mapping.py`
  - `configs/feix_numeric_mapping.yaml`
  - `configs/label_mapping.yaml`
  - `configs/rh56e2_grasp_templates.yaml`
- Rebuilt GanHand/YCB-Affordance priors:
  - `outputs/reports/ganhand_object_grasp_prior.csv`
  - `outputs/reports/ganhand_object_grasp_prior.json`
- Rebuilt the full BOP YCB-V crop dataset with taxonomy-9 targets:
  - `outputs/reports/bop_ycbv_instances.csv`
  - `outputs/reports/bop_ycbv_crops_full.csv`
  - 4,125 crops
- Extracted DINOv2 ViT-S/14 features on the full crop set:
  - `outputs/features/dinov2_small_bop_ycbv_taxonomy9/train.npz`
  - `outputs/features/dinov2_small_bop_ycbv_taxonomy9/val.npz`
  - 3,375 train crops and 750 validation crops
- Trained taxonomy-9 DINOv2 crop-only MLP:
  - `outputs/checkpoints/dinov2_grasp_mlp_taxonomy9/best.pt`
  - top1: 0.884
  - top2: 0.925
  - mAP: 0.820
  - BCE: 0.333
- Generated taxonomy-9 crop scores and visual demo:
  - `outputs/reports/bop_ycbv_crop_model_scores_taxonomy9.csv`
  - `outputs/demos/object_prior_visual_taxonomy9_v1/index.html`

Note: these metrics are still against weak object-prior crop labels, not real hand outcome labels.

## Semantic Held-Out Object Evaluation

- Added crop-only held-out object training/evaluation:
  - `scripts/train_heldout_object_grasp_mlp.py`
  - `tests/test_heldout_object_training.py`
- Held out 7 object categories:
  - `005_tomato_soup_can`
  - `011_banana`
  - `024_bowl`
  - `025_mug`
  - `037_scissors`
  - `051_large_clamp`
  - `061_foam_brick`
- Train split:
  - 14 objects
  - 2,925 crops
- Held-out split:
  - 7 objects
  - 1,200 crops
- Best current crop-only result:
  - checkpoint: `outputs/checkpoints/dinov2_grasp_mlp_taxonomy9_heldout_objects_unweighted/best.pt`
  - mAP: 0.515
  - top1: 0.512
  - top2: 0.670
  - BCE: 0.470
- Baseline global train prior:
  - mAP: 0.352
  - top1: 0.500
  - top2: 0.625
- Report:
  - `outputs/reports/semantic_heldout_object_eval.md`

Interpretation: DINOv2 crop-only features show some semantic transfer beyond memorized object IDs, but rare classes remain weak and `light_tool_grasp` still has no positive crop support.

## CLIP Held-Out Object Evaluation

- Added CLIP/OpenCLIP feature extraction:
  - `scripts/extract_clip_features.py`
  - `outputs/features/clip_vit_b32_bop_ycbv_taxonomy9/train.npz`
  - `outputs/features/clip_vit_b32_bop_ycbv_taxonomy9/val.npz`
- Installed dependency:
  - `open_clip_torch`
- Trained CLIP ViT-B/32 held-out object models:
  - `outputs/checkpoints/clip_vit_b32_grasp_mlp_taxonomy9_heldout_objects_unweighted/best.pt`
  - `outputs/checkpoints/clip_vit_b32_grasp_mlp_taxonomy9_heldout_objects_weighted/best.pt`
- Results:
  - CLIP unweighted: mAP 0.439, top1 0.500, top2 0.638
  - CLIP weighted: mAP 0.437, top1 0.417, top2 0.662
  - DINOv2 unweighted remains better: mAP 0.515, top1 0.512, top2 0.670
- Report:
  - `outputs/reports/clip_vs_dinov2_semantic_heldout_eval.md`

Interpretation: CLIP ViT-B/32 did not improve this weak-label held-out-object benchmark. DINOv2 remains the best current crop-only semantic prior encoder.
