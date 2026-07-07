# External AI-Assisted Label Workflow

This workflow creates reviewable external grasp labels for the 9-class taxonomy. These labels are not robot-trial ground truth; treat them as `ai_visual_affordance_rule` pseudo-labels until reviewed.

## Create A Label Pack

```powershell
python scripts\create_external_ai_label_pack.py --source data\external_mixed_objects_v2 --target-count 100 --per-class-cap 10 --out-dir outputs\manual_label_pack\external_ai_visual_mixed_v1 --conf 0.18
```

Optional image download modes:

```powershell
python scripts\create_external_ai_label_pack.py --source data\external_coco_val2017_demo --download-coco --out-dir outputs\manual_label_pack\external_ai_visual_coco_v1
python scripts\create_external_ai_label_pack.py --source data\external_commons_objects_v1 --download-commons --commons-per-query 3 --out-dir outputs\manual_label_pack\external_ai_visual_commons_v1
```

## Review

Open:

```text
outputs/manual_label_pack/external_ai_visual_mixed_v1/index.html
```

Edit:

```text
outputs/manual_label_pack/external_ai_visual_mixed_v1/labels_to_review.csv
```

Review rules:

- Keep the primary grasp at `1.0` only if it is natural for the visible crop.
- Keep plausible secondary grasps at `0.5`.
- Set wrong classes to `0.0`.
- Save the corrected file as `labels_reviewed.csv`.

## Use

Use `labels_reviewed.csv` first as an external validation set. Fine-tune only after obvious label mistakes are corrected, otherwise the model will learn our labeling bias.
