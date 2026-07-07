# Plan: Pretrained Object-to-Grasp-Type Prediction with YCB-Affordance

## Goal

Build the first checkpoint of the RH56E2 dexterous-hand project:

> Given an RGB image of an object, predict a coarse grasp-type distribution that can later select an RH56E2 grasp template.

This checkpoint does **not** predict RH56E2 joint angles yet. It predicts the grasp type, such as:

- `power_wrap`
- `spherical_enveloping`
- `tripod`
- `precision_pinch`
- `lateral_pinch`
- optional later: `hook_handle`

The model should output a **multi-label probability distribution**, not a single hard class, because many objects can be grasped in multiple valid ways.

Example output:

```text
object: bottle
power_wrap: 0.86
tripod: 0.34
precision_pinch: 0.08
lateral_pinch: 0.02
spherical_enveloping: 0.01
```

---

## Main Idea

Use pretrained models as much as possible:

```text
RGB image
   ↓
pretrained YOLO detector / segmenter
   ↓
object crop + object mask + object class
   ↓
pretrained visual encoder
   ↓
grasp-type classifier
   ↓
coarse grasp-type distribution
```

YOLO is used mainly for **object localization**, not as the whole grasp predictor. The grasp-type prediction should be handled by a separate classifier using object crop, object name, mask, and possibly object geometry features.

---

## Dataset Choice

### Primary Dataset: YCB-Affordance / GanHand

Use YCB-Affordance first because it is closest to the first checkpoint:

```text
RGB image / YCB object
→ grasp type according to Feix-style grasp taxonomy
```

The dataset is associated with GanHand. It contains YCB object images and grasp annotations according to a 33-class grasp taxonomy.

Useful sources:

- GanHand project page: https://enriccorona.github.io/ganhand/
- GanHand paper: https://openaccess.thecvf.com/content_CVPR_2020/html/Corona_GanHand_Predicting_Human_Grasp_Affordances_in_Multi-Object_Scenes_CVPR_2020_paper.html
- GanHand GitHub: https://github.com/enriccorona/GanHand

### Secondary Dataset: Dexonomy

Use later if we want larger-scale object-shape-to-taxonomy pretraining.

Possible use:

```text
object mesh / point cloud
→ GRASP taxonomy type
```

But for the first checkpoint, YCB-Affordance is easier because it is closer to RGB image input.

---

## Label Strategy

### Do not train directly on all 33 classes first

The full Feix/GRASP taxonomy is too detailed for the first RH56E2 checkpoint. Instead, map fine labels into a smaller RH56E2-compatible set.

### Coarse label set

| Coarse class | Meaning | Example objects |
|---|---|---|
| `power_wrap` | whole-hand enclosing grasp | bottle, can, large cylinder, box |
| `spherical_enveloping` | fingers surround round object | ball, orange-like object |
| `tripod` | thumb + index + middle | marker, small cylinder, small tool |
| `precision_pinch` | thumb + index fingertip | small cube, eraser, small part |
| `lateral_pinch` | thumb presses object against side/index region | card, thin object, flat box |
| `hook_handle` | fingers hook around a handle | mug handle, ring, handle object |

For the very first version, use only 5 classes and leave `hook_handle` for later if the dataset mapping is unclear.

---

## Fine-to-Coarse Mapping Draft

This mapping should be finalized after checking the exact YCB-Affordance label names.

| Fine taxonomy family | Coarse RH56E2 class |
|---|---|
| Large diameter, medium wrap, power disk, power sphere | `power_wrap` |
| Sphere-related grasps | `spherical_enveloping` |
| Tripod, three-finger precision | `tripod` |
| Tip pinch, precision disk, small diameter | `precision_pinch` |
| Lateral, key grasp | `lateral_pinch` |
| Hook, handle-oriented grasp | `hook_handle` |

Important: if one object/image has multiple valid fine-grasp annotations, aggregate them into a soft multi-label target.

Example:

```text
fine labels for one object:
large_diameter: 70
tripod: 20
tip_pinch: 10

coarse target:
power_wrap = 0.70
tripod = 0.20
precision_pinch = 0.10
lateral_pinch = 0.00
spherical_enveloping = 0.00
```

---

## Model Stages

## Stage 0: Dataset Inspection

### Objective

Confirm the exact structure of YCB-Affordance annotations.

### Tasks

- Download or locate YCB-Affordance / GanHand files.
- Inspect annotation format.
- Check whether labels are attached to:
  - image-level object,
  - object instance,
  - object pose,
  - hand pose,
  - grasp type.
- Count number of samples per fine grasp type.
- Count number of samples per coarse class after mapping.

### Deliverables

```text
data_report.md
label_distribution.csv
fine_to_coarse_mapping.yaml
```

### Success Criteria

- We can load one image.
- We can load its object identity / object instance.
- We can load at least one grasp taxonomy label.
- We can convert that label to a coarse RH56E2-compatible class.

---

## Stage 1: YOLO Object Localization

### Objective

Use a pretrained YOLO model to localize the object and produce object crops/masks.

### Why YOLO first?

YOLO gives a practical robotics-style front end:

```text
raw RGB scene → object box/mask → object crop for grasp-type classifier
```

This is useful later for real RH56E2 experiments, where the camera will observe the table and object rather than a clean cropped image.

### Model Choice

Start with Ultralytics pretrained YOLO.

Recommended order:

1. `yolo11n` or `yolo11s` for stable object detection.
2. `yolo11n-seg` or `yolo11s-seg` if object masks are needed.
3. YOLO26 can be tested later if your environment supports it cleanly.

### Tasks

- Prepare YCB-style detection labels if available.
- If bounding boxes are not available, generate them from object masks or projected object pose if possible.
- Fine-tune YOLO on YCB objects.
- Export crops for the grasp-type classifier.

### Output per image

```json
{
  "image_id": "...",
  "object_id": "...",
  "bbox": [x1, y1, x2, y2],
  "mask_path": "optional/path/to/mask.png",
  "crop_path": "path/to/crop.png"
}
```

### Success Criteria

- Object detection mAP is acceptable on held-out YCB images.
- Crop quality is visually good enough for grasp-type classification.
- The detector works on a few real photos from our camera setup.

---

## Stage 2: Object-Prior Baseline

### Objective

Build a simple baseline using only object identity.

This is important because object category is already highly informative for grasp type.

### Method

From training data, compute:

```text
P(coarse_grasp_type | object_id)
```

Example:

```text
bottle:
  power_wrap: 0.82
  tripod: 0.21
  precision_pinch: 0.05

card:
  lateral_pinch: 0.79
  precision_pinch: 0.32
```

### Inference

YOLO detects object class, then lookup prior distribution.

```text
RGB image → YOLO object class → object prior → grasp-type distribution
```

### Why this baseline matters

If a learned visual classifier cannot beat this baseline, the model is probably only memorizing object category and not learning useful visual information.

### Deliverables

```text
object_grasp_prior.json
baseline_object_prior.py
```

### Metrics

- top-1 coarse grasp accuracy
- top-2 coarse grasp accuracy
- mean average precision for multi-label prediction
- KL divergence / cross-entropy against soft target distribution

---

## Stage 3: Visual Grasp-Type Classifier

### Objective

Train a model that predicts grasp-type distribution from object appearance.

### Input

Use one or more of:

```text
object crop RGB
object mask
object class embedding
simple geometry features, optional
```

### Output

```text
5-class or 6-class grasp-type probability vector
```

Use sigmoid outputs for multi-label learning.

### Model Variants

#### Model A: Crop-only classifier

```text
object crop RGB
   ↓
pretrained visual encoder
   ↓
MLP
   ↓
grasp-type probabilities
```

Recommended encoders:

- DINOv2 small/base
- CLIP ViT-B/32 or ViT-B/16
- ResNet50 ImageNet pretrained
- YOLO classification backbone, optional

#### Model B: Crop + object ID classifier

```text
object crop RGB
+ object ID embedding
   ↓
classifier
   ↓
grasp-type probabilities
```

This is likely stronger and more stable.

#### Model C: Crop + mask classifier

```text
RGB crop + binary object mask
   ↓
classifier
   ↓
grasp-type probabilities
```

This is closer to GanHand, which uses object shape/location information as part of its grasp prediction pipeline.

#### Model D: Crop + object ID + geometry features

```text
RGB crop
+ object ID embedding
+ [bbox width, bbox height, aspect ratio, mask area]
   ↓
classifier
   ↓
grasp-type probabilities
```

This is probably the best first practical model.

### Loss

Use binary cross-entropy for multi-label targets:

```text
BCEWithLogitsLoss(predicted_logits, soft_or_binary_targets)
```

If the labels are distributions from annotation counts, also test KL-divergence / soft cross-entropy.

### Training Strategy

1. Freeze pretrained visual encoder.
2. Train classifier head.
3. Unfreeze last few blocks of encoder.
4. Fine-tune with low learning rate.

### Deliverables

```text
train_grasp_classifier.py
configs/grasp_classifier_ycb.yaml
checkpoints/best_grasp_classifier.pt
```

### Success Criteria

- Beats object-prior baseline on held-out objects or held-out scenes.
- Produces sensible predictions on our own real object photos.

---

## Stage 4: Generalization Test

### Objective

Check whether the model is learning object geometry/appearance or only memorizing YCB object IDs.

### Evaluation Splits

Use multiple splits:

| Split | Meaning |
|---|---|
| Random image split | easiest; same objects appear in train/test |
| Held-out scene split | tests robustness to camera/view/background |
| Held-out object instance/category split | hardest and most important |
| Real photo test set | photos from our own camera setup |

### Real Photo Test Set

Capture 5–10 photos each of:

- bottle / cylinder
- marker / small cylinder
- ball
- cube / box
- card / thin object
- mug or handle object
- small eraser-like object

Manually assign expected coarse grasp labels for sanity checking.

### Metrics

For multi-label output:

```text
mAP
macro F1
top-1 accuracy
top-2 accuracy
calibration error
```

For robotics usefulness:

```text
top-1 grasp type seems executable by RH56E2
top-2 contains a reasonable RH56E2 grasp type
```

---

## Stage 5: RH56E2 Template Connection

### Objective

Connect predicted grasp type to RH56E2 templates, but do not run full real-hand experiments yet.

### Template Library

Create a file:

```text
rh56e2_grasp_templates.yaml
```

Example structure:

```yaml
power_wrap:
  preshape: "open_all_fingers"
  active_fingers: [thumb, index, middle, ring, little]
  approach: "side_or_front_side"
  closing_policy: "close_until_tactile_or_joint_limit"

tripod:
  preshape: "thumb_index_middle_open"
  active_fingers: [thumb, index, middle]
  approach: "front_top"
  closing_policy: "close_thumb_index_middle_until_contact"

precision_pinch:
  preshape: "thumb_index_open"
  active_fingers: [thumb, index]
  approach: "align_thumb_index_with_object_center"
  closing_policy: "close_thumb_index_until_contact"

lateral_pinch:
  preshape: "thumb_open_index_side_support"
  active_fingers: [thumb, index]
  approach: "side_of_thin_object"
  closing_policy: "thumb_press_against_index_side"

spherical_enveloping:
  preshape: "wide_open_hand"
  active_fingers: [thumb, index, middle, ring, little]
  approach: "palm_to_object_center"
  closing_policy: "distributed_close_until_contact"
```

### Output of Checkpoint 1

```text
RGB image
→ detected object
→ predicted grasp type distribution
→ selected RH56E2 template name
```

Example:

```json
{
  "object": "bottle",
  "predicted_grasps": {
    "power_wrap": 0.87,
    "tripod": 0.33,
    "precision_pinch": 0.05,
    "lateral_pinch": 0.02,
    "spherical_enveloping": 0.01
  },
  "selected_template": "power_wrap"
}
```

---

## Recommended Repository Structure

```text
rh56e2_grasp_taxonomy/
├── README.md
├── plan.md
├── data/
│   ├── raw/
│   ├── processed/
│   ├── ycb_affordance/
│   └── real_photos/
├── configs/
│   ├── yolo_ycb.yaml
│   ├── grasp_classifier_ycb.yaml
│   └── label_mapping.yaml
├── scripts/
│   ├── inspect_ycb_affordance.py
│   ├── build_label_mapping.py
│   ├── export_object_crops.py
│   ├── train_yolo.py
│   ├── train_grasp_classifier.py
│   ├── eval_grasp_classifier.py
│   └── predict_real_image.py
├── src/
│   ├── datasets/
│   │   └── ycb_affordance.py
│   ├── models/
│   │   ├── visual_encoder.py
│   │   └── grasp_classifier.py
│   ├── taxonomy/
│   │   ├── mapping.py
│   │   └── rh56e2_templates.py
│   └── utils/
├── outputs/
│   ├── crops/
│   ├── checkpoints/
│   ├── predictions/
│   └── reports/
└── docs/
    ├── data_report.md
    ├── experiment_log.md
    └── failure_cases.md
```

---

## Milestones

## Milestone 1: Dataset Loading

### Goal

Load YCB-Affordance images and taxonomy labels.

### Done When

- One script can print image path, object ID, fine grasp label, and coarse label.
- Label distribution is saved.
- Fine-to-coarse mapping is implemented.

---

## Milestone 2: Object Crop Pipeline

### Goal

Use YOLO or ground-truth object localization to crop the object.

### Done When

- Object crops are generated for train/val/test.
- Crops are visually inspected.
- Detector works on several own-camera real photos.

---

## Milestone 3: Object-Prior Baseline

### Goal

Build the simplest baseline:

```text
object ID → grasp-type distribution
```

### Done When

- Baseline metrics are reported.
- Top predictions make sense qualitatively.

---

## Milestone 4: Pretrained Visual Classifier

### Goal

Train a crop-based grasp-type classifier.

### Done When

- Model beats or matches object-prior baseline.
- Model outputs sensible predictions on own real photos.

---

## Milestone 5: RH56E2 Template Selection

### Goal

Map predicted grasp type to RH56E2 grasp template name.

### Done When

- Given a real RGB image, the system returns:
  - detected object,
  - grasp-type probabilities,
  - selected RH56E2 template.

---

## Initial Experiments

## Experiment 1: Object Prior vs Visual Model

Compare:

1. Object prior only
2. Crop-only visual classifier
3. Crop + object ID classifier
4. Crop + object ID + geometry features classifier

Expected result:

```text
object prior should be strong
visual model should help when object pose, size, or visible geometry matters
```

---

## Experiment 2: YOLO Crop vs Ground-Truth Crop

Compare:

1. Ground-truth crop/mask
2. YOLO detection crop
3. YOLO segmentation mask, if available

Expected result:

```text
ground-truth crop gives upper bound
YOLO crop shows realistic deployment performance
```

---

## Experiment 3: Real Photo Sanity Test

Use own camera photos of simple objects.

Compare prediction quality for:

- clean background
- cluttered background
- different object poses
- partial occlusion
- single object vs multiple objects

Expected result:

```text
model should correctly rank obvious grasps:
bottle → power_wrap
ball → spherical_enveloping
card → lateral_pinch
small cube → precision_pinch/tripod
```

---

## Practical Training Config Draft

```yaml
experiment_name: ycb_affordance_grasp_type_v1
num_classes: 5
classes:
  - power_wrap
  - spherical_enveloping
  - tripod
  - precision_pinch
  - lateral_pinch

input:
  image_size: 224
  use_object_crop: true
  use_object_mask: false
  use_object_id: true
  use_geometry_features: true

model:
  visual_encoder: dinov2_small
  freeze_encoder_epochs: 5
  classifier_hidden_dim: 512
  dropout: 0.2

training:
  loss: bce_with_logits
  optimizer: adamw
  lr_head: 1.0e-3
  lr_encoder: 1.0e-5
  batch_size: 64
  epochs: 30
  early_stopping_patience: 5

metrics:
  - top1_accuracy
  - top2_accuracy
  - macro_f1
  - mean_average_precision
```

---

## Risks and How to Handle Them

## Risk 1: YCB-Affordance access / format is inconvenient

Fallback:

- Use GanHand annotations if available.
- Use object-level grasp priors from published labels.
- Use Dexonomy for taxonomy labels from object geometry.
- Manually label a small YCB-style subset into 5 classes.

## Risk 2: Model only memorizes object names

Mitigation:

- Include held-out object/category split.
- Compare against object-prior baseline.
- Add real photo test set.

## Risk 3: Human grasp taxonomy does not transfer to RH56E2

Mitigation:

- Use only coarse RH56E2-compatible classes.
- Validate with RH56E2 templates later.
- Treat prediction as a proposal, not final robot command.

## Risk 4: YOLO detection is unnecessary for clean dataset images

Mitigation:

- Still use YOLO because deployment needs object localization.
- Compare ground-truth crop vs YOLO crop.

---

## What Not to Do Yet

Do not start with:

- direct RH56E2 joint prediction,
- diffusion policy,
- full 33-class taxonomy,
- full multi-camera reconstruction,
- tactile closed-loop learning.

Those are later stages. The first checkpoint should stay simple:

```text
object image → coarse grasp-type distribution → RH56E2 template name
```

---

## Final Checkpoint Definition

Checkpoint 1 is successful when the system can do this:

```text
Input:
    RGB image from one camera

Output:
    detected object crop
    predicted coarse grasp-type probabilities
    selected RH56E2 grasp template
```

Example:

```text
Input: photo of a bottle
Output:
    object: bottle
    power_wrap: 0.88
    tripod: 0.29
    precision_pinch: 0.06
    lateral_pinch: 0.02
    spherical_enveloping: 0.01
    selected_template: power_wrap
```

This is the cleanest first step toward real RH56E2 grasping.
