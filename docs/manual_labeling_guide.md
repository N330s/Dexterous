# Manual Grasp Labeling Guide

Use `outputs/manual_label_pack/grasp_crops_v1/contact_sheet.html` to inspect crops.
Fill `outputs/manual_label_pack/grasp_crops_v1/labels_to_fill.csv`.

Labels:

- `1.0`: clearly valid and natural for the visible object/crop.
- `0.5`: plausible secondary grasp.
- `0.0`: not appropriate.

Classes:

- `power_grasp`: whole-hand power-style hold.
- `precision_grasp`: fingertip precision grasp, usually thumb-index.
- `circular_grasp`: disk/rim/circular-face grasp.
- `prismatic_grasp`: grasp around a prismatic or elongated body.
- `medium_wrap_grasp`: medium-diameter wrap grasp.
- `sphere_grasp`: fingers surround a sphere-like object.
- `tripod_grasp`: thumb, index, and middle grasp.
- `thumb_multi_finger_grasp`: thumb opposed against multiple supporting fingers.
- `light_tool_grasp`: light tool/handle-style grasp.

Prefer the visible crop over the object name. If a handle is hidden, do not label handle-driven grasps as strongly valid.
