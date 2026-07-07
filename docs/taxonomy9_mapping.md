# Taxonomy-9 Mapping Note

The active grasp taxonomy is a requested nine-class engineering taxonomy:

- `power_grasp`
- `precision_grasp`
- `circular_grasp`
- `prismatic_grasp`
- `medium_wrap_grasp`
- `sphere_grasp`
- `tripod_grasp`
- `thumb_multi_finger_grasp`
- `light_tool_grasp`

The labels are derived from the Feix/GRASP-style taxonomy IDs used by GanHand/YCB-Affordance. This is a draft mapping for RH56E2 experiments, not a validated final robot-control taxonomy.

Key mappings:

- `large_diameter`, `prismatic_4_finger`, `prismatic_3_finger`, `prismatic_2_finger` -> `prismatic_grasp`
- `small_diameter`, `palmar_pinch`, `tip_pinch`, `inferior_pincer` -> `precision_grasp`
- `medium_wrap` -> `medium_wrap_grasp`
- `power_disk`, `precision_disk` -> `circular_grasp`
- `power_sphere`, `precision_sphere`, `sphere_4_finger` -> `sphere_grasp`
- `tripod`, `writing_tripod`, `tripod_variation`, `lateral_tripod`, `quadpod` -> `tripod_grasp`
- `adducted_thumb`, `lateral`, `index_finger_extension`, `parallel_extension`, `adduction_grip`, `ring` -> `thumb_multi_finger_grasp`
- `light_tool` -> `light_tool_grasp`
- `fixed_hook`, `stick`, `palmar`, `ventral` -> `power_grasp`

For real-hand work, validate these classes by logging grasp success/failure and retargeting each class to calibrated RH56E2 joint/control primitives.
