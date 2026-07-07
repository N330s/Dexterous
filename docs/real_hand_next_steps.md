# Real-Hand Dataset and First-Stage Inference Plan

## Goal

Move from object-level affordance priors toward a real RH56E2 grasp-type policy that uses the camera, the hand, and eventually pose/contact outcomes.

## Stage 0: Current First-Stage Baseline

- Input: one RGB camera frame.
- Detector: YOLO trained on YCB-V object classes.
- Grasp decision: object id -> GanHand/YCB-Affordance object prior -> RH56E2 template.
- Output: JSON message for ROS, optionally published as `std_msgs/String`.
- Limitation: no 6D pose, no depth, no hand state, and no contact feedback are used.

This is useful as a wiring baseline: it validates camera -> perception -> grasp-type command -> ROS integration.

## Stage 1: ROS Wiring

Recommended topic:

```text
/rh56e2/grasp_prior_command
```

Message format for the first prototype is JSON in `std_msgs/String`:

```json
{
  "frame_id": "camera_color_optical_frame",
  "object": {
    "object_name": "025_mug",
    "confidence": 0.83,
    "bbox_xyxy": [100.0, 80.0, 220.0, 240.0]
  },
  "grasp": {
    "selected_type": "power_grasp",
    "template": {
      "preshape": "all_fingers_open_power",
      "approach": "palm_aligned_to_object_center",
      "closing_policy": "close_all_until_contact_or_joint_limit"
    }
  }
}
```

Later, replace this with a typed ROS message once the fields stabilize.

## Stage 2: Real-Hand Data Collection

For each grasp attempt, log:

- RGB image before grasp.
- Object detection result and selected object id.
- Selected grasp type/template.
- Hand preshape command.
- Hand joint states before/after closing.
- Tactile/contact signals if available.
- Success label: success/failure/partial.
- Failure reason when obvious: missed object, wrong approach, slipped, collision, unstable, unreachable.

If possible, also log:

- Camera intrinsics.
- Depth image or point cloud.
- Estimated 6D object pose.
- Hand/world transform.

## Stage 3: Pose-Aware Upgrade

Add pose information to the training rows:

- object rotation and translation relative to camera,
- camera intrinsics,
- visible mask/bbox,
- approach direction or hand pose at execution time.

Then train/evaluate models that compare:

- object prior only,
- RGB crop only,
- RGB crop + object id,
- RGB crop + object id + pose,
- RGB/depth/mask + pose + hand state.

## Stage 4: Learning Target

The practical target should be outcome-aware:

```text
P(grasp_type succeeds | image, object, pose, hand state)
```

That is better than only predicting which grasp type is semantically plausible.
