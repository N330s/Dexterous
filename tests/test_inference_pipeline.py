from src.baselines.object_prior import ObjectPriorBaseline
from src.inference.grasp_pipeline import Detection, select_messages


def test_select_messages_builds_object_prior_grasp_command():
    baseline = ObjectPriorBaseline(
        {
            "ycb_object_21": {
                "power_grasp": 0.2,
                "precision_grasp": 0.9,
                "circular_grasp": 0.0,
                "prismatic_grasp": 0.0,
                "medium_wrap_grasp": 0.0,
                "sphere_grasp": 0.1,
                "tripod_grasp": 0.0,
                "thumb_multi_finger_grasp": 0.3,
                "light_tool_grasp": 0.0,
            }
        }
    )
    templates = {
        "precision_grasp": {
            "preshape": "thumb_index_open",
            "active_fingers": ["thumb", "index"],
            "approach": "align_thumb_index_with_object_center",
            "closing_policy": "close_thumb_index_until_contact",
        }
    }
    detection = Detection(bbox_xyxy=(10.0, 20.0, 110.0, 220.0), confidence=0.8, class_index=13)

    messages = select_messages([detection], baseline, templates, frame_id="camera", max_detections=1, stamp=123.0)

    assert len(messages) == 1
    message = messages[0]
    assert message["stamp"] == 123.0
    assert message["frame_id"] == "camera"
    assert message["object"]["object_name"] == "025_mug"
    assert message["object"]["object_id"] == "ycb_object_21"
    assert message["object"]["bbox_center_xy"] == [60.0, 120.0]
    assert message["grasp"]["selected_type"] == "precision_grasp"
    assert message["limits"]["pose_aware"] is False
