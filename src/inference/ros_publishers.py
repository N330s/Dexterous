from __future__ import annotations

import json


class JsonlPublisher:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, message: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message, sort_keys=True) + "\n")


class ConsolePublisher:
    def publish(self, message: dict) -> None:
        print(json.dumps(message, indent=2, sort_keys=True))


class Ros2StringPublisher:
    def __init__(self, topic: str, node_name: str = "rh56e2_grasp_prior_inference"):
        import rclpy
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.msg_type = String
        rclpy.init(args=None)
        self.node = rclpy.create_node(node_name)
        self.publisher = self.node.create_publisher(String, topic, 10)

    def publish(self, message: dict) -> None:
        msg = self.msg_type()
        msg.data = json.dumps(message, sort_keys=True)
        self.publisher.publish(msg)
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        self.node.destroy_node()
        self.rclpy.shutdown()
