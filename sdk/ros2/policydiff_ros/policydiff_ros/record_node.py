"""ROS 2 recorder node CLI for PolicyDiff.

Example:
    ros2 run policydiff_ros record \\
        --state /joint_states:position \\
        --action /cmd:data \\
        --rate 50 -o run.pdrec.jsonl

CLI argument parsing and recorder construction intentionally avoid importing
``rclpy`` so they can be unit-tested without a ROS 2 installation.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys
from typing import Any

from .recorder_core import TopicRecorder, normalize_msg_type


def parse_topic_types(entries: Sequence[str] | None) -> dict[str, str]:
    """Parse ``TOPIC=MSG_TYPE`` CLI overrides into a normalized mapping."""
    mapping: dict[str, str] = {}
    for raw in entries or ():
        topic, sep, msg_type = raw.partition("=")
        topic = topic.strip()
        msg_type = msg_type.strip()
        if not sep or not topic or not msg_type:
            raise ValueError(
                f"Invalid --topic-type {raw!r}; expected TOPIC=MSG_TYPE "
                "(e.g. /joint_states=sensor_msgs/msg/JointState)"
            )
        mapping[topic] = normalize_msg_type(msg_type)
    return mapping


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``ros2 run policydiff_ros record``."""
    parser = argparse.ArgumentParser(
        prog="ros2 run policydiff_ros record",
        description=(
            "Record ROS 2 topics onto a fixed-rate clock in PolicyDiff "
            "streaming .pdrec.jsonl[.gz] format."
        ),
    )
    parser.add_argument(
        "--state",
        action="append",
        required=True,
        metavar="TOPIC[:FIELD]",
        help="State topic spec (repeatable), e.g. /joint_states:position.",
    )
    parser.add_argument(
        "--action",
        action="append",
        required=True,
        metavar="TOPIC[:FIELD]",
        help="Action topic spec (repeatable), e.g. /cmd:data.",
    )
    parser.add_argument(
        "--reward",
        default=None,
        metavar="TOPIC[:FIELD]",
        help="Optional scalar reward topic spec, e.g. /reward:data.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        required=True,
        metavar="HZ",
        help="Fixed sampling rate in Hz (e.g. 50 -> dt=0.02s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        metavar="PATH",
        help="Output streaming file path (.pdrec.jsonl or .pdrec.jsonl.gz).",
    )
    parser.add_argument(
        "--task",
        default="ROS2",
        help="Task label written to the recording header (default: ROS2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Integer seed written to the recording header (default: 0).",
    )
    parser.add_argument(
        "--name",
        default="ROS2",
        help="Run display name written to the header (default: ROS2).",
    )
    parser.add_argument(
        "--source",
        default="Hardware",
        help="Run source label written to the header (default: Hardware).",
    )
    parser.add_argument(
        "--outcome",
        default="Recorded",
        help="Outcome label written to the header and summary (default: Recorded).",
    )
    parser.add_argument(
        "--autostart",
        dest="autostart",
        action="store_true",
        default=True,
        help="Start recording immediately (default).",
    )
    parser.add_argument(
        "--no-autostart",
        "--wait-for-service",
        dest="autostart",
        action="store_false",
        help="Wait for a ~/start Trigger service call before recording.",
    )
    parser.add_argument(
        "--node-name",
        default="policydiff_recorder",
        help="ROS 2 node name (default: policydiff_recorder).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        metavar="N",
        help="Automatically stop, flush, and exit after N recorded frames.",
    )
    parser.add_argument(
        "--qos-depth",
        type=int,
        default=10,
        metavar="N",
        help="Subscription QoS queue depth (default: 10).",
    )
    parser.add_argument(
        "--qos-reliability",
        choices=["best_effort", "reliable"],
        default="best_effort",
        help=(
            "Subscription reliability (default: best_effort). A best-effort "
            "subscription receives from both reliable and best-effort publishers; "
            "'reliable' never connects to best-effort publishers such as many "
            "camera and IMU drivers."
        ),
    )
    parser.add_argument(
        "--topic-type",
        action="append",
        default=[],
        metavar="TOPIC=TYPE",
        help=(
            "Explicit ROS message type override for a topic (repeatable), "
            "e.g. /joint_states=sensor_msgs/msg/JointState."
        ),
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments without importing ``rclpy``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("--max-frames must be at least 2")
    if args.qos_depth < 1:
        parser.error("--qos-depth must be at least 1")
    try:
        args.topic_types = parse_topic_types(args.topic_type)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def build_recorder(args: argparse.Namespace) -> TopicRecorder:
    """Create a ``TopicRecorder`` configured from parsed CLI arguments."""
    return TopicRecorder(
        args.output,
        state=args.state,
        action=args.action,
        reward=args.reward,
        rate_hz=args.rate,
        task=args.task,
        seed=args.seed,
        name=args.name,
        source=args.source,
        outcome=args.outcome,
    )


def _create_ros_node(args: argparse.Namespace) -> Any:
    """Instantiate the rclpy Node wrapping ``TopicRecorder``."""
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosidl_runtime_py.utilities import get_message
    from std_srvs.srv import Trigger

    class PolicyDiffRecorderNode(Node):
        def __init__(self) -> None:
            super().__init__(args.node_name)
            self.recorder = build_recorder(args)
            self._topic_types: dict[str, str] = dict(args.topic_types)
            self._subscriptions_by_topic: dict[str, Any] = {}
            self._qos = QoSProfile(
                depth=args.qos_depth,
                reliability=(
                    ReliabilityPolicy.RELIABLE
                    if getattr(args, "qos_reliability", "best_effort") == "reliable"
                    else ReliabilityPolicy.BEST_EFFORT
                ),
            )
            self._max_frames: int | None = args.max_frames
            self._should_exit = False
            self._shutdown_done = False

            self._start_srv = self.create_service(
                Trigger, "~/start", self._handle_start
            )
            self._stop_srv = self.create_service(
                Trigger, "~/stop", self._handle_stop
            )

            self._discover_topics()
            self._discovery_timer = self.create_timer(0.2, self._discover_topics)
            self._sample_timer = self.create_timer(self.recorder.dt, self._on_tick)

            if args.autostart:
                self.recorder.start()
                self.get_logger().info(
                    f"Recording to {self.recorder.output_path} at "
                    f"{self.recorder.rate_hz:g} Hz (topics: {self.recorder.topics})"
                )
            else:
                self.get_logger().info(
                    f"Ready (waiting for ~/start service call) -> "
                    f"{self.recorder.output_path} (topics: {self.recorder.topics})"
                )

        @property
        def should_exit(self) -> bool:
            return self._should_exit

        def _subscribe(self, topic: str, msg_type: str) -> None:
            canonical = normalize_msg_type(msg_type)
            try:
                msg_cls = get_message(canonical)
            except Exception as exc:
                self.get_logger().error(
                    f"Failed to load message type {canonical!r} for topic {topic!r}: {exc}"
                )
                return

            def _callback(msg: Any, _topic: str = topic, _type: str = canonical) -> None:
                try:
                    self.recorder.on_message(_topic, _type, msg)
                except Exception as exc:
                    self.get_logger().warning(
                        f"Skipping message on {_topic!r} ({_type}): {exc}"
                    )

            sub = self.create_subscription(msg_cls, topic, _callback, self._qos)
            self._subscriptions_by_topic[topic] = sub
            self._topic_types[topic] = canonical
            self.get_logger().info(f"Subscribed to {topic} [{canonical}]")

        def _discover_topics(self) -> None:
            pending = [
                topic
                for topic in self.recorder.topics
                if topic not in self._subscriptions_by_topic
            ]
            if not pending:
                if hasattr(self, "_discovery_timer"):
                    self._discovery_timer.cancel()
                return

            # Subscribe immediately for any explicitly typed topics.
            for topic in list(pending):
                explicit = self._topic_types.get(topic)
                if explicit:
                    self._subscribe(topic, explicit)
                    if topic in self._subscriptions_by_topic:
                        pending.remove(topic)

            if not pending:
                return

            advertised = dict(self.get_topic_names_and_types())
            for topic in pending:
                types = advertised.get(topic)
                if not types:
                    continue
                if len(types) > 1:
                    self.get_logger().warning(
                        f"Topic {topic!r} advertises multiple types {types}; "
                        f"using {types[0]!r}. Pass --topic-type to override."
                    )
                self._subscribe(topic, types[0])

        def _on_tick(self) -> None:
            if not self.recorder.is_recording:
                return
            try:
                emitted = self.recorder.tick()
            except Exception as exc:
                self.get_logger().error(f"Failed to record frame: {exc}")
                self.recorder.stop(finalize=True)
                self._should_exit = True
                return
            if emitted and self._max_frames is not None:
                if self.recorder.frame_count >= self._max_frames:
                    self.recorder.stop(finalize=True)
                    self.get_logger().info(
                        f"Reached --max-frames={self._max_frames}; saved "
                        f"{self.recorder.output_path}"
                    )
                    self._should_exit = True

        def _handle_start(self, _request: Any, response: Any) -> Any:
            try:
                started = self.recorder.start()
            except RuntimeError as exc:
                response.success = False
                response.message = str(exc)
                return response
            if started:
                response.success = True
                response.message = f"Recording started: {self.recorder.output_path}"
                self.get_logger().info(response.message)
            else:
                response.success = False
                response.message = "Already recording"
            return response

        def _handle_stop(self, _request: Any, response: Any) -> Any:
            stopped = self.recorder.stop(finalize=True)
            if stopped:
                response.success = True
                response.message = (
                    f"Recording stopped ({self.recorder.frame_count} frames): "
                    f"{self.recorder.output_path}"
                )
                self.get_logger().info(response.message)
            else:
                response.success = False
                response.message = "Recording is already stopped"
            return response

        def shutdown(self) -> None:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            self.recorder.close(write_summary=True)
            self.get_logger().info(
                f"Closed {self.recorder.output_path} "
                f"({self.recorder.frame_count} frames)"
            )

    return PolicyDiffRecorderNode()


def main(argv: Sequence[str] | None = None) -> int:
    """ROS 2 entrypoint registered as ``ros2 run policydiff_ros record``."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.utilities import remove_ros_args

    rclpy_args = None if argv is None else [sys.argv[0], *argv]
    cleaned = remove_ros_args(args=rclpy_args)[1:]
    args = parse_args(cleaned)

    rclpy.init(args=rclpy_args)
    node = None
    try:
        node = _create_ros_node(args)
        while rclpy.ok() and not node.should_exit:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
