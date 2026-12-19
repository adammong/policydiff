"""Tests for the ROS 2 recorder package (sdk/ros2/policydiff_ros)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
ROS_PKG_ROOT = REPO_ROOT / "sdk" / "ros2" / "policydiff_ros"
if str(ROS_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(ROS_PKG_ROOT))

from policydiff import artifacts, recorder  # noqa: E402
from policydiff_ros import (  # noqa: E402
    TopicRecorder,
    extract_reward,
    parse_field_spec,
)
from policydiff_ros.record_node import (  # noqa: E402
    build_recorder,
    parse_args,
    parse_topic_types,
)

try:
    import jsonschema  # type: ignore[import-not-found]
except ImportError:
    jsonschema = None

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    yaml = None


def _joint_state(names, position=(), velocity=(), effort=()):
    return SimpleNamespace(
        name=list(names),
        position=list(position),
        velocity=list(velocity),
        effort=list(effort),
    )


def _multi_array(data):
    return SimpleNamespace(data=list(data))


def _scalar(data):
    return SimpleNamespace(data=data)


def _odometry(px=0.0, py=0.0, pz=0.0, vx=0.0, vy=0.0, vz=0.0):
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=px, y=py, z=pz),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        ),
        twist=SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=vx, y=vy, z=vz),
                angular=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )
        ),
    )


def _wrench_stamped(fx=0.0, fy=0.0, fz=0.0, tx=0.0, ty=0.0, tz=0.0):
    return SimpleNamespace(
        wrench=SimpleNamespace(
            force=SimpleNamespace(x=fx, y=fy, z=fz),
            torque=SimpleNamespace(x=tx, y=ty, z=tz),
        )
    )


def _tf_msg(transforms):
    items = []
    for child_id, (x, y, z) in transforms:
        items.append(
            SimpleNamespace(
                child_frame_id=child_id,
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=x, y=y, z=z),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
            )
        )
    return SimpleNamespace(transforms=items)


def _trajectory(joint_names, positions, velocities=()):
    point = SimpleNamespace(
        positions=list(positions),
        velocities=list(velocities),
        effort=[],
        accelerations=[],
    )
    return SimpleNamespace(joint_names=list(joint_names), points=[point])


def _load_standalone_recorder_core():
    """Load recorder_core.py with policydiff imports blocked."""
    core_path = ROS_PKG_ROOT / "policydiff_ros" / "recorder_core.py"
    spec = importlib.util.spec_from_file_location(
        "_standalone_recorder_core_test", core_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {
            module.__name__: module,
            "policydiff": None,
            "policydiff.ros_topics": None,
            "policydiff.recorder": None,
        },
    ):
        spec.loader.exec_module(module)
    return module


def _assert_schema_valid(episodes):
    if jsonschema is None:
        return
    schema_path = REPO_ROOT / "docs" / "format.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf8"))
    jsonschema.Draft202012Validator(schema).validate(episodes)


class TestSpecParsingAndExtraction(unittest.TestCase):
    def test_topic_field_spec_syntax_matches_ros_topics(self):
        spec = parse_field_spec("/joint_states:position")
        self.assertEqual(spec.topic, "/joint_states")
        self.assertEqual(spec.field, "position")

        bare = parse_field_spec("/cmd")
        self.assertEqual(bare.topic, "/cmd")
        self.assertIsNone(bare.field)

        with self.assertRaises(ValueError):
            parse_field_spec("")
        with self.assertRaises(ValueError):
            parse_field_spec("/joint_states:")
        with self.assertRaises(ValueError):
            parse_field_spec(":position")

    def test_multi_topic_extraction_all_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "multi.pdrec.jsonl"
            rec = TopicRecorder(
                out,
                state=[
                    "/joint_states:position",
                    "/odom:pose.position",
                    "/tf:ee_link.translation",
                    "/wrench:force",
                ],
                action=[
                    "/cmd:data[0:2]",
                    "/traj:points[0].velocities",
                ],
                reward="/reward:data",
                rate_hz=50.0,
                task="MultiTopic",
                seed=7,
                name="UnitTest",
            )
            self.assertEqual(
                rec.topics,
                [
                    "/cmd",
                    "/joint_states",
                    "/odom",
                    "/reward",
                    "/tf",
                    "/traj",
                    "/wrench",
                ],
            )
            rec.start()
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["b", "a"], position=[2.0, 1.0]),
            )
            rec.on_message(
                "/odom",
                "nav_msgs/msg/Odometry",
                _odometry(px=0.1, py=0.2, pz=0.3),
            )
            rec.on_message(
                "/tf",
                "tf2_msgs/msg/TFMessage",
                _tf_msg([("other", (9.0, 9.0, 9.0)), ("ee_link", (1.0, 2.0, 3.0))]),
            )
            rec.on_message(
                "/wrench",
                "geometry_msgs/msg/WrenchStamped",
                _wrench_stamped(fx=4.0, fy=5.0, fz=6.0),
            )
            rec.on_message(
                "/cmd",
                "std_msgs/msg/Float64MultiArray",
                _multi_array([0.5, -0.5, 99.0]),
            )
            rec.on_message(
                "/traj",
                "trajectory_msgs/msg/JointTrajectory",
                _trajectory(["j2", "j1"], positions=[0.0, 0.0], velocities=[0.2, 0.1]),
            )
            rec.on_message("/reward", "std_msgs/msg/Float64", _scalar(1.25))
            self.assertTrue(rec.tick())
            rec.on_message("/reward", "std_msgs/msg/Float32", _scalar(0.75))
            self.assertTrue(rec.tick())
            rec.stop()

            raw_lines = [
                json.loads(line)
                for line in out.read_text(encoding="utf8").splitlines()
            ]
            self.assertEqual(raw_lines[0]["type"], "header")
            self.assertTrue(raw_lines[0]["has_rewards"])
            self.assertEqual(raw_lines[-1]["type"], "summary")
            self.assertEqual(raw_lines[-1]["frames"], 2)
            self.assertAlmostEqual(raw_lines[-1]["score"], 2.0)

            episodes = recorder.read_jsonl(out)
            artifacts.validate(episodes)
            _assert_schema_valid(episodes)
            ep = episodes[0]
            self.assertEqual(
                ep["signals"],
                [
                    [
                        "a",
                        "b",
                        "odom.pose.position.x",
                        "odom.pose.position.y",
                        "odom.pose.position.z",
                        "ee_link.translation.x",
                        "ee_link.translation.y",
                        "ee_link.translation.z",
                        "wrench.force.x",
                        "wrench.force.y",
                        "wrench.force.z",
                    ],
                    ["cmd[0]", "cmd[1]", "j1 velocity", "j2 velocity"],
                ],
            )
            self.assertAlmostEqual(ep["runs"][0]["frames"][0][0], 1.25)
            self.assertAlmostEqual(ep["runs"][0]["frames"][1][0], 0.75)

    def test_extract_reward_variants_and_rejections(self):
        self.assertAlmostEqual(
            extract_reward(_scalar(2.5), "std_msgs/msg/Float64", parse_field_spec("/r")),
            2.5,
        )
        self.assertAlmostEqual(
            extract_reward(_scalar(1.0), "Float32", parse_field_spec("/r:data")),
            1.0,
        )
        self.assertAlmostEqual(
            extract_reward(
                _multi_array([3.0, 4.0]),
                "std_msgs/msg/Float64MultiArray",
                parse_field_spec("/r:data[1]"),
            ),
            4.0,
        )
        with self.assertRaises(ValueError):
            extract_reward(
                _scalar(float("nan")),
                "std_msgs/msg/Float64",
                parse_field_spec("/r"),
            )
        with self.assertRaises(ValueError):
            extract_reward(
                _multi_array([1.0, 2.0]),
                "std_msgs/msg/Float64MultiArray",
                parse_field_spec("/r:data"),
            )
        with self.assertRaises(ValueError):
            extract_reward(_scalar(True), "std_msgs/msg/Float64", parse_field_spec("/r"))


class TestFixedRateSamplingAndLifecycle(unittest.TestCase):
    def test_latest_value_hold_and_late_joining_topic(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hold.pdrec.jsonl"
            rec = TopicRecorder(
                out,
                state="/joint_states:position",
                action="/cmd:data",
                rate_hz=50.0,
            )
            self.assertFalse(rec.tick())  # not started
            self.assertTrue(rec.start())
            self.assertFalse(rec.start())  # double start rejected cleanly

            # Only state topic has arrived so far: tick must skip without emitting.
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["j1", "j2"], position=[0.1, 0.2]),
            )
            self.assertFalse(rec.is_ready)
            self.assertEqual(rec.missing_topics, ["/cmd"])
            self.assertFalse(rec.tick())
            self.assertEqual(rec.frame_count, 0)

            # Action topic arrives late; multiple updates overwrite latest before tick.
            rec.on_message("/cmd", "std_msgs/msg/Float64MultiArray", _multi_array([1.0, 2.0]))
            rec.on_message("/cmd", "std_msgs/msg/Float64MultiArray", _multi_array([3.0, 4.0]))
            self.assertTrue(rec.is_ready)
            self.assertEqual(rec.missing_topics, [])
            self.assertTrue(rec.tick())  # frame 0: j=[0.1,0.2], cmd=[3,4]

            # Only state updates before frame 1: cmd holds [3, 4].
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["j1", "j2"], position=[0.5, 0.6]),
            )
            self.assertTrue(rec.tick())  # frame 1: j=[0.5,0.6], cmd=[3,4]

            # Neither updates before frame 2: both hold latest values.
            self.assertTrue(rec.tick())  # frame 2: j=[0.5,0.6], cmd=[3,4]
            self.assertTrue(rec.stop())

            episodes = recorder.read_jsonl(out)
            artifacts.validate(episodes)
            _assert_schema_valid(episodes)
            frames = episodes[0]["runs"][0]["frames"]
            self.assertEqual(len(frames), 3)
            self.assertEqual(frames[0], [0.0, 0.1, 0.2, 3.0, 4.0, None])
            self.assertEqual(frames[1], [0.0, 0.5, 0.6, 3.0, 4.0, None])
            self.assertEqual(frames[2], [0.0, 0.5, 0.6, 3.0, 4.0, None])
            ts = episodes[0]["runs"][0]["timestamps"]
            self.assertAlmostEqual(ts[0], 0.0)
            self.assertAlmostEqual(ts[1], 0.02)
            self.assertAlmostEqual(ts[2], 0.04)

    def test_pause_resume_and_finalize_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "lifecycle.pdrec.jsonl"
            rec = TopicRecorder(
                out,
                state="/joint_states:position",
                action="/cmd:data",
                rate_hz=25.0,
            )
            self.assertFalse(rec.pause())
            self.assertTrue(rec.start())
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["j1"], position=[1.0]),
            )
            rec.on_message("/cmd", "std_msgs/msg/Float64MultiArray", _multi_array([0.5]))
            self.assertTrue(rec.tick())
            self.assertTrue(rec.pause())
            self.assertFalse(rec.is_recording)
            self.assertFalse(rec.is_closed)
            self.assertFalse(rec.tick())
            self.assertEqual(rec.frame_count, 1)

            # Resume into the same file cleanly.
            self.assertTrue(rec.start())
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["j1"], position=[2.0]),
            )
            self.assertTrue(rec.tick())
            self.assertTrue(rec.stop(outcome="Completed"))
            self.assertTrue(rec.is_closed)
            self.assertFalse(rec.stop())

            with self.assertRaises(RuntimeError):
                rec.start()

            episodes = recorder.read_jsonl(out)
            artifacts.validate(episodes)
            _assert_schema_valid(episodes)
            self.assertEqual(episodes[0]["runs"][0]["outcome"], "Completed")
            self.assertEqual(len(episodes[0]["runs"][0]["frames"]), 2)
            ts = episodes[0]["runs"][0]["timestamps"]
            self.assertAlmostEqual(ts[1] - ts[0], 0.04)

    def test_non_finite_and_schema_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bad.pdrec.jsonl"
            rec = TopicRecorder(
                out,
                state="/joint_states:position",
                action="/cmd:data",
                rate_hz=50.0,
            )
            rec.start()
            with self.assertRaises(ValueError):
                rec.on_message(
                    "/joint_states",
                    "sensor_msgs/msg/JointState",
                    _joint_state(["j1"], position=[math.nan]),
                )
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["j1"], position=[0.1]),
            )
            rec.on_message("/cmd", "std_msgs/msg/Float64MultiArray", _multi_array([0.2]))
            self.assertTrue(rec.tick())

            # Changing joint set mid-episode must fail on tick.
            rec.on_message(
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _joint_state(["j1", "j2"], position=[0.1, 0.2]),
            )
            with self.assertRaises(ValueError):
                rec.tick()
            rec.close(write_summary=False)

    def test_context_manager_and_empty_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_out = Path(tmp) / "empty.pdrec.jsonl"
            rec = TopicRecorder(
                empty_out,
                state="/joint_states:position",
                action="/cmd:data",
                rate_hz=50.0,
            )
            rec.start()
            self.assertTrue(rec.stop())
            self.assertEqual(empty_out.read_text(encoding="utf8"), "")

            exc_out = Path(tmp) / "exc.pdrec.jsonl"
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with TopicRecorder(
                    exc_out,
                    state="/joint_states:position",
                    action="/cmd:data",
                    rate_hz=50.0,
                ) as ctx:
                    ctx.start()
                    ctx.on_message(
                        "/joint_states",
                        "sensor_msgs/msg/JointState",
                        _joint_state(["j1"], position=[0.1]),
                    )
                    ctx.on_message(
                        "/cmd", "std_msgs/msg/Float64MultiArray", _multi_array([0.2])
                    )
                    ctx.tick()
                    ctx.tick()
                    raise RuntimeError("boom")
            lines = [
                json.loads(line)
                for line in exc_out.read_text(encoding="utf8").splitlines()
            ]
            self.assertEqual(lines[-1]["type"], "frame")
            episodes = recorder.read_jsonl(exc_out)
            artifacts.validate(episodes)

    def test_gzip_output_and_cli_convert_diff_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            a_path = tmp_dir / "baseline.pdrec.jsonl.gz"
            b_path = tmp_dir / "candidate.pdrec.jsonl"
            pair_path = tmp_dir / "pair.json.gz"
            html_path = tmp_dir / "compare.html"

            for path, name, amp in (
                (a_path, "Baseline", 0.5),
                (b_path, "Candidate", 0.9),
            ):
                rec = TopicRecorder(
                    path,
                    state="/joint_states:position",
                    action="/cmd:data",
                    rate_hz=50.0,
                    task="Reach",
                    seed=42,
                    name=name,
                    source="Hardware",
                )
                rec.start()
                for i in range(6):
                    t = i * 0.02
                    rec.on_message(
                        "/joint_states",
                        "sensor_msgs/msg/JointState",
                        _joint_state(
                            ["shoulder", "elbow"],
                            position=[amp * math.sin(t * 5.0), 0.2 * math.cos(t * 5.0)],
                        ),
                    )
                    rec.on_message(
                        "/cmd",
                        "std_msgs/msg/Float64MultiArray",
                        _multi_array([amp * 0.5, -0.1 * i]),
                    )
                    self.assertTrue(rec.tick())
                rec.stop()

            # Verify gzip decompression works and header has_rewards=False.
            decompressed = gzip.decompress(a_path.read_bytes()).decode("utf8")
            first_line = json.loads(decompressed.splitlines()[0])
            self.assertEqual(first_line["type"], "header")
            self.assertFalse(first_line["has_rewards"])

            episodes_a = recorder.read_jsonl(a_path)
            episodes_b = recorder.read_jsonl(b_path)
            artifacts.validate(episodes_a)
            artifacts.validate(episodes_b)
            _assert_schema_valid(episodes_a)
            _assert_schema_valid(episodes_b)

            # Convert pair with CLI and verify diff --stat + compare --html.
            env = dict(subprocess.os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            for cmd in (
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "convert",
                    str(a_path),
                    str(b_path),
                    str(pair_path),
                ],
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "diff",
                    str(pair_path),
                    "--stat",
                ],
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "compare",
                    str(pair_path),
                    "--html",
                    str(html_path),
                ],
            ):
                res = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)

            self.assertTrue(pair_path.exists() and pair_path.stat().st_size > 0)
            self.assertTrue(html_path.exists() and html_path.stat().st_size > 0)

    def test_standalone_fallback_without_policydiff(self):
        standalone = _load_standalone_recorder_core()
        self.assertFalse(standalone._USING_POLICYDIFF_ROS_TOPICS)
        with tempfile.TemporaryDirectory() as tmp:
            out_gz = Path(tmp) / "standalone.pdrec.jsonl.gz"
            rec = standalone.TopicRecorder(
                out_gz,
                state=["/joint_states:position", "/odom:pose.position"],
                action="/cmd:data",
                reward="/reward:data",
                rate_hz=50.0,
                task="Standalone",
                seed=3,
                name="NoPolicyDiff",
            )
            rec.start()
            for i in range(3):
                rec.on_message(
                    "/joint_states",
                    "sensor_msgs/msg/JointState",
                    _joint_state(["j2", "j1"], position=[0.2 * i, 0.1 * i]),
                )
                rec.on_message(
                    "/odom",
                    "nav_msgs/msg/Odometry",
                    _odometry(px=0.05 * i, py=0.0, pz=1.0),
                )
                rec.on_message(
                    "/cmd",
                    "std_msgs/msg/Float64MultiArray",
                    _multi_array([0.3 * i, -0.1 * i]),
                )
                rec.on_message("/reward", "std_msgs/msg/Float64", _scalar(float(i)))
                self.assertTrue(rec.tick())
            rec.stop()

            episodes = recorder.read_jsonl(out_gz)
            artifacts.validate(episodes)
            _assert_schema_valid(episodes)
            self.assertEqual(len(episodes[0]["runs"][0]["frames"]), 3)
            self.assertAlmostEqual(episodes[0]["runs"][0]["score"], 3.0)


class TestCLIAndPackaging(unittest.TestCase):
    def test_cli_arg_parsing(self):
        args = parse_args(
            [
                "--state",
                "/joint_states:position",
                "--state",
                "/odom:pose.position",
                "--action",
                "/cmd:data",
                "--reward",
                "/reward:data",
                "--rate",
                "50",
                "-o",
                "run.pdrec.jsonl",
                "--task",
                "Reach",
                "--seed",
                "12",
                "--name",
                "PolicyA",
                "--source",
                "Sim",
                "--outcome",
                "Success",
                "--no-autostart",
                "--max-frames",
                "10",
                "--topic-type",
                "/joint_states=sensor_msgs/JointState",
            ]
        )
        self.assertEqual(args.state, ["/joint_states:position", "/odom:pose.position"])
        self.assertEqual(args.action, ["/cmd:data"])
        self.assertEqual(args.reward, "/reward:data")
        self.assertEqual(args.rate, 50.0)
        self.assertEqual(args.output, "run.pdrec.jsonl")
        self.assertEqual(args.task, "Reach")
        self.assertEqual(args.seed, 12)
        self.assertEqual(args.name, "PolicyA")
        self.assertEqual(args.source, "Sim")
        self.assertEqual(args.outcome, "Success")
        self.assertFalse(args.autostart)
        self.assertEqual(args.max_frames, 10)
        self.assertEqual(
            args.topic_types,
            {"/joint_states": "sensor_msgs/msg/JointState"},
        )

        rec = build_recorder(args)
        self.assertAlmostEqual(rec.dt, 0.02)
        self.assertEqual(rec.task, "Reach")
        self.assertEqual(rec.seed, 12)
        self.assertEqual(rec.name, "PolicyA")
        self.assertTrue(rec.has_rewards)

        wait_args = parse_args(
            [
                "--state",
                "/joint_states:position",
                "--action",
                "/cmd:data",
                "--rate",
                "50",
                "-o",
                "out.pdrec.jsonl",
                "--wait-for-service",
            ]
        )
        self.assertFalse(wait_args.autostart)

        default_args = parse_args(
            [
                "--state",
                "/joint_states:position",
                "--action",
                "/cmd:data",
                "--rate",
                "50",
                "-o",
                "out.pdrec.jsonl",
            ]
        )
        self.assertTrue(default_args.autostart)

    def test_cli_arg_errors(self):
        with self.assertRaises(ValueError):
            parse_topic_types(["not-a-mapping"])
        with self.assertRaises(SystemExit):
            parse_args(
                [
                    "--state",
                    "/joint_states:position",
                    "--action",
                    "/cmd:data",
                    "--rate",
                    "50",
                    "-o",
                    "out.pdrec.jsonl",
                    "--max-frames",
                    "1",
                ]
            )
        with self.assertRaises(SystemExit):
            parse_args(
                [
                    "--state",
                    "/joint_states:position",
                    "--action",
                    "/cmd:data",
                    "--rate",
                    "50",
                    "-o",
                    "out.pdrec.jsonl",
                    "--topic-type",
                    "bad",
                ]
            )

    def test_ros2_package_metadata_and_ci_workflow(self):
        pkg_xml = ROS_PKG_ROOT / "package.xml"
        setup_py = ROS_PKG_ROOT / "setup.py"
        setup_cfg = ROS_PKG_ROOT / "setup.cfg"
        resource = ROS_PKG_ROOT / "resource" / "policydiff_ros"
        for path in (pkg_xml, setup_py, setup_cfg, resource):
            self.assertTrue(path.exists(), f"Missing {path}")

        root = ET.fromstring(pkg_xml.read_text(encoding="utf8"))
        self.assertEqual(root.attrib.get("format"), "3")
        self.assertEqual(root.findtext("name"), "policydiff_ros")
        exec_deps = {el.text for el in root.findall("exec_depend")}
        self.assertTrue({"rclpy", "std_srvs", "rosidl_runtime_py"} <= exec_deps)
        self.assertEqual(root.findtext("export/build_type"), "ament_python")

        setup_text = setup_py.read_text(encoding="utf8")
        self.assertIn("record = policydiff_ros.record_node:main", setup_text)

        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        if yaml is not None:
            ci_data = yaml.safe_load(ci_path.read_text(encoding="utf8"))
            self.assertIn("ros2-recorder", ci_data["jobs"])
            self.assertEqual(ci_data["jobs"]["ros2-recorder"]["container"], "ros:jazzy")


if __name__ == "__main__":
    unittest.main()
