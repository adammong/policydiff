"""`policydiff import` reads the commands a policy sent, not only what the robot measured."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from policydiff.importer import import_recordings
from policydiff.ros_commands import friendly_name

STAMP = "builtin_interfaces/Time stamp\nstring frame_id\n"
TIME = "int32 sec\nuint32 nanosec\n"
JOINT_STATE = (
    "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n"
    + "=" * 80 + "\nMSG: std_msgs/Header\n" + STAMP + "=" * 80 + "\nMSG: builtin_interfaces/Time\n" + TIME
)
TRAJECTORY = (
    "std_msgs/Header header\nstring[] joint_names\ntrajectory_msgs/JointTrajectoryPoint[] points\n"
    + "=" * 80 + "\nMSG: trajectory_msgs/JointTrajectoryPoint\nfloat64[] positions\nfloat64[] velocities\n"
    "float64[] accelerations\nfloat64[] effort\nbuiltin_interfaces/Duration time_from_start\n"
    + "=" * 80 + "\nMSG: builtin_interfaces/Duration\n" + TIME
    + "=" * 80 + "\nMSG: std_msgs/Header\n" + STAMP + "=" * 80 + "\nMSG: builtin_interfaces/Time\n" + TIME
)
ARRAY = (
    "std_msgs/MultiArrayLayout layout\nfloat64[] data\n"
    + "=" * 80 + "\nMSG: std_msgs/MultiArrayLayout\nstd_msgs/MultiArrayDimension[] dim\nuint32 data_offset\n"
    + "=" * 80 + "\nMSG: std_msgs/MultiArrayDimension\nstring label\nuint32 size\nuint32 stride\n"
)
HEADER = {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""}
ZERO = {"sec": 0, "nanosec": 0}


def write_bag(path, *, trajectories=(), array=None, effort=True, steps=20, command_from=0,
              pause=(10**9, 0)):
    """Two joints at 20 Hz. ``trajectories`` maps a topic to {joint: offset from the measured position}."""
    from mcap_ros2.writer import Writer

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        w = Writer(fh)
        js = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE)
        jt = w.register_msgdef("trajectory_msgs/msg/JointTrajectory", TRAJECTORY)
        ar = w.register_msgdef("std_msgs/msg/Float64MultiArray", ARRAY)
        for i in range(steps):
            t, q = 10**9 + i * 50_000_000 + (int(pause[1] * 1e9) if i >= pause[0] else 0), {"b": 0.1 * i, "a": -0.1 * i}
            if i >= command_from:
                for topic, joints in dict(trajectories).items():
                    point = {"positions": [q[j] + d for j, d in joints.items()], "velocities": [],
                             "accelerations": [], "effort": [], "time_from_start": ZERO}
                    w.write_message(topic, jt, {"header": HEADER, "joint_names": list(joints), "points": [point]},
                                    log_time=t, publish_time=t)
                if array:
                    layout = {"dim": [], "data_offset": 0}
                    w.write_message(array, ar, {"layout": layout, "data": [q["b"] + 5, q["a"] + 5]},
                                    log_time=t, publish_time=t)
            w.write_message("/joint_states", js, {
                "header": HEADER, "name": ["b", "a"], "position": [q["b"], q["a"]], "velocity": [0.0, 0.0],
                "effort": [7.0, 8.0] if effort else []}, log_time=t + 1000, publish_time=t + 1000)
        w.finish()
    return path


@unittest.skipUnless(importlib.util.find_spec("mcap_ros2"), "logs extra")
class RosCommands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def load(self, *bags, **kw):
        log, out = io.StringIO(), self.dir / "out.json"
        code = import_recordings(list(bags), out, yes=True, stream=log, **kw)
        self.assertEqual(code, 0, log.getvalue())
        return json.loads(out.read_text())[0], log.getvalue()

    def test_reads_commands_from_every_trajectory_topic(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/left/joint_trajectory": {"a": 1.0},
                                                             "/right/joint_trajectory": {"b": 2.0}})
        ep, log = self.load(bag)
        self.assertEqual(ep["signals"], [["a", "b"], ["a", "b"]])
        for row in ep["runs"][0]["frames"]:
            self.assertAlmostEqual(row[3] - row[1], 1.0, places=6)
            self.assertAlmostEqual(row[4] - row[2], 2.0, places=6)
        self.assertIn("commands from /left/joint_trajectory, /right/joint_trajectory", log)
        self.assertIs(ep["runs"][0]["has_rewards"], False)

    def test_starts_at_the_first_command(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/t": {"a": 1.0, "b": 1.0}}, command_from=8)
        ep, log = self.load(bag)
        self.assertEqual(len(ep["runs"][0]["frames"]), 12)
        self.assertIn("starts 0.4 s in", log)

    def test_two_topics_for_one_joint_keeps_one_and_says_so(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/x": {"a": 1.0, "b": 1.0}, "/y": {"a": 9.0}})
        ep, log = self.load(bag)
        self.assertAlmostEqual(ep["runs"][0]["frames"][0][3], 1.0, places=6)
        self.assertIn("left out /y", log)

    def test_action_option_chooses_the_topic(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/x": {"a": 1.0, "b": 1.0}, "/y": {"a": 9.0}})
        ep, _ = self.load(bag, actions=["/y:positions"])
        self.assertEqual(ep["signals"][1], ["a"])
        self.assertAlmostEqual(ep["runs"][0]["frames"][0][3], 9.0, places=6)
        with self.assertRaisesRegex(ValueError, "No messages on /nope. Topics in run.mcap: /joint_states"):
            self.load(bag, actions=["/nope"])

    def test_command_array_works_without_effort(self):
        bag = write_bag(self.dir / "run.mcap", array="/arm_controller/commands", effort=False)
        ep, log = self.load(bag)
        self.assertEqual(len(ep["signals"][1]), 2)
        self.assertAlmostEqual(ep["runs"][0]["frames"][0][3], 5.0, places=6)
        self.assertIn("/arm_controller/commands", log)

    def test_effort_is_named_as_a_measurement(self):
        ep, log = self.load(write_bag(self.dir / "run.mcap"))
        self.assertEqual(ep["signals"][1], ["a effort", "b effort"])
        self.assertIn("measured motor effort", log)

    def test_runs_are_named_after_their_folders(self):
        t = {"/t": {"a": 1.0, "b": 1.0}}
        a = write_bag(self.dir / "policy_one" / "0" / "0_0.mcap", trajectories=t)
        b = write_bag(self.dir / "policy_two" / "0" / "0_0.mcap", trajectories=t)
        ep, _ = self.load(a, b)
        self.assertEqual([r["name"] for r in ep["runs"]], ["policy_one", "policy_two"])
        self.assertEqual(friendly_name(self.dir / "policy_one" / "0" / "0_0.mcap"), "policy_one")

    def table(self, header, rows, name="table.csv"):
        path = self.dir / name
        path.write_text("\n".join(",".join(map(str, r)) for r in [header, *rows]) + "\n")
        return path

    def test_bag_against_csv_with_prefixed_columns(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/t": {"a": 1.0, "b": 1.0}})
        rows = [[i * 0.05, 0.1 * i, -0.1 * i, 0.1 * i + 1, -0.1 * i + 1] for i in range(20)]
        csv = self.table(["time", "state.b", "state.a", "action.b", "action.a"], rows)
        ep, log = self.load(bag, csv)
        self.assertEqual(ep["signals"], [["a", "b"], ["a", "b"]])
        self.assertIn("matched signal names without 'state.', 'action.'", log)
        for x, y in zip(ep["runs"][0]["frames"], ep["runs"][1]["frames"]):
            for u, v in zip(x[1:5], y[1:5]):
                self.assertAlmostEqual(u, v, places=6)

    def test_numbered_columns_are_explained(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/t": {"a": 1.0, "b": 1.0}})
        csv = self.table(["time", "state_0", "state_1", "action_0", "action_1"], [[i * 0.05, 0, 0, 1, 1] for i in range(20)])
        err = io.StringIO()
        code = import_recordings([bag, csv], self.dir / "o.json", yes=True, stream=err)
        self.assertEqual(code, 2)
        self.assertIn("B numbers its state signals (state_0 to state_1) instead of naming them", err.getvalue())

    def test_a_torque_is_not_matched_to_a_command(self):
        from policydiff.importer import _drop_role_prefixes

        a, b = {"signals": [["x"], ["cmd_x"]]}, {"signals": [["x"], ["tau_x"]]}
        self.assertEqual(_drop_role_prefixes(a, b), (a, b, []))

    def test_episode_picks_from_the_file_that_has_several(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/t": {"a": 1.0, "b": 1.0}})
        rows = [[e, i * 0.05, e, e, e, e] for e in range(3) for i in range(20)]
        csv = self.table(["episode", "time", "state.a", "state.b", "action.a", "action.b"], rows)
        ep, log = self.load(bag, csv, episode=2)
        self.assertEqual(ep["seed"], 2)
        self.assertEqual(ep["runs"][1]["frames"][0][1], 2)
        self.assertIn("A holds a single run", log)

    def test_long_pauses_are_reported(self):
        bag = write_bag(self.dir / "run.mcap", trajectories={"/t": {"a": 1.0, "b": 1.0}}, pause=(10, 5.95))
        _, log = self.load(bag)
        self.assertIn("has a pause of up to 6.0 s", log)

    @unittest.skipUnless(importlib.util.find_spec("rosbags"), "ros extra")
    def test_db3_bag_gives_the_same_commands(self):
        from rosbags.rosbag2 import StoragePlugin, Writer
        from rosbags.typesys import Stores, get_typestore

        bag = write_bag(self.dir / "run.mcap", trajectories={"/t": {"a": 1.0, "b": 2.0}})
        store = get_typestore(Stores.ROS2_HUMBLE)
        from mcap.reader import make_reader

        with Writer(self.dir / "copy", version=9, storage_plugin=StoragePlugin.SQLITE3) as w, bag.open("rb") as fh:
            conns = {}
            for schema, channel, message in make_reader(fh).iter_messages():
                if channel.topic not in conns:
                    conns[channel.topic] = w.add_connection(channel.topic, schema.name, typestore=store)
                w.write(conns[channel.topic], message.log_time, message.data)
        with contextlib.redirect_stderr(io.StringIO()):
            one, _ = self.load(bag)
            two, _ = self.load(self.dir / "copy")
        self.assertEqual(one["signals"], two["signals"])
        self.assertEqual(one["runs"][0]["frames"], two["runs"][0]["frames"])

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "logs extra")
    def test_lerobot_folder_given_as_a_relative_path(self):
        import os

        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.dir / "set"
        for d in ("data/chunk-000", "meta/episodes/chunk-000"):
            (root / d).mkdir(parents=True)
        n = 10
        vec = pa.array([[0.1 * i, 0.2] for i in range(n)], pa.list_(pa.float32()))
        pq.write_table(pa.table({"observation.state": vec, "action": vec, "timestamp": [i / 20 for i in range(n)],
                                 "frame_index": list(range(n)), "episode_index": [0] * n, "index": list(range(n))}),
                       root / "data/chunk-000/file-000.parquet")
        pq.write_table(pa.table({"episode_index": [0], "length": [n], "data/chunk_index": [0], "data/file_index": [0]}),
                       root / "meta/episodes/chunk-000/file-000.parquet")
        feature = {"dtype": "float32", "shape": [2], "names": ["a", "b"]}
        (root / "meta/info.json").write_text(json.dumps({
            "codebase_version": "v3.0", "fps": 20, "features": {"observation.state": feature, "action": feature}}))
        here = Path.cwd()
        self.addCleanup(os.chdir, here)
        os.chdir(self.dir)
        ep, _ = self.load(Path("set"))
        self.assertEqual(ep["signals"], [["a", "b"], ["a", "b"]])
        self.assertEqual(len(ep["runs"][0]["frames"]), n)


if __name__ == "__main__":
    unittest.main()
