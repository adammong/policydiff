"""`policydiff import` options across formats: --action, --episode, --map and prefixed names."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from policydiff.adapters import FieldMapping, _apply_mapping_to_run, get_adapter
from policydiff.artifacts import FORMAT_VERSION
from policydiff.importer import _apply_mapping_to_native_episode, _drop_role_prefixes, import_recordings
from policydiff.recorder import Run

HAS_MCAP = bool(importlib.util.find_spec("mcap_ros2"))
STEPS = 20


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.out = self.dir / "out.json"

    def load(self, *inputs, **kw):
        log = io.StringIO()
        kw.setdefault("yes", True)
        code = import_recordings(list(inputs), self.out, stream=log, **kw)
        self.assertEqual(code, 0, log.getvalue())
        return json.loads(self.out.read_text())[0], log.getvalue()

    def csv(self, name, seeds=(0,), columns=("state.a", "state.b", "action.a", "action.b")):
        """One episode per seed; every value in an episode is its number."""
        rows = [["episode", "seed", "time", *columns]]
        rows += [[e, seed, i * 0.05, *[e] * len(columns)] for e, seed in enumerate(seeds) for i in range(STEPS)]
        path = self.dir / name
        path.write_text("".join(",".join(map(str, r)) + "\n" for r in rows))
        return path

    def native(self, name, seeds=(0,), names=("a", "b")):
        episodes = []
        for e, seed in enumerate(seeds):
            run = Run("native", "Hardware")
            for _ in range(STEPS):
                run.log(dict.fromkeys(names, e), dict.fromkeys(names, e))
            episodes.append({"format": FORMAT_VERSION, "task": "Robot", "seed": seed, "dt": 0.05,
                             "signals": run.schema, "runs": [run.data("Recorded")]})
        path = self.dir / name
        path.write_text(json.dumps(episodes))
        return path


class SavedMaps(Files):
    def uneven(self, name, step):
        rows = [f"{i * step + 0.002 * (i % 3 == 1)},{(i * step) ** 2},{(i * step) ** 3}" for i in range(60)]
        path = self.dir / name
        path.write_text("time,state.a,action.a\n" + "\n".join(rows) + "\n")
        return path

    def replay(self, *inputs):
        saved = self.dir / "map.json"
        first, _ = self.load(*inputs, save_map=saved)
        again, _ = self.load(*inputs, mapping=saved, yes=False, non_interactive=True)
        self.assertEqual(first, again)

    def test_replaying_uneven_recordings_gives_the_same_numbers(self):
        self.replay(self.uneven("one.csv", 0.02))
        for step in (0.02, 0.0200000001, 0.03, 0.01):
            with self.subTest(step=step):
                self.replay(self.uneven("a.csv", 0.02), self.uneven("b.csv", step))

    def test_a_word_for_the_episode_is_explained(self):
        with self.assertRaisesRegex(ValueError, "--episode needs a number for many.json, got 'abc'"):
            self.load(self.native("many.json", seeds=(1, 2)), episode="abc")


class Episodes(Files):
    def test_episode_zero_picks_from_the_file_that_has_several(self):
        ep, log = self.load(self.csv("one.csv"), self.csv("many.csv", seeds=(42, 43)), episode=0)
        self.assertEqual(ep["seed"], 42)
        self.assertIn("A holds a single run", log)

    def test_native_file_with_one_episode(self):
        one, many = self.native("one.json"), self.csv("many.csv", seeds=(42, 43, 44))
        for inputs, side in (((one, many), 1), ((many, one), 0)):
            ep, _ = self.load(*inputs, episode=2)
            self.assertEqual(ep["seed"], 44)
            self.assertEqual(ep["runs"][side]["frames"][0][1], 2)

    def test_native_file_with_several_episodes(self):
        ep, log = self.load(self.csv("one.csv"), self.native("many.json", seeds=(5, 6)), episode=0)
        self.assertEqual(ep["seed"], 5)
        self.assertIn("A holds a single run", log)

    def test_a_number_out_of_range_is_an_error(self):
        one, many = self.csv("one.csv"), self.csv("many.csv", seeds=(42, 43))
        with self.assertRaisesRegex(ValueError, "Episode '?9'? not found in .*many.csv"):
            self.load(one, many, episode=9)
        with self.assertRaisesRegex(ValueError, "Episode index 9 out of range for .*many.json"):
            self.load(one, self.native("many.json", seeds=(5, 6)), episode=9)

    def test_two_datasets_both_take_the_number(self):
        ep, _ = self.load(self.csv("x.csv", seeds=(1, 2)), self.csv("y.csv", seeds=(1, 2)), episode=1)
        self.assertEqual(ep["seed"], 2)
        self.assertEqual([r["frames"][0][1] for r in ep["runs"]], [1, 1])


class Actions(Files):
    def test_action_needs_a_bag(self):
        for inputs in ([self.csv("x.csv"), self.csv("y.csv")], [self.native("n.json")]):
            with self.assertRaisesRegex(ValueError, "--action chooses ROS topics"):
                self.load(*inputs, actions=["/t"])


class Mapping(Files):
    MAP = FieldMapping(state=["a"], action=["a"], renames={"a": "x"}, units={"x": {"unit": "deg", "scale": 10}})

    def test_shared_names_stay_in_their_own_group(self):
        run = Run("r", "Hardware")
        run.log({"a": 1.0, "b": 2.0}, {"a": 3.0, "c": 4.0})
        for mapping, want in ((FieldMapping(state=["a"]), (1.0, 3.0)), (FieldMapping(action=["a"]), (1.0, 3.0))):
            out = _apply_mapping_to_run(run, mapping)
            self.assertEqual(out.frames[0][1:3], [want[0], 2.0 if mapping.state is None else want[1]])
        out = _apply_mapping_to_run(run, self.MAP)
        self.assertEqual((out.schema, out.frames[0][1:3]), ([["x (deg)"], ["x (deg)"]], [10.0, 30.0]))
        # A name only one group has is still found from the other.
        out = _apply_mapping_to_run(run, FieldMapping(state=["c"], action=["b"]))
        self.assertEqual(out.frames[0][1:3], [4.0, 2.0])

    def test_shared_names_in_a_native_file(self):
        ep = {"task": "t", "seed": 0, "dt": 0.1, "signals": [["a"], ["a"]],
              "runs": [{"name": "r", "source": "Hardware", "outcome": "Recorded", "frames": [[0.0, 1.0, 3.0, None]]}]}
        for mapping, want in ((FieldMapping(state=["a"]), [1.0, 3.0]), (FieldMapping(action=["a"]), [1.0, 3.0]),
                              (self.MAP, [10.0, 30.0])):
            self.assertEqual(_apply_mapping_to_native_episode(ep, mapping)["runs"][0]["frames"][0][1:3], want)


class Flags(Files):
    def test_a_map_keeps_a_run_unscored(self):
        run = Run("r", "Hardware", has_rewards=False, time_origin=5.0)
        run.log({"a": 1.0}, {"a": 2.0})
        out = _apply_mapping_to_run(run, FieldMapping(renames={"a": "x"}))
        self.assertEqual((out.has_rewards, out.time_origin), (False, 5.0))
        ep = {"task": "t", "seed": 0, "dt": 0.1, "signals": run.schema, "runs": [run.data("Recorded")]}
        rebuilt = _apply_mapping_to_native_episode(ep, FieldMapping(renames={"a": "x"}))["runs"][0]
        self.assertEqual((rebuilt["has_rewards"], rebuilt["time_origin"]), (False, 5.0))


class Prefixes(Files):
    def check(self, a, b):
        eps = [{"signals": [s, []]} for s in (a, b)]
        return _drop_role_prefixes(*eps)[2]

    def test_numbers_and_different_meanings_are_not_matched(self):
        self.assertEqual(self.check(["state_0", "state_1"], ["obs_0", "obs_1"]), [])
        self.assertEqual(self.check(["state[0]"], ["obs[0]"]), [])
        self.assertEqual(self.check(["state_0"], ["0"]), [])
        self.assertEqual(self.check(["q_x"], ["pos_x"]), [])
        self.assertEqual(self.check(["position_x"], ["q_x"]), [])
        a, b = ({"signals": [["s"], [n]]} for n in ("ctrl_a", "action_a"))
        self.assertEqual(_drop_role_prefixes(a, b)[2], [])

    def test_equivalent_prefixes_are_matched(self):
        self.assertTrue(self.check(["state.x"], ["obs.x"]))
        self.assertTrue(self.check(["observation.x"], ["x"]))
        self.assertTrue(self.check(["q_x"], ["x"]))
        self.assertTrue(self.check(["pos_x"], ["position_x"]))
        a, b = ({"signals": [["s"], [n]]} for n in ("cmd_a", "act_a"))
        self.assertTrue(_drop_role_prefixes(a, b)[2])

    def test_a_name_the_other_group_also_uses_is_left_alone(self):
        # Saving q_a -> a would also rename the action called q_a when the map is replayed.
        a = {"signals": [["q_a"], ["q_a"]]}
        b = {"signals": [["a"], ["q_a"]]}
        self.assertEqual(_drop_role_prefixes(a, b)[2], [])

    def replay(self, inputs, saved, **kw):
        first, _ = self.load(*inputs, save_map=saved, **kw)
        again, _ = self.load(*inputs, mapping=saved, yes=False, non_interactive=True)
        self.assertEqual(first, again)
        return first, json.loads(saved.read_text())

    def test_interactive_asks_and_the_saved_map_replays(self):
        inputs = [self.native("n.json"), self.csv("t.csv")]
        with mock.patch("builtins.input", return_value="") as ask, mock.patch("sys.stdout", io.StringIO()):
            ep, saved = self.replay(inputs, self.dir / "map.json", yes=False, interactive=True)
        self.assertTrue(any("Match signal names without" in c.args[0] for c in ask.call_args_list))
        self.assertEqual(ep["signals"], [["a", "b"], ["a", "b"]])
        self.assertEqual(saved["renames"]["state.a"], "a")

    def test_interactive_no_keeps_the_names(self):
        def answer(prompt):
            if "without" in prompt:
                return "n"
            raise EOFError

        with mock.patch("builtins.input", side_effect=answer), mock.patch("sys.stdout", io.StringIO()):
            code = import_recordings([self.native("n.json"), self.csv("t.csv")], self.out,
                                     interactive=True, stream=io.StringIO())
        self.assertEqual(code, 2)

    def test_yes_saves_the_renames_and_the_order(self):
        table = self.csv("t.csv", columns=("state.b", "state.a", "action.b", "action.a"))
        _, saved = self.replay([self.native("n.json"), table], self.dir / "map.json")
        self.assertIs(saved["reorder"], True)

    def test_yes_saves_the_interval_it_resampled_to(self):
        table = self.csv("t.csv")
        lines = table.read_text().splitlines()
        lines[3] = lines[3].replace(",0.1,", ",0.13,")
        table.write_text("\n".join(lines) + "\n")
        _, saved = self.replay([self.native("n.json"), table], self.dir / "map.json")
        self.assertEqual(saved["dt"], 0.05)

    def test_saved_renames_start_from_the_names_in_the_file(self):
        table = self.csv("t.csv", columns=("state.x", "state.b", "action.a", "action.b"))
        start = self.dir / "start.json"
        start.write_text(json.dumps({"renames": {"state.x": "state.a"}, "units": {"state.a": "rad"}}))
        native = self.native("n.json")
        data = json.loads(native.read_text())
        data[0]["signals"][0] = ["a (rad)", "b"]
        native.write_text(json.dumps(data))
        _, saved = self.replay([native, table], self.dir / "map.json", mapping=start)
        self.assertEqual(saved["renames"]["state.x"], "a")


@unittest.skipUnless(HAS_MCAP, "logs extra")
class Bags(Files):
    def states(self, name, topics):
        """A bag of JointState topics. ``topics`` maps a topic to its position offset."""
        from mcap_ros2.writer import Writer

        from tests.test_ros_commands import HEADER, JOINT_STATE

        path = self.dir / name
        with path.open("wb") as fh:
            w = Writer(fh)
            schema = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE)
            for i in range(STEPS):
                t = 10**9 + i * 50_000_000
                for topic, offset in topics.items():
                    command = "command" in topic
                    w.write_message(topic, schema, {
                        "header": HEADER, "name": ["a", "b"], "position": [offset, offset], "velocity": [6.0, 6.0],
                        "effort": [] if command else [7.0, 7.0]}, log_time=t, publish_time=t)
            w.finish()
        return path

    def bag(self, name="run.mcap", **kw):
        from tests.test_ros_commands import write_bag

        return write_bag(self.dir / name, **kw)

    def commanded(self):
        return self.bag(trajectories={"/t": {"a": 1.0, "b": 1.0}})

    def test_action_applies_to_the_bag_side(self):
        for other in (self.csv("t.csv"), self.native("n.json")):
            for inputs in ((self.commanded(), other), (other, self.commanded())):
                _, log = self.load(*inputs, actions=["/t:positions"])
                self.assertIn("commands from /t", log)

    def test_measured_joint_states_are_the_default(self):
        bag = self.states("s.mcap", {"/command/joint_states": 5.0, "/joint_states": 1.0})
        ep, log = self.load(bag)
        self.assertEqual(ep["runs"][0]["frames"][0][1:5], [1.0, 1.0, 5.0, 5.0])
        self.assertIn("commands from /command/joint_states", log)
        adapter = get_adapter("ros2_mcap")
        run, _ = adapter.load(bag, adapter.episodes(bag)[0])
        self.assertEqual(run.frames[0][1], 1.0)
        bag = self.states("other.mcap", {"/a_cmd/joint_states": 5.0, "/arm/joint_states": 1.0})
        self.assertEqual(adapter.episodes(bag)[0].id, "/arm/joint_states")

    @unittest.skipUnless(importlib.util.find_spec("rosbags"), "ros extra")
    def test_rosbag_orders_topics_the_same_way(self):
        from mcap.reader import make_reader
        from rosbags.rosbag2 import StoragePlugin, Writer
        from rosbags.typesys import Stores, get_typestore

        bag = self.states("s.mcap", {"/command/joint_states": 5.0, "/joint_states": 1.0})
        store = get_typestore(Stores.ROS2_HUMBLE)
        with Writer(self.dir / "copy", version=9, storage_plugin=StoragePlugin.SQLITE3) as w, bag.open("rb") as fh:
            conns = {}
            for schema, channel, message in make_reader(fh).iter_messages():
                if channel.topic not in conns:
                    conns[channel.topic] = w.add_connection(channel.topic, schema.name, typestore=store)
                w.write(conns[channel.topic], message.log_time, message.data)
        adapter = get_adapter("rosbag")
        self.assertEqual(adapter.episodes(self.dir / "copy")[0].id, "/joint_states")

    def test_topics_are_not_numbered_episodes(self):
        bag = self.states("s.mcap", {"/joint_states": 1.0, "/leader/joint_states": 5.0})
        table = self.csv("t.csv", seeds=(40, 41, 42))
        for number in (1, 2):
            ep, log = self.load(bag, table, episode=number)
            self.assertEqual(ep["seed"], 40 + number)
            self.assertEqual(ep["runs"][0]["frames"][0][1], 1.0)
            self.assertIn("A holds a single run", log)
        with self.assertRaisesRegex(ValueError, "Episode '?1'? not found"):
            self.load(bag, self.native("n.json"), episode=1)

    def test_episode_can_still_name_a_topic(self):
        bag = self.states("s.mcap", {"/joint_states": 1.0, "/leader/joint_states": 5.0})
        ep, _ = self.load(bag, episode="/leader/joint_states")
        self.assertEqual(ep["runs"][0]["frames"][0][1], 5.0)
        table = self.csv("t.csv", seeds=(0, 1), columns=("state.a", "state.b", "action.a effort", "action.b effort"))
        ep, log = self.load(bag, table, episode="/leader/joint_states")
        self.assertEqual(ep["runs"][0]["frames"][0][1], 5.0)
        self.assertNotIn("holds a single run", log)
        with self.assertRaisesRegex(ValueError, "'/nope' not found"):
            self.load(bag, self.csv("t.csv", seeds=(0, 1)), episode="/nope")

    def test_a_state_only_map_still_reads_commands(self):
        ep, log = self.load(self.commanded(), mapping={"state": ["a"]})
        self.assertIn("commands from /t", log)
        self.assertNotIn("no command topic found", log)
        row = ep["runs"][0]["frames"][1]
        self.assertAlmostEqual(row[1], -0.1, places=6)  # measured a, not the command for a
        self.assertAlmostEqual(row[2], 0.9, places=6)

    def test_a_state_only_map_on_a_bag_without_commands(self):
        _, log = self.load(self.bag(), mapping={"state": ["a"]})
        self.assertIn("no command topic found", log)

    def test_a_state_map_of_joint_state_fields(self):
        ep, log = self.load(self.commanded(), mapping={"state": ["position", "velocity"]})
        self.assertEqual(ep["signals"][0], ["a", "b", "a velocity", "b velocity"])
        self.assertIn("which the commands in this bag don't include", log)
        self.assertNotIn("no command topic found", log)

    def test_a_map_can_choose_the_commands_of_some_joints(self):
        ep, log = self.load(self.commanded(), mapping={"action": ["b"]})
        self.assertEqual(ep["signals"][1], ["b"])
        self.assertIn("commands from /t", log)
        ep, log = self.load(self.commanded(), mapping={"action": ["effort"]})
        self.assertEqual(ep["signals"][1], ["a effort", "b effort"])
        self.assertNotIn("commands from", log)

    def test_a_cut_off_bag_is_explained(self):
        bag = self.commanded()
        bag.write_bytes(bag.read_bytes()[:-300])
        for inputs in ((bag,), (bag, self.csv("t.csv", seeds=(0, 1)))):
            with self.assertRaisesRegex(ValueError, "incomplete or damaged. Try: mcap recover"):
                self.load(*inputs, episode=0)

    def test_a_bag_with_nothing_to_use_as_actions(self):
        bag = self.bag(effort=False)
        with self.assertRaisesRegex(ValueError, "--action /joint_states to compare positions only"):
            self.load(bag)
        ep, _ = self.load(bag, actions=["/joint_states"])
        self.assertEqual(ep["signals"][1], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
