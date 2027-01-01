"""`policydiff import` says what it did to the logs, and `--strict` refuses to guess."""

import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from policydiff.import_report import CODES
from policydiff.importer import import_recordings
from policydiff.recorder import Run, save_run


def has(module):
    return importlib.util.find_spec(module) is not None


def wave(i, joint, hz=50.0):
    return math.sin(2 * math.pi * 0.4 * i / hz + joint) + joint


def write_csv(
    path, *, steps=200, hz=50.0, time_scale=1.0, scale=1.0, skip=(), columns=("elbow", "wrist"),
    idle=0, extra=(), episodes=None, newline=True,
):
    header = ["time", *[f"state.{c}" for c in columns], *[f"action.{c}" for c in columns], *extra]
    if episodes:
        header.append("episode")
    rows = []
    for episode in range(episodes or 1):
        for k in range(steps):
            if k in skip:
                continue
            values = [wave(max(0, k - idle), j, hz) * scale for j in range(len(columns))]
            row = [k / hz * time_scale, *values, *values, *[0.0] * len(extra)]
            rows.append(",".join([*[f"{v:.6f}" for v in row], *([str(episode)] if episodes else [])]))
    text = "\n".join([",".join(header), *rows]) + "\n"
    path.write_text(text if newline else text[:-7])
    return path


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.out = self.dir / "pair.json"

    def run_import(self, inputs, **options):
        """Return (exit code, printed text, JSON report)."""
        self.out.unlink(missing_ok=True)
        report = self.dir / "report.json"
        report.unlink(missing_ok=True)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            code = import_recordings(inputs, self.out, yes=True, stream=printed, report=report, **options)
        data = json.loads(report.read_text()) if report.exists() else None
        return code, printed.getvalue(), data

    def codes(self, inputs, **options):
        code, _text, data = self.run_import(inputs, strict=True, **options)
        found = {w["code"] for w in data["warnings"]}
        self.assertLessEqual(found, set(CODES))
        self.assertEqual(code, 2 if found else 0)
        self.assertEqual(self.out.exists(), not found)
        self.assertEqual(data["written"], not found)
        return found

    def csv_pair(self, a=None, b=None):
        return [write_csv(self.dir / "a.csv", **(a or {})), write_csv(self.dir / "b.csv", **(b or {}))]


class Tables(Case):
    def test_clean_logs_pass_strict(self):
        self.assertEqual(self.codes(self.csv_pair()), set())
        # Different rates are resampled, which is reported rather than warned about.
        inputs = self.csv_pair(b={"hz": 100.0, "steps": 400})
        self.assertEqual(self.codes(inputs), set())
        _, _, data = self.run_import(inputs)
        self.assertGreater(data["episodes"][0]["sides"][1]["samples"]["dropped"], 0)

    def test_without_strict_the_exit_code_and_recording_are_unchanged(self):
        inputs = self.csv_pair(b={"skip": range(50, 120)})
        code, text, data = self.run_import(inputs)
        self.assertEqual((code, data["written"]), (0, True))
        self.assertIn("WARNING [gaps_filled] B", text)
        loose = self.out.read_bytes()
        code, _, _ = self.run_import(inputs, strict=True, allow_warnings=["gaps_filled"])
        self.assertEqual((code, self.out.read_bytes()), (0, loose))

    def test_strict_writes_nothing_not_even_the_map(self):
        inputs = self.csv_pair(b={"skip": range(50, 120)})
        code, text, data = self.run_import(inputs, strict=True, save_map=self.dir / "map.json")
        self.assertEqual(code, 2)
        self.assertFalse(self.out.exists() or (self.dir / "map.json").exists())
        self.assertIn("--allow-warning", text)
        gap = data["episodes"][0]["sides"][1]["gaps"][0]
        self.assertAlmostEqual(gap["length_s"], 1.42, places=2)

    def test_the_report_cannot_overwrite_an_input(self):
        inputs = self.csv_pair()
        before = inputs[0].read_bytes()
        with self.assertRaisesRegex(ValueError, "--report"):
            import_recordings(inputs, self.out, yes=True, report=inputs[0], stream=io.StringIO())
        self.assertEqual(inputs[0].read_bytes(), before)

    def test_unknown_codes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown warning code"):
            self.run_import(self.csv_pair(), strict=True, allow_warnings=["gap_filled"])

    def test_length_start_units_and_interval(self):
        self.assertEqual(self.codes(self.csv_pair(b={"steps": 60})), {"duration_mismatch"})
        self.assertIn("start_mismatch", self.codes(self.csv_pair(b={"idle": 80})))
        self.assertEqual(self.codes(self.csv_pair(b={"scale": 180 / math.pi})), {"unit_mismatch"})
        millis = {"time_scale": 1000.0}
        self.assertEqual(self.codes(self.csv_pair(millis, millis)), {"implausible_dt"})

    def test_a_file_cut_mid_row(self):
        inputs = self.csv_pair(b={"newline": False})
        self.assertIn("truncated_file", self.codes(inputs))

    def test_ignored_columns_and_the_choice_that_silences_them(self):
        inputs = self.csv_pair({"extra": ("target_elbow",)}, {"extra": ("target_elbow",)})
        self.assertEqual(self.codes(inputs), {"several_command_sources"})
        mapping = {"action": ["action.elbow", "action.wrist"]}
        self.assertEqual(self.codes(inputs, mapping=mapping), set())

    def test_only_the_first_of_several_episodes(self):
        path = write_csv(self.dir / "many.csv", episodes=2)
        self.assertEqual(self.codes([path]), {"episode_not_chosen"})
        self.assertEqual(self.codes([path], episode=1), set())

    def test_short_output_by_default_and_everything_on_request(self):
        inputs = self.csv_pair()
        _, short, _ = self.run_import(inputs)
        self.assertIn("no warnings", short)
        self.assertNotIn("range state", short)
        _, long, _ = self.run_import(inputs, details=True)
        for part in ("format tabular", "state from: state.elbow", "range action action.wrist", "gaps: none"):
            self.assertIn(part, long)


class Native(Case):
    def recording(self, name, order):
        run = Run(name, "Simulation")
        for k in range(100):
            values = [wave(k, j) for j in order]
            run.log({f"[{i}]": v for i, v in enumerate(values)}, {f"[{i}]": v for i, v in enumerate(values)})
        path = self.dir / f"{name}.json"
        save_run(path, run, task="t", seed=0, dt=0.02)
        return path

    def test_unnamed_signals_in_another_order(self):
        same = [self.recording("a", [0, 1, 2]), self.recording("b", [0, 1, 2])]
        self.assertEqual(self.codes(same), set())
        swapped = [same[0], self.recording("b", [2, 1, 0])]
        # The runs also seem to start from different poses, which is the same problem seen twice.
        self.assertEqual(self.codes(swapped), {"columns_look_swapped", "start_mismatch"})


class Labelled(Case):
    def test_a_run_labelled_a_success_may_be_shorter(self):
        inputs = self.csv_pair(b={"steps": 80})
        self.assertEqual(self.codes(inputs), {"duration_mismatch"})
        labels = self.dir / "outcomes.csv"
        labels.write_text("run,episode,outcome\nA,0,success\nB,0,success\n")
        self.assertEqual(self.codes(inputs, outcomes=labels), set())
        labels.write_text("run,episode,outcome\nA,0,success\nB,0,failure\n")
        self.assertEqual(self.codes(inputs, outcomes=labels), {"duration_mismatch"})


class Messages(Case):
    def failing(self, inputs, **options):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                code = import_recordings(inputs, self.out, stream=printed, non_interactive=True, **options)
            except ValueError as exc:
                return None, str(exc)
        return code, printed.getvalue()

    def test_a_bad_value_names_its_file(self):
        good, bad = self.csv_pair()
        bad.write_text(bad.read_text().replace("\n0.100000,", "\n0.100000,nan,", 1).replace("nan,0.", "nan,", 1))
        _, message = self.failing([good, bad])
        self.assertIn(str(bad), message)
        self.assertNotIn(str(good), message)

    def test_degrees_against_radians_suggests_converting_not_renaming(self):
        a = write_csv(self.dir / "a.csv", columns=("elbow (rad)",))
        b = write_csv(self.dir / "b.csv", columns=("elbow (deg)",), scale=180 / math.pi)
        code, text = self.failing([a, b])
        self.assertEqual(code, 2)
        self.assertIn('units: {"state.elbow (deg)": 0.01745329252}', text)
        renames = {f"{g}.elbow (deg)": f"{g}.elbow (rad)" for g in ("state", "action")}
        units = dict.fromkeys(renames, math.pi / 180)
        self.assertEqual(self.codes([a, b], mapping={"renames": renames, "units": units}), set())

    @unittest.skipUnless(has("h5py"), "hdf5 extra")
    def test_dt_is_the_interval_of_a_file_that_stores_none(self):
        import h5py

        inputs = [self.dir / "a.hdf5", self.dir / "b.hdf5"]
        for path in inputs:
            with h5py.File(path, "w") as f:
                f["observations/qpos"] = [[wave(i, 0)] for i in range(50)]
                f["action"] = [[wave(i, 0)] for i in range(50)]
        _, message = self.failing(inputs)
        self.assertIn("--dt", message)
        saved = self.dir / "map.json"
        self.assertEqual(self.failing(inputs, dt=0.04, save_map=saved)[0], 0)
        episode = json.loads(self.out.read_text())[0]
        self.assertEqual((episode["dt"], len(episode["runs"][0]["frames"])), (0.04, 50))
        self.assertEqual(self.failing(inputs, mapping=saved)[0], 0)


@unittest.skipUnless(has("mcap_ros2"), "logs extra")
class Bags(Case):
    def bag(self, name, *, steps=60, topics=("/arm/trajectory",), array=False, points=1,
            effort=True, pause=None, every=1, second_arm=False,
            second_until=10**9):
        from mcap_ros2.writer import Writer

        from tests.test_ros_commands import ARRAY, HEADER, JOINT_STATE, TRAJECTORY, ZERO

        path = self.dir / name / "run.mcap"
        path.parent.mkdir(exist_ok=True)
        with path.open("wb") as fh:
            w = Writer(fh)
            js = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE)
            jt = w.register_msgdef("trajectory_msgs/msg/JointTrajectory", TRAJECTORY)
            ar = w.register_msgdef("std_msgs/msg/Float64MultiArray", ARRAY)

            def send(topic, schema, message, t):
                w.write_message(topic, schema, message, log_time=t, publish_time=t)

            for i in range(steps):
                t = 10**9 + i * 50_000_000 + (int(1.4e9) if pause is not None and i >= pause else 0)
                q = [wave(i, 0, 20), wave(i, 1, 20)]
                for topic in topics:
                    point = {"positions": q, "velocities": [], "accelerations": [], "effort": [],
                             "time_from_start": ZERO}
                    for k in range(every):
                        send(topic, jt, {"header": HEADER, "joint_names": ["a", "b"], "points": [point] * points},
                             t + k * (50_000_000 // every))
                if array:
                    send("/arm/commands", ar, {"layout": {"dim": [], "data_offset": 0}, "data": q}, t)
                state = {"header": HEADER, "name": ["a", "b"], "position": q, "velocity": [],
                         "effort": q if effort else []}
                send("/joint_states", js, state, t + 1000)
                if second_arm and i < second_until:
                    send("/other/joint_states", js, {**state, "name": ["c", "d"]}, t + 2000)
            w.finish()
        return path

    def pair(self, **options):
        return [self.bag("a", **options), self.bag("b", **options)]

    def test_clean_bags_pass_strict(self):
        self.assertEqual(self.codes(self.pair()), set())

    def test_two_command_topics_until_one_is_chosen(self):
        inputs = self.pair(topics=("/arm/trajectory", "/raw/trajectory"))
        self.assertEqual(self.codes(inputs), {"several_command_sources"})
        self.assertEqual(self.codes(inputs, actions=["/raw/trajectory"]), set())

    def test_two_arms_until_one_is_chosen(self):
        inputs = self.pair(second_arm=True)
        self.assertEqual(self.codes(inputs), {"several_state_sources"})
        self.assertEqual(self.codes(inputs, episode="/joint_states"), set())

    def test_a_publisher_that_stops_early_is_reported(self):
        inputs = self.pair(second_arm=True, second_until=20)
        both = ["/joint_states", "/other/joint_states"]
        self.assertEqual(self.codes(inputs, states=both), {"gaps_filled"})

    def test_two_arms_merged_with_state(self):
        inputs = self.pair(second_arm=True)
        _, _, data = self.run_import(inputs)
        self.assertIn("--state /joint_states --state /other/joint_states", data["warnings"][0]["next"])
        self.assertEqual(self.codes(inputs, states=["/joint_states", "/other/joint_states"]), set())
        side = self.run_import(inputs, states=["/joint_states", "/other/joint_states"])[2]["episodes"][0]["sides"][0]
        self.assertEqual(side["state"]["signals"], ["a", "b", "c", "d"])

    def test_an_episode_number_meant_for_a_dataset_does_not_choose_the_arm(self):
        table = write_csv(self.dir / "many.csv", episodes=2, columns=("a", "b"), steps=60, hz=20.0)
        _, _, data = self.run_import([self.bag("a", second_arm=True), table], episode=1)
        self.assertIn("several_state_sources", {w["code"] for w in data["warnings"]})

    def test_long_trajectories_until_a_point_is_chosen(self):
        inputs = self.pair(points=5)
        self.assertEqual(self.codes(inputs), {"trajectory_points_ignored"})
        self.assertEqual(self.codes(inputs, actions=["/arm/trajectory"]), {"trajectory_points_ignored"})
        self.assertEqual(self.codes(inputs, actions=["/arm/trajectory:points[0].positions"]), set())

    def test_arrays_until_the_map_names_them(self):
        inputs = self.pair(topics=(), array=True)
        self.assertEqual(self.codes(inputs), {"unnamed_command_array"})
        renames = {"arm/commands[0]": "a", "arm/commands[1]": "b"}
        self.assertEqual(self.codes(inputs, mapping={"renames": renames}), set())

    def test_measurements_standing_in_for_commands(self):
        inputs = self.pair(topics=())
        self.assertEqual(self.codes(inputs), {"measured_actions"})
        self.assertEqual(self.codes(inputs, mapping={"action": ["effort"]}), set())

    def test_gaps_and_commands_faster_than_the_joint_states(self):
        self.assertEqual(self.codes([self.bag("a", steps=200), self.bag("b", steps=200, pause=30)]), {"gaps_filled"})
        self.assertEqual(self.codes(self.pair(every=4)), set())  # sampled at the command rate
        self.assertEqual(self.codes(self.pair(every=4), dt=0.05), {"command_samples_dropped"})


if __name__ == "__main__":
    unittest.main()
