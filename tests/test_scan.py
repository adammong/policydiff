import contextlib
import gzip
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policydiff.cli import main as cli_main
from policydiff.scan import (
    BOTH,
    NEITHER,
    UNKNOWN,
    WIN_A,
    WIN_B,
    classify,
    first_divergence,
    scan,
    succeeded,
    terminal,
)

ROOT = Path(__file__).resolve().parents[1]


def run(name, outcome, xs, grips):
    frames = [[0.0, x, g, 0.0, None] for x, g in zip(xs, grips)]
    return {"name": name, "source": "Simulation", "outcome": outcome, "score": 0.0, "frames": frames}


def episode(task, seed, outcome_a, outcome_b, *, split=None, steps=40):
    xs_a = [i / steps for i in range(steps)]
    xs_b = list(xs_a) if split is None else xs_a[:split] + [xs_a[split]] * (steps - split)
    grips_a = [0.0] * 10 + [1.0] * (steps - 10)
    grips_b = [0.0] * 20 + [1.0] * (steps - 20)
    return {
        "format": 1,
        "task": task,
        "seed": seed,
        "dt": 0.05,
        "signals": [["x", "gripper"], ["dx"]],
        "runs": [
            run("SmolVLA", outcome_a, xs_a, grips_a),
            run("pi0.5", outcome_b, xs_b, grips_b),
        ],
    }


def write(path, episodes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(episodes), encoding="utf8")


class Outcomes(unittest.TestCase):
    def test_success_from_outcome_text_then_score(self):
        self.assertTrue(succeeded({"outcome": "Success at step 12"}))
        self.assertFalse(succeeded({"outcome": "No success in 520 steps"}))
        self.assertFalse(succeeded({"outcome": "Failed: dropped cube"}))
        self.assertIsNone(succeeded({"outcome": "Recorded", "score": 3}))
        self.assertTrue(succeeded({"outcome": "Recorded", "score": 3}, success_score=1))
        self.assertIsNone(
            succeeded({"outcome": "Recorded", "score": 3, "has_rewards": False}, success_score=1)
        )

    def test_ending_is_not_an_outcome(self):
        for ending in ("Time limit", "Terminated"):
            run = {"outcome": ending, "score": 3500}
            self.assertIsNone(succeeded(run))
            self.assertIs(succeeded(run, success_score=3000), True)
            self.assertIs(succeeded(run, success_score=4000), False)

    def test_success_prefix_is_not_enough(self):
        for text in ("Success: False", "Success rate 0.0", "Successful grasp, then dropped"):
            self.assertIsNone(succeeded({"outcome": text}), text)
        for text in ("Success", "success", "Successful", "Success at step 12"):
            self.assertIs(succeeded({"outcome": text}), True, text)

    def test_bundled_hopper_demo_by_score(self):
        demo = ROOT / "policydiff" / "episodes.json"
        summary, flips = scan([demo], success_score=3000)
        self.assertEqual(summary["groups"][0]["b_success"], 6)
        self.assertEqual(len(flips), 5)
        unscored, _ = scan([demo])
        self.assertEqual(unscored["groups"][0][UNKNOWN], 6)
        self.assertNotIn("0.0%", terminal(unscored))

    def test_classify(self):
        self.assertEqual(classify(True, False), WIN_A)
        self.assertEqual(classify(False, True), WIN_B)
        self.assertEqual(classify(True, True), BOTH)
        self.assertEqual(classify(False, False), NEITHER)
        self.assertEqual(classify(None, True), UNKNOWN)


class Divergence(unittest.TestCase):
    def test_first_sustained_gap_on_state_signal(self):
        ep = episode("t", 0, "Success at step 30", "No success in 40 steps", split=20)
        div = first_divergence(ep, fraction=0.1, hold_seconds=0.2)
        # The gripper differs from step 10 (closes at 10 in A, 20 in B) before x splits at 20.
        self.assertEqual(div["signal"], "gripper")
        self.assertEqual(div["step"], 10)
        self.assertAlmostEqual(div["seconds"], 0.5)

    def test_identical_runs_never_diverge(self):
        ep = episode("t", 0, "Success at step 3", "Success at step 3")
        ep["runs"][1]["frames"] = ep["runs"][0]["frames"]
        self.assertIsNone(first_divergence(ep))


class ScanFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write(self.dir / "libero_10" / "task-00.json", [
            episode("libero_10 0: put both pots", 0, "Success at step 30", "No success in 40 steps", split=20),
            episode("libero_10 0: put both pots", 1, "Success at step 30", "Success at step 35"),
        ])
        write(self.dir / "libero_goal" / "task-03.json", [
            episode("libero_goal 3: open the drawer", 0, "No success in 40 steps", "Success at step 25", split=5),
            episode("libero_goal 3: open the drawer", 1, "No success in 40 steps", "No success in 40 steps"),
        ])
        # Interrupted sweep output must be ignored.
        (self.dir / "libero_goal" / "task-04.partial.json").write_text("[", encoding="utf8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_groups_and_flips(self):
        summary, flips = scan([self.dir])
        self.assertEqual(summary["names"], ["SmolVLA", "pi0.5"])
        groups = {g["group"]: g for g in summary["groups"]}
        self.assertEqual(set(groups), {"libero_10", "libero_goal"})
        self.assertEqual(groups["libero_10"][WIN_A], 1)
        self.assertEqual(groups["libero_10"][BOTH], 1)
        self.assertEqual(groups["libero_goal"][WIN_B], 1)
        self.assertEqual(groups["libero_goal"][NEITHER], 1)
        self.assertEqual(len(flips), 2)
        flip = next(r for r in summary["episodes"] if r["result"] == WIN_A)
        self.assertAlmostEqual(flip["a_success_seconds"], 29 * 0.05)
        self.assertEqual(flip["divergence_signal"], "gripper")

    def test_group_by_task_and_dir(self):
        by_task, _ = scan([self.dir], group_by="task")
        self.assertEqual([g["group"] for g in by_task["groups"]], ["libero_10 0", "libero_goal 3"])
        by_dir, _ = scan([self.dir], group_by="dir")
        self.assertEqual(
            [Path(g["group"]).name for g in by_dir["groups"]], ["libero_10", "libero_goal"]
        )

    def _cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["policydiff", *args]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli_main()
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_cli_writes_extract_and_csv(self):
        flips = self.dir / "flips.json.gz"
        table = self.dir / "scan.csv"
        code, out, err = self._cli("scan", str(self.dir), "--extract", str(flips), "--csv", str(table))
        self.assertEqual(code, 0, err)
        self.assertIn("2 success flip(s)", out)
        self.assertIn("libero_goal", out)
        extracted = json.loads(gzip.decompress(flips.read_bytes()))
        self.assertEqual(len(extracted), 2)
        self.assertEqual(len(table.read_text(encoding="utf8").strip().splitlines()), 5)
        # The extracted file is a valid paired recording.
        from policydiff.cli import read

        self.assertEqual(len(read(flips)), 2)

    def test_cli_json(self):
        code, out, _ = self._cli("scan", str(self.dir / "libero_10"), "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["groups"][0]["episodes"], 2)

    def test_extract_renames_colliding_episodes(self):
        write(self.dir / "camera_shift" / "libero_10" / "task-00.json", [
            episode("libero_10 0: put both pots", 0, "Success at step 30", "No success in 40 steps", split=20),
        ])
        flips = self.dir / "flips.json"
        code, _, err = self._cli("scan", str(self.dir), "--extract", str(flips))
        self.assertEqual(code, 0, err)
        tasks = [(e["task"], e["seed"]) for e in json.loads(flips.read_text(encoding="utf8"))]
        self.assertEqual(len(tasks), len(set(tasks)))

    def test_missing_input_is_an_error(self):
        code, _, err = self._cli("scan", str(self.dir / "nope"))
        self.assertEqual(code, 2)
        self.assertIn("does not exist", err)


class Endings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        # What the robosuite and ManiSkill adapters used to write: 18 of 20 against 4 of 20.
        self.file = self.dir / "pair.json"
        write(self.file, [
            episode("Reach", seed, "Success" if seed < 18 else "Time limit", "Success" if seed < 4 else "Time limit")
            for seed in range(20)
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_endings_count_as_failures_once_a_run_succeeds(self):
        summary, flips = scan([self.file])
        group = summary["groups"][0]
        self.assertEqual((group["a_success"], group["a_known"]), (18, 20))
        self.assertEqual((group["b_success"], group["b_known"]), (4, 20))
        self.assertEqual((group[WIN_A], group[NEITHER], group[UNKNOWN], len(flips)), (14, 2, 0, 14))
        self.assertIn("18 run(s) ended with 'Time limit'", summary["notes"][0])
        text = terminal(summary)
        self.assertIn("90.0%", text)
        self.assertIn("20.0%", text)
        self.assertIn("--success-outcome", text)

    def test_success_in_another_file_settles_the_endings(self):
        write(self.dir / "failed.json", [episode("Push", 0, "Time limit", "Terminated")])
        summary, _ = scan([self.file, self.dir / "failed.json"])
        self.assertEqual(summary["episodes"][-1]["result"], NEITHER)

    def test_success_outcome(self):
        summary, flips = scan([self.file], success_outcomes=["time limit"])
        self.assertEqual(summary["groups"][0]["b_success"], 16)
        self.assertEqual(len(flips), 14)
        self.assertEqual(summary["notes"], [])

    def test_rates_say_how_many_runs_they_cover(self):
        write(self.file, [episode("Reach", 0, "Success", "Success")] + [
            episode("Reach", seed, "Recorded", "Recorded") for seed in range(1, 4)
        ])
        text = terminal(scan([self.file])[0])
        self.assertIn("100.0% of 1", text)

    def test_no_time_for_a_run_that_did_not_succeed(self):
        write(self.file, [episode("Reach", 0, "Success at step 3", "Failed: fell at step 9")])
        row = scan([self.file])[0]["episodes"][0]
        self.assertAlmostEqual(row["a_success_seconds"], 2 * 0.05)
        self.assertIsNone(row["b_success_seconds"])


def _load_sweep():
    spec = importlib.util.spec_from_file_location("sweep", ROOT / "benchmarks" / "sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Sweep(unittest.TestCase):
    def test_bundled_configs_expand(self):
        sweep = _load_sweep()
        config = sweep.load(ROOT / "benchmarks" / "libero.json")
        jobs = sweep.jobs(config, Path("out"))
        self.assertEqual(len(jobs), 40)
        label, output, argv = jobs[0]
        self.assertEqual(label, "libero_10 task-00")
        self.assertEqual(output, Path("out/libero_10/task-00.json"))
        self.assertEqual(argv[:4], ["vla", config["policy_a"], config["policy_b"], "out/libero_10/task-00.json"])
        self.assertIn("--names", argv)
        smoke = sweep.jobs(sweep.load(ROOT / "benchmarks" / "libero-smoke.json"), Path("out"))
        self.assertEqual(len(smoke), 1)
        self.assertEqual(smoke[0][2][smoke[0][2].index("--episodes") + 1], "2")

    def test_chunks_shards_and_overrides(self):
        sweep = _load_sweep()
        config = {
            "policy_a": "a", "policy_b": "b", "tasks_per_job": 3, "episodes": 5,
            "rename": {"observation.images.image": "observation.images.base"},
            "suites": [{"task": "s", "task_ids": [0, 1, 2, 3], "label": "s-cam", "episodes": 2}],
        }
        jobs = sweep.jobs(config, Path("o"))
        self.assertEqual([j[0] for j in jobs], ["s-cam tasks-0-1-2", "s-cam task-03"])
        self.assertEqual(jobs[0][2][jobs[0][2].index("--episodes") + 1], "2")
        self.assertIn("observation.images.image=observation.images.base", jobs[0][2])
        self.assertEqual(sweep.shard(list(range(5)), "1/2"), [1, 3])
        with self.assertRaises(ValueError):
            sweep.shard([1], "2/2")

    def test_dry_run_skips_finished_jobs(self):
        sweep = _load_sweep()
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp) / "libero_10" / "task-00.json", [])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = sweep.main([str(ROOT / "benchmarks" / "libero.json"), "--out", tmp, "--dry-run", "--only", "libero_10"])
        self.assertEqual(code, 0)
        self.assertIn("10 job(s), 1 already done, 9 to run", out.getvalue())
        self.assertNotIn("task-00.json", out.getvalue())


if __name__ == "__main__":
    unittest.main()
