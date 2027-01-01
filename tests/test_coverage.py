import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policydiff.cli import main as cli_main
from policydiff.coverage import expected_seeds, missing
from policydiff.gates import test_suite as run_suite

LONG = 100  # 10 s at dt 0.1


def run(name, steps=LONG, reward=1.0, outcome="Recorded"):
    frames = [[reward, 0.0, 0.0, None] for _ in range(steps)]
    return {"name": name, "source": "Simulation", "outcome": outcome, "score": reward * steps, "frames": frames}


def episode(seed, candidate=None, baseline=None, task="Reach"):
    return {
        "format": 1, "task": task, "seed": seed, "dt": 0.1, "signals": [["x"], ["u"]],
        "runs": [baseline or run("base"), candidate or run("cand")],
    }


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, value):
        path = self.dir / name
        path.write_text(json.dumps(value), encoding="utf8")
        return str(path)

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["policydiff", *args]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli_main()
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()


class Required(Files):
    def test_seed_ranges(self):
        self.assertEqual(expected_seeds("0-2,7"), [0, 1, 2, 7])
        self.assertEqual(expected_seeds([3, "5-6"]), [3, 5, 6])
        for bad in ("", "a", "3-1", [1.5], [True], "0-999999999"):
            with self.assertRaises(ValueError):
                expected_seeds(bad)

    def test_every_task_needs_every_seed(self):
        episodes = [episode(0), episode(1), episode(0, task="Push")]
        self.assertEqual(missing(episodes, "0-1"), ["missing seed(s) of task 'Push': 1"])

    def test_repeats_do_not_count_twice(self):
        self.assertEqual(len(missing([episode(0), episode(0)], min_episodes=2)), 1)

    def test_check(self):
        path = self.write("pair.json", [episode(seed) for seed in range(7)])
        plain = self.cli("check", path)
        self.assertEqual(plain[0], 0)
        code, out, err = self.cli("check", path, "--expect-seeds", "0-9", "--min-episodes", "10")
        self.assertEqual(code, 2)
        self.assertIn("missing seed(s): 7, 8, 9", err)
        self.assertIn("at least 10", err)
        self.assertEqual(out, plain[1])
        self.assertEqual(self.cli("check", path, "--expect-seeds", "0-6", "--min-episodes", "7")[0], 0)

    def test_a_regression_outranks_a_gap(self):
        path = self.write("pair.json", [episode(0, run("cand", reward=0.5))])
        self.assertEqual(self.cli("check", path, "--min-episodes", "2")[0], 1)

    def test_check_success_mode(self):
        pairs = [episode(seed, run("c", outcome="Success"), run("b", outcome="Success")) for seed in range(40)]
        path = self.write("pair.json", pairs)
        code, out, _ = self.cli("check", path, "--max-success-drop", "0.1")
        self.assertEqual(code, 0)
        self.assertNotIn("required", json.loads(out))
        code, out, err = self.cli("check", path, "--max-success-drop", "0.1", "--expect-seeds", "0-40")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["exit_code"], 2)
        self.assertEqual(json.loads(out)["required"]["missing"], ["missing seed(s): 40"])
        self.assertIn("missing seed(s): 40", err)

    def test_suite(self):
        path = self.write("pair.json", [episode(0)])
        spec = {"tests": [{"metric": "return_delta", "min": -5}], "expect_seeds": [0, 1], "min_episodes": 2}
        suite = self.write("suite.json", spec)
        with self.assertRaisesRegex(ValueError, "missing seed.*: 1"):
            run_suite(suite, path)
        code, _, err = self.cli("test", suite, path)
        self.assertEqual(code, 2)
        self.assertIn("missing seed(s): 1", err)

    def test_suite_rejects_unknown_keys(self):
        suite = self.write("suite.json", {"tests": [{"metric": "return", "min": 0}], "min_episode": 2})
        code, _, err = self.cli("test", suite, self.write("pair.json", [episode(0)]))
        self.assertEqual(code, 2)
        self.assertIn("min_episode", err)


class StoppedEarly(Files):
    def crash(self, **kwargs):
        # Cost rewards: stopping at 0.4 s of 10 s raises the return.
        return self.write("pair.json", [
            episode(0, run("cand", steps=4, reward=-1.0, **kwargs), run("base", reward=-1.0))
        ])

    def test_warns_without_changing_the_exit_code(self):
        code, out, err = self.cli("check", self.crash(outcome="Terminated"))
        self.assertEqual(code, 0)
        self.assertIn("0.4 s against 10 s", err)
        json.loads(out)
        suite = self.write("suite.json", {"tests": [{"metric": "return_delta", "min": -5}]})
        code, _, err = self.cli("test", suite, self.crash())
        self.assertEqual(code, 0)
        self.assertIn("less than half", err)

    def test_limit_fails(self):
        path = self.crash()
        code, _, err = self.cli("check", path, "--duration-drop", "1")
        self.assertEqual(code, 1)
        self.assertIn("seed 0", err)
        self.assertEqual(self.cli("check", path, "--duration-drop", "9.6")[0], 0)
        self.assertEqual(self.cli("check", path, "--duration-drop", "-1")[0], 2)
        suite = self.write("suite.json", {"tests": [{"metric": "return_delta", "min": -5}], "duration_drop": 1})
        code, out, _ = self.cli("test", suite, path)
        self.assertEqual(code, 1)
        self.assertIn("duration_drop", out)

    def test_early_success_is_not_a_crash(self):
        path = self.crash(outcome="Success at step 4")
        code, _, err = self.cli("check", path, "--duration-drop", "1")
        self.assertEqual((code, err), (0, ""))
        suite = self.write("suite.json", {"tests": [{"metric": "return_delta", "min": -5}], "duration_drop": 1})
        code, _, err = self.cli("test", suite, path)
        self.assertEqual((code, err), (0, ""))

    def test_success_outcome_decides_what_success_is(self):
        path = self.crash(outcome="Goal reached")
        args = ("check", path, "--max-success-drop", "0.5", "--duration-drop", "1")
        self.assertEqual(self.cli(*args)[0], 1)
        _, _, err = self.cli(*args, "--success-outcome", "Goal reached")
        self.assertNotIn("FAIL", err)
        self.assertNotIn("less than half", err)

    def test_slightly_shorter_is_quiet(self):
        path = self.write("pair.json", [episode(0, run("cand", steps=60))])
        self.assertNotIn("less than half", self.cli("check", path, "--tolerance", "100")[2])


if __name__ == "__main__":
    unittest.main()
