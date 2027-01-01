"""Tests for hand-written success labels and the success gate of `policydiff check`."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from policydiff import Run, pair_runs, save_episodes
from policydiff.artifacts import read_json
from policydiff.cli import main
from policydiff.success_gate import change_range, gate, more_episodes, score, verdict

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with patch("sys.argv", ["policydiff", *map(str, args)]), redirect_stdout(out), redirect_stderr(err):
        try:
            code = main()
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def run(name, outcome="Recorded", reward=None, frames=4):
    result = Run(name, "Hardware")
    for i in range(frames):
        result.log({"joint": float(i)}, {"command": float(i)}, reward=reward)
    result.outcome = outcome
    return result


def pair(a, b, seed, task="Pick"):
    return pair_runs({seed: a}, {seed: b}, dt=0.1, task=task)[0]


def paired_file(path, outcomes, reward=None):
    """One episode per (baseline outcome, candidate outcome)."""
    episodes = [
        pair(run("old", a, reward), run("new", b, reward), seed) for seed, (a, b) in enumerate(outcomes)
    ]
    save_episodes(path, episodes)
    return path


S, F = "Success", "Failure"


class StatisticsTest(unittest.TestCase):
    def test_score_with_no_discordant_episode_keeps_a_width(self):
        # With no differing episode the score for a drop of d is sqrt(n d / (1 - d)).
        for n in (5, 25, 50):
            self.assertAlmostEqual(score(0, 0, n, -0.1), math.sqrt(n * 0.1 / 0.9))
            low, high = change_range(0, 0, n)
            z = 1.959963984540054
            self.assertAlmostEqual(low, -z * z / (n + z * z), places=6)
            self.assertAlmostEqual(high, -low, places=6)
        self.assertEqual(verdict(0, 0, 34, 0.1), "inconclusive")
        self.assertEqual(verdict(0, 0, 35, 0.1), "acceptable")
        self.assertEqual(more_episodes(0, 0, 10, 0.1), 25)

    def test_range_mirrors_and_covers_the_extremes(self):
        low, high = change_range(2, 5, 20)
        other_low, other_high = change_range(5, 2, 20)
        self.assertAlmostEqual(low, -other_high, places=9)
        self.assertAlmostEqual(high, -other_low, places=9)
        self.assertLess(low, -0.15)
        self.assertGreater(high, -0.15)
        self.assertAlmostEqual(change_range(0, 10, 10)[0], -1.0, places=6)
        self.assertAlmostEqual(change_range(10, 0, 10)[1], 1.0, places=6)

    def test_error_rates_at_the_limit(self):
        # Exact rates over every possible count, when the true drop equals the one allowed.
        for n in (5, 10, 30, 50):
            for allowed in (0.1, 0.2):
                results = {(w, l): verdict(w, l, n, allowed) for w in range(n + 1) for l in range(n - w + 1)}
                for step in range(21):
                    discordant = allowed + step * (1 - allowed) / 20
                    won, lost = (discordant - allowed) / 2, (discordant + allowed) / 2
                    rates = {"acceptable": 0.0, "worse": 0.0, "inconclusive": 0.0}
                    for (w, l), result in results.items():
                        rates[result] += (
                            math.comb(n, w) * math.comb(n - w, l) * won**w * lost**l
                            * max(0.0, 1 - won - lost) ** (n - w - l)
                        )
                    self.assertLess(rates["acceptable"], 0.045, (n, allowed, discordant))
                    self.assertLess(rates["worse"], 0.055, (n, allowed, discordant))

    def test_unknown_results_block_a_pass_but_not_a_clear_failure(self):
        self.assertEqual(verdict(0, 0, 50, 0.1), "acceptable")
        self.assertEqual(verdict(0, 0, 50, 0.1, [(None, None)]), "inconclusive")
        self.assertEqual(verdict(0, 10, 10, 0.1, [(True, None)]), "worse")
        self.assertEqual(verdict(0, 2, 10, 0.1, [(True, None)] * 10), "inconclusive")
        self.assertEqual(verdict(0, 0, 0, 0.1, [(None, None)] * 3), "inconclusive")


class CheckGateTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check(self, outcomes, *args, reward=None):
        path = paired_file(self.root / "pair.json", outcomes, reward)
        code, out, err = cli("check", path, *args)
        return code, json.loads(out) if out else None, err

    def test_three_results_without_rewards(self):
        code, data, err = self.check([(S, F)] * 10, "--max-success-drop", "0.1")
        self.assertEqual(code, 1, err)
        self.assertEqual(data["success"]["verdict"], "worse")
        self.assertEqual(data["success"]["baseline"]["successes"], 10)
        self.assertEqual(data["success"]["candidate"]["rate"], 0.0)
        self.assertEqual(len(data["success"]["lost"]), 10)
        self.assertIsNone(data["returns"])
        self.assertIn("WORSE", err)

        code, data, err = self.check([(S, S)] * 40, "--max-success-drop", "10%")
        self.assertEqual((code, data["success"]["verdict"]), (0, "acceptable"), err)

        code, data, err = self.check([(S, S)] * 10, "--max-success-drop", "0.1")
        self.assertEqual((code, data["success"]["more_episodes"]), (2, 25), err)
        self.assertIn("25 more episode", err)

    def test_unknown_outcomes_exit_2(self):
        code, data, err = self.check([(S, S)] * 40 + [(S, "Recorded")], "--max-success-drop", "0.1")
        self.assertEqual(code, 2, err)
        self.assertEqual(data["success"]["unknown"][0]["seed"], 40)
        self.assertEqual(data["success"]["baseline"]["n"], 40)
        code, data, err = self.check([("Recorded", "Recorded")] * 3, "--max-success-drop", "0.1")
        self.assertEqual(code, 2, err)
        self.assertIsNone(data["success"]["change"]["value"])

    def test_endings_and_success_outcome(self):
        outcomes = [("Success at step 2", "Time limit")] * 10
        code, data, _ = self.check(outcomes, "--max-success-drop", "0.1")
        self.assertEqual(code, 1)
        self.assertIn("count as failures", data["success"]["notes"][0])
        code, data, _ = self.check(
            [("Time limit", "Terminated")] * 10, "--max-success-drop", "0.1", "--success-outcome", "Time limit"
        )
        self.assertEqual((code, data["success"]["candidate"]["successes"]), (1, 0))

    def test_tolerance_is_only_applied_when_given(self):
        path = self.root / "pair.json"
        episodes = [
            pair(run("old", S, 1.0), run("new", S, 0.5), seed)
            for seed in range(40)
        ]
        save_episodes(path, episodes)
        self.assertEqual(cli("check", path, "--max-success-drop", "0.1")[0], 0)
        code, out, err = cli("check", path, "--max-success-drop", "0.1", "--tolerance", "0")
        self.assertEqual(code, 1, err)
        self.assertEqual(len(json.loads(out)["returns"]), 40)
        self.assertIn("40 of 40", err)
        self.assertEqual(cli("check", path, "--max-success-drop", "0.1", "--tolerance", "10")[0], 0)

    def test_tolerance_on_unscored_recordings_exits_2(self):
        code, _, err = self.check([(S, S)] * 40, "--max-success-drop", "0.1", "--tolerance", "1")
        self.assertEqual(code, 2, err)

    def test_without_the_flag_nothing_changes(self):
        code, data, _ = self.check([(S, F)] * 10, reward=1.0)
        self.assertEqual(code, 0)
        self.assertIsInstance(data, list)
        self.assertEqual(data[0]["status"], "pass")

    def test_bad_options(self):
        for args in (["--max-success-drop", "0"], ["--max-success-drop", "1"], ["--max-success-drop", "x"],
                     ["--success-score", "1"], ["--success-outcome", "Time limit"]):
            code, out, err = self.check([(S, S)], *args)
            self.assertEqual((code, out), (2, None), (args, err))
        with self.assertRaises(ValueError):
            gate([], float("nan"))


class LabelsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for side in ("a", "b"):
            episodes = [
                {"format": 1, "task": "Pick", "seed": seed, "dt": 0.1,
                 "signals": [["joint"], ["command"]], "runs": [run(side, frames=20).data("Recorded")]}
                for seed in range(3)
            ]
            (self.root / f"{side}.json").write_text(json.dumps(episodes), encoding="utf8")
        self.out = self.root / "pair.json"

    def load(self, text, *args):
        (self.root / "labels.csv").write_text(text, encoding="utf-8-sig")
        return cli(
            "import", self.root / "a.json", self.root / "b.json", "-o", self.out,
            "--outcomes", self.root / "labels.csv", *args,
        )

    def outcomes(self):
        return [[r["outcome"] for r in ep["runs"]] for ep in read_json(self.out)]

    def test_labels_become_outcomes(self):
        code, out, err = self.load(
            "Run,Episode,Outcome,Time,Note\n"
            'A,0,success,0.5,\n'
            'b,0,Failure,,"dropped it, twice"\n'
            "a,1,success\n"
            ",,,,\n"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            self.outcomes(),
            [["Success at step 6", "Failure"], ["Success", "Recorded"], ["Recorded", "Recorded"]],
        )
        self.assertIn("Labelled 3 of 6", out)
        self.assertIn("3 run(s) have no label", out)

    def test_run_names_and_replaced_outcomes(self):
        code, _, err = self.load("run,episode,outcome\nold,0,failure\n", "--names", "old", "new")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.outcomes()[0], ["Failure", "Recorded"])
        labels = self.root / "again.csv"
        labels.write_text("run,episode,outcome\nA,0,success\n", encoding="utf8")
        code, out, err = cli("import", self.out, "-o", self.root / "again.json", "--outcomes", labels)
        self.assertEqual(code, 0, err)
        self.assertIn("replaced a different recorded outcome: A episode 0 ('Failure')", out)

    def test_bad_rows_write_nothing(self):
        cases = {
            "run,episode,outcome\nA,7,success\n": "no episode 7",
            "run,episode,outcome\nC,0,success\n": "doesn't name one run",
            "run,episode,outcome\nA,0,success\nA,0,failure\n": "same run and episode as line 2",
            "run,episode,outcome\nA,0,success\na,0,success\n": "same run and episode",
            "run,episode,outcome\nA,0,yes\n": "success or failure",
            "run,episode,outcome\nA,0,\n": "success or failure",
            "run,episode,outcome\nA,one,success\n": "whole number",
            "run,episode,outcome,time\nA,0,success,nan\n": "seconds from the start",
            "run,episode,outcome,time\nA,0,success,3\n": "past the end",
            "run,episode,outcome,time\nA,0,failure,1\n": "leave it empty",
            "run,episode,outcome,task\nA,0,success,Push\n": "no episode 0 of task 'Push'",
            "run,episode,outcome\nA,0,success,oops\n": "more cells than the header",
            "run,episode,result\nA,0,success\n": "needs a header line",
            "run,episode,outcome,operator\nA,0,success,me\n": "needs a header line",
            "run,episode,outcome\n": "no rows",
            "": "is empty",
        }
        for text, expected in cases.items():
            code, _, err = self.load(text)
            self.assertEqual(code, 2, text)
            self.assertIn(expected, err, text)
            self.assertFalse(self.out.exists(), text)

    def test_task_column_separates_equal_episode_numbers(self):
        episodes = [
            pair(run("old"), run("new"), 0, task) for task in ("Pick", "Push")
        ]
        save_episodes(self.root / "both.json", episodes)
        labels = self.root / "labels.csv"
        labels.write_text("run,episode,outcome\nA,0,success\n", encoding="utf8")
        args = ("import", self.root / "both.json", "-o", self.out, "--outcomes", labels)
        code, _, err = cli(*args)
        self.assertEqual(code, 2)
        self.assertIn("Add a task column", err)
        labels.write_text("run,episode,task,outcome\nA,0,Push,success\n", encoding="utf8")
        code, _, err = cli(*args)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.outcomes(), [["Recorded", "Recorded"], ["Success", "Recorded"]])

    @unittest.skipUnless(HAS_PYARROW, "pyarrow is required")
    def test_multi_episode_lerobot_folders_and_files(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        for side in ("old_data", "new_data"):
            rows = [
                {"episode_index": e, "frame_index": i, "timestamp": i * 0.1,
                 "observation.state": [float(i)], "action": [float(i)]}
                for e in range(3) for i in range(10)
            ]
            folder = self.root / side
            (folder / "data" / "chunk-000").mkdir(parents=True)
            (folder / "meta").mkdir()
            (folder / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 10}))
            pq.write_table(pa.Table.from_pylist(rows), folder / "data" / "chunk-000" / "file-000.parquet")
        labels = self.root / "labels.csv"
        labels.write_text(
            "run,episode,outcome\n" + "".join(f"A,{e},success\nnew_data,{e},failure\n" for e in range(3)),
            encoding="utf8",
        )
        shard = "data/chunk-000/file-000.parquet"
        for inputs in (("old_data", "new_data"), (f"old_data/{shard}", f"new_data/{shard}")):
            names = ["--names", "old_data", "new_data"]
            code, _, err = cli(
                "import", *(self.root / p for p in inputs), "-o", self.out, "--outcomes", labels, *names
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(self.outcomes(), [["Success", "Failure"]] * 3)
        code, _, err = cli("check", self.out, "--max-success-drop", "0.1")
        self.assertEqual(code, 2, err)  # three episodes are too few to say


if __name__ == "__main__":
    unittest.main()
