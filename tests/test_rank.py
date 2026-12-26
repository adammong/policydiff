import contextlib
import csv
import gzip
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policydiff.artifacts import paired
from policydiff.cli import main as cli_main
from policydiff.rank import mean_range, p_ahead, rank, terminal, wilson

ROOT = Path(__file__).resolve().parents[1]


def run(name, outcome="Recorded", score=None):
    data = {
        "name": name, "source": "Simulation", "outcome": outcome, "score": score or 0.0,
        "frames": [[0.0, 0.0, 0.0, None], [score or 0.0, 1.0, 0.0, None]],
    }
    if score is None:
        data["has_rewards"] = False
    return data


def episode(seed, *runs, task="Pick cube"):
    return {"format": 1, "task": task, "seed": seed, "dt": 0.05, "signals": [["x"], ["dx"]], "runs": list(runs)}


def solved(ok, name="Policy"):
    return run(name, "Success at step 2" if ok else "No success in 2 steps")


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "runs"

    def write(self, name, episodes):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(episodes).encode("utf8")
        path.write_bytes(gzip.compress(text) if name.endswith(".gz") else text)
        return path

    def policy(self, name, results, **kwargs):
        """One file per policy, one episode per result."""
        return self.write(f"{name}.json", [episode(i, solved(ok), **kwargs) for i, ok in enumerate(results)])

    def names(self, summary):
        return [p["policy"] for p in summary["policies"]]

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["policydiff", "rank", *map(str, args)]):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    code = cli_main()
                except SystemExit as exc:
                    code = exc.code
        return code, out.getvalue(), err.getvalue()


class Statistics(unittest.TestCase):
    def test_success_results_use_the_exact_sign_test(self):
        self.assertAlmostEqual(p_ahead([1.0] * 5), 1 / 32)
        self.assertAlmostEqual(p_ahead([1.0, 1.0, 1.0, -1.0]), 5 / 16)
        # Scenes where both did the same say nothing about which is better.
        self.assertAlmostEqual(p_ahead([1.0] * 5 + [0.0] * 40), 1 / 32)
        self.assertEqual(p_ahead([0.0, 0.0]), 1.0)

    def test_sampled_flips_match_the_exact_answer(self):
        # All positive, so only the all-flipped signs reach zero: 1 in 2**6.
        self.assertAlmostEqual(p_ahead([1, 2, 3, 4, 5, 6]), 1 / 64, delta=0.005)
        # More than one byte of signs, symmetric around zero.
        self.assertAlmostEqual(p_ahead([k / 7 for k in range(-10, 11)]), 0.5, delta=0.03)

    def test_ranges(self):
        low, high = wilson(1.0, 10)
        self.assertAlmostEqual(low, 0.722, places=3)
        self.assertEqual(high, 1.0)
        # t quantile for 9 degrees of freedom is 2.262.
        low, high = mean_range([float(i) for i in range(10)])
        self.assertAlmostEqual((high - low) / 2, 2.262 * 3.02765 / 10**0.5, places=2)
        self.assertIsNone(mean_range([1.0, 2.0]))

    def test_best_policy_is_rarely_ruled_out(self):
        rng = random.Random(3)
        rivals, scenes, dropped = 9, 30, 0
        for _ in range(300):
            # Everyone is equally good, the hardest case for keeping any one of them.
            table = [[rng.random() < 0.5 for _ in range(scenes)] for _ in range(rivals + 1)]
            leader = max(table, key=sum)
            p = p_ahead([a - b for a, b in zip(leader, table[0])])
            dropped += leader is not table[0] and p <= 0.05 / rivals
        self.assertLess(dropped / 300, 0.05)


class Ranking(Case):
    def test_ranks_and_draws_the_line(self):
        self.policy("good", [True] * 18 + [False] * 2)
        self.policy("close", [True] * 16 + [False] * 4)
        self.policy("bad", [True] * 2 + [False] * 18)
        summary = rank([self.root])
        self.assertEqual(self.names(summary), ["good", "close", "bad"])
        self.assertEqual([p["could_be_best"] for p in summary["policies"]], [True, True, False])
        self.assertEqual(summary["metric"], "success")
        self.assertAlmostEqual(summary["policies"][0]["value"], 0.9)
        text = terminal(summary)
        self.assertLess(text.index("close"), text.index("clearly worse than good"))
        self.assertIn("Any of the top 2 could still be the best", text)

    def test_few_scenes_rule_nobody_out(self):
        self.policy("a", [True, True, True])
        self.policy("b", [False, False, False])
        summary = rank([self.root])
        self.assertTrue(all(p["could_be_best"] for p in summary["policies"]))
        self.assertIn("3 scenes can't separate them", terminal(summary))

    def test_survivors_stay_above_the_line_whatever_their_score(self):
        self.policy("leader", [True] * 20 + [False] * 10)
        # Fails 7 of the leader's scenes and gains nothing: a clear loss, scoring 13.
        self.policy("steady", [True] * 13 + [False] * 17)
        # Scores 12, but wins 10 scenes the leader fails, so luck could explain the gap.
        self.policy("different", [True] * 2 + [False] * 18 + [True] * 10)
        summary = rank([self.root])
        self.assertEqual(self.names(summary), ["leader", "different", "steady"])
        self.assertEqual([p["could_be_best"] for p in summary["policies"]], [True, True, False])

    def test_ties_for_first_are_named(self):
        for name in "abc":
            self.policy(name, [name != "c"] * 3)
        text = terminal(rank([self.root]))
        self.assertIn("2 policies tie for the top score", text)
        self.assertNotIn("luck", text)

    def test_reward_when_outcomes_say_nothing(self):
        for name, base in (("low", 10), ("high", 50)):
            self.write(f"{name}.json", [episode(i, run(name, "Time limit", base + i)) for i in range(8)])
        summary = rank([self.root])
        self.assertEqual(summary["metric"], "reward")
        self.assertEqual(self.names(summary), ["high", "low"])
        self.assertAlmostEqual(summary["policies"][0]["value"], 53.5)
        judged = rank([self.root], success_score=55)
        self.assertEqual(judged["metric"], "success")
        self.assertAlmostEqual(judged["policies"][0]["value"], 3 / 8)

    def test_nothing_to_rank_by(self):
        for name in "ab":
            self.write(f"{name}.json", [episode(0, run(name))])
        with self.assertRaisesRegex(ValueError, "nothing to rank by"):
            rank([self.root])
        with self.assertRaisesRegex(ValueError, "--metric reward"):
            rank([self.root], metric="success")

    def test_only_shared_scenes_count(self):
        self.policy("full", [False] * 10 + [True] * 10)
        self.policy("other", [False] * 10 + [True] * 10)
        self.policy("partial", [True] * 5)
        summary = rank([self.root])
        # full's wins on scenes that partial never ran don't count against partial.
        self.assertEqual(len(summary["scenes"]), 5)
        self.assertEqual(self.names(summary)[0], "partial")
        self.assertIn("Only 5 of 20 scenes", summary["notes"][0])
        complete = rank([self.root], min_scenes=20)
        self.assertEqual(self.names(complete), ["full", "other"])
        self.assertEqual(len(complete["scenes"]), 20)

    def test_no_shared_scenes(self):
        self.write("a.json", [episode(0, solved(True))])
        self.write("b.json", [episode(1, solved(True))])
        with self.assertRaisesRegex(ValueError, "No scene"):
            rank([self.root])

    def test_unknown_outcomes_are_reported(self):
        self.policy("a", [True] * 4)
        self.write("b.json", [episode(i, solved(True)) for i in range(3)] + [episode(3, run("Policy", "Terminated"))])
        summary = rank([self.root])
        self.assertEqual(len(summary["scenes"]), 3)
        self.assertIn("1 of 8 runs have no clear success or failure", summary["notes"][0])

    def test_repeats_are_averaged(self):
        self.write("a/try-1.json", [episode(0, solved(True)), episode(1, solved(True))])
        self.write("a/try-2.json", [episode(0, solved(False)), episode(1, solved(True))])
        self.policy("b", [False, False])
        summary = rank([self.root])
        self.assertEqual(summary["policies"][0]["results"], [0.5, 1.0])
        self.assertIn("averages", summary["notes"][0])

    def test_task_filter_and_groups(self):
        for name, pick, stack in (("a", True, False), ("b", False, True)):
            self.write(f"{name}/pick.json", [episode(i, solved(pick)) for i in range(4)])
            self.write(f"{name}/stack.json", [episode(i, solved(stack), task="Stack cups") for i in range(5)])
        summary = rank([self.root])
        self.assertEqual(self.names(summary), ["b", "a"])
        self.assertEqual(summary["policies"][0]["groups"], {"Pick": 0.0, "Stack": 1.0})
        self.assertIn("Stack", terminal(summary).splitlines()[2])
        self.assertEqual(self.names(rank([self.root], task="pick")), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "'pour'"):
            rank([self.root], task="pour")


class Policies(Case):
    def test_folder_file_and_gzip_names(self):
        self.write("folder/deep/one.json", [episode(0, solved(True))])
        self.write("plain.json", [episode(0, solved(True))])
        self.write("zipped.json.gz", [episode(0, solved(True))])
        self.assertEqual(self.names(rank([self.root])), ["folder", "plain", "zipped"])

    def test_separate_paths_with_the_same_file_name(self):
        a = self.write("a/eval.json", [episode(0, solved(True))])
        b = self.write("b/eval.json", [episode(0, solved(False))])
        self.assertEqual(self.names(rank([a, b])), [str(a), str(b)])

    def test_the_same_path_twice_is_one_policy(self):
        a = self.policy("a", [True])
        with self.assertRaisesRegex(ValueError, "Found 1 policies to rank"):
            rank([a, a])

    def test_other_json_and_empty_folders(self):
        self.write("a/eval.json", [episode(0, solved(True))])
        self.write("a/config.json", {"lr": 1e-4})
        self.policy("b", [True])
        (self.root / "crashed").mkdir()
        summary = rank([self.root])
        self.assertEqual(self.names(summary), ["a", "b"])
        self.assertIn("crashed has no recordings", summary["notes"][0])

    def test_broken_recording_names_the_file(self):
        self.policy("a", [True])
        self.write("b.json", [{"task": "t", "seed": 0, "dt": 0.05, "signals": [["x"], ["dx"]], "runs": []}])
        with self.assertRaisesRegex(ValueError, "b.json"):
            rank([self.root])

    def test_paired_files_are_split_by_run_name(self):
        # A baseline that appears in every pair counts as one policy.
        for rival in ("v1", "v2"):
            self.write(
                f"base-vs-{rival}.json",
                [episode(i, solved(i < 2, "base"), solved(i < 4, rival)) for i in range(6)],
            )
        summary = rank([self.root])
        self.assertEqual(summary["by"], "name")
        self.assertEqual(self.names(summary), ["v1", "v2", "base"])
        with self.assertRaisesRegex(ValueError, "--by name"):
            rank([self.root], by="folder")

    def test_folder_mixing_run_names_asks(self):
        self.write("suite-1/a.json", [episode(0, solved(True, "a"))])
        self.write("suite-1/b.json", [episode(0, solved(False, "b"))])
        with self.assertRaisesRegex(ValueError, "suite-1 holds runs with 2 names"):
            rank([self.root])
        self.assertEqual(self.names(rank([self.root], by="name")), ["a", "b"])

    def test_bundled_demo(self):
        summary = rank([ROOT / "policydiff" / "episodes.json"])
        self.assertEqual(self.names(summary), ["TD3", "SAC"])


class NextStep(Case):
    def test_suggested_files_open_as_a_pair(self):
        for name, wins in (("a", {0, 1, 2}), ("b", {0, 1})):
            for seed in range(3):
                self.write(f"{name}/seed-{seed}.json", [episode(seed, solved(seed in wins, name))])
        files = rank([self.root])["compare"]
        self.assertEqual([Path(f).name for f in files], ["seed-2.json", "seed-2.json"])
        self.assertEqual([r["name"] for r in paired(files)[0]["runs"]], ["a", "b"])

    def test_nothing_suggested_when_files_cannot_pair(self):
        self.policy("a", [True, True])
        self.policy("b", [True, False, True])
        self.assertIsNone(rank([self.root])["compare"])

    def test_paired_file_is_suggested_alone(self):
        path = self.write("pair.json", [episode(0, solved(True, "a"), solved(False, "b"))])
        self.assertEqual(rank([path])["compare"], [str(path)])


class CommandLine(Case):
    def test_output_json_and_csv(self):
        self.policy("a", [True, True])
        self.policy("b", [True, False])
        code, out, err = self.cli(self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("2 policies on the same 2 scenes, ranked by success rate", out)
        self.assertIn("policydiff compare", out)
        code, out, _ = self.cli(self.root, "--json", "--csv", self.root.parent / "out.csv")
        self.assertEqual(json.loads(out)["policies"][1]["results"], [1.0, 0.0])
        with open(self.root.parent / "out.csv", encoding="utf8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["success"], "1.0")

    def test_errors_exit_2(self):
        self.policy("a", [True])
        code, _, err = self.cli(self.root)
        self.assertEqual(code, 2)
        self.assertIn("needs at least 2", err)
        self.assertEqual(self.cli(self.root / "missing")[0], 2)
        self.assertEqual(self.cli(self.root, "--metric", "reward", "--success-score", "1")[0], 2)


if __name__ == "__main__":
    unittest.main()
