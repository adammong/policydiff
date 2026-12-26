import contextlib
import csv
import gzip
import http.client
import io
import json
import math
import random
import re
import tempfile
import threading
import unittest
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from policydiff.artifacts import paired
from policydiff.cli import main as cli_main
from policydiff.rank import mean_range, p_ahead, parse_column, rank, scenes_needed, terminal, wilson
from policydiff.rank_view import Board, _handler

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
    def test_reading_in_parallel_gives_the_same_ranking(self):
        for name, wins in (("a", 30), ("b", 12)):
            for seed in range(40):
                self.write(f"{name}/{seed}.json", [episode(seed, solved(seed < wins))])
        self.assertEqual(rank([self.root], jobs=4, detail=True), rank([self.root], detail=True))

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
        self.write("b.json", [episode(i, solved(True)) for i in range(3)] + [episode(3, run("Policy", "Stopped"))])
        summary = rank([self.root])
        self.assertEqual(len(summary["scenes"]), 3)
        self.assertIn("1 of 8 runs don't say whether they succeeded and are left out", summary["notes"][0])
        self.assertIn("'Stopped'", summary["notes"][0])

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


class Trust(Case):
    """Cases where a clean-looking ranking would hide something."""

    def crashes(self):
        # Every policy fails scenes 6 to 9, but b crashes there and says nothing useful.
        self.policy("a", [True] * 6 + [False] * 4)
        self.write("b.json", [
            episode(i, solved(True) if i < 6 else run("Policy", "Crashed: out of memory")) for i in range(10)
        ])
        self.policy("c", [True] * 5 + [False] * 5)

    def test_time_limits_are_failures_when_other_runs_are_marked_successes(self):
        # Leaving them out would keep only the scenes both solved, and tie the two at 100%.
        for name, wins in (("a", 9), ("b", 3)):
            outcome = lambda i: "Success at step 2" if i < wins else "Time limit"
            self.write(f"{name}.json", [episode(i, run(name, outcome(i))) for i in range(10)])
        summary = rank([self.root])
        self.assertEqual([p["value"] for p in summary["policies"]], [0.9, 0.3])
        self.assertIn("8 runs ended with 'Time limit' and count as failures", summary["notes"][0])

    def test_an_outcome_that_says_nothing_stays_unknown(self):
        for name in ("a", "b"):
            self.write(f"{name}.json", [episode(0, solved(True)), episode(1, solved(False)), episode(2, run("Policy"))])
        self.assertEqual([p["value"] for p in rank([self.root])["policies"]], [0.5, 0.5])

    def test_hidden_failures_are_called_out(self):
        self.crashes()
        summary = rank([self.root])
        self.assertEqual(summary["policies"][0]["value"], 1.0)
        self.assertIn("'Crashed: out of memory'", summary["notes"][0])
        self.assertIn("this hides its failures", summary["notes"][1])
        self.assertIn("b lacks 4", summary["notes"][1])
        by_name = {p["policy"]: p for p in summary["policies"]}
        self.assertEqual((by_name["b"]["missing"], by_name["b"]["unclear"]), (4, 4))

    def test_missing_results_can_count_as_failures(self):
        self.crashes()
        summary = rank([self.root], missing="fail")
        self.assertEqual(len(summary["scenes"]), 10)
        self.assertEqual({p["policy"]: p["value"] for p in summary["policies"]}, {"a": 0.6, "b": 0.6, "c": 0.5})
        self.write("d.json", [episode(0, solved(True))])
        summary = rank([self.root], missing="fail")
        self.assertEqual(summary["policies"][-1]["value"], 0.1)
        self.assertTrue(any("d did not run 9 of 10 scenes" in note for note in summary["notes"]))
        with self.assertRaisesRegex(ValueError, "--missing fail"):
            rank([self.root], missing="fail", metric="reward")

    def test_strict_fails_when_something_needs_a_note(self):
        self.crashes()
        self.assertEqual(self.cli(self.root)[0], 0)
        code, out, err = self.cli(self.root, "--strict", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(len(json.loads(out)["notes"]), 2)
        self.assertIn("note: ", err)

    def test_success_outcome_replaces_the_usual_wording(self):
        for name, falls in (("steady", 0), ("fast", 3)):
            self.write(f"{name}.json", [
                episode(i, run("Policy", "Terminated" if i < falls else "Time limit", 100.0)) for i in range(8)
            ])
        loose = rank([self.root], success_score=50)
        self.assertEqual([p["value"] for p in loose["policies"]], [1.0, 1.0])
        self.assertIn("3 runs count as successful although the simulator ended them early", loose["notes"][0])
        strict = rank([self.root], success_score=50, success_outcomes=["time limit"])
        self.assertEqual([(p["policy"], p["value"]) for p in strict["policies"]], [("steady", 1.0), ("fast", 0.625)])
        self.assertEqual(strict["notes"], [])
        self.write("steady.json", [episode(i, run("Policy", "Success at step 9", 100.0)) for i in range(8)])
        noted = rank([self.root], success_outcomes=["Time limit"])
        self.assertIn("8 runs count as failures although their outcome reads like a success", noted["notes"][0])
        self.assertEqual(rank([self.root], success_score=500, success_outcomes=["Time limit"])["policies"][0]["value"], 0)

    def test_a_low_scorer_above_the_line_is_explained(self):
        # d never beats the leader. s scores less, but wins scenes that the leader loses.
        self.policy("l", [True] * 22 + [False] * 8)
        self.policy("d", [True] * 13 + [False] * 17)
        self.policy("s", [True] * 4 + [False] * 18 + [True] * 8)
        summary = rank([self.root])
        self.assertEqual([(p["policy"], p["could_be_best"]) for p in summary["policies"]], [("l", True), ("s", True), ("d", False)])
        self.assertTrue(any("s scores lower than d but stays above the line" in n for n in summary["notes"]))

    def test_an_extra_policy_does_not_move_a_p_value(self):
        rng = random.Random(3)
        for name in "ab":
            self.write(f"{name}.json", [episode(i, run("P", score=rng.gauss(name == "a", 1))) for i in range(20)])
        before = rank([self.root])["policies"][1]["p_value"]
        self.write("c.json", [episode(i, run("P", score=-5.0 - i)) for i in range(20)])
        self.assertEqual(rank([self.root])["policies"][1]["p_value"], before)

    def test_halves_round_up(self):
        self.policy("a", [True] * 17 + [False] * 23)
        self.policy("b", [False] * 40)
        self.assertIn(" 43% ", terminal(rank([self.root])))


class TieBreakers(Case):
    def motion(self, name, seed, x=lambda k: (0.0, 0.0), n=40, **kwargs):
        frames = [[0.0, float(k), *x(k), None] for k in range(n)]
        data = {"name": name, "source": "Simulation", "outcome": "Success at step 30", "score": 0.0,
                "has_rewards": False, "frames": frames, **kwargs}
        self.write(f"{name}/{seed}.json", [
            {"format": 1, "task": "Pick", "seed": seed, "dt": 0.1, "signals": [["x"], ["arm", "wrist"]], "runs": [data]}
        ])

    def columns(self, **kwargs):
        summary = rank([self.root], **kwargs)
        return summary, {c["key"]: c for c in summary["columns"]}, {p["policy"]: p["columns"] for p in summary["policies"]}

    def test_every_action_channel_counts(self):
        # The arm swings far and slowly, the wrist trembles a little. Neither may drown the other.
        for seed in range(8):
            for name, swing, shake in (("base", 1, 1), ("swings", 4, 1), ("trembles", 1, 4)):
                self.motion(name, seed, lambda k: (10 * math.sin(swing * k / 10), 0.01 * shake * (-1) ** k))
        _, columns, values = self.columns()
        self.assertEqual(values["base"]["jerk"], 1.0)
        self.assertGreater(values["swings"]["jerk"], 2)
        self.assertGreater(values["trembles"]["jerk"], 2)
        self.assertEqual(columns["jerk"]["best"], "base")

    def test_a_motionless_leader_keeps_the_action_columns(self):
        for seed in range(8):
            self.motion("still", seed, lambda k: (1.0, 1.0))
            self.motion("shaky", seed, lambda k: ((-1.0) ** k, 0.0), outcome="No success")
        _, columns, values = self.columns()
        self.assertIn("the average policy", columns["jerk"]["note"])
        self.assertEqual((values["still"]["jerk"], values["shaky"]["jerk"]), (0, 2))

    def test_time_uses_scenes_that_every_contender_solved(self):
        for seed in range(4):
            self.motion("steady", seed, outcome="Success at step 30")
            self.motion("easy-only", seed, outcome="Success at step 10" if seed < 2 else "No success")
        _, columns, values = self.columns()
        self.assertEqual({k: round(v["time"], 6) for k, v in values.items()}, {"steady": 3.0, "easy-only": 1.0})
        self.assertIn("the 2 scenes", columns["time"]["note"])

    def test_best_needs_more_than_luck(self):
        rng = random.Random(1)
        for i in range(12):
            for name, reward in (("a", 10 + rng.gauss(0, 1)), ("b", 10 + rng.gauss(0, 1))):
                self.write(f"{name}/{i}.json", [episode(i, run(name, "Success", reward))])
        _, columns, _ = self.columns()
        self.assertIsNone(columns["reward"]["best"])
        for i in range(12):
            self.write(f"a/{i}.json", [episode(i, run("a", "Success", 20.0 + i))])
        self.assertEqual(self.columns()[1]["reward"]["best"], "a")

    def test_custom_columns(self):
        self.motion("a", 0, lambda k: (float(k), 0.0))
        self.motion("b", 0, lambda k: (1.0, 0.0))
        summary, _, values = self.columns(columns=["Swing=travel:arm", "max:arm"])
        self.assertEqual(values["a"]["custom:Swing"], 39)
        self.assertEqual(values["b"]["custom:max:arm"], 1)
        self.assertIn("swing", terminal(summary))
        self.assertEqual(parse_column("min:q=1"), ("min:q=1", "min", "q=1"))
        with self.assertRaisesRegex(ValueError, "No recording has a signal named 'leg'"):
            rank([self.root], columns=["min:leg"])
        with self.assertRaisesRegex(ValueError, "--column expects"):
            rank([self.root], columns=["median:arm"])

    def test_scenes_needed(self):
        self.assertIsNone(scenes_needed([0.0] * 9, 0.05))
        # A gap of half a standard deviation at 5% and 80% power needs about 25 scenes.
        self.assertAlmostEqual(scenes_needed([1.5, -0.5] * 3, 0.05), 30, delta=3)


class Page(Case):
    def board(self, **kwargs):
        summary = rank([self.root], detail=True, **kwargs)
        return Board(summary, summary.pop("runs")), summary

    def data(self, page):
        return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)[1])

    def test_serves_the_page_runs_and_pairs(self):
        self.policy("a", [True, True], task="</script><b>")
        self.policy("b", [True, False], task="</script><b>")
        board, _ = self.board()
        kind, page = board.respond("/")
        self.assertEqual(kind, "text/html")
        self.assertNotIn("</script><b>", page)
        data = self.data(page)
        self.assertEqual(data["scenes"][0]["task"], "</script><b>")
        lost = data["grid"]["b"][1]
        self.assertIs(data["runs"][lost]["success"], False)
        self.assertEqual(json.loads(board.respond(f"/run/{lost}")[1])["frames"][1][1], 1.0)
        self.assertIn('id="recordings"', board.respond(f"/pair/{data['grid']['a'][1]}/{lost}")[1])
        for path in ("/run/99", "/run/-1", "/pair/0/99", "/model/none", "/../etc/passwd"):
            self.assertIsNone(board.respond(path), path)

    def test_a_scene_never_run_has_no_run(self):
        self.policy("a", [True, True, False])
        self.policy("b", [True])
        board, _ = self.board(missing="fail")
        self.assertEqual(self.data(board.page())["grid"]["b"][1:], [None, None])
        self.assertGreater(board.save(self.root.parent / "page.html"), 0)

    def test_models_are_sent_once(self):
        with gzip.open(ROOT / "policydiff" / "arm.json.gz") as handle:
            demo = json.load(handle)
        demo = demo if isinstance(demo, dict) else demo[0]
        for name, side in zip("ab", demo["runs"]):
            self.write(f"{name}.json", [{**demo, "runs": [side]}])
        board, _ = self.board()
        first, second = (json.loads(board.respond(f"/run/{i}")[1]) for i in (0, 1))
        self.assertEqual(first["model"], second["model"])
        self.assertEqual(json.loads(board.respond(f"/model/{first['model']}")[1]), demo["model"])
        self.assertEqual(len(first["poses"]), len(first["frames"]))
        board.save(self.root.parent / "page.html")
        saved = self.data((self.root.parent / "page.html").read_text(encoding="utf8"))["saved"]
        self.assertEqual((len(saved["runs"]), len(saved["models"])), (2, 1))

    def test_only_local_pages_can_read_recordings(self):
        self.policy("a", [True])
        self.policy("b", [False])
        board, _ = self.board()
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(board))
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        for host, expected in (("localhost:9999", 200), ("127.0.0.1", 200), ("evil.example", 403)):
            link = http.client.HTTPConnection("127.0.0.1", server.server_port)
            link.request("GET", "/run/0", headers={"Host": host})
            self.assertEqual(link.getresponse().status, expected, host)
            link.close()

    def test_html_works_with_json(self):
        self.policy("a", [True])
        self.policy("b", [False])
        page = self.root.parent / "ranking.html"
        code, out, err = self.cli(self.root, "--json", "--html", page)
        self.assertEqual(code, 0)
        self.assertNotIn("runs", json.loads(out))
        self.assertIn("ranking.html", err)
        self.assertTrue(page.exists())
        self.assertEqual(self.cli(self.root, "--json", "--open")[0], 2)

    def test_a_saved_page_covers_several_tasks(self):
        for name, ok in (("a", True), ("b", False)):
            for task in ("one", "two", "three"):
                for seed in range(10):
                    self.write(f"{name}/{task}-{seed}.json", [episode(seed, solved(ok), task=task)])
        summary = rank([self.root], detail=True)
        board = Board(summary, summary.pop("runs"))
        kept = Counter(summary["scenes"][board.grid["a"].index(scene[0])]["task"] for scene in board._worth_saving())
        self.assertEqual(sorted(kept.values()), [2, 3, 3])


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
