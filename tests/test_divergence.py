import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from policydiff.cli import main
from policydiff.divergence import divergences
from policydiff.scan import first_divergence

ROOT = Path(__file__).resolve().parents[1]


def episode(states, actions=None, dt=0.1):
    """Build a pair from {name: (a_values, b_values)}; the runs may differ in length."""
    actions = actions or {}
    columns = [*states.values(), *actions.values()]
    runs = []
    for side, name in enumerate(("A", "B")):
        length = min(len(column[side]) for column in columns)
        frames = [[0.0, *(column[side][k] for column in columns), None] for k in range(length)]
        runs.append({"name": name, "source": "Test", "outcome": "Recorded", "score": 0.0, "frames": frames})
    return {"seed": 0, "task": "t", "dt": dt, "signals": [list(states), list(actions)], "runs": runs}


def step_at(k, height=1.0, length=20):
    return ([0.0] * length, [0.0] * k + [height] * (length - k))


class Divergences(unittest.TestCase):
    def test_lists_states_and_actions_earliest_first(self):
        ep = episode({"late": step_at(12), "same": ([0.0, 1.0] * 10,) * 2}, {"early": step_at(4)})
        found = divergences(ep)
        self.assertEqual([(d["signal"], d["kind"], d["step"]) for d in found],
                         [("early", "action", 4), ("late", "state", 12)])
        self.assertEqual(found[0]["seconds"], 0.4)

    def test_ties_keep_states_first_in_signal_order(self):
        ep = episode({"x": step_at(5), "y": step_at(5)}, {"u": step_at(5)})
        self.assertEqual([d["signal"] for d in divergences(ep)], ["x", "y", "u"])

    def test_gap_is_the_largest_in_the_first_sustained_stretch(self):
        # Range 10: the first stretch peaks at 3; the later, larger one is not it.
        b = [0, 0, 2, 3, 2, 0, 0, 10, 10, 10]
        (found,) = divergences(episode({"x": ([0.0] * 10, b)}))
        self.assertEqual((found["step"], found["gap"], found["relative"]), (2, 3, 0.3))

    def test_stretch_must_last(self):
        ep = episode({"x": ([0.0] * 10, [0, 0, 1, 0, 0, 0, 0, 1, 1, 1])})
        self.assertEqual(divergences(ep)[0]["step"], 7)
        self.assertEqual(divergences(ep, hold_seconds=0)[0]["step"], 2)
        self.assertEqual(divergences(ep, hold_seconds=0.4), [])

    def test_only_shared_samples_count(self):
        ep = episode({"x": ([0.0] * 20, [0.0] * 9 + [1.0])})
        self.assertEqual(divergences(ep), [])

    def test_rounding_noise_and_constants_are_not_listed(self):
        noise = ([1000.0] * 20, [1000.0] * 2 + [1000.0 + 1e-9] * 18)
        tiny = ([0.0] * 20, [0.0] * 2 + [1e-12] * 18)
        ep = episode({"noise": noise, "tiny": tiny, "constant": ([2.0] * 20,) * 2, "real": step_at(8)})
        self.assertEqual([d["signal"] for d in divergences(ep)], ["real"])

    def test_small_but_real_signals_are_listed(self):
        ep = episode({"mm": step_at(3, height=1e-3)})
        self.assertEqual(divergences(ep)[0]["gap"], 1e-3)

    def test_first_divergence_is_the_first_state_entry(self):
        ep = episode({"x": step_at(9), "y": step_at(6)}, {"u": step_at(1)})
        self.assertEqual(first_divergence(ep), {"signal": "y", "step": 6, "seconds": 0.6})
        self.assertIsNone(first_divergence(episode({"x": ([1.0] * 5,) * 2}, {"u": step_at(1)})))

    def test_bundled_hopper_demo_has_named_signals_with_units(self):
        ep = json.loads((ROOT / "policydiff" / "episodes.json").read_text(encoding="utf8"))[0]
        found = divergences(ep)
        self.assertEqual((found[0]["signal"], found[0]["unit"]), ("Knee", "rad"))
        self.assertIn("action", {d["kind"] for d in found})
        # scan has never looked for divergence in recordings without `signals`.
        self.assertIsNone(first_divergence(ep))


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, "argv", ["policydiff", *map(str, argv)]), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main()
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class DiffDivergence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "pair.json"
        ep = episode({"x": step_at(12)}, {"u": step_at(4)})
        ep["runs"][1]["frames"] = ep["runs"][1]["frames"][:18]
        self.path.write_text(json.dumps([ep]), encoding="utf8")

    def test_terminal_list(self):
        code, out, _ = cli("diff", self.path, "--divergence")
        self.assertEqual(code, 0)
        self.assertLess(out.index("action  u"), out.index("state   x"))
        self.assertIn("not necessarily the cause", out)
        self.assertIn("The runs differ in length", out)
        self.assertNotIn("RMSE", out)

    def test_json_and_options(self):
        code, out, _ = cli("diff", self.path, "--divergence", "--hold", "0.7", "--json")
        data = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(data["divergence_rule"], {"fraction": 0.1, "hold_seconds": 0.7})
        self.assertEqual([d["signal"] for d in data["episodes"][0]["divergence"]], ["u"])

    def test_options_are_checked(self):
        for extra in (["--hold", "1"], ["--divergence", "--fraction", "0"], ["--divergence", "--hold", "-1"]):
            code, _, err = cli("diff", self.path, *extra)
            self.assertEqual(code, 2, extra)
            self.assertRegex(err, "--hold|--fraction")


if __name__ == "__main__":
    unittest.main()
