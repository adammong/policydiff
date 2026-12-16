import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from policydiff import Run, episode, save_episodes
from policydiff.milestones import analyze, detect, motion_onsets, resolve_signal

DT = 0.1


def gripper(events, length, open_=90.0, closed=5.0):
    """Gripper trace that toggles at the given sample indices, starting open."""
    out, state, it = [], open_, iter(sorted(events))
    nxt = next(it, None)
    for i in range(length):
        if nxt is not None and i >= nxt:
            state = closed if state == open_ else open_
            nxt = next(it, None)
        out.append(state)
    return out


def make_run(name, grip, idle=0):
    r = Run(name, "Hardware")
    for i, g in enumerate(grip):
        reach = 0.0 if i < idle else min(1.0, (i - idle) * 0.05)
        r.log({"shoulder (rad)": reach, "gripper.pos": g}, {"shoulder cmd (rad)": reach, "gripper cmd": g})
    return r


class DetectTest(unittest.TestCase):
    def test_labels_and_hold_filters_chatter(self):
        grip = gripper([20, 60], 100)
        grip[40] = 90.0  # a single-sample flicker while closed is ignored (hold is 0.3 s = 3 samples)
        (events,) = detect([grip], DT, "gripper.pos")
        self.assertEqual([e["label"] for e in events], ["Close 1", "Open 1"])
        self.assertEqual([e["row"] for e in events], [20, 60])

    def test_non_gripper_signals_use_generic_labels(self):
        (events,) = detect([gripper([10, 30], 50)], DT, "valve")
        self.assertEqual([e["label"] for e in events], ["Fall 1", "Rise 1"])

    def test_flat_signal_has_no_events(self):
        self.assertEqual(detect([[1.0] * 20, [1.0] * 20], DT, "gripper"), [[], []])

    def test_motion_onset_skips_idle_start(self):
        ep = episode(make_run("A", [90.0] * 80, idle=5), make_run("B", [90.0] * 80, idle=25), dt=DT)
        a, b = motion_onsets(ep)
        self.assertEqual(b - a, 20)
        self.assertTrue(5 < a <= 15, a)


class AnalyzeTest(unittest.TestCase):
    def ep(self):
        a = make_run("A", gripper([30, 70], 120), idle=5)
        b = make_run("B", gripper([50, 80, 95, 105], 130), idle=25)
        return episode(a, b, dt=DT, seed=3, task="Pick")

    def test_pairs_segments_and_extras(self):
        res = analyze(self.ep())
        self.assertEqual((res["group"], res["signal"], res["matched"]), ("state", "gripper.pos", 2))
        segs = {s["segment"]: s for s in res["segments"]}
        on_a, on_b = motion_onsets(self.ep())
        self.assertAlmostEqual(segs["Motion start → Close 1"]["a_seconds"], (30 - on_a) * DT)
        self.assertAlmostEqual(segs["Motion start → Close 1"]["b_seconds"], (50 - on_b) * DT)
        self.assertAlmostEqual(segs["Close 1 → Open 1"]["delta_seconds"], (30 - 40) * DT)
        extra_b = [e["label"] for e in res["events"][1] if not e["matched"]]
        self.assertEqual(extra_b, ["Close 2", "Open 2"])

    def test_runs_starting_in_different_gripper_states_still_pair(self):
        a = make_run("A", gripper([30, 70], 120))  # starts open: close, open
        b = make_run("B", gripper([10, 50, 90], 120, open_=5.0, closed=90.0))  # starts closed: open, close, open
        res = analyze(episode(a, b, dt=DT))
        self.assertEqual(res["matched"], 2)
        self.assertEqual([(e["label"], e["matched"]) for e in res["events"][1]], [("Open 1", False), ("Close 1", True), ("Open 2", True)])
        self.assertEqual([s["segment"] for s in res["segments"]], ["Motion start → Close 1", "Close 1 → Open 1", "Open 1 → End"])

    def test_explicit_signal_and_errors(self):
        ep = self.ep()
        self.assertEqual(resolve_signal(ep, "action:gripper cmd")[:2], ("action", "gripper cmd"))
        with self.assertRaisesRegex(ValueError, "Unknown milestone signal"):
            resolve_signal(ep, "elbow")
        self.assertIsNone(analyze({"runs": [], "seed": 0, "dt": DT}))

    def test_cli_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.json"
            save_episodes(path, [self.ep()])
            out = subprocess.run(
                [sys.executable, "-m", "policydiff", "diff", str(path), "--milestones", "--json"],
                capture_output=True, text=True, check=True,
            ).stdout
            ep = json.loads(out)["episodes"][0]
            self.assertNotIn("actions", ep)
            self.assertEqual(ep["milestones"]["matched"], 2)
            text = subprocess.run(
                [sys.executable, "-m", "policydiff", "diff", str(path), "--milestone-signal", "state:gripper.pos"],
                capture_output=True, text=True, check=True,
            ).stdout
            self.assertIn("only in B: Close 2 at 9.5 s, Open 2 at 10.5 s", text)


if __name__ == "__main__":
    unittest.main()
