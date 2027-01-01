import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import policydiff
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

    def test_grasp_on_a_wide_object_counts(self):
        # Holds a 58 mm object in an 80 mm gripper, then closes fully on nothing.
        grip = [0.08] * 20 + [0.058] * 30 + [0.08] * 20 + [0.0] * 20
        (events,) = detect([grip], DT, "Gripper opening (m)")
        self.assertEqual([(e["label"], e["row"]) for e in events], [("Close 1", 20), ("Open 1", 50), ("Close 2", 70)])
        # Other signals keep the midpoint rule.
        (events,) = detect([grip], DT, "valve")
        self.assertEqual([(e["label"], e["row"]) for e in events], [("Fall 1", 70)])

    def test_slow_close_keeps_midpoint_time(self):
        grip = [1.0] * 20 + [1 - i / 10 for i in range(1, 10)] + [0.0] * 30
        (events,) = detect([grip], DT, "gripper")
        self.assertEqual([(e["label"], e["row"]) for e in events], [("Close 1", 26)])

    def test_object_slipping_out_later_does_not_move_the_grasp(self):
        grip = [1.0] * 20 + [0.7] * 30 + [0.0] * 20
        (events,) = detect([grip], DT, "gripper")
        self.assertEqual([(e["label"], e["row"]) for e in events], [("Close 1", 20)])

    def test_flat_signal_has_no_events(self):
        self.assertEqual(detect([[1.0] * 20, [1.0] * 20], DT, "gripper"), [[], []])

    def test_half_up_rounding_filters_two_frame_chatter_at_dt_012(self):
        # 0.3 / 0.12 = 2.5 -> half-up rounds to 3 samples (0.36 s), matching JS Math.floor(x + 0.5).
        chatter = [90.0] * 10 + [5.0, 5.0] + [90.0] * 10
        (events,) = detect([chatter], 0.12, "gripper.pos")
        self.assertEqual(events, [])

        held = [90.0] * 10 + [5.0, 5.0, 5.0] + [90.0] * 10
        (events,) = detect([held], 0.12, "gripper.pos")
        self.assertEqual([(e["label"], e["row"]) for e in events], [("Close 1", 10), ("Open 1", 13)])

    def test_empty_series_are_guarded(self):
        self.assertEqual(detect([[], [0.0, 1.0]], 0.05), [[], []])
        self.assertEqual(detect([[0.0, 1.0], []], 0.05), [[], []])
        self.assertEqual(detect([[], []], 0.05), [[], []])
        self.assertEqual(detect([], 0.05), [])
        # When the non-empty series actually switches, the empty sibling still yields [].
        self.assertEqual(
            [len(evs) for evs in detect([[], [0.0] * 10 + [1.0] * 10], 0.05, "valve")],
            [0, 1],
        )

    def test_motion_onset_skips_idle_start(self):
        ep = episode(make_run("A", [90.0] * 80, idle=5), make_run("B", [90.0] * 80, idle=25), dt=DT)
        a, b = motion_onsets(ep)
        self.assertEqual(b - a, 20)
        self.assertTrue(5 < a <= 15, a)

    def test_motion_onset_matches_for_runs_that_start_alike(self):
        # Identical for 60 samples, then B moves far further than A.
        def run(name, crash):
            r = Run(name, "Hardware")
            for k in range(120):
                x = float(max(0, k - 10)) + (20.0 * max(0, k - 60) if crash else 0.0)
                r.log({"x": x}, {"cmd": x})
            return r

        ep = episode(run("A", False), run("B", True), dt=DT)
        on_a, on_b = motion_onsets(ep)
        self.assertEqual(on_a, on_b)
        self.assertTrue(10 < on_a < 60, on_a)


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

    def test_resolve_signal_preserves_colons_in_signal_names(self):
        a, b = Run("A", "Hardware"), Run("B", "Hardware")
        for run in (a, b):
            for i in range(10):
                val = 90.0 if i < 5 else 5.0
                run.log(
                    {"arm:shoulder": i * 0.1, "hand:grip": val},
                    {"hand:grip": val, "robot:left:finger": val},
                )
        ep = episode(a, b, dt=DT)
        self.assertEqual(resolve_signal(ep, "action:hand:grip")[:2], ("action", "hand:grip"))
        self.assertEqual(resolve_signal(ep, "state:hand:grip")[:2], ("state", "hand:grip"))
        self.assertEqual(resolve_signal(ep, "hand:grip")[:2], ("state", "hand:grip"))
        self.assertEqual(
            resolve_signal(ep, "action:robot:left:finger")[:2],
            ("action", "robot:left:finger"),
        )
        self.assertEqual(resolve_signal(ep, "robot:left:finger")[:2], ("action", "robot:left:finger"))
        with self.assertRaisesRegex(ValueError, "Unknown milestone signal"):
            resolve_signal(ep, "action:missing:grip")
        with self.assertRaisesRegex(ValueError, "Unknown milestone signal"):
            resolve_signal(ep, "state:robot:left:finger")

    def test_pre_motion_milestone_uses_start_bound_without_negative_durations(self):
        # Gripper command closes at row 23 in B while B's arm does not leave its starting pose
        # until row 30+ (previously yielded a negative Motion start -> Close 1 duration).
        def run_with_action_gripper(name, grip, arm_idle):
            r = Run(name, "Hardware")
            for i, g in enumerate(grip):
                reach = 0.0 if i < arm_idle else min(1.0, (i - arm_idle) * 0.05)
                r.log({"shoulder (rad)": reach}, {"shoulder cmd": reach, "gripper cmd": g})
            return r

        a = run_with_action_gripper("A", gripper([15, 45], 80), arm_idle=2)
        b = run_with_action_gripper("B", gripper([23, 55], 90), arm_idle=30)
        ep = episode(a, b, dt=DT, seed=1, task="PreMotion")
        on_a, on_b = motion_onsets(ep)
        self.assertGreater(on_b, 23, f"expected B's onset after Close 1, got {on_b}")
        res = analyze(ep)
        self.assertEqual(res["matched"], 2)
        self.assertEqual(
            [s["segment"] for s in res["segments"]],
            ["Start → Close 1", "Close 1 → Open 1", "Open 1 → End"],
        )
        for seg in res["segments"]:
            self.assertGreaterEqual(seg["a_seconds"], 0.0, seg)
            self.assertGreaterEqual(seg["b_seconds"], 0.0, seg)
        first = res["segments"][0]
        self.assertAlmostEqual(first["a_seconds"], 15 * DT)
        self.assertAlmostEqual(first["b_seconds"], 23 * DT)
        self.assertAlmostEqual(first["delta_seconds"], (23 - 15) * DT)

    def test_hopper_explicit_milestone_signal(self):
        hopper_path = Path(policydiff.__file__).parent / "episodes.json"
        hopper_eps = json.loads(hopper_path.read_text(encoding="utf8"))
        ep0 = hopper_eps[0]
        self.assertNotIn("signals", ep0)
        self.assertIsNone(analyze(ep0))

        res_state = analyze(ep0, "hip")
        self.assertIsNotNone(res_state)
        self.assertEqual((res_state["group"], res_state["signal"]), ("state", "hip"))
        for seg in res_state["segments"]:
            self.assertGreaterEqual(seg["a_seconds"], 0.0)
            self.assertGreaterEqual(seg["b_seconds"], 0.0)

        res_action = analyze(ep0, "action:hip")
        self.assertIsNotNone(res_action)
        self.assertEqual((res_action["group"], res_action["signal"]), ("action", "hip"))

        ep_seed7 = next(ep for ep in hopper_eps if ep["seed"] == 7)
        res_seed7 = analyze(ep_seed7, "hip")
        self.assertGreaterEqual(res_seed7["matched"], 1)

        with self.assertRaisesRegex(ValueError, "Unknown milestone signal"):
            analyze(ep0, "not_a_hopper_signal")

        env = dict(os.environ, PYTHONPATH=str(Path(policydiff.__file__).parent.parent))
        text = subprocess.run(
            [sys.executable, "-m", "policydiff", "diff", "--milestone-signal", "hip"],
            capture_output=True, text=True, check=True, env=env,
        ).stdout
        self.assertNotIn("no gripper-like signal", text)
        self.assertIn("milestones (state hip)", text)

        raw_json = subprocess.run(
            [sys.executable, "-m", "policydiff", "diff", "--milestone-signal", "hip", "--json"],
            capture_output=True, text=True, check=True, env=env,
        ).stdout
        parsed = json.loads(raw_json)["episodes"]
        self.assertTrue(all(e["milestones"] is not None for e in parsed))
        self.assertTrue(all(e["milestones"]["signal"] == "hip" for e in parsed))

    def test_cli_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.json"
            save_episodes(path, [self.ep()])
            env = dict(os.environ, PYTHONPATH=str(Path(policydiff.__file__).parent.parent))
            out = subprocess.run(
                [sys.executable, "-m", "policydiff", "diff", str(path), "--milestones", "--json"],
                capture_output=True, text=True, check=True, env=env,
            ).stdout
            ep = json.loads(out)["episodes"][0]
            self.assertNotIn("actions", ep)
            self.assertEqual(ep["milestones"]["matched"], 2)
            text = subprocess.run(
                [sys.executable, "-m", "policydiff", "diff", str(path), "--milestone-signal", "state:gripper.pos"],
                capture_output=True, text=True, check=True, env=env,
            ).stdout
            self.assertIn("only in B: Close 2 at 9.5 s, Open 2 at 10.5 s", text)


class JsParityTest(unittest.TestCase):
    @staticmethod
    def _extract_js(text, name):
        marker = f"function {name}("
        start = text.index(marker)
        i = text.index("{", start)
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[start : j + 1]
        raise AssertionError(f"unbalanced braces in {name}")

    def _run_app_js(self, episodes_payload):
        app = (Path(policydiff.__file__).parent / "app.js").read_text(encoding="utf8")
        fns = "\n".join(
            self._extract_js(app, name)
            for name in (
                "stateFeatures",
                "onsets",
                "detectEvents",
                "pairEvents",
                "milestoneInfo",
                "milestoneWarp",
                "renderMilestones",
            )
        )
        script = f"""
const GRIP = /grip|claw|finger/i;
const warps = new WeakMap();
let ep, runs, states, commands, signals, names, msSignal, warp = null, last = 1;
const canSync = () => true;
const escaped = s => String(s);
const tlIndex = (k, row) => {{
  if (!warp) return row;
  const i = warp[k].findIndex(r => r >= row);
  return i < 0 ? warp[k].length - 1 : i;
}};
const makeEl = () => ({{
  hidden: false,
  textContent: '',
  innerHTML: '',
  value: '',
  disabled: false,
  style: {{}},
  replaceChildren() {{}},
  querySelector() {{ return makeEl(); }},
}});
const els = Object.create(null);
const $ = id => (els[id] ||= makeEl());
global.Option = function(text, value) {{ this.text = text; this.value = value; }};
global.document = {{ createElement: () => makeEl() }};

{fns}

const cases = {json.dumps(episodes_payload)};
const results = cases.map(c => {{
  ep = c.ep;
  runs = ep.runs;
  names = runs.map(r => r.name);
  states = ep.signals[0].map((_, i) => i + 1);
  commands = ep.signals[1].map((_, i) => 1 + states.length + i);
  signals = ['Reward', ...ep.signals.flat()].map(s => [s, '']);
  msSignal = c.col;
  warp = null;
  const info = milestoneInfo();
  const w = milestoneWarp();
  warp = w;
  last = w ? w[0].length - 1 : Math.max(...runs.map(r => r.frames.length)) - 1;
  renderMilestones();
  return {{
    events: info.events,
    pairs: info.pairs,
    starts: info.starts,
    warp: w ? {{
      a: Array.from(w[0]),
      b: Array.from(w[1]),
      anchors: w.anchors,
      common: w.common,
    }} : null,
    tableHtml: els.msTable.innerHTML,
  }};
}});
console.log(JSON.stringify(results));
"""
        proc = subprocess.run(
            [shutil.which("node"), "-"],
            input=script,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for JS parity checks")
    def test_python_and_js_parity_on_rounding_and_pre_motion_warp(self):
        # Case 1: dt=0.12 with 2-frame chatter (0.24 s) -> 0 events in both Python and JS.
        ep_chatter = episode(
            make_run("A", [90.0] * 10 + [5.0, 5.0] + [90.0] * 10),
            make_run("B", [90.0] * 22),
            dt=0.12,
        )
        # Case 2: dt=0.12 with 3-frame hold (0.36 s) -> 2 events in both Python and JS.
        ep_held = episode(
            make_run("A", [90.0] * 10 + [5.0, 5.0, 5.0] + [90.0] * 10),
            make_run("B", [90.0] * 12 + [5.0, 5.0, 5.0] + [90.0] * 10),
            dt=0.12,
        )
        # Case 3: pooled length 11 (5 + 6 frames) where 0.05 * 10 = 0.5 and 0.95 * 10 = 9.5, dt=0.2 (0.3/0.2 = 1.5).
        ep_half_quantile = episode(
            make_run("A", [0.0, 100.0, 100.0, 100.0, 100.0]),
            make_run("B", [100.0, 100.0, 0.0, 0.0, 100.0, 100.0]),
            dt=0.2,
        )
        # Case 4: pre-motion milestone in run B (Close 1 at row 23, onset > 30).
        def action_grip_run(name, grip, arm_idle, slope=0.06):
            r = Run(name, "Hardware")
            for i, g in enumerate(grip):
                reach = 0.0 if i < arm_idle else min(1.0, (i - arm_idle) * slope)
                r.log({"shoulder (rad)": reach}, {"shoulder cmd": reach, "gripper cmd": g})
            return r

        ep_pre_motion = episode(
            action_grip_run("A", gripper([15, 45], 80), arm_idle=2),
            action_grip_run("B", gripper([23, 55], 90), arm_idle=30),
            dt=DT,
        )
        # Case 5: onset-coincident milestone where lead=0 and b.row === startRows[1].
        ep_coincident = episode(
            action_grip_run("A", gripper([15, 45], 80), arm_idle=80),  # constant state -> onset 0
            action_grip_run("B", gripper([24, 55], 90), arm_idle=23, slope=1.0),  # step at 24 -> onset 24 == Close 1
            dt=DT,
        )
        # Case 6: normal post-motion milestones.
        ep_normal = episode(
            make_run("A", gripper([30, 70], 100), idle=5),
            make_run("B", gripper([50, 90], 120), idle=25),
            dt=DT,
        )

        # Case 7: a grasp on a wide object, and a slow close.
        ep_partial = episode(
            make_run("A", [80.0] * 20 + [58.0] * 30 + [80.0] * 20 + [0.0] * 20),
            make_run("B", [80.0] * 20 + [80.0 - 8 * i for i in range(1, 10)] + [0.0] * 30),
            dt=DT,
        )

        cases = [
            ("chatter_012", ep_chatter),
            ("held_012", ep_held),
            ("half_quantile", ep_half_quantile),
            ("pre_motion", ep_pre_motion),
            ("coincident", ep_coincident),
            ("normal", ep_normal),
            ("partial", ep_partial),
        ]
        payload = [
            {"ep": ep, "col": resolve_signal(ep)[2]}
            for _, ep in cases
        ]
        js_results = self._run_app_js(payload)

        for (label, ep), js in zip(cases, js_results):
            py_res = analyze(ep)
            py_onsets = motion_onsets(ep)
            self.assertEqual(js["starts"], py_onsets, f"onset mismatch on {label}")

            _, sig_name, col = resolve_signal(ep)
            py_events = detect([[row[col] for row in r["frames"]] for r in ep["runs"]], ep["dt"], sig_name)
            for k in (0, 1):
                self.assertEqual(
                    [(e["label"], e["row"], e["high"]) for e in js["events"][k]],
                    [(e["label"], e["row"], e["high"]) for e in py_events[k]],
                    f"event mismatch on {label} run {k}",
                )
            self.assertEqual(len(js["pairs"]), py_res["matched"], f"matched count mismatch on {label}")

        # Verify pre-motion milestone warp does NOT drop Close 1 and aligns every anchor cleanly.
        js_pre = js_results[3]
        self.assertGreater(js_pre["starts"][1], 23)
        self.assertIsNotNone(js_pre["warp"])
        anchors = js_pre["warp"]["anchors"]
        self.assertEqual([a["label"] for a in anchors], ["Start", "Close 1", "Open 1"])
        self.assertEqual(anchors[0]["rows"], [0, 0])
        self.assertEqual(anchors[1]["rows"], [15, 23])
        self.assertEqual(anchors[2]["rows"], [45, 55])
        wa, wb = js_pre["warp"]["a"], js_pre["warp"]["b"]
        self.assertTrue(all(wa[i] <= wa[i + 1] for i in range(len(wa) - 1)))
        self.assertTrue(all(wb[i] <= wb[i + 1] for i in range(len(wb) - 1)))
        for anchor in anchors[1:]:
            idx = anchor["i"]
            self.assertEqual([wa[idx], wb[idx]], anchor["rows"])
        self.assertIn("Start → Close 1", js_pre["tableHtml"])
        first_row = js_pre["tableHtml"].split("Start → Close 1")[1].split("</tr>")[0]
        self.assertNotIn("-", first_row)

        # Verify onset-coincident milestone (b.row === startRows[1]) is also kept in milestoneWarp.
        js_coin = js_results[4]
        self.assertEqual(js_coin["starts"], [0, 24])
        self.assertEqual([a["label"] for a in js_coin["warp"]["anchors"]], ["Start", "Close 1", "Open 1"])
        self.assertEqual(js_coin["warp"]["anchors"][0]["rows"], [0, 24])
        self.assertEqual(js_coin["warp"]["anchors"][1]["rows"], [15, 24])
        idx_c1 = js_coin["warp"]["anchors"][1]["i"]
        self.assertEqual([js_coin["warp"]["a"][idx_c1], js_coin["warp"]["b"][idx_c1]], [15, 24])


if __name__ == "__main__":
    unittest.main()
