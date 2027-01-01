import contextlib
import importlib.util
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policydiff import Run, save
from policydiff.adapters import tracking as adapters_tracking
from policydiff.cli import main
from policydiff.simreal import JointMap, estimate_lag, lag, tracking

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None

# Two hinge joints with stiff position servos; the second one has a gripper-like name.
XML = """<mujoco><option timestep="0.005" integrator="implicitfast"/>
<default><joint damping="0.5" armature="0.01"/></default><worldbody><body>
<joint name="shoulder" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
<geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0"/>
<body pos="0.2 0 0"><joint name="gripper" type="hinge" axis="0 0 1" range="0 1"/>
<geom type="capsule" size="0.01" fromto="0 0 0 0.05 0 0"/></body></body></worldbody>
<actuator><position joint="shoulder" kp="20"/><position joint="gripper" kp="5"/></actuator>
</mujoco>"""


def invoke(argv):
    out, err = io.StringIO(), io.StringIO()
    with (
        patch("sys.argv", ["policydiff", *map(str, argv)]),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        try:
            status = main()
        except SystemExit as exc:
            status = exc.code
    return 0 if status is None else status, out.getvalue(), err.getvalue()


def wave(shift=0, n=80):
    return [math.sin(0.15 * (i - shift)) for i in range(n)]


def pair(path, shift=3):
    a, b = Run("Sim", "Simulation"), Run("Real", "Hardware")
    for x, y in zip(wave(), wave(shift)):
        a.log({"q": x}, {"u": x})
        b.log({"q": y}, {"u": x})
    save(path, a, b, dt=0.02, task="Reach")
    return a, b


class LagTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "pair.json"
        self.a, self.b = pair(self.path)
        self.ep = json.loads(self.path.read_text())[0]

    def tearDown(self):
        self.dir.cleanup()

    def test_estimate_lag(self):
        r = estimate_lag(wave(), wave(2), 0.1, 5)
        self.assertAlmostEqual(r["lag_seconds"], 0.2)
        self.assertAlmostEqual(r["aligned_rmse"], 0)
        with self.assertRaisesRegex(ValueError, "Need at least"):
            estimate_lag([0, 1], [0, 1], 0.1, 5)
        with self.assertRaisesRegex(ValueError, "max_shift"):
            estimate_lag(wave(), wave(), 0.1, -1)

    def test_a_shift_at_the_search_limit_is_not_a_lag(self):
        for limit in (3, 5):
            r = estimate_lag(wave(), wave(9), 0.1, limit)
            self.assertEqual((r["reliable"], r["reason"]), (False, "limit"))
        self.assertTrue(estimate_lag(wave(), wave(3), 0.1, 5)["reliable"])

    def test_a_shift_that_barely_helps_is_not_a_lag(self):
        # B is A one sample late, under noise far larger than the delay matters.
        r = estimate_lag(wave(), [v + 0.5 * (-1) ** i for i, v in enumerate(wave(1))], 0.1, 5)
        self.assertEqual((r["lag_seconds"], r["reliable"], r["reason"]), (0.1, False, "weak"))

    def test_flat_signals_have_no_lag(self):
        r = estimate_lag([1.0] * 40, [1.0] * 40, 0.1, 5)
        self.assertEqual((r["reliable"], r["reason"]), (False, "flat"))
        r = estimate_lag(wave(), wave(), 0.1, 5)
        self.assertEqual((r["lag_seconds"], r["reliable"], r["reason"]), (0, True, None))

    def test_diff_says_when_there_is_no_lag(self):
        pair(self.path, shift=30)
        status, out, _ = invoke(["diff", self.path, "--lag", "--max-shift", "5"])
        self.assertEqual(status, 0)
        self.assertIn("none", out)
        self.assertIn("best shift is at the search limit", out)
        status, out, _ = invoke(["diff", self.path, "--lag", "--max-shift", "5", "--json"])
        row = json.loads(out)["episodes"][0]["lag"][0]
        self.assertEqual((row["reliable"], row["reason"]), (False, "limit"))

    def test_import_suggests_no_trim_from_an_unreliable_lag(self):
        from policydiff.importer import _estimate_lag_between_runs

        def episode(**columns):
            a = [[0.0, *(c[0][i] for c in columns.values()), 0.0] for i in range(80)]
            b = [[0.0, *(c[1][i] for c in columns.values()), 0.0] for i in range(80)]
            return {"signals": [list(columns), ["u"]], "dt": 0.1, "runs": [{"frames": a}, {"frames": b}]}

        def estimate(**columns):
            ep = episode(**columns)
            return _estimate_lag_between_runs(ep, ep, run_b=ep["runs"][1])

        # "far" is best aligned at the search limit, so it is no evidence of a lag.
        far = ([0.03 * i for i in range(80)], [0.03 * (i - 60) for i in range(80)])
        near = (wave(), wave(3))
        self.assertIsNone(estimate(far=far))
        self.assertIsNone(estimate(far=far, near=near))  # one signal of two is not most of them
        got = estimate(far=far, near=near, also=near)
        self.assertEqual((got["signal"], got["shift_samples"], got["agreeing"]), ("near", 3, 2))

    def test_saved_runs_match_in_memory_runs(self):
        live = tracking(self.a, self.b, "q", 0.02, 5)
        a, b = self.ep["runs"]
        saved = adapters_tracking(a, b, "q", 0.02, 5, signals=self.ep["signals"])
        self.assertEqual(live, saved)
        self.assertAlmostEqual(saved["lag_seconds"], 0.06)

    def test_saved_runs_without_signals_explain_fix(self):
        a, b = self.ep["runs"]
        with self.assertRaisesRegex(ValueError, "signals=episode\\['signals'\\]"):
            tracking(a, b, "q", 0.02)

    def test_action_and_unknown_signals(self):
        self.assertEqual(tracking(self.a, self.b, "action:u", 0.02, 5)["lag_seconds"], 0)
        with self.assertRaisesRegex(ValueError, "Available: q, u"):
            tracking(self.a, self.b, "missing", 0.02)

    def test_episode_lag_covers_state_signals(self):
        rows = lag(self.ep, max_shift=5)
        self.assertEqual([r["signal"] for r in rows], ["q"])

    def test_diff_lag_cli(self):
        status, out, err = invoke(["diff", self.path, "--lag", "--max-shift", 5])
        self.assertEqual(status, 0, err)
        self.assertIn("lag (B behind A)", out)
        self.assertIn("0.060", out)
        status, out, err = invoke(["diff", self.path, "--lag-signal", "q", "--json"])
        self.assertEqual(status, 0, err)
        row = json.loads(out)["episodes"][0]["lag"][0]
        self.assertAlmostEqual(row["lag_seconds"], 0.06)
        status, _, err = invoke(["diff", self.path, "--lag", "--max-shift", 50])
        self.assertEqual(status, 2)
        self.assertIn("Reduce max_shift", err)


class JointMapTests(unittest.TestCase):
    def test_lerobot_round_trip_and_gripper_range(self):
        m = JointMap(["Shoulder", "Gripper"], [(-1.0, 1.0), (0.0, 2.0)], "lerobot", ["Shoulder"])
        self.assertEqual(m.to_model([50, 25]), [-0.5, 0.5])
        self.assertEqual(m.from_model([-0.5, 0.5]), [50, 25])

    def test_degrees(self):
        m = JointMap(["a"], [(-3, 3)], "deg")
        self.assertAlmostEqual(m.to_model([180])[0], math.pi)

    def test_rejects_bad_options(self):
        with self.assertRaisesRegex(ValueError, "units"):
            JointMap(["a"], [(0, 1)], "turns")
        with self.assertRaisesRegex(ValueError, "unknown joint"):
            JointMap(["a"], [(0, 1)], "rad", ["b"])
        with self.assertRaisesRegex(ValueError, "finite range"):
            JointMap(["a"], [(math.nan, math.nan)], "lerobot")


@unittest.skipUnless(HAS_MUJOCO, "mujoco not installed")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        base = Path(self.dir.name)
        self.model = base / "arm.xml"
        self.model.write_text(XML)
        # A "hardware" log in lerobot units at 30 Hz: commands step, the real arm trails.
        run = Run("Real", "Hardware")
        commands = [(0.0 if i < 10 else 40.0, 20.0 if i < 20 else 80.0) for i in range(60)]
        state = commands[0]
        for i, cmd in enumerate(commands):
            run.log({"Shoulder": state[0], "Gripper": state[1]},
                    {"Shoulder cmd": cmd[0], "Gripper cmd": cmd[1]})
            late = commands[max(0, i - 3)]
            state = (state[0] + 0.5 * (late[0] - state[0]), state[1] + 0.5 * (late[1] - state[1]))
        other = Run("Unused", "Hardware")
        for f in run.frames:
            other.log({"Shoulder": f[1], "Gripper": f[2]}, {"Shoulder cmd": f[3], "Gripper cmd": f[4]})
        self.real = base / "real.json"
        save(self.real, run, other, dt=1 / 30, task="Arm")
        self.out = base / "replay.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_replay_pairs_sim_with_real(self):
        status, out, err = invoke([
            "replay", self.real, "--model", self.model, "-o", self.out,
            "--units", "lerobot", "--max-shift", 10,
        ])
        self.assertEqual(status, 0, err)
        self.assertIn("lag (B behind A)", out)
        ep = json.loads(self.out.read_text())[0]
        sim, real = ep["runs"]
        self.assertEqual(ep["signals"], [["Shoulder", "Gripper"], ["Shoulder cmd", "Gripper cmd"]])
        self.assertEqual((sim["source"], real["source"]), ("Simulation", "Hardware"))
        # Same commands on both sides, same start state, sim reaches the command.
        self.assertEqual([f[3:5] for f in sim["frames"]], [f[3:5] for f in real["frames"]])
        self.assertAlmostEqual(sim["frames"][0][1], real["frames"][0][1], places=6)
        self.assertAlmostEqual(sim["frames"][-1][1], 40.0, delta=2.0)
        self.assertAlmostEqual(sim["frames"][-1][2], 80.0, delta=2.0)
        # The simulated servo is stiffer than the slow "real" one, so real lags behind.
        rows = lag(ep, "Shoulder", max_shift=10)
        self.assertGreater(rows[0]["lag_seconds"], 0)

    def test_replay_images(self):
        import mujoco

        try:
            mujoco.Renderer(mujoco.MjModel.from_xml_path(str(self.model)), 48, 64).close()
        except Exception as exc:  # Headless machines without an OpenGL backend.
            self.skipTest(f"No MuJoCo renderer: {exc}")
        status, _, err = invoke([
            "replay", self.real, "--model", self.model, "-o", self.out, "--units", "lerobot",
            "--images", "--view", "90,-30,1", "--image-size", "64x48",
        ])
        self.assertEqual(status, 0, err)
        sim = json.loads(self.out.read_text())[0]["runs"][0]
        self.assertTrue(sim["frames"][0][-1])

    def test_replay_errors(self):
        status, _, err = invoke(["replay", self.real, "--model", self.model, "-o", self.out,
                                 "--joints", "shoulder", "elbow"])
        self.assertEqual(status, 2)
        self.assertIn("No joint actuator for elbow", err)
        unstable = Path(self.dir.name) / "unstable.xml"
        unstable.write_text(XML.replace('kp="20"', 'kp="1e12"').replace(' integrator="implicitfast"', ""))
        cwd = os.getcwd()
        os.chdir(self.dir.name)  # MuJoCo writes MUJOCO_LOG.TXT to the working directory.
        try:
            status, _, err = invoke(["replay", self.real, "--model", unstable, "-o", self.out,
                                     "--units", "lerobot"])
        finally:
            os.chdir(cwd)
        self.assertEqual(status, 2)
        self.assertIn("unstable", err)
        status, _, err = invoke(["replay", self.real, "--model", self.model, "-o", self.out,
                                 "--view", "1,2"])
        self.assertEqual(status, 2)
        self.assertIn("require --images", err)


if __name__ == "__main__":
    unittest.main()
