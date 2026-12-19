"""Unit tests for runner inference parity checks and ``policydiff parity`` CLI."""

from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import policydiff
from policydiff import CallableRunner, Run, check_runner_parity, save, save_run
from policydiff.cli import main as cli_main
from policydiff.parity import (
    format_parity_report,
    load_observations,
    load_runner,
    synthetic_observations,
)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.object(sys, "argv", ["policydiff", *argv]),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        try:
            code = cli_main()
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 2
    return int(code or 0), stdout.getvalue(), stderr.getvalue()


class _RecurrentCounterRunner:
    """Deterministic stateful runner whose output depends on accumulated history."""

    def __init__(self, *, step_gain: float = 0.5, broken_reset: bool = False, name: str = "Recurrent"):
        self.step_gain = step_gain
        self.broken_reset = broken_reset
        self.name = name
        self.hidden = 0.0
        self.resets: list[int | None] = []

    def reset(self, seed: int | None = None) -> None:
        self.resets.append(seed)
        if not self.broken_reset:
            self.hidden = 0.0 if seed is None else float(seed) * 0.1

    def predict(self, obs):
        if isinstance(obs, list) and obs and isinstance(obs[0], list):
            # Batched call does not carry recurrent state across rows.
            return [[float(row[0]) + self.hidden, float(row[1])] for row in obs]
        out = [float(obs[0]) + self.hidden, float(obs[1])]
        self.hidden += self.step_gain * float(obs[0])
        return out


class _StatelessBatchRunner:
    """Pure-Python runner supporting both single-step 1D and batched 2D lists."""

    def __init__(self, scale: float = 2.0, batch_bug: float = 0.0, name: str = "Stateless"):
        self.scale = scale
        self.batch_bug = batch_bug
        self.name = name

    def reset(self, seed: int | None = None) -> None:
        return None

    def predict(self, obs):
        if isinstance(obs, list) and obs and isinstance(obs[0], list):
            return [
                [self.scale * float(x) + (self.batch_bug if i > 0 else 0.0) for x in row]
                for i, row in enumerate(obs)
            ]
        return [self.scale * float(x) for x in obs]


class ParityCoreTests(unittest.TestCase):
    def test_exported_from_top_level_and_dependency_free(self):
        self.assertIs(policydiff.check_runner_parity, check_runner_parity)
        self.assertIn("check_runner_parity", policydiff.__all__)
        obs = synthetic_observations(3, steps=4, seed=7)
        with patch.dict(
            sys.modules,
            {"numpy": None, "onnx": None, "onnxruntime": None, "torch": None},
        ):
            report = check_runner_parity(
                lambda x: [v * 2.0 for v in x],
                lambda x: [v * 2.0 for v in x],
                obs,
            )
        self.assertTrue(report["passed"])
        self.assertEqual(report["steps"], 4)
        self.assertEqual(report["max_abs_diff"], 0.0)
        self.assertEqual(report["mean_abs_diff"], 0.0)
        json.dumps(report, allow_nan=False)

    def test_exact_match_various_inputs_and_run_object(self):
        run = Run("ref")
        for i in range(5):
            run.log({"s0": float(i), "s1": float(-i)}, {"a0": float(i * 2)})

        ref = CallableRunner(lambda o: [o[0] * 2.0 - o[1]], name="Ref")
        cand = CallableRunner(lambda o: [o[0] * 2.0 - o[1]], name="Cand")
        report = check_runner_parity(ref, cand, run, atol=0.0, rtol=0.0)

        self.assertTrue(report["passed"])
        self.assertEqual(report["steps"], 5)
        self.assertEqual(report["ref"], "Ref")
        self.assertEqual(report["candidate"], "Cand")
        self.assertIsNone(report["first_divergent_step"])
        self.assertIsNone(report["first_divergence_reason"])
        self.assertEqual(report["divergent_steps"], 0)
        self.assertEqual(report["max_abs_diff"], 0.0)
        self.assertEqual(report["mean_abs_diff"], 0.0)
        self.assertEqual(report["ref_shape"], [1])
        self.assertEqual(report["candidate_shape"], [1])
        self.assertEqual(report["shape_mismatches"], [])
        self.assertEqual(report["dtype_mismatches"], [])
        self.assertEqual(report["non_finite"], [])

    def test_numeric_drift_atol_and_rtol(self):
        obs = [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0], [1000.0, 2000.0]]
        ref = lambda o: [o[0], o[1]]
        # Drift grows linearly with step index.
        drifts = [0.0, 1e-6, 5e-4, 2e-2]
        idx = {"i": 0}

        def cand_predict(o):
            d = drifts[idx["i"]]
            idx["i"] += 1
            return [o[0] + d, o[1]]

        cand = CallableRunner(cand_predict, reset_fn=lambda: idx.__setitem__("i", 0))

        # Tight tolerance fails at step 2 (5e-4 > 1e-5 + 1e-6 * 100 = 1.1e-4).
        tight = check_runner_parity(ref, cand, obs, atol=1e-5, rtol=1e-6)
        self.assertFalse(tight["passed"])
        self.assertEqual(tight["first_divergent_step"], 2)
        self.assertEqual(tight["first_divergence_reason"], "tolerance")
        self.assertEqual(tight["divergent_steps"], 2)
        self.assertAlmostEqual(tight["max_abs_diff"], 2e-2, places=7)
        self.assertEqual(tight["max_abs_diff_step"], 3)
        expected_mean = sum(drifts) / (len(obs) * 2)
        self.assertAlmostEqual(tight["mean_abs_diff"], expected_mean, places=9)

        # Larger rtol absorbs proportional drift at large magnitudes (2e-2 / 1000 = 2e-5 <= 1e-4).
        loose = check_runner_parity(ref, cand, obs, atol=1e-5, rtol=1e-4)
        self.assertTrue(loose["passed"])
        self.assertIsNone(loose["first_divergent_step"])

    def test_axis_and_scalar_rank_squeeze_mismatches(self):
        obs = [[0.5], [1.0], [1.5]]
        # Scalar () vs 1D (1,) rank squeeze
        r_scalar = check_runner_parity(lambda o: o[0], lambda o: [o[0]], obs)
        self.assertFalse(r_scalar["passed"])
        self.assertEqual(r_scalar["first_divergent_step"], 0)
        self.assertEqual(r_scalar["first_divergence_reason"], "shape_mismatch")
        self.assertEqual(len(r_scalar["shape_mismatches"]), 3)
        self.assertEqual(
            r_scalar["shape_mismatches"][0],
            {"step": 0, "ref_shape": [], "candidate_shape": [1]},
        )

        # Extra batch axis (2,) vs (1, 2)
        obs2 = [[1.0, 2.0], [3.0, 4.0]]
        r_batch_axis = check_runner_parity(
            lambda o: [o[0], o[1]], lambda o: [[o[0], o[1]]], obs2
        )
        self.assertFalse(r_batch_axis["passed"])
        self.assertEqual(r_batch_axis["ref_shape"], [2])
        self.assertEqual(r_batch_axis["candidate_shape"], [1, 2])
        self.assertIsNone(r_batch_axis["max_abs_diff"])

        # Mid-sequence shape mismatch at step 1
        step_counter = {"n": 0}

        def flaky_shape(o):
            k = step_counter["n"]
            step_counter["n"] += 1
            return [o[0], o[1]] if k == 0 else [o[0]]

        r_mid = check_runner_parity(
            lambda o: [o[0], o[1]],
            CallableRunner(flaky_shape, reset_fn=lambda: step_counter.__setitem__("n", 0)),
            obs2,
        )
        self.assertFalse(r_mid["passed"])
        self.assertEqual(r_mid["first_divergent_step"], 1)
        self.assertEqual(r_mid["first_divergence_reason"], "shape_mismatch")
        self.assertEqual(r_mid["max_abs_diff"], 0.0)

    def test_dtype_mismatch_reporting_and_strict_mode(self):
        obs = [[1.0, 2.0], [3.0, 4.0]]
        ref = lambda o: [int(o[0]), int(o[1])]
        cand = lambda o: [float(o[0]), float(o[1])]

        relaxed = check_runner_parity(ref, cand, obs, strict_dtype=False)
        self.assertTrue(relaxed["passed"])
        self.assertEqual(len(relaxed["dtype_mismatches"]), 2)
        self.assertEqual(relaxed["ref_dtype"], "int")
        self.assertEqual(relaxed["candidate_dtype"], "float")

        strict = check_runner_parity(ref, cand, obs, strict_dtype=True)
        self.assertFalse(strict["passed"])
        self.assertEqual(strict["first_divergent_step"], 0)
        self.assertEqual(strict["first_divergence_reason"], "dtype_mismatch")

    def test_non_finite_outputs_always_fail_and_serialize_cleanly(self):
        obs = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        # Candidate emits NaN at step 1, +inf at step 2.
        ref = lambda o: [o[0], o[1]]

        def bad_cand(o):
            if o[0] == 3.0:
                return [math.nan, o[1]]
            if o[0] == 5.0:
                return [math.inf, -math.inf]
            return [o[0], o[1]]

        report = check_runner_parity(ref, bad_cand, obs)
        self.assertFalse(report["passed"])
        self.assertEqual(report["first_divergent_step"], 1)
        self.assertEqual(report["first_divergence_reason"], "non_finite")
        self.assertEqual(len(report["non_finite"]), 2)
        self.assertEqual(
            report["non_finite"][0],
            {"step": 1, "ref_non_finite": 0, "candidate_non_finite": 1},
        )
        self.assertEqual(
            report["non_finite"][1],
            {"step": 2, "ref_non_finite": 0, "candidate_non_finite": 2},
        )
        # Must remain strict JSON serializable (no NaN/Inf).
        encoded = json.dumps(report, allow_nan=False)
        self.assertIn("non_finite", encoded)

        # Even if BOTH ref and candidate emit NaN, parity must fail!
        both_nan = check_runner_parity(lambda o: [math.nan], lambda o: [math.nan], [[1.0]])
        self.assertFalse(both_nan["passed"])
        self.assertEqual(both_nan["first_divergent_step"], 0)
        self.assertEqual(both_nan["first_divergence_reason"], "non_finite")
        self.assertIsNone(both_nan["max_abs_diff"])
        json.dumps(both_nan, allow_nan=False)

    def test_recurrent_state_divergence_and_reset_leakage(self):
        obs = [[1.0, 0.2], [2.0, -0.5], [-1.0, 0.3], [0.5, 0.7]]
        ref = _RecurrentCounterRunner(step_gain=0.5, name="RefGRU")
        good = _RecurrentCounterRunner(step_gain=0.5, name="GoodGRU")
        drifted = _RecurrentCounterRunner(step_gain=0.45, name="DriftedGRU")

        ok = check_runner_parity(ref, good, obs, seed=3, check_same_input=True)
        self.assertTrue(ok["passed"])
        self.assertTrue(ok["checks"]["same_input"]["passed"])
        self.assertEqual(ref.resets, [3])
        self.assertEqual(good.resets, [3, 3])

        # Step 0 matches (same initial hidden state from seed=3), step 1 diverges!
        div = check_runner_parity(ref, drifted, obs, seed=3)
        self.assertFalse(div["passed"])
        self.assertEqual(div["first_divergent_step"], 1)
        self.assertEqual(div["first_divergence_reason"], "tolerance")

        # Broken reset(): passes first pass against identical initial state,
        # but fails check_same_input on the second pass because hidden state leaked!
        leaky = _RecurrentCounterRunner(step_gain=0.5, broken_reset=True, name="Leaky")
        leaky_report = check_runner_parity(
            _RecurrentCounterRunner(step_gain=0.5, name="Clean"),
            leaky,
            obs,
            seed=0,
            check_same_input=True,
        )
        self.assertFalse(leaky_report["passed"])
        self.assertIsNone(leaky_report["first_divergent_step"])
        self.assertFalse(leaky_report["checks"]["same_input"]["passed"])
        self.assertEqual(leaky_report["checks"]["same_input"]["first_divergent_step"], 0)

        # Recurrent runner diverges in single-step vs batched mode at step 1.
        batched_div = check_runner_parity(ref, good, obs, seed=3, check_batched=True)
        self.assertFalse(batched_div["passed"])
        self.assertFalse(batched_div["checks"]["batched"]["passed"])
        self.assertEqual(batched_div["checks"]["batched"]["first_divergent_step"], 1)

    def test_batched_and_same_input_checks_stateless(self):
        obs = [[1.0, -2.0], [0.5, 3.0], [-1.5, 0.25]]
        ref = _StatelessBatchRunner(scale=2.0)
        good = _StatelessBatchRunner(scale=2.0)
        buggy = _StatelessBatchRunner(scale=2.0, batch_bug=0.01)

        ok = check_runner_parity(
            ref, good, obs, check_batched=True, check_same_input=True
        )
        self.assertTrue(ok["passed"])
        self.assertTrue(ok["checks"]["batched"]["passed"])
        self.assertTrue(ok["checks"]["same_input"]["passed"])

        bad = check_runner_parity(ref, buggy, obs, check_batched=True)
        self.assertFalse(bad["passed"])
        self.assertIsNone(bad["first_divergent_step"])
        self.assertFalse(bad["checks"]["batched"]["passed"])
        self.assertEqual(bad["checks"]["batched"]["first_divergent_step"], 1)

        # Runner that raises on batched input records error cleanly in checks["batched"].
        no_batch = CallableRunner(lambda o: [float(o[0]) * 2.0])
        err_rep = check_runner_parity(no_batch, no_batch, obs, check_batched=True)
        self.assertFalse(err_rep["passed"])
        self.assertFalse(err_rep["checks"]["batched"]["passed"])
        self.assertIsNotNone(err_rep["checks"]["batched"]["error"])

    def test_observation_snapshot_and_in_place_output_buffer_isolation(self):
        obs = [[1.0, 2.0], [3.0, 4.0]]
        buf = [0.0, 0.0]

        def mutating_ref(o):
            # Mutate input list in place AND reuse output buffer across steps.
            buf[0] = o[0] * 2.0
            buf[1] = o[1] * 2.0
            o[0] = -999.0
            return buf

        cand = lambda o: [o[0] * 2.0, o[1] * 2.0]
        report = check_runner_parity(mutating_ref, cand, obs)
        self.assertTrue(report["passed"])
        self.assertEqual(obs, [[1.0, 2.0], [3.0, 4.0]])

    def test_validation_errors(self):
        obs = [[1.0, 2.0]]
        fn = lambda o: o
        for bad in (-1e-5, math.nan, math.inf, True, "1e-5"):
            with self.assertRaises(ValueError):
                check_runner_parity(fn, fn, obs, atol=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                check_runner_parity(fn, fn, obs, rtol=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_runner_parity(fn, fn, [])
        with self.assertRaises(TypeError):
            check_runner_parity(fn, fn, "not_obs")
        with self.assertRaises(TypeError):
            check_runner_parity(fn, fn, {"a": [1.0]})

    def test_format_parity_report_contains_key_fields(self):
        obs = [[1.0, 2.0], [3.0, 4.0]]
        report = check_runner_parity(
            lambda o: [o[0], o[1]],
            lambda o: [o[0], o[1] + (0.1 if o[0] > 2 else 0.0)],
            obs,
            check_same_input=True,
        )
        text = format_parity_report(report)
        self.assertIn("Runner parity: FAIL", text)
        self.assertIn("first_divergent_step=1 (tolerance)", text)
        self.assertIn("max_abs_diff=", text)
        self.assertIn("Single-step vs same_input_actions: PASS", text)


class ParityCLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.mod_name = f"_parity_test_mod_{os.getpid()}_{id(self)}"
        mod_file = self.root / f"{self.mod_name}.py"
        mod_file.write_text(
            "def ref_fn(obs):\n"
            "    if isinstance(obs, list) and obs and isinstance(obs[0], list):\n"
            "        return [[float(x) * 2.0 for x in row] for row in obs]\n"
            "    return [float(x) * 2.0 for x in obs]\n"
            "\n"
            "def drifted_fn(obs):\n"
            "    if isinstance(obs, list) and obs and isinstance(obs[0], list):\n"
            "        return [[float(x) * 2.0 + 0.05 for x in row] for row in obs]\n"
            "    return [float(x) * 2.0 + 0.05 for x in obs]\n"
            "\n"
            "def nan_fn(obs):\n"
            "    return [float('nan') for _ in obs]\n",
            encoding="utf8",
        )
        sys.path.insert(0, str(self.root))

    def tearDown(self):
        if str(self.root) in sys.path:
            sys.path.remove(str(self.root))
        sys.modules.pop(self.mod_name, None)
        self.tmp.cleanup()

    def test_cli_synthetic_pass_fail_json_and_self_check(self):
        ref_spec = f"{self.mod_name}:ref_fn"
        bad_spec = f"{self.mod_name}:drifted_fn"
        nan_spec = f"{self.mod_name}:nan_fn"

        # Passing text run with batched + same-input checks
        code, out, err = _run_cli(
            [
                "parity",
                ref_spec,
                ref_spec,
                "--obs-dim",
                "4",
                "--steps",
                "6",
                "--seed",
                "42",
                "--check-batched",
                "--check-same-input",
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Runner parity: PASS", out)
        self.assertIn("Single-step vs batched: PASS", out)
        self.assertIn("Single-step vs same_input_actions: PASS", out)

        # Single-runner self-check (candidate omitted)
        code, out, err = _run_cli(
            ["parity", ref_spec, "--obs-dim", "3", "--steps", "5", "--check-batched", "--json"]
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["checks"]["batched"]["passed"])

        # Failing numeric drift exits 1 and emits valid JSON
        code, out, err = _run_cli(
            [
                "parity",
                ref_spec,
                bad_spec,
                "--obs-dim",
                "3",
                "--steps",
                "5",
                "--atol",
                "1e-4",
                "--json",
            ]
        )
        self.assertEqual(code, 1, err)
        payload = json.loads(out)
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["first_divergent_step"], 0)
        self.assertAlmostEqual(payload["max_abs_diff"], 0.05, places=6)

        # NaN candidate exits 1 and produces strict JSON (allow_nan=False)
        code, out, err = _run_cli(
            ["parity", ref_spec, nan_spec, "--obs-dim", "2", "--steps", "3", "--json"]
        )
        self.assertEqual(code, 1, err)
        payload = json.loads(out)
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["first_divergence_reason"], "non_finite")
        self.assertEqual(len(payload["non_finite"]), 3)

    def test_cli_recorded_observations_json_and_gzip(self):
        ref_spec = f"{self.mod_name}:ref_fn"

        # Paired recording (.json and .json.gz)
        run_a = Run("A")
        run_b = Run("B")
        for i in range(10):
            run_a.log({"q0": float(i), "q1": float(i) * 0.5}, {"u0": 0.0, "u1": 0.0})
            run_b.log({"q0": float(i), "q1": float(i) * 0.5}, {"u0": 0.0, "u1": 0.0})
        pair_path = self.root / "pair.json"
        save(pair_path, run_a, run_b, dt=0.02, task="Test")

        gz_path = self.root / "single.json.gz"
        raw_single = self.root / "single.json"
        save_run(raw_single, run_a, dt=0.02, task="Test")
        gz_path.write_bytes(gzip.compress(raw_single.read_bytes()))

        for path in (pair_path, gz_path):
            code, out, err = _run_cli(
                ["parity", ref_spec, ref_spec, "--obs", str(path), "--steps", "4", "--json"]
            )
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertTrue(data["passed"])
            self.assertEqual(data["steps"], 4)

        # Plain JSON array of observations
        arr_path = self.root / "obs.json"
        arr_path.write_text(json.dumps([[0.1, 0.2], [0.3, 0.4]]), encoding="utf8")
        code, out, err = _run_cli(
            ["parity", ref_spec, ref_spec, "--obs", str(arr_path), "--json"]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["steps"], 2)

        # Bundled Hopper demo recording loads clipped 11D observations
        demo_path = Path(policydiff.__file__).parent / "episodes.json"
        hopper_obs = load_observations(demo_path, steps=5)
        self.assertEqual(len(hopper_obs), 5)
        self.assertEqual(len(hopper_obs[0]), 11)
        self.assertTrue(all(-10.0 <= v <= 10.0 for row in hopper_obs for v in row[5:]))

    def test_cli_subprocess_exit_codes_and_load_runner(self):
        ref_spec = f"{self.mod_name}:ref_fn"
        bad_spec = f"{self.mod_name}:drifted_fn"
        runner = load_runner(ref_spec)
        self.assertEqual(runner.predict([1.0, -2.0]), [2.0, -4.0])

        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        repo_root = str(Path(policydiff.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(
            [p for p in (repo_root, str(self.root), existing_pp) if p]
        )
        ok = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "parity",
                ref_spec,
                ref_spec,
                "--obs-dim",
                "3",
                "--steps",
                "4",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(json.loads(ok.stdout)["passed"])

        fail = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "parity",
                ref_spec,
                bad_spec,
                "--obs-dim",
                "3",
                "--steps",
                "4",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(fail.returncode, 1, fail.stderr)
        self.assertIn("Runner parity: FAIL", fail.stdout)

    def test_cli_input_errors_exit_2(self):
        ref_spec = f"{self.mod_name}:ref_fn"
        # Missing candidate without self-check flags
        code, _, _ = _run_cli(["parity", ref_spec, "--obs-dim", "2"])
        self.assertEqual(code, 2)
        # Neither --obs nor --obs-dim
        code, _, _ = _run_cli(["parity", ref_spec, ref_spec])
        self.assertEqual(code, 2)
        # Missing model file
        code, _, _ = _run_cli(["parity", str(self.root / "missing.onnx"), ref_spec, "--obs-dim", "2"])
        self.assertEqual(code, 2)
        # Non-TorchScript .pt refused cleanly
        plain_pt = self.root / "state_dict.pt"
        plain_pt.write_bytes(b"not a zip")
        code, _, err = _run_cli(["parity", str(plain_pt), ref_spec, "--obs-dim", "2"])
        self.assertEqual(code, 2)
        self.assertIn("TorchScript", err)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
class ParityNumpyTests(unittest.TestCase):
    def test_numpy_dtype_shape_and_npy_loading(self):
        import numpy as np

        obs = np.array([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6], [-0.7, 0.8, 0.9]], dtype=np.float32)
        ref = lambda o: np.asarray(o, dtype=np.float64) * 2.0
        cand = lambda o: np.asarray(o, dtype=np.float32) * 2.0

        relaxed = check_runner_parity(ref, cand, obs, check_batched=True, check_same_input=True)
        self.assertTrue(relaxed["passed"])
        self.assertEqual(relaxed["ref_dtype"], "float64")
        self.assertEqual(relaxed["candidate_dtype"], "float32")
        self.assertEqual(len(relaxed["dtype_mismatches"]), 3)
        self.assertTrue(relaxed["checks"]["batched"]["passed"])
        self.assertTrue(relaxed["checks"]["same_input"]["passed"])

        strict = check_runner_parity(ref, cand, obs, strict_dtype=True)
        self.assertFalse(strict["passed"])
        self.assertEqual(strict["first_divergence_reason"], "dtype_mismatch")

        # Scalar rank squeeze () vs (1,)
        sq = check_runner_parity(
            lambda o: np.float32(o[0]),
            lambda o: np.array([o[0]], dtype=np.float32),
            obs,
        )
        self.assertFalse(sq["passed"])
        self.assertEqual(sq["shape_mismatches"][0]["ref_shape"], [])
        self.assertEqual(sq["shape_mismatches"][0]["candidate_shape"], [1])

        # .npy and .npz loading
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npy_path = root / "obs.npy"
            npz_path = root / "obs.npz"
            np.save(npy_path, obs)
            np.savez(npz_path, observations=obs)
            loaded_npy = load_observations(npy_path, steps=2)
            loaded_npz = load_observations(npz_path)
            self.assertEqual(len(loaded_npy), 2)
            self.assertEqual(len(loaded_npz), 3)
            self.assertTrue(np.allclose(loaded_npz[0], obs[0]))

            # Pickled object arrays must be refused (allow_pickle=False).
            obj_path = root / "obj.npy"
            np.save(obj_path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
            with self.assertRaises(ValueError):
                load_observations(obj_path)


@unittest.skipUnless(
    importlib.util.find_spec("numpy")
    and importlib.util.find_spec("onnx")
    and importlib.util.find_spec("onnxruntime"),
    "requires onnx extra",
)
class ParityOnnxTests(unittest.TestCase):
    def _write_linear_onnx(self, path: Path, weight, bias, *, extra_bias: bool = False):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper, save_model

        w = np.asarray(weight, dtype=np.float32)
        b = np.asarray(bias, dtype=np.float32)
        in_dim, out_dim = w.shape
        inputs = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", in_dim])]
        nodes = [helper.make_node("MatMul", ["obs", "w"], ["mm"])]
        inits = [numpy_helper.from_array(w, "w")]
        if extra_bias:
            inputs.append(
                helper.make_tensor_value_info("extra", TensorProto.FLOAT, ["batch", out_dim])
            )
            nodes.append(helper.make_node("Add", ["mm", "extra"], ["actions"]))
        else:
            nodes.append(helper.make_node("Add", ["mm", "b"], ["actions"]))
            inits.append(numpy_helper.from_array(b, "b"))
        graph = helper.make_graph(
            nodes,
            "linear_policy",
            inputs,
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", out_dim])],
            inits,
        )
        save_model(
            helper.make_model(
                graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
            ),
            str(path),
        )

    def test_onnx_vs_reference_and_cli_auto_obs_dim(self):
        import numpy as np
        from policydiff import OnnxRunner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = np.array([[1.0, -0.5], [0.25, 0.75], [-0.5, 1.0]], dtype=np.float32)
            b = np.array([0.1, -0.2], dtype=np.float32)
            good_onnx = root / "good.onnx"
            drifted_onnx = root / "drifted.onnx"
            extra_onnx = root / "extra.onnx"
            self._write_linear_onnx(good_onnx, w, b)
            self._write_linear_onnx(drifted_onnx, w, b + np.array([0.0, 0.02], dtype=np.float32))
            self._write_linear_onnx(extra_onnx, w, b, extra_bias=True)

            obs = np.array(
                [[0.5, -1.0, 0.2], [1.2, 0.3, -0.7], [-0.4, 0.8, 1.1]], dtype=np.float32
            )
            ref = CallableRunner(lambda o: np.asarray(o, dtype=np.float32) @ w + b, name="RefMLP")
            cand = OnnxRunner(good_onnx)

            report = check_runner_parity(
                ref,
                cand,
                obs,
                strict_dtype=True,
                check_batched=True,
                check_same_input=True,
            )
            self.assertTrue(report["passed"])
            self.assertEqual(report["ref_dtype"], "float32")
            self.assertEqual(report["candidate_dtype"], "float32")
            self.assertTrue(report["checks"]["batched"]["passed"])
            self.assertTrue(report["checks"]["same_input"]["passed"])

            # Dynamic extra_inputs broadcast single-step vs batched parity
            extra_runner = OnnxRunner(
                extra_onnx, input_name="obs", extra_inputs={"extra": [0.1, -0.2]}
            )
            extra_rep = check_runner_parity(
                ref, extra_runner, obs, check_batched=True, check_same_input=True
            )
            self.assertTrue(extra_rep["passed"])
            self.assertTrue(extra_rep["checks"]["batched"]["passed"])

            # CLI auto-infers obs_dim=3 from ONNX graph
            code, out, err = _run_cli(
                [
                    "parity",
                    str(good_onnx),
                    str(good_onnx),
                    "--steps",
                    "5",
                    "--check-batched",
                    "--check-same-input",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertTrue(data["passed"])
            self.assertEqual(data["steps"], 5)

            # CLI detects weight drift with exit code 1
            code, out, err = _run_cli(
                ["parity", str(good_onnx), str(drifted_onnx), "--steps", "5", "--json"]
            )
            self.assertEqual(code, 1, err)
            data = json.loads(out)
            self.assertFalse(data["passed"])
            self.assertEqual(data["first_divergent_step"], 0)
            self.assertAlmostEqual(data["max_abs_diff"], 0.02, places=5)

            # CLI --candidate-extra-input matches good_onnx
            code, out, err = _run_cli(
                [
                    "parity",
                    str(good_onnx),
                    str(extra_onnx),
                    "--candidate-input-name",
                    "obs",
                    "--candidate-extra-input",
                    "extra=[0.1, -0.2]",
                    "--steps",
                    "5",
                    "--check-batched",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertTrue(json.loads(out)["passed"])

    def test_onnx_extra_inputs_dynamic_axis_mismatch_caught_by_batched_check(self):
        import numpy as np
        from onnx import TensorProto, helper, save_model
        from policydiff import OnnxRunner

        # Concat(obs[batch, 2], cmd[1, 1]) succeeds for batch=1 single-step,
        # but fails for batch>1 because cmd has a static dim 1 instead of "batch".
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_concat.onnx"
            graph = helper.make_graph(
                [helper.make_node("Concat", ["obs", "cmd"], ["actions"], axis=1)],
                "bad_concat_policy",
                [
                    helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 2]),
                    helper.make_tensor_value_info("cmd", TensorProto.FLOAT, [1, 1]),
                ],
                [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 3])],
            )
            save_model(
                helper.make_model(
                    graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
                ),
                str(path),
            )
            runner = OnnxRunner(path, input_name="obs", extra_inputs={"cmd": [0.5]})
            obs = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
            ref = lambda o: np.array([o[0], o[1], 0.5], dtype=np.float32)

            single = check_runner_parity(ref, runner, obs)
            self.assertTrue(single["passed"])

            batched = check_runner_parity(ref, runner, obs, check_batched=True)
            self.assertFalse(batched["passed"])
            self.assertIsNone(batched["first_divergent_step"])
            self.assertFalse(batched["checks"]["batched"]["passed"])
            self.assertIsNotNone(batched["checks"]["batched"]["error"])


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("torch"),
    "requires torchscript extra",
)
class ParityTorchScriptTests(unittest.TestCase):
    def test_torchscript_mlp_and_recurrent_parity(self):
        import torch
        from policydiff.adapters import TorchScriptRunner

        if not callable(getattr(getattr(torch, "jit", None), "script", None)):
            self.skipTest("torch.jit unavailable in this PyTorch version")

        class _MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(3, 2)
                with torch.no_grad():
                    self.lin.weight.copy_(torch.tensor([[1.0, -0.5, 0.25], [0.5, 1.0, -0.25]]))
                    self.lin.bias.copy_(torch.tensor([0.1, -0.1]))

            def forward(self, x):
                return torch.tanh(self.lin(x))

        class _RecurrentPolicy(torch.nn.Module):
            def __init__(self, decay: float):
                super().__init__()
                self.decay = decay
                self.register_buffer("h", torch.zeros(2))

            @torch.jit.export
            def reset(self) -> None:
                self.h = torch.zeros(2)

            def forward(self, x):
                # x shape: (batch, 2)
                self.h = self.h * self.decay + x[0]
                return x + self.h.unsqueeze(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mlp = _MLP().eval()
            mlp_path = root / "mlp.pt"
            torch.jit.script(mlp).save(str(mlp_path))

            # Ref PyTorch module vs TorchScriptRunner
            obs = [[0.2, -0.4, 0.6], [-0.5, 0.3, 0.1], [0.9, -0.1, -0.8]]

            def ref_torch(o):
                with torch.no_grad():
                    return mlp(torch.tensor(o, dtype=torch.float32).unsqueeze(0)).squeeze(0)

            ts_runner = TorchScriptRunner(mlp_path, allow_torchscript=True)
            rep = check_runner_parity(
                ref_torch,
                ts_runner,
                obs,
                strict_dtype=True,
                check_batched=True,
                check_same_input=True,
            )
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["ref_dtype"], "float32")
            self.assertEqual(rep["candidate_dtype"], "float32")
            self.assertTrue(rep["checks"]["batched"]["passed"])
            self.assertTrue(rep["checks"]["same_input"]["passed"])

            # Recurrent TorchScript divergence at step 1 (step 0 matches because h starts at 0)
            rec_a = root / "rec_a.pt"
            rec_b = root / "rec_b.pt"
            torch.jit.script(_RecurrentPolicy(0.9).eval()).save(str(rec_a))
            torch.jit.script(_RecurrentPolicy(0.5).eval()).save(str(rec_b))
            rec_obs = [[1.0, -0.5], [0.25, 0.75], [-0.5, 0.5]]
            rec_rep = check_runner_parity(
                TorchScriptRunner(rec_a, allow_torchscript=True),
                TorchScriptRunner(rec_b, allow_torchscript=True),
                rec_obs,
            )
            self.assertFalse(rec_rep["passed"])
            self.assertEqual(rec_rep["first_divergent_step"], 1)
            self.assertEqual(rec_rep["first_divergence_reason"], "tolerance")

            # CLI refuses TorchScript without --allow-torchscript (exit 2)
            code, _, err = _run_cli(["parity", str(mlp_path), str(mlp_path), "--obs-dim", "3"])
            self.assertEqual(code, 2)
            self.assertIn("allow_torchscript", err)

            # CLI succeeds with --allow-torchscript (exit 0)
            code, out, err = _run_cli(
                [
                    "parity",
                    str(mlp_path),
                    str(mlp_path),
                    "--allow-torchscript",
                    "--obs-dim",
                    "3",
                    "--steps",
                    "4",
                    "--check-batched",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertTrue(json.loads(out)["passed"])

            # Cross-runner TorchScript vs ONNX parity via CLI if onnxruntime is installed
            if importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"):
                import numpy as np
                from onnx import TensorProto, helper, numpy_helper, save_model

                onnx_path = root / "mlp.onnx"
                w_np = mlp.lin.weight.detach().numpy().T.astype(np.float32)
                b_np = mlp.lin.bias.detach().numpy().astype(np.float32)
                graph = helper.make_graph(
                    [
                        helper.make_node("MatMul", ["obs", "w"], ["mm"]),
                        helper.make_node("Add", ["mm", "b"], ["pre"]),
                        helper.make_node("Tanh", ["pre"], ["actions"]),
                    ],
                    "mlp_tanh",
                    [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 3])],
                    [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 2])],
                    [
                        numpy_helper.from_array(w_np, "w"),
                        numpy_helper.from_array(b_np, "b"),
                    ],
                )
                save_model(
                    helper.make_model(
                        graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
                    ),
                    str(onnx_path),
                )
                code, out, err = _run_cli(
                    [
                        "parity",
                        str(mlp_path),
                        str(onnx_path),
                        "--allow-torchscript",
                        "--steps",
                        "8",
                        "--strict-dtype",
                        "--check-batched",
                        "--check-same-input",
                        "--json",
                    ]
                )
                self.assertEqual(code, 0, err)
                cross = json.loads(out)
                self.assertTrue(cross["passed"])
                self.assertTrue(cross["checks"]["batched"]["passed"])
                self.assertTrue(cross["checks"]["same_input"]["passed"])


if __name__ == "__main__":
    unittest.main()
