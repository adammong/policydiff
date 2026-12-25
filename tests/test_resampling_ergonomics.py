"""Unit tests for issues #23 (resampling + metadata) and #83 (ingestion ergonomics)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from policydiff import (
    Run,
    align_pair,
    check,
    episode,
    resample,
    save_episodes,
    save_run,
)
from policydiff.adapters import (
    DEFAULT_DT_TOL,
    DEFAULT_INTERVAL_TOL,
    EpisodeRef,
    NativeAdapter,
    _lerobot_interval,
    get_adapter,
    interval,
    lerobot,
    ros2_mcap,
)
from policydiff.artifacts import validate
from policydiff.cli import main as cli_main
from policydiff.ros_topics import merge_topic_streams
from policydiff.tabular import convert_tabular, csv_log, parquet_log, tabular

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs" / "format.schema.json"
HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None
HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None


def _make_run(name: str, states: list[float], actions: list[float], rewards: list[float] | None = None) -> Run:
    run = Run(name, "Hardware")
    for idx, (s, a) in enumerate(zip(states, actions)):
        r = rewards[idx] if rewards is not None else float(idx)
        run.log({"q": s}, {"u": a}, reward=r)
    return run


def _ns_tf(*entries):
    transforms = []
    for child, pos, quat in entries:
        transforms.append(
            SimpleNamespace(
                child_frame_id=child,
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=pos[0], y=pos[1], z=pos[2]),
                    rotation=SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
                ),
            )
        )
    return SimpleNamespace(transforms=transforms)


class TestResamplingAndMetadata(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _validate_schema(self, payload):
        if HAS_JSONSCHEMA:
            import jsonschema

            schema = json.loads(SCHEMA_PATH.read_text(encoding="utf8"))
            jsonschema.Draft202012Validator(schema).validate(payload)

    def test_resample_linear_state_zoh_action_and_metadata(self):
        raw = _make_run("Base", [0.0, 1.0, 4.0], [10.0, 20.0, 30.0], [0.0, 1.0, 4.0])
        times = [0.0, 0.1, 0.4]
        out = resample(raw, times, dt=0.1)

        self.assertTrue(out.resampled)
        self.assertEqual(len(out.frames), 5)
        # State is linearly interpolated, action uses ZOH, and each reward is kept once.
        self.assertAlmostEqual(out.frames[2][1], 2.0)  # state at t=0.2
        self.assertAlmostEqual(out.frames[3][1], 3.0)  # state at t=0.3
        self.assertEqual([f[0] for f in out.frames], [0.0, 1.0, 0.0, 0.0, 4.0])
        self.assertEqual([f[2] for f in out.frames], [10.0, 20.0, 20.0, 20.0, 30.0])
        self.assertEqual(
            out.resampling,
            {
                "method": "linear",
                "action_method": "zoh",
                "target_dt": 0.1,
                "source_samples": 3,
                "output_samples": 5,
                "source_irregular": True,
            },
        )

        # Custom interpolation methods recorded faithfully
        custom = resample(raw, times, dt=0.1, method="zoh", action_method="linear")
        self.assertEqual(custom.resampling["method"], "zoh")
        self.assertEqual(custom.resampling["action_method"], "linear")
        self.assertAlmostEqual(custom.frames[2][1], 1.0)
        self.assertAlmostEqual(custom.frames[2][2], 23.333333333333332)

    def test_resample_regular_source_sets_source_irregular_false(self):
        raw = _make_run("Reg", [0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
        out = resample(raw, [0.0, 0.1, 0.2], dt=0.05)
        self.assertFalse(out.resampling["source_irregular"])
        self.assertEqual(out.resampling["source_samples"], 3)
        self.assertEqual(out.resampling["output_samples"], 5)

    def test_resample_validation_errors(self):
        raw = _make_run("Bad", [0.0, 1.0], [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            resample(raw, [0.0, 0.1, 0.2], dt=0.1)
        with self.assertRaisesRegex(ValueError, "Run"):
            resample(Run("Empty"), [0.0, 0.1], dt=0.1)
        with self.assertRaisesRegex(ValueError, "supported range"):
            resample(raw, [0.0, 0.1], dt=1e-8)

    def test_align_pair_chooses_higher_rate_and_preserves_metadata(self):
        run_a = _make_run("Fast", [0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0])
        run_b = _make_run("Slow", [0.0, 2.0, 4.0], [10.0, 20.0, 30.0])

        ep = align_pair(run_a, 0.05, run_b, 0.1, task="Reach", seed=7)
        self.assertEqual(ep["dt"], 0.05)
        self.assertEqual(ep["task"], "Reach")
        self.assertEqual(ep["seed"], 7)
        # Fast run was already at 0.05s so no resampling metadata on run A.
        self.assertNotIn("resampling", ep["runs"][0])
        # Slow run was upsampled to 0.05s with linear state and ZOH action.
        meta_b = ep["runs"][1]["resampling"]
        self.assertEqual(meta_b["target_dt"], 0.05)
        self.assertEqual(meta_b["source_samples"], 3)
        self.assertEqual(meta_b["output_samples"], 5)
        self.assertFalse(meta_b["source_irregular"])
        self.assertAlmostEqual(ep["runs"][1]["frames"][1][1], 1.0)
        self.assertEqual(ep["runs"][1]["frames"][1][2], 10.0)
        self.assertEqual(check(ep), [])
        self._validate_schema(ep)

        # Explicit target dt resamples both runs.
        ep_exp = align_pair(run_a, 0.05, run_b, 0.1, dt=0.025, task="Reach", seed=8)
        self.assertEqual(ep_exp["dt"], 0.025)
        self.assertIn("resampling", ep_exp["runs"][0])
        self.assertIn("resampling", ep_exp["runs"][1])
        self.assertEqual(check(ep_exp), [])
        self._validate_schema(ep_exp)

        # Already matching rates leave both runs untouched.
        ep_same = align_pair(run_a, 0.05, run_a, 0.05, task="Same", seed=1)
        self.assertNotIn("resampling", ep_same["runs"][0])
        self.assertNotIn("resampling", ep_same["runs"][1])

    def test_resampling_metadata_round_trips_and_validates(self):
        raw = _make_run("Base", [0.0, 1.0, 3.0], [1.0, 2.0, 3.0])
        res = resample(raw, [0.0, 0.05, 0.2], dt=0.05)

        single_path = self.root / "single.json"
        save_run(single_path, res, dt=0.05, seed=3, task="Test")
        saved_single = json.loads(single_path.read_text(encoding="utf8"))
        self.assertEqual(check(saved_single), [])
        self._validate_schema(saved_single)
        self.assertEqual(saved_single[0]["runs"][0]["resampling"], res.resampling)

        loaded, loaded_dt = NativeAdapter().load(
            single_path, EpisodeRef(id="0:0")
        )
        self.assertEqual(loaded_dt, 0.05)
        self.assertEqual(loaded.resampling, res.resampling)

        pair_path = self.root / "pair.json"
        ep = episode(res, raw, dt=0.05, seed=4, task="Test")
        save_episodes(pair_path, [ep])
        saved_pair = json.loads(pair_path.read_text(encoding="utf8"))
        self.assertEqual(check(saved_pair), [])
        self._validate_schema(saved_pair)
        self.assertEqual(saved_pair[0]["runs"][0]["resampling"], res.resampling)
        self.assertNotIn("resampling", saved_pair[0]["runs"][1])

        # Legacy Hopper run also accepts valid resampling metadata
        legacy_ep = {
            "format": 1,
            "seed": 0,
            "dt": 0.01,
            "runs": [
                {
                    "name": "Hop",
                    "source": "Hardware",
                    "outcome": "Recorded",
                    "score": 0.0,
                    "frames": [[0.0] * 35, [0.0] * 35],
                    "resampling": {
                        "method": "linear",
                        "action_method": "zoh",
                        "target_dt": 0.01,
                        "source_samples": 3,
                        "output_samples": 2,
                        "source_irregular": True,
                    },
                }
            ],
        }
        self.assertEqual(check(legacy_ep), [])
        self._validate_schema(legacy_ep)

        # Invalid resampling metadata fails both runtime check and JSON Schema
        bad_ep = json.loads(json.dumps(saved_pair[0]))
        bad_ep["runs"][0]["resampling"]["extra_key"] = 123
        self.assertIn("invalid_resampling", [i.code for i in check(bad_ep)])
        if HAS_JSONSCHEMA:
            import jsonschema

            schema = json.loads(SCHEMA_PATH.read_text(encoding="utf8"))
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.Draft202012Validator(schema).validate(bad_ep)

        bad_count = json.loads(json.dumps(saved_pair[0]))
        bad_count["runs"][0]["resampling"]["output_samples"] = 999
        self.assertIn("invalid_resampling", [i.code for i in check(bad_count)])

        bad_method = json.loads(json.dumps(saved_pair[0]))
        bad_method["runs"][0]["resampling"]["method"] = "cubic"
        self.assertIn("invalid_resampling", [i.code for i in check(bad_method)])


class TestIngestionErgonomics(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _run_cli(self, *argv: str) -> tuple[str, str]:
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["policydiff", *argv]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            cli_main()
        return out.getvalue(), err.getvalue()

    def test_time_units_ms_us_ns_and_large_ns_epoch(self):
        cases = [
            ("s", ["0.0", "0.02", "0.04"]),
            ("ms", ["0", "20", "40"]),
            ("us", ["0", "20000", "40000"]),
            ("ns", ["1700000000000000000", "1700000000020000000", "1700000000040000000"]),
        ]
        for unit, ts in cases:
            path = self.root / f"log_{unit}.csv"
            path.write_text(
                "t,q_0,cmd_0\n"
                f"{ts[0]},0.0,1.0\n"
                f"{ts[1]},0.5,2.0\n"
                f"{ts[2]},1.0,3.0\n",
                encoding="utf8",
            )
            run, dt = csv_log(path, time="t", state="q_*", action="cmd_*", time_unit=unit)
            self.assertAlmostEqual(dt, 0.02, places=9, msg=f"unit={unit}")
            self.assertEqual(len(run.frames), 3)

        with self.assertRaisesRegex(ValueError, "time_unit"):
            csv_log(self.root / "log_ms.csv", time="t", state="q_*", action="cmd_*", time_unit="min")

    def test_shared_ab_grid_resampling(self):
        csv_a = self.root / "a.csv"
        csv_b = self.root / "b.csv"
        # A has deltas [20, 20, 60, 20] ms (median 20 ms)
        csv_a.write_text(
            "t_ms,q_0,cmd_0\n"
            "0,0.0,1.0\n"
            "20,1.0,2.0\n"
            "40,2.0,2.0\n"
            "100,5.0,3.0\n"
            "120,6.0,4.0\n",
            encoding="utf8",
        )
        # B has deltas [25, 25, 50, 25] ms (median 25 ms)
        csv_b.write_text(
            "t_ms,q_0,cmd_0\n"
            "0,0.0,0.5\n"
            "25,1.25,1.5\n"
            "50,2.5,1.5\n"
            "100,5.0,2.5\n"
            "125,6.25,3.5\n",
            encoding="utf8",
        )
        out = self.root / "pair.json"
        # Combined deltas: [20, 20, 20, 25, 25, 25, 50, 60] ms -> median 25 ms (0.025 s)
        episodes = convert_tabular(
            [csv_a, csv_b],
            out,
            time="t_ms",
            state="q_0",
            action="cmd_0",
            time_unit="ms",
            resample_irregular=True,
        )
        self.assertEqual(len(episodes), 1)
        ep = episodes[0]
        self.assertAlmostEqual(ep["dt"], 0.025)
        self.assertEqual(ep["runs"][0]["resampling"]["target_dt"], ep["dt"])
        self.assertEqual(ep["runs"][1]["resampling"]["target_dt"], ep["dt"])
        self.assertTrue(ep["runs"][0]["resampling"]["source_irregular"])
        self.assertTrue(ep["runs"][1]["resampling"]["source_irregular"])
        self.assertEqual(check(ep), [])

        # Confirm regular-but-different-rate pair also gets aligned onto a shared grid
        csv_r1 = self.root / "r1.csv"
        csv_r2 = self.root / "r2.csv"
        csv_r1.write_text("t,q,u\n0.0,0,1\n0.02,1,2\n0.04,2,3\n", encoding="utf8")
        csv_r2.write_text("t,q,u\n0.0,0,1\n0.04,1,2\n0.08,2,3\n", encoding="utf8")
        out_r = self.root / "pair_r.json"
        eps_r = convert_tabular(
            [csv_r1, csv_r2], out_r, time="t", state="q", action="u", resample_irregular=True
        )
        self.assertAlmostEqual(eps_r[0]["dt"], 0.03)
        self.assertFalse(eps_r[0]["runs"][0]["resampling"]["source_irregular"])
        self.assertFalse(eps_r[0]["runs"][1]["resampling"]["source_irregular"])
        self.assertEqual(check(eps_r), [])

    def test_dt_tol_and_fps_snapping_across_interval_lerobot_and_tabular(self):
        self.assertEqual(DEFAULT_INTERVAL_TOL, 0.1)
        self.assertEqual(DEFAULT_DT_TOL, 1e-5)

        dt_a = 0.03333333264226499
        dt_b = 0.03333333347524915
        nominal = 1.0 / 30.0
        self.assertEqual(interval([0.0, dt_a, 2 * dt_a], fps=30.0), nominal)
        self.assertEqual(_lerobot_interval([0.0, dt_a, 2 * dt_a], fps=30.0), nominal)
        # Tight dt_tol=0 disables approximate snapping
        self.assertNotEqual(_lerobot_interval([0.0, dt_a, 2 * dt_a], fps=30.0, dt_tol=0.0), nominal)
        # Tight dt_tol=1e-10 rejects ~6.9e-10 s offset
        self.assertNotEqual(interval([0.0, dt_a, 2 * dt_a], fps=30.0, dt_tol=1e-10), nominal)

        # Tabular pairing with float32 30 Hz jitter snaps via --fps and --dt-tol
        csv_a = self.root / "fps_a.csv"
        csv_b = self.root / "fps_b.csv"
        csv_a.write_text(f"t,q,u\n0.0,0,1\n{dt_a},1,2\n{2 * dt_a},2,3\n", encoding="utf8")
        csv_b.write_text(f"t,q,u\n0.0,0,1\n{dt_b},1,2\n{2 * dt_b},2,3\n", encoding="utf8")
        out = self.root / "fps_pair.json"
        eps = convert_tabular(
            [csv_a, csv_b], out, time="t", state="q", action="u", fps=30.0, dt_tol=1e-5
        )
        self.assertEqual(eps[0]["dt"], nominal)
        self.assertNotIn("resampling", eps[0]["runs"][0])

        # With dt_tol=0, mismatched float32 intervals fail pairing
        with self.assertRaisesRegex(ValueError, "Sampling intervals differ"):
            convert_tabular(
                [csv_a, csv_b],
                self.root / "fps_fail.json",
                time="t",
                state="q",
                action="u",
                fps=30.0,
                dt_tol=0.0,
            )

    def test_nan_policy_error_drop_ffill_and_structured_warnings(self):
        csv_nan = self.root / "nan_rows.csv"
        csv_nan.write_text(
            "t,q_0,cmd_0,r\n"
            "0.00,nan,1.0,0.0\n"  # leading NaN in state -> dropped under ffill
            "0.05,1.0,2.0,1.0\n"
            "0.10,nan,3.0,inf\n"  # mid NaN/Inf -> ffilled under ffill, dropped under drop
            "0.15,2.0,,2.0\n"     # empty cell -> ffilled under ffill, dropped under drop
            "nan,3.0,4.0,3.0\n"   # non-finite timestamp -> dropped under both drop & ffill
            "0.20,4.0,5.0,4.0\n",
            encoding="utf8",
        )
        # Default error policy fails
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            csv_log(csv_nan, time="t", state="q_0", action="cmd_0", reward="r")

        # Conflicting flags rejected
        with self.assertRaisesRegex(ValueError, "Cannot combine"):
            csv_log(csv_nan, time="t", state="q_0", action="cmd_0", drop_nan=True, ffill_nan=True)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            csv_log(csv_nan, time="t", state="q_0", action="cmd_0", nan_policy="error", drop_nan=True)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            csv_log(csv_nan, time="t", state="q_0", action="cmd_0", nan_policy="drop", ffill_nan=True)

        # drop_nan=True drops bad rows and emits structured warnings
        drop_warnings = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_drop, dt_drop = csv_log(
                csv_nan,
                time="t",
                state="q_0",
                action="cmd_0",
                reward="r",
                drop_nan=True,
                resample_irregular=True,
                warnings_out=drop_warnings,
            )
        self.assertTrue(caught)
        codes_drop = {w["code"] for w in drop_warnings}
        self.assertIn("nan_timestamp_dropped", codes_drop)
        self.assertIn("nan_dropped", codes_drop)
        self.assertAlmostEqual(dt_drop, 0.15)
        self.assertEqual(len(run_drop.frames), 2)

        # ffill_nan=True drops leading NaN row + bad time row, fills middle NaNs
        ffill_warnings = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            run_ffill, dt_ffill = csv_log(
                csv_nan,
                time="t",
                state="q_0",
                action="cmd_0",
                reward="r",
                ffill_nan=True,
                warnings_out=ffill_warnings,
            )
        codes_ffill = {w["code"] for w in ffill_warnings}
        self.assertEqual(codes_ffill, {"nan_timestamp_dropped", "leading_nan_dropped", "nan_filled"})
        self.assertAlmostEqual(dt_ffill, 0.05)
        self.assertEqual(len(run_ffill.frames), 4)
        # t=0.10: q_0 ffilled from 1.0, r ffilled from 1.0
        self.assertAlmostEqual(run_ffill.frames[1][1], 1.0)
        self.assertAlmostEqual(run_ffill.frames[1][0], 1.0)
        # t=0.15: cmd_0 ffilled from 3.0
        self.assertAlmostEqual(run_ffill.frames[2][2], 3.0)

    def test_ffill_does_not_leak_across_episodes(self):
        csv_ep = self.root / "multi_ep.csv"
        csv_ep.write_text(
            "t,ep,q_0,cmd_0\n"
            "0.0,0,1.0,2.0\n"
            "0.1,0,2.0,3.0\n"
            "0.0,1,nan,4.0\n"  # leading NaN in episode 1 must NOT borrow from episode 0
            "0.1,1,5.0,6.0\n"
            "0.2,1,nan,7.0\n",
            encoding="utf8",
        )
        warns = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            runs = tabular(
                csv_ep,
                time="t",
                state="q_0",
                action="cmd_0",
                episode="ep",
                nan_policy="ffill",
                warnings_out=warns,
            )
        self.assertEqual(len(runs), 2)
        ep1_run, ep1_dt = runs[1]
        self.assertAlmostEqual(ep1_dt, 0.1)
        self.assertEqual(len(ep1_run.frames), 2)
        self.assertAlmostEqual(ep1_run.frames[0][1], 5.0)
        self.assertAlmostEqual(ep1_run.frames[1][1], 5.0)
        self.assertIn("leading_nan_dropped", [w["code"] for w in warns])

    def test_ros_topics_nan_policy_resampling_and_late_tf_warning(self):
        ms = 10**6
        events = [
            (0, "/joint_states", "JointState", SimpleNamespace(name=["j1"], position=[0.0], velocity=[], effort=[])),
            (0, "/cmd", "Float64MultiArray", SimpleNamespace(data=[1.0])),
            (0, "/tf", "TFMessage", _ns_tf(("base", (0.0, 0.0, 0.0), (0, 0, 0, 1)))),
            (50 * ms, "/joint_states", "JointState", SimpleNamespace(name=["j1"], position=[float("nan")], velocity=[], effort=[])),
            (150 * ms, "/joint_states", "JointState", SimpleNamespace(name=["j1"], position=[1.5], velocity=[], effort=[])),
            (150 * ms, "/tf", "TFMessage", _ns_tf(("late", (0.5, 0.0, 0.0), (0, 0, 0, 1)))),
            (200 * ms, "/joint_states", "JointState", SimpleNamespace(name=["j1"], position=[2.0], velocity=[], effort=[])),
        ]
        warns = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            run, dt = merge_topic_streams(
                events,
                state=["/joint_states:position", "/tf"],
                action="/cmd:data",
                nan_policy="ffill",
                resample_irregular=True,
                warnings_out=warns,
            )
        codes = {w["code"] for w in warns}
        self.assertIn("late_tf_frame_excluded", codes)
        self.assertIn("nan_filled", codes)
        self.assertTrue(run.resampled)
        self.assertEqual(run.resampling["target_dt"], dt)
        self.assertEqual(run.resampling["source_irregular"], True)

        # drop policy skips NaN clock message
        drop_warns = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            run_d, dt_d = merge_topic_streams(
                events,
                state=["/joint_states:position", "/tf"],
                action="/cmd:data",
                nan_policy="drop",
                dt=0.05,
                warnings_out=drop_warns,
            )
        self.assertIn("nan_dropped", {w["code"] for w in drop_warns})
        self.assertEqual(run_d.resampling["source_samples"], 3)
        self.assertAlmostEqual(dt_d, 0.05)

    def test_cli_tabular_end_to_end_warnings_and_diff_stat(self):
        csv_a = self.root / "base_ms.csv"
        csv_b = self.root / "cand_ms.csv"
        csv_a.write_text(
            "t_ms,q_0,cmd_0\n"
            "0,0.0,1.0\n"
            "20,nan,1.0\n"
            "45,0.45,2.0\n"
            "95,0.95,2.0\n"
            "120,1.2,3.0\n",
            encoding="utf8",
        )
        csv_b.write_text(
            "t_ms,q_0,cmd_0\n"
            "0,0.0,1.1\n"
            "25,0.3,1.1\n"
            "75,nan,2.1\n"
            "100,1.1,2.5\n"
            "125,1.4,3.1\n",
            encoding="utf8",
        )
        out = self.root / "paired.json"
        stdout, stderr = self._run_cli(
            "tabular",
            str(csv_a),
            str(csv_b),
            "-o",
            str(out),
            "--time",
            "t_ms",
            "--time-unit",
            "ms",
            "--state",
            "q_0",
            "--action",
            "cmd_0",
            "--resample-irregular",
            "--nan-policy",
            "ffill",
        )
        self.assertIn("paired episode", stdout)
        self.assertIn("warning [nan_filled]", stderr)
        payload = json.loads(out.read_text(encoding="utf8"))
        self.assertEqual(check(payload), [])
        self.assertEqual(payload[0]["runs"][0]["resampling"]["target_dt"], payload[0]["dt"])
        self.assertEqual(payload[0]["runs"][1]["resampling"]["target_dt"], payload[0]["dt"])

        diff_out, _ = self._run_cli("diff", str(out), "--stat")
        self.assertIn("base_ms", diff_out)
        self.assertIn("cand_ms", diff_out)

    @unittest.skipUnless(HAS_PYARROW, "logs extra")
    def test_parquet_time_unit_and_nan_policy(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq_path = self.root / "ms_nan.parquet"
        table = pa.table(
            {
                "t_ms": [0, 20, 40, 80],
                "q_0": [0.0, float("nan"), 0.4, 0.8],
                "cmd_0": [1.0, 1.0, 2.0, 2.0],
            }
        )
        pq.write_table(table, pq_path)
        warns = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            run, dt = parquet_log(
                pq_path,
                time="t_ms",
                state="q_0",
                action="cmd_0",
                time_unit="ms",
                resample_irregular=True,
                ffill_nan=True,
                warnings_out=warns,
            )
        self.assertAlmostEqual(dt, 0.02)
        self.assertTrue(run.resampled)
        self.assertIn("nan_filled", [w["code"] for w in warns])

    @unittest.skipUnless(HAS_PYARROW, "logs extra")
    def test_lerobot_fps_override_and_irregular_resampling(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        shard = self.root / "lerobot_irreg.parquet"
        dt_a = 0.03333333264226499
        # Regular float32 30 Hz shard without meta/info.json -> fps override snaps
        reg_shard = self.root / "lerobot_f32.parquet"
        pq.write_table(
            pa.table(
                {
                    "episode_index": [0, 0, 0],
                    "timestamp": [0.0, dt_a, 2 * dt_a],
                    "observation.state": [[0.0], [1.0], [2.0]],
                    "action": [[0.5], [0.5], [1.0]],
                }
            ),
            reg_shard,
        )
        _, snapped_dt = lerobot(reg_shard, 0, "ep0", fps=30.0, dt_tol=1e-5)
        self.assertEqual(snapped_dt, 1.0 / 30.0)
        _, unsnapped_dt = lerobot(reg_shard, 0, "ep0", fps=30.0, dt_tol=0.0)
        self.assertNotEqual(unsnapped_dt, 1.0 / 30.0)

        # Irregular shard opts into resampling and records metadata
        pq.write_table(
            pa.table(
                {
                    "episode_index": [0, 0, 0, 0],
                    "timestamp": [0.0, 0.05, 0.10, 0.25],
                    "observation.state": [[0.0], [1.0], [2.0], [5.0]],
                    "action": [[1.0], [2.0], [3.0], [4.0]],
                }
            ),
            shard,
        )
        with self.assertRaisesRegex(ValueError, "irregular"):
            lerobot(shard, 0, "ep0")
        run, dt = lerobot(shard, 0, "ep0", resample_irregular=True)
        self.assertAlmostEqual(dt, 0.05)
        self.assertTrue(run.resampled)
        self.assertEqual(run.resampling["source_samples"], 4)
        self.assertEqual(run.resampling["output_samples"], 6)
        self.assertTrue(run.resampling["source_irregular"])

    @unittest.skipUnless(
        importlib.util.find_spec("mcap_ros2") and importlib.util.find_spec("mcap"),
        "logs extra",
    )
    def test_ros2_mcap_adapter_fps_snapping_and_resampling(self):
        from mcap_ros2.writer import Writer

        ns = 10**9
        nominal_ns = round(ns / 30.0)
        # Slightly irregular log_times around 30 Hz
        offsets_ns = [0, nominal_ns, 2 * nominal_ns, 5 * nominal_ns]
        mcap_path = self.root / "irreg.mcap"
        with mcap_path.open("wb") as fh:
            writer = Writer(fh)
            schema = writer.register_msgdef(
                "sensor_msgs/msg/JointState",
                "string[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n",
            )
            for i, t_ns in enumerate(offsets_ns):
                writer.write_message(
                    topic="/joint_states",
                    schema=schema,
                    message={
                        "name": ["j1"],
                        "position": [float(i)],
                        "velocity": [0.0],
                        "effort": [float(i) * 10.0],
                    },
                    log_time=t_ns,
                    publish_time=t_ns,
                )
            writer.finish()

        with self.assertRaisesRegex(ValueError, "irregular"):
            ros2_mcap(mcap_path, "ros")

        run, dt = ros2_mcap(mcap_path, "ros", resample_irregular=True, fps=30.0)
        self.assertEqual(dt, 1.0 / 30.0)
        self.assertTrue(run.resampled)
        self.assertEqual(run.resampling["target_dt"], 1.0 / 30.0)
        self.assertEqual(run.resampling["source_irregular"], True)

        # Also verify Ros2McapAdapter.load directly
        adapter_run, adapter_dt = get_adapter("ros2_mcap").load(
            mcap_path,
            EpisodeRef(id="/joint_states", meta={"topic": "/joint_states"}),
            dt=0.05,
        )
        self.assertEqual(adapter_dt, 0.05)
        self.assertEqual(adapter_run.resampling["target_dt"], 0.05)


if __name__ == "__main__":
    unittest.main()


class TestTimeUnitsWithClockAlignment(unittest.TestCase):
    """Millisecond logs keep absolute start times for time_origin and --clock shared."""

    def _write(self, root, name, start_ms, values):
        lines = ["ts,x,u"] + [
            f"{start_ms + 100 * i},{v},{i % 2}" for i, v in enumerate(values)
        ]
        path = root / name
        path.write_text("\n".join(lines) + "\n", encoding="utf8")
        return path

    def test_ms_logs_shared_and_relative_clock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._write(root, "a.csv", 1000, [0, 1, 2, 3, 4])
            b = self._write(root, "b.csv", 1150, [1.5, 2.5, 3.5, 4.5, 5.5])
            common = dict(time="ts", time_unit="ms", state="x", action="u")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shared = convert_tabular([a, b], root / "s.json", clock="shared", **common)[0]
                relative = convert_tabular([a, b], root / "r.json", **common)[0]
            ca = shared["clock_alignment"]
            self.assertEqual(ca["mode"], "shared")
            self.assertAlmostEqual(ca["origin_a"], 1.0)
            self.assertAlmostEqual(ca["origin_b"], 1.15)
            self.assertAlmostEqual(ca["overlap_start"], 1.15)
            self.assertAlmostEqual(ca["overlap_end"], 1.4)
            xs = [[round(f[1], 6) for f in run["frames"]] for run in shared["runs"]]
            self.assertEqual(xs[0], [1.5, 2.5, 3.5])
            self.assertEqual(xs[0], xs[1])
            for run in shared["runs"]:
                self.assertIs(run["has_rewards"], False)
                self.assertEqual(run["resampling"]["output_samples"], 3)
            self.assertEqual(relative["clock_alignment"]["mode"], "relative")
            self.assertAlmostEqual(relative["runs"][1]["time_origin"], 1.15)
            validate(shared)
            validate(relative)


class TestResampleKeepsFrameMetadata(unittest.TestCase):
    def test_resample_holds_images_and_keeps_run_metadata(self):
        from policydiff import Run, resample

        run = Run("cam", "Robot", has_rewards=False)
        for i in range(3):
            run.log({"q": float(i)}, {"u": 0.0}, jpeg=bytes([i + 1]) * 4)
        run.seed = 7
        out = resample(run, [0.0, 0.1, 0.2], dt=0.05)
        images = [f[-1] for f in out.frames]
        self.assertEqual(len(images), 5)
        self.assertEqual(images, [run.frames[i][-1] for i in (0, 0, 1, 1, 2)])
        self.assertFalse(out.has_rewards)
        self.assertEqual(out.seed, 7)
