import contextlib
import copy
import gzip
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from types import SimpleNamespace
from unittest.mock import patch

import policydiff
from policydiff import (
    Issue,
    PolicyRunner,
    Run,
    SB3Runner,
    __version__,
    check,
    check_pair,
    evaluate_runners,
    get_version,
    render_site,
    report,
    save,
    save_episodes,
    save_run,
)
from policydiff.adapters import (
    _ADAPTERS,
    Adapter,
    EpisodeRef,
    FieldMapping,
    MissingExtraError,
    UnitSpec,
    csv_log,
    _lerobot_feature_names,
    _lerobot_fps,
    _lerobot_info,
    _lerobot_interval,
    _lerobot_layout,
    detect_adapter,
    get_adapter,
    hdf5,
    hdf5_episodes,
    lerobot,
    lerobot_episodes,
    list_adapters,
    load_mapping,
    parquet_log,
    register_adapter,
    ros1_bag,
    ros2_db3,
    resample_samples,
    ros2_mcap,
    rosbag,
    ros2_mcap_topics,
    sb3,
    skeleton,
    tabular,
    tracking,
)
from policydiff.artifacts import (
    DEMO,
    check_timestamps,
    compare_weights,
    config_diff,
    onnx_interface,
    onnx_tensors,
    paired,
    validate,
)
from policydiff.cli import _parse_pyproject_version, _read_pyproject_version, main, read, render
from policydiff.ros_topics import (
    TopicSpec,
    extract_message,
    merge_topic_streams,
    normalize_msg_type,
    parse_field_spec,
    parse_mapping,
)
from policydiff.geometry import check_geometry


def _pyproject_version():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf8")
    try:
        import tomllib
    except ImportError:
        match = re.search(r'(?ms)^\[project\]\s.*?^version\s*=\s*"([^"]+)"', text)
        assert match is not None
        return match.group(1)
    return tomllib.loads(text)["project"]["version"]

FIXTURES = Path(__file__).parent / "fixtures"


def _make_episode(
    *,
    task="Reach",
    seed=0,
    dt=0.02,
    signals=None,
    frames_list=None,
    model=None,
    timestamps=None,
    alt_actions=None,
):
    signals = signals if signals is not None else [["shoulder", "elbow"], ["torque_0", "torque_1"]]
    if frames_list is None:
        n_vals = 1 + len(signals[0]) + len(signals[1])
        frames_list = [[[float(i + j) for j in range(n_vals)] + [None] for i in range(3)]]
    runs = []
    for idx, frames in enumerate(frames_list):
        run = {
            "name": f"run_{idx}",
            "source": "Simulation",
            "outcome": "Recorded",
            "score": sum(f[0] for f in frames if isinstance(f, list) and f and isinstance(f[0], (int, float))),
            "frames": frames,
        }
        if alt_actions is not None and idx < len(alt_actions) and alt_actions[idx] is not None:
            run["alt_actions"] = alt_actions[idx]
        runs.append(run)
    ep = {
        "task": task,
        "signals": signals,
        "seed": seed,
        "dt": dt,
        "runs": runs,
    }
    if model is not None:
        ep["model"] = model
    if timestamps is not None:
        ep["timestamps"] = timestamps
    return ep


def _make_model(frames_count=3):
    model = {
        "actionUnit": None,
        "geoms": [{"body": 1, "kind": "box", "size": [0.1, 0.1, 0.1], "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "color": [1, 1, 1, 1]}],
        "meshes": {},
        "joints": [{"name": "shoulder", "body": 1, "unit": "rad", "column": 0}],
        "bodies": 2,
        "parents": [0, 0],
        "attribution": None,
    }
    motion = {
        "poses": [[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]] for _ in range(frames_count)],
        "qpos": [[0.0, 0.1] for _ in range(frames_count)],
    }
    return model, motion


class ValidationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_doctor(self, *args, as_json=False):
        stdout = io.StringIO()
        argv = ["policydiff", "doctor", *map(str, args)]
        if as_json:
            argv.append("--json")
        with (
            patch("sys.argv", argv),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                status = main()
            except SystemExit as exc:
                status = exc.code
        out = stdout.getvalue()
        return status, (json.loads(out) if as_json else out)

    def test_valid_episodes_and_issue_structure(self):
        ep = _make_episode()
        self.assertEqual(check(ep), [])
        self.assertEqual(check([ep]), [])
        validate(ep)
        issue = Issue("dt_mismatch", "error", "dt", "dt differs", {"op": "resample", "dt": 0.02})
        self.assertEqual(
            issue.to_dict(),
            {
                "code": "dt_mismatch",
                "severity": "error",
                "location": "dt",
                "message": "dt differs",
                "fix": {"op": "resample", "dt": 0.02},
            },
        )

    def test_single_episode_collects_every_problem(self):
        ep = _make_episode(
            seed="not-an-int",
            dt=-0.5,
            frames_list=[[[1.0, float("nan"), 2.0, 3.0, 4.0, 123]]],
        )
        ep["runs"][0]["frames"].append([1.0, 2.0])  # width mismatch on frame 1
        ep["runs"][0]["score"] = float("inf")
        ep["runs"][0]["name"] = 42
        ep["runs"][0]["alt_actions"] = [[0.1], [float("nan"), 0.2], [0.1, 0.2]]  # length, width, non-finite
        ep["timestamps"] = [0.0, 0.01, 0.2]  # length mismatch + irregular

        issues = check(ep)
        codes = {i.code for i in issues}
        self.assertTrue(
            {
                "invalid_seed",
                "invalid_dt",
                "invalid_run_metadata",
                "invalid_score",
                "non_finite_value",
                "invalid_image",
                "frame_width_mismatch",
                "alt_actions_length_mismatch",
                "alt_actions_width_mismatch",
                "alt_actions_non_finite",
                "timestamps_length_mismatch",
                "irregular_timestamps",
            }.issubset(codes),
            f"Missing expected codes; got {codes}",
        )
        # validate() still raises ValueError on first error
        with self.assertRaises(ValueError):
            validate(ep)

    def test_too_few_frames_and_frame_errors(self):
        ep = _make_episode(frames_list=[[[1.0, 0.0, 0.0, 0.0, 0.0, None]]])
        issues = check(ep)
        self.assertEqual([i.code for i in issues], ["too_few_frames"])

        # Hopper format allows None in cols 15..17, rejects NaN elsewhere
        hopper_row = [0.0] * 35
        hopper_row[15:18] = [None, None, None]
        hopper_ep = {
            "seed": 1,
            "dt": 0.008,
            "runs": [
                {"name": "A", "source": "Sim", "outcome": "OK", "score": 0.0, "frames": [list(hopper_row), list(hopper_row)]}
            ],
        }
        self.assertEqual(check(hopper_ep), [])
        hopper_ep["runs"][0]["frames"][1][5] = float("inf")
        hopper_ep["runs"][0]["frames"][1].pop()
        codes = {i.code for i in check(hopper_ep)}
        self.assertEqual(codes, {"frame_width_mismatch", "non_finite_value"})

    def test_signals_and_metadata_validation(self):
        ep = _make_episode(task=123, signals=[["a", "a", ""], []])
        codes = {i.code for i in check(ep)}
        self.assertIn("invalid_task", codes)
        self.assertIn("duplicate_signal_name", codes)
        self.assertIn("invalid_signal_name", codes)
        self.assertIn("invalid_signals", codes)

        self.assertEqual([i.code for i in check([])], ["empty_trace"])
        self.assertEqual([i.code for i in check("bad")], ["invalid_episode"])

        ep_bad_runs = _make_episode()
        ep_bad_runs["runs"] = []
        self.assertEqual([i.code for i in check(ep_bad_runs)], ["invalid_runs"])

        # Duplicate key and inconsistent run counts in episode list
        e1 = _make_episode(seed=5)
        e2 = _make_episode(seed=5, frames_list=[e1["runs"][0]["frames"], e1["runs"][0]["frames"]])
        codes = {i.code for i in check([e1, e2])}
        self.assertIn("duplicate_episode_key", codes)
        self.assertIn("inconsistent_run_count", codes)

    def test_timestamps_validation_and_fix_hints(self):
        # Regular timestamps matching dt -> clean
        self.assertEqual(check_timestamps([0.0, 0.02, 0.04, 0.06], dt=0.02, expected_len=4), [])

        # Irregular timestamps -> resample fix hint
        issues = check_timestamps([0.0, 0.02, 0.021, 0.10], dt=0.02, expected_len=4)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, "irregular_timestamps")
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.02})

        # Irregular timestamps without declared dt infers median step
        issues = check_timestamps([0.0, 0.05, 0.10, 0.25, 0.30])
        self.assertEqual(issues[0].code, "irregular_timestamps")
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.05})

        # Non-monotonic timestamps
        issues = check_timestamps([0.0, 0.04, 0.02, 0.06], dt=0.02)
        self.assertEqual(issues[0].code, "irregular_timestamps")
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.02})

        # Regular timestamps contradicting declared dt
        issues = check_timestamps([0.0, 0.05, 0.10], dt=0.02, expected_len=3)
        self.assertEqual(issues[0].code, "dt_mismatch")
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.02})

        # Non-finite timestamp
        issues = check_timestamps([0.0, float("nan"), 0.04])
        self.assertEqual(issues[0].code, "invalid_timestamps")

        # Run-level timestamps checked via check(ep)
        ep = _make_episode()
        ep["runs"][0]["timestamps"] = [0.0, 0.02, 0.10]
        issues = check(ep)
        self.assertEqual([i.code for i in issues], ["irregular_timestamps"])
        self.assertEqual(issues[0].location, "runs[0].timestamps")
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.02})

        # Out-of-range dt with valid timestamps suggests inferred dt
        ep_bad_dt = _make_episode(dt=0)
        ep_bad_dt["runs"][0]["timestamps"] = [0.0, 0.04, 0.08]
        issues = check(ep_bad_dt)
        self.assertEqual([i.code for i in issues], ["invalid_dt"])
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.04})

        # Booleans are rejected as seed/dt/frame values
        ep_bool = _make_episode(seed=True, dt=False)
        ep_bool["runs"][0]["frames"][0][1] = True
        codes = {i.code for i in check(ep_bool)}
        self.assertEqual(codes, {"invalid_seed", "invalid_dt", "non_finite_value"})

    def test_alt_actions_validation(self):
        # Optional: omitted is valid
        ep = _make_episode()
        self.assertEqual(check(ep), [])

        # Valid alt_actions matching frames and action count
        ep_ok = _make_episode(alt_actions=[[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
        self.assertEqual(check(ep_ok), [])

        # Non-list alt_actions
        ep_bad = _make_episode()
        ep_bad["runs"][0]["alt_actions"] = "nope"
        self.assertEqual([i.code for i in check(ep_bad)], ["invalid_alt_actions"])

        # Wrong length, wrong inner width, non-finite entry
        ep_multi = _make_episode(alt_actions=[[[0.1], [0.2, float("inf")]]])
        codes = {i.code for i in check(ep_multi)}
        self.assertEqual(
            codes,
            {"alt_actions_length_mismatch", "alt_actions_width_mismatch", "alt_actions_non_finite"},
        )

    def test_same_input_validation_and_agreement(self):
        # Valid episode-level same_input including null entries
        ep = _make_episode()
        ep["same_input"] = [[0.1, 0.2], None, [0.5, 0.6]]
        self.assertEqual(check(ep), [])

        # Matching same_input and runs[0].alt_actions is valid
        ep["runs"][0]["alt_actions"] = [[0.1, 0.2], None, [0.5, 0.6]]
        self.assertEqual(check(ep), [])

        # Conflicting same_input and runs[0].alt_actions fails
        ep_conflict = copy.deepcopy(ep)
        ep_conflict["runs"][0]["alt_actions"][0] = [0.9, 0.2]
        self.assertEqual([i.code for i in check(ep_conflict)], ["same_input_mismatch"])

        # Invalid same_input values (non-list, null, wrong length, wrong width, non-finite, bool)
        for bad in (
            None,
            "bad",
            [[0.1, 0.2]],
            [[0.1], [0.2, 0.3], [0.4, 0.5]],
            [[float("nan"), 0.2], [0.3, 0.4], [0.5, 0.6]],
            [[True, 0.2], [0.3, 0.4], [0.5, 0.6]],
        ):
            ep_bad = _make_episode()
            ep_bad["same_input"] = bad
            self.assertEqual([i.code for i in check(ep_bad)], ["invalid_same_input"])

        # Legacy Hopper episodes reject generic same_input / alt_actions fields
        hopper_row = [0.0] * 35
        hopper = {
            "seed": 1,
            "dt": 0.008,
            "runs": [
                {
                    "name": "A",
                    "source": "Sim",
                    "outcome": "Recorded",
                    "score": 0.0,
                    "frames": [hopper_row[:], hopper_row[:]],
                    "alt_actions": [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
                }
            ],
            "same_input": [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
        }
        self.assertEqual(
            {i.code for i in check(hopper)},
            {"invalid_same_input", "invalid_alt_actions"},
        )

    @unittest.skipUnless(importlib.util.find_spec("jsonschema"), "requires schema extra")
    def test_evaluate_runners_same_input_and_timestamps_match_schema(self):
        import jsonschema

        schema_path = Path(__file__).resolve().parents[1] / "docs" / "format.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)

        class TinyEnv:
            dt = 0.05

            def reset(self, seed=None):
                self.t = 0
                self.obs = [float(seed or 0), 0.5]
                return list(self.obs), {}

            def step(self, action):
                self.t += 1
                self.obs = [self.obs[0] + float(action[0]), float(self.t)]
                return list(self.obs), 1.0, self.t >= 4, False, {}

        episodes = evaluate_runners(
            TinyEnv(),
            lambda obs: [obs[0] * 0.1, -0.2],
            lambda obs: [obs[0] * 0.1 + 0.5, 0.3],
            seeds=[1, 2],
            steps=4,
            task="SchemaCheck",
            same_input=True,
        )
        validator.validate(episodes)
        self.assertEqual(check(episodes), [])

        # Nullable same_input and episode/run timestamps match schema and artifacts.check().
        with_ts = copy.deepcopy(episodes[0])
        with_ts["same_input"][1] = None
        with_ts["timestamps"] = [0.0, 0.05, 0.10, 0.15]
        with_ts["runs"][0]["timestamps"] = [0.0, 0.05, 0.10, 0.15]
        with_ts["runs"][1]["timestamps"] = [0.0, 0.05, 0.10, 0.15]
        validator.validate([with_ts])
        self.assertEqual(check(with_ts), [])

        # Legacy Hopper episode with timestamps matches schema and artifacts.check().
        hopper_row = [0.0] * 35
        hopper_ts = {
            "format": 1,
            "seed": 3,
            "dt": 0.008,
            "timestamps": [0.0, 0.008],
            "runs": [
                {
                    "name": "A",
                    "source": "Sim",
                    "outcome": "Recorded",
                    "score": 0.0,
                    "frames": [hopper_row[:], hopper_row[:]],
                    "timestamps": [0.0, 0.008],
                }
            ],
        }
        validator.validate([hopper_ts])
        self.assertEqual(check(hopper_ts), [])

        # Legacy Hopper with same_input fails JSON Schema as well as artifacts.check().
        hopper_bad = copy.deepcopy(hopper_ts)
        hopper_bad["same_input"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate([hopper_bad])

        # has_rewards boolean accepted on both generic and legacy Hopper runs; non-bool rejected.
        generic_unscored = copy.deepcopy(episodes[0])
        generic_unscored["runs"][0]["has_rewards"] = False
        generic_unscored["runs"][1]["has_rewards"] = True
        validator.validate([generic_unscored])
        self.assertEqual(check(generic_unscored), [])

        hopper_unscored = copy.deepcopy(hopper_ts)
        hopper_unscored["runs"][0]["has_rewards"] = False
        validator.validate([hopper_unscored])
        self.assertEqual(check(hopper_unscored), [])

        for bad_val in ("false", 0, None):
            bad_gen = copy.deepcopy(episodes[0])
            bad_gen["runs"][0]["has_rewards"] = bad_val
            with self.assertRaises(jsonschema.ValidationError):
                validator.validate([bad_gen])
            self.assertEqual([i.code for i in check(bad_gen)], ["invalid_has_rewards"])

            bad_hop = copy.deepcopy(hopper_ts)
            bad_hop["runs"][0]["has_rewards"] = bad_val
            with self.assertRaises(jsonschema.ValidationError):
                validator.validate([bad_hop])
            self.assertEqual([i.code for i in check(bad_hop)], ["invalid_has_rewards"])

    def test_has_rewards_validation_and_helper(self):
        from policydiff.artifacts import episode_has_rewards

        ep = _make_episode(frames_list=[
            [[0.0, 0.0, 0.0, 0.0, 0.0, None], [0.0, 1.0, 0.0, 0.0, 0.0, None]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, None], [0.0, 0.0, 0.0, 0.0, 0.0, None]],
        ])
        self.assertTrue(episode_has_rewards(ep))
        ep["runs"][0]["has_rewards"] = True
        ep["runs"][1]["has_rewards"] = True
        self.assertTrue(episode_has_rewards(ep))
        self.assertEqual(check(ep), [])

        ep_first = copy.deepcopy(ep)
        ep_first["runs"][0]["has_rewards"] = False
        self.assertFalse(episode_has_rewards(ep_first))
        self.assertEqual(check(ep_first), [])

        ep_second = copy.deepcopy(ep)
        ep_second["runs"][1]["has_rewards"] = False
        self.assertFalse(episode_has_rewards(ep_second))
        self.assertEqual(check(ep_second), [])

        for bad_val in (None, 0, 1, "false", []):
            bad = copy.deepcopy(ep)
            bad["runs"][0]["has_rewards"] = bad_val
            self.assertEqual([i.code for i in check(bad)], ["invalid_has_rewards"])

        with self.assertRaises(ValueError):
            Run("bad", has_rewards="no")

    def test_geometry_validation_collects_all_issues(self):
        model, motion = _make_model(frames_count=3)
        ep = _make_episode(model=model)
        ep["runs"][0]["motion"] = motion
        self.assertEqual(check(ep), [])
        check_geometry(ep)

        # Break multiple geometry invariants simultaneously
        bad = copy.deepcopy(ep)
        bad["model"]["parents"] = [0, 1]  # invalid hierarchy
        bad["model"]["geoms"][0]["body"] = 99  # invalid body index
        bad["model"]["joints"][0]["unit"] = "deg"  # invalid joint descriptor
        bad["runs"][0]["motion"]["poses"].pop()  # pose count mismatch
        bad["runs"][0]["motion"]["poses"][0][0] = [0.0, 0.0]  # invalid pose width
        bad["runs"][0]["motion"]["qpos"][0] = [float("nan")]  # invalid qpos

        codes = {i.code for i in check(bad)}
        self.assertTrue(
            {
                "geometry_invalid_hierarchy",
                "geometry_invalid_body_index",
                "geometry_invalid_joint",
                "geometry_pose_count_mismatch",
                "geometry_invalid_pose",
                "geometry_invalid_qpos",
            }.issubset(codes),
            f"Missing geometry codes; got {codes}",
        )
        with self.assertRaises(ValueError):
            check_geometry(bad)

        # Missing motion when model is attached
        no_motion = copy.deepcopy(ep)
        del no_motion["runs"][0]["motion"]
        self.assertEqual([i.code for i in check(no_motion)], ["geometry_missing_motion"])

    def test_check_pair_dt_signals_keys_geometry_and_lag(self):
        model_a, motion_a = _make_model(frames_count=3)
        model_b, motion_b = _make_model(frames_count=3)
        a = _make_episode(model=model_a)
        a["runs"][0]["motion"] = motion_a
        b = _make_episode(model=model_b)
        b["runs"][0]["motion"] = motion_b
        self.assertEqual(check_pair(a, b), [])

        # dt mismatch -> resample fix
        b_dt = copy.deepcopy(b)
        b_dt["dt"] = 0.05
        issues = check_pair(a, b_dt)
        self.assertEqual([i.code for i in issues], ["dt_mismatch"])
        self.assertEqual(issues[0].fix, {"op": "resample", "dt": 0.02})

        # Signal order mismatch -> reorder fix
        b_ord = copy.deepcopy(b)
        b_ord["signals"] = [["elbow", "shoulder"], ["torque_0", "torque_1"]]
        issues = check_pair(a, b_ord)
        self.assertEqual([i.code for i in issues], ["signal_order_mismatch"])
        self.assertEqual(issues[0].fix, {"op": "reorder"})

        # Signal close name mismatch -> fuzzy rename fix
        b_ren = copy.deepcopy(b)
        b_ren["signals"] = [["sholder", "elbow"], ["torque_0", "torque1"]]
        issues = check_pair(a, b_ren)
        self.assertEqual([i.code for i in issues], ["signal_name_mismatch", "signal_name_mismatch"])
        self.assertEqual(issues[0].fix, {"op": "rename", "from": "sholder", "to": "shoulder"})
        self.assertEqual(issues[1].fix, {"op": "rename", "from": "torque1", "to": "torque_1"})

        # Both rename AND reorder needed
        b_both = copy.deepcopy(b)
        b_both["signals"] = [["elbow", "sholder"], ["torque_0", "torque_1"]]
        issues = check_pair(a, b_both)
        self.assertEqual([i.code for i in issues], ["signal_name_mismatch", "signal_order_mismatch"])
        self.assertEqual(issues[0].fix, {"op": "rename", "from": "sholder", "to": "shoulder"})
        self.assertEqual(issues[1].fix, {"op": "reorder"})

        # Completely unrelated signal names -> no rename fix
        b_unrel = copy.deepcopy(b)
        b_unrel["signals"] = [["xyz", "abc"], ["torque_0", "torque_1"]]
        issues = check_pair(a, b_unrel)
        self.assertTrue(all(i.code == "signal_name_mismatch" and i.fix is None for i in issues))

        # Geometry mismatch
        b_geom = copy.deepcopy(b)
        b_geom["model"]["geoms"][0]["size"] = [0.2, 0.2, 0.2]
        issues = check_pair(a, b_geom)
        self.assertEqual([i.code for i in issues], ["geometry_mismatch"])

        # Time origin mismatch -> warning with align_lag fix
        a_ts = copy.deepcopy(a)
        b_ts = copy.deepcopy(b)
        a_ts["runs"][0]["timestamps"] = [0.0, 0.02, 0.04]
        b_ts["runs"][0]["timestamps"] = [0.10, 0.12, 0.14]
        issues = check_pair(a_ts, b_ts)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, "time_origin_mismatch")
        self.assertEqual(issues[0].severity, "warning")
        self.assertEqual(issues[0].fix, {"op": "align_lag"})

        # Unmatched (task, seed) keys in episode lists
        list_a = [_make_episode(seed=0), _make_episode(seed=1)]
        list_b = [_make_episode(seed=0), _make_episode(seed=2)]
        issues = check_pair(list_a, list_b)
        self.assertEqual([i.code for i in issues], ["unmatched_episode_key", "unmatched_episode_key"])

        # Generic vs Hopper format mismatch
        hopper_row = [0.0] * 35
        hopper_ep = {
            "seed": 0,
            "dt": 0.02,
            "runs": [
                {"name": "H", "source": "Sim", "outcome": "OK", "score": 0.0, "frames": [hopper_row, hopper_row]}
            ],
        }
        codes = {i.code for i in check_pair(_make_episode(seed=0), hopper_ep)}
        self.assertIn("format_mismatch", codes)

    def test_paired_backwards_compatibility(self):
        left = self.root / "left.json"
        right = self.root / "right.json"
        ep_a = _make_episode(seed=0)
        ep_b = _make_episode(seed=0)
        # Warnings-only (time origin offset) should NOT raise in paired()
        ep_a["runs"][0]["timestamps"] = [0.0, 0.02, 0.04]
        ep_b["runs"][0]["timestamps"] = [0.10, 0.12, 0.14]
        left.write_text(json.dumps([ep_a]))
        right.write_text(json.dumps([ep_b]))
        merged = paired([left, right])
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]["runs"]), 2)

        # Error-severity issue raises ValueError in paired()
        ep_b["dt"] = 0.05
        right.write_text(json.dumps([ep_b]))
        with self.assertRaises(ValueError):
            paired([left, right])

    def test_doctor_cli_single_pair_json_and_warnings(self):
        # Single bad file reports multiple issues in both text and JSON
        bad_file = self.root / "bad.json"
        ep = _make_episode(dt=0.02)
        ep["runs"][0]["frames"][0].pop()
        ep["runs"][0]["alt_actions"] = [[0.1]]
        bad_file.write_text(json.dumps([ep]))

        status, text = self.run_doctor(bad_file, as_json=False)
        self.assertEqual(status, 1)
        self.assertIn("frame_width_mismatch", text)
        self.assertIn("alt_actions_length_mismatch", text)
        self.assertIn("alt_actions_width_mismatch", text)
        self.assertIn("FAIL", text)

        status, payload = self.run_doctor(bad_file, as_json=True)
        self.assertEqual(status, 1)
        codes = {i["code"] for i in payload["issues"]}
        self.assertTrue(
            {"frame_width_mismatch", "alt_actions_length_mismatch", "alt_actions_width_mismatch"}.issubset(codes)
        )

        # Two files: pair mismatch with fix hints
        file_a = self.root / "a.json"
        file_b = self.root / "b.json"
        ep_a = _make_episode(seed=0, dt=0.02)
        ep_b = _make_episode(seed=0, dt=0.05, signals=[["sholder", "elbow"], ["torque_1", "torque_0"]])
        file_a.write_text(json.dumps([ep_a]))
        file_b.write_text(json.dumps([ep_b]))

        status, text = self.run_doctor(file_a, file_b, as_json=False)
        self.assertEqual(status, 1)
        self.assertIn("dt_mismatch", text)
        self.assertIn("signal_name_mismatch", text)
        self.assertIn("signal_order_mismatch", text)
        self.assertIn('"op": "resample"', text)
        self.assertIn('"op": "rename"', text)
        self.assertIn('"op": "reorder"', text)

        status, payload = self.run_doctor(file_a, file_b, as_json=True)
        self.assertEqual(status, 1)
        by_code = {i["code"]: i for i in payload["issues"]}
        self.assertEqual(by_code["dt_mismatch"]["fix"], {"op": "resample", "dt": 0.02})
        self.assertEqual(by_code["signal_name_mismatch"]["fix"], {"op": "rename", "from": "sholder", "to": "shoulder"})
        self.assertEqual(by_code["signal_order_mismatch"]["fix"], {"op": "reorder"})

        # Two files: warnings-only exits 0 and prints WARNING + fix
        ep_a_warn = _make_episode(seed=0, dt=0.02)
        ep_b_warn = _make_episode(seed=0, dt=0.02)
        ep_a_warn["runs"][0]["timestamps"] = [0.0, 0.02, 0.04]
        ep_b_warn["runs"][0]["timestamps"] = [0.20, 0.22, 0.24]
        file_a.write_text(json.dumps([ep_a_warn]))
        file_b.write_text(json.dumps([ep_b_warn]))

        status, text = self.run_doctor(file_a, file_b, as_json=False)
        self.assertEqual(status, 0)
        self.assertIn("WARNING [time_origin_mismatch]", text)
        self.assertIn('"op": "align_lag"', text)
        self.assertIn("PASS", text)

        status, payload = self.run_doctor(file_a, file_b, as_json=True)
        self.assertEqual(status, 0)
        self.assertEqual(payload["errors"], [])
        self.assertEqual(payload["issues"][0]["code"], "time_origin_mismatch")
        self.assertEqual(payload["issues"][0]["severity"], "warning")
        self.assertEqual(payload["issues"][0]["fix"], {"op": "align_lag"})

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "weights extra"
    )
    def test_doctor_json_reports_corrupt_safetensors(self):
        path = self.root / "corrupt.safetensors"
        path.write_bytes(b"not a safetensors checkpoint")
        status, payload = self.run_doctor(path, as_json=True)
        self.assertEqual(status, 1)
        self.assertTrue(payload["errors"])
        self.assertIn("Cannot read tensor checkpoint", payload["errors"][0])

    @unittest.skipUnless(
        importlib.util.find_spec("msgpack") and importlib.util.find_spec("ml_dtypes"),
        "requires the jax extra",
    )
    def test_doctor_json_reports_unknown_msgpack_dtype(self):
        import msgpack

        body = msgpack.packb(((3,), b"not_a_dtype", b"\x00" * 12), use_bin_type=True)
        path = self.root / "unknown.msgpack"
        path.write_bytes(
            msgpack.packb({"w": msgpack.ExtType(1, body)}, use_bin_type=True)
        )
        status, payload = self.run_doctor(path, as_json=True)
        self.assertEqual(status, 1)
        self.assertTrue(payload["errors"])
        self.assertIn("Unknown tensor dtype", payload["errors"][0])


class ArtifactInspectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_config_diff_distinguishes_nested_bool_and_int(self):
        changes = config_diff({"a": [True]}, {"a": [1]})
        self.assertEqual(changes[0]["status"], "changed")
        changes = config_diff({"a": {"b": [True, False]}}, {"a": {"b": [1, 0]}})
        self.assertEqual(changes[0]["path"], "/a/b")
        self.assertEqual(changes[0]["status"], "changed")
        self.assertEqual(config_diff({"a": [1, 2]}, {"a": [1, 2]}), [])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "analysis extra")
    def test_compare_weights_keeps_int64_precision(self):
        import numpy as np

        big = 2**53
        a = {"w": np.array([big], dtype=np.int64)}
        b = {"w": np.array([big + 1], dtype=np.int64)}
        row = compare_weights(a, b)[0]
        self.assertEqual(row["status"], "changed")
        self.assertEqual(row["l2"], 1.0)
        self.assertEqual(compare_weights(a, a)[0]["status"], "equal")

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "onnx extra")
    def test_onnx_constant_attributes_and_initializer_outputs(self):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper, save_model

        weight = numpy_helper.from_array(np.arange(3, dtype=np.float32), "weight")
        nodes = [
            helper.make_node("Constant", [], ["gain"], value_float=1.5),
            helper.make_node("Constant", [], ["gains"], value_floats=[1.0, 2.0]),
            helper.make_node("Constant", [], ["count"], value_int=7),
            helper.make_node("Constant", [], ["counts"], value_ints=[3, 4]),
        ]
        graph = helper.make_graph(
            nodes,
            "constants",
            [],
            [
                helper.make_tensor_value_info("gain", TensorProto.FLOAT, []),
                helper.make_tensor_value_info("gains", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("count", TensorProto.INT64, []),
                helper.make_tensor_value_info("counts", TensorProto.INT64, [2]),
                helper.make_tensor_value_info("weight", TensorProto.FLOAT, [3]),
            ],
            [weight],
        )
        model = helper.make_model(
            graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
        )
        path = self.root / "constants.onnx"
        save_model(model, str(path))

        tensors = onnx_tensors(path)
        self.assertEqual(float(tensors["gain"]), 1.5)
        np.testing.assert_array_equal(tensors["gains"], [1.0, 2.0])
        self.assertEqual(int(tensors["count"]), 7)
        np.testing.assert_array_equal(tensors["counts"], [3, 4])
        np.testing.assert_array_equal(tensors["weight"], [0, 1, 2])

        outputs = {row["name"]: row for row in onnx_interface(path)["outputs"].values()}
        self.assertIn("weight", outputs)
        self.assertTrue(outputs["weight"].get("initializer"))
        self.assertNotIn("initializer", outputs["gain"])

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "onnx extra",
    )
    def test_onnx_runner_ignores_initializer_backed_outputs(self):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper, save_model

        from policydiff import OnnxRunner

        w = numpy_helper.from_array(np.eye(3, 2, dtype=np.float32), "w")
        scale = numpy_helper.from_array(np.array([2.0, 0.5], dtype=np.float32), "scale")
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["obs", "w"], ["act"])],
            "policy_with_scale",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 3])],
            [
                helper.make_tensor_value_info("act", TensorProto.FLOAT, ["batch", 2]),
                helper.make_tensor_value_info("scale", TensorProto.FLOAT, [2]),
            ],
            [w, scale],
        )
        path = self.root / "policy_with_scale.onnx"
        save_model(
            helper.make_model(
                graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
            ),
            str(path),
        )

        outputs = {row["name"]: row for row in onnx_interface(path)["outputs"].values()}
        self.assertEqual(set(outputs), {"act", "scale"})
        self.assertTrue(outputs["scale"].get("initializer"))
        self.assertNotIn("initializer", outputs["act"])

        runner = OnnxRunner(path)
        self.assertEqual(runner.output_name, "act")
        np.testing.assert_allclose(runner([1.0, 2.0, 3.0]), [1.0, 2.0])
        explicit = OnnxRunner(path, output_name="scale")
        self.assertEqual(explicit.output_name, "scale")


class Features(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'test'
        self.a, self.b = Run('A'), Run('B','Hardware')
        for i in range(20):
            self.a.log({'q':i},{'u':i},1)
            self.b.log({'q':i-2},{'u':i},0)

    def test_version(self):
        expected = _pyproject_version()
        self.assertEqual(__version__, expected)
        self.assertEqual(get_version(), expected)

        with mock.patch(
            "policydiff.cli.importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError,
        ):
            self.assertEqual(get_version(), expected)

        with mock.patch(
            "policydiff.cli.importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError,
        ), mock.patch("policydiff.cli._read_pyproject_version", return_value=None):
            self.assertEqual(get_version(), "0.0.0+unknown")

        self.assertEqual(
            _parse_pyproject_version('[tool.other]\nversion = "9.9.9"\n[project]\nversion = "1.2.3" # comment\n'),
            "1.2.3",
        )
        self.assertIsNone(_read_pyproject_version(self.path / "missing.toml"))

        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["policydiff", "--version"]), contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main()
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(buf.getvalue().strip(), f"policydiff {expected}")

        proc = subprocess.run(
            [sys.executable, "-m", "policydiff", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertTrue(proc.stdout.strip().endswith(f" {expected}"), proc.stdout)

    def test_v1_validation(self):
        save(self.path, self.a, self.b, dt=.02)
        ep = json.loads(self.path.read_text())[0]
        run = ep["runs"][0]
        run["alt_actions"] = [None] * len(run["frames"])
        validate(ep)
        run["skeleton"] = {"parents": [-1, 1], "poses": []}
        ep["format"] = 2
        self.assertEqual({i.code for i in check(ep)}, {"invalid_skeleton", "unsupported_format"})

    def test_report(self):
        save(self.path,self.a,self.b,dt=.02, task='</script>')
        self.assertTrue(report(self.path)[0]['regression'])
        self.assertFalse(report(self.path,20)[0]['regression'])
        html=render(self.path)
        self.assertIn(r'\u003c/script>',html)
        self.assertIn('id="dropOverlay"',html)
        self.assertIn('role="status"',html)
        self.assertIn('aria-live="polite"',html)
        self.assertIn('id="privacyNotice"',html)
        self.assertIn('.json.gz',html)
        self.assertEqual(sum(r['regression'] for r in report()),1)

    def test_default_viewer_keeps_recording_links(self):
        import threading
        from http.server import ThreadingHTTPServer
        from urllib.request import urlopen
        from unittest.mock import patch
        from policydiff.cli import _viewer_handler

        handler = _viewer_handler("react", classic=True)
        handler.log_message = lambda *args: None
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with patch("policydiff.cli.render", return_value="classic"):
                    for path, expected in (("/", b"react"), ("/classic", b"classic"),
                                           ("/?url=recording.json", b"classic")):
                        with urlopen(f"http://127.0.0.1:{server.server_port}{path}") as resp:
                            self.assertEqual(resp.read(), expected)
            finally:
                server.shutdown()

    def test_viewer_server_query_params(self):
        import threading
        from http.server import ThreadingHTTPServer
        from urllib.error import HTTPError
        from urllib.request import urlopen
        from policydiff.cli import _viewer_handler

        handler=_viewer_handler('<html>ok</html>')
        handler.log_message=lambda *args:None
        server=ThreadingHTTPServer(('127.0.0.1',0),handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base=f'http://127.0.0.1:{server.server_port}'
        with urlopen(f'{base}/?url=https://example.com/pair.json.gz') as resp:
            self.assertEqual(resp.status,200)
            self.assertEqual(resp.read().decode(),'<html>ok</html>')
        with urlopen(f'{base}/index.html?url=https://example.com/pair.json') as resp:
            self.assertEqual(resp.status,200)
        with self.assertRaises(HTTPError) as ctx:
            urlopen(f'{base}/missing')
        self.assertEqual(ctx.exception.code,404)

    def test_render_default_byte_compatible(self):
        root = Path(policydiff.__file__).parent
        html = (root / "index.html").read_text(encoding="utf8")
        demo = (root / "episodes.json").read_text(encoding="utf8")
        js = (root / "app.js").read_text(encoding="utf8")
        vendor = (root / "three.min.js").read_text(encoding="utf8")
        license_text = (root / "three-LICENSE.txt").read_text(encoding="utf8")
        viewer = (root / "viewer3d.js").read_text(encoding="utf8")
        bundled_js = (
            "/*"
            + license_text
            + "*/\n"
            + vendor
            + "\n;"
            + js.replace("// MODEL_VIEW", viewer)
        )
        arm = gzip.decompress((root / "arm.json.gz").read_bytes()).decode()

        expected_default = html.replace(
            '<script src="app.js"></script>', "<script>" + bundled_js + "</script>"
        ).replace(
            "DATA_HERE",
            demo + ";const armDemo=" + arm.replace("<", r"\u003c") + ";const initial=null",
            1,
        )
        self.assertEqual(render(), expected_default)
        self.assertEqual(render(demos=True), expected_default)

        expected_arm = html.replace(
            '<script src="app.js"></script>', "<script>" + bundled_js + "</script>"
        ).replace(
            "DATA_HERE",
            demo + ";const armDemo=" + arm.replace("<", r"\u003c") + ";const initial=armDemo",
            1,
        )
        self.assertEqual(render(episodes="arm"), expected_arm)
        self.assertEqual(render(episodes="arm", demos=True), expected_arm)

        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        extra = json.dumps(read(self.path), allow_nan=False).replace("<", r"\u003c")
        expected_file = html.replace(
            '<script src="app.js"></script>', "<script>" + bundled_js + "</script>"
        ).replace(
            "DATA_HERE",
            demo + ";const armDemo=" + arm.replace("<", r"\u003c") + ";const initial=" + extra,
            1,
        )
        self.assertEqual(render(self.path), expected_file)
        self.assertEqual(render(self.path, demos=True), expected_file)

    def test_render_no_demos(self):
        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        full = render(self.path)
        slim = render(self.path, demos=False)
        self.assertLess(len(slim), 1_000_000)
        self.assertGreater(len(full) - len(slim), 6_000_000)
        self.assertIn("const demo=null;const armDemo=null;const initial=[", slim)
        self.assertNotIn("shoulder_pan_joint", slim)
        self.assertIn('"task": "Reach"', slim)

        empty = render(demos=False)
        self.assertIn("const demo=null;const armDemo=null;const initial=null;", empty)
        self.assertNotIn("shoulder_pan_joint", empty)

        with self.assertRaises(ValueError):
            render(episodes="arm", demos=False)

    def test_gzip_save_helpers_and_render_inputs(self):
        base = self.path.parent
        plain = base / "plain.json"
        save(plain, self.a, self.b, dt=0.02, task="Reach")
        expected = json.loads(plain.read_text(encoding="utf8"))

        for name, writer in [
            (
                "save.json.gz",
                lambda p: save(p, self.a, self.b, dt=0.02, task="Reach"),
            ),
            ("episodes.json.gz", lambda p: save_episodes(p, expected)),
        ]:
            path = base / name
            writer(path)
            raw = path.read_bytes()
            self.assertTrue(raw.startswith(b"\x1f\x8b"), name)
            self.assertEqual(
                json.loads(gzip.decompress(raw).decode("utf8")), expected
            )
            self.assertEqual(read(path), expected)
            self.assertIn('"Reach"', render(path, demos=False))

        single = base / "single.json.gz"
        save_run(single, self.a, dt=0.02, seed=4, task="Reach")
        raw = single.read_bytes()
        self.assertTrue(raw.startswith(b"\x1f\x8b"))
        payload = json.loads(gzip.decompress(raw).decode("utf8"))
        self.assertEqual(payload[0]["seed"], 4)
        self.assertEqual(payload[0]["runs"][0]["name"], "A")
        validate(payload[0])

        site = base / "site_gz"
        render_site(site, path=base / "save.json.gz", demos=False)
        self.assertEqual(
            json.loads((site / "initial.json").read_text(encoding="utf8")),
            expected,
        )

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for JS unit checks")
    def test_viewer_javascript_validation_and_joint_picking(self):
        root = Path(policydiff.__file__).parent
        app = (root / "app.js").read_text(encoding="utf8")
        viewer = (root / "viewer3d.js").read_text(encoding="utf8")

        def extract(text, name):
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
            self.fail(f"unbalanced braces in {name}")

        script = "\n".join(
            [
                "const assert = require('assert');",
                extract(viewer, "validGeometry"),
                extract(viewer, "validGeometryUnsafe"),
                extract(viewer, "pickJoint"),
                extract(app, "validRig"),
                extract(app, "validAltActions"),
                extract(app, "sameAltActions"),
                extract(app, "genericSameInput"),
                extract(app, "validateEpisodes"),
                """
const clone = x => JSON.parse(JSON.stringify(x));
const model = {
  bodies: 2,
  parents: [0, 0],
  geoms: [{body: 1, kind: 'box', pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [1, 1, 1], color: [1, 1, 1, 1]}],
  meshes: {},
  joints: [{name: 'j', body: 1, unit: 'rad', column: 0}],
};
const pose = [0, 0, 0, 1, 0, 0, 0];
const motion = {poses: [[pose, pose], [pose, pose]], qpos: [[0], [0]]};
const run = {frames: [[], []], motion};
const valid = {signals: [['s'], ['a']], runs: [clone(run), clone(run)], model};
assert.strictEqual(validGeometry(valid), true);
assert.strictEqual(validGeometry(null), false);
for (const mutate of [
  g => { delete g.model.meshes; },
  g => { g.model.meshes = null; },
  g => { g.model.meshes = []; },
  g => { delete g.runs[0].motion; },
  g => { g.runs[0].motion = null; },
  g => { g.runs[0].motion = 'bad'; },
  g => { g.runs[0].motion = {}; },
  g => { g.runs[0].motion.poses = 'bad'; },
  g => { g.runs[0] = null; },
  // Regression: these used to throw TypeError instead of returning false.
  g => { g.model.geoms = [null]; },
  g => { g.model.joints = [null]; },
  g => { g.model.actionUnit = 'rad'; g.signals = [['s']]; },
  g => { g.model.actionUnit = 'rad'; g.signals = [['s'], null]; },
  g => { g.model.actionUnit = 'rad'; g.signals = 'bad'; },
  g => { g.model.meshes = {m: null}; },
  g => { g.runs[0].motion.poses = [null, null]; },
  g => { g.runs[0].motion.qpos = [null, null]; },
]) {
  const bad = clone(valid);
  mutate(bad);
  // The explicit guards must reject without relying on the try/catch wrapper.
  assert.doesNotThrow(() => validGeometryUnsafe(bad), mutate.toString());
  assert.strictEqual(validGeometryUnsafe(bad), false, mutate.toString());
  assert.strictEqual(validGeometry(bad), false, mutate.toString());
}
const withAction = clone(valid);
withAction.model.actionUnit = 'rad';
withAction.signals = [['s'], ['j']];
assert.strictEqual(validGeometry(withAction), true);
// Belt-and-suspenders: anything that slips past the guards still returns false.
const hostile = clone(valid);
Object.defineProperty(hostile.model, 'joints', {get() { throw new Error('boom'); }});
assert.strictEqual(validGeometry(hostile), false);
const joints = [{body: 1}, {body: 1}, {body: 2}];
const series = [
  {arr: [1, 5], max: 5},
  {arr: [2, 9], max: 9},
  {arr: [100], max: 100},
];
assert.strictEqual(pickJoint(joints, series, 1, 0), 1);
assert.strictEqual(pickJoint(joints, series, 1, 1), 1);
assert.strictEqual(pickJoint(joints, series, 3, 0), -1);
const tiedJoints = [{body: 1}, {body: 1}];
const tiedSeries = [
  {arr: [1, 7], max: 7},
  {arr: [3, 2], max: 7},
];
assert.strictEqual(pickJoint(tiedJoints, tiedSeries, 1, 0), 1);
assert.strictEqual(pickJoint(tiedJoints, tiedSeries, 1, 1), 0);
const row = Array(35).fill(0);
row[15] = row[16] = row[17] = null;
const longName = 'huggingface/org/checkpoint-' + 'x'.repeat(60);
assert.ok(longName.length > 60);
const legacyRun = {name: longName, source: 's', outcome: 'o', score: 1, frames: [row.slice(), row.slice()]};
const legacy = {seed: 0, dt: 0.1, runs: [legacyRun, {...legacyRun, name: 'B'}]};
assert.strictEqual(validateEpisodes([legacy])[0].runs[0].name, longName);
const genericRow = [1, 0, 0, null];
const genericRun = {name: 'A', source: 's', outcome: 'o', score: 1, frames: [genericRow.slice(), genericRow.slice()]};
const generic = {task: 'T', signals: [['state'], ['act']], seed: 0, dt: 0.1, runs: [genericRun, {...genericRun, name: 'B'}]};
assert.strictEqual(validateEpisodes([generic]).length, 1);
for (const signals of [[['', 'state'], ['act']], [['state'], ['']]]) {
  const bad = {...generic, signals};
  assert.throws(() => validateEpisodes([bad]), /Invalid trace/);
}
const genericSI = clone(generic);
genericSI.same_input = [[0.25], null];
assert.strictEqual(validateEpisodes([genericSI]).length, 1);
assert.deepStrictEqual(genericSameInput(genericSI), [[0.25], null]);
const genericAlt = clone(generic);
genericAlt.runs[0].alt_actions = [[0.5], null];
assert.strictEqual(validateEpisodes([genericAlt]).length, 1);
assert.deepStrictEqual(genericSameInput(genericAlt), [[0.5], null]);
const genericAllNull = clone(generic);
genericAllNull.runs[0].alt_actions = [null, null];
assert.strictEqual(validateEpisodes([genericAllNull]).length, 1);
assert.strictEqual(genericSameInput(genericAllNull), null);
const genericConflict = clone(genericSI);
genericConflict.runs[0].alt_actions = [[0.9], null];
assert.throws(() => validateEpisodes([genericConflict]), /Invalid trace/);
assert.strictEqual(genericSameInput(genericConflict), null);
const badSameInput = clone(generic);
badSameInput.same_input = [[0.1, 0.2], [0.3, 0.4]];
assert.throws(() => validateEpisodes([badSameInput]), /Invalid trace/);
console.log('js assertions ok');
""",
            ]
        )
        proc = subprocess.run(
            [shutil.which("node"), "-"],
            input=script,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("js assertions ok", proc.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for JS unit checks")
    def test_viewer_generic_same_input_and_inspect_peak_node_harness(self):
        import os

        root = Path(policydiff.__file__).parent
        app_path = root / "app.js"
        fixture_path = (
            Path(__file__).parent
            / "fixtures"
            / "format"
            / "valid"
            / "generic_with_skeleton_and_alt_actions.json"
        )
        harness = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const appSrc = fs.readFileSync(process.env.APP_JS, 'utf8');
const fixture = JSON.parse(fs.readFileSync(process.env.FIXTURE_JSON, 'utf8'));

function makeHarness(initialEpisodes, demoEpisodes = null) {
  const byId = new Map();
  class ClassList {
    constructor() { this.set = new Set(); }
    toggle(c, force) {
      if (force === undefined) { this.set.has(c) ? this.set.delete(c) : this.set.add(c); return this.set.has(c); }
      if (force) this.set.add(c); else this.set.delete(c);
      return !!force;
    }
    contains(c) { return this.set.has(c); }
  }
  class OptionEl {
    constructor(text, value) { this.textContent = String(text); this.value = String(value); this.disabled = false; }
  }
  class Element {
    constructor(tag = 'div', id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.className = '';
      this.classList = new ClassList();
      this.style = { setProperty() {} };
      this.dataset = {};
      this.children = [];
      this.options = [];
      this._value = '';
      this.textContent = '';
      this._innerHTML = '';
      this.hidden = false;
      this.disabled = false;
      this.checked = false;
      this.open = true;
      this.title = '';
      this.max = 0;
      this.width = 400;
      this.height = 200;
      this.clientWidth = 400;
      this.clientHeight = 200;
      this.parentElement = null;
      this.nextElementSibling = null;
      this.previousElementSibling = null;
      this.rows = [{ cells: [{}, {}, {}, {}] }];
      this.scrolled = false;
    }
    get value() { return this._value; }
    set value(v) { this._value = String(v); }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(v) {
      this._innerHTML = String(v);
      if (this.tagName === 'TABLE') this.rows = [{ cells: [{ textContent: '' }, { textContent: '' }, { textContent: '' }, { textContent: '' }] }];
    }
    add(opt) {
      this.options.push(opt);
      if (this.options.length === 1) this._value = opt.value;
    }
    replaceChildren(...items) {
      this.children = [];
      this.options = [];
      for (const it of items) {
        if (it instanceof OptionEl) this.add(it);
        else { it.parentElement = this; this.children.push(it); }
      }
    }
    append(...items) {
      for (const it of items) {
        it.parentElement = this;
        this.children.push(it);
        if (it.id) byId.set(it.id, it);
      }
    }
    insertAdjacentHTML() {}
    addEventListener() {}
    removeEventListener() {}
    scrollIntoView() { this.scrolled = true; }
    getBoundingClientRect() { return { width: 400, height: 200 }; }
    setAttribute() {}
    querySelector(sel) {
      if (sel === '[value=milestone]') return { disabled: false };
      if (sel === 'canvas') {
        if (!this._canvas) {
          this._canvas = new Element('canvas');
          this._canvas.nextElementSibling = new Element('div');
          this._canvas.parentElement = new Element('div');
          const status = new Element('span');
          this._canvas.parentElement.previousElementSibling = { querySelector: () => status };
        }
        return this._canvas;
      }
      if (sel === 'button') return new Element('button');
      if (sel === 'h2' || sel === 'small' || sel === '.status') return new Element('span');
      return new Element('div');
    }
    getContext() {
      return {
        setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
        stroke() {}, arc() {}, fill() {}, fillRect() {}, fillText() {}, setLineDash() {},
        save() {}, restore() {}, translate() {}, scale() {}, rotate() {}, roundRect() {},
        drawImage() {},
        createLinearGradient() { return { addColorStop() {} }; },
        createRadialGradient() { return { addColorStop() {} }; },
      };
    }
  }

  const ids = [
    'workspace', 'results', 'overlay', 'trail', 'changeRobot', 'signal', 'exportBtn',
    'evals', 'compare', 'env', 'sync', 'ms', 'msig', 'lanes', 'msTable', 'msSummary',
    'laneA', 'laneB', 'msCursor', 'seek', 'peakEpisode', 'seed', 'la', 'lb', 'type',
    'source', 'replay', 'state', 'actions', 'regress', 'views', 'split', 'marker',
    'finding', 'scope', 'plot', 'time', 'frame', 'tbl', 'note', 'play', 'rate', 'peak',
    'back', 'next', 'summary', 'runs', 'modal', 'heading', 'body', 'details',
    'importBtn', 'file', 'dropOverlay', 'dropStatus', 'diffReport', 'modelBar', 'heatPanel',
  ];
  for (const id of ids) {
    const tag = ['signal', 'sync', 'msig', 'seed', 'rate', 'peakEpisode'].includes(id)
      ? 'select' : id === 'tbl' || id === 'runs' || id === 'msTable'
      ? 'table' : id === 'plot' ? 'canvas' : 'div';
    const el = new Element(tag, id);
    if (id === 'rate') el.value = '1×';
    if (id === 'sync') el.value = 'time';
    if (id === 'results') el.hidden = true;
    byId.set(id, el);
  }
  byId.get('workspace').children = [byId.get('views'), byId.get('plot')];
  const h1 = new Element('h1');
  const body = new Element('body');
  const peakSections = initialEpisodes.map((_, i) => { const s = new Element('section', 'peak-' + i); s.hidden = i !== 0; return s; });

  const document = {
    title: '',
    body,
    getElementById(id) {
      if (!byId.has(id)) {
        const el = new Element(id.startsWith('c') ? 'canvas' : 'div', id);
        el.nextElementSibling = new Element('div');
        el.parentElement = new Element('div');
        el.parentElement.previousElementSibling = { querySelector: () => new Element('span') };
        byId.set(id, el);
      }
      return byId.get(id);
    },
    querySelector(sel) { return sel === 'h1' ? h1 : null; },
    querySelectorAll(sel) { return sel === '#diffReport section' ? peakSections : []; },
    createElement(tag) { return new Element(tag); },
  };
  // Track canvas id registration when layout() sets panel.querySelector('canvas').id = 'c'+k.
  const origQuerySelector = Element.prototype.querySelector;
  Element.prototype.querySelector = function(sel) {
    const res = origQuerySelector.call(this, sel);
    if (sel === 'canvas') {
      return new Proxy(res, {
        set(target, prop, val) {
          target[prop] = val;
          if (prop === 'id' && val) byId.set(val, target);
          return true;
        },
      });
    }
    return res;
  };

  const sandbox = {
    document,
    Option: OptionEl,
    URLSearchParams,
    location: { search: '', origin: 'http://localhost' },
    devicePixelRatio: 1,
    performance: { now: () => 0 },
    requestAnimationFrame() {},
    addEventListener() {},
    alert(msg) { throw new Error('unexpected alert: ' + msg); },
    demo: demoEpisodes,
    armDemo: null,
    initial: initialEpisodes,
    sources: {},
    modelView: { prepare() {}, release() {}, paint() { return false; }, updateHeat() {} },
    validGeometry: () => true,
    Math, Number, Array, Object, String, Boolean, JSON, Map, Set, WeakMap,
    Int32Array, Float32Array, Float64Array, Uint8Array, Promise, Error, RegExp, parseFloat,
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(appSrc, sandbox, { filename: 'app.js' });
  return { sandbox, $: (id) => document.getElementById(id) };
}

(async () => {
  // 1. Generic episode with canonical episode-level same_input and 2 action signals.
  const multiAction = [{
    format: 1,
    task: 'TwoAct',
    seed: 7,
    dt: 0.05,
    signals: [['Pos (m)', 'Vel (m/s)'], ['Motor 0 (Nm)', 'Motor 1 (Nm)']],
    runs: [
      {
        name: 'Base', source: 'Sim', outcome: 'Recorded', score: 1.0,
        frames: [
          [0.5, 0.0, 0.1, 0.2, -0.5, null],
          [0.5, 0.1, 0.2, 0.4, -0.2, null],
          [0.0, 0.2, 0.3, 0.6,  0.1, null],
        ],
      },
      {
        name: 'Cand', source: 'Sim', outcome: 'Recorded', score: 0.8,
        frames: [
          [0.4, 0.0, 0.1, 0.1, -0.4, null],
          [0.4, 0.2, 0.4, 0.1, -0.1, null],
          [0.0, 0.5, 0.5, 0.1,  0.0, null],
        ],
      },
    ],
    same_input: [
      [0.25, -0.5],
      [0.9,  -0.1],
      [0.6,   0.9],
    ],
  }];
  let h = makeHarness(multiAction);
  await Promise.resolve();
  assert.strictEqual(h.$('replay').disabled, false, 'generic same_input must enable #replay');
  // Simulate enabling non-time sync before calling inspectPeak(..., "replay", ...).
  h.sandbox.setSync('phase');
  assert.strictEqual(h.$('sync').value, 'phase');
  // Jump to Motor 1 (column 4 = 1 + 2 states + 1), peak at step 2 (|0.9 - 0.1| = 0.8).
  h.sandbox.inspectPeak(0, 'replay', 4, 2);
  assert.strictEqual(h.$('sync').value, 'time', 'replay mode resets warp sync to time');
  assert.strictEqual(h.$('replay').classList.contains('on'), true);
  assert.strictEqual(h.$('signal').value, '4');
  assert.strictEqual(h.$('seek').value, '2');
  const opts = h.$('signal').options.map(o => [o.value, o.disabled]);
  assert.deepStrictEqual(opts, [
    ['1', true], ['2', true], ['3', false], ['4', false], ['0', true],
  ], 'only generic action signals should be enabled in replay mode');
  assert.ok(h.$('finding').textContent.includes('0.800') && h.$('finding').textContent.includes('0.100 s'), h.$('finding').textContent);
  assert.ok(h.$('note').textContent.includes('Both actors on A'), h.$('note').textContent);
  assert.ok(h.$('tbl').innerHTML.includes('0.900'), h.$('tbl').innerHTML);
  assert.strictEqual(h.$('diffReport').open, false);
  assert.strictEqual(h.$('workspace').scrolled, true);

  // 2. Conformance fixture with per-run alt_actions containing a null frame.
  h = makeHarness(fixture);
  await Promise.resolve();
  assert.strictEqual(h.$('replay').disabled, false, 'alt_actions fixture must enable #replay');
  h.sandbox.inspectPeak(0, 'replay', 3, 0);
  assert.strictEqual(h.$('replay').classList.contains('on'), true);
  assert.strictEqual(h.$('signal').value, '3');
  assert.strictEqual(h.$('seek').value, '0');
  assert.ok(h.$('finding').textContent.includes('0.050') && h.$('finding').textContent.includes('0.000 s'), h.$('finding').textContent);
  assert.ok(h.$('tbl').innerHTML.includes('0.350'), h.$('tbl').innerHTML);
  // Frame 1 has alt_actions[1] === null -> table renders dash without NaN.
  h.sandbox.jump(1);
  assert.ok(h.$('tbl').innerHTML.includes('—') && !h.$('tbl').innerHTML.includes('NaN'), h.$('tbl').innerHTML);

  // 3. Generic trace without same_input / alt_actions disables #replay.
  const noSI = JSON.parse(JSON.stringify(multiAction));
  delete noSI[0].same_input;
  h = makeHarness(noSI);
  await Promise.resolve();
  assert.strictEqual(h.$('replay').disabled, true);
  h.sandbox.setMode('replay');
  assert.strictEqual(h.$('replay').classList.contains('on'), false);

  // 4. Generic trace with all-null alt_actions disables #replay.
  noSI[0].runs[0].alt_actions = [null, null, null];
  h = makeHarness(noSI);
  await Promise.resolve();
  assert.strictEqual(h.$('replay').disabled, true);

  // 5. Legacy Hopper trace still supports #replay on columns 12..14.
  const hRow = (act, alt) => {
    const r = Array(35).fill(0);
    r[1] = 1.2; r[12] = act; r[15] = alt; r[16] = 0; r[17] = 0;
    return r;
  };
  const hopper = [{
    seed: 42, dt: 0.008,
    runs: [
      { name: 'SAC', source: 'Sim', outcome: 'Recorded', score: 1, frames: [hRow(0.1, 0.2), hRow(0.3, 0.9)] },
      { name: 'TD3', source: 'Sim', outcome: 'Recorded', score: 1, frames: [hRow(0.1, 0.1), hRow(0.2, 0.2)] },
    ],
  }];
  h = makeHarness(hopper);
  await Promise.resolve();
  assert.strictEqual(h.$('replay').disabled, false);
  h.sandbox.inspectPeak(0, 'replay', 12, 1);
  assert.strictEqual(h.$('replay').classList.contains('on'), true);
  assert.strictEqual(h.$('signal').value, '12');
  assert.ok(h.$('finding').textContent.includes('0.600'), h.$('finding').textContent);

  console.log('node harness ok');
})().catch(err => { console.error(err); process.exit(1); });
"""
        proc = subprocess.run(
            [shutil.which("node"), "-"],
            input=harness,
            env={**os.environ, "APP_JS": str(app_path), "FIXTURE_JSON": str(fixture_path)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("node harness ok", proc.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for JS unit checks")
    def test_viewer_3d_sync_modes_javascript(self):
        import os

        root = Path(policydiff.__file__).parent
        arm_path = str(root / "arm.json.gz")

        harness = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const zlib = require('zlib');

const appSrc = fs.readFileSync(process.env.APP_JS, 'utf8');
const viewerSrc = fs.readFileSync(process.env.VIEWER_JS, 'utf8');
const armData = JSON.parse(zlib.gunzipSync(fs.readFileSync(process.env.ARM_GZ)).toString('utf8'));

function makeClassList(el) {
  const set = new Set();
  const syncAttr = () => { el._className = [...set].join(' '); };
  return {
    add: (...c) => { c.forEach(x => x && set.add(x)); syncAttr(); },
    remove: (...c) => { c.forEach(x => set.delete(x)); syncAttr(); },
    toggle: (c, force) => {
      const on = force === undefined ? !set.has(c) : !!force;
      if (on) set.add(c); else set.delete(c);
      syncAttr();
      return on;
    },
    contains: c => set.has(c),
    _setFromString: s => { set.clear(); String(s || '').split(/\s+/).filter(Boolean).forEach(x => set.add(x)); syncAttr(); },
  };
}

class FakeEl {
  constructor(tag, id = '') {
    this.tagName = tag.toUpperCase();
    this._id = id;
    this.children = [];
    this.parentElement = null;
    this.hidden = false;
    this.disabled = false;
    this._value = '';
    this.textContent = '';
    this._innerHTML = '';
    this.title = '';
    this.max = '0';
    this.checked = false;
    this.dataset = {};
    this.attributes = {};
    this.width = 640;
    this.height = 480;
    this.clientWidth = 640;
    this.clientHeight = 480;
    this.open = false;
    this.style = { setProperty(k, v) { this[k] = v; } };
    this.classList = makeClassList(this);
    this._className = '';
    this.listeners = {};
    this._ctx2d = {
      setTransform() {}, clearRect() {}, fillRect() {}, beginPath() {},
      moveTo() {}, lineTo() {}, stroke() {}, arc() {}, fill() {}, save() {},
      restore() {}, translate() {}, scale() {}, rotate() {}, roundRect() {},
      fillText() {}, setLineDash() {}, drawImage() {},
      createLinearGradient() { return { addColorStop() {} }; },
      createRadialGradient() { return { addColorStop() {} }; },
    };
  }
  get value() { return this._value; }
  set value(v) { this._value = String(v ?? ''); }
  get id() { return this._id; }
  set id(v) {
    if (this._id && byId.get(this._id) === this) byId.delete(this._id);
    this._id = v;
    if (v) byId.set(v, this);
  }
  get className() { return this._className; }
  set className(v) { this.classList._setFromString(v); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get nextElementSibling() {
    if (!this.parentElement) return null;
    const i = this.parentElement.children.indexOf(this);
    return i >= 0 ? this.parentElement.children[i + 1] || null : null;
  }
  get previousElementSibling() {
    if (!this.parentElement) return null;
    const i = this.parentElement.children.indexOf(this);
    return i > 0 ? this.parentElement.children[i - 1] : null;
  }
  get options() { return this.children; }
  get rows() { return this.children; }
  get cells() { return this.children; }
  append(...nodes) {
    for (const n of nodes) {
      if (n.parentElement) {
        const idx = n.parentElement.children.indexOf(n);
        if (idx >= 0) n.parentElement.children.splice(idx, 1);
      }
      n.parentElement = this;
      this.children.push(n);
      if (n.id) byId.set(n.id, n);
    }
  }
  replaceChildren(...nodes) {
    for (const c of this.children) {
      c.parentElement = null;
      unregisterTree(c);
    }
    this.children = [];
    this.append(...nodes);
    if (this.tagName === 'SELECT') this._value = nodes.length ? String(nodes[0].value) : '';
  }
  replaceWith(other) {
    const p = this.parentElement;
    if (!p) return;
    const i = p.children.indexOf(this);
    if (i >= 0) p.children.splice(i, 1, other);
    other.parentElement = p;
    this.parentElement = null;
  }
  add(opt) {
    this.append(opt);
    if (this.children.length === 1) this.value = String(opt.value);
  }
  insertRow() { const tr = new FakeEl('tr'); this.append(tr); return tr; }
  insertCell() { const td = new FakeEl('td'); this.append(td); return td; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  insertAdjacentHTML() {}
  addEventListener(ev, fn) { (this.listeners[ev] ??= []).push(fn); }
  removeEventListener(ev, fn) {
    if (!this.listeners[ev]) return;
    this.listeners[ev] = this.listeners[ev].filter(f => f !== fn);
  }
  getBoundingClientRect() { return { width: this.clientWidth, height: this.clientHeight }; }
  getContext(kind) { return kind === 'webgl2' ? { isWebGL2: true } : this._ctx2d; }
  setPointerCapture() {}
  hasPointerCapture() { return false; }
  scrollIntoView() {}
  animate() {}
  click() { if (this.onclick) this.onclick({ target: this }); }
  set innerHTML(html) {
    this._innerHTML = String(html);
    for (const c of this.children) unregisterTree(c);
    this.children = [];
    if (this.tagName === 'DIV' && this._innerHTML.includes('class="row cap"')) {
      const cap = new FakeEl('div'); cap.className = 'row cap';
      const letter = new FakeEl('span'); letter.className = 'letter';
      const h2 = new FakeEl('h2');
      const small = new FakeEl('small');
      const status = new FakeEl('span'); status.className = 'push status';
      const btn = new FakeEl('button'); btn.className = 'bare';
      cap.append(letter, h2, small, status, btn);
      const scene = new FakeEl('div'); scene.className = 'scene';
      const canvas = new FakeEl('canvas');
      const hud = new FakeEl('div'); hud.className = 'hud';
      scene.append(canvas, hud);
      this.append(cap, scene);
    } else if (this.tagName === 'DIV' && this._innerHTML.includes('class="heatTrack"')) {
      const span = new FakeEl('span');
      const track = new FakeEl('div'); track.className = 'heatTrack';
      const canvas = new FakeEl('canvas');
      const cursor = new FakeEl('i');
      track.append(canvas, cursor);
      const output = new FakeEl('output');
      const btn = new FakeEl('button');
      this.append(span, track, output, btn);
    } else if (this.tagName === 'DIV' && this._innerHTML.includes('id="emptyImport"')) {
      this.append(new FakeEl('h2', 'emptyTitle'), new FakeEl('p', 'emptyDesc'), new FakeEl('button', 'emptyImport'));
    } else if (this.tagName === 'TABLE' && this._innerHTML.includes('<tr>')) {
      const tr = new FakeEl('tr');
      for (let i = 0; i < 4; i++) tr.append(new FakeEl('th'));
      this.append(tr);
    }
  }
  get innerHTML() { return this._innerHTML; }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const out = [];
    const match = (el) => {
      if (sel.startsWith('.')) return el.classList.contains(sel.slice(1));
      if (sel.startsWith('[value=')) {
        const val = sel.slice(7, -1).replace(/^['"]|['"]$/g, '');
        return String(el.value) === val;
      }
      return el.tagName.toLowerCase() === sel.toLowerCase();
    };
    const walk = (node) => {
      for (const c of node.children) {
        if (match(c)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
}

const byId = new Map();
function unregisterTree(el) {
  if (el._id && byId.get(el._id) === el) byId.delete(el._id);
  for (const c of el.children) unregisterTree(c);
}
function register(tag, id) {
  const el = new FakeEl(tag, id);
  byId.set(id, el);
  return el;
}

const workspace = register('section', 'workspace');
for (const [tag, id] of [
  ['div', 'modelBar'], ['div', 'heatPanel'], ['div', 'views'], ['div', 'ms'],
  ['div', 'lanes'], ['div', 'laneA'], ['div', 'laneB'], ['i', 'msCursor'],
  ['table', 'msTable'], ['span', 'msSummary'], ['select', 'msig'],
  ['button', 'overlay'], ['button', 'split'], ['button', 'trail'],
  ['select', 'changeRobot'], ['select', 'signal'], ['select', 'seed'],
  ['select', 'sync'], ['select', 'rate'], ['select', 'heatMode'],
  ['button', 'heatToggle'], ['button', 'resetView'], ['div', 'heatList'],
  ['small', 'heatLegend'], ['small', 'heatStatus'], ['small', 'camHint'],
  ['button', 'exportBtn'], ['button', 'evals'], ['button', 'compare'],
  ['button', 'importBtn'], ['input', 'file'], ['span', 'env'], ['span', 'type'],
  ['span', 'source'], ['span', 'la'], ['span', 'lb'], ['div', 'time'],
  ['span', 'frame'], ['input', 'seek'], ['i', 'marker'], ['canvas', 'plot'],
  ['span', 'finding'], ['button', 'scope'], ['table', 'tbl'], ['div', 'note'],
  ['button', 'state'], ['button', 'actions'], ['button', 'replay'],
  ['button', 'play'], ['button', 'back'], ['button', 'next'], ['button', 'peak'],
  ['button', 'details'], ['section', 'results'], ['p', 'summary'],
  ['input', 'regress'], ['table', 'runs'], ['dialog', 'modal'],
  ['h2', 'heading'], ['div', 'body'], ['div', 'dropOverlay'], ['h2', 'dropStatus'],
]) {
  const el = register(tag, id);
  if (['modelBar', 'heatPanel', 'views', 'ms'].includes(id)) workspace.append(el);
}
for (const v of ['time', 'start', 'milestone', 'phase']) {
  const o = new FakeEl('option'); o.value = v; o.textContent = v;
  byId.get('sync').add(o);
}
byId.get('sync').value = 'time';
byId.get('rate').value = '1×';

const h1 = new FakeEl('h1');
const body = new FakeEl('body');
const document = {
  title: '',
  body,
  getElementById: id => byId.get(id) || null,
  querySelector: sel => sel === 'h1' ? h1 : null,
  querySelectorAll: () => [],
  createElement: tag => new FakeEl(tag),
};

// Lightweight Three.js mock recording rendered scenes, groups, materials, and draw ranges.
const renderedScenes = new Map();
class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  fromArray(a) { this.x = a[0]; this.y = a[1]; this.z = a[2]; return this; }
  applyQuaternion() { return this; }
  add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
  multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
  normalize() { const l = Math.hypot(this.x, this.y, this.z) || 1; this.x /= l; this.y /= l; this.z /= l; return this; }
}
class Quaternion {
  constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }
  normalize() { const l = Math.hypot(this.x, this.y, this.z, this.w) || 1; this.x /= l; this.y /= l; this.z /= l; this.w /= l; return this; }
  copy(q) { this.x = q.x; this.y = q.y; this.z = q.z; this.w = q.w; return this; }
  setFromUnitVectors() { return this; }
}
class Color {
  constructor(hex = '#000000') {
    this.r = 0; this.g = 0; this.b = 0;
    if (typeof hex === 'string' && hex.startsWith('#') && hex.length === 7) {
      this.r = parseInt(hex.slice(1, 3), 16) / 255;
      this.g = parseInt(hex.slice(3, 5), 16) / 255;
      this.b = parseInt(hex.slice(5, 7), 16) / 255;
    }
  }
  setRGB(r, g, b) { this.r = r; this.g = g; this.b = b; return this; }
  copy(c) { this.r = c.r; this.g = c.g; this.b = c.b; return this; }
  lerp(c, t) { this.r += (c.r - this.r) * t; this.g += (c.g - this.g) * t; this.b += (c.b - this.b) * t; return this; }
  getHexString() {
    const h = v => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, '0');
    return h(this.r) + h(this.g) + h(this.b);
  }
}
class Box3 {
  constructor() { this.min = new Vector3(Infinity, Infinity, Infinity); this.max = new Vector3(-Infinity, -Infinity, -Infinity); }
  expandByPoint(v) {
    this.min.x = Math.min(this.min.x, v.x); this.min.y = Math.min(this.min.y, v.y); this.min.z = Math.min(this.min.z, v.z);
    this.max.x = Math.max(this.max.x, v.x); this.max.y = Math.max(this.max.y, v.y); this.max.z = Math.max(this.max.z, v.z);
    return this;
  }
  getCenter(target) {
    return target.set((this.min.x + this.max.x) / 2, (this.min.y + this.max.y) / 2, (this.min.z + this.max.z) / 2);
  }
}
class Obj3D {
  constructor() {
    this.position = new Vector3();
    this.quaternion = new Quaternion();
    this.rotation = { x: 0, y: 0, z: 0 };
    this.scale = { setScalar() {} };
    this.children = [];
    this.visible = true;
    this.renderOrder = 0;
  }
  add(c) { this.children.push(c); }
  traverse(fn) { fn(this); for (const c of this.children) if (c.traverse) c.traverse(fn); }
}
class BufferGeometry {
  constructor() { this.drawRange = { start: 0, count: Infinity }; }
  setAttribute() {}
  setIndex() {}
  computeVertexNormals() {}
  setFromPoints(pts) { this.points = pts; return this; }
  setDrawRange(start, count) { this.drawRange = { start, count }; }
  scale() { return this; }
  rotateX() { return this; }
  dispose() {}
}
class Material {
  constructor(opts = {}) { Object.assign(this, opts); this.color = new Color(); this.opacity = 1; this.depthWrite = true; }
  dispose() {}
}
class Mesh extends Obj3D { constructor(geo, mat) { super(); this.geometry = geo; this.material = mat; } }
class Line extends Obj3D { constructor(geo, mat) { super(); this.geometry = geo; this.material = mat; } }
class Group extends Obj3D {}
class Scene extends Obj3D {}
class OrthographicCamera extends Obj3D {
  constructor() { super(); this.up = new Vector3(); }
  lookAt() {}
  updateProjectionMatrix() {}
}
class GridHelper extends Obj3D { constructor() { super(); this.material = new Material(); } }
class WebGLRenderer {
  constructor({ canvas }) {
    this.domElement = canvas;
    this.renderLists = { dispose() {} };
  }
  setPixelRatio() {}
  setSize() {}
  render(scene) { renderedScenes.set(this.domElement.id, scene); }
}
const THREE = {
  Vector3, Quaternion, Color, Box3, Group, Scene, OrthographicCamera, GridHelper,
  WebGLRenderer, Mesh, Line, BufferGeometry,
  Float32BufferAttribute: class {},
  BoxGeometry: BufferGeometry, SphereGeometry: BufferGeometry,
  CylinderGeometry: BufferGeometry, CapsuleGeometry: BufferGeometry,
  PlaneGeometry: BufferGeometry,
  MeshStandardMaterial: Material, MeshBasicMaterial: Material, LineBasicMaterial: Material,
  HemisphereLight: Obj3D, DirectionalLight: Obj3D,
  CanvasTexture: class { dispose() {} },
  Raycaster: class { setFromCamera() {} intersectObjects() { return []; } },
  DoubleSide: 2, SRGBColorSpace: 'srgb',
};

// Build a synthetic 3D ep.model episode with 40-frame onset delay and gripper milestones.
const DELAY = 40;
const DT = 0.1;
function makeRun(name, idle, carry, totalMotion, actBumpAt = -1) {
  const frames = [], poses = [], qpos = [];
  for (let i = 0; i < idle + totalMotion; i++) {
    const t = Math.max(0, i - idle) * DT;
    const arm = 1.2 * (1 - Math.cos(Math.min(t, 6) * Math.PI / 6)) / 2;
    const closed = i >= idle + 30 && i < idle + 30 + carry;
    const grip = closed ? 0.05 : 0.9;
    const armCmd = arm + (i === actBumpAt ? 0.75 : 0);
    frames.push([0, arm, grip, armCmd, grip, null]);
    qpos.push([arm, grip]);
    poses.push([
      [0, 0, 0, 1, 0, 0, 0],
      [arm, 0, 0.5, 1, 0, 0, 0],
      [arm, grip, 1.0, 1, 0, 0, 0],
    ]);
  }
  return { name, source: 'Sim', outcome: 'Time limit', score: 0, frames, motion: { poses, qpos } };
}
const customEp = {
  task: 'Custom 3D Pick',
  seed: 0,
  dt: DT,
  signals: [['arm_joint', 'gripper_joint'], ['arm_joint', 'gripper_joint']],
  model: {
    actionUnit: 'rad',
    bodies: 3,
    parents: [0, 0, 1],
    geoms: [
      { body: 1, kind: 'box', pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [0.1, 0.1, 0.2], color: [0.6, 0.6, 0.7, 1] },
      { body: 2, kind: 'box', pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [0.05, 0.05, 0.1], color: [0.3, 0.7, 0.9, 1] },
    ],
    meshes: {},
    joints: [
      { name: 'arm_joint', body: 1, unit: 'rad', column: 0 },
      { name: 'gripper_joint', body: 2, unit: 'rad', column: 1 },
    ],
  },
  runs: [
    makeRun('A', 10, 40, 120),
    makeRun('B', 10 + DELAY, 60, 130, 10 + DELAY + 25),
  ],
};

const sandbox = {
  console, Math, Number, String, Array, Object, Set, Map, WeakMap,
  Int32Array, Float32Array, Float64Array, Uint8Array, Promise, Error,
  URLSearchParams, JSON, parseFloat, isFinite,
  document,
  devicePixelRatio: 1,
  location: { search: '', origin: 'http://127.0.0.1' },
  Option: function(text, value) { const o = new FakeEl('option'); o.textContent = text; o.value = String(value); return o; },
  addEventListener() {},
  requestAnimationFrame() {},
  performance: { now: () => 0 },
  alert(msg) { throw new Error('unexpected alert: ' + msg); },
  demo: null,
  armDemo: armData,
  initial: [customEp],
  sources: {},
};
sandbox.window = sandbox;
sandbox.THREE = THREE;

const bundled = appSrc.replace('// MODEL_VIEW', viewerSrc);
const ctx = vm.createContext(sandbox);
vm.runInContext(bundled, ctx);

// Helper to inspect rendered robots in a scene: each robot contributes 3 groups (bodies 0,1,2) and 1 Line trail.
function sceneRobots(canvasId, bodyCount) {
  const sc = renderedScenes.get(canvasId);
  assert.ok(sc, 'expected rendered scene for ' + canvasId);
  const groups = sc.children.filter(c => c instanceof Group);
  const lines = sc.children.filter(c => c instanceof Line);
  const count = lines.length;
  assert.strictEqual(groups.length, count * bodyCount);
  const out = [];
  for (let r = 0; r < count; r++) {
    const rGroups = groups.slice(r * bodyCount, (r + 1) * bodyCount);
    const meshes = rGroups.flatMap(g => g.children.filter(c => c instanceof Mesh));
    out.push({ groups: rGroups, line: lines[r], meshes });
  }
  return out;
}

const evalIn = code => vm.runInContext(code, ctx);
const seekTo = i => {
  byId.get('seek').value = String(i);
  byId.get('seek').oninput({ target: byId.get('seek') });
};
const setSyncMode = m => {
  byId.get('sync').value = m;
  byId.get('sync').onchange({ target: byId.get('sync') });
};
const heatOutputs = () => byId.get('heatList').children.map(r => r.querySelector('output').textContent);
const heatButtons = () => byId.get('heatList').children.map(r => r.lastElementChild);
const panelHud = k => byId.get('c' + k).nextElementSibling.textContent;
const panelStatus = k => byId.get('c' + k).parentElement.previousElementSibling.querySelector('.status').textContent;

(async () => {
  // Let boot() microtasks settle
  await new Promise(r => setImmediate(r));

  // 1. #sync and #ms remain enabled on 3D ep.model scenes
  assert.strictEqual(byId.get('sync').hidden, false, '#sync must be visible for 3D ep.model');
  assert.strictEqual(byId.get('ms').hidden, false, '#ms must be visible for 3D ep.model');
  assert.strictEqual(byId.get('sync').querySelector('[value=milestone]').disabled, false);
  assert.ok(byId.get('msSummary').textContent.startsWith('2 matched'), byId.get('msSummary').textContent);

  // 2. Time sync baseline
  seekTo(60);
  let rA = sceneRobots('c0', 3)[0], rB = sceneRobots('c1', 3)[0];
  assert.strictEqual(rA.groups[1].position.x, customEp.runs[0].motion.poses[60][1][0]);
  assert.strictEqual(rB.groups[1].position.x, customEp.runs[1].motion.poses[60][1][0]);
  assert.strictEqual(panelHud(0), 'Step 60');
  assert.strictEqual(panelHud(1), 'Step 60');
  assert.strictEqual(byId.get('heatStatus').textContent, '0 – 12.900 s');
  const timeArmDelta = parseFloat(heatOutputs()[0]);
  assert.ok(timeArmDelta > 0.2, 'expected large unsynced arm delta, got ' + timeArmDelta);

  // 3. Motion start sync: aligns B's 40-frame idle
  setSyncMode('start');
  assert.strictEqual(byId.get('sync').value, 'start');
  assert.ok(byId.get('note').textContent.includes('Motion start sync'));
  assert.strictEqual(byId.get('heatStatus').textContent, 'Step 0 – 129');
  seekTo(60);
  rA = sceneRobots('c0', 3)[0]; rB = sceneRobots('c1', 3)[0];
  assert.strictEqual(rA.groups[1].position.x, customEp.runs[0].motion.poses[60][1][0]);
  assert.strictEqual(rB.groups[1].position.x, customEp.runs[1].motion.poses[60 + DELAY][1][0]);
  assert.strictEqual(rB.line.geometry.drawRange.start, 0);
  assert.strictEqual(rB.line.geometry.drawRange.count, 60 + DELAY + 1);
  assert.strictEqual(panelHud(0), 'Step 60');
  assert.strictEqual(panelHud(1), 'Step ' + (60 + DELAY));
  assert.strictEqual(heatOutputs()[0], '0.000 rad');

  // Joint-strip peak jump in start sync (gripper differs when A opens at 80 while B is still closed at 120)
  heatButtons()[1].click();
  assert.strictEqual(evalIn('idx'), 80);
  assert.strictEqual(byId.get('signal').value, '2');
  assert.strictEqual(heatOutputs()[1], '0.850 rad');

  // Action heatmap in start sync uses synced frames (bump at B frame 75 == aligned timeline step 35)
  byId.get('heatMode').value = 'control';
  byId.get('heatMode').onchange();
  heatButtons()[0].click();
  assert.strictEqual(evalIn('idx'), 35);
  assert.strictEqual(evalIn('mode'), 'actions');
  assert.strictEqual(heatOutputs()[0], '0.750 rad');
  byId.get('heatMode').value = 'pose';
  byId.get('heatMode').onchange();

  // Scrubbing past shared interval in start sync: A ended at 129, B continues to 179
  seekTo(135);
  rA = sceneRobots('c0', 3)[0]; rB = sceneRobots('c1', 3)[0];
  assert.strictEqual(rA.groups[1].position.x, customEp.runs[0].motion.poses[129][1][0]);
  assert.strictEqual(rB.groups[1].position.x, customEp.runs[1].motion.poses[135 + DELAY][1][0]);
  assert.ok(rA.meshes[0].material.opacity < 0.3, 'ended run A should be translucent');
  assert.strictEqual(rB.meshes[0].material.opacity, 1);
  assert.strictEqual(panelStatus(0), 'Ended · last pose');
  assert.strictEqual(panelHud(0), 'Step 129');
  assert.strictEqual(panelHud(1), 'Step ' + (135 + DELAY));
  assert.ok(panelStatus(1).includes('18.000 s'), panelStatus(1));
  assert.strictEqual(byId.get('heatStatus').textContent, 'Outside shared interval');
  assert.deepStrictEqual(heatOutputs(), ['—', '—']);

  // 4. Milestone sync: A waits at Open 1 (row 80) while B moves from 120 to 140
  setSyncMode('milestone');
  assert.strictEqual(byId.get('sync').value, 'milestone');
  assert.ok(byId.get('note').textContent.includes('Milestone sync on gripper_joint'));
  const openStep = evalIn('tlIndex(0, 80)') + 5;
  seekTo(openStep);
  rA = sceneRobots('c0', 3)[0]; rB = sceneRobots('c1', 3)[0];
  assert.strictEqual(evalIn('pos(0)'), 80);
  assert.strictEqual(evalIn('pos(1)'), 125);
  assert.strictEqual(rA.groups[2].position.y, customEp.runs[0].motion.poses[80][2][1]);
  assert.strictEqual(rB.groups[2].position.y, customEp.runs[1].motion.poses[125][2][1]);
  assert.strictEqual(panelStatus(0), 'Waiting at Open 1');
  assert.strictEqual(panelHud(0), 'Step 80');
  assert.strictEqual(panelHud(1), 'Step 125');
  assert.strictEqual(heatOutputs()[1], '0.850 rad');

  // 5. Phase (DTW) sync: poses & heatmaps follow DTW warp
  setSyncMode('phase');
  assert.strictEqual(byId.get('sync').value, 'phase');
  assert.ok(byId.get('note').textContent.includes('Phase sync'));
  const midPhase = Math.floor(evalIn('common') / 2);
  seekTo(midPhase);
  const pA = evalIn('pos(0)'), pB = evalIn('pos(1)');
  assert.notStrictEqual(pA, pB, 'DTW should align offset runs to different frame indices');
  rA = sceneRobots('c0', 3)[0]; rB = sceneRobots('c1', 3)[0];
  assert.strictEqual(rA.groups[1].position.x, customEp.runs[0].motion.poses[pA][1][0]);
  assert.strictEqual(rB.groups[1].position.x, customEp.runs[1].motion.poses[pB][1][0]);
  const expectedPhaseDiff = Math.abs(customEp.runs[0].motion.qpos[pA][0] - customEp.runs[1].motion.qpos[pB][0]);
  assert.strictEqual(heatOutputs()[0], expectedPhaseDiff.toFixed(3) + ' rad');

  // 6. Overlay mode across all four sync modes
  byId.get('overlay').click();
  assert.strictEqual(evalIn('overlay'), true);
  assert.strictEqual(panelHud(0), 'A solid · B translucent');
  assert.strictEqual(panelStatus(0), 'World coordinates');
  for (const m of ['time', 'start', 'milestone', 'phase']) {
    setSyncMode(m);
    const targetIdx = Math.min(60, evalIn('common'));
    seekTo(targetIdx);
    const [oA, oB] = sceneRobots('c0', 3);
    const idxA = Math.min(evalIn('pos(0)'), customEp.runs[0].frames.length - 1);
    const idxB = Math.min(evalIn('pos(1)'), customEp.runs[1].frames.length - 1);
    assert.strictEqual(oA.groups[1].position.x, customEp.runs[0].motion.poses[idxA][1][0], 'overlay A ' + m);
    assert.strictEqual(oB.groups[1].position.x, customEp.runs[1].motion.poses[idxB][1][0], 'overlay B ' + m);
    assert.strictEqual(oA.groups[2].position.y, customEp.runs[0].motion.poses[idxA][2][1], 'overlay A grip ' + m);
    assert.strictEqual(oB.groups[2].position.y, customEp.runs[1].motion.poses[idxB][2][1], 'overlay B grip ' + m);
    assert.strictEqual(oA.meshes[0].material.opacity, 1);
    assert.ok(Math.abs(oB.meshes[0].material.opacity - 0.48) < 1e-6);
  }
  byId.get('split').click();

  // 7. Bundled UR5e demo (arm.json.gz), picked from the demo menu
  const picker = byId.get('changeRobot');
  assert.deepStrictEqual(picker.children.map(o => o.value), ['', 'arm'], 'imported recording plus inline UR5e demo');
  assert.strictEqual(picker.value, '');
  picker.value = 'arm';
  picker.onchange();
  assert.strictEqual(picker.value, 'arm');
  assert.strictEqual(byId.get('sync').hidden, false, '#sync must be visible for UR5e demo');
  setSyncMode('time');
  seekTo(58);
  assert.strictEqual(heatOutputs()[2], '0.324 rad');
  heatButtons()[2].click();
  assert.strictEqual(evalIn('idx'), 164);

  setSyncMode('start');
  seekTo(58);
  assert.strictEqual(evalIn('pos(0)'), 58);
  assert.strictEqual(evalIn('pos(1)'), 67);
  const armStartElbow = parseFloat(heatOutputs()[2]);
  assert.ok(armStartElbow < 0.05, 'UR5e 180 ms delay should align in start sync, got ' + armStartElbow);
  const urB = sceneRobots('c1', armData[0].model.bodies)[0];
  assert.strictEqual(urB.groups[4].position.x, armData[0].runs[1].motion.poses[67][4][0]);

  setSyncMode('phase');
  const urMid = Math.floor(evalIn('common') / 2);
  seekTo(urMid);
  const urPA = evalIn('pos(0)'), urPB = evalIn('pos(1)');
  assert.strictEqual(sceneRobots('c0', armData[0].model.bodies)[0].groups[4].position.x, armData[0].runs[0].motion.poses[urPA][4][0]);
  assert.strictEqual(sceneRobots('c1', armData[0].model.bodies)[0].groups[4].position.x, armData[0].runs[1].motion.poses[urPB][4][0]);

  // Choosing a milestone signal on UR5e enables Sync: milestones and works with Overlay
  byId.get('msig').value = '3';
  byId.get('msig').onchange({ target: byId.get('msig') });
  assert.strictEqual(byId.get('sync').querySelector('[value=milestone]').disabled, false);
  setSyncMode('milestone');
  assert.strictEqual(byId.get('sync').value, 'milestone');
  byId.get('overlay').click();
  const [urOA, urOB] = sceneRobots('c0', armData[0].model.bodies);
  const urMA = Math.min(evalIn('pos(0)'), armData[0].runs[0].frames.length - 1);
  const urMB = Math.min(evalIn('pos(1)'), armData[0].runs[1].frames.length - 1);
  assert.strictEqual(urOA.groups[4].position.x, armData[0].runs[0].motion.poses[urMA][4][0]);
  assert.strictEqual(urOB.groups[4].position.x, armData[0].runs[1].motion.poses[urMB][4][0]);
  byId.get('split').click();

  // 8. canSync() remains false for skeleton and non-generic (Hopper) recordings
  const skelEp = {
    task: 'Skel', seed: 0, dt: 0.1, signals: [['s'], ['a']],
    runs: [0, 1].map(k => ({
      name: k ? 'B' : 'A', source: 'Sim', outcome: 'Done', score: 0,
      frames: [[0, 0, 0, null], [0, 1, 0, null]],
      skeleton: { parents: [-1], poses: [[[0, 0, 0]], [[1, 0, 0]]] },
    })),
  };
  evalIn('episodes = ' + JSON.stringify([skelEp]) + '; populate();');
  assert.strictEqual(byId.get('sync').hidden, true, '#sync must stay hidden for skeleton runs');

  // 9. Verify split-script order (viewer3d.js evaluated before app.js, as in render_site)
  const splitCtx = vm.createContext({ ...sandbox, initial: [customEp] });
  splitCtx.window = splitCtx;
  vm.runInContext(viewerSrc, splitCtx);
  vm.runInContext(appSrc, splitCtx);
  await new Promise(r => setImmediate(r));
  assert.strictEqual(byId.get('sync').hidden, false);
  vm.runInContext("setSync('start'); seek(60);", splitCtx);
  assert.strictEqual(vm.runInContext('pos(0)', splitCtx), 60);
  assert.strictEqual(vm.runInContext('pos(1)', splitCtx), 60 + DELAY);

  console.log('3d sync assertions ok');
})().catch(err => { console.error(err); process.exit(1); });
"""
        env = dict(os.environ)
        env["APP_JS"] = str(root / "app.js")
        env["VIEWER_JS"] = str(root / "viewer3d.js")
        env["ARM_GZ"] = arm_path
        proc = subprocess.run(
            [shutil.which("node"), "-"],
            input=harness,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("3d sync assertions ok", proc.stdout)

    def test_render_site(self):
        root = Path(policydiff.__file__).parent
        base = self.path.parent
        site_dir = base / "site"
        render_site(site_dir)
        for name in (
            "index.html",
            "app.js",
            "three.min.js",
            "three-LICENSE.txt",
            "viewer3d.js",
            "episodes.json",
            "arm.json.gz",
        ):
            self.assertTrue((site_dir / name).is_file(), name)
        self.assertFalse((site_dir / "initial.json").exists())
        arm_bytes = (site_dir / "arm.json.gz").read_bytes()
        self.assertTrue(arm_bytes.startswith(b"\x1f\x8b"))
        self.assertEqual(arm_bytes, (root / "arm.json.gz").read_bytes())

        index_html = (site_dir / "index.html").read_text(encoding="utf8")
        self.assertLess(len(index_html), 20_000)
        for name in ("compare.js", "compare.css", "compare-LICENSE.txt"):
            self.assertTrue((site_dir / name).is_file())
        self.assertIn('import("./compare.js")', index_html)
        self.assertIn('href="compare.css"', index_html)
        classic = (site_dir / "classic.html").read_text(encoding="utf8")
        self.assertIn('<script src="three.min.js"></script>', classic)
        self.assertIn('<script src="viewer3d.js"></script>', classic)
        self.assertIn('<script src="app.js"></script>', classic)
        self.assertIn('"demo": "episodes.json"', index_html)
        self.assertIn('"arm": "arm.json.gz"', index_html)
        self.assertNotIn("shoulder_pan_joint", index_html)

        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        no_demos_dir = base / "site_no_demos"
        render_site(no_demos_dir, path=self.path, demos=False)
        self.assertFalse((no_demos_dir / "episodes.json").exists())
        self.assertFalse((no_demos_dir / "arm.json.gz").exists())
        self.assertTrue((no_demos_dir / "initial.json").is_file())
        loaded = json.loads((no_demos_dir / "initial.json").read_text(encoding="utf8"))
        self.assertEqual(loaded[0]["task"], "Reach")
        no_demos_html = (no_demos_dir / "index.html").read_text(encoding="utf8")
        self.assertIn('"initial": "initial.json"', no_demos_html)
        self.assertNotIn("episodes.json", no_demos_html)
        self.assertNotIn("arm.json.gz", no_demos_html)

        arm_site_dir = base / "site_arm"
        render_site(arm_site_dir, episodes="arm", demos=True)
        arm_html = (arm_site_dir / "index.html").read_text(encoding="utf8")
        self.assertIn('"initial": "arm"', arm_html)

        with self.assertRaises(ValueError):
            render_site(base / "bad_site", episodes="arm", demos=False)

    def test_cli_export_and_export_site(self):
        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        base = self.path.parent
        out_html = base / "slim.html"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export",
                str(out_html),
                "--file",
                str(self.path),
                "--no-demos",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            out_html.read_text(encoding="utf8"), render(self.path, demos=False)
        )

        bad_export = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export",
                str(base / "bad.html"),
                "--arm",
                "--no-demos",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_export.returncode, 0)

        site_dir = base / "cli_site"
        proc = subprocess.run(
            [sys.executable, "-m", "policydiff", "export-site", str(site_dir)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((site_dir / "index.html").is_file())
        self.assertTrue((site_dir / "arm.json.gz").is_file())

        site_slim = base / "cli_site_slim"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export-site",
                str(site_slim),
                "--no-demos",
                str(self.path),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((site_slim / "initial.json").is_file())
        self.assertFalse((site_slim / "episodes.json").exists())
        self.assertFalse((site_slim / "arm.json.gz").exists())

        site_arm = base / "cli_site_arm"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export-site",
                str(site_arm),
                "--arm",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"initial": "arm"', (site_arm / "index.html").read_text(encoding="utf8"))

        bad_site = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export-site",
                str(base / "cli_site_bad"),
                "--arm",
                "--no-demos",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_site.returncode, 0)

    def test_cli_validation_and_single_episode_dict(self):
        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        data = json.loads(self.path.read_text(encoding="utf8"))
        single = self.path.parent / "single.json"
        single.write_text(json.dumps(data[0]), encoding="utf8")
        self.assertEqual(read(single), [data[0]])
        self.assertEqual(render(single, demos=False), render(self.path, demos=False))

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

        base = self.path.parent
        status, _, err = invoke(["check", single, "--tolerance", 100])
        self.assertEqual(status, 0, err)
        status, _, err = invoke(
            ["export", base / "single.html", "--file", single, "--no-demos"]
        )
        self.assertEqual(status, 0, err)
        status, _, err = invoke(
            ["export-site", base / "single_site", "--no-demos", single]
        )
        self.assertEqual(status, 0, err)
        self.assertTrue((base / "single_site" / "initial.json").is_file())

        captured = {}

        def fake_serve(html, port, launch):
            captured["html"] = html
            captured["launch"] = launch

        with patch("policydiff.cli.serve", fake_serve):
            status, _, err = invoke(["serve", single, "--no-browser"])
        self.assertEqual(status, 0, err)
        self.assertIn("Reach", captured["html"])
        self.assertFalse(captured["launch"])

        invalid_dir = Path(__file__).parent / "fixtures" / "format" / "invalid"
        invalid_cases = {
            "paired_bad_seed_bool.json": "invalid_seed",
            "paired_bool_frame.json": "non_finite_value",
            "paired_string_frames.json": "invalid_frames",
            "paired_string_frame_value.json": "non_finite_value",
            "paired_duplicate_task_seed.json": "duplicate_episode_key",
        }
        for name, code in invalid_cases.items():
            fixture = invalid_dir / name
            for argv in (
                ["check", fixture, "--tolerance", 0],
                ["export", base / "bad.html", "--file", fixture, "--no-demos"],
                ["export-site", base / "bad_site", "--no-demos", fixture],
                ["serve", fixture, "--no-browser"],
            ):
                with self.subTest(fixture=name, command=argv[0]):
                    status, _, err = invoke(argv)
                    self.assertEqual(status, 2)
                    self.assertIn(code, err)

        for value in (float("nan"), float("inf")):
            bad = json.loads(json.dumps(data))
            bad[0]["runs"][1]["frames"][0][1] = value
            path = base / "nonfinite.json"
            path.write_text(json.dumps(bad), encoding="utf8")
            with self.subTest(value=value):
                for argv in (
                    ["check", path],
                    ["export", base / "nan.html", "--file", path, "--no-demos"],
                    ["export-site", base / "nan_site", "--no-demos", path],
                    ["serve", path, "--no-browser"],
                ):
                    status, _, err = invoke(argv)
                    self.assertEqual(status, 2)
                    self.assertIn("non_finite_value", err)

    def test_tracking(self):
        metrics=tracking(self.a,self.b,'q',.02,4)
        self.assertEqual(metrics['lag_seconds'],.04)
        self.assertEqual(metrics['aligned_rmse'],0)

    def test_lerobot_info_and_feature_names(self):
        root = self.path.parent / 'lerobot_meta'
        (root / 'meta').mkdir(parents=True)
        info_data = {
            'codebase_version': 'v3.0',
            'fps': 25,
            'features': {
                'observation.state': {'names': ['shoulder', 'elbow']},
                'action': {'names': {'motors': ['cmd_shoulder', 'cmd_elbow']}},
                'nested': {'names': [['a', 'b']]},
                'bimanual': {'names': {'left': ['x', 'y'], 'right': ['x', 'y']}},
                'dup': {'names': ['j0', 'j0']},
                'blank': {'names': ['j0', '  ']},
                'null_names': {'names': None},
            },
        }
        (root / 'meta' / 'info.json').write_text(json.dumps(info_data), encoding='utf8')

        info = _lerobot_info(root)
        self.assertEqual(_lerobot_fps(info), 25.0)
        self.assertEqual(_lerobot_feature_names(info, 'observation.state', 'State', 2),
                         ['shoulder', 'elbow'])
        self.assertEqual(_lerobot_feature_names(info, 'action', 'Action', 2),
                         ['cmd_shoulder', 'cmd_elbow'])
        self.assertEqual(_lerobot_feature_names(info, 'nested', 'State', 2), ['a', 'b'])
        self.assertEqual(_lerobot_feature_names(info, 'bimanual', 'State', 4),
                         ['left.x', 'left.y', 'right.x', 'right.y'])
        # Width mismatch, duplicate names, blanks and missing specs fall back cleanly.
        self.assertEqual(_lerobot_feature_names(info, 'observation.state', 'State', 3),
                         ['State 0', 'State 1', 'State 2'])
        self.assertEqual(_lerobot_feature_names(info, 'dup', 'State', 2), ['State 0', 'State 1'])
        self.assertEqual(_lerobot_feature_names(info, 'blank', 'State', 2), ['State 0', 'State 1'])
        self.assertEqual(_lerobot_feature_names(info, 'null_names', 'Action', 2),
                         ['Action 0', 'Action 1'])
        self.assertEqual(_lerobot_feature_names(None, 'action', 'Action', 2),
                         ['Action 0', 'Action 1'])

        # Interval resolution supports fps fallback when timestamps are absent.
        self.assertAlmostEqual(_lerobot_interval(None, fps=25.0, sample_count=3), 0.04)
        self.assertAlmostEqual(_lerobot_interval([None, None], fps=20.0, sample_count=2), 0.05)
        self.assertAlmostEqual(_lerobot_interval([0.0, 0.1, 0.2], fps=25.0), 0.1)
        with self.assertRaises(ValueError):
            _lerobot_interval(None, fps=None, sample_count=3)
        with self.assertRaises(ValueError):
            _lerobot_interval(None, fps=25.0, sample_count=1)
        with self.assertRaises(ValueError):
            _lerobot_interval([0.0, 0.1, 0.5], fps=10.0)

        # Missing or malformed meta/info.json raises clear ValueError.
        missing = self.path.parent / 'missing_info'
        missing.mkdir()
        with self.assertRaisesRegex(ValueError, 'meta/info.json'):
            _lerobot_info(missing)
        bad = self.path.parent / 'bad_info'
        (bad / 'meta').mkdir(parents=True)
        (bad / 'meta' / 'info.json').write_text('{not json', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Invalid LeRobot meta/info.json'):
            _lerobot_info(bad)
        (bad / 'meta' / 'info.json').write_text('[1, 2]', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'expected JSON object'):
            _lerobot_info(bad)

    def test_lerobot_layout_detection_and_jsonl_episodes(self):
        # v2 layout with meta/episodes.jsonl (works without pyarrow).
        v2 = self.path.parent / 'v2_meta_only'
        (v2 / 'meta').mkdir(parents=True)
        (v2 / 'data' / 'chunk-000').mkdir(parents=True)
        (v2 / 'meta' / 'info.json').write_text(json.dumps({'codebase_version': 'v2.1', 'fps': 30}),
                                               encoding='utf8')
        (v2 / 'meta' / 'episodes.jsonl').write_text(
            '{"episode_index": 2, "length": 4}\n{"episode_index": 0, "length": 3}\n',
            encoding='utf8',
        )
        (v2 / 'data' / 'chunk-000' / 'episode_000000.parquet').write_bytes(b'')
        self.assertEqual(_lerobot_layout(v2)['layout'], 'v2')
        self.assertEqual(lerobot_episodes(v2), [0, 2])

        # v3 layout detected by file-XXX.parquet shards.
        v3 = self.path.parent / 'v3_meta_only'
        (v3 / 'meta').mkdir(parents=True)
        (v3 / 'data' / 'chunk-000').mkdir(parents=True)
        (v3 / 'meta' / 'info.json').write_text(json.dumps({'fps': 30}), encoding='utf8')
        (v3 / 'data' / 'chunk-000' / 'file-000.parquet').write_bytes(b'')
        self.assertEqual(_lerobot_layout(v3)['layout'], 'v3')

        # Unrecognized directory layouts raise ValueError.
        bad = self.path.parent / 'unrecognized'
        (bad / 'meta').mkdir(parents=True)
        (bad / 'data' / 'chunk-000').mkdir(parents=True)
        (bad / 'meta' / 'info.json').write_text(json.dumps({'fps': 30}), encoding='utf8')
        (bad / 'data' / 'chunk-000' / 'unknown.parquet').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'Unrecognized LeRobot dataset layout'):
            lerobot_episodes(bad)
        with self.assertRaisesRegex(ValueError, 'Unrecognized LeRobot dataset layout'):
            lerobot(bad, 0, 'A')

        # Unsupported codebase_version raises ValueError.
        (bad / 'meta' / 'info.json').write_text(json.dumps({'codebase_version': 'v1.6'}),
                                                encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Unsupported LeRobot dataset version'):
            _lerobot_layout(bad)

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'logs extra')
    def test_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({'episode_index':[1,1,2],'timestamp':[.1,0,0],
            'observation.state':[[1.],[2.],[3.]],'action':[[.2],[.3],[.1]]}),self.path)
        self.assertEqual(lerobot_episodes(self.path), [1, 2])
        r,dt=lerobot(self.path,1,'A')
        self.assertEqual(dt,.1)
        self.assertEqual(r.schema, [['State 0'], ['Action 0']])
        self.assertEqual(r.frames[0][1],2)
        with self.assertRaisesRegex(ValueError, 'Episode 99 not found'):
            lerobot(self.path, 99, 'A')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'logs extra')
    def test_lerobot_v2_dataset_directory(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_v2'
        (root / 'meta').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v2.1',
            'chunks_size': 1000,
            'fps': 20,
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'features': {
                'observation.state': {'names': {'motors': ['q0', 'q1']}},
                'action': {'names': ['u0', 'u1']},
            },
        }), encoding='utf8')
        (root / 'meta' / 'episodes.jsonl').write_text(
            '{"episode_index": 0, "length": 3}\n{"episode_index": 2, "length": 3}\n',
            encoding='utf8',
        )
        pq.write_table(pa.table({
            'episode_index': [0, 0, 0],
            'frame_index': [0, 1, 2],
            'timestamp': [0.0, 0.05, 0.10],
            'observation.state': [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            'action': [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],
        }), root / 'data' / 'chunk-000' / 'episode_000000.parquet')
        pq.write_table(pa.table({
            'episode_index': [2, 2, 2],
            'frame_index': [2, 0, 1],
            'timestamp': [0.10, 0.0, 0.05],
            'observation.state': [[3.0, 4.0], [1.0, 2.0], [2.0, 3.0]],
            'action': [[0.3, 0.4], [0.1, 0.2], [0.2, 0.3]],
        }), root / 'data' / 'chunk-000' / 'episode_000002.parquet')

        self.assertEqual(lerobot_episodes(root), [0, 2])
        run, dt = lerobot(root, 2, 'V2Run')
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(run.schema, [['q0', 'q1'], ['u0', 'u1']])
        self.assertEqual(len(run.frames), 3)
        self.assertEqual([f[1:5] for f in run.frames], [
            [1.0, 2.0, 0.1, 0.2],
            [2.0, 3.0, 0.2, 0.3],
            [3.0, 4.0, 0.3, 0.4],
        ])
        with self.assertRaisesRegex(ValueError, 'Episode 1 not found'):
            lerobot(root, 1, 'V2Run')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'logs extra')
    def test_lerobot_v3_dataset_directory(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_v3'
        (root / 'meta' / 'episodes' / 'chunk-000').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v3.0',
            'chunks_size': 1000,
            'fps': 10,
            'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
            'features': {
                'observation.state': {'names': ['shoulder_pan', 'elbow_flex']},
                'action': {'names': ['cmd_pan', 'cmd_elbow']},
            },
        }), encoding='utf8')
        pq.write_table(pa.table({
            'episode_index': [0, 1, 2],
            'data/chunk_index': [0, 0, 0],
            'data/file_index': [0, 0, 0],
            'length': [2, 3, 2],
        }), root / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet')
        pq.write_table(pa.table({
            'episode_index': [0, 0, 1, 1, 1, 2, 2],
            'frame_index': [0, 1, 2, 0, 1, 0, 1],
            'timestamp': [0.0, 0.1, 0.2, 0.0, 0.1, 0.0, 0.1],
            'observation.state': [
                [0.0, 0.0], [0.1, 0.1],
                [1.2, 2.2], [1.0, 2.0], [1.1, 2.1],
                [9.0, 9.0], [9.1, 9.1],
            ],
            'action': [
                [0.0, 0.0], [0.1, 0.1],
                [0.2, -0.2], [0.0, 0.0], [0.1, -0.1],
                [1.0, 1.0], [1.1, 1.1],
            ],
        }), root / 'data' / 'chunk-000' / 'file-000.parquet')

        self.assertEqual(lerobot_episodes(root), [0, 1, 2])
        run, dt = lerobot(root, 1, 'V3Run')
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run.schema, [['shoulder_pan', 'elbow_flex'], ['cmd_pan', 'cmd_elbow']])
        self.assertEqual([f[1:5] for f in run.frames], [
            [1.0, 2.0, 0.0, 0.0],
            [1.1, 2.1, 0.1, -0.1],
            [1.2, 2.2, 0.2, -0.2],
        ])
        with self.assertRaisesRegex(ValueError, 'Episode 7 not found'):
            lerobot(root, 7, 'V3Run')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'logs extra')
    def test_lerobot_v3_episode_spanning_shards(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_v3_span'
        (root / 'meta' / 'episodes' / 'chunk-000').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v3.0',
            'fps': 10,
            'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
            'features': {
                'observation.state': {'names': ['joint_a', 'joint_b']},
                'action': {'names': ['act_a']},
            },
        }), encoding='utf8')
        pq.write_table(pa.table({
            'episode_index': [0, 1, 2],
            'data/chunk_index': [0, 0, 0],
            'data/file_index': [0, 0, 1],
            'length': [2, 5, 2],
        }), root / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet')
        # Shard 0 holds episode 0 and the first two frames of episode 1.
        pq.write_table(pa.table({
            'episode_index': [0, 0, 1, 1],
            'frame_index': [0, 1, 0, 1],
            'timestamp': [0.0, 0.1, 0.0, 0.1],
            'observation.state': [[0.0, 0.0], [0.1, 0.1], [1.0, 10.0], [2.0, 20.0]],
            'action': [[0.0], [0.1], [0.1], [0.2]],
        }), root / 'data' / 'chunk-000' / 'file-000.parquet')
        # Shard 1 holds the remaining three frames of episode 1 and episode 2.
        pq.write_table(pa.table({
            'episode_index': [1, 1, 1, 2, 2],
            'frame_index': [4, 2, 3, 0, 1],
            'timestamp': [0.4, 0.2, 0.3, 0.0, 0.1],
            'observation.state': [[5.0, 50.0], [3.0, 30.0], [4.0, 40.0], [9.0, 9.0], [9.1, 9.1]],
            'action': [[0.5], [0.3], [0.4], [1.0], [1.1]],
        }), root / 'data' / 'chunk-000' / 'file-001.parquet')

        self.assertEqual(lerobot_episodes(root), [0, 1, 2])
        run, dt = lerobot(root, 1, 'Spanning')
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run.schema, [['joint_a', 'joint_b'], ['act_a']])
        self.assertEqual([f[1:4] for f in run.frames], [
            [1.0, 10.0, 0.1],
            [2.0, 20.0, 0.2],
            [3.0, 30.0, 0.3],
            [4.0, 40.0, 0.4],
            [5.0, 50.0, 0.5],
        ])

        (root / 'data' / 'chunk-000' / 'file-001.parquet').unlink()
        with self.assertRaisesRegex(ValueError, 'expected 5 frames, found 2'):
            lerobot(root, 1, 'Incomplete')

        # Also verify fps fallback without timestamp column and without meta/episodes index.
        no_ts = self.path.parent / 'lerobot_v3_no_ts'
        (no_ts / 'meta').mkdir(parents=True)
        (no_ts / 'data' / 'chunk-000').mkdir(parents=True)
        (no_ts / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v3.0',
            'fps': 25,
        }), encoding='utf8')
        pq.write_table(pa.table({
            'episode_index': [3, 3],
            'frame_index': [0, 1],
            'observation.state': [[1.0], [2.0]],
            'action': [[0.5], [0.6]],
        }), no_ts / 'data' / 'chunk-000' / 'file-000.parquet')
        pq.write_table(pa.table({
            'episode_index': [3],
            'frame_index': [2],
            'observation.state': [[3.0]],
            'action': [[0.7]],
        }), no_ts / 'data' / 'chunk-000' / 'file-001.parquet')
        self.assertEqual(lerobot_episodes(no_ts), [3])
        run_no_ts, dt_no_ts = lerobot(no_ts, 3, 'NoTS')
        self.assertAlmostEqual(dt_no_ts, 0.04)
        self.assertEqual(run_no_ts.schema, [['State 0'], ['Action 0']])
        self.assertEqual([f[1] for f in run_no_ts.frames], [1.0, 2.0, 3.0])

    @unittest.skipUnless(importlib.util.find_spec('mcap_ros2'),'logs extra')
    def test_mcap(self):
        from mcap_ros2.writer import Writer
        with Writer(str(self.path)) as writer:
            schema=writer.register_msgdef('sensor_msgs/msg/JointState','string[] name\nfloat64[] position\nfloat64[] effort')
            for i in range(5):
                writer.write_message('/joint_states',schema,{'name':['arm'],'position':[float(i)],'effort':[0.]},log_time=10**8*(i+1))
        r,dt=ros2_mcap(self.path,'A')
        self.assertAlmostEqual(dt,.1)
        self.assertEqual(len(r.frames),5)

    def test_rosbag_missing_dependency(self):
        blocked = {
            'rosbags': None,
            'rosbags.highlevel': None,
            'rosbags.highlevel.anyreader': None,
        }
        with patch.dict(sys.modules, blocked):
            for fn in (rosbag, ros1_bag, ros2_db3):
                with self.assertRaisesRegex(ValueError, r"pip install 'policydiff\[ros\]'"):
                    fn(self.path, 'A')

    @unittest.skipUnless(importlib.util.find_spec('rosbags'), 'ros extra')
    def test_ros1_bag(self):
        import numpy as np
        from rosbags.rosbag1 import Writer
        from rosbags.typesys import Stores, get_typestore

        ts = get_typestore(Stores.ROS1_NOETIC)
        JointState = ts.types['sensor_msgs/msg/JointState']
        Header = ts.types['std_msgs/msg/Header']
        Time = ts.types['builtin_interfaces/msg/Time']
        String = ts.types['std_msgs/msg/String']

        bag_path = self.path.parent / 'sample.bag'
        with Writer(bag_path) as writer:
            c_js = writer.add_connection('/joint_states', JointState.__msgtype__, typestore=ts)
            c_str = writer.add_connection('/chatter', String.__msgtype__, typestore=ts)
            for i in range(5):
                t_ns = 10**8 * (i + 1)
                msg = JointState(
                    header=Header(seq=i, stamp=Time(sec=t_ns // 10**9, nanosec=t_ns % 10**9), frame_id=''),
                    name=['shoulder', 'elbow'],
                    position=np.array([float(i) * 2.0, float(i)]),
                    velocity=np.array([0.5 + i, 0.25 + i]),
                    effort=np.array([1.5 + i, 0.5 + i]),
                )
                writer.write(c_js, t_ns, ts.serialize_ros1(msg, JointState.__msgtype__))
                writer.write(c_str, t_ns, ts.serialize_ros1(String(data='ok'), String.__msgtype__))

        for loader in (rosbag, ros1_bag):
            r, dt = loader(bag_path, 'A')
            self.assertAlmostEqual(dt, 0.1)
            self.assertEqual(r.schema, [['elbow', 'shoulder'], ['elbow effort', 'shoulder effort']])
            self.assertEqual(len(r.frames), 5)
            # frame layout: [reward, elbow, shoulder, elbow effort, shoulder effort, jpeg]
            self.assertEqual(r.frames[2][1:5], [2.0, 4.0, 2.5, 3.5])

        r_vel, dt_vel = rosbag(bag_path, 'A', action='velocity')
        self.assertAlmostEqual(dt_vel, 0.1)
        self.assertEqual(r_vel.schema, [['elbow', 'shoulder'], ['elbow velocity', 'shoulder velocity']])
        self.assertEqual(r_vel.frames[1][3:5], [1.25, 1.5])

        with self.assertRaisesRegex(ValueError, '/missing.*joint_states'):
            rosbag(bag_path, 'A', topic='/missing')
        with self.assertRaisesRegex(ValueError, 'JointState'):
            rosbag(bag_path, 'A', topic='/chatter')
        with self.assertRaisesRegex(ValueError, 'Unsupported action field'):
            rosbag(bag_path, 'A', action='torque')
        with self.assertRaisesRegex(ValueError, 'Missing ROS bag path'):
            rosbag(self.path.parent / 'does_not_exist.bag', 'A')

    @unittest.skipUnless(importlib.util.find_spec('rosbags'), 'ros extra')
    def test_ros2_db3(self):
        import numpy as np
        from rosbags.rosbag2 import Writer
        from rosbags.typesys import Stores, get_typestore

        ts = get_typestore(Stores.ROS2_HUMBLE)
        JointState = ts.types['sensor_msgs/msg/JointState']
        Header = ts.types['std_msgs/msg/Header']
        Time = ts.types['builtin_interfaces/msg/Time']

        bag_dir = self.path.parent / 'ros2_bag'
        with Writer(bag_dir, version=9) as writer:
            c_js = writer.add_connection('/joint_states', JointState.__msgtype__, typestore=ts)
            c_vel = writer.add_connection('/vel_only', JointState.__msgtype__, typestore=ts)
            for i in range(5):
                t_ns = 10**8 * (i + 1)
                header = Header(stamp=Time(sec=t_ns // 10**9, nanosec=t_ns % 10**9), frame_id='')
                msg = JointState(
                    header=header,
                    name=['shoulder', 'elbow'],
                    position=np.array([float(i) * 2.0, float(i)]),
                    velocity=np.array([0.5 + i, 0.25 + i]),
                    effort=np.array([1.5 + i, 0.5 + i]),
                )
                writer.write(c_js, t_ns, ts.serialize_cdr(msg, JointState.__msgtype__))
                vel_msg = JointState(
                    header=header,
                    name=['shoulder', 'elbow'],
                    position=np.array([float(i) * 2.0, float(i)]),
                    velocity=np.array([0.5 + i, 0.25 + i]),
                    effort=np.array([], dtype=np.float64),
                )
                writer.write(c_vel, t_ns, ts.serialize_cdr(vel_msg, JointState.__msgtype__))

        db3_file = next(bag_dir.glob('*.db3'))
        standalone_db3 = self.path.parent / 'standalone.db3'
        shutil.copy(db3_file, standalone_db3)
        no_meta_dir = self.path.parent / 'db3_dir_no_meta'
        no_meta_dir.mkdir()
        shutil.copy(db3_file, no_meta_dir / 'part_0.db3')

        for target in (bag_dir, db3_file, standalone_db3, no_meta_dir):
            r, dt = ros2_db3(target, 'B')
            self.assertAlmostEqual(dt, 0.1)
            self.assertEqual(r.schema, [['elbow', 'shoulder'], ['elbow effort', 'shoulder effort']])
            self.assertEqual(len(r.frames), 5)
            self.assertEqual(r.frames[2][1:5], [2.0, 4.0, 2.5, 3.5])

        # Verify velocity fallback when effort array is empty.
        with self.assertRaisesRegex(ValueError, "action='velocity'"):
            rosbag(bag_dir, 'B', topic='/vel_only')
        r_auto, dt_auto = rosbag(bag_dir, 'B', topic='/vel_only', action='auto')
        self.assertAlmostEqual(dt_auto, 0.1)
        self.assertEqual(r_auto.schema, [['elbow', 'shoulder'], ['elbow velocity', 'shoulder velocity']])
        self.assertEqual(r_auto.frames[1][3:5], [1.25, 1.5])

        # Verify paired save works cleanly with two rosbag runs.
        a_run, dt_a = rosbag(bag_dir, 'A')
        b_run, dt_b = ros2_db3(db3_file, 'B')
        self.assertAlmostEqual(dt_a, dt_b)
        pair_file = self.path.parent / 'pair.json'
        save(pair_file, a_run, b_run, dt=dt_a, task='ROS bag')
        self.assertTrue(pair_file.is_file())

    @unittest.skipUnless(importlib.util.find_spec('mujoco'),'sim extra')
    def test_model(self):
        import gymnasium as gym
        path=Path(gym.__file__).parent/'envs/mujoco/assets/hopper.xml'
        skeleton(self.a,path,[[0,1.25,0,0,0,0]]*20)
        self.assertEqual(len(self.a.skeleton['poses'][0]),4)

    @unittest.skipUnless(importlib.util.find_spec('stable_baselines3'),'sb3 extra')
    def test_checkpoint(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        env=gym.make('Pendulum-v1')
        PPO('MlpPolicy',env,n_steps=8,batch_size=8).save(self.path)
        self.assertEqual(len(sb3(self.path,'ppo',env,'A',42,5).frames),5)
        runner=SB3Runner.load(self.path,'ppo',name='PPO')
        self.assertIsInstance(runner,PolicyRunner)
        eps=evaluate_runners(env,runner,runner,seeds=[42],steps=5,same_input=True)
        self.assertEqual(len(eps[0]['same_input']),5)
        for frame,alt in zip(eps[0]['runs'][0]['frames'],eps[0]['same_input']):
            self.assertAlmostEqual(frame[4],alt[0],places=6)
        env.close()

    def test_hdf5_missing_extra(self):
        with patch.dict(sys.modules, {'h5py': None}):
            with self.assertRaisesRegex(ValueError, r"pip install 'policydiff\[hdf5\]'"):
                hdf5(self.path, 'A')
            with self.assertRaisesRegex(ValueError, r"pip install 'policydiff\[hdf5\]'"):
                hdf5_episodes(self.path)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_robomimic(self):
        import h5py
        import numpy as np

        h5_path = self.path.with_suffix('.hdf5')
        with h5py.File(h5_path, 'w') as f:
            data = f.create_group('data')
            data.attrs['env_args'] = json.dumps({
                'env_name': 'Lift',
                'type': 1,
                'env_kwargs': {'control_freq': 20},
            })
            for idx, offset in ((0, 0.0), (2, 10.0), (10, 20.0)):
                demo = data.create_group(f'demo_{idx}')
                obs = demo.create_group('obs')
                obs.create_dataset('robot0_eef_pos', data=np.arange(15, dtype=np.float32).reshape(5, 3) + offset)
                obs.create_dataset('robot0_gripper_qpos', data=np.full((5, 2), offset + 1.0, dtype=np.float32))
                obs.create_dataset('contact_flag', data=np.array([0, 1, 1, 0, 1], dtype=np.int32))
                obs.create_dataset('agentview_image', data=np.zeros((5, 8, 8, 3), dtype=np.uint8))
                obs.create_dataset('depth_map', data=np.zeros((5, 8, 8), dtype=np.float32))
                obs.create_dataset('compressed_cam', data=np.zeros((5, 16), dtype=np.uint8))
                demo.create_dataset('actions', data=np.linspace(0, 1, 20, dtype=np.float32).reshape(5, 4) + offset)
                demo.create_dataset('actions_abs', data=np.ones((5, 2), dtype=np.float32) * (offset + 2.0))
                demo.create_dataset('rewards', data=np.array([0.0, 0.0, 0.5, 0.5, 1.0], dtype=np.float32))

        self.assertEqual(hdf5_episodes(h5_path), ['demo_0', 'demo_2', 'demo_10'])

        run_a, dt_a = hdf5(h5_path, 'Baseline')
        self.assertAlmostEqual(dt_a, 0.05)
        self.assertEqual(run_a.source, 'Hardware')
        self.assertEqual(len(run_a.frames), 5)
        self.assertEqual(
            run_a.schema[0],
            [
                'contact_flag',
                'robot0_eef_pos 0',
                'robot0_eef_pos 1',
                'robot0_eef_pos 2',
                'robot0_gripper_qpos 0',
                'robot0_gripper_qpos 1',
            ],
        )
        self.assertEqual(run_a.schema[1], ['Action 0', 'Action 1', 'Action 2', 'Action 3'])
        self.assertAlmostEqual(sum(frame[0] for frame in run_a.frames), 2.0)

        run_b, dt_b = hdf5(h5_path, 'Candidate', demo=2, source='Simulation')
        self.assertAlmostEqual(dt_b, 0.05)
        self.assertEqual(run_b.source, 'Simulation')
        self.assertAlmostEqual(run_b.frames[0][2], 10.0)

        pair_path = self.path.with_suffix('.json')
        save(pair_path, run_a, run_b, dt=dt_a, task='Lift')
        self.assertEqual(len(report(pair_path)), 1)

        filtered, dt_override = hdf5(
            h5_path,
            'Filtered',
            demo='demo_10',
            dt=0.1,
            obs_keys=['robot0_gripper_qpos', 'robot0_eef_pos'],
            action_key='actions_abs',
        )
        self.assertAlmostEqual(dt_override, 0.1)
        self.assertEqual(
            filtered.schema[0],
            [
                'robot0_gripper_qpos 0',
                'robot0_gripper_qpos 1',
                'robot0_eef_pos 0',
                'robot0_eef_pos 1',
                'robot0_eef_pos 2',
            ],
        )
        self.assertEqual(filtered.schema[1], ['Action 0', 'Action 1'])
        self.assertAlmostEqual(filtered.frames[0][1], 21.0)
        self.assertAlmostEqual(filtered.frames[0][6], 22.0)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_libero(self):
        import h5py
        import numpy as np

        h5_path = self.path.with_suffix('.hdf5')
        with h5py.File(h5_path, 'w') as f:
            data = f.create_group('data')
            data.attrs['env_args'] = json.dumps({
                'env_name': 'LIBERO_Spatial',
                'control_freq': 20,
            })
            demo = data.create_group('demo_0')
            obs = demo.create_group('obs')
            obs.create_dataset('ee_pos', data=np.zeros((4, 3), dtype=np.float64))
            obs.create_dataset('gripper_states', data=np.ones((4, 2), dtype=np.float64))
            obs.create_dataset('joint_states', data=np.arange(28, dtype=np.float64).reshape(4, 7))
            obs.create_dataset('agentview_rgb', data=np.zeros((4, 16, 16, 3), dtype=np.uint8))
            obs.create_dataset('eye_in_hand_rgb', data=np.zeros((4, 16, 16, 3), dtype=np.uint8))
            demo.create_dataset('actions', data=np.full((4, 7), 0.25, dtype=np.float64))
            demo.create_dataset('rewards', data=np.array([[0.0], [0.0], [0.0], [1.0]], dtype=np.float64))

        self.assertEqual(hdf5_episodes(h5_path), ['demo_0'])
        run, dt = hdf5(h5_path, 'LIBERO')
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(len(run.frames), 4)
        self.assertEqual(len(run.schema[0]), 3 + 2 + 7)
        self.assertEqual(len(run.schema[1]), 7)
        self.assertFalse(any('rgb' in col for col in run.schema[0]))
        self.assertAlmostEqual(sum(frame[0] for frame in run.frames), 1.0)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_aloha(self):
        import h5py
        import numpy as np

        h5_path = self.path.with_suffix('.hdf5')
        with h5py.File(h5_path, 'w') as f:
            f.attrs['fps'] = 50
            obs = f.create_group('observations')
            obs.create_dataset('qpos', data=np.arange(12, dtype=np.float32).reshape(4, 3))
            obs.create_dataset('qvel', data=np.ones((4, 3), dtype=np.float32))
            obs.create_dataset('effort', data=np.full((4, 3), 2.0, dtype=np.float32))
            imgs = obs.create_group('images')
            imgs.create_dataset('cam_high', data=np.zeros((4, 8, 8, 3), dtype=np.uint8))
            f.create_dataset('action', data=np.full((4, 3), -0.5, dtype=np.float32))
            f.create_dataset('rewards', data=np.array([0.0, 0.25, 0.25, 0.5], dtype=np.float32))

        self.assertEqual(hdf5_episodes(h5_path), ['/'])
        run, dt = hdf5(h5_path, 'ALOHA', demo='/')
        self.assertAlmostEqual(dt, 0.02)
        self.assertEqual(
            run.schema[0],
            [
                'qpos 0', 'qpos 1', 'qpos 2',
                'qvel 0', 'qvel 1', 'qvel 2',
                'effort 0', 'effort 1', 'effort 2',
            ],
        )
        self.assertEqual(run.schema[1], ['Action 0', 'Action 1', 'Action 2'])
        self.assertAlmostEqual(sum(frame[0] for frame in run.frames), 1.0)

        qpos_only, _ = hdf5(h5_path, 'ALOHA', obs_keys=['qpos'])
        self.assertEqual(qpos_only.schema[0], ['qpos 0', 'qpos 1', 'qpos 2'])

        with self.assertRaises(ValueError):
            hdf5(h5_path, 'ALOHA', demo='demo_0')

        # Minimal ALOHA file without fps/dt attrs or optional datasets
        minimal_path = self.path.with_name('aloha_minimal.hdf5')
        with h5py.File(minimal_path, 'w') as f:
            obs = f.create_group('observations')
            obs.create_dataset('qpos', data=np.zeros((3, 2), dtype=np.float32))
            f.create_dataset('action', data=np.ones((3, 2), dtype=np.float32))

        with self.assertRaisesRegex(ValueError, r'dt'):
            hdf5(minimal_path, 'NoRate')

        run_explicit, dt_explicit = hdf5(minimal_path, 'ExplicitDt', dt=0.04)
        self.assertAlmostEqual(dt_explicit, 0.04)
        self.assertEqual(run_explicit.schema[0], ['qpos 0', 'qpos 1'])
        self.assertEqual(sum(frame[0] for frame in run_explicit.frames), 0.0)

        with h5py.File(minimal_path, 'a') as f:
            f.attrs['dt'] = 0.025
        _, dt_attr = hdf5(minimal_path, 'AttrDt')
        self.assertAlmostEqual(dt_attr, 0.025)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_errors(self):
        import h5py
        import numpy as np

        with self.assertRaises(ValueError):
            hdf5(self.path.with_name('nonexistent.hdf5'), 'Missing')

        bad_file = self.path.with_name('not_hdf5.hdf5')
        bad_file.write_text('not an hdf5 file', encoding='utf8')
        with self.assertRaises(ValueError):
            hdf5(bad_file, 'Bad')

        unknown_path = self.path.with_name('unknown.hdf5')
        with h5py.File(unknown_path, 'w') as f:
            f.create_dataset('foo', data=np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            hdf5_episodes(unknown_path)
        with self.assertRaises(ValueError):
            hdf5(unknown_path, 'Unknown', dt=0.05)

        mismatch_path = self.path.with_name('mismatch.hdf5')
        with h5py.File(mismatch_path, 'w') as f:
            data = f.create_group('data')
            demo = data.create_group('demo_0')
            obs = demo.create_group('obs')
            obs.create_dataset('q', data=np.zeros((5, 2), dtype=np.float32))
            obs.create_dataset('img', data=np.zeros((5, 4, 4, 3), dtype=np.uint8))
            demo.create_dataset('actions', data=np.zeros((4, 2), dtype=np.float32))

        with self.assertRaisesRegex(ValueError, r'frames'):
            hdf5(mismatch_path, 'Mismatch', dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'BadDemo', demo='demo_99', dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'BadObs', obs_keys=['missing'], dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'ImgObs', obs_keys=['img'], dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'EmptyObs', obs_keys=[], dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'BadDt', dt=0.0)


class AdapterRegistryTests(unittest.TestCase):
    def test_builtin_adapters_registered_and_conform_to_protocol(self):
        adapters = list_adapters()
        names = [a.name for a in adapters]
        self.assertIn("native", names)
        self.assertIn("lerobot", names)
        self.assertIn("ros2_mcap", names)
        for adapter in adapters:
            self.assertIsInstance(adapter, Adapter)
        self.assertIsNone(get_adapter("native").extra)
        self.assertEqual(get_adapter("lerobot").extra, "logs")
        self.assertEqual(get_adapter("ros2_mcap").extra, "logs")
        with self.assertRaises(KeyError):
            get_adapter("does_not_exist")

    def test_register_custom_adapter_and_reject_invalid_or_duplicate(self):
        class DummyAdapter:
            name = "dummy"
            extra = None

            def detect(self, path):
                return Path(path).suffix == ".dummy"

            def episodes(self, path):
                return [EpisodeRef(id="only")]

            def load(self, path, ref, mapping=None):
                run = Run("dummy")
                run.log({"s": 1.0}, {"a": 2.0})
                run.log({"s": 2.0}, {"a": 3.0})
                return run, 0.1

        with patch.dict(_ADAPTERS, dict(_ADAPTERS), clear=True):
            dummy = register_adapter(DummyAdapter())
            self.assertIs(get_adapter("dummy"), dummy)
            with self.assertRaises(ValueError):
                register_adapter(DummyAdapter())
            replacement = DummyAdapter()
            register_adapter(replacement, replace=True)
            self.assertIs(get_adapter("dummy"), replacement)
            with self.assertRaises(TypeError):
                register_adapter(object())

            with TemporaryDirectory() as tmp:
                p = Path(tmp) / "sample.dummy"
                p.write_text("hi", encoding="utf8")
                self.assertIs(detect_adapter(p), replacement)

    def test_detect_adapter_on_fixtures_and_errors(self):
        self.assertEqual(detect_adapter(FIXTURES / "native.json").name, "native")
        self.assertEqual(detect_adapter(FIXTURES / "lerobot.parquet").name, "lerobot")
        self.assertEqual(detect_adapter(FIXTURES / "ros2.mcap").name, "ros2_mcap")

        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                detect_adapter(missing)

            plain_cfg = Path(tmp) / "config.json"
            plain_cfg.write_text(json.dumps({"lr": 0.001}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "No adapter recognized"):
                detect_adapter(plain_cfg)

            class AlwaysMatches:
                name = "always"
                extra = None

                def detect(self, path):
                    return True

                def episodes(self, path):
                    return []

                def load(self, path, ref, mapping=None):
                    raise NotImplementedError

            with patch.dict(_ADAPTERS, dict(_ADAPTERS), clear=True):
                register_adapter(AlwaysMatches())
                with self.assertRaisesRegex(ValueError, "Multiple adapters matched"):
                    detect_adapter(FIXTURES / "native.json")

    def test_missing_optional_dependencies_give_exact_install_hint(self):
        with patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            adapter = detect_adapter(FIXTURES / "lerobot.parquet")
            self.assertEqual(adapter.name, "lerobot")
            with self.assertRaises(MissingExtraError) as ctx:
                adapter.episodes(FIXTURES / "lerobot.parquet")
            self.assertIsInstance(ctx.exception, ImportError)
            self.assertEqual(ctx.exception.extra, "logs")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

            with self.assertRaises(MissingExtraError) as ctx:
                lerobot(FIXTURES / "lerobot.parquet", 0, "A")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

        with patch.dict(sys.modules, {"mcap_ros2": None, "mcap_ros2.decoder": None}):
            adapter = detect_adapter(FIXTURES / "ros2.mcap")
            self.assertEqual(adapter.name, "ros2_mcap")
            with self.assertRaises(MissingExtraError) as ctx:
                adapter.episodes(FIXTURES / "ros2.mcap")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

            with self.assertRaises(MissingExtraError) as ctx:
                ros2_mcap(FIXTURES / "ros2.mcap", "A")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

        with TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "mapping.yaml"
            yaml_path.write_text("renames:\n  joint_0: Hip\n", encoding="utf8")
            with patch.dict(sys.modules, {"yaml": None}):
                with self.assertRaises(MissingExtraError) as ctx:
                    FieldMapping.from_file(yaml_path)
                self.assertEqual(ctx.exception.extra, "yaml")
                self.assertIn("pip install 'policydiff[yaml]'", str(ctx.exception))


class FieldMappingTests(unittest.TestCase):
    def test_json_mapping_load_and_transform(self):
        cfg = {
            "state": ["joint_0", "joint_1"],
            "action": "cmd_0",
            "renames": {"joint_0": "Hip", "cmd_0": "Hip torque"},
            "units": {
                "Hip": "rad",
                "joint_1": {"unit": "deg", "scale": 57.29577951308232},
                "Hip torque": {"unit": "Nm", "scale": 2.0},
            },
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mapping.json"
            path.write_text(json.dumps(cfg), encoding="utf8")
            mapping = load_mapping(path)

        self.assertIsInstance(mapping, FieldMapping)
        self.assertEqual(mapping.state, ["joint_0", "joint_1"])
        self.assertEqual(mapping.action, ["cmd_0"])
        self.assertEqual(mapping.units["Hip"], UnitSpec(unit="rad", scale=1.0))

        state, action = mapping.apply(
            {"joint_0": 0.5, "joint_1": 1.0},
            {"cmd_0": 3.0},
        )
        self.assertEqual(list(state), ["Hip (rad)", "joint_1 (deg)"])
        self.assertAlmostEqual(state["Hip (rad)"], 0.5)
        self.assertAlmostEqual(state["joint_1 (deg)"], 57.29577951308232)
        self.assertEqual(action, {"Hip torque (Nm)": 6.0})

    def test_unit_suffix_not_duplicated_and_scale_only_supported(self):
        mapping = FieldMapping(
            renames={"q": "Angle (rad)"},
            units={"Angle (rad)": "rad", "u": 0.5},
        )
        state, action = mapping.apply({"q": 1.0}, {"u": 4.0})
        self.assertEqual(state, {"Angle (rad)": 1.0})
        self.assertEqual(action, {"u": 2.0})

    def test_mapping_validation_errors(self):
        with self.assertRaisesRegex(ValueError, "Unknown field-mapping keys"):
            FieldMapping.from_dict({"rename": {"a": "b"}})
        with self.assertRaisesRegex(ValueError, "Unit scale"):
            UnitSpec(scale=float("nan"))
        with self.assertRaisesRegex(ValueError, "Unit scale"):
            UnitSpec(scale=True)
        with self.assertRaisesRegex(ValueError, "Duplicate signal name"):
            FieldMapping(renames={"a": "x", "b": "x"}).transform_group({"a": 1.0, "b": 2.0})

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "yaml extra")
    def test_yaml_mapping_file(self):
        yaml_text = (
            "state:\n"
            "  - joint_0\n"
            "action:\n"
            "  - cmd_0\n"
            "renames:\n"
            "  joint_0: Shoulder\n"
            "  cmd_0: Motor\n"
            "units:\n"
            "  Shoulder:\n"
            "    unit: deg\n"
            "    scale: 10.0\n"
            "  Motor: Nm\n"
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mapping.yaml"
            path.write_text(yaml_text, encoding="utf8")
            adapter = get_adapter("native")
            refs = adapter.episodes(FIXTURES / "native.json")
            run, dt = adapter.load(FIXTURES / "native.json", refs[0], mapping=path)
        self.assertEqual(dt, 0.05)
        self.assertEqual(run.schema, [["Shoulder (deg)"], ["Motor (Nm)"]])
        self.assertAlmostEqual(run.frames[2][1], 2.0)
        self.assertAlmostEqual(run.frames[2][2], 1.0)


class NativeAdapterTests(unittest.TestCase):
    def test_native_adapter_end_to_end_and_mapping(self):
        path = FIXTURES / "native.json"
        adapter = detect_adapter(path)
        self.assertEqual(adapter.name, "native")
        refs = adapter.episodes(path)
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0].id, "0:0")
        self.assertEqual(refs[0].task, "Reach")
        self.assertEqual(refs[0].seed, 7)
        self.assertEqual(refs[0].name, "Baseline")
        self.assertEqual(refs[1].id, "0:1")
        self.assertEqual(refs[1].name, "Candidate")

        run_a, dt_a = adapter.load(path, refs[0])
        run_b, dt_b = adapter.load(path, refs[1])
        self.assertEqual(dt_a, 0.05)
        self.assertEqual(dt_b, 0.05)
        self.assertEqual(run_a.schema, [["joint_0", "joint_1"], ["cmd_0", "cmd_1"]])
        self.assertEqual(len(run_a.frames), 4)
        self.assertAlmostEqual(run_a.frames[1][0], 1.0)
        self.assertAlmostEqual(run_b.frames[0][1], 0.05)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "roundtrip.json"
            save(out, run_a, run_b, dt=dt_a, seed=refs[0].seed, task=refs[0].task)
            validate(json.loads(out.read_text(encoding="utf8"))[0])

            mapping_path = Path(tmp) / "map.json"
            mapping_path.write_text(
                json.dumps(
                    {
                        "state": ["joint_1"],
                        "action": ["cmd_0"],
                        "renames": {"joint_1": "Elbow", "cmd_0": "Torque"},
                        "units": {
                            "Elbow": {"unit": "rad", "scale": 2.0},
                            "Torque": "Nm",
                        },
                    }
                ),
                encoding="utf8",
            )
            mapped, dt_m = adapter.load(path, refs[0], mapping=mapping_path)
            self.assertEqual(dt_m, 0.05)
            self.assertEqual(mapped.schema, [["Elbow (rad)"], ["Torque (Nm)"]])
            self.assertAlmostEqual(mapped.frames[3][1], 1.2)
            self.assertAlmostEqual(mapped.frames[3][2], 1.5)

    def test_native_adapter_gzip_and_legacy_hopper(self):
        adapter = get_adapter("native")
        with TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "native.json.gz"
            gz_path.write_bytes(gzip.compress((FIXTURES / "native.json").read_bytes()))
            self.assertEqual(detect_adapter(gz_path).name, "native")
            refs = adapter.episodes(gz_path)
            run, dt = adapter.load(gz_path, refs[0])
            self.assertEqual(dt, 0.05)
            self.assertEqual(len(run.frames), 4)

        self.assertTrue(adapter.detect(DEMO))
        demo_refs = adapter.episodes(DEMO)
        self.assertGreaterEqual(len(demo_refs), 2)
        hopper_run, hopper_dt = adapter.load(DEMO, demo_refs[0])
        self.assertAlmostEqual(hopper_dt, 0.008)
        self.assertEqual(hopper_run.schema[1], ["hip", "knee", "ankle"])
        self.assertEqual(len(hopper_run.schema[0]), 11)

    def test_native_adapter_errors(self):
        adapter = get_adapter("native")
        path = FIXTURES / "native.json"
        with self.assertRaises(ValueError):
            adapter.load(path, EpisodeRef(id="99:0"))
        with self.assertRaisesRegex(ValueError, "Unknown native state field"):
            adapter.load(path, EpisodeRef(id="0:0"), mapping={"state": ["nope"]})


class LeRobotAdapterTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "logs extra")
    def test_lerobot_adapter_and_mapping_and_wrapper(self):
        path = FIXTURES / "lerobot.parquet"
        adapter = detect_adapter(path)
        self.assertEqual(adapter.name, "lerobot")
        refs = adapter.episodes(path)
        self.assertEqual([r.id for r in refs], [0, 1])
        self.assertEqual(refs[0].meta["frames"], 4)
        self.assertEqual(refs[1].meta["frames"], 3)

        run0, dt0 = adapter.load(path, refs[0])
        self.assertAlmostEqual(dt0, 0.1)
        self.assertEqual(run0.schema, [["State 0", "State 1"], ["Action 0"]])
        self.assertEqual(len(run0.frames), 4)
        self.assertAlmostEqual(run0.frames[3][0], 1.0)
        self.assertAlmostEqual(run0.frames[2][1], 1.0)
        self.assertAlmostEqual(run0.frames[2][2], 2.0)

        wrapped, dt_w = lerobot(path, 0, "A")
        self.assertAlmostEqual(dt_w, dt0)
        self.assertEqual(wrapped.name, "A")
        self.assertEqual(wrapped.schema, run0.schema)
        self.assertEqual(wrapped.frames, run0.frames)

        mapping = FieldMapping(
            state=["observation.velocity"],
            action=["action"],
            renames={
                "observation.velocity 0": "Vel X",
                "observation.velocity 1": "Vel Y",
                "action 0": "Cmd",
            },
            units={
                "Vel X": {"unit": "m/s", "scale": 10.0},
                "Vel Y": "m/s",
                "Cmd": {"unit": "Nm", "scale": 2.0},
            },
        )
        mapped, dt_m = adapter.load(path, refs[1], mapping=mapping)
        self.assertAlmostEqual(dt_m, 0.1)
        self.assertEqual(
            mapped.schema, [["Vel X (m/s)", "Vel Y (m/s)"], ["Cmd (Nm)"]]
        )
        self.assertEqual(len(mapped.frames), 3)
        self.assertAlmostEqual(mapped.frames[0][1], -1.0)
        self.assertAlmostEqual(mapped.frames[0][3], -1.0)


class Ros2McapAdapterTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mcap_ros2"), "logs extra")
    def test_ros2_mcap_adapter_and_mapping_and_wrapper(self):
        path = FIXTURES / "ros2.mcap"
        adapter = detect_adapter(path)
        self.assertEqual(adapter.name, "ros2_mcap")
        refs = adapter.episodes(path)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].id, "/joint_states")
        self.assertEqual(refs[0].meta["topic"], "/joint_states")
        self.assertEqual(refs[0].meta["messages"], 4)

        run, dt = adapter.load(path, refs[0])
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(
            run.schema, [["elbow", "shoulder"], ["elbow effort", "shoulder effort"]]
        )
        self.assertEqual(len(run.frames), 4)
        self.assertAlmostEqual(run.frames[2][1], 0.4)
        self.assertAlmostEqual(run.frames[2][2], 0.2)

        wrapped, dt_w = ros2_mcap(path, "Arm")
        self.assertAlmostEqual(dt_w, dt)
        self.assertEqual(wrapped.name, "Arm")
        self.assertEqual(wrapped.schema, run.schema)
        self.assertEqual(wrapped.frames, run.frames)

        mapping = FieldMapping(
            state=["position.shoulder", "velocity.elbow"],
            action=["effort"],
            renames={
                "position.shoulder": "Shoulder",
                "velocity.elbow": "Elbow vel",
            },
            units={
                "Shoulder": {"unit": "rad", "scale": 2.0},
                "Elbow vel": "rad/s",
                "elbow effort": "Nm",
                "shoulder effort": {"unit": "Nm", "scale": 10.0},
            },
        )
        mapped, dt_m = adapter.load(path, refs[0], mapping=mapping)
        self.assertAlmostEqual(dt_m, 0.05)
        self.assertEqual(
            mapped.schema,
            [
                ["Shoulder (rad)", "Elbow vel (rad/s)"],
                ["elbow effort (Nm)", "shoulder effort (Nm)"],
            ],
        )
        self.assertAlmostEqual(mapped.frames[2][1], 0.4)
        self.assertAlmostEqual(mapped.frames[2][2], 2.2)
        self.assertAlmostEqual(mapped.frames[2][3], -1.0)
        self.assertAlmostEqual(mapped.frames[2][4], 10.0)


class TabularAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _run_cli(self, *args, code=0):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["policydiff", *map(str, args)]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                status = main()
            except SystemExit as exc:
                status = exc.code
        self.assertEqual(status, code, f"stdout={stdout.getvalue()!r} stderr={stderr.getvalue()!r}")
        return stdout.getvalue(), stderr.getvalue()

    def test_csv_fixture_globs_episode_seed(self):
        csv_path = FIXTURES / "tabular_sample.csv"
        episodes = tabular(
            csv_path,
            time="t",
            state="q_*",
            action="cmd_*",
            reward="reward",
            episode="episode",
            seed="seed",
            name="RobotA",
        )
        self.assertEqual(len(episodes), 2)

        run0, dt0 = episodes[0]
        run1, dt1 = episodes[1]
        self.assertAlmostEqual(dt0, 0.05)
        self.assertAlmostEqual(dt1, 0.05)
        self.assertEqual(run0.name, "RobotA")
        self.assertEqual(run0.schema, [["q_hip", "q_knee"], ["cmd_hip", "cmd_knee"]])
        self.assertEqual(run0.episode, "0")
        self.assertEqual(run0.seed, 7)
        self.assertEqual(run1.episode, "1")
        self.assertEqual(run1.seed, 42)
        self.assertEqual(len(run0.frames), 5)
        self.assertAlmostEqual(run0.frames[2][0], 1.4)
        self.assertAlmostEqual(run0.frames[2][1], 0.20)
        self.assertAlmostEqual(run0.frames[2][3], 0.25)
        self.assertFalse(run0.resampled)

    def test_csv_column_order_dedup_and_unsorted_rows(self):
        csv_path = self.root / "single.csv"
        csv_path.write_text(
            "t,q_0,q_1,u_0,seed\n"
            "0.2,2.0,20.0,-1.0,11\n"
            "0.0,0.0,0.0,1.0,11\n"
            "0.1,1.0,10.0,0.0,11\n",
            encoding="utf-8",
        )
        run, dt = csv_log(
            csv_path,
            time="t",
            state="q_1,q_*,q_0",
            action=["u_0"],
            seed="seed",
        )
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run.name, "single")
        self.assertEqual(run.seed, 11)
        self.assertEqual(run.schema, [["q_1", "q_0"], ["u_0"]])
        self.assertEqual([f[1] for f in run.frames], [0.0, 10.0, 20.0])
        self.assertEqual([f[2] for f in run.frames], [0.0, 1.0, 2.0])
        self.assertEqual([f[3] for f in run.frames], [1.0, 0.0, -1.0])
        self.assertEqual([f[0] for f in run.frames], [0.0, 0.0, 0.0])

    def test_tsv_delimiter(self):
        tsv_path = self.root / "log.tsv"
        tsv_path.write_text(
            "time\tq_a\tcmd_a\n"
            "0.0\t1.0\t0.5\n"
            "0.1\t2.0\t0.25\n",
            encoding="utf-8",
        )
        run, dt = tabular(tsv_path, time="time", state="q_*", action="cmd_*")
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(len(run.frames), 2)

    def test_resample_samples_linear_state_and_zoh_action(self):
        times = [0.0, 0.1, 0.4]
        states = [[0.0, 10.0], [1.0, 20.0], [4.0, 50.0]]
        actions = [[1.0], [2.0], [3.0]]
        rewards = [0.0, 1.0, 4.0]

        grid, out_s, out_a, out_r = resample_samples(
            times, states, actions, dt=0.1, rewards=rewards
        )
        self.assertEqual(len(grid), 5)
        for got, exp in zip(grid, [0.0, 0.1, 0.2, 0.3, 0.4]):
            self.assertAlmostEqual(got, exp)
        for got, exp in zip(out_s, [[0.0, 10.0], [1.0, 20.0], [2.0, 30.0], [3.0, 40.0], [4.0, 50.0]]):
            self.assertAlmostEqual(got[0], exp[0])
            self.assertAlmostEqual(got[1], exp[1])
        # Actions use zero-order hold: 1.0 at t=0.0, 2.0 at t=0.1..0.3, 3.0 at t=0.4
        self.assertEqual([a[0] for a in out_a], [1.0, 2.0, 2.0, 2.0, 3.0])
        # Each reward lands on one frame, so the return stays 5.0.
        self.assertEqual(out_r, [0.0, 1.0, 0.0, 0.0, 4.0])

        # Dict inputs and rewards=None
        _, dict_s, dict_a, none_r = resample_samples(
            [0.0, 0.2],
            [{"q": 0.0}, {"q": 2.0}],
            [{"u": 5.0}, {"u": 9.0}],
            dt=0.1,
            action_method="linear",
            method="zoh",
        )
        self.assertIsNone(none_r)
        self.assertEqual(dict_s, [{"q": 0.0}, {"q": 0.0}, {"q": 2.0}])
        self.assertAlmostEqual(dict_a[1]["u"], 7.0)

    def test_csv_irregular_timestamps_and_resampling(self):
        csv_path = self.root / "irregular.csv"
        csv_path.write_text(
            "t,q_0,cmd_0,r\n"
            "0.00,0.0,1.0,0.0\n"
            "0.05,0.5,2.0,0.5\n"
            "0.10,1.0,3.0,1.0\n"
            "0.25,2.5,4.0,2.5\n"
            "0.30,3.0,5.0,3.0\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "irregular"):
            csv_log(csv_path, time="t", state="q_*", action="cmd_*", reward="r")

        # resample_irregular=True picks median delta (0.05)
        run_auto, dt_auto = csv_log(
            csv_path,
            time="t",
            state="q_*",
            action="cmd_*",
            reward="r",
            resample_irregular=True,
        )
        self.assertAlmostEqual(dt_auto, 0.05)
        self.assertTrue(run_auto.resampled)
        self.assertEqual(len(run_auto.frames), 7)  # 0.00 .. 0.30 step 0.05
        # At t=0.15 (index 3): state linearly interpolated to 1.5, action ZOH held at 3.0
        self.assertAlmostEqual(run_auto.frames[3][1], 1.5)
        self.assertAlmostEqual(run_auto.frames[3][2], 3.0)
        self.assertAlmostEqual(sum(f[0] for f in run_auto.frames), 7.0)

        # Explicit dt resamples to requested interval
        run_dt, dt_explicit = csv_log(
            csv_path, time="t", state="q_*", action="cmd_*", reward="r", dt=0.1
        )
        self.assertAlmostEqual(dt_explicit, 0.1)
        self.assertTrue(run_dt.resampled)
        self.assertEqual(len(run_dt.frames), 4)  # 0.0, 0.1, 0.2, 0.3
        self.assertAlmostEqual(run_dt.frames[2][1], 2.0)
        self.assertAlmostEqual(sum(f[0] for f in run_dt.frames), 7.0)
        self.assertAlmostEqual(run_dt.frames[2][2], 3.0)

    def test_tabular_error_cases(self):
        csv_path = FIXTURES / "tabular_sample.csv"
        with self.assertRaisesRegex(ValueError, "missing_\\*"):
            csv_log(csv_path, time="t", state="missing_*", action="cmd_*")
        with self.assertRaisesRegex(ValueError, "Time column"):
            csv_log(csv_path, time="nope", state="q_*", action="cmd_*")
        with self.assertRaisesRegex(ValueError, "Reward column"):
            csv_log(csv_path, time="t", state="q_*", action="cmd_*", reward="missing")
        with self.assertRaisesRegex(ValueError, "Episode column"):
            csv_log(csv_path, time="t", state="q_*", action="cmd_*", episode="missing")
        with self.assertRaisesRegex(ValueError, "Seed column"):
            csv_log(csv_path, time="t", state="q_*", action="cmd_*", seed="missing")
        with self.assertRaisesRegex(ValueError, "Unsupported tabular file extension"):
            tabular(self.root / "bad.txt", time="t", state="q", action="u")

        # Conflicting seeds within a single episode
        bad_seed = self.root / "bad_seed.csv"
        bad_seed.write_text("t,q,u,s\n0.0,1,2,7\n0.1,2,3,8\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Conflicting seed"):
            csv_log(bad_seed, time="t", state="q", action="u", seed="s")

        # Duplicate timestamps
        dup_t = self.root / "dup_t.csv"
        dup_t.write_text("t,q,u\n0.0,1,2\n0.0,2,3\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            csv_log(dup_t, time="t", state="q", action="u", resample_irregular=True)

        # Non-finite value
        nan_csv = self.root / "nan.csv"
        nan_csv.write_text("t,q,u\n0.0,nan,1\n0.1,2,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            csv_log(nan_csv, time="t", state="q", action="u")

        # Non-integer seed
        float_seed = self.root / "float_seed.csv"
        float_seed.write_text("t,q,u,s\n0.0,1,2,3.5\n0.1,2,3,3.5\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Expected integer seed"):
            csv_log(float_seed, time="t", state="q", action="u", seed="s")

        # Resample validation errors
        with self.assertRaises(ValueError):
            resample_samples([0.0, 0.1], [[1.0], [2.0]], [[0.0], [0.0]], dt=-0.1)
        with self.assertRaises(ValueError):
            resample_samples([0.0, 0.05], [[1.0], [2.0]], [[0.0], [0.0]], dt=0.1)
        with self.assertRaises(ValueError):
            resample_samples([0.0, 0.1], [[1.0], [2.0]], [[0.0], [0.0]], dt=0.1, method="cubic")

    def test_parquet_missing_dependency_hint(self):
        pq_path = FIXTURES / "tabular_sample.parquet"
        with patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            with self.assertRaisesRegex(ImportError, r"pip install 'policydiff\[logs\]'"):
                parquet_log(pq_path, time="t", state="q_*", action="cmd_*")

    def test_cli_tabular_gzip_output(self):
        csv_a = FIXTURES / "tabular_sample.csv"
        out_single = self.root / "single.json.gz"
        self._run_cli(
            "tabular",
            "--time", "t",
            "--state", "q_*",
            "--action", "cmd_*",
            "--episode", "episode",
            "--seed", "seed",
            csv_a,
            out_single,
        )
        raw = out_single.read_bytes()
        self.assertTrue(raw.startswith(b"\x1f\x8b"))
        single_data = json.loads(gzip.decompress(raw).decode("utf8"))
        self.assertEqual(len(single_data), 2)
        doc_out, _ = self._run_cli("doctor", out_single, "--json")
        self.assertEqual(json.loads(doc_out)["errors"], [])

        out_pair = self.root / "pair.json.gz"
        self._run_cli(
            "tabular",
            csv_a,
            csv_a,
            "-o", out_pair,
            "--time", "t",
            "--state", "q_*",
            "--action", "cmd_*",
            "--episode", "episode",
            "--seed", "seed",
        )
        raw = out_pair.read_bytes()
        self.assertTrue(raw.startswith(b"\x1f\x8b"))
        pair_data = json.loads(gzip.decompress(raw).decode("utf8"))
        self.assertEqual(len(pair_data), 2)
        self.assertTrue(all(len(ep["runs"]) == 2 for ep in pair_data))
        diff_out, _ = self._run_cli("diff", out_pair, "--json")
        self.assertEqual(len(json.loads(diff_out)["episodes"]), 2)

    def test_cli_tabular_single_and_paired_and_diff(self):
        csv_a = FIXTURES / "tabular_sample.csv"
        csv_b = self.root / "candidate.csv"
        csv_b.write_text(
            "t,episode,seed,q_hip,q_knee,cmd_hip,cmd_knee,reward\n"
            "0.00,0,7,0.00,0.12,0.45,-0.20,1.0\n"
            "0.05,0,7,0.11,0.16,0.45,-0.20,1.3\n"
            "0.10,0,7,0.22,0.27,0.20,-0.10,1.5\n"
            "0.15,0,7,0.31,0.31,0.20,-0.10,1.7\n"
            "0.20,0,7,0.42,0.36,0.00,0.00,1.9\n"
            "0.00,1,42,0.05,0.01,0.35,0.10,0.5\n"
            "0.05,1,42,0.16,0.06,0.35,0.10,0.6\n"
            "0.10,1,42,0.26,0.16,0.15,0.05,0.8\n"
            "0.15,1,42,0.36,0.21,0.15,0.05,1.0\n"
            "0.20,1,42,0.46,0.26,0.00,0.00,1.2\n",
            encoding="utf-8",
        )

        # Single-run multi-episode conversion (flags before positionals)
        out_single = self.root / "single.json"
        self._run_cli(
            "tabular",
            "--time", "t",
            "--state", "q_*",
            "--action", "cmd_hip",
            "--action", "cmd_knee",
            "--reward", "reward",
            "--episode", "episode",
            "--seed", "seed",
            "--task", "Walk",
            csv_a,
            out_single,
        )
        single_data = json.loads(out_single.read_text(encoding="utf-8"))
        self.assertEqual(len(single_data), 2)
        self.assertEqual([ep["seed"] for ep in single_data], [7, 42])
        self.assertEqual(single_data[0]["task"], "Walk")
        self.assertEqual(single_data[0]["signals"], [["q_hip", "q_knee"], ["cmd_hip", "cmd_knee"]])

        # Doctor accepts the generated single-run trace
        doc_out, _ = self._run_cli("doctor", out_single, "--json")
        self.assertEqual(json.loads(doc_out)["errors"], [])

        # Paired two-file conversion using -o/--output and --dt
        out_pair = self.root / "pair.json"
        self._run_cli(
            "tabular",
            csv_a,
            csv_b,
            "-o", out_pair,
            "--time", "t",
            "--state", "q_*",
            "--action", "cmd_*",
            "--reward", "reward",
            "--episode", "episode",
            "--seed", "seed",
            "--dt", "0.05",
            "--name", "Baseline",
            "--name", "Candidate",
        )
        pair_data = json.loads(out_pair.read_text(encoding="utf-8"))
        self.assertEqual(len(pair_data), 2)
        self.assertEqual(pair_data[0]["runs"][0]["name"], "Baseline")
        self.assertEqual(pair_data[0]["runs"][1]["name"], "Candidate")

        # Diff accepts the paired JSON cleanly
        diff_out, _ = self._run_cli("diff", out_pair, "--actions", "--observations", "--json")
        diff_json = json.loads(diff_out)
        self.assertEqual(len(diff_json["episodes"]), 2)
        self.assertEqual([ep["seed"] for ep in diff_json["episodes"]], [7, 42])

        # Irregular CSV via CLI --resample-irregular
        irreg = self.root / "irreg_cli.csv"
        irreg.write_text("t,q,u\n0.0,0,1\n0.05,1,2\n0.20,4,3\n0.25,5,4\n", encoding="utf-8")
        irreg_out = self.root / "irreg.json"
        self._run_cli("tabular", irreg, irreg_out, "--time", "t", "--state", "q", "--action", "u", code=2)
        self._run_cli(
            "tabular",
            irreg,
            irreg_out,
            "--time", "t",
            "--state", "q",
            "--action", "u",
            "--resample-irregular",
        )
        irreg_data = json.loads(irreg_out.read_text(encoding="utf-8"))
        self.assertEqual(len(irreg_data[0]["runs"][0]["frames"]), 6)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "logs extra")
    def test_parquet_fixture_and_cli(self):
        csv_eps = tabular(
            FIXTURES / "tabular_sample.csv",
            time="t",
            state="q_*",
            action="cmd_*",
            reward="reward",
            episode="episode",
            seed="seed",
            name="Same",
        )
        pq_eps = parquet_log(
            FIXTURES / "tabular_sample.parquet",
            time="t",
            state="q_*",
            action="cmd_*",
            reward="reward",
            episode="episode",
            seed="seed",
            name="Same",
        )
        self.assertEqual(len(pq_eps), len(csv_eps))
        for (rc, dtc), (rp, dtp) in zip(csv_eps, pq_eps):
            self.assertAlmostEqual(dtp, dtc)
            self.assertEqual(rp.schema, rc.schema)
            self.assertEqual(rp.episode, rc.episode)
            self.assertEqual(rp.seed, rc.seed)
            self.assertEqual(rp.frames, rc.frames)

        # CLI pairing CSV and Parquet directly
        pair_out = self.root / "cross_pair.json"
        self._run_cli(
            "tabular",
            FIXTURES / "tabular_sample.csv",
            FIXTURES / "tabular_sample.parquet",
            pair_out,
            "--time", "t",
            "--state", "q_*",
            "--action", "cmd_*",
            "--reward", "reward",
            "--episode", "episode",
            "--seed", "seed",
        )
        diff_out, _ = self._run_cli("diff", pair_out, "--actions", "--observations", "--json")
        for ep in json.loads(diff_out)["episodes"]:
            self.assertAlmostEqual(ep["delta"], 0.0)
            self.assertAlmostEqual(ep["actions"][0]["mae"], 0.0)
            self.assertAlmostEqual(ep["observations"][0]["mae"], 0.0)

        # Parquet irregular resampling and null validation
        import pyarrow as pa
        import pyarrow.parquet as pq

        irreg_pq = self.root / "irreg.parquet"
        pq.write_table(
            pa.table({"t": [0.0, 0.1, 0.4], "q_0": [0.0, 1.0, 4.0], "cmd_0": [10.0, 20.0, 30.0]}),
            irreg_pq,
        )
        run_r, dt_r = tabular(irreg_pq, time="t", state="q_*", action="cmd_*", dt=0.1)
        self.assertAlmostEqual(dt_r, 0.1)
        self.assertTrue(run_r.resampled)
        self.assertEqual([f[1] for f in run_r.frames], [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([f[2] for f in run_r.frames], [10.0, 20.0, 20.0, 20.0, 30.0])

        null_pq = self.root / "nulls.parquet"
        pq.write_table(pa.table({"t": [0.0, 0.1], "q_0": [1.0, None], "cmd_0": [0.0, 0.0]}), null_pq)
        with self.assertRaisesRegex(ValueError, "Invalid numeric value"):
            parquet_log(null_pq, time="t", state="q_*", action="cmd_*")

    def test_resample_large_offset_and_unix_timestamps(self):
        from decimal import Decimal

        # Issue #75: exact grid-aligned ZOH samples must not lag on large offsets or Unix epochs.
        for t0_str, dt_str, count in (
            ("12345.678", "0.02", 100),
            ("1700000000.0", "0.02", 100),
            ("1700000000.123456", "0.02", 100),
            ("1700000000.0", "0.001", 50),
        ):
            dt = float(dt_str)
            times = [float(Decimal(t0_str) + i * Decimal(dt_str)) for i in range(count)]
            states = [[float(i)] for i in range(count)]
            actions = [[float(i)] for i in range(count)]
            rewards = [float(i) for i in range(count)]

            grid, out_s, out_a, out_r = resample_samples(
                times, states, actions, dt=dt, rewards=rewards
            )
            self.assertEqual(len(grid), count, f"t0={t0_str}, dt={dt_str}")
            self.assertEqual([a[0] for a in out_a], [float(i) for i in range(count)], f"t0={t0_str}")
            for i in range(count):
                self.assertAlmostEqual(out_s[i][0], float(i), places=4)
                self.assertAlmostEqual(out_r[i], float(i), places=4)

        # CSV round-trip with large timestamp offset (12345.678, dt=0.02)
        offset_csv = self.root / "offset.csv"
        rows = ["t,q_0,cmd_0"]
        for i in range(100):
            rows.append(f"{12345.678 + i * 0.02:.3f},{i:.1f},{i:.1f}")
        offset_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        run_off, dt_off = csv_log(offset_csv, time="t", state="q_0", action="cmd_0", dt=0.02)
        self.assertAlmostEqual(dt_off, 0.02)
        self.assertEqual(len(run_off.frames), 100)
        self.assertEqual([f[2] for f in run_off.frames], [float(i) for i in range(100)])

        # Non-aligned future command at Unix epoch must NOT snap backward onto an earlier grid point.
        t0 = 1700000000.0
        _, _, out_a, _ = resample_samples(
            [t0, t0 + 0.021, t0 + 0.04],
            [[0.0], [1.0], [2.0]],
            [[10.0], [20.0], [30.0]],
            dt=0.02,
        )
        self.assertEqual([a[0] for a in out_a], [10.0, 10.0, 30.0])

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "logs extra")
    def test_mixed_csv_parquet_episode_pairing_without_seed(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Pair CSV fixture (str episodes "0", "1") with Parquet fixture (int64 episodes 0, 1)
        # using --episode only (no --seed).
        pair_out = self.root / "mixed_ep_pair.json"
        self._run_cli(
            "tabular",
            FIXTURES / "tabular_sample.csv",
            FIXTURES / "tabular_sample.parquet",
            pair_out,
            "--time", "t",
            "--state", "q_*",
            "--action", "cmd_*",
            "--reward", "reward",
            "--episode", "episode",
        )
        paired_data = json.loads(pair_out.read_text(encoding="utf-8"))
        self.assertEqual(len(paired_data), 2)
        self.assertEqual([ep["seed"] for ep in paired_data], [0, 1])
        self.assertTrue(all(len(ep["runs"]) == 2 for ep in paired_data))

        # Float integral episode IDs in Parquet also match CSV string IDs.
        csv_ep = self.root / "ep_a.csv"
        csv_ep.write_text(
            "t,ep,q,u\n"
            "0.0,1,0.0,1.0\n"
            "0.1,1,1.0,1.0\n"
            "0.0,2,0.5,2.0\n"
            "0.1,2,1.5,2.0\n",
            encoding="utf-8",
        )
        pq_ep = self.root / "ep_b.parquet"
        pq.write_table(
            pa.table({
                "t": [0.0, 0.1, 0.0, 0.1],
                "ep": [1.0, 1.0, 2.0, 2.0],
                "q": [0.1, 1.1, 0.6, 1.6],
                "u": [1.0, 1.0, 2.0, 2.0],
            }),
            pq_ep,
        )
        float_pair_out = self.root / "float_ep_pair.json"
        self._run_cli(
            "tabular",
            csv_ep,
            pq_ep,
            float_pair_out,
            "--time", "t",
            "--state", "q",
            "--action", "u",
            "--episode", "ep",
        )
        float_paired = json.loads(float_pair_out.read_text(encoding="utf-8"))
        self.assertEqual([ep["seed"] for ep in float_paired], [1, 2])

        # Non-finite float episode ID is rejected cleanly.
        nan_ep_pq = self.root / "nan_ep.parquet"
        pq.write_table(
            pa.table({"t": [0.0, 0.1], "ep": [float("nan"), 1.0], "q": [0.0, 1.0], "u": [0.0, 0.0]}),
            nan_ep_pq,
        )
        with self.assertRaisesRegex(ValueError, "Invalid episode value"):
            parquet_log(nan_ep_pq, time="t", state="q", action="u", episode="ep")

    def test_tabular_validates_dt_range_before_resampling(self):
        # Wide span: if dt=5e-6 were resampled before range check, it would allocate 2e9 samples.
        wide_csv = self.root / "wide.csv"
        wide_csv.write_text(
            "t,q,u\n"
            "0.0,0.0,1.0\n"
            "10000.0,1.0,2.0\n",
            encoding="utf-8",
        )
        out_json = self.root / "out.json"

        with patch(
            "policydiff.tabular.resample_samples",
            side_effect=AssertionError("resample_samples must not be called for invalid dt"),
        ):
            for bad_dt in (5e-6, 61.0, 0.0, -0.01, float("nan"), float("inf"), True):
                with self.assertRaisesRegex(ValueError, r"outside supported range \[1e-5, 60\]"):
                    csv_log(wide_csv, time="t", state="q", action="u", dt=bad_dt)

            for bad_cli_dt in ("5e-6", "61", "0", "-0.1"):
                _, stderr = self._run_cli(
                    "tabular",
                    wide_csv,
                    out_json,
                    "--time", "t",
                    "--state", "q",
                    "--action", "u",
                    "--dt", bad_cli_dt,
                    code=2,
                )
                self.assertIn("outside supported range [1e-5, 60]", stderr)

            # Irregular log whose median delta is below 1e-5 is also rejected before resampling.
            tiny_irreg = self.root / "tiny_irreg.csv"
            tiny_irreg.write_text(
                "t,q,u\n"
                "0.0,0.0,1.0\n"
                "0.000005,0.1,1.0\n"
                "0.000010,0.2,1.0\n"
                "10000.0,1.0,2.0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"outside supported range \[1e-5, 60\]"):
                csv_log(tiny_irreg, time="t", state="q", action="u", resample_irregular=True)

    def test_tabular_missing_rewards_vs_measured_zero(self):
        moving = self.root / "moving.csv"
        stationary = self.root / "stationary.csv"
        moving.write_text(
            "t,q_0,u_0\n0.0,0.0,1.0\n0.1,1.0,1.0\n0.2,2.0,1.0\n",
            encoding="utf-8",
        )
        stationary.write_text(
            "t,q_0,u_0\n0.0,0.0,0.0\n0.1,0.0,0.0\n0.2,0.0,0.0\n",
            encoding="utf-8",
        )

        run_no_r, _ = tabular(moving, time="t", state="q_0", action="u_0")
        self.assertIs(run_no_r.has_rewards, False)
        self.assertIs(run_no_r.data("Recorded")["has_rewards"], False)

        unscored_json = self.root / "unscored_pair.json"
        self._run_cli(
            "tabular",
            moving,
            stationary,
            "-o", unscored_json,
            "--time", "t",
            "--state", "q_0",
            "--action", "u_0",
        )
        payload = json.loads(unscored_json.read_text(encoding="utf-8"))
        self.assertIs(payload[0]["runs"][0]["has_rewards"], False)
        self.assertIs(payload[0]["runs"][1]["has_rewards"], False)
        doc_out, _ = self._run_cli("doctor", unscored_json, "--json")
        self.assertEqual(json.loads(doc_out)["errors"], [])

        chk_out, chk_err = self._run_cli("check", unscored_json, code=2)
        chk_rows = json.loads(chk_out)
        self.assertIs(chk_rows[0]["scored"], False)
        self.assertIsNone(chk_rows[0]["delta"])
        self.assertIs(chk_rows[0]["regression"], False)
        self.assertEqual(chk_rows[0]["status"], "unscored")
        self.assertIn("missing rewards", chk_err.lower())

        diff_out, _ = self._run_cli("diff", unscored_json, "--failures-only", "--json")
        diff_data = json.loads(diff_out)
        self.assertEqual(diff_data["summary"]["shown"], 1)
        self.assertEqual(diff_data["summary"]["unscored"], 1)
        self.assertEqual(diff_data["summary"]["lower_returns"], 0)
        self.assertIsNone(diff_data["summary"]["mean_delta"])
        self.assertIs(diff_data["episodes"][0]["scored"], False)
        self.assertGreater(diff_data["episodes"][0]["observations"][0]["peak"], 0)

        text_out, _ = self._run_cli("diff", unscored_json, "--failures-only")
        self.assertIn("unscored", text_out)

        # Now import CSVs with an explicit --reward column whose measured values are all 0.0
        moving_z = self.root / "moving_zero.csv"
        stationary_z = self.root / "stationary_zero.csv"
        moving_z.write_text(
            "t,q_0,u_0,r\n0.0,0.0,1.0,0.0\n0.1,1.0,1.0,0.0\n0.2,2.0,1.0,0.0\n",
            encoding="utf-8",
        )
        stationary_z.write_text(
            "t,q_0,u_0,r\n0.0,0.0,0.0,0.0\n0.1,0.0,0.0,0.0\n0.2,0.0,0.0,0.0\n",
            encoding="utf-8",
        )
        run_zero, _ = tabular(moving_z, time="t", state="q_0", action="u_0", reward="r")
        self.assertIs(run_zero.has_rewards, True)
        self.assertNotIn("has_rewards", run_zero.data("Recorded"))

        zero_json = self.root / "zero_pair.json"
        self._run_cli(
            "tabular",
            moving_z,
            stationary_z,
            "-o", zero_json,
            "--time", "t",
            "--state", "q_0",
            "--action", "u_0",
            "--reward", "r",
        )
        zero_payload = json.loads(zero_json.read_text(encoding="utf-8"))
        self.assertNotIn("has_rewards", zero_payload[0]["runs"][0])
        self.assertNotIn("has_rewards", zero_payload[0]["runs"][1])

        chk_out, chk_err = self._run_cli("check", zero_json, code=0)
        self.assertEqual(chk_err, "")
        chk_rows = json.loads(chk_out)
        self.assertIs(chk_rows[0]["scored"], True)
        self.assertEqual(chk_rows[0]["delta"], 0.0)
        self.assertEqual(chk_rows[0]["status"], "pass")

        diff_out, _ = self._run_cli("diff", zero_json, "--failures-only", "--stat", "--json")
        diff_data = json.loads(diff_out)
        self.assertEqual(diff_data["summary"]["shown"], 0)
        self.assertEqual(diff_data["summary"]["unscored"], 0)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "logs extra")
    def test_parquet_missing_rewards_vs_measured_zero(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        no_r = self.root / "no_reward.parquet"
        zero_r = self.root / "zero_reward.parquet"
        pq.write_table(
            pa.table({"t": [0.0, 0.1, 0.2], "q": [0.0, 1.0, 2.0], "u": [1.0, 1.0, 1.0]}),
            no_r,
        )
        pq.write_table(
            pa.table({"t": [0.0, 0.1, 0.2], "q": [0.0, 1.0, 2.0], "u": [1.0, 1.0, 1.0], "r": [0.0, 0.0, 0.0]}),
            zero_r,
        )
        run_missing, _ = parquet_log(no_r, time="t", state="q", action="u")
        run_zero, _ = parquet_log(zero_r, time="t", state="q", action="u", reward="r")
        self.assertIs(run_missing.has_rewards, False)
        self.assertIs(run_missing.data("Recorded")["has_rewards"], False)
        self.assertIs(run_zero.has_rewards, True)
        self.assertNotIn("has_rewards", run_zero.data("Recorded"))

        # Boundary values 1e-5 and 60.0 are accepted.
        tiny_ok = self.root / "tiny_ok.csv"
        tiny_ok.write_text("t,q,u\n0.0,0.0,1.0\n0.00002,1.0,2.0\n", encoding="utf-8")
        run_min, dt_min = csv_log(tiny_ok, time="t", state="q", action="u", dt=1e-5)
        self.assertAlmostEqual(dt_min, 1e-5)
        self.assertEqual(len(run_min.frames), 3)

        slow_ok = self.root / "slow_ok.csv"
        slow_ok.write_text("t,q,u\n0.0,0.0,1.0\n120.0,2.0,3.0\n", encoding="utf-8")
        run_max, dt_max = csv_log(slow_ok, time="t", state="q", action="u", dt=60.0)
        self.assertAlmostEqual(dt_max, 60.0)
        self.assertEqual(len(run_max.frames), 3)


class TimeOriginAlignmentTests(unittest.TestCase):
    """Tests for time_origin tracking, clock_alignment metadata, and --clock relative|shared."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _run_cli(self, *args, code=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["policydiff", *map(str, args)]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            if code:
                with self.assertRaises(SystemExit) as raised:
                    policydiff.cli.main()
                self.assertEqual(raised.exception.code, code)
            else:
                result = policydiff.cli.main()
                self.assertIn(result, (None, 0))
        return stdout.getvalue(), stderr.getvalue()

    def _validate_schema_if_available(self, payload):
        if importlib.util.find_spec("jsonschema") is None:
            return
        import jsonschema

        schema_path = Path(__file__).resolve().parent.parent / "docs" / "format.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        jsonschema.Draft202012Validator(schema).validate(payload)

    def _write_csv(self, name, rows):
        path = self.root / name
        path.write_text("\n".join(["t,q,u", *rows]) + "\n", encoding="utf-8")
        return path

    def test_identical_shifted_csvs_relative_mode_surfaces_offset(self):
        # Exact reproduction of #107: identical samples starting at 0 s and 10 s.
        csv_a = self._write_csv(
            "run_0s.csv",
            [f"{i * 0.2:.1f},{i * 0.5:.2f},{1.0 if i < 3 else -1.0:.1f}" for i in range(6)],
        )
        csv_b = self._write_csv(
            "run_10s.csv",
            [f"{10.0 + i * 0.2:.1f},{i * 0.5:.2f},{1.0 if i < 3 else -1.0:.1f}" for i in range(6)],
        )
        out_json = self.root / "pair_rel.json"

        stdout, stderr = self._run_cli(
            "tabular",
            csv_a,
            csv_b,
            out_json,
            "--time", "t",
            "--state", "q",
            "--action", "u",
            "--clock", "relative",
        )
        self.assertIn("clock relative", stdout)
        self.assertIn("0 s vs 10 s", stdout)
        self.assertIn("+10 s", stdout)
        self.assertIn("WARNING", stderr)
        self.assertIn("--clock shared", stderr)
        self.assertIn("+10 s", stderr)

        data = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 1)
        ep = data[0]
        self.assertEqual(ep["runs"][0]["time_origin"], 0.0)
        self.assertEqual(ep["runs"][1]["time_origin"], 10.0)
        self.assertEqual(
            ep["clock_alignment"],
            {
                "mode": "relative",
                "origin_a": 0.0,
                "origin_b": 10.0,
                "offset_seconds": 10.0,
            },
        )
        self._validate_schema_if_available(data)

        # doctor passes with a time_origin_mismatch warning and zero errors
        doc_out, _ = self._run_cli("doctor", out_json, "--json")
        doc = json.loads(doc_out)
        self.assertEqual(doc["errors"], [])
        self.assertIn("time_origin_mismatch", {i["code"] for i in doc["issues"]})

        # diff surfaces offset in both JSON and terminal even though observation error is 0
        diff_json_out, _ = self._run_cli(
            "diff", out_json, "--actions", "--observations", "--json"
        )
        diff_data = json.loads(diff_json_out)
        ep_row = diff_data["episodes"][0]
        self.assertEqual(ep_row["observations"][0]["mae"], 0.0)
        self.assertEqual(ep_row["actions"][0]["mae"], 0.0)
        self.assertEqual(ep_row["clock_alignment"], ep["clock_alignment"])

        diff_text, _ = self._run_cli("diff", out_json, "--observations")
        self.assertIn("clock relative", diff_text)
        self.assertIn("0 s vs 10 s", diff_text)
        self.assertIn("offset +10 s", diff_text)

    def test_same_origin_uniform_csvs_record_time_origin_without_alignment(self):
        csv_a = self._write_csv("same_a.csv", ["5.0,0.0,1.0", "5.1,1.0,1.0", "5.2,2.0,1.0"])
        csv_b = self._write_csv("same_b.csv", ["5.0,0.0,1.0", "5.1,1.0,1.0", "5.2,2.0,1.0"])
        out_json = self.root / "same.json"
        _, stderr = self._run_cli(
            "tabular", csv_a, csv_b, out_json, "--time", "t", "--state", "q", "--action", "u"
        )
        self.assertEqual(stderr, "")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(data[0]["runs"][0]["time_origin"], 5.0)
        self.assertEqual(data[0]["runs"][1]["time_origin"], 5.0)
        self.assertNotIn("clock_alignment", data[0])
        self._validate_schema_if_available(data)

    def test_non_overlapping_csvs_rejected_in_shared_mode(self):
        from policydiff.tabular import convert_tabular

        csv_a = self._write_csv("a_0_1.csv", [f"{i * 0.2:.1f},{i:.1f},1.0" for i in range(6)])
        csv_b = self._write_csv(
            "b_10_11.csv", [f"{10.0 + i * 0.2:.1f},{i:.1f},1.0" for i in range(6)]
        )
        out_json = self.root / "nope.json"

        with self.assertRaisesRegex(ValueError, r"\[0, 1\] s vs \[10, 11\] s"):
            convert_tabular(
                [csv_a, csv_b],
                out_json,
                time="t",
                state="q",
                action="u",
                clock="shared",
            )

        _, stderr = self._run_cli(
            "tabular",
            csv_a,
            csv_b,
            out_json,
            "--time", "t",
            "--state", "q",
            "--action", "u",
            "--clock", "shared",
            code=2,
        )
        self.assertIn("[0, 1] s", stderr)
        self.assertIn("[10, 11] s", stderr)

        # Single touching endpoint leaves no positive overlap window.
        csv_touch = self._write_csv("touch.csv", [f"{1.0 + i * 0.2:.1f},{i:.1f},1.0" for i in range(6)])
        with self.assertRaisesRegex(ValueError, "do not overlap"):
            convert_tabular(
                [csv_a, csv_touch],
                out_json,
                time="t",
                state="q",
                action="u",
                clock="shared",
            )

        # Overlap shorter than one dt leaves fewer than 2 shared samples.
        csv_short = self._write_csv("short.csv", [f"{0.9 + i * 0.2:.1f},{i:.1f},1.0" for i in range(6)])
        with self.assertRaisesRegex(ValueError, "fewer than 2 shared samples"):
            convert_tabular(
                [csv_a, csv_short],
                out_json,
                time="t",
                state="q",
                action="u",
                clock="shared",
            )

    def test_overlapping_shifted_csvs_shared_mode_aligns_wall_time(self):
        # Same underlying wall-time signal: q(t) = 2*t, u(t) = 1.0 if t < 1.2 else -1.0
        csv_a = self._write_csv(
            "wall_a.csv",
            [
                f"{i * 0.1:.1f},{2.0 * i * 0.1:.4f},{1.0 if i * 0.1 < 1.2 - 1e-9 else -1.0:.1f}"
                for i in range(21)  # [0.0, 2.0] s
            ],
        )
        csv_b = self._write_csv(
            "wall_b.csv",
            [
                f"{0.5 + i * 0.1:.1f},{2.0 * (0.5 + i * 0.1):.4f},{1.0 if 0.5 + i * 0.1 < 1.2 - 1e-9 else -1.0:.1f}"
                for i in range(21)  # [0.5, 2.5] s
            ],
        )

        # Relative mode sees the shift as a non-zero observation error.
        out_rel = self.root / "wall_rel.json"
        self._run_cli(
            "tabular", csv_a, csv_b, out_rel, "--time", "t", "--state", "q", "--action", "u", "--clock", "relative"
        )
        rel_diff = json.loads(
            self._run_cli("diff", out_rel, "--observations", "--json")[0]
        )
        self.assertGreater(rel_diff["episodes"][0]["observations"][0]["mae"], 0.9)
        self.assertEqual(rel_diff["episodes"][0]["clock_alignment"]["offset_seconds"], 0.5)

        # Shared mode aligns onto [0.5, 2.0] s (16 samples) with zero error.
        out_shared = self.root / "wall_shared.json"
        stdout, stderr = self._run_cli(
            "tabular",
            csv_a,
            csv_b,
            out_shared,
            "--time", "t",
            "--state", "q",
            "--action", "u",
            "--clock", "shared",
        )
        self.assertIn("clock shared", stdout)
        self.assertIn("overlap [0.5, 2] s", stdout)
        self.assertEqual(stderr, "")

        data = json.loads(out_shared.read_text(encoding="utf-8"))
        ep = data[0]
        self.assertEqual(ep["runs"][0]["time_origin"], 0.0)
        self.assertEqual(ep["runs"][1]["time_origin"], 0.5)
        self.assertEqual(
            ep["clock_alignment"],
            {
                "mode": "shared",
                "origin_a": 0.0,
                "origin_b": 0.5,
                "offset_seconds": 0.5,
                "overlap_start": 0.5,
                "overlap_end": 2.0,
            },
        )
        self.assertEqual(len(ep["runs"][0]["frames"]), 16)
        self.assertEqual(len(ep["runs"][1]["frames"]), 16)
        self.assertAlmostEqual(ep["runs"][0]["frames"][0][1], 1.0)
        self.assertAlmostEqual(ep["runs"][1]["frames"][0][1], 1.0)
        self.assertAlmostEqual(ep["runs"][0]["frames"][-1][1], 4.0)
        self.assertAlmostEqual(ep["runs"][1]["frames"][-1][1], 4.0)
        self._validate_schema_if_available(data)

        # doctor emits no time_origin_mismatch warning for shared alignment
        doc = json.loads(self._run_cli("doctor", out_shared, "--json")[0])
        self.assertEqual(doc["errors"], [])
        self.assertNotIn("time_origin_mismatch", {i["code"] for i in doc["issues"]})

        diff_out, _ = self._run_cli("diff", out_shared, "--actions", "--observations", "--json")
        diff_data = json.loads(diff_out)
        self.assertAlmostEqual(diff_data["episodes"][0]["observations"][0]["mae"], 0.0, places=9)
        self.assertAlmostEqual(diff_data["episodes"][0]["actions"][0]["mae"], 0.0, places=9)
        self.assertEqual(diff_data["episodes"][0]["clock_alignment"], ep["clock_alignment"])

        diff_text, _ = self._run_cli("diff", out_shared, "--observations")
        self.assertIn("clock shared", diff_text)
        self.assertIn("overlap [0.5, 2] s", diff_text)

    def test_single_run_tabular_pair_diff_surfaces_time_origin(self):
        csv_a = self._write_csv("s_a.csv", ["0.0,0.0,1.0", "0.1,1.0,1.0", "0.2,2.0,1.0"])
        csv_b = self._write_csv("s_b.csv", ["10.0,0.0,1.0", "10.1,1.0,1.0", "10.2,2.0,1.0"])
        out_a = self.root / "s_a.json"
        out_b = self.root / "s_b.json"
        self._run_cli("tabular", csv_a, out_a, "--time", "t", "--state", "q", "--action", "u")
        self._run_cli("tabular", csv_b, out_b, "--time", "t", "--state", "q", "--action", "u")

        diff_data = json.loads(
            self._run_cli("diff", out_a, out_b, "--observations", "--json")[0]
        )
        self.assertEqual(
            diff_data["episodes"][0]["clock_alignment"],
            {
                "mode": "relative",
                "origin_a": 0.0,
                "origin_b": 10.0,
                "offset_seconds": 10.0,
            },
        )
        self.assertEqual(diff_data["episodes"][0]["observations"][0]["mae"], 0.0)

    def test_invalid_clock_mode_rejected(self):
        from policydiff.tabular import convert_tabular

        csv_a = self._write_csv("m.csv", ["0.0,0.0,1.0", "0.1,1.0,1.0"])
        with self.assertRaisesRegex(ValueError, "Unsupported clock mode"):
            convert_tabular([csv_a], self.root / "x.json", time="t", state="q", action="u", clock="bogus")

    def test_time_origin_and_clock_alignment_validation(self):
        from policydiff.recorder import episode as make_episode

        # Run omits time_origin when None (backward compatible)
        r_plain = Run("A", "Sim")
        r_plain.log({"q": 0.0}, {"u": 1.0})
        r_plain.log({"q": 1.0}, {"u": 1.0})
        self.assertNotIn("time_origin", r_plain.data("Recorded"))

        # Run validates time_origin
        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "0.0"):
            with self.assertRaises(ValueError):
                Run("A", "Sim", time_origin=bad)

        r_a = Run("A", "Sim", time_origin=0.0)
        r_b = Run("B", "Sim", time_origin=10.0)
        for r in (r_a, r_b):
            r.log({"q": 0.0}, {"u": 1.0})
            r.log({"q": 1.0}, {"u": 1.0})
        self.assertEqual(r_a.data("Recorded")["time_origin"], 0.0)
        self.assertEqual(r_b.data("Recorded")["time_origin"], 10.0)

        # Valid relative and shared episodes pass both check() and JSON Schema
        ep_rel = make_episode(
            r_a,
            r_b,
            dt=0.1,
            clock_alignment={
                "mode": "relative",
                "origin_a": 0.0,
                "origin_b": 10.0,
                "offset_seconds": 10.0,
            },
        )
        self.assertEqual([i for i in check(ep_rel) if i.severity == "error"], [])
        self._validate_schema_if_available([ep_rel])

        ep_shared = make_episode(
            r_a,
            r_b,
            dt=0.1,
            clock_alignment={
                "mode": "shared",
                "origin_a": 0.0,
                "origin_b": 0.5,
                "offset_seconds": 0.5,
                "overlap_start": 0.5,
                "overlap_end": 2.0,
            },
        )
        self.assertEqual(check(ep_shared), [])
        self._validate_schema_if_available([ep_shared])

        # Invalid time_origin cases in artifacts.check()
        for bad_origin in (True, "1.0", None, float("nan"), float("inf")):
            bad_ep = copy.deepcopy(ep_rel)
            bad_ep["runs"][0]["time_origin"] = bad_origin
            codes = {i.code for i in check(bad_ep) if i.severity == "error"}
            self.assertIn("invalid_time_origin", codes)

        # Invalid clock_alignment cases rejected by both episode() and artifacts.check()
        bad_alignments = [
            "relative",
            {"mode": "offset", "origin_a": 0.0, "origin_b": 1.0, "offset_seconds": 1.0},
            {"mode": "relative", "origin_a": True, "origin_b": 1.0, "offset_seconds": 1.0},
            {"mode": "relative", "origin_a": 0.0, "origin_b": float("nan"), "offset_seconds": 1.0},
            {"mode": "relative", "origin_a": 0.0, "origin_b": 1.0, "offset_seconds": float("inf")},
            {"mode": "relative", "origin_a": 0.0, "origin_b": 1.0},
            {
                "mode": "relative",
                "origin_a": 0.0,
                "origin_b": 1.0,
                "offset_seconds": 1.0,
                "extra": 1,
            },
            {
                "mode": "shared",
                "origin_a": 0.0,
                "origin_b": 0.5,
                "offset_seconds": 0.5,
                "overlap_start": 0.5,
            },
            {
                "mode": "shared",
                "origin_a": 0.0,
                "origin_b": 0.5,
                "offset_seconds": 0.5,
                "overlap_start": 2.0,
                "overlap_end": 0.5,
            },
        ]
        for bad_ca in bad_alignments:
            with self.assertRaises(ValueError):
                make_episode(r_a, r_b, dt=0.1, clock_alignment=bad_ca)
            bad_ep = copy.deepcopy(ep_rel)
            bad_ep["clock_alignment"] = bad_ca
            codes = {i.code for i in check(bad_ep) if i.severity == "error"}
            self.assertIn("invalid_clock_alignment", codes)

        if importlib.util.find_spec("jsonschema") is not None:
            import jsonschema

            schema_path = Path(__file__).resolve().parent.parent / "docs" / "format.schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf8"))
            validator = jsonschema.Draft202012Validator(schema)
            bad_schema_ep = copy.deepcopy(ep_rel)
            bad_schema_ep["runs"][0]["time_origin"] = True
            with self.assertRaises(jsonschema.ValidationError):
                validator.validate([bad_schema_ep])
            bad_schema_ep2 = copy.deepcopy(ep_rel)
            bad_schema_ep2["clock_alignment"]["mode"] = "invalid"
            with self.assertRaises(jsonschema.ValidationError):
                validator.validate([bad_schema_ep2])
            bad_schema_ep3 = copy.deepcopy(ep_rel)
            bad_schema_ep3["clock_alignment"]["overlap_start"] = 0.5
            with self.assertRaises(jsonschema.ValidationError):
                validator.validate([bad_schema_ep3])


def _ns_odom(px=1.0, py=2.0, pz=3.0, qx=0.0, qy=0.0, qz=0.0, qw=1.0,
             lx=0.5, ly=0.0, lz=0.0, ax=0.0, ay=0.0, az=0.1):
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=px, y=py, z=pz),
                orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
            )
        ),
        twist=SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=lx, y=ly, z=lz),
                angular=SimpleNamespace(x=ax, y=ay, z=az),
            )
        ),
    )


def _ns_tf(*entries):
    return SimpleNamespace(
        transforms=[
            SimpleNamespace(
                child_frame_id=cid,
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=tx, y=ty, z=tz),
                    rotation=SimpleNamespace(x=rx, y=ry, z=rz, w=rw),
                ),
            )
            for cid, (tx, ty, tz), (rx, ry, rz, rw) in entries
        ]
    )


def _ns_wrench(fx=1.0, fy=2.0, fz=9.8, tx=0.1, ty=0.2, tz=0.3, stamped=True):
    w = SimpleNamespace(
        force=SimpleNamespace(x=fx, y=fy, z=fz),
        torque=SimpleNamespace(x=tx, y=ty, z=tz),
    )
    return SimpleNamespace(wrench=w) if stamped else w


class RosTopicsUnitTests(unittest.TestCase):
    """Dependency-free tests for ROS message extractors, specs and stream merging."""

    def test_normalize_msg_type(self):
        self.assertEqual(
            normalize_msg_type('sensor_msgs/JointState'),
            'sensor_msgs/msg/JointState',
        )
        self.assertEqual(
            normalize_msg_type('JointTrajectory'),
            'trajectory_msgs/msg/JointTrajectory',
        )
        self.assertEqual(
            normalize_msg_type('geometry_msgs/msg/WrenchStamped'),
            'geometry_msgs/msg/WrenchStamped',
        )
        with self.assertRaises(ValueError):
            normalize_msg_type('   ')

    def test_parse_field_spec_and_mappings(self):
        self.assertEqual(
            parse_field_spec('/joint_states:position'),
            TopicSpec(topic='/joint_states', field='position'),
        )
        self.assertEqual(
            parse_field_spec(' /odom '),
            TopicSpec(topic='/odom', field=None),
        )
        for bad in ('', '  ', ':position', '/joint_states:'):
            with self.assertRaises(ValueError):
                parse_field_spec(bad)

        # List of mixed strings and structured dicts
        specs = parse_mapping([
            '/joint_states:position',
            {'topic': '/cmd', 'field': 'data', 'names': ['hip', 'knee']},
        ])
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[1].names, ('hip', 'knee'))

        # Topic-keyed mapping dict
        by_topic = parse_mapping({
            '/joint_states': ['position', 'velocity'],
            '/odom': 'pose.position',
            '/wrench': {'field': 'force', 'prefix': 'ft'},
        })
        self.assertEqual(
            [(s.topic, s.field, s.prefix) for s in by_topic],
            [
                ('/joint_states', 'position', None),
                ('/joint_states', 'velocity', None),
                ('/odom', 'pose.position', None),
                ('/wrench', 'force', 'ft'),
            ],
        )

        # Prefix-keyed mapping dict
        by_prefix = parse_mapping({
            'base': '/odom:pose.position',
            'ft': {'topic': '/wrench', 'field': 'force'},
        })
        self.assertEqual(
            [(s.topic, s.field, s.prefix) for s in by_prefix],
            [
                ('/odom', 'pose.position', 'base'),
                ('/wrench', 'force', 'ft'),
            ],
        )

        for bad_mapping in ([], {}, {'topic': '/cmd', 'unknown': 1}, {'topic': '/cmd', 'point_index': -1}):
            with self.assertRaises(ValueError):
                parse_mapping(bad_mapping)

    def test_extract_joint_state(self):
        msg = SimpleNamespace(
            name=['elbow', 'arm'],
            position=[1.5, 0.5],
            velocity=[0.2, -0.1],
            effort=[3.0, 2.0],
        )
        self.assertEqual(
            extract_message(msg, 'sensor_msgs/msg/JointState', field='position'),
            {'arm': 0.5, 'elbow': 1.5},
        )
        self.assertEqual(
            extract_message(msg, 'sensor_msgs/JointState', field='velocity'),
            {'arm velocity': -0.1, 'elbow velocity': 0.2},
        )
        self.assertEqual(
            extract_message(msg, 'JointState', field='effort', prefix='left'),
            {'left.arm effort': 2.0, 'left.elbow effort': 3.0},
        )
        # Default extracts all populated fields in deterministic sorted joint order
        all_vals = extract_message(msg, 'sensor_msgs/msg/JointState')
        self.assertEqual(
            list(all_vals),
            ['arm', 'elbow', 'arm velocity', 'elbow velocity', 'arm effort', 'elbow effort'],
        )
        # Joint filter preserves requested order
        self.assertEqual(
            list(extract_message(msg, 'JointState', field='position', joints=('elbow',))),
            ['elbow'],
        )
        # Partial schema without velocity works
        partial = SimpleNamespace(name=['arm'], position=[1.0], effort=[0.5])
        self.assertEqual(
            extract_message(partial, 'JointState'),
            {'arm': 1.0, 'arm effort': 0.5},
        )
        with self.assertRaises(ValueError):
            extract_message(partial, 'JointState', field='velocity')
        with self.assertRaises(ValueError):
            extract_message(SimpleNamespace(name=['a', 'a'], position=[1, 2]), 'JointState', field='position')

    def test_extract_joint_trajectory(self):
        pt0 = SimpleNamespace(
            positions=[0.4, 0.8],
            velocities=[0.1, 0.2],
            effort=[1.0, 2.0],
            accelerations=[0.01, 0.02],
        )
        pt1 = SimpleNamespace(
            positions=[0.9, 1.2],
            velocities=[],
            efforts=[1.5, 2.5],
        )
        msg = SimpleNamespace(joint_names=['b', 'a'], points=[pt0, pt1])
        self.assertEqual(
            extract_message(msg, 'trajectory_msgs/msg/JointTrajectory', field='positions'),
            {'a': 0.8, 'b': 0.4},
        )
        self.assertEqual(
            extract_message(msg, 'JointTrajectory', field='points[0].velocities'),
            {'a velocity': 0.2, 'b velocity': 0.1},
        )
        self.assertEqual(
            extract_message(msg, 'JointTrajectory', field='efforts'),
            {'a effort': 2.0, 'b effort': 1.0},
        )
        self.assertEqual(
            extract_message(msg, 'JointTrajectory', field='points[1].positions'),
            {'a': 1.2, 'b': 0.9},
        )
        # Supports plural 'efforts' attribute on point as well as standard 'effort'
        self.assertEqual(
            extract_message(msg, 'JointTrajectory', field='points[1].efforts'),
            {'a effort': 2.5, 'b effort': 1.5},
        )
        self.assertEqual(
            extract_message(msg, 'JointTrajectory', field='accelerations'),
            {'a acceleration': 0.02, 'b acceleration': 0.01},
        )
        with self.assertRaises(ValueError):
            extract_message(SimpleNamespace(joint_names=['a'], points=[]), 'JointTrajectory')
        with self.assertRaises(ValueError):
            extract_message(msg, 'JointTrajectory', field='points[5].positions')

    def test_extract_multi_array(self):
        msg64 = SimpleNamespace(data=[1.0, 2.5, -3.0])
        msg32 = SimpleNamespace(data=[0.25, 0.5])
        self.assertEqual(
            extract_message(msg64, 'std_msgs/msg/Float64MultiArray', topic='/cmd', field='data'),
            {'cmd[0]': 1.0, 'cmd[1]': 2.5, 'cmd[2]': -3.0},
        )
        self.assertEqual(
            extract_message(msg32, 'std_msgs/msg/Float32MultiArray', prefix='torque'),
            {'torque[0]': 0.25, 'torque[1]': 0.5},
        )
        self.assertEqual(
            extract_message(msg64, 'Float64MultiArray', field='data[1:3]', topic='/cmd'),
            {'cmd[1]': 2.5, 'cmd[2]': -3.0},
        )
        self.assertEqual(
            extract_message(msg64, 'Float64MultiArray', field='data[2]', prefix='act'),
            {'act[2]': -3.0},
        )
        self.assertEqual(
            extract_message(msg32, 'Float32MultiArray', names=('hip', 'knee')),
            {'hip': 0.25, 'knee': 0.5},
        )
        with self.assertRaises(ValueError):
            extract_message(SimpleNamespace(data=[]), 'Float64MultiArray')
        with self.assertRaises(ValueError):
            extract_message(msg32, 'Float32MultiArray', names=('only_one',))

    def test_extract_odometry(self):
        msg = _ns_odom(px=1, py=2, pz=3, qx=0.1, qy=0.2, qz=0.3, qw=0.9,
                       lx=0.4, ly=0.5, lz=0.6, ax=0.7, ay=0.8, az=0.9)
        full = extract_message(msg, 'nav_msgs/msg/Odometry', topic='/odom')
        self.assertEqual(len(full), 13)
        self.assertEqual(full['odom.pose.position.x'], 1.0)
        self.assertEqual(full['odom.pose.orientation.w'], 0.9)
        self.assertEqual(full['odom.twist.angular.z'], 0.9)

        self.assertEqual(
            extract_message(msg, 'nav_msgs/Odometry', field='pose.position', topic='/odom'),
            {'odom.pose.position.x': 1.0, 'odom.pose.position.y': 2.0, 'odom.pose.position.z': 3.0},
        )
        self.assertEqual(
            extract_message(msg, 'Odometry', field='pose.pose.position.z', prefix=''),
            {'pose.position.z': 3.0},
        )
        self.assertEqual(
            extract_message(msg, 'Odometry', field='twist.twist.linear', prefix='base'),
            {'base.twist.linear.x': 0.4, 'base.twist.linear.y': 0.5, 'base.twist.linear.z': 0.6},
        )
        with self.assertRaises(ValueError):
            extract_message(msg, 'Odometry', field='pose.invalid')

    def test_extract_tf_message(self):
        msg = _ns_tf(
            ('ee_link', (0.1, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0)),
            ('/base_link', (1.0, 2.0, 3.0), (0.0, 0.0, 0.707, 0.707)),
        )
        all_tf = extract_message(msg, 'tf2_msgs/msg/TFMessage')
        self.assertEqual(len(all_tf), 14)
        self.assertEqual(list(all_tf)[:3], [
            'base_link.translation.x',
            'base_link.translation.y',
            'base_link.translation.z',
        ])
        self.assertEqual(
            extract_message(msg, 'TFMessage', field='ee_link.translation'),
            {'ee_link.translation.x': 0.1, 'ee_link.translation.y': 0.2, 'ee_link.translation.z': 0.3},
        )
        self.assertEqual(
            extract_message(msg, 'TFMessage', field='ee_link.rotation.w', prefix='tf'),
            {'tf.ee_link.rotation.w': 1.0},
        )
        self.assertEqual(
            extract_message(msg, 'TFMessage', field='translation', frames=('ee_link',)),
            {'ee_link.translation.x': 0.1, 'ee_link.translation.y': 0.2, 'ee_link.translation.z': 0.3},
        )
        with self.assertRaises(ValueError):
            extract_message(msg, 'TFMessage', field='ee_link.bogus')
        dup = _ns_tf(
            ('ee_link', (0, 0, 0), (0, 0, 0, 1)),
            ('ee_link', (1, 0, 0), (0, 0, 0, 1)),
        )
        with self.assertRaises(ValueError):
            extract_message(dup, 'TFMessage')

    def test_extract_wrench(self):
        stamped = _ns_wrench(fx=1, fy=2, fz=9.8, tx=0.1, ty=0.2, tz=0.3, stamped=True)
        raw = _ns_wrench(fx=4, fy=5, fz=6, tx=0.4, ty=0.5, tz=0.6, stamped=False)
        self.assertEqual(
            extract_message(stamped, 'geometry_msgs/msg/WrenchStamped', field='force', topic='/wrench'),
            {'wrench.force.x': 1.0, 'wrench.force.y': 2.0, 'wrench.force.z': 9.8},
        )
        self.assertEqual(
            extract_message(stamped, 'WrenchStamped', field='wrench.torque.z', prefix='ft'),
            {'ft.torque.z': 0.3},
        )
        self.assertEqual(
            extract_message(raw, 'geometry_msgs/msg/Wrench', prefix=''),
            {
                'force.x': 4.0, 'force.y': 5.0, 'force.z': 6.0,
                'torque.x': 0.4, 'torque.y': 0.5, 'torque.z': 0.6,
            },
        )
        with self.assertRaises(ValueError):
            extract_message(raw, 'Wrench', field='pressure')
        with self.assertRaises(ValueError):
            extract_message(raw, 'std_msgs/msg/String')

    def test_merge_streams_reference_clock_and_rate_hz(self):
        ms = 10**6
        events = [
            # /joint_states at 10 Hz (0, 100, 200, 300, 400 ms)
            (0 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[0.0], velocity=[], effort=[])),
            # /cmd arrives late at 50 ms, then 250 ms (held across ticks)
            (50 * ms, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
            # Split /tf frames arriving separately
            (50 * ms, '/tf', 'TFMessage', _ns_tf(('base', (0.0, 0.0, 0.0), (0, 0, 0, 1)))),
            (100 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[1.0], velocity=[], effort=[])),
            (100 * ms, '/tf', 'TFMessage', _ns_tf(('ee', (0.1, 0.0, 0.0), (0, 0, 0, 1)))),
            (200 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[2.0], velocity=[], effort=[])),
            (250 * ms, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[2.0])),
            (300 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[3.0], velocity=[], effort=[])),
            (300 * ms, '/tf', 'TFMessage', _ns_tf(('ee', (0.3, 0.0, 0.0), (0, 0, 0, 1)))),
            (400 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[4.0], velocity=[], effort=[])),
        ]
        # Reference clock mode: warms up until t=100ms when all specs (including both TF frames) exist
        run, dt = merge_topic_streams(
            events,
            state=['/joint_states:position', '/tf:translation'],
            action='/cmd:data',
            name='Sync',
        )
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(len(run.frames), 4)
        self.assertEqual(
            run.schema,
            [
                [
                    'j1',
                    'base.translation.x', 'base.translation.y', 'base.translation.z',
                    'ee.translation.x', 'ee.translation.y', 'ee.translation.z',
                ],
                ['cmd[0]'],
            ],
        )
        # t=100ms: j1=1.0, ee.x=0.1, cmd=1.0
        self.assertEqual(run.frames[0][1], 1.0)
        self.assertEqual(run.frames[0][5], 0.1)
        self.assertEqual(run.frames[0][8], 1.0)
        # t=200ms: j1=2.0, ee.x held at 0.1, cmd held at 1.0
        self.assertEqual(run.frames[1][1], 2.0)
        self.assertEqual(run.frames[1][5], 0.1)
        self.assertEqual(run.frames[1][8], 1.0)
        # t=300ms: j1=3.0, ee.x updated to 0.3, cmd updated to 2.0
        self.assertEqual(run.frames[2][1], 3.0)
        self.assertEqual(run.frames[2][5], 0.3)
        self.assertEqual(run.frames[2][8], 2.0)

        # Explicit rate_hz=20Hz (dt=0.05s) on irregular timestamps
        irregular = [
            (0 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[0.0], velocity=[], effort=[])),
            (0 * ms, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
            (30 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[0.3], velocity=[], effort=[])),
            (120 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[1.2], velocity=[], effort=[])),
            (120 * ms, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[2.0])),
            (150 * ms, '/joint_states', 'JointState', SimpleNamespace(name=['j1'], position=[1.5], velocity=[], effort=[])),
        ]
        # Without rate_hz, irregular timestamps raise ValueError
        with self.assertRaises(ValueError):
            merge_topic_streams(irregular, state='/joint_states:position', action='/cmd:data')
        r_fixed, dt_fixed = merge_topic_streams(
            irregular, state='/joint_states:position', action='/cmd:data', rate_hz=20
        )
        self.assertAlmostEqual(dt_fixed, 0.05)
        # Ticks at 0, 50, 100, 150 ms -> 4 samples with latest-value hold
        self.assertEqual([f[1] for f in r_fixed.frames], [0.0, 0.3, 0.3, 1.5])
        self.assertEqual([f[2] for f in r_fixed.frames], [1.0, 1.0, 1.0, 2.0])

        # Duplicate signal collision fails clearly
        with self.assertRaises(ValueError):
            merge_topic_streams(
                events,
                state=['/joint_states:position', '/joint_states:position'],
                action='/cmd:data',
            )
        # Passing only one of state/action to ros2_mcap fails before importing mcap_ros2
        with self.assertRaises(ValueError):
            ros2_mcap('unused.mcap', 'A', state='/joint_states:position')


class RosMcapIntegrationTests(unittest.TestCase):
    """Real MCAP multi-topic integration tests (requires logs extra)."""

    _JOINT_STATE_DEF = (
        'string[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n'
    )
    _JOINT_TRAJ_DEF = (
        'string[] joint_names\n'
        'trajectory_msgs/JointTrajectoryPoint[] points\n'
        '================================================================================\n'
        'MSG: trajectory_msgs/JointTrajectoryPoint\n'
        'float64[] positions\n'
        'float64[] velocities\n'
        'float64[] accelerations\n'
        'float64[] effort\n'
    )
    _FLOAT64_MA_DEF = 'float64[] data\n'
    _FLOAT32_MA_DEF = 'float32[] data\n'
    _ODOM_DEF = (
        'string child_frame_id\n'
        'geometry_msgs/PoseWithCovariance pose\n'
        'geometry_msgs/TwistWithCovariance twist\n'
        '================================================================================\n'
        'MSG: geometry_msgs/PoseWithCovariance\n'
        'geometry_msgs/Pose pose\n'
        'float64[36] covariance\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Pose\n'
        'geometry_msgs/Point position\n'
        'geometry_msgs/Quaternion orientation\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Point\n'
        'float64 x\nfloat64 y\nfloat64 z\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Quaternion\n'
        'float64 x\nfloat64 y\nfloat64 z\nfloat64 w\n'
        '================================================================================\n'
        'MSG: geometry_msgs/TwistWithCovariance\n'
        'geometry_msgs/Twist twist\n'
        'float64[36] covariance\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Twist\n'
        'geometry_msgs/Vector3 linear\n'
        'geometry_msgs/Vector3 angular\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Vector3\n'
        'float64 x\nfloat64 y\nfloat64 z\n'
    )
    _TF_DEF = (
        'geometry_msgs/TransformStamped[] transforms\n'
        '================================================================================\n'
        'MSG: geometry_msgs/TransformStamped\n'
        'string child_frame_id\n'
        'geometry_msgs/Transform transform\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Transform\n'
        'geometry_msgs/Vector3 translation\n'
        'geometry_msgs/Quaternion rotation\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Vector3\n'
        'float64 x\nfloat64 y\nfloat64 z\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Quaternion\n'
        'float64 x\nfloat64 y\nfloat64 z\nfloat64 w\n'
    )
    _WRENCH_STAMPED_DEF = (
        'geometry_msgs/Wrench wrench\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Wrench\n'
        'geometry_msgs/Vector3 force\n'
        'geometry_msgs/Vector3 torque\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Vector3\n'
        'float64 x\nfloat64 y\nfloat64 z\n'
    )
    _WRENCH_DEF = (
        'geometry_msgs/Vector3 force\n'
        'geometry_msgs/Vector3 torque\n'
        '================================================================================\n'
        'MSG: geometry_msgs/Vector3\n'
        'float64 x\nfloat64 y\nfloat64 z\n'
    )

    def _write_multitopic_mcap(self, path, offset=0.0):
        from mcap_ros2.writer import Writer

        with Writer(str(path)) as w:
            s_js = w.register_msgdef('sensor_msgs/msg/JointState', self._JOINT_STATE_DEF)
            s_jt = w.register_msgdef('trajectory_msgs/msg/JointTrajectory', self._JOINT_TRAJ_DEF)
            s_ma64 = w.register_msgdef('std_msgs/msg/Float64MultiArray', self._FLOAT64_MA_DEF)
            s_ma32 = w.register_msgdef('std_msgs/msg/Float32MultiArray', self._FLOAT32_MA_DEF)
            s_od = w.register_msgdef('nav_msgs/msg/Odometry', self._ODOM_DEF)
            s_tf = w.register_msgdef('tf2_msgs/msg/TFMessage', self._TF_DEF)
            s_ws = w.register_msgdef('geometry_msgs/msg/WrenchStamped', self._WRENCH_STAMPED_DEF)
            s_wr = w.register_msgdef('geometry_msgs/msg/Wrench', self._WRENCH_DEF)

            for i in range(6):
                t = 10**8 * (i + 1)  # 10 Hz
                w.write_message(
                    '/joint_states',
                    s_js,
                    {
                        'name': ['elbow', 'arm'],
                        'position': [0.5 * i + offset, 0.1 * i],
                        'velocity': [0.05 * i, 0.01 * i],
                        'effort': [1.0 + i, 2.0 + i],
                    },
                    log_time=t,
                )
                w.write_message(
                    '/odom',
                    s_od,
                    {
                        'child_frame_id': 'base_link',
                        'pose': {
                            'pose': {
                                'position': {'x': float(i), 'y': 0.5 * i, 'z': 0.0},
                                'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
                            },
                            'covariance': [0.0] * 36,
                        },
                        'twist': {
                            'twist': {
                                'linear': {'x': 1.0, 'y': 0.0, 'z': 0.0},
                                'angular': {'x': 0.0, 'y': 0.0, 'z': 0.2 * i},
                            },
                            'covariance': [0.0] * 36,
                        },
                    },
                    log_time=t,
                )
                w.write_message(
                    '/wrench',
                    s_ws,
                    {
                        'wrench': {
                            'force': {'x': 0.0, 'y': 0.0, 'z': 9.8 + i},
                            'torque': {'x': 0.1 * i, 'y': 0.0, 'z': 0.0},
                        }
                    },
                    log_time=t,
                )
                w.write_message(
                    '/raw_wrench',
                    s_wr,
                    {
                        'force': {'x': float(i), 'y': 0.0, 'z': 0.0},
                        'torque': {'x': 0.0, 'y': 0.0, 'z': 0.0},
                    },
                    log_time=t,
                )
                # Publish /tf and commands at half rate (every other tick) to test latest-value hold
                if i % 2 == 0:
                    w.write_message(
                        '/tf',
                        s_tf,
                        {
                            'transforms': [
                                {
                                    'child_frame_id': 'ee_link',
                                    'transform': {
                                        'translation': {'x': 0.1 * i, 'y': 0.2, 'z': 0.3},
                                        'rotation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
                                    },
                                }
                            ]
                        },
                        log_time=t,
                    )
                    w.write_message(
                        '/joint_trajectory',
                        s_jt,
                        {
                            'joint_names': ['elbow', 'arm'],
                            'points': [
                                {
                                    'positions': [0.5 * i + 0.1, 0.1 * i + 0.1],
                                    'velocities': [0.0, 0.0],
                                    'accelerations': [],
                                    'effort': [0.5, 0.5],
                                }
                            ],
                        },
                        log_time=t,
                    )
                    w.write_message('/cmd', s_ma64, {'data': [float(i), -float(i)]}, log_time=t)
                    w.write_message('/aux_cmd', s_ma32, {'data': [0.5 * i]}, log_time=t)

    @unittest.skipUnless(importlib.util.find_spec('mcap_ros2'), 'logs extra')
    def test_multitopic_mcap_all_supported_types(self):
        with TemporaryDirectory() as tmp:
            mcap_a = Path(tmp) / 'a.mcap'
            mcap_b = Path(tmp) / 'b.mcap'
            out_json = Path(tmp) / 'pair.json'
            self._write_multitopic_mcap(mcap_a, offset=0.0)
            self._write_multitopic_mcap(mcap_b, offset=0.2)

            state_map = [
                '/joint_states:position',
                '/odom:pose.position',
                '/tf:ee_link.translation',
                '/wrench:force',
                {'topic': '/raw_wrench', 'field': 'force.x', 'prefix': 'raw'},
            ]
            action_map = [
                '/joint_trajectory:positions',
                '/cmd:data',
                {'topic': '/aux_cmd', 'field': 'data', 'names': ['gripper']},
            ]

            run_a, dt_a = ros2_mcap_topics(mcap_a, 'A', state=state_map, action=action_map)
            run_b, dt_b = ros2_mcap(mcap_b, 'B', state=state_map, action=action_map)

            self.assertAlmostEqual(dt_a, 0.1)
            self.assertAlmostEqual(dt_b, 0.1)
            self.assertEqual(len(run_a.frames), 6)
            self.assertEqual(run_a.schema, run_b.schema)
            self.assertEqual(
                run_a.schema,
                [
                    [
                        'arm', 'elbow',
                        'odom.pose.position.x', 'odom.pose.position.y', 'odom.pose.position.z',
                        'ee_link.translation.x', 'ee_link.translation.y', 'ee_link.translation.z',
                        'wrench.force.x', 'wrench.force.y', 'wrench.force.z',
                        'raw.force.x',
                    ],
                    ['arm', 'elbow', 'cmd[0]', 'cmd[1]', 'gripper'],
                ],
            )
            # Tick i=1 holds i=0 values from half-rate /tf, /joint_trajectory, /cmd, /aux_cmd
            state_len = len(run_a.schema[0])
            self.assertAlmostEqual(run_a.frames[1][1 + 1], 0.5)  # elbow at i=1
            self.assertAlmostEqual(run_a.frames[1][1 + 5], 0.0)  # ee_link.translation.x held from i=0
            self.assertAlmostEqual(run_a.frames[1][1 + state_len + 2], 0.0)  # cmd[0] held from i=0
            # Tick i=2 picks up updated i=2 values
            self.assertAlmostEqual(run_a.frames[2][1 + 5], 0.2)
            self.assertAlmostEqual(run_a.frames[2][1 + state_len + 2], 2.0)
            self.assertAlmostEqual(run_a.frames[2][1 + state_len + 4], 1.0)

            # Explicit clock_topic selects the half-rate /cmd clock (5 Hz -> 3 frames)
            by_cmd, dt_cmd = ros2_mcap_topics(
                mcap_a,
                'CmdClock',
                state='/joint_states:position',
                action='/cmd:data',
                clock_topic='/cmd',
            )
            self.assertAlmostEqual(dt_cmd, 0.2)
            self.assertEqual(len(by_cmd.frames), 3)

            # Fixed-rate resampling via rate_hz works on MCAP too
            resampled, dt_res = ros2_mcap_topics(
                mcap_a,
                'Resampled',
                state={'/odom': 'pose.position', '/wrench': 'torque'},
                action={'cmd': '/cmd:data'},
                rate_hz=20,
            )
            self.assertAlmostEqual(dt_res, 0.05)
            # 0.1s..0.6s at 20 Hz -> 11 frames
            self.assertEqual(len(resampled.frames), 11)

            # Backwards-compatible save() works on the resulting paired runs
            save(out_json, run_a, run_b, dt=dt_a, task='ROS Multi-Topic')
            self.assertTrue(out_json.is_file())

class LogAdapterRegressionTests(unittest.TestCase):
    """Regression tests for LeRobot, ROS/MCAP, ROS bag and HDF5 ingestion."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'fixture'

    def test_lerobot_float32_dt_snaps_to_fps_and_pairs(self):
        dt_a = 0.03333333264226499
        dt_b = 0.03333333347524915
        nominal = 1.0 / 30.0
        self.assertEqual(_lerobot_interval([0.0, dt_a, 2 * dt_a], fps=30.0), nominal)
        self.assertEqual(_lerobot_interval([0.0, dt_b, 2 * dt_b], fps=30.0), nominal)
        a = _make_episode(dt=dt_a)
        b = _make_episode(dt=dt_b)
        self.assertEqual(check_pair(a, b), [])
        c = _make_episode(dt=0.04)
        self.assertIn('dt_mismatch', [issue.code for issue in check_pair(a, c)])

    def test_ros_topics_nonfinite_values_rejected(self):
        ms = 10**6
        events = [
            (0, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[float('nan')], velocity=[], effort=[])),
            (0, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
        ]
        with self.assertRaisesRegex(ValueError, r"Non-finite.*'j1'.*'/joint_states'"):
            merge_topic_streams(
                events, state='/joint_states:position', action='/cmd:data'
            )
        wrench = SimpleNamespace(
            force=SimpleNamespace(x=float('inf'), y=0.0, z=0.0),
            torque=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        )
        with self.assertRaisesRegex(ValueError, r"Non-finite.*'/wrench'"):
            extract_message(wrench, 'Wrench', topic='/wrench')
        clean = [
            (0, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[0.0], velocity=[], effort=[])),
            (0, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
            (100 * ms, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[1.0], velocity=[], effort=[])),
        ]
        run, dt = merge_topic_streams(
            clean, state='/joint_states:position', action='/cmd:data'
        )
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(len(run.frames), 2)

    def test_late_tf_frame_is_excluded_with_warning_not_truncated(self):
        ms = 10**6
        events = [
            (0, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[0.0], velocity=[], effort=[])),
            (0, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
            (0, '/tf', 'TFMessage', _ns_tf(
                ('base', (0.0, 0.0, 0.0), (0, 0, 0, 1)))),
            (100 * ms, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[1.0], velocity=[], effort=[])),
            (200 * ms, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[2.0], velocity=[], effort=[])),
            (200 * ms, '/tf', 'TFMessage', _ns_tf(
                ('late', (0.2, 0.0, 0.0), (0, 0, 0, 1)))),
            (300 * ms, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[3.0], velocity=[], effort=[])),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            run, dt = merge_topic_streams(
                events,
                state=['/joint_states:position', '/tf:translation'],
                action='/cmd:data',
            )
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(len(run.frames), 4)
        self.assertIn('base.translation.x', run.schema[0])
        self.assertNotIn('late.translation.x', run.schema[0])
        messages = [str(item.message) for item in caught]
        self.assertTrue(any(
            'late-joining' in message and "'late'" in message
            for message in messages
        ))

    def _tf_events(self, late_frame_ms):
        ms = 10**6
        events = [
            (0, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
            (0, '/tf', 'TFMessage', _ns_tf(('base', (0.0, 0.0, 0.0), (0, 0, 0, 1)))),
            (late_frame_ms * ms, '/tf', 'TFMessage', _ns_tf(
                ('arm', (0.5, 0.0, 0.0), (0, 0, 0, 1)))),
        ]
        for i in range(11):
            events.append((100 * i * ms, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[float(i)], velocity=[], effort=[])))
        return events

    def test_slightly_late_tf_frame_is_kept_without_warning(self):
        # A second TF publisher starting 20 ms after the others (2% of a 1 s
        # recording) is startup jitter: keep the frame, don't drop it.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            run, dt = merge_topic_streams(
                self._tf_events(20),
                state=['/joint_states:position', '/tf:translation'],
                action='/cmd:data',
            )
        self.assertAlmostEqual(dt, 0.1)
        self.assertIn('arm.translation.x', run.schema[0])
        self.assertIn('base.translation.x', run.schema[0])
        self.assertEqual(len(run.frames), 10)
        self.assertFalse(any('late-joining' in str(item.message) for item in caught))

    def test_late_tf_frame_rate_hz_and_explicit_frames(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            run, dt = merge_topic_streams(
                self._tf_events(800),
                state=['/joint_states:position', '/tf:translation'],
                action='/cmd:data',
                rate_hz=10,
            )
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(len(run.frames), 11)
        self.assertNotIn('arm.translation.x', run.schema[0])
        self.assertTrue(any(
            'late-joining' in str(item.message) and "'arm'" in str(item.message)
            for item in caught
        ))

        # Explicitly requested frames are always required (no warning, no drop).
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            run, _ = merge_topic_streams(
                self._tf_events(800),
                state=[
                    '/joint_states:position',
                    {'topic': '/tf', 'field': 'translation', 'frames': ['base', 'arm']},
                ],
                action='/cmd:data',
            )
        self.assertIn('arm.translation.x', run.schema[0])
        self.assertEqual(len(run.frames), 3)
        self.assertFalse(any('late-joining' in str(item.message) for item in caught))

    def test_tf_nonfinite_value_names_frame(self):
        events = self._tf_events(20)
        events.append((300 * 10**6, '/tf', 'TFMessage', _ns_tf(
            ('arm', (float('nan'), 0.0, 0.0), (0, 0, 0, 1)))))
        with self.assertRaisesRegex(ValueError, r"Non-finite.*'/tf'.*frame 'arm'"):
            merge_topic_streams(
                events,
                state=['/joint_states:position', '/tf:translation'],
                action='/cmd:data',
            )

    @unittest.skipUnless(
        importlib.util.find_spec('pyarrow') and importlib.util.find_spec('numpy'),
        'logs extra',
    )
    def test_lerobot_float32_timestamps_end_to_end_pairing(self):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_f32'
        (root / 'meta').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v2.1',
            'chunks_size': 1000,
            'fps': 30,
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        }), encoding='utf8')
        lengths = {0: 10, 1: 97}
        (root / 'meta' / 'episodes.jsonl').write_text(
            ''.join(f'{{"episode_index": {ep}, "length": {n}}}\n' for ep, n in lengths.items()),
            encoding='utf8',
        )
        for ep, n in lengths.items():
            ts = np.arange(n, dtype=np.float32) / np.float32(30)
            pq.write_table(pa.table({
                'episode_index': pa.array([ep] * n, pa.int64()),
                'frame_index': pa.array(list(range(n)), pa.int64()),
                'timestamp': pa.array(ts, pa.float32()),
                'observation.state': [[float(i)] for i in range(n)],
                'action': [[0.0] for _ in range(n)],
            }), root / 'data' / 'chunk-000' / f'episode_{ep:06d}.parquet')

        run_a, dt_a = lerobot(root, 0, 'A')
        run_b, dt_b = lerobot(root, 1, 'B')
        self.assertEqual(dt_a, 1.0 / 30.0)
        self.assertEqual(dt_b, 1.0 / 30.0)
        out = self.path.with_name('lerobot_pair.json')
        save(out, run_a, run_b, dt=dt_a)
        self.assertTrue(out.is_file())

    def test_clock_topic_and_rate_hz_are_mutually_exclusive(self):
        ms = 10**6
        events = [
            (0, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[0.0], velocity=[], effort=[])),
            (0, '/cmd', 'Float64MultiArray', SimpleNamespace(data=[1.0])),
            (100 * ms, '/joint_states', 'JointState', SimpleNamespace(
                name=['j1'], position=[1.0], velocity=[], effort=[])),
        ]
        with self.assertRaisesRegex(ValueError, r"rate_hz.*clock_topic.*not both"):
            merge_topic_streams(
                events,
                state='/joint_states:position',
                action='/cmd:data',
                rate_hz=10,
                clock_topic='/joint_states',
            )
        with self.assertRaisesRegex(ValueError, r"rate_hz.*clock_topic.*not both"):
            ros2_mcap(
                self.path.with_suffix('.mcap'),
                'A',
                state='/joint_states:position',
                action='/cmd:data',
                rate_hz=10,
                clock_topic='/joint_states',
            )

    @unittest.skipUnless(importlib.util.find_spec('mcap_ros2'), 'logs extra')
    def test_ros2_mcap_invalid_magic_and_nonfinite(self):
        bad = self.path.with_name('bad.mcap')
        bad.write_text('not an mcap recording', encoding='utf8')
        with self.assertRaisesRegex(ValueError, r'Invalid MCAP'):
            ros2_mcap(bad, 'A')

        from mcap_ros2.writer import Writer
        nan_mcap = self.path.with_name('nan.mcap')
        with Writer(str(nan_mcap)) as writer:
            schema = writer.register_msgdef(
                'sensor_msgs/msg/JointState',
                'string[] name\nfloat64[] position\nfloat64[] effort',
            )
            for i in range(3):
                writer.write_message(
                    '/joint_states',
                    schema,
                    {
                        'name': ['arm'],
                        'position': [float('nan') if i == 1 else float(i)],
                        'effort': [0.0],
                    },
                    log_time=10**8 * (i + 1),
                )
        with self.assertRaisesRegex(
            ValueError, r"Non-finite.*'arm'.*'/joint_states'"
        ):
            ros2_mcap(nan_mcap, 'A')

    @unittest.skipUnless(importlib.util.find_spec('rosbags'), 'ros extra')
    def test_rosbag_nonfinite_values_rejected(self):
        import numpy as np
        from rosbags.rosbag1 import Writer
        from rosbags.typesys import Stores, get_typestore

        ts = get_typestore(Stores.ROS1_NOETIC)
        JointState = ts.types['sensor_msgs/msg/JointState']
        Header = ts.types['std_msgs/msg/Header']
        Time = ts.types['builtin_interfaces/msg/Time']

        def write_bag(bag_path, *, position, effort):
            with Writer(bag_path) as writer:
                connection = writer.add_connection(
                    '/joint_states', JointState.__msgtype__, typestore=ts
                )
                for i in range(3):
                    t_ns = 10**8 * (i + 1)
                    msg = JointState(
                        header=Header(
                            seq=i,
                            stamp=Time(sec=t_ns // 10**9, nanosec=t_ns % 10**9),
                            frame_id='',
                        ),
                        name=['shoulder', 'elbow'],
                        position=np.array(position(i), dtype=np.float64),
                        velocity=np.array([0.0, 0.0]),
                        effort=np.array(effort(i), dtype=np.float64),
                    )
                    writer.write(
                        connection, t_ns, ts.serialize_ros1(msg, JointState.__msgtype__)
                    )

        pos_bag = self.path.with_name('nan_position.bag')
        write_bag(
            pos_bag,
            position=lambda i: [float('nan'), 0.0] if i == 1 else [float(i), 0.0],
            effort=lambda i: [0.0, 0.0],
        )
        with self.assertRaisesRegex(ValueError, r"Non-finite position.*'shoulder'"):
            rosbag(pos_bag, 'A')

        act_bag = self.path.with_name('nan_action.bag')
        write_bag(
            act_bag,
            position=lambda i: [float(i), 0.0],
            effort=lambda i: [float('inf'), 0.0] if i == 2 else [0.0, 0.0],
        )
        with self.assertRaisesRegex(ValueError, r"Non-finite effort.*'shoulder'"):
            rosbag(act_bag, 'A')

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_uint8_1d_explicit_and_nonfinite(self):
        import h5py
        import numpy as np

        path = self.path.with_suffix('.hdf5')
        with h5py.File(path, 'w') as f:
            data = f.create_group('data')
            demo = data.create_group('demo_0')
            obs = demo.create_group('obs')
            obs.create_dataset('q', data=np.zeros((4, 2), dtype=np.float32))
            obs.create_dataset('contact', data=np.array([0, 1, 0, 1], dtype=np.uint8))
            demo.create_dataset('actions', data=np.zeros((4, 2), dtype=np.float32))

        explicit, _ = hdf5(
            path, 'Contact', demo='demo_0', obs_keys=['contact'], dt=0.1
        )
        self.assertEqual(explicit.schema[0], ['contact'])
        self.assertEqual([frame[1] for frame in explicit.frames], [0.0, 1.0, 0.0, 1.0])

        automatic, _ = hdf5(path, 'Auto', demo='demo_0', dt=0.1)
        self.assertNotIn('contact', automatic.schema[0])

        with h5py.File(path, 'a') as f:
            f['data']['demo_0']['obs']['q'][1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, r"Non-finite.*observation 'q'.*frame 1"):
            hdf5(path, 'NanObs', demo='demo_0', obs_keys=['q'], dt=0.1)

        with h5py.File(path, 'a') as f:
            f['data']['demo_0']['actions'][2, 1] = np.inf
        with self.assertRaisesRegex(ValueError, r"Non-finite.*action dataset 'actions'.*frame 2"):
            hdf5(path, 'NanAction', demo='demo_0', obs_keys=['contact'], dt=0.1)

        with h5py.File(path, 'a') as f:
            f['data']['demo_0']['actions'][2, 1] = 0.0
            f['data']['demo_0'].create_dataset(
                'rewards', data=np.array([0.0, 1.0, np.nan, 0.0])
            )
        with self.assertRaisesRegex(ValueError, r"Non-finite.*rewards dataset 'rewards'.*frame 2"):
            hdf5(path, 'NanReward', demo='demo_0', obs_keys=['contact'], dt=0.1)


class PolicyRunnerEdgeCaseTests(unittest.TestCase):
    def test_callable_runner_positional_only_reset(self):
        from policydiff import CallableRunner

        calls = []

        def reset(seed, /):
            calls.append(seed)

        runner = CallableRunner(lambda obs: [obs[0]], reset_fn=reset)
        runner.reset(seed=7)
        self.assertEqual(calls, [7])

        calls.clear()

        def reset_default(seed=None, /):
            calls.append(seed)

        CallableRunner(lambda obs: [obs[0]], reset_fn=reset_default).reset(seed=3)
        self.assertEqual(calls, [3])

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'numpy extra')
    def test_hopper_actor_runner_accepts_list_observations(self):
        import numpy as np
        from policydiff import HopperActorRunner, same_input_actions

        def predict(obs):
            return [float(obs.astype(np.float32)[0] + 0.5)]

        runner = HopperActorRunner('sac', predict_fn=predict)
        actions = same_input_actions(runner, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(actions, [[1.5], [3.5]])


@unittest.skipUnless(
    importlib.util.find_spec('onnx')
    and importlib.util.find_spec('onnxruntime')
    and importlib.util.find_spec('numpy'),
    'onnx extra',
)
class OnnxRunnerEdgeCaseTests(unittest.TestCase):
    def _make_model(self, root, name, nodes, inputs, outputs, initializers=()):
        from onnx import TensorProto, helper, save_model

        graph = helper.make_graph(
            nodes,
            name,
            [
                helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
                for n, shape in inputs
            ],
            [
                helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
                for n, shape in outputs
            ],
            list(initializers),
        )
        path = Path(root) / f'{name}.onnx'
        save_model(
            helper.make_model(
                graph,
                ir_version=9,
                opset_imports=[helper.make_opsetid('', 17)],
            ),
            str(path),
        )
        return path

    def test_independent_dynamic_axis_extra_input_is_not_repeated(self):
        import numpy as np
        from onnx import helper, numpy_helper
        from policydiff import OnnxRunner

        with TemporaryDirectory() as tmp:
            path = self._make_model(
                tmp,
                'context',
                [
                    helper.make_node(
                        'ReduceSum', ['context', 'axes'], ['summary'], keepdims=0
                    ),
                    helper.make_node('Add', ['obs', 'summary'], ['actions']),
                ],
                inputs=[('obs', ['batch', 2]), ('context', ['tokens', 2])],
                outputs=[('actions', ['batch', 2])],
                initializers=[
                    numpy_helper.from_array(np.array([0], dtype=np.int64), 'axes')
                ],
            )
            runner = OnnxRunner(
                path,
                input_name='obs',
                output_name='actions',
                extra_inputs={'context': [[1.0, 2.0]]},
            )
            batched = runner([[0.0, 0.0], [0.0, 0.0]])
            np.testing.assert_array_equal(batched, [[1.0, 2.0], [1.0, 2.0]])

    def test_policy_with_memory_carries_and_resets_its_state(self):
        import numpy as np
        from onnx import helper
        from policydiff import OnnxRunner, onnx_same_input

        with TemporaryDirectory() as tmp:
            # Memory is a running sum of the observations, which is also the action.
            path = self._make_model(
                tmp,
                'memory',
                [
                    helper.make_node('Add', ['obs', 'h_in'], ['actions']),
                    helper.make_node('Identity', ['actions'], ['h_out']),
                ],
                inputs=[('obs', [1, 2]), ('h_in', ['batch', 2])],
                outputs=[('actions', [1, 2]), ('h_out', ['batch', 2])],
            )
            with self.assertRaisesRegex(ValueError, "or state if they are"):
                OnnxRunner(path, input_name='obs', output_name='actions')
            runner = OnnxRunner(path, state={'h_in': 'h_out'})
            np.testing.assert_array_equal(runner([1.0, 2.0]), [1.0, 2.0])
            np.testing.assert_array_equal(runner([1.0, 2.0]), [2.0, 4.0])
            runner.reset()
            np.testing.assert_array_equal(runner([1.0, 2.0]), [1.0, 2.0])
            # A recorded sequence starts from empty memory, whatever ran before.
            expected = [[1.0, 0.0], [2.0, 0.0], [3.0, 1.0]]
            obs = [[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
            np.testing.assert_array_equal(onnx_same_input(runner, obs), expected)
            np.testing.assert_array_equal(
                onnx_same_input(path, obs, state={'h_in': 'h_out'}), expected
            )

    def test_policy_memory_mistakes_are_explained(self):
        from onnx import helper
        from policydiff import OnnxRunner

        def model(name, state_shape, batch=1):
            return self._make_model(
                tmp,
                name,
                [
                    helper.make_node('Add', ['obs', 'h_in'], ['actions']),
                    helper.make_node('Identity', ['actions'], ['h_out']),
                ],
                inputs=[('obs', [batch, 2]), ('h_in', state_shape)],
                outputs=[('actions', [batch, 2]), ('h_out', state_shape)],
            )

        with TemporaryDirectory() as tmp:
            path = model('fixed', [1, 2])
            for state, message in (
                ({'nope': 'h_out'}, "Unknown ONNX input 'nope' in state"),
                ({'h_in': 'nope'}, "Unknown ONNX output 'nope' in state"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    OnnxRunner(path, state=state)
            with self.assertRaisesRegex(ValueError, "both state and extra_inputs"):
                OnnxRunner(
                    path, state={'h_in': 'h_out'}, extra_inputs={'h_in': [[0.0, 0.0]]}
                )
            with self.assertRaisesRegex(ValueError, "no fixed size"):
                OnnxRunner(model('free', [1, 'hidden']), state={'h_in': 'h_out'})
            batched = OnnxRunner(model('batched', [1, 2], 'batch'), state={'h_in': 'h_out'})
            with self.assertRaisesRegex(ValueError, "one observation at a time"):
                batched([[1.0, 2.0], [3.0, 4.0]])

    def test_multi_row_extra_input_preserves_output_dims(self):
        import numpy as np
        from onnx import helper
        from policydiff import OnnxRunner, onnx_same_input

        with TemporaryDirectory() as tmp:
            path = self._make_model(
                tmp,
                'multi_row',
                [helper.make_node('Add', ['obs', 'context'], ['actions'])],
                inputs=[('obs', ['batch', 2]), ('context', ['tokens', 2])],
                outputs=[('actions', ['tokens', 2])],
            )
            runner = OnnxRunner(
                path,
                input_name='obs',
                output_name='actions',
                extra_inputs={'context': [[1.0, 0.0], [0.0, 1.0]]},
            )
            single = runner([1.0, 2.0])
            self.assertEqual(single.shape, (2, 2))
            np.testing.assert_array_equal(single, [[2.0, 2.0], [1.0, 3.0]])
            batched = onnx_same_input(runner, [[1.0, 2.0], [3.0, 4.0]])
            self.assertEqual(batched.shape, (2, 2, 2))
            np.testing.assert_array_equal(batched[1], [[4.0, 4.0], [3.0, 5.0]])

    def test_scalar_input_and_output_rank_handling(self):
        import numpy as np
        from onnx import helper, numpy_helper
        from policydiff import OnnxRunner, onnx_same_input

        with TemporaryDirectory() as tmp:
            path = self._make_model(
                tmp,
                'scalar',
                [helper.make_node('Add', ['obs', 'offset'], ['actions'])],
                inputs=[('obs', [])],
                outputs=[('actions', [])],
                initializers=[
                    numpy_helper.from_array(
                        np.array(3.0, dtype=np.float32), 'offset'
                    )
                ],
            )
            runner = OnnxRunner(path)
            out = runner(2.0)
            self.assertEqual(out.shape, (1,))
            np.testing.assert_array_equal(out, [5.0])
            np.testing.assert_array_equal(runner(np.array(4.0)), [7.0])
            # Gymnasium Box(shape=(1,)) observations squeeze to the scalar input.
            out = runner([2.0])
            self.assertEqual(out.shape, (1,))
            np.testing.assert_array_equal(out, [5.0])
            np.testing.assert_array_equal(
                runner(np.array([[1.0], [2.0]])), [[4.0], [5.0]]
            )
            with self.assertRaises(ValueError):
                runner([2.0, 3.0])
            with self.assertRaises(ValueError):
                runner([[1.0, 2.0]])

            actions = onnx_same_input(path, [[1.0], [2.0]])
            np.testing.assert_array_equal(actions, [[4.0], [5.0]])

    def test_scalar_extra_input_accepts_size_one_vector(self):
        import numpy as np
        from onnx import helper
        from policydiff import OnnxRunner

        with TemporaryDirectory() as tmp:
            path = self._make_model(
                tmp,
                'scalar_extra',
                [helper.make_node('Add', ['obs', 'gain'], ['actions'])],
                inputs=[('obs', ['batch', 2]), ('gain', [])],
                outputs=[('actions', ['batch', 2])],
            )
            for gain in (1.0, [1.0]):
                runner = OnnxRunner(
                    path,
                    input_name='obs',
                    output_name='actions',
                    extra_inputs={'gain': gain},
                )
                np.testing.assert_array_equal(runner([1.0, 2.0]), [2.0, 3.0])
            with self.assertRaises(ValueError):
                OnnxRunner(
                    path,
                    input_name='obs',
                    output_name='actions',
                    extra_inputs={'gain': [1.0, 2.0]},
                )

    def test_unknown_rank_input_and_extra_input_accept_any_shape(self):
        import numpy as np
        from onnx import helper
        from policydiff import OnnxRunner, onnx_same_input

        with TemporaryDirectory() as tmp:
            # ``None`` shape -> tensor type without a ``shape`` field (unknown rank).
            path = self._make_model(
                tmp,
                'unknown_rank',
                [helper.make_node('Add', ['obs', 'bias'], ['actions'])],
                inputs=[('obs', None), ('bias', None)],
                outputs=[('actions', None)],
            )
            runner = OnnxRunner(
                path,
                input_name='obs',
                output_name='actions',
                extra_inputs={'bias': [1.0, 2.0, 3.0]},
            )
            self.assertIsNone(runner.input_shape)
            np.testing.assert_array_equal(
                runner([1.0, 1.0, 1.0]), [2.0, 3.0, 4.0]
            )
            np.testing.assert_array_equal(
                runner([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
                [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]],
            )
            np.testing.assert_array_equal(
                onnx_same_input(runner, [[0.0, 0.0, 0.0]]), [[1.0, 2.0, 3.0]]
            )

            scalar_bias = OnnxRunner(
                path,
                input_name='obs',
                output_name='actions',
                extra_inputs={'bias': 0.5},
            )
            np.testing.assert_array_equal(scalar_bias([1.0, 2.0]), [1.5, 2.5])


@unittest.skipUnless(
    importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
    'weights extra',
)
class TorchScriptRunnerEdgeCaseTests(unittest.TestCase):
    def test_unbatched_1d_stateful_module_is_not_double_stepped(self):
        import numpy as np
        import torch
        import torch.nn as nn
        from policydiff.adapters import torchscript_runner

        class Strict1DPolicy(nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden = torch.zeros(2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.hidden = self.hidden + 1.0
                if x.dim() != 1:
                    raise RuntimeError('expected 1D observation')
                return self.hidden

            @torch.jit.export
            def reset(self):
                self.hidden.zero_()

        reference = Strict1DPolicy().eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'strict_1d.pt'
            torch.jit.script(reference).save(str(path))
            runner = torchscript_runner(path, allow_torchscript=True)
            obs = np.array([1.0, 2.0], dtype=np.float32)

            reference.reset()
            first = reference(torch.as_tensor(obs)).detach().cpu().numpy()
            second = reference(torch.as_tensor(obs)).detach().cpu().numpy()
            np.testing.assert_array_equal(runner(obs), first)
            np.testing.assert_array_equal(runner(obs), second)

            runner.reset()
            np.testing.assert_array_equal(runner(obs), first)


class ReleaseWorkflowTests(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parent.parent
    RELEASE_WORKFLOW = REPO_ROOT / '.github' / 'workflows' / 'release.yml'
    CI_WORKFLOW = REPO_ROOT / '.github' / 'workflows' / 'ci.yml'
    DEVELOPMENT_DOC = REPO_ROOT / 'docs' / 'development.md'

    @staticmethod
    def _extract_run_blocks(text):
        lines = text.splitlines()
        blocks = []
        i = 0
        while i < len(lines):
            stripped = lines[i].lstrip()
            if stripped.startswith('run:'):
                indent = len(lines[i]) - len(stripped)
                rest = stripped[len('run:'):].strip()
                if rest in ('|', '|-', '>', '>-'):
                    block_lines = []
                    i += 1
                    while i < len(lines):
                        line = lines[i]
                        if not line.strip():
                            block_lines.append('')
                            i += 1
                            continue
                        if len(line) - len(line.lstrip()) <= indent:
                            break
                        block_lines.append(line)
                        i += 1
                    blocks.append('\n'.join(block_lines))
                    continue
                if rest:
                    blocks.append(rest)
            i += 1
        return blocks

    @staticmethod
    def _extract_version_check_script(text):
        marker = "python - <<'EOF'"
        start = text.index(marker) + len(marker)
        end = text.index('\n          EOF', start)
        return textwrap.dedent(text[start:end].lstrip('\n'))

    def test_release_workflow_unconditional_contract(self):
        self.assertTrue(self.RELEASE_WORKFLOW.is_file())
        text = self.RELEASE_WORKFLOW.read_text(encoding='utf-8')
        ci_text = self.CI_WORKFLOW.read_text(encoding='utf-8')

        for expected in (
            '- "v*"',
            'PIP_DISABLE_PIP_VERSION_CHECK: "1"',
            'group: release-${{ github.ref }}',
            'cancel-in-progress: false',
            'TAG_NAME: ${{ github.ref_name }}',
            'GH_TOKEN: ${{ github.token }}',
            'tomllib',
            'python -m build',
            'twine check dist/*',
            'working-directory: /tmp',
            'policydiff ${TAG_NAME#v}',
            'actions/upload-artifact@v4',
            'if-no-files-found: error',
            'actions/download-artifact@v4',
            'pypa/gh-action-pypi-publish@release/v1',
            'https://test.pypi.org/legacy/',
            'https://test.pypi.org/p/policydiff',
            'https://pypi.org/p/policydiff',
            'id-token: write',
            'contents: write',
            'name: testpypi',
            'name: pypi',
            '--repo "$GITHUB_REPOSITORY"',
            '--verify-tag',
            '--generate-notes',
            '--clobber',
            '--prerelease',
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, text)

        for forbidden in (
            'PYPI_API_TOKEN',
            'TEST_PYPI_API_TOKEN',
            'secrets.',
            'password:',
            '__token__',
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, text)

        run_blocks = self._extract_run_blocks(text)
        self.assertGreaterEqual(len(run_blocks), 5)
        for block in run_blocks:
            self.assertNotIn('${{', block)

        smoke_start = ci_text.index('      - name: Smoke-test the CLI\n')
        smoke_end = ci_text.index('      - uses: actions/upload-artifact@v4', smoke_start)
        ci_smoke_commands = [
            line.strip()
            for line in ci_text[smoke_start:smoke_end].splitlines()
            if line.strip().startswith(('/tmp/wheel-env/', 'test -s '))
        ]
        self.assertGreaterEqual(len(ci_smoke_commands), 7)
        for cmd in ci_smoke_commands:
            with self.subTest(smoke_cmd=cmd):
                self.assertIn(cmd, text)

    def test_release_workflow_yaml_structure(self):
        try:
            import yaml
        except ImportError:
            self.skipTest('PyYAML not installed')

        data = yaml.safe_load(self.RELEASE_WORKFLOW.read_text(encoding='utf-8'))
        triggers = data['on'] if 'on' in data else data[True]
        self.assertEqual(triggers, {'push': {'tags': ['v*']}})
        self.assertEqual(data['permissions'], {'contents': 'read'})
        self.assertEqual(data['env'], {'PIP_DISABLE_PIP_VERSION_CHECK': '1'})
        self.assertEqual(
            data['concurrency'],
            {'group': 'release-${{ github.ref }}', 'cancel-in-progress': False},
        )

        jobs = data['jobs']
        self.assertEqual(
            list(jobs.keys()),
            ['build', 'publish-testpypi', 'publish-pypi', 'github-release'],
        )

        build = jobs['build']
        self.assertNotIn('needs', build)
        self.assertEqual(build['runs-on'], 'ubuntu-latest')
        self.assertEqual(build['timeout-minutes'], 15)
        self.assertEqual(build['permissions'], {'contents': 'read'})

        checkout_steps = [
            s for s in build['steps'] if s.get('uses') == 'actions/checkout@v4'
        ]
        self.assertEqual(len(checkout_steps), 1)
        self.assertEqual(checkout_steps[0].get('with'), {'persist-credentials': False})

        upload_steps = [
            s for s in build['steps'] if s.get('uses') == 'actions/upload-artifact@v4'
        ]
        self.assertEqual(len(upload_steps), 1)
        self.assertEqual(
            upload_steps[0]['with'],
            {'name': 'dist', 'path': 'dist/', 'if-no-files-found': 'error'},
        )

        smoke_steps = [
            s for s in build['steps'] if s.get('name') == 'Smoke-test the CLI'
        ]
        self.assertEqual(len(smoke_steps), 1)
        self.assertEqual(smoke_steps[0]['working-directory'], '/tmp')
        self.assertEqual(smoke_steps[0]['env'], {'TAG_NAME': '${{ github.ref_name }}'})

        testpypi = jobs['publish-testpypi']
        self.assertEqual(testpypi['needs'], 'build')
        self.assertEqual(testpypi['runs-on'], 'ubuntu-latest')
        self.assertEqual(testpypi['timeout-minutes'], 10)
        self.assertEqual(
            testpypi['environment'],
            {'name': 'testpypi', 'url': 'https://test.pypi.org/p/policydiff'},
        )
        self.assertEqual(testpypi['permissions'], {'id-token': 'write'})
        self.assertEqual(
            testpypi['steps'][0]['uses'], 'actions/download-artifact@v4'
        )
        self.assertEqual(
            testpypi['steps'][0]['with'], {'name': 'dist', 'path': 'dist/'}
        )
        self.assertEqual(
            testpypi['steps'][1]['uses'], 'pypa/gh-action-pypi-publish@release/v1'
        )
        self.assertEqual(
            testpypi['steps'][1]['with'],
            {'repository-url': 'https://test.pypi.org/legacy/'},
        )

        pypi = jobs['publish-pypi']
        self.assertEqual(pypi['needs'], 'publish-testpypi')
        self.assertEqual(pypi['runs-on'], 'ubuntu-latest')
        self.assertEqual(pypi['timeout-minutes'], 10)
        self.assertEqual(
            pypi['environment'],
            {'name': 'pypi', 'url': 'https://pypi.org/p/policydiff'},
        )
        self.assertEqual(pypi['permissions'], {'id-token': 'write'})
        self.assertEqual(pypi['steps'][0]['uses'], 'actions/download-artifact@v4')
        self.assertEqual(pypi['steps'][0]['with'], {'name': 'dist', 'path': 'dist/'})
        self.assertEqual(
            pypi['steps'][1]['uses'], 'pypa/gh-action-pypi-publish@release/v1'
        )
        self.assertNotIn('with', pypi['steps'][1])

        release = jobs['github-release']
        self.assertEqual(release['needs'], 'publish-pypi')
        self.assertEqual(release['runs-on'], 'ubuntu-latest')
        self.assertEqual(release['timeout-minutes'], 10)
        self.assertEqual(release['permissions'], {'contents': 'write'})
        self.assertEqual(
            release['steps'][0]['uses'], 'actions/download-artifact@v4'
        )
        self.assertEqual(
            release['steps'][0]['with'], {'name': 'dist', 'path': 'dist/'}
        )
        release_step = release['steps'][1]
        self.assertEqual(
            release_step['env'],
            {'GH_TOKEN': '${{ github.token }}', 'TAG_NAME': '${{ github.ref_name }}'},
        )
        self.assertIn('gh release create "$TAG_NAME" "${files[@]}"', release_step['run'])
        self.assertIn('gh release upload "$TAG_NAME" "${files[@]}"', release_step['run'])

        for job_name, job in jobs.items():
            for step in job['steps']:
                if 'run' in step:
                    with self.subTest(job=job_name, step=step.get('name')):
                        self.assertNotIn('${{ github.ref_name }}', step['run'])

    def test_release_tag_version_check_script(self):
        script = self._extract_version_check_script(
            self.RELEASE_WORKFLOW.read_text(encoding='utf-8')
        )
        self.assertIn('tomllib.load', script)
        self.assertIn('tag.startswith("v")', script)
        self.assertIn('tag_version != version', script)

        try:
            import tomllib  # noqa: F401
        except ImportError:
            self.skipTest('tomllib requires Python 3.11+')

        with TemporaryDirectory() as tmp:
            (Path(tmp) / 'pyproject.toml').write_text(
                '[project]\nname = "policydiff"\nversion = "1.2.3"\n',
                encoding='utf-8',
            )
            env_base = {k: v for k, v in os.environ.items() if k != 'TAG_NAME'}

            ok = subprocess.run(
                [sys.executable, '-c', script],
                cwd=tmp,
                env={**env_base, 'TAG_NAME': 'v1.2.3'},
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn('v1.2.3', ok.stdout)

            mismatch = subprocess.run(
                [sys.executable, '-c', script],
                cwd=tmp,
                env={**env_base, 'TAG_NAME': 'v1.2.4'},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn('1.2.4', mismatch.stderr)
            self.assertIn('1.2.3', mismatch.stderr)

            no_prefix = subprocess.run(
                [sys.executable, '-c', script],
                cwd=tmp,
                env={**env_base, 'TAG_NAME': '1.2.3'},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(no_prefix.returncode, 0)
            self.assertIn("start with 'v'", no_prefix.stderr)

            empty = subprocess.run(
                [sys.executable, '-c', script],
                cwd=tmp,
                env={**env_base, 'TAG_NAME': ''},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(empty.returncode, 0)
            self.assertIn("start with 'v'", empty.stderr)

            (Path(tmp) / 'pyproject.toml').write_text(
                '[project]\nname = "policydiff"\nversion = "1.2.3rc1"\n',
                encoding='utf-8',
            )
            prerelease_ok = subprocess.run(
                [sys.executable, '-c', script],
                cwd=tmp,
                env={**env_base, 'TAG_NAME': 'v1.2.3rc1'},
                capture_output=True,
                text=True,
            )
            self.assertEqual(prerelease_ok.returncode, 0, prerelease_ok.stderr)

            (Path(tmp) / 'pyproject.toml').write_text(
                '[project]\nname = "policydiff"\nversion = "1.2.3+local"\n',
                encoding='utf-8',
            )
            local_rejected = subprocess.run(
                [sys.executable, '-c', script],
                cwd=tmp,
                env={**env_base, 'TAG_NAME': 'v1.2.3+local'},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(local_rejected.returncode, 0)
            self.assertIn('local version', local_rejected.stderr)

    def test_release_documentation_in_development_guide(self):
        doc = self.DEVELOPMENT_DOC.read_text(encoding='utf-8')
        self.assertIn('## Releasing', doc)
        for token in (
            'adammong/policydiff',
            'release.yml',
            'pypi.org',
            'test.pypi.org',
            'testpypi',
            'pypi',
            'https://github.com/adammong/policydiff/issues/26',
            'pyproject.toml',
            'git checkout main && git pull',
            'git tag vX.Y.Z',
            'Re-run failed jobs',
            'GITHUB_TOKEN',
            'pages.yml',
        ):
            with self.subTest(token=token):
                self.assertIn(token, doc)


