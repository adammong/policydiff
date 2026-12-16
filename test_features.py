import contextlib
import importlib.metadata
import importlib.util
import io
import re
import subprocess
import sys
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from policydiff import __version__, get_version, report, Run, save
from policydiff.adapters import tracking, ros2_mcap, lerobot, skeleton, sb3
from policydiff.cli import _parse_pyproject_version, _read_pyproject_version, main, render


from unittest.mock import patch
from policydiff import Issue, check, check_pair
from policydiff.artifacts import check_timestamps, paired, validate
from policydiff.geometry import check_geometry


def _pyproject_version():
    text = (Path(__file__).resolve().parent / "pyproject.toml").read_text(encoding="utf8")
    try:
        import tomllib
    except ImportError:
        match = re.search(r'(?ms)^\[project\]\s.*?^version\s*=\s*"([^"]+)"', text)
        assert match is not None
        return match.group(1)
    return tomllib.loads(text)["project"]["version"]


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
        self.assertIn(r'\u003c/script>',render(self.path))
        self.assertEqual(sum(r['regression'] for r in report()),1)

    def test_tracking(self):
        metrics=tracking(self.a,self.b,'q',.02,4)
        self.assertEqual(metrics['lag_seconds'],.04)
        self.assertEqual(metrics['aligned_rmse'],0)

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'logs extra')
    def test_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({'episode_index':[1,1,2],'timestamp':[.1,0,0],
            'observation.state':[[1.],[2.],[3.]],'action':[[.2],[.3],[.1]]}),self.path)
        r,dt=lerobot(self.path,1,'A')
        self.assertEqual(dt,.1)
        self.assertEqual(r.frames[0][1],2)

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
        env.close()
