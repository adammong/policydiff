import gzip
import json
import contextlib
import importlib.metadata
import importlib.util
import io
import gzip
import json
import policydiff
from policydiff import render_site
from policydiff.cli import read
import re
import subprocess
import sys
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from policydiff.adapters import (
    _ADAPTERS,
    Adapter,
    EpisodeRef,
    FieldMapping,
    MissingExtraError,
    UnitSpec,
    detect_adapter,
    get_adapter,
    lerobot,
    list_adapters,
    load_mapping,
    register_adapter,
    ros2_mcap,
    ros2_mcap_topics,
    sb3,
    skeleton,
    tracking,
)
from policydiff.ros_topics import (
    TopicSpec,
    extract_message,
    merge_topic_streams,
    normalize_msg_type,
    parse_field_spec,
    parse_mapping,
)
from policydiff.artifacts import DEMO, validate
from unittest import mock
from policydiff import __version__, get_version, report, Run, save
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

FIXTURES = Path(__file__).parent / "tests" / "fixtures"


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
        html=render(self.path)
        self.assertIn(r'\u003c/script>',html)
        self.assertIn('id="dropOverlay"',html)
        self.assertIn('role="status"',html)
        self.assertIn('aria-live="polite"',html)
        self.assertIn('id="privacyNotice"',html)
        self.assertIn('.json.gz',html)
        self.assertEqual(sum(r['regression'] for r in report()),1)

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
        self.assertIn('<script src="three.min.js"></script>', index_html)
        self.assertIn('<script src="viewer3d.js"></script>', index_html)
        self.assertIn('<script src="app.js"></script>', index_html)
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
