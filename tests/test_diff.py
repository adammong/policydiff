from collections import OrderedDict
import contextlib
import gzip
import importlib.util
import io
import json
import math
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from policydiff import OnnxRunner, Run, onnx_runner, onnx_same_input, record_gym, save, save_run
from policydiff.adapters import (
    OnnxRunner as AdapterOnnxRunner,
    onnx_runner as adapter_onnx_runner,
    onnx_same_input as adapter_onnx_same_input,
)
from policydiff.adapters import TorchScriptRunner, torchscript_runner
from policydiff.artifacts import (
    _unwrap_state_dict,
    config,
    config_diff,
    discover,
    is_torchscript,
    read_json,
    weights,
)
from policydiff.cli import main

HAS_YAML = importlib.util.find_spec("yaml") is not None


class DiffCLI(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = [Run(n) for n in ("base", "candidate")]
        for i in range(100):
            self.a.log({"q": i}, {"u": math.sin(2 * math.pi * i / 10)}, 1)
            if i < 80:
                self.b.log({"q": i + 1}, {"u": 0}, 1)
        self.trace = self.root / "pair.json"
        save(self.trace, self.a, self.b, dt=0.01)
        self.left = self.root / "a"
        self.right = self.root / "b"
        for folder, r in [(self.left, self.a), (self.right, self.b)]:
            folder.mkdir()
            save_run(folder / "trace.json", r, dt=0.01)
            (folder / "config.json").write_text(
                json.dumps({"model": r.name, "action_dim": 1, "control_hz": 100})
            )

    def call(self, *args, code=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["policydiff", *map(str, args), "--json"]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                status = main()
            except SystemExit as e:
                status = e.code
        self.assertEqual(status, code)
        if code == 2:
            return stderr.getvalue()
        return json.loads(stdout.getvalue())

    def call_check(self, path, *args, code=0):
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["policydiff", "check", str(path), *map(str, args)]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                status = main()
            except SystemExit as e:
                status = e.code
        self.assertEqual(status, code)
        if code != 2:
            return json.loads(stdout.getvalue())

    def test_demo(self):
        result = self.call("diff", "--stat", "--failures-only")
        self.assertEqual(result["episodes"][0]["seed"], 7)
        self.assertEqual(result["summary"]["shown"], 1)
        self.assertEqual(result["episodes"][0]["delta"], -4.09)
        self.assertNotIn("actions", result["episodes"][0])

    def test_peaks(self):
        html = self.root / "demo.html"
        ep = self.call(
            "diff", "--actions", "--same-input", "--observations", "--html", html
        )["episodes"][0]
        self.assertIn("inspectPeak", html.read_text())
        self.assertEqual(ep["observations"][0]["step"], 302)
        self.assertAlmostEqual(ep["observations"][0]["peak"], 0.624275)
        self.assertAlmostEqual(ep["same_input"][0]["seconds"], 1.136)
        self.assertNotEqual(ep["same_input"][0]["mae"], ep["actions"][0]["mae"])

    def test_directories(self):
        result = self.call("diff", self.left, self.right)
        self.assertEqual(result["config"][0]["path"], "/model")
        ep = result["episodes"][0]
        self.assertEqual(ep["delta"], -20)
        self.assertEqual(ep["observations"][0]["samples"], 80)
        self.assertEqual(ep["observations"][0]["rmse"], 1)
        self.assertIsNone(ep["actions"][0]["correlation"])
        self.call("diff", self.trace, "--same-input", code=2)
        self.call("diff", self.left, self.right, "--weights", code=2)

    def test_pair_order(self):
        for folder, seeds in [(self.left, [3, 8]), (self.right, [8, 3])]:
            path = folder / "trace.json"
            ep = json.loads(path.read_text())[0]
            path.write_text(
                json.dumps(
                    [
                        dict(ep, seed=s, runs=[dict(ep["runs"][0], score=s)])
                        for s in seeds
                    ]
                )
            )
        self.assertEqual(
            [r["delta"] for r in self.call("diff", self.left, self.right)["episodes"]],
            [0, 0],
        )

    def test_mismatches(self):
        for change in ({"dt": 0.1}, {"seed": 1}, {"signals": [["speed"], ["u"]]}):
            path = self.right / "trace.json"
            save_run(path, self.b, dt=0.01)
            ep = json.loads(path.read_text())[0]
            path.write_text(json.dumps([dict(ep, **change)]))
            self.call("diff", self.left, self.right, code=2)
        path.write_text(json.dumps([ep, ep]))
        self.call("diff", self.left, self.right, code=2)

    def test_bad_recording(self):
        data = json.loads(self.trace.read_text())
        data[0]["runs"][0]["frames"][0].pop()
        self.trace.write_text(json.dumps(data))
        self.assertTrue(self.call("doctor", self.trace, code=1)["errors"])

    def test_single_episode_dict_and_multi_run_invalid_inputs(self):
        data = json.loads(self.trace.read_text())
        single = self.root / "single_episode.json"
        single.write_text(json.dumps(data[0]))
        result = self.call("diff", single, "--actions")
        self.assertEqual(len(result["episodes"]), 1)
        self.call("doctor", single)

        invalid_dir = Path(__file__).parent / "fixtures" / "format" / "invalid"
        invalid_cases = {
            "paired_bad_seed_bool.json": "invalid_seed",
            "paired_bool_frame.json": "non_finite_value",
            "paired_string_frames.json": "invalid_frames",
            "paired_string_frame_value.json": "non_finite_value",
            "paired_duplicate_task_seed.json": "duplicate_episode_key",
        }
        for name in invalid_cases:
            with self.subTest(fixture=name):
                path = invalid_dir / name
                self.call("diff", path, "--actions", code=2)
                doc = self.call("doctor", path, code=1)
                self.assertTrue(doc["errors"])

        for value in (float("nan"), float("inf")):
            bad = json.loads(json.dumps(data))
            bad[0]["runs"][1]["frames"][0][1] = value
            path = self.root / "nonfinite.json"
            path.write_text(json.dumps(bad))
            with self.subTest(value=value):
                self.call("diff", path, code=2)
                self.call("doctor", path, code=1)

    def test_doctor(self):
        self.call("doctor", self.left)
        dep = self.root / "deployment.json"
        dep.write_text('{"control_hz": 50, "joint_names":["shoulder"]}')
        urdf = self.root / "arm.urdf"
        urdf.write_text('<robot><joint type="revolute" name="elbow"/></robot>')
        result = self.call(
            "doctor", self.left, "--deployment", dep, "--robot", urdf, code=1
        )
        errors = result["errors"]
        self.assertTrue(any("control_hz" in e for e in errors))
        self.assertTrue(any("URDF" in e for e in errors))
        joints = result["comparison"]["matrix"]["joint_names"]
        self.assertEqual(joints["robot"], ["elbow"])
        self.assertEqual(joints["deployment"], ["shoulder"])
        self.assertEqual(joints["mismatched_roles"], ["robot"])
        self.assertIn(
            {
                "key": "joint_names",
                "reference": "robot",
                "role": "deployment",
                "expected": ["elbow"],
                "actual": ["shoulder"],
                "code": "robot_joint_mismatch",
            },
            result["comparison"]["mismatches"],
        )
        self.assertEqual(result["roles"]["robot"], str(urdf))

    def test_doctor_roles_matrix_and_validation(self):
        dep = self.root / "deployment.json"
        dep.write_text(json.dumps({"control_hz": 50, "action_dim": 1}))
        result = self.call("doctor", self.left, "--deployment", dep, code=1)
        comparison = result["comparison"]
        self.assertEqual(comparison["reference"], "deployment")
        self.assertEqual(comparison["matrix"]["control_hz"]["status"], "mismatch")
        self.assertEqual(
            comparison["mismatches"][0]["code"], "deployment_mismatch"
        )
        result = self.call(
            "doctor", self.left, self.right, "--deployment", dep, code=1
        )
        self.assertTrue(
            any(m["key"] == "control_hz" for m in result["comparison"]["mismatches"])
        )
        out = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "policydiff",
                    "doctor",
                    str(self.left),
                    "--deployment",
                    str(dep),
                ],
            ),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(main(), 1)
        self.assertIn("Configuration comparison", out.getvalue())
        self.assertIn("DIFF control_hz", out.getvalue())

        bad = self.root / "bad.json"
        bad.write_text(json.dumps({"control_hz": "fifty", "action_dim": 1}))
        result = self.call("doctor", self.left, "--deployment", bad, code=1)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("invalid_config_field", codes)
        self.assertIn("deployment_mismatch", codes)

        json_bad = self.root / "broken.json"
        json_bad.write_text("{")
        result = self.call("doctor", self.left, "--deployment", json_bad, code=1)
        self.assertIn(
            "config_parse_error", [issue["code"] for issue in result["issues"]]
        )
        yaml_bad = self.root / "bad.yaml"
        yaml_bad.write_text("control_hz: [unclosed\n")
        result = self.call("doctor", self.left, "--deployment", yaml_bad, code=1)
        # Without the yaml extra the file cannot be parsed at all.
        self.assertIn(
            "config_parse_error" if HAS_YAML else "config_dependency_missing",
            [issue["code"] for issue in result["issues"]],
        )
        result = self.call(
            "doctor", self.left, "--deployment", self.root / "missing.json", code=1
        )
        self.assertIn("config_io_error", [issue["code"] for issue in result["issues"]])

        ep = json.loads((self.left / "trace.json").read_text())[0]
        two_runs = self.root / "two.json"
        two_runs.write_text(json.dumps([dict(ep, runs=ep["runs"] * 2)]))
        result = self.call("doctor", self.left, two_runs, code=1)
        self.assertIn(
            "invalid_run_count", [issue["code"] for issue in result["issues"]]
        )

    def doctor_text(self, *args):
        out = io.StringIO()
        with (
            patch("sys.argv", ["policydiff", "doctor", *map(str, args)]),
            contextlib.redirect_stdout(out),
        ):
            status = main()
        return status, out.getvalue()

    def test_doctor_paired_deployment_compares_every_config(self):
        # Issue #73: a third (deployment) config must not skip units/joint_names.
        for folder in (self.left, self.right):
            (folder / "config.json").write_text(
                json.dumps(
                    {"action_dim": 1, "control_hz": 100, "units": "rad", "joint_names": ["u"]}
                )
            )
        dep = self.root / "deployment.json"
        dep.write_text(
            json.dumps(
                {"action_dim": 1, "control_hz": 100, "units": "deg", "joint_names": ["v"]}
            )
        )
        self.call("doctor", self.left, self.right)
        result = self.call("doctor", self.left, self.right, "--deployment", dep, code=1)
        found = {
            (m["role"], m["key"], m["reference"], m["code"])
            for m in result["comparison"]["mismatches"]
        }
        for role in ("baseline", "candidate"):
            for key in ("units", "joint_names"):
                self.assertIn((role, key, "deployment", "deployment_mismatch"), found)
        self.assertEqual(len(found), 4)
        self.assertEqual(
            result["comparison"]["roles"], ["baseline", "candidate", "deployment"]
        )
        units = result["comparison"]["matrix"]["units"]
        self.assertEqual(
            (units["baseline"], units["candidate"], units["deployment"]),
            ("rad", "rad", "deg"),
        )
        self.assertEqual(units["reference"], "deployment")
        self.assertEqual(units["mismatched_roles"], ["baseline", "candidate"])
        self.assertEqual(result["comparison"]["matrix"]["control_hz"]["status"], "match")
        locations = {
            i["location"] for i in result["issues"] if i["code"] == "deployment_mismatch"
        }
        self.assertEqual(
            locations,
            {"baseline.units", "candidate.units", "baseline.joint_names", "candidate.joint_names"},
        )

        # Single config + deployment.
        result = self.call("doctor", self.left, "--deployment", dep, code=1)
        self.assertEqual(
            {(m["role"], m["key"]) for m in result["comparison"]["mismatches"]},
            {("baseline", "units"), ("baseline", "joint_names")},
        )

        # Keys the deployment omits are still compared between the two runs.
        (self.right / "config.json").write_text(
            json.dumps({"action_dim": 1, "control_hz": 100, "units": "deg", "joint_names": ["u"]})
        )
        dep.write_text(json.dumps({"control_hz": 100}))
        result = self.call("doctor", self.left, self.right, "--deployment", dep, code=1)
        self.assertEqual(
            [
                (m["role"], m["key"], m["reference"], m["code"])
                for m in result["comparison"]["mismatches"]
            ],
            [("candidate", "units", "baseline", "config_mismatch")],
        )
        units = result["comparison"]["matrix"]["units"]
        self.assertEqual(units["reference"], "baseline")
        self.assertEqual(units["missing_roles"], ["deployment"])
        self.assertNotIn("deployment", units)

        # Human output prints the matrix and each error exactly once.
        status, text = self.doctor_text(self.left, self.right, "--deployment", dep)
        self.assertEqual(status, 1)
        self.assertIn("Configuration comparison", text)
        self.assertIn(
            'DIFF units: baseline="rad", candidate="deg", deployment=(missing)'
            " (reference: baseline)",
            text,
        )
        self.assertIn('OK   control_hz: baseline=100, candidate=100, deployment=100', text)
        self.assertEqual(text.count("Configuration mismatch in units"), 1)
        self.assertTrue(text.rstrip().endswith("FAIL"))

    def test_doctor_config_errors_are_coded_and_keep_diagnostics(self):
        # Non-numeric fields neither crash nor hide the checks that follow.
        bad = self.root / "bad.json"
        bad.write_text(json.dumps({"control_hz": "fifty", "action_dim": 2}))
        result = self.call("doctor", self.left, "--deployment", bad, code=1)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("invalid_config_field", codes)
        self.assertIn("trace_config_mismatch", codes)
        self.assertIn("Invalid control_hz", result["errors"])
        self.assertIn("Seed 0 action_dim differs from trace (1)", result["errors"])
        self.assertIn("1 valid episode(s)", result["checks"])

        # YAML parsing needs the optional extra; without it every YAML file
        # must surface as a coded dependency error instead.
        missing = "config_dependency_missing"
        cases = {
            "missing.json": (None, "config_io_error"),
            "broken.json": ("{", "config_parse_error"),
            "nan.json": ('{"control_hz": NaN}', "invalid_config"),
            "list.json": ("[1, 2]", "invalid_config"),
            "bad.yaml": ("control_hz: [unclosed\n", "config_parse_error" if HAS_YAML else missing),
            "nan.yaml": ("control_hz: .nan\n", "invalid_config" if HAS_YAML else missing),
        }
        for name, (text, code) in cases.items():
            with self.subTest(name):
                path = self.root / name
                if text is not None:
                    path.write_text(text)
                result = self.call("doctor", self.left, "--deployment", path, code=1)
                config_issues = [
                    i for i in result["issues"] if i["location"] == "deployment"
                ]
                self.assertEqual([i["code"] for i in config_issues], [code])
                self.assertIn(f"[{code}] deployment:", result["errors"][0])
                # The baseline config is still parsed and reported.
                self.assertIn("Configuration parsed", result["checks"])
                self.assertIn("1 valid episode(s)", result["checks"])

    def test_doctor_two_file_mode_requires_single_run_files(self):
        self.call("doctor", self.left / "trace.json", self.right / "trace.json")
        for paired_file in (self.trace,):
            self.assertIn(
                "Expected 1 run(s) per episode",
                self.call("diff", paired_file, self.right / "trace.json", code=2),
            )
            result = self.call(
                "doctor", paired_file, self.right / "trace.json", code=1
            )
            run_issues = [i for i in result["issues"] if i["code"] == "invalid_run_count"]
            self.assertEqual([i["location"] for i in run_issues], ["a[0].runs"])
            self.assertNotIn("1 valid paired episode(s)", result["checks"])
        self.call("diff", self.trace, self.trace, code=2)
        result = self.call("doctor", self.trace, self.trace, code=1)
        self.assertEqual(
            sorted(
                i["location"] for i in result["issues"] if i["code"] == "invalid_run_count"
            ),
            ["a[0].runs", "b[0].runs"],
        )

    def test_config(self):
        self.assertEqual(config_diff({"a/b": None}, {})[0]["path"], "/a~1b")
        self.assertEqual(config_diff({"a": False}, {"a": 0})[0]["status"], "changed")

    def test_suite(self):
        spec = self.root / "spec.json"
        for bound, status in [(1, 0), (0.99, 1)]:
            spec.write_text(
                json.dumps(
                    {
                        "tests": [
                            {"metric": "observations.rmse", "signal": "q", "max": bound}
                        ]
                    }
                )
            )
            self.assertEqual(
                self.call("test", spec, self.trace, code=status)[0]["passed"],
                not status,
            )
        spec.write_text('{"tests":[{"metric":"bogus","max":2}]}')
        self.call("test", spec, self.trace, code=2)

    def test_gzip_inputs_all_commands(self):
        gz = self.root / "pair.json.gz"
        gz.write_bytes(gzip.compress(self.trace.read_bytes()))
        self.assertEqual(self.call("diff", gz), self.call("diff", self.trace))
        self.assertEqual(self.call("doctor", gz)["errors"], [])
        spec = self.root / "spec.json"
        spec.write_text(
            json.dumps(
                {
                    "tests": [
                        {"metric": "observations.rmse", "signal": "q", "max": 2}
                    ]
                }
            )
        )
        self.assertTrue(self.call("test", spec, gz)[0]["passed"])

        left, right = self.root / "gz_a", self.root / "gz_b"
        left.mkdir()
        right.mkdir()
        save_run(left / "trace.json.gz", self.a, dt=0.01)
        save_run(right / "trace.json.gz", self.b, dt=0.01)
        self.assertEqual(self.call("diff", left, right)["episodes"][0]["delta"], -20)

        def run_cli(*args):
            out, err = io.StringIO(), io.StringIO()
            with (
                patch("sys.argv", ["policydiff", *map(str, args)]),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                try:
                    status = main()
                except SystemExit as exc:
                    status = exc.code
            return status, out.getvalue(), err.getvalue()

        status, out, err = run_cli("check", gz, "--tolerance", "100")
        self.assertEqual(status, 0, err)
        self.assertFalse(json.loads(out)[0]["regression"])
        status, _, err = run_cli("check", gz)
        self.assertEqual(status, 1, err)

        exported = self.root / "gz.html"
        status, _, err = run_cli(
            "export", exported, "--file", gz, "--no-demos"
        )
        self.assertIn(status, (None, 0), err)
        self.assertIn('"name": "base"', exported.read_text(encoding="utf8"))

        site = self.root / "gz_site"
        status, _, err = run_cli("export-site", site, "--no-demos", gz)
        self.assertIn(status, (None, 0), err)
        self.assertEqual(
            json.loads((site / "initial.json").read_text(encoding="utf8")),
            json.loads(self.trace.read_text()),
        )

        with patch("policydiff.cli.serve") as serve:
            status, _, err = run_cli("serve", gz, "--no-browser")
            self.assertIn(status, (None, 0), err)
            serve.assert_called_once()
            html, port, launch = serve.call_args.args
            self.assertEqual(port, 8765)
            self.assertFalse(launch)
            self.assertIn('"name": "base"', html)

    def test_corrupt_gzip_fails_cleanly(self):
        payload = gzip.compress(self.trace.read_bytes())
        corrupt = bytearray(payload)
        corrupt[40:80] = b"x" * 40
        cases = {
            "truncated": payload[: len(payload) // 2],
            "bad_header": b"\x1f\x8b" + b"garbage" * 20,
            "corrupt": bytes(corrupt),
        }
        for label, raw in cases.items():
            path = self.root / f"{label}.json.gz"
            path.write_bytes(raw)
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "truncated or corrupt gzip"):
                    read_json(path)
                for command, code in (("diff", 2), ("doctor", 1), ("check", 2)):
                    out, err = io.StringIO(), io.StringIO()
                    with (
                        patch("sys.argv", ["policydiff", command, str(path)]),
                        contextlib.redirect_stdout(out),
                        contextlib.redirect_stderr(err),
                    ):
                        try:
                            status = main()
                        except SystemExit as exc:
                            status = exc.code
                    text = out.getvalue() + err.getvalue()
                    self.assertEqual(status, code, (command, text))
                    self.assertIn(str(path), text)
                    self.assertIn("truncated or corrupt gzip", text)
                    self.assertNotIn("Traceback", text)

    def test_gzipped_yaml_not_discovered_as_config(self):
        folder = self.root / "yaml_gz"
        folder.mkdir()
        save_run(folder / "trace.json", self.a, dt=0.01)
        (folder / "config.yaml.gz").write_bytes(gzip.compress(b"model: base\n"))
        (folder / "params.yml.gz").write_bytes(gzip.compress(b"model: base\n"))
        self.assertEqual(discover(folder, {"trace", "config"}), {"trace": folder / "trace.json"})
        (folder / "config.json.gz").write_bytes(gzip.compress(b'{"model": "base"}'))
        found = discover(folder, {"config"})
        self.assertEqual(found, {"config": folder / "config.json.gz"})
        self.assertEqual(config(found["config"]), {"model": "base"})

    def test_html_no_demos(self):
        full = self.root / "full.html"
        self.call("diff", self.trace, "--html", full)
        slim = self.root / "slim.html"
        self.call("diff", self.trace, "--html", slim, "--no-demos")
        full_text = full.read_text(encoding="utf8")
        slim_text = slim.read_text(encoding="utf8")
        self.assertLess(len(slim_text), 1_000_000)
        self.assertGreater(len(full_text), len(slim_text) + 6_000_000)
        self.assertNotIn("shoulder_pan_joint", slim_text)
        self.assertIn("const demo=null;const armDemo=null;const initial=[", slim_text)
        self.assertIn('"task": "Robot"', slim_text)

    def test_suite_rejects_non_string_metric(self):
        spec = self.root / "spec.json"
        for metric in (True, 123, None):
            spec.write_text(json.dumps({"tests": [{"metric": metric, "max": 2}]}))
            err = self.call("test", spec, self.trace, code=2)
            self.assertIn("Test metric must be a string", err)

    def test_suite_requires_signal(self):
        spec = self.root / "spec.json"
        spec.write_text(json.dumps({"tests": [{"metric": "actions.mae", "max": 2}]}))
        err = self.call("test", spec, self.trace, code=2)
        self.assertIn("Specify a signal for signal metrics", err)

    def test_suite_rejects_unknown_signal(self):
        spec = self.root / "spec.json"
        spec.write_text(
            json.dumps({"tests": [{"metric": "actions.mae", "signal": "nope", "max": 2}]})
        )
        err = self.call("test", spec, self.trace, code=2)
        self.assertIn("Unknown actions signal 'nope'", err)

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "yaml extra")
    def test_suite_rejects_non_finite_bounds(self):
        spec = self.root / "spec.yaml"
        for bound, shown in ((".nan", "nan"), (".inf", "inf"), ("-.inf", "-inf")):
            spec.write_text(f"tests:\n  - metric: return\n    max: {bound}\n")
            err = self.call("test", spec, self.trace, code=2)
            self.assertIn(f"{spec} contains a non-finite number ({shown})", err)

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "yaml extra")
    def test_suite_rejects_yaml_date(self):
        spec = self.root / "spec.yaml"
        spec.write_text("tests:\n  - name: 2024-01-01\n    metric: return\n    max: 1\n")
        err = self.call("test", spec, self.trace, code=2)
        self.assertIn(
            f"{spec} contains a value JSON cannot represent (date 2024-01-01); "
            "quote it as a string",
            err,
        )
        self.assertNotIn("non-finite", err)

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "yaml extra")
    def test_suite_rejects_self_referencing_yaml_anchor(self):
        spec = self.root / "spec.yaml"
        spec.write_text("tests: &loop\n  - *loop\n")
        err = self.call("test", spec, self.trace, code=2)
        self.assertIn(
            f"{spec} contains a self-referencing value (recursive YAML anchor)", err
        )
        self.assertNotIn("non-finite", err)

    def test_html_extension_validated_before_output(self):
        out = self.root / "report.txt"
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["policydiff", "diff", "--stat", "--html", str(out)]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertFalse(out.exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "analysis extra")
    def test_frequency(self):
        row = self.call("diff", self.trace, "--frequency")["episodes"][0]["actions"][0]
        self.assertEqual(row["a_hz"], 10)
        self.assertIsNone(row["b_hz"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "analysis extra")
    def test_frequency_zero_spectrum(self):
        a, b = Run("base"), Run("candidate")
        for value in (1.0, 0.0, 0.0, -1.0):
            a.log({"q": 0.0}, {"u": value}, 0)
            b.log({"q": 0.0}, {"u": value}, 0)
        path = self.root / "hanning.json"
        save(path, a, b, dt=0.02)
        row = self.call("diff", path, "--frequency")["episodes"][0]["actions"][0]
        self.assertIsNone(row["a_hz"])
        self.assertIsNone(row["b_hz"])

        # Float noise in the mean (0.15000000000000002) leaves ~1e-16 of
        # non-DC power after windowing; that is not a dominant frequency.
        a, b = Run("base"), Run("candidate")
        mid = (0.1 + 0.2) / 2
        for value in (0.1, mid, mid, 0.2):
            a.log({"q": 0.0}, {"u": value}, 0)
            b.log({"q": 0.0}, {"u": value}, 0)
        path = self.root / "hanning-noise.json"
        save(path, a, b, dt=0.02)
        row = self.call("diff", path, "--frequency")["episodes"][0]["actions"][0]
        self.assertIsNone(row["a_hz"])
        self.assertIsNone(row["b_hz"])

    def test_signal_stats_numerical_edges(self):
        from policydiff.diff import signal_stats

        def stats_for(x, y):
            ep = {
                "dt": 0.1,
                "seed": 0,
                "task": "Edge",
                "signals": [[], ["u"]],
                "runs": [
                    {
                        "name": "a",
                        "source": "Simulation",
                        "outcome": "Recorded",
                        "score": 0.0,
                        "frames": [[0.0, float(v)] for v in x],
                    },
                    {
                        "name": "b",
                        "source": "Simulation",
                        "outcome": "Recorded",
                        "score": 0.0,
                        "frames": [[0.0, float(v)] for v in y],
                    },
                ],
            }
            return signal_stats(ep, False, False)[0]

        for x, y in (
            ([0.1] * 8, [0.1] * 8),
            ([0.1] * 8, [i / 10 for i in range(8)]),
        ):
            self.assertIsNone(stats_for(x, y)["correlation"])

        for tiny in (1e-100, 1e-160):
            ramp = [i * tiny for i in range(8)]
            row = stats_for(ramp, ramp)
            self.assertAlmostEqual(row["correlation"], 1.0)
            for key in ("mae", "rmse", "peak", "seconds", "correlation"):
                self.assertTrue(math.isfinite(row[key]), (tiny, key, row))
            # Squaring tiny differences must not underflow rmse below mae.
            row = stats_for(ramp, [0.0] * 8)
            self.assertEqual(row["peak"], 7 * tiny)
            self.assertAlmostEqual(row["mae"] / tiny, 3.5)
            self.assertAlmostEqual(row["rmse"] / tiny, math.sqrt(17.5))
            self.assertGreaterEqual(row["rmse"], row["mae"])

        # Correlation is scale invariant even across wildly different scales.
        row = stats_for([i * 1e300 for i in range(8)], [i * 1e-300 for i in range(8)])
        self.assertAlmostEqual(row["correlation"], 1.0)
        row = stats_for([i * 1e-300 for i in range(8)], [-i * 1e300 for i in range(8)])
        self.assertAlmostEqual(row["correlation"], -1.0)

        for huge in (1e200, 1e308):
            for x, y in (
                ([huge] * 8, [0.0] * 8),
                ([huge, -huge] * 4, [-huge, huge] * 4),
            ):
                row = stats_for(x, y)
                for key in ("mae", "rmse", "peak", "seconds", "correlation"):
                    if row[key] is not None:
                        self.assertTrue(math.isfinite(row[key]), (huge, key, row))
                json.dumps(row, allow_nan=False)
            row = stats_for([huge] * 8, [0.0] * 8)
            self.assertEqual(row["peak"], huge)
            self.assertAlmostEqual(row["mae"] / huge, 1.0)
            self.assertAlmostEqual(row["rmse"] / huge, 1.0)
            self.assertIsNone(row["correlation"])
            row = stats_for([huge, -huge] * 4, [-huge, huge] * 4)
            self.assertAlmostEqual(row["correlation"], -1.0)

    def test_diff_extreme_finite_frames_json(self):
        for huge in (1e200, 1e308):
            a, b = Run("base"), Run("candidate")
            for _ in range(4):
                a.log({"q": huge}, {"u": huge}, 0)
                b.log({"q": 0.0}, {"u": 0.0}, 0)
            path = self.root / f"extreme-{huge!r}.json"
            save(path, a, b, dt=0.05)
            result = self.call("diff", path, "--actions", "--observations")
            episode = result["episodes"][0]
            for section in ("actions", "observations"):
                row = episode[section][0]
                for key in ("mae", "rmse", "peak", "seconds"):
                    self.assertTrue(math.isfinite(row[key]), (huge, section, key, row))

    def test_score_delta_overflow_is_rejected(self):
        data = json.loads(self.trace.read_text())
        data[0]["runs"][0]["score"] = 1e308
        data[0]["runs"][1]["score"] = -1e308
        path = self.root / "score-overflow.json"
        path.write_text(json.dumps(data))
        self.call_check(path, code=2)
        spec = self.root / "spec.json"
        spec.write_text(
            json.dumps({"tests": [{"metric": "return_delta", "max": 0}]})
        )
        self.assertIn("overflows", self.call("test", spec, path, code=2))
        self.assertIn("overflows", self.call("diff", path, "--stat", code=2))

    def test_float_noise_delta_consistency(self):
        data = json.loads(self.trace.read_text())
        first = dict(data[0], seed=0)
        first["runs"] = [
            dict(first["runs"][0], score=0.6000000000000001),
            dict(first["runs"][1], score=0.6),
        ]
        second = dict(data[0], seed=1)
        second["runs"] = [
            dict(second["runs"][0], score=1.00000000001),
            dict(second["runs"][1], score=1.0),
        ]
        path = self.root / "float-noise.json"
        path.write_text(json.dumps([first, second]))

        checks = self.call_check(path, code=0)
        self.assertEqual([row["regression"] for row in checks], [False, False])
        self.assertEqual([row["delta"] for row in checks], [0, 0])
        for row in checks:
            self.assertEqual(math.copysign(1.0, row["delta"]), 1.0, row)

        failures = self.call("diff", path, "--failures-only", "--stat")
        self.assertEqual(failures["summary"]["total"], 2)
        self.assertEqual(failures["summary"]["shown"], 0)
        self.assertEqual(failures["summary"]["lower_returns"], 0)
        self.assertEqual(failures["episodes"], [])

        rows = self.call("diff", path, "--stat")
        self.assertEqual(rows["summary"]["lower_returns"], 0)
        self.assertEqual([row["delta"] for row in rows["episodes"]], [0, 0])

        spec = self.root / "noise-spec.json"
        spec.write_text(json.dumps({"tests": [{"metric": "return_delta", "min": 0}]}))
        gates = self.call("test", spec, path)
        self.assertEqual([row["passed"] for row in gates], [True, True])
        self.assertEqual([row["value"] for row in gates], [0, 0])

    def test_missing_rewards_vs_measured_zero(self):
        from policydiff.recorder import episode as make_episode, save_episodes

        def run_cli(*args):
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                patch("sys.argv", ["policydiff", *map(str, args)]),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                try:
                    status = main()
                except SystemExit as exc:
                    status = exc.code
            return status, stdout.getvalue(), stderr.getvalue()

        # Gates never fall back to the demo when a path is missing or an empty variable
        suite = Path(__file__).resolve().parents[1] / "examples" / "suite.json"
        for argv in (["check"], ["check", ""], ["check", " "], ["test", suite], ["test", suite, ""]):
            with self.subTest(argv=argv):
                status, out, err = run_cli(*argv)
                self.assertEqual((status, out), (2, ""))
                self.assertIn("--demo", err)
        self.assertEqual(run_cli("check", "--demo", "--tolerance", 5)[0], 0)
        self.assertEqual(run_cli("test", suite, "--demo")[0], 1)
        for argv in (["check", "x.json", "--demo"], ["test", suite, "x.json", "--demo"]):
            self.assertEqual(run_cli(*argv)[0], 2)

        # Moving vs stationary without rewards
        unscored_a = Run("moving", "CSV", has_rewards=False)
        unscored_b = Run("stationary", "CSV", has_rewards=False)
        for i in range(4):
            unscored_a.log({"q": float(i)}, {"u": 1.0})
            unscored_b.log({"q": 0.0}, {"u": 0.0})
        unscored_path = self.root / "unscored.json"
        save(unscored_path, unscored_a, unscored_b, dt=0.1, seed=5, task="Reach")
        unscored_data = json.loads(unscored_path.read_text(encoding="utf8"))
        self.assertIs(unscored_data[0]["runs"][0]["has_rewards"], False)
        self.assertIs(unscored_data[0]["runs"][1]["has_rewards"], False)

        # save_run preserves has_rewards=False while omitting it when True
        single_unscored = self.root / "single_unscored.json"
        save_run(single_unscored, unscored_a, dt=0.1, seed=5, task="Reach")
        self.assertIs(
            json.loads(single_unscored.read_text(encoding="utf8"))[0]["runs"][0]["has_rewards"],
            False,
        )

        # Measured zero rewards (has_rewards=True omits the field)
        zero_a = Run("moving", "CSV", has_rewards=True)
        zero_b = Run("stationary", "CSV", has_rewards=True)
        for i in range(4):
            zero_a.log({"q": float(i)}, {"u": 1.0}, 0.0)
            zero_b.log({"q": 0.0}, {"u": 0.0}, 0.0)
        zero_path = self.root / "measured_zero.json"
        save(zero_path, zero_a, zero_b, dt=0.1, seed=6, task="Reach")
        zero_data = json.loads(zero_path.read_text(encoding="utf8"))
        self.assertNotIn("has_rewards", zero_data[0]["runs"][0])
        self.assertNotIn("has_rewards", zero_data[0]["runs"][1])

        # check on unscored exits 2 with JSON status='unscored' and stderr diagnostic
        status, out, err = run_cli("check", unscored_path)
        self.assertEqual(status, 2)
        rows = json.loads(out)
        self.assertEqual(len(rows), 1)
        self.assertIs(rows[0]["scored"], False)
        self.assertIsNone(rows[0]["delta"])
        self.assertIs(rows[0]["regression"], False)
        self.assertEqual(rows[0]["status"], "unscored")
        self.assertIn("5", err)
        self.assertIn("missing rewards", err.lower())

        # test gates never pass reward metrics on unscored episodes
        suite = self.root / "reward_suite.json"
        suite.write_text(json.dumps({"tests": [
            {"metric": "return_delta", "min": -5},
            {"metric": "actions.mae", "signal": "u", "max": 10},
        ]}), encoding="utf8")
        status, out, err = run_cli("test", suite, unscored_path)
        self.assertEqual(status, 2)
        self.assertIn("UNSCORED", out)
        self.assertIn("0 failed / 2 checks (1 unscored)", out)
        self.assertIn("without rewards", err)
        status, out, err = run_cli("test", suite, unscored_path, "--json")
        rows = json.loads(out)
        self.assertIs(rows[0]["unscored"], True)
        self.assertIsNone(rows[0]["value"])
        self.assertIs(rows[1]["passed"], True)
        status, out, err = run_cli("test", suite, zero_path)
        self.assertEqual(status, 0)

        # check on measured zero exits 0 with scored=True, delta=0.0, status='pass'
        status, out, err = run_cli("check", zero_path)
        self.assertEqual(status, 0)
        self.assertEqual(err, "")
        rows = json.loads(out)
        self.assertEqual(len(rows), 1)
        self.assertIs(rows[0]["scored"], True)
        self.assertEqual(rows[0]["delta"], 0.0)
        self.assertIs(rows[0]["regression"], False)
        self.assertEqual(rows[0]["status"], "pass")

        # diff --failures-only surfaces unscored episodes in both JSON and terminal output
        diff_json = self.call("diff", unscored_path, "--failures-only")
        self.assertEqual(diff_json["summary"]["total"], 1)
        self.assertEqual(diff_json["summary"]["shown"], 1)
        self.assertEqual(diff_json["summary"]["lower_returns"], 0)
        self.assertEqual(diff_json["summary"]["unscored"], 1)
        self.assertIsNone(diff_json["summary"]["mean_delta"])
        ep_row = diff_json["episodes"][0]
        self.assertIs(ep_row["scored"], False)
        self.assertIsNone(ep_row["a_return"])
        self.assertIsNone(ep_row["b_return"])
        self.assertIsNone(ep_row["delta"])
        self.assertGreater(ep_row["observations"][0]["peak"], 0)

        diff_stat = self.call("diff", unscored_path, "--failures-only", "--stat")
        self.assertEqual(diff_stat["summary"]["shown"], 1)
        self.assertEqual(diff_stat["summary"]["unscored"], 1)
        self.assertNotIn("actions", diff_stat["episodes"][0])

        status, text, _ = run_cli("diff", unscored_path, "--failures-only")
        self.assertEqual(status, 0)
        self.assertIn("unscored 1", text)
        self.assertIn("moving vs stationary  unscored", text)
        self.assertNotIn("Δ 0", text)
        self.assertNotIn("+0.000", text)

        # diff --failures-only --stat hides measured-zero equal episodes
        zero_fail = self.call("diff", zero_path, "--failures-only", "--stat")
        self.assertEqual(zero_fail["summary"]["total"], 1)
        self.assertEqual(zero_fail["summary"]["shown"], 0)
        self.assertEqual(zero_fail["summary"]["lower_returns"], 0)
        self.assertEqual(zero_fail["summary"]["unscored"], 0)
        self.assertEqual(zero_fail["episodes"], [])

        # Mixed file: unscored + measured zero (pass) + regression
        reg_a = Run("moving", "CSV", has_rewards=True)
        reg_b = Run("stationary", "CSV", has_rewards=True)
        for i in range(4):
            reg_a.log({"q": float(i)}, {"u": 1.0}, 2.0)
            reg_b.log({"q": 0.0}, {"u": 0.0}, 1.0)
        mixed_unscored_pass = self.root / "mixed_unscored_pass.json"
        save_episodes(
            mixed_unscored_pass,
            [
                make_episode(unscored_a, unscored_b, dt=0.1, seed=10, task="Reach"),
                make_episode(zero_a, zero_b, dt=0.1, seed=11, task="Reach"),
            ],
        )
        status, out, err = run_cli("check", mixed_unscored_pass)
        self.assertEqual(status, 2)
        self.assertIn("10", err)
        self.assertNotIn("11", err)
        self.assertEqual([r["status"] for r in json.loads(out)], ["unscored", "pass"])

        mixed_all = self.root / "mixed_all.json"
        save_episodes(
            mixed_all,
            [
                make_episode(unscored_a, unscored_b, dt=0.1, seed=10, task="Reach"),
                make_episode(zero_a, zero_b, dt=0.1, seed=11, task="Reach"),
                make_episode(reg_a, reg_b, dt=0.1, seed=12, task="Reach"),
            ],
        )
        status, out, err = run_cli("check", mixed_all)
        self.assertEqual(status, 1)
        self.assertIn("10", err)
        self.assertEqual(
            [r["status"] for r in json.loads(out)],
            ["unscored", "pass", "regression"],
        )

        mixed_stat = self.call("diff", mixed_all, "--stat")
        self.assertEqual(mixed_stat["summary"]["total"], 3)
        self.assertEqual(mixed_stat["summary"]["shown"], 3)
        self.assertEqual(mixed_stat["summary"]["lower_returns"], 1)
        self.assertEqual(mixed_stat["summary"]["unscored"], 1)
        self.assertEqual(mixed_stat["summary"]["mean_delta"], -2.0)

        mixed_fail = self.call("diff", mixed_all, "--failures-only", "--stat")
        self.assertEqual(mixed_fail["summary"]["total"], 3)
        self.assertEqual(mixed_fail["summary"]["shown"], 2)
        self.assertEqual([e["seed"] for e in mixed_fail["episodes"]], [10, 12])
        self.assertEqual(mixed_fail["summary"]["lower_returns"], 1)
        self.assertEqual(mixed_fail["summary"]["unscored"], 1)
        self.assertEqual(mixed_fail["summary"]["mean_delta"], -4.0)

    def test_small_real_regression_is_consistent(self):
        # A delta just above the noise epsilon is a real regression and must
        # be reported identically (nonzero, same sign) by check and diff.
        data = json.loads(self.trace.read_text())
        ep = dict(data[0], seed=0)
        ep["runs"] = [
            dict(ep["runs"][0], score=0.6),
            dict(ep["runs"][1], score=0.6 - 5e-9),
        ]
        path = self.root / "small-regression.json"
        path.write_text(json.dumps([ep]))

        (row,) = self.call_check(path, code=1)
        self.assertTrue(row["regression"])
        self.assertAlmostEqual(row["delta"], -5e-9, delta=1e-12)
        self.assertLess(row["delta"], 0)

        failures = self.call("diff", path, "--failures-only", "--stat")
        self.assertEqual(failures["summary"]["shown"], 1)
        self.assertEqual(failures["summary"]["lower_returns"], 1)
        self.assertEqual(failures["episodes"][0]["delta"], row["delta"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "weights extra")
    def test_weights(self):
        import numpy as np

        a, b = self.root / "a.npz", self.root / "b.npz"
        np.savez(a, u=[1.0, 0], v=[0], w=[1])
        np.savez(b, u=[0.0, 1], v=[0], w=[1, 2])
        u, v, w = self.call("diff", a, b)["weights"]
        self.assertAlmostEqual(u["l2"], math.sqrt(2))
        self.assertEqual(u["cosine"], 0)
        self.assertIsNone(v["relative"])
        self.assertEqual(w["status"], "shape mismatch")
        np.savez(b, u=[float("nan")])
        self.call("doctor", b, code=1)

    def test_generic_same_input_alt_actions_and_html_report(self):
        from policydiff.artifacts import check, paired
        from policydiff.diff import signal_stats

        fixture = (
            Path(__file__).parent
            / "fixtures"
            / "format"
            / "valid"
            / "generic_with_skeleton_and_alt_actions.json"
        )
        result = self.call("diff", fixture, "--same-input")
        ep = result["episodes"][0]
        self.assertEqual(len(ep["same_input"]), 1)
        si = ep["same_input"][0]
        self.assertEqual(si["signal"], "Hip torque (Nm)")
        self.assertEqual(si["samples"], 1)
        self.assertAlmostEqual(si["mae"], 0.05)
        self.assertAlmostEqual(si["rmse"], 0.05)
        self.assertAlmostEqual(si["peak"], 0.05)
        self.assertEqual(si["step"], 0)
        self.assertAlmostEqual(si["seconds"], 0.0)
        self.assertIsNone(si["correlation"])

        # HTML report emits inspectPeak for generic same_input pointing to action col 3, step 0.
        html = self.root / "generic_si.html"
        self.call("diff", fixture, "--same-input", "--html", html, "--no-demos")
        self.assertIn("inspectPeak(0,'replay',3,0)", html.read_text(encoding="utf8"))

        # Behavioral test suite works with same_input metrics on alt_actions fixture.
        suite = self.root / "suite.json"
        suite.write_text(
            json.dumps(
                {
                    "tests": [
                        {
                            "name": "generic same input peak",
                            "metric": "same_input.peak",
                            "signal": "Hip torque (Nm)",
                            "max": 0.1,
                        }
                    ]
                }
            ),
            encoding="utf8",
        )
        rows = self.call("test", suite, fixture)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["passed"])
        self.assertAlmostEqual(rows[0]["value"], 0.05)

        # Partial nulls preserve original frame step and timestamp for peak.
        base = json.loads(self.trace.read_text(encoding="utf8"))[0]
        partial = json.loads(json.dumps(base))
        partial["dt"] = 0.05
        partial["runs"][0]["frames"] = [
            [1.0, 0.0, 0.1, None],
            [1.0, 1.0, 0.2, None],
            [1.0, 2.0, 0.1, None],
        ]
        partial["runs"][1]["frames"] = partial["runs"][1]["frames"][:3]
        partial["runs"][0]["alt_actions"] = [None, [0.4], [0.9]]
        self.assertEqual(check(partial), [])
        stats = signal_stats(partial, observations=False, same_input=True)
        self.assertEqual(stats[0]["samples"], 2)
        self.assertEqual(stats[0]["step"], 2)
        self.assertAlmostEqual(stats[0]["seconds"], 0.10)
        self.assertAlmostEqual(stats[0]["peak"], 0.8)

        # Matching episode same_input and runs[0].alt_actions succeeds; disagreement fails.
        both_ok = json.loads(json.dumps(partial))
        both_ok["same_input"] = [None, [0.4], [0.9]]
        self.assertEqual(check(both_ok), [])
        self.assertEqual(signal_stats(both_ok, False, True)[0]["step"], 2)

        both_bad = json.loads(json.dumps(partial))
        both_bad["same_input"] = [None, [0.5], [0.9]]
        self.assertIn("same_input_mismatch", {i.code for i in check(both_bad)})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            signal_stats(both_bad, False, True)

        # All-null predictions validate structurally but fail --same-input.
        for key in ("same_input", "alt_actions"):
            all_null = json.loads(json.dumps(partial))
            all_null["runs"][0].pop("alt_actions", None)
            all_null.pop("same_input", None)
            if key == "same_input":
                all_null["same_input"] = [None, None, None]
            else:
                all_null["runs"][0]["alt_actions"] = [None, None, None]
            self.assertEqual(check(all_null), [])
            p = self.root / f"all_null_{key}.json"
            p.write_text(json.dumps([all_null]), encoding="utf8")
            self.call("diff", p, "--same-input", code=2)

        # Single-file paired() preserves verified same_input / alt_actions.
        kept = paired([fixture])
        self.assertIn("alt_actions", kept[0]["runs"][0])

    def test_paired_strips_unverified_generic_same_input_and_alt_actions(self):
        from policydiff.artifacts import paired

        left_path = self.left / "trace.json"
        right_path = self.right / "trace.json"
        left_data = json.loads(left_path.read_text(encoding="utf8"))
        right_data = json.loads(right_path.read_text(encoding="utf8"))

        n_left = len(left_data[0]["runs"][0]["frames"])
        n_right = len(right_data[0]["runs"][0]["frames"])
        stale_left = [[0.25] for _ in range(n_left)]
        stale_right = [[0.75] for _ in range(n_right)]
        left_data[0]["same_input"] = stale_left
        left_data[0]["runs"][0]["alt_actions"] = stale_left
        right_data[0]["same_input"] = stale_right
        right_data[0]["runs"][0]["alt_actions"] = stale_right
        left_path.write_text(json.dumps(left_data), encoding="utf8")
        right_path.write_text(json.dumps(right_data), encoding="utf8")

        combined = paired([left_path, right_path])
        self.assertEqual(len(combined), 1)
        self.assertNotIn("same_input", combined[0])
        self.assertNotIn("alt_actions", combined[0]["runs"][0])
        self.assertNotIn("alt_actions", combined[0]["runs"][1])

        # Two-file diff refuses unverified --same-input but allows --actions.
        self.call("diff", left_path, right_path, "--same-input", code=2)
        ok = self.call("diff", left_path, right_path, "--actions")
        self.assertEqual(len(ok["episodes"]), 1)


def tiny_onnx(path, inp="obs", scale=1.0, metadata=None, width=3):
    """A one-layer MatMul policy with optional JSON metadata."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper, save_model

    w = numpy_helper.from_array((np.eye(width, 2) * scale).astype("float32"), "w")
    graph = helper.make_graph(
        [helper.make_node("MatMul", [inp, "w"], ["actions"])],
        "policy",
        [helper.make_tensor_value_info(inp, TensorProto.FLOAT, ["batch", width])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 2])],
        [w],
    )
    model = helper.make_model(
        graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
    )
    for key, value in (metadata or {}).items():
        model.metadata_props.add(key=key, value=json.dumps(value))
    save_model(model, str(path))


@unittest.skipUnless(importlib.util.find_spec("onnx"), "onnx extra")
class OnnxDiff(unittest.TestCase):
    setUp, call = DiffCLI.setUp, DiffCLI.call

    def test_onnx(self):
        a, b = self.root / "a.onnx", self.root / "b.onnx"
        tiny_onnx(a, metadata={"contract": {"rate": 50, "cad": "v07"}})
        tiny_onnx(b, "observation", 2.0, {"contract": {"rate": 50, "cad": "v06"}})
        result = self.call("diff", a, b)
        paths = {r["path"]: r for r in result["interface"]}
        self.assertEqual(paths["/inputs/0/name"]["after"], "observation")
        self.assertEqual(paths["/metadata/contract/cad"]["before"], "v07")
        self.assertNotIn("/metadata/contract/rate", paths)
        (w,) = result["weights"]
        self.assertEqual(w["status"], "changed")
        self.assertAlmostEqual(w["cosine"], 1)
        only = self.call("diff", a, b, "--interface")
        self.assertNotIn("weights", only)
        self.assertEqual(self.call("diff", a, a)["interface"], [])
        self.call("diff", self.left, self.right, "--interface", code=2)

    def test_onnx_doctor(self):
        model = self.root / "m" / "policy.onnx"
        model.parent.mkdir()
        tiny_onnx(model)
        (model.parent / "config.json").write_text('{"observation_dim": 4, "action_dim": 2}')
        result = self.call("doctor", model.parent, code=1)
        self.assertTrue(any("ONNX inputs: obs" in c for c in result["checks"]))
        self.assertEqual(result["errors"], ["observation_dim 4 differs from ONNX inputs width 3"])
        model.write_bytes(b"not a model")
        self.call("diff", model, model, code=2)


class UnwrapStateDictTests(unittest.TestCase):
    def test_rl_games_model_nested_stats_and_optimizer_ignored(self):
        actor_w, actor_b = object(), object()
        flat_mean, nested_mean, nested_var, top_count = (
            object(),
            object(),
            object(),
            object(),
        )
        val_mean, val_var, obs_mean, opt_exp_avg = (
            object(),
            object(),
            object(),
            object(),
        )
        raw = {
            "model": OrderedDict(
                [
                    ("a2c_network.actor_mlp.0.weight", actor_w),
                    ("a2c_network.actor_mlp.0.bias", actor_b),
                    # Nested dict appears BEFORE flat key; flat key must still win.
                    (
                        "running_mean_std",
                        {
                            "running_mean": nested_mean,
                            "running_var": nested_var,
                        },
                    ),
                    ("running_mean_std.running_mean", flat_mean),
                    ("meta_note", "ignored-string"),
                ]
            ),
            "running_mean_std": {
                "running_mean": object(),
                "running_var": object(),
                "count": top_count,
            },
            "value_mean_std": {
                "running_mean": val_mean,
                "running_var": val_var,
                "label": "critic",
            },
            "obs_rms": {
                "obs": {"running_mean": obs_mean},
            },
            "optimizer": {
                "state": {0: {"exp_avg": opt_exp_avg, "step": 100}},
                "param_groups": [{"lr": 3e-4}],
            },
            "epoch": 500,
            "frame": 1024000,
            "last_mean_rewards": 42.5,
            "env_state": {"curriculum": 2},
        }
        unwrapped = _unwrap_state_dict(raw)
        self.assertEqual(
            unwrapped,
            {
                "a2c_network.actor_mlp.0.weight": actor_w,
                "a2c_network.actor_mlp.0.bias": actor_b,
                "running_mean_std.running_mean": flat_mean,
                "running_mean_std.running_var": nested_var,
                "running_mean_std.count": top_count,
                "value_mean_std.running_mean": val_mean,
                "value_mean_std.running_var": val_var,
                "obs_rms.obs.running_mean": obs_mean,
            },
        )

    def test_standard_wrappers_and_flat_dicts(self):
        w, rms_mean, opt_buf = object(), object(), object()
        self.assertEqual(
            _unwrap_state_dict(
                {
                    "state_dict": {"net.weight": w},
                    "optimizer": {"state": {0: {"exp_avg": opt_buf}}},
                }
            ),
            {"net.weight": w},
        )
        self.assertEqual(
            _unwrap_state_dict(
                {
                    "model_state_dict": {"actor.weight": w},
                    "obs_rms": {"running_mean": rms_mean},
                    "optimizer_state_dict": {"state": {0: {"exp_avg": opt_buf}}},
                    "iter": 20,
                }
            ),
            {"actor.weight": w, "obs_rms.running_mean": rms_mean},
        )
        # Flat checkpoint with non-dict "model" metadata and nested stats.
        self.assertEqual(
            _unwrap_state_dict(
                {
                    "model": "ppo_mlp",
                    "fc.weight": w,
                    "running_mean_std": {"running_mean": rms_mean},
                    "optimizer": {"state": {0: {"exp_avg": opt_buf}}},
                    "epoch": 5,
                }
            ),
            {"fc.weight": w, "running_mean_std.running_mean": rms_mean},
        )
        # Optimizer-only checkpoint yields no model weights.
        self.assertEqual(
            _unwrap_state_dict(
                {"optimizer": {"state": {0: {"exp_avg": opt_buf}}}, "epoch": 1}
            ),
            {},
        )
        with self.assertRaisesRegex(ValueError, "Expected tensor state dictionary"):
            _unwrap_state_dict(["not", "a", "dict"])


def _write_fake_zip(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


class TorchScriptSafetyTests(unittest.TestCase):
    setUp, call = DiffCLI.setUp, DiffCLI.call

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
    def test_missing_jit_loader(self):
        from types import SimpleNamespace

        path = self.root / "policy.pt"
        _write_fake_zip(path, {"policy/constants.pkl": b""})
        with patch.dict("sys.modules", {"torch": SimpleNamespace(jit=SimpleNamespace())}):
            for load in (weights, torchscript_runner):
                with self.assertRaisesRegex(ValueError, r"policydiff\[torchscript\]"):
                    load(path, allow_torchscript=True)

    def test_is_torchscript_detection(self):
        with_code = self.root / "with_code.pt"
        _write_fake_zip(with_code, {"policy/code/__torch__/model.py": b"pass"})
        self.assertTrue(is_torchscript(with_code))

        root_code = self.root / "root_code.pt"
        _write_fake_zip(root_code, {"code/model.py": b"pass"})
        self.assertTrue(is_torchscript(root_code))

        with_constants = self.root / "with_constants.pt"
        _write_fake_zip(with_constants, {"policy/constants.pkl": b""})
        self.assertTrue(is_torchscript(with_constants))

        root_constants = self.root / "root_constants.pt"
        _write_fake_zip(root_constants, {"constants.pkl": b""})
        self.assertTrue(is_torchscript(root_constants))

        state_dict_zip = self.root / "state_dict.pt"
        _write_fake_zip(
            state_dict_zip,
            {"archive/data.pkl": b"", "archive/data/0": b"", "archive/version": b"3"},
        )
        self.assertFalse(is_torchscript(state_dict_zip))

        sb3_zip = self.root / "sb3.zip"
        _write_fake_zip(sb3_zip, {"policy.pth": b"", "data": b"{}"})
        self.assertFalse(is_torchscript(sb3_zip))

        plain = self.root / "plain.pt"
        plain.write_bytes(b"not a zip archive")
        self.assertFalse(is_torchscript(plain))
        self.assertFalse(is_torchscript(self.root))
        self.assertFalse(is_torchscript(self.root / "missing.pt"))

    def test_refuse_torchscript_without_opt_in(self):
        a = self.root / "a.pt"
        b = self.root / "b.pt"
        _write_fake_zip(a, {"policy/code/__torch__/m.py": b"", "policy/constants.pkl": b""})
        _write_fake_zip(b, {"policy/code/__torch__/m.py": b"", "policy/constants.pkl": b""})

        with self.assertRaisesRegex(ValueError, r"TorchScript.*--allow-torchscript"):
            weights(a)

        self.call("diff", a, b, "--weights", code=2)

        doc = self.call("doctor", a, code=1)
        self.assertTrue(
            any("TorchScript" in err and "--allow-torchscript" in err for err in doc["errors"])
        )

        with self.assertRaisesRegex(ValueError, r"TorchScript.*allow_torchscript=True"):
            TorchScriptRunner(a)
        with self.assertRaisesRegex(ValueError, r"TorchScript.*allow_torchscript=True"):
            torchscript_runner(a)


def _export_feedforward(path, scale=1.0, *, mode="script", nan=False, empty_buf=False, complex_buf=False):
    import torch
    import torch.nn as nn

    class FeedforwardPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 2)
            with torch.no_grad():
                self.fc.weight.copy_(
                    torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, -1.0]]) * scale
                )
                self.fc.bias.copy_(torch.tensor([0.5, -0.25]) * scale)
                if nan:
                    self.fc.bias[0] = float("nan")
            if empty_buf:
                self.register_buffer("empty_buf", torch.empty(0))
            if complex_buf:
                self.register_buffer("complex_buf", torch.tensor([1.0 + 2.0j]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    module = FeedforwardPolicy().eval()
    if mode == "trace":
        exported = torch.jit.trace(module, torch.zeros(1, 3))
    else:
        exported = torch.jit.script(module)
    exported.save(str(path))
    return module


def _export_recurrent(path, *, reset_name="reset"):
    import torch
    import torch.nn as nn

    if reset_name == "reset":
        class RecurrentPolicy(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.GRU(3, 4)
                self.head = nn.Linear(4, 2)
                self.register_buffer("hidden_state", torch.zeros(1, 1, 4))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out, h = self.rnn(x.unsqueeze(0), self.hidden_state)
                self.hidden_state = h.detach()
                return self.head(out.squeeze(0))

            @torch.jit.export
            def reset(self):
                self.hidden_state.zero_()

        module = RecurrentPolicy().eval()
    else:
        class LeggedGymRecurrentPolicy(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.GRU(3, 4)
                self.head = nn.Linear(4, 2)
                self.register_buffer("hidden_state", torch.zeros(1, 1, 4))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out, h = self.rnn(x.unsqueeze(0), self.hidden_state)
                self.hidden_state = h.detach()
                return self.head(out.squeeze(0))

            @torch.jit.export
            def reset_memory(self):
                self.hidden_state.zero_()

        module = LeggedGymRecurrentPolicy().eval()

    torch.jit.script(module).save(str(path))
    return module


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "weights extra",
)
class RlGamesCheckpointTests(unittest.TestCase):
    setUp, call = DiffCLI.setUp, DiffCLI.call

    def _save_rl_games(self, path, actor_weight, flat_rms_mean, val_rms_mean):
        import torch

        checkpoint = {
            "model": OrderedDict(
                [
                    ("a2c_network.actor_mlp.0.weight", torch.tensor(actor_weight)),
                    ("a2c_network.actor_mlp.0.bias", torch.tensor([0.5, -0.5])),
                    (
                        "running_mean_std",
                        {
                            "running_mean": torch.tensor([999.0, 999.0]),
                            "running_var": torch.tensor([1.0, 4.0]),
                        },
                    ),
                    ("running_mean_std.running_mean", torch.tensor(flat_rms_mean)),
                ]
            ),
            "running_mean_std": {
                "running_mean": torch.tensor([888.0, 888.0]),
                "count": torch.tensor(100, dtype=torch.int64),
            },
            "value_mean_std": {
                "running_mean": torch.tensor(val_rms_mean),
                "running_var": torch.tensor([2.0]),
                "count": torch.tensor(100, dtype=torch.int64),
            },
            "obs_rms": {
                "running_mean": torch.tensor([0.0, 1.0]),
            },
            "optimizer": {
                "state": {
                    0: {
                        "exp_avg": torch.ones(2, 2),
                        "exp_avg_sq": torch.ones(2, 2),
                        "step": torch.tensor(100.0),
                    }
                },
                "param_groups": [{"lr": 3e-4}],
            },
            "epoch": 500,
            "frame": 1024000,
            "last_mean_rewards": 123.4,
            "env_state": None,
        }
        torch.save(checkpoint, path)

    def test_rl_games_weights_and_diff_cli(self):
        import numpy as np

        a, b = self.root / "rl_a.pth", self.root / "rl_b.pth"
        self._save_rl_games(a, [[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0], [0.25])
        self._save_rl_games(b, [[0.0, 1.0], [0.0, 1.0]], [1.0, 5.0], [0.25])

        loaded_a = weights(a)
        self.assertEqual(
            set(loaded_a.keys()),
            {
                "a2c_network.actor_mlp.0.weight",
                "a2c_network.actor_mlp.0.bias",
                "running_mean_std.running_mean",
                "running_mean_std.running_var",
                "running_mean_std.count",
                "value_mean_std.running_mean",
                "value_mean_std.running_var",
                "value_mean_std.count",
                "obs_rms.running_mean",
            },
        )
        # Flat key in "model" must not be clobbered by nested or top-level duplicates.
        np.testing.assert_allclose(
            loaded_a["running_mean_std.running_mean"], [1.0, 2.0]
        )
        np.testing.assert_allclose(
            loaded_a["running_mean_std.running_var"], [1.0, 4.0]
        )
        np.testing.assert_allclose(loaded_a["running_mean_std.count"], 100.0)

        diff = self.call("diff", a, b, "--weights")
        by_layer = {row["layer"]: row for row in diff["weights"]}
        self.assertEqual(set(by_layer.keys()), set(loaded_a.keys()))
        self.assertEqual(by_layer["a2c_network.actor_mlp.0.weight"]["status"], "changed")
        self.assertAlmostEqual(
            by_layer["a2c_network.actor_mlp.0.weight"]["l2"], math.sqrt(2)
        )
        self.assertEqual(by_layer["a2c_network.actor_mlp.0.bias"]["status"], "equal")
        self.assertEqual(by_layer["running_mean_std.running_mean"]["status"], "changed")
        self.assertAlmostEqual(by_layer["running_mean_std.running_mean"]["l2"], 3.0)
        self.assertEqual(by_layer["value_mean_std.running_mean"]["status"], "equal")

        # Doctor also validates rl_games checkpoints cleanly.
        self.call("doctor", a, code=0)

        # Raw pickle files are still refused.
        pkl = self.root / "bad.pkl"
        pkl.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00}.")
        with self.assertRaisesRegex(ValueError, "pickle"):
            weights(pkl)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "weights extra",
)
class TorchScriptTests(unittest.TestCase):
    setUp, call = DiffCLI.setUp, DiffCLI.call

    def test_weights_and_cli_diff(self):
        import numpy as np
        import torch

        a = self.root / "a.pt"
        b = self.root / "b.pt"
        traced = self.root / "traced.pt"
        sd = self.root / "sd.pt"

        mod_a = _export_feedforward(a, scale=1.0, mode="script")
        _export_feedforward(b, scale=2.0, mode="script")
        _export_feedforward(traced, scale=1.0, mode="trace")
        torch.save(mod_a.state_dict(), sd)

        self.assertTrue(is_torchscript(a))
        self.assertTrue(is_torchscript(traced))
        self.assertFalse(is_torchscript(sd))

        # Refused without opt-in
        with self.assertRaisesRegex(ValueError, "TorchScript"):
            weights(a)
        self.call("diff", a, b, "--weights", code=2)
        self.call("doctor", a, code=1)

        # Extracted as float64 numpy arrays with opt-in
        tensors_a = weights(a, allow_torchscript=True)
        self.assertEqual(set(tensors_a), {"fc.weight", "fc.bias"})
        for arr in tensors_a.values():
            self.assertEqual(arr.dtype, np.float64)

        tensors_traced = weights(traced, allow_torchscript=True)
        self.assertEqual(set(tensors_traced), {"fc.weight", "fc.bias"})
        np.testing.assert_allclose(tensors_traced["fc.weight"], tensors_a["fc.weight"])

        # CLI diff --weights --allow-torchscript
        diff_ab = self.call("diff", a, b, "--weights", "--allow-torchscript")
        rows = {r["layer"]: r for r in diff_ab["weights"]}
        self.assertEqual(set(rows), {"fc.weight", "fc.bias"})
        self.assertEqual(rows["fc.weight"]["status"], "changed")
        self.assertAlmostEqual(rows["fc.weight"]["cosine"], 1.0)
        self.assertAlmostEqual(rows["fc.weight"]["relative"], 1.0)

        # Identical TorchScript vs state_dict checkpoint
        diff_sd = self.call("diff", a, sd, "--weights", "--allow-torchscript")
        self.assertTrue(all(r["status"] == "equal" for r in diff_sd["weights"]))

        # Doctor passes with --allow-torchscript
        doc = self.call("doctor", a, "--allow-torchscript")
        self.assertEqual(doc["errors"], [])
        self.assertTrue(any("2 finite tensors" in c for c in doc["checks"]))

    def test_weights_validation_checks(self):
        import torch
        import torch.nn as nn

        nan_pt = self.root / "nan.pt"
        _export_feedforward(nan_pt, nan=True)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            weights(nan_pt, allow_torchscript=True)
        self.call("doctor", nan_pt, "--allow-torchscript", code=1)

        empty_buf_pt = self.root / "empty_buf.pt"
        _export_feedforward(empty_buf_pt, empty_buf=True)
        with self.assertRaisesRegex(ValueError, "Empty"):
            weights(empty_buf_pt, allow_torchscript=True)

        complex_pt = self.root / "complex.pt"
        _export_feedforward(complex_pt, complex_buf=True)
        tensors = weights(complex_pt, allow_torchscript=True)
        self.assertNotIn("complex_buf", tensors)
        self.assertEqual(set(tensors), {"fc.weight", "fc.bias"})

        class NoTensors(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1.0

        empty_mod_pt = self.root / "empty_mod.pt"
        torch.jit.script(NoTensors()).save(str(empty_mod_pt))
        with self.assertRaisesRegex(ValueError, "No tensors found"):
            weights(empty_mod_pt, allow_torchscript=True)

    def test_feedforward_runner_and_record_gym(self):
        import numpy as np
        import torch

        script_pt = self.root / "ff_script.pt"
        trace_pt = self.root / "ff_trace.pt"
        ref = _export_feedforward(script_pt, scale=1.0, mode="script")
        _export_feedforward(trace_pt, scale=1.0, mode="trace")

        for path in (script_pt, trace_pt):
            runner = torchscript_runner(path, allow_torchscript=True)
            self.assertIsInstance(runner, TorchScriptRunner)
            runner.reset()  # Safe no-op on feedforward modules

            obs_1d = np.array([1.0, 0.5, -0.5], dtype=np.float64)
            expected = ref(torch.tensor([[1.0, 0.5, -0.5]])).detach().squeeze(0).numpy()
            np.testing.assert_allclose(runner.predict(obs_1d), expected, rtol=1e-6)
            np.testing.assert_allclose(runner(obs_1d), expected, rtol=1e-6)

            obs_2d = np.array([[1.0, 0.5, -0.5], [0.0, 1.0, 2.0]], dtype=np.float64)
            expected_2d = ref(torch.tensor(obs_2d, dtype=torch.float32)).detach().numpy()
            np.testing.assert_allclose(runner.predict(obs_2d), expected_2d, rtol=1e-6)

        class FakeEnv:
            def __init__(self):
                self.step_idx = 0

            def reset(self, seed):
                self.step_idx = 0
                return np.array([float(seed), 0.5, -0.5], dtype=np.float64), {}

            def step(self, action):
                self.step_idx += 1
                obs = np.array([action[0], action[1], float(self.step_idx)], dtype=np.float64)
                return obs, 1.0, self.step_idx == 3, False, {}

        runner = torchscript_runner(script_pt, allow_torchscript=True)
        run = record_gym(FakeEnv(), runner, "ts-ff", seed=2, steps=10)
        self.assertEqual(len(run.frames), 3)
        self.assertEqual(
            run.schema,
            [["Observation 0", "Observation 1", "Observation 2"], ["Action 0", "Action 1"]],
        )
        expected_first = runner.predict([2.0, 0.5, -0.5])
        np.testing.assert_allclose(run.frames[0][4:6], expected_first, rtol=1e-6)

    def test_recurrent_runner_and_record_gym(self):
        import numpy as np
        import torch

        torch.manual_seed(0)
        for reset_name in ("reset", "reset_memory"):
            rec_pt = self.root / f"rec_{reset_name}.pt"
            _export_recurrent(rec_pt, reset_name=reset_name)

            runner = torchscript_runner(rec_pt, allow_torchscript=True)
            obs = np.array([0.5, -0.25, 1.0], dtype=np.float64)
            y1 = runner(obs)
            y2 = runner(obs)
            self.assertFalse(np.allclose(y1, y2))

            runner.reset()
            y3 = runner(obs)
            np.testing.assert_allclose(y3, y1, rtol=1e-6)

            class FakeRecurrentEnv:
                def __init__(self):
                    self.t = 0

                def reset(self, seed):
                    self.t = 0
                    return np.array([0.1 * seed, 0.2, -0.3], dtype=np.float64), {}

                def step(self, action):
                    self.t += 1
                    nxt = np.array([float(action[0]), float(action[1]), 0.1 * self.t])
                    return nxt, 0.5, self.t == 4, False, {}

            runner.reset()
            run_a = record_gym(FakeRecurrentEnv(), runner, "rec-a", seed=5, steps=10)
            runner.reset()
            run_b = record_gym(FakeRecurrentEnv(), runner, "rec-b", seed=5, steps=10)
            self.assertEqual(len(run_a.frames), 4)
            self.assertEqual(run_a.frames, run_b.frames)

    def test_runner_rejects_non_torchscript_archive(self):
        import torch

        sd_pt = self.root / "plain_sd.pt"
        torch.save({"w": torch.ones(2, 2)}, sd_pt)
        with self.assertRaisesRegex(ValueError, "Cannot load TorchScript"):
            torchscript_runner(sd_pt, allow_torchscript=True)


class OnnxRunnerInstallHint(unittest.TestCase):
    def test_reexports_and_missing_onnxruntime_hint(self):
        self.assertIs(OnnxRunner, AdapterOnnxRunner)
        self.assertIs(onnx_runner, adapter_onnx_runner)
        self.assertIs(onnx_same_input, adapter_onnx_same_input)
        with patch.dict(sys.modules, {"onnxruntime": None}):
            for call in (
                lambda: OnnxRunner("policy.onnx"),
                lambda: onnx_runner("policy.onnx"),
                lambda: onnx_same_input("policy.onnx", [[1.0, 2.0, 3.0]]),
            ):
                with self.assertRaises(ImportError) as ctx:
                    call()
                message = str(ctx.exception)
                self.assertIn("onnxruntime", message)
                self.assertIn("pip install 'policydiff[onnx]'", message)


@unittest.skipUnless(
    importlib.util.find_spec("onnx")
    and importlib.util.find_spec("onnxruntime")
    and importlib.util.find_spec("numpy"),
    "onnx extra",
)
class OnnxRuntimeRunner(unittest.TestCase):
    setUp, call = DiffCLI.setUp, DiffCLI.call

    def test_deterministic_cpu_mlp(self):
        import numpy as np
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper, save_model

        w1 = np.array(
            [[1.0, -0.5, 0.25, 0.0], [0.5, 1.0, -0.75, 0.5], [-0.25, 0.5, 1.0, -0.5]],
            dtype=np.float32,
        )
        b1 = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32)
        w2 = np.array(
            [[0.5, -0.25], [1.0, 0.5], [-0.5, 1.0], [0.25, -0.75]],
            dtype=np.float32,
        )
        path = self.root / "mlp.onnx"
        graph = helper.make_graph(
            [
                helper.make_node("MatMul", ["obs", "w1"], ["h0"]),
                helper.make_node("Add", ["h0", "b1"], ["h1"]),
                helper.make_node("Relu", ["h1"], ["h2"]),
                helper.make_node("MatMul", ["h2", "w2"], ["actions"]),
            ],
            "mlp_policy",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 3])],
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 2])],
            [
                numpy_helper.from_array(w1, "w1"),
                numpy_helper.from_array(b1, "b1"),
                numpy_helper.from_array(w2, "w2"),
            ],
        )
        save_model(
            helper.make_model(
                graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
            ),
            str(path),
        )

        runner_a = OnnxRunner(path)
        runner_b = onnx_runner(path)
        self.assertEqual(runner_a.session.get_providers(), ["CPUExecutionProvider"])
        opts = runner_a.session.get_session_options()
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)
        self.assertEqual(opts.execution_mode, ort.ExecutionMode.ORT_SEQUENTIAL)
        self.assertEqual(runner_a.input_name, "obs")
        self.assertEqual(runner_a.output_name, "actions")

        obs = np.array([0.4, -1.2, 0.8], dtype=np.float64)
        runner_a.reset(seed=7)
        out_predict = runner_a.predict(obs)
        out_call = runner_a(obs)
        out_other = runner_b(obs)

        expected = np.maximum(obs.astype(np.float32) @ w1 + b1, 0.0) @ w2
        self.assertEqual(out_predict.shape, (2,))
        self.assertEqual(out_predict.dtype, np.float32)
        self.assertTrue(np.array_equal(out_predict, out_call))
        self.assertTrue(np.array_equal(out_predict, out_other))
        self.assertTrue(np.allclose(out_predict, expected, atol=1e-6))

    def test_multi_io_selection_and_ambiguity(self):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper, save_model

        # Single-input, multi-output policy (e.g., actor + value head)
        w_a = numpy_helper.from_array(np.eye(3, 2, dtype=np.float32), "w_a")
        w_b = numpy_helper.from_array((np.eye(3, 2) * 3.0).astype(np.float32), "w_b")
        multi_out = self.root / "multi_out.onnx"
        save_model(
            helper.make_model(
                helper.make_graph(
                    [
                        helper.make_node("MatMul", ["obs", "w_a"], ["act_a"]),
                        helper.make_node("MatMul", ["obs", "w_b"], ["act_b"]),
                    ],
                    "multi_out_policy",
                    [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 3])],
                    [
                        helper.make_tensor_value_info("act_a", TensorProto.FLOAT, ["batch", 2]),
                        helper.make_tensor_value_info("act_b", TensorProto.FLOAT, ["batch", 2]),
                    ],
                    [w_a, w_b],
                ),
                ir_version=9,
                opset_imports=[helper.make_opsetid("", 17)],
            ),
            str(multi_out),
        )
        with self.assertRaises(ValueError) as ctx_out:
            OnnxRunner(multi_out)
        self.assertIn("output_name", str(ctx_out.exception))
        self.assertIn("act_b", str(ctx_out.exception))
        with self.assertRaises(ValueError):
            OnnxRunner(multi_out, output_name="missing")
        runner_out = OnnxRunner(multi_out, input_name="obs", output_name="act_b")
        out = runner_out([1.0, 2.0, 3.0])
        self.assertEqual(out.shape, (2,))
        self.assertTrue(np.allclose(out, [3.0, 6.0]))

        # Multi-input, multi-output policy
        multi_io = self.root / "multi_io.onnx"
        save_model(
            helper.make_model(
                helper.make_graph(
                    [
                        helper.make_node("MatMul", ["obs_a", "w_a"], ["act_a"]),
                        helper.make_node("MatMul", ["obs_b", "w_b"], ["act_b"]),
                    ],
                    "multi_io_policy",
                    [
                        helper.make_tensor_value_info("obs_a", TensorProto.FLOAT, ["batch", 3]),
                        helper.make_tensor_value_info("obs_b", TensorProto.FLOAT, ["batch", 3]),
                    ],
                    [
                        helper.make_tensor_value_info("act_a", TensorProto.FLOAT, ["batch", 2]),
                        helper.make_tensor_value_info("act_b", TensorProto.FLOAT, ["batch", 2]),
                    ],
                    [w_a, w_b],
                ),
                ir_version=9,
                opset_imports=[helper.make_opsetid("", 17)],
            ),
            str(multi_io),
        )
        with self.assertRaises(ValueError) as ctx_in:
            OnnxRunner(multi_io, output_name="act_a")
        self.assertIn("input_name", str(ctx_in.exception))
        self.assertIn("obs_a", str(ctx_in.exception))
        with self.assertRaises(ValueError):
            OnnxRunner(multi_io, input_name="missing", output_name="act_a")
        with self.assertRaises(ValueError) as ctx_extra:
            OnnxRunner(multi_io, input_name="obs_b", output_name="act_b")
        self.assertIn("extra_inputs", str(ctx_extra.exception))
        runner_io = OnnxRunner(
            multi_io,
            input_name="obs_b",
            output_name="act_b",
            extra_inputs={"obs_a": [0.0, 0.0, 0.0]},
        )
        self.assertTrue(np.allclose(runner_io([1.0, 2.0, 3.0]), [3.0, 6.0]))

    def test_batched_scalar_action_with_fixed_bias(self):
        import numpy as np
        from onnx import TensorProto, helper, save_model

        path = self.root / "scalar.onnx"
        def tensor(name, shape):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

        graph = helper.make_graph(
            [helper.make_node("Add", ["obs", "bias"], ["shifted"]),
             helper.make_node("ReduceMean", ["shifted"], ["action"], axes=[1], keepdims=0)],
            "scalar_policy",
            [tensor("obs", ["batch", 2]), tensor("bias", [1, 2])],
            [tensor("action", ["batch"])],
        )
        save_model(helper.make_model(graph, ir_version=9,
                                     opset_imports=[helper.make_opsetid("", 17)]), str(path))
        runner = OnnxRunner(path, input_name="obs", extra_inputs={"bias": [1., 1.]})
        np.testing.assert_array_equal(runner([[1., 3.], [3., 5.]]), [[3.], [5.]])
        np.testing.assert_array_equal(runner([1., 3.]), [3.])

    def test_shapes_and_dtypes(self):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper, save_model

        # 1. Dynamic batch ["batch", 3] -> ["batch", 2] (float32)
        dyn = self.root / "dyn.onnx"
        tiny_onnx(dyn, scale=2.0)
        r_dyn = OnnxRunner(dyn)
        self.assertTrue(np.allclose(r_dyn([1.0, -2.0, 0.5]), [2.0, -4.0]))
        batch = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]], dtype=np.float64)
        out_batch = r_dyn(batch)
        self.assertEqual(out_batch.shape, (2, 2))
        self.assertTrue(np.allclose(out_batch, [[2.0, 4.0], [-2.0, 1.0]]))
        with self.assertRaises(ValueError):
            r_dyn([1.0, 2.0, 3.0, 4.0])
        with self.assertRaises(ValueError):
            r_dyn(np.zeros((1, 1, 3), dtype=np.float32))

        # 2. Fixed batch [1, 3] -> [1, 2]
        fixed = self.root / "fixed.onnx"
        w = numpy_helper.from_array(np.eye(3, 2, dtype=np.float32), "w")
        save_model(
            helper.make_model(
                helper.make_graph(
                    [helper.make_node("MatMul", ["obs", "w"], ["actions"])],
                    "fixed_policy",
                    [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 3])],
                    [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2])],
                    [w],
                ),
                ir_version=9,
                opset_imports=[helper.make_opsetid("", 17)],
            ),
            str(fixed),
        )
        r_fixed = OnnxRunner(fixed)
        self.assertEqual(r_fixed([1.0, 2.0, 3.0]).shape, (2,))
        self.assertEqual(r_fixed([[1.0, 2.0, 3.0]]).shape, (1, 2))
        with self.assertRaises(ValueError):
            r_fixed(np.zeros((2, 3), dtype=np.float32))

        # 3. Unbatched 1D [3] -> [2] with DOUBLE (float64) dtype
        unbatched = self.root / "unbatched_f64.onnx"
        w64 = numpy_helper.from_array((np.eye(3, 2) * 0.5).astype(np.float64), "w")
        save_model(
            helper.make_model(
                helper.make_graph(
                    [helper.make_node("MatMul", ["obs", "w"], ["actions"])],
                    "unbatched_policy",
                    [helper.make_tensor_value_info("obs", TensorProto.DOUBLE, [3])],
                    [helper.make_tensor_value_info("actions", TensorProto.DOUBLE, [2])],
                    [w64],
                ),
                ir_version=9,
                opset_imports=[helper.make_opsetid("", 17)],
            ),
            str(unbatched),
        )
        r_unbatched = OnnxRunner(unbatched)
        out_1d = r_unbatched(np.array([2.0, 4.0, 6.0], dtype=np.float32))
        self.assertEqual(out_1d.shape, (2,))
        self.assertEqual(out_1d.dtype, np.float64)
        self.assertTrue(np.allclose(out_1d, [1.0, 2.0]))
        out_2d = r_unbatched(np.array([[2.0, 4.0, 6.0], [4.0, 8.0, 0.0]], dtype=np.float32))
        self.assertEqual(out_2d.shape, (2, 2))
        self.assertTrue(np.allclose(out_2d, [[1.0, 2.0], [2.0, 4.0]]))
        with self.assertRaises(ValueError):
            r_unbatched([1.0, 2.0])

    def test_record_gym_and_same_input(self):
        import numpy as np

        class FakeEnv:
            def reset(self, seed=None):
                self.t = 0
                base = float(seed or 0) * 0.1
                self.obs = np.array([base + 1.0, base - 0.5, 0.25], dtype=np.float64)
                return self.obs.copy(), {}

            def step(self, action):
                action = np.asarray(action)
                if action.shape != (2,):
                    raise AssertionError(f"Expected 1D action (2,), got {action.shape}")
                self.t += 1
                self.obs = np.array(
                    [self.obs[0] + 0.1 * action[0], self.obs[1] + 0.1 * action[1], self.t * 0.1],
                    dtype=np.float64,
                )
                reward = float(-np.sum(np.abs(action)))
                return self.obs.copy(), reward, self.t >= 6, False, {}

        a_path, b_path = self.root / "a.onnx", self.root / "b.onnx"
        tiny_onnx(a_path, scale=1.0)
        tiny_onnx(b_path, scale=2.0)

        env = FakeEnv()
        runner_a = onnx_runner(a_path)
        runner_b = onnx_runner(b_path)
        run_a = record_gym(env, runner_a, "Policy A", seed=42, steps=10)
        run_b = record_gym(env, runner_b, "Policy B", seed=42, steps=10)
        self.assertEqual(len(run_a.frames), 6)
        self.assertEqual(len(run_b.frames), 6)
        self.assertEqual(
            run_a.schema,
            [["Observation 0", "Observation 1", "Observation 2"], ["Action 0", "Action 1"]],
        )

        pair = self.root / "onnx_pair.json"
        save(pair, run_a, run_b, dt=0.02, seed=42, task="Synthetic")
        diff_result = self.call("diff", pair, "--actions", "--observations")
        self.assertEqual(diff_result["summary"]["total"], 1)
        self.assertGreater(diff_result["episodes"][0]["actions"][0]["peak"], 0)

        # Same-input evaluation on recorded Run and on raw observation array.
        preds_a_from_run = onnx_same_input(a_path, run_a)
        preds_b_from_run = onnx_same_input(b_path, run_a)
        obs_array = np.array([f[1:4] for f in run_a.frames], dtype=np.float64)
        preds_b_from_arr = onnx_same_input(runner_b, obs_array)

        self.assertEqual(preds_a_from_run.shape, (6, 2))
        self.assertEqual(preds_b_from_run.shape, (6, 2))
        recorded_actions_a = np.array([f[4:6] for f in run_a.frames], dtype=np.float32)
        self.assertTrue(np.allclose(preds_a_from_run, recorded_actions_a))
        self.assertTrue(np.allclose(preds_b_from_run, 2.0 * preds_a_from_run))
        self.assertTrue(np.array_equal(preds_b_from_run, preds_b_from_arr))

        # Edge cases for onnx_same_input
        with self.assertRaises(ValueError):
            onnx_same_input(a_path, [])
        with self.assertRaises(ValueError):
            onnx_same_input(a_path, np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            onnx_same_input(runner_a, obs_array, input_name="other")
        with self.assertRaises(ValueError):
            onnx_same_input(a_path, Run("empty"))
