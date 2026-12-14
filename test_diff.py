import contextlib
import importlib.util
import io
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from policydiff import Run, save, save_run
from policydiff.artifacts import config_diff
from policydiff.cli import main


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
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["policydiff", *map(str, args), "--json"]),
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

    def test_doctor(self):
        self.call("doctor", self.left)
        dep = self.root / "deployment.json"
        dep.write_text('{"control_hz": 50, "joint_names":["shoulder"]}')
        urdf = self.root / "arm.urdf"
        urdf.write_text('<robot><joint type="revolute" name="elbow"/></robot>')
        errors = self.call(
            "doctor", self.left, "--deployment", dep, "--robot", urdf, code=1
        )["errors"]
        self.assertTrue(any("control_hz" in e for e in errors))
        self.assertTrue(any("URDF" in e for e in errors))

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

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "analysis extra")
    def test_frequency(self):
        row = self.call("diff", self.trace, "--frequency")["episodes"][0]["actions"][0]
        self.assertEqual(row["a_hz"], 10)
        self.assertIsNone(row["b_hz"])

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
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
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
