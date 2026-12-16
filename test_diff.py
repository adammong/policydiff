import contextlib
import importlib.util
import io
import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from policydiff import OnnxRunner, Run, onnx_runner, onnx_same_input, record_gym, save, save_run
from policydiff.adapters import (
    OnnxRunner as AdapterOnnxRunner,
    onnx_runner as adapter_onnx_runner,
    onnx_same_input as adapter_onnx_same_input,
)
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
