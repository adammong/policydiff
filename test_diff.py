from collections import OrderedDict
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
from policydiff.artifacts import _unwrap_state_dict, config_diff, weights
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
