from collections import OrderedDict
import contextlib
import importlib.util
import io
import json
import math
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from policydiff import Run, record_gym, save, save_run
from policydiff.adapters import TorchScriptRunner, torchscript_runner
from policydiff.artifacts import _unwrap_state_dict, config_diff, is_torchscript, weights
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
