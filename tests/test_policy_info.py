"""Reading a model's size and structure without loading its weights or running its code."""

import contextlib
import copyreg
import importlib.util
import io
import json
import math
import pickle
import struct
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from policydiff import cli
from policydiff.artifacts import check
from policydiff.importer import import_recordings
from policydiff import policy_info
from policydiff.adapters import NativeAdapter, resample
from policydiff.policy_info import align, as_text, attach, compare, describe, policy_problem, with_info

ROOT = Path(__file__).resolve().parents[1]


def has(*names):
    return all(importlib.util.find_spec(n) for n in names)


def safetensors(path, tensors):
    """Write the index and leave room for the weights, without writing them."""
    width = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    index, at = {}, 0
    for name, (dtype, shape) in tensors.items():
        real = isinstance(shape, list) and len(shape) < 9 and all(type(n) is int and n >= 0 for n in shape)
        end = at + (math.prod(shape) * width[dtype] if real else 0)
        index[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, end]}
        at = end
    head = json.dumps(index).encode()
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(head)) + head)
        fh.truncate(8 + len(head) + at)
    return path


def mlp(prefix, *sizes, dtype="F32"):
    out = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        out[f"{prefix}.{2 * i}.weight"] = (dtype, [b, a])
        out[f"{prefix}.{2 * i}.bias"] = (dtype, [b])
    return out


def linear(a, b):
    return {"op": "Linear", "in": a, "out": b, "parameters": a * b + b}


def model(parts, **extra):
    return {"file": "m", "format": "test", "facts": {}, "parts": parts, **extra}


def ops(policy):
    return {p["id"]: [x["op"] for x in p["layers"]] for p in policy["parts"]}


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()


class Files(Temp):
    def test_a_huge_file_is_read_from_its_index(self):
        path = safetensors(self.dir / "big.safetensors", {"actor.0.weight": ("BF16", [60000, 50000])})
        got = describe(path)
        self.assertEqual(got["facts"]["parameters"], {"value": 3_000_000_000, "from": "file"})
        self.assertEqual(got["facts"]["precision"]["value"], {"bfloat16": 3_000_000_000})
        self.assertEqual(got["facts"]["file_size"]["value"], path.stat().st_size)
        self.assertGreater(path.stat().st_size, 6_000_000_000)

    def test_repeated_blocks_are_stored_once_and_counted(self):
        tensors = {"embed.weight": ("F32", [10, 4])}
        for i in range(12):  # the index sorts names, so 10 comes before 2
            tensors |= {f"body.layers.{i}.a.weight": ("F32", [4, 4]), f"body.layers.{i}.norm.weight": ("F32", [4])}
        got = describe(safetensors(self.dir / "m.safetensors", dict(sorted(tensors.items()))))
        body = next(p for p in got["parts"] if p["id"] == "body")["layers"]
        self.assertEqual([(x["op"], x["count"], x["parameters"], len(x["layers"])) for x in body], [("Block", 12, 240, 2)])
        self.assertEqual(got["facts"]["parameters"]["value"], 280)
        self.assertNotIn("inputs", got["parts"][0])  # names alone don't say how parts connect

    def test_a_block_split_between_shards_stays_whole(self):
        names = [f"net.layers.{i}.{n}.weight" for i in range(4) for n in ("a", "b")]
        for shard, part in (("model-1", names[:3]), ("model-2", names[3:])):
            safetensors(self.dir / f"{shard}.safetensors", {n: ("F32", [4, 4]) for n in part})
        layers = [x for p in describe(self.dir)["parts"] for x in p["layers"]]
        self.assertEqual([(x["op"], x["count"]) for x in layers], [("Block", 4)])

    def test_a_projection_named_embed_is_a_linear_layer(self):
        got = describe(safetensors(self.dir / "m.safetensors", {
            "predictor_embed.weight": ("F32", [384, 1024]), "predictor_embed.bias": ("F32", [384]), "token_embed.weight": ("F32", [50, 8])}))
        self.assertEqual(sorted(x["op"] for p in got["parts"] for x in p["layers"]), ["Embedding", "Linear"])

    def test_a_folder_of_shards_is_one_model(self):
        safetensors(self.dir / "model-1.safetensors", mlp("actor", 3, 4))
        safetensors(self.dir / "model-2.safetensors", mlp("critic", 3, 1))
        self.assertEqual(describe(self.dir)["facts"]["parameters"]["value"], 16 + 4)

    def test_damaged_and_hostile_files_get_a_plain_error(self):
        bad = {
            "empty.safetensors": b"", "short.safetensors": struct.pack("<Q", 50), "huge.safetensors": struct.pack("<Q", 2**63) + b"{}",
            "list.safetensors": struct.pack("<Q", 2) + b"[]", "text.pt": b"hello", "empty.pt": b"",
            "shape.safetensors": struct.pack("<Q", 65) + b'{"a": {"dtype": "F32", "shape": [-5, 2], "data_offsets": [0, 0]}}',
            "deep.pt": b"\x80\x04" + b"]" * 5000,
        }
        for name, data in bad.items():
            (self.dir / name).write_bytes(data)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "Can't read the model " + name):
                describe(self.dir / name)
        with self.assertRaisesRegex(ValueError, "No such model file"):
            describe(self.dir / "nope.pt")

    def test_nothing_in_a_pickle_is_run(self):
        flag = self.dir / "ran"

        class Trap:
            def __reduce__(self):
                return exec, (f"open({str(flag)!r}, 'w')",)

        class Import:
            def __reduce__(self):
                return __import__, ("antigravity",)

        payload = {"model_state_dict": {"x": Trap()}, "y": Import(), "iter": 5}
        for protocol in (2, 4):
            path = self.dir / f"p{protocol}.pt"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("archive/data.pkl", pickle.dumps(payload, protocol=protocol))
            with self.assertRaisesRegex(ValueError, "Can't read the model"):  # it holds no weights
                describe(path)
        self.assertFalse(flag.exists())
        self.assertNotIn("antigravity", sys.modules)


    def zipped(self, raw, code=""):
        path = self.dir / "x.pt"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("a/data.pkl", raw)
            if code:
                z.writestr("a/code/__torch__.py", code)
        return path

    def test_pickle_extensions_and_state_cannot_reach_real_code(self):
        called = []
        with mock.patch.dict(copyreg._extension_cache, {250: lambda *a: called.append(a)}):
            with self.assertRaisesRegex(ValueError, "pickle extensions"):
                describe(self.zipped(b"\x80\x02\x82\xfa(K\x01tR."))
        self.assertEqual(called, [])
        for name in (b"_rebuild_tensor", b"_rebuild_parameter"):
            state = b"(N}X\x0c\x00\x00\x00__defaults__K\x05\x85stb."
            with self.assertRaises(ValueError):
                describe(self.zipped(b"\x80\x02ctorch._utils\n" + name + b"\n" + state))
        self.assertEqual(policy_info._tensor_ref.__defaults__, (0, ()))
        self.assertIsNone(policy_info._parameter.__defaults__[0])

    def test_small_files_that_expand_are_refused_quickly(self):
        grow_dict = b"\x80\x02}" + b"q\x010}(U\x01ah\x01U\x01bh\x01u" * 40 + b"."
        grow_key = b"\x80\x02}K\x01" + b"2\x86" * 40 + b"K\x01s."
        module = b"c__torch__\nM\n)\x81"
        grow_module = b"\x80\x02" + module + (b"q\x010" + module + b"}(U\x01ah\x01U\x01bh\x01ub") * 40 + b"."
        code = "class M(Module):\n  def forward(self: M, x: Tensor) -> Tensor:\n    y = " + "a" * 150_000 + "\n    return y\n"
        start = time.perf_counter()
        for raw, text in ((grow_dict, ""), (grow_key, ""), (grow_module, code)):
            with self.assertRaisesRegex(ValueError, "Can't read the model"):
                describe(self.zipped(raw, text))
        policy_info._script_flow(code, {"k"}, [policy_info.Part("k")])
        with self.assertRaisesRegex(ValueError, "too large"), mock.patch.object(policy_info, "MAX_INDEX", 1000):
            policy_info._Budget(io.BytesIO(bytes(2000)), 1000).read()
        self.assertLess(time.perf_counter() - start, 10)

    def test_made_up_shapes_and_names(self):
        for shape in ([10**9] * 600, [True, True], [2, "3"], [1] * 40, 7):
            with self.subTest(shape), self.assertRaisesRegex(ValueError, "bad shape"):
                describe(safetensors(self.dir / "s.safetensors", {"a.weight": ("F32", shape)}))
        self.assertEqual(describe(safetensors(self.dir / "s.safetensors", {"a.\u00b2.weight": ("F32", [2, 2])}))["facts"]["parameters"]["value"], 4)

    def test_normalizer_statistics_are_not_parameters(self):
        got = describe(safetensors(self.dir / "m.safetensors", {
            **mlp("actor", 3, 2), "actor_obs_normalization._mean": ("F32", [1, 3]), "actor_obs_normalization.count": ("F32", []),
            "normalize_inputs.buffer_observation_state.std": ("F32", [3]), "layer_normalization.weight": ("F32", [3]), "std": ("F32", [2])}))
        self.assertEqual(got["facts"]["parameters"]["value"], 8 + 3 + 2)


@unittest.skipUnless(has("torch"), "torch")
class Torch(Temp):
    def test_checkpoint_with_training_step_and_shared_weights(self):
        import torch

        w = torch.zeros(4, 3)
        state = {"actor.0.weight": w, "actor.0.bias": torch.zeros(4), "actor.2.weight": torch.zeros(2, 4, dtype=torch.float16),
                 "tied.weight": w, "obs_normalizer._mean": torch.zeros(1, 3)}
        for legacy in (False, True):
            path = self.dir / f"{legacy}.pt"
            torch.save({"model_state_dict": state, "optimizer_state_dict": {"m": torch.zeros(99)}, "iter": 1500},
                       path, _use_new_zipfile_serialization=not legacy)
            with self.subTest(legacy=legacy):
                got = describe(path)
                self.assertEqual(got["facts"]["precision"]["value"], {"float32": 16, "float16": 8})
                self.assertEqual(got["facts"]["training_steps"], {"value": 1500, "unit": "iterations", "from": "file"})
                self.assertEqual([p["id"] for p in got["parts"]], ["actor", "tied"])  # shown, but counted once

    def test_training_leftovers_are_not_part_of_the_model(self):
        import torch

        encoder, critic = torch.nn.Linear(4, 3), torch.nn.Linear(3, 1)
        adam = torch.optim.Adam(encoder.parameters())
        encoder(torch.ones(1, 4)).sum().backward()
        adam.step()
        torch.save({"encoder": encoder.state_dict(), "target_encoder": encoder.state_dict(), "critic": critic.state_dict(),
                    "critic_target": critic.state_dict(), "target_head": {"weight": torch.zeros(5, 5)}, "opt": adam.state_dict(), "epoch": 7},
                   self.dir / "jepa.pt")
        got = describe(self.dir / "jepa.pt")
        self.assertEqual([p["id"] for p in got["parts"]], ["critic", "encoder", "target_head"])  # nothing in the file matches target_head
        self.assertEqual(got["facts"]["parameters"]["value"], 15 + 4 + 25)
        self.assertEqual(got["facts"]["training_steps"]["unit"], "epochs")

    def test_copies_with_their_own_weights_are_counted_apart(self):
        import torch

        torch.save({"_Qs": {"0.weight": torch.zeros(5, 8, 8)}, "_target_Qs": {"0.weight": torch.ones(5, 8, 8)}, "step": torch.tensor(3)}, self.dir / "q.pt")
        facts = describe(self.dir / "q.pt")["facts"]
        self.assertEqual((facts["parameters"]["value"], facts["training_copies"]["value"]), (320, 320))

    def test_a_checkpoint_and_its_safetensors_export_are_the_same(self):
        import torch

        net = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(8, 2, 16), 3)
        torch.save(net.state_dict(), self.dir / "a.pt")
        kinds = {k: ("F32", list(v.shape)) for k, v in sorted(net.state_dict().items())}
        a, b = describe(self.dir / "a.pt"), describe(safetensors(self.dir / "b.safetensors", kinds))
        self.assertEqual({p["status"] for p in compare(a, b)["parts"]}, {"same"})
        self.assertEqual(a["facts"]["parameters"]["value"], sum(p.numel() for p in net.parameters()))

    def test_newer_and_quantized_types_are_counted(self):
        import torch

        state = {"a.weight": torch.zeros(4, 8, dtype=torch.bfloat16), "b.weight": torch.zeros(4, 8, dtype=torch.float8_e4m3fn),
                 "c.weight": torch.quantize_per_tensor(torch.zeros(4, 8), 0.1, 0, torch.qint8)}
        torch.save(state, self.dir / "m.pt")
        self.assertEqual(describe(self.dir / "m.pt")["facts"]["precision"]["value"], {"bfloat16": 32, "float8_e4m3fn": 32, "qint8": 32})

    def test_recurrent_variants(self):
        import torch
        from torch import nn

        for net, want in ((nn.LSTM(7, 16, bidirectional=True), {"op": "LSTM", "in": 7, "out": 16, "directions": 2}),
                          (nn.LSTM(12, 20, 2, proj_size=8), {"op": "LSTM", "in": 12, "out": 8, "depth": 2}),
                          (nn.LSTMCell(8, 10), {"op": "LSTM", "in": 8, "out": 10}), (nn.GRUCell(8, 10), {"op": "GRU", "in": 8, "out": 10}),
                          (nn.GRU(5, 6, 3), {"op": "GRU", "in": 5, "out": 6, "depth": 3})):
            torch.save({f"memory.{k}": v for k, v in net.state_dict().items()}, self.dir / "m.pt")
            layers = [x for p in describe(self.dir / "m.pt")["parts"] for x in p["layers"]]
            with self.subTest(str(net)):
                self.assertEqual(layers, [{**want, "parameters": sum(p.numel() for p in net.parameters())}])

    def test_a_large_nested_file_is_read_in_place(self):
        import torch

        inner = io.BytesIO()
        torch.save({"policy.0.weight": torch.zeros(400, 400)}, inner)
        with zipfile.ZipFile(self.dir / "sb3.zip", "w") as z:
            z.writestr("policy.pth", inner.getvalue())
        with mock.patch.object(policy_info, "MAX_INDEX", 10_000), mock.patch.object(policy_info._Budget.__init__, "__defaults__", (10_000,)):
            self.assertEqual(describe(self.dir / "sb3.zip")["facts"]["parameters"]["value"], 160_000)

    def test_a_loose_parameter_and_a_final_tanh_keep_the_connections(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor, self.act, self.std = nn.Sequential(nn.Linear(5, 8), nn.ELU(), nn.Linear(8, 2)), nn.Tanh(), nn.Parameter(torch.ones(2))

            def forward(self, x):
                return self.act(self.actor(x))

        got = self.exported(Policy())
        self.assertEqual((got["facts"]["inputs"]["value"], got["facts"]["outputs"]["value"], got["facts"]["parameters"]["value"]), (5, 2, 68))
        self.assertEqual([p.get("inputs") for p in got["parts"] if p["id"] == "act"], [["actor"]])

    def test_a_bare_module_saved_with_its_class(self):
        import torch

        torch.save(torch.nn.Sequential(torch.nn.Linear(3, 2)).state_dict(), self.dir / "m.pt")
        got = describe(self.dir / "m.pt")
        self.assertEqual([p["id"] for p in got["parts"]], ["network"])
        self.assertEqual(got["parts"][0]["layers"], [linear(3, 2)])

    def exported(self, module, name="m.pt"):
        import torch

        if not hasattr(torch.jit, "save"):
            self.skipTest("this PyTorch can't export TorchScript")
        path = self.dir / name
        torch.jit.save(torch.jit.script(module), str(path))
        return describe(path)

    def test_exported_modules_show_how_their_parts_connect(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(5, 8), nn.ELU(), nn.Linear(8, 2))
                self.encoder = nn.Sequential(nn.Linear(6, 4), nn.Tanh(), nn.Linear(4, 3))
                self.register_buffer("mean", torch.zeros(6))

            def forward(self, obs):
                z = self.encoder(obs - self.mean)
                return self.actor(torch.cat([obs[:, :2], z], 1))

        got = self.exported(Policy())
        self.assertEqual({p["id"]: p["inputs"] for p in got["parts"]}, {"encoder": ["input"], "actor": ["input", "encoder"]})
        self.assertEqual([p["id"] for p in got["parts"]], ["encoder", "actor"])  # in the order data reaches them
        self.assertEqual(ops(got)["encoder"], ["Linear", "Tanh", "Linear"])
        self.assertEqual((got["output"], got["facts"]["inputs"]["value"], got["facts"]["outputs"]["value"]), ("actor", 6, 2))
        self.assertEqual(got["facts"]["parameters"]["value"], sum(p.numel() for p in Policy().parameters()))

    def test_code_that_branches_leaves_connections_out(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = nn.Linear(3, 3), nn.Linear(3, 3)

            def forward(self, x):
                if x.sum() > 0:
                    x = self.a(x)
                return self.b(x)

        got = self.exported(Policy())
        self.assertFalse(any("inputs" in p for p in got["parts"]))
        self.assertNotIn("output", got)
        self.assertEqual(got["facts"]["parameters"]["value"], 24)

    def test_an_lstm(self):
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.memory, self.actor = nn.LSTM(7, 16), nn.Linear(16, 2)

            def forward(self, x):
                y, _ = self.memory(x)
                return self.actor(y)

        layer = self.exported(Policy())["parts"][0]["layers"][0]
        self.assertEqual((layer["op"], layer["in"], layer["out"], layer["parameters"]), ("LSTM", 7, 16, 4 * (7 * 16 + 16 * 16 + 2 * 16)))


@unittest.skipUnless(has("onnx"), "onnx")
class Onnx(Temp):
    def save(self, nodes, weights, inputs, outputs, name="m.onnx"):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        def value(n, size):
            return helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, size])

        graph = helper.make_graph([helper.make_node(*n[:3], name=n[3], **(n[4] if len(n) > 4 else {})) for n in nodes], "g",
                                  [value(*i) for i in inputs], [value(*o) for o in outputs],
                                  [numpy_helper.from_array(np.zeros(s, dtype="float32"), k) for k, s in weights.items()])
        onnx.save(helper.make_model(graph), self.dir / name)
        return describe(self.dir / name)

    def test_layers_activations_and_connections(self):
        got = self.save(
            [("Gemm", ["obs", "encoder.0.weight", "encoder.0.bias"], ["e"], "/encoder/Gemm", {"transB": 1}),
             ("Elu", ["e"], ["z"], "/encoder/Elu"),
             ("Concat", ["obs", "z"], ["c"], "/Concat", {"axis": 1}),
             ("MatMul", ["c", "onnx::MatMul_9"], ["m"], "/actor/MatMul"),
             ("Add", ["actor.0.bias", "m"], ["act"], "/actor/Add")],
            {"encoder.0.weight": (3, 6), "encoder.0.bias": (3,), "onnx::MatMul_9": (9, 2), "actor.0.bias": (2,)},
            [("obs", 6)], [("act", 2)])
        self.assertEqual(got["parts"], [
            {"id": "encoder", "inputs": ["input"], "layers": [linear(6, 3), {"op": "ELU"}]},
            {"id": "actor", "inputs": ["input", "encoder"], "layers": [linear(9, 2)]}])
        self.assertEqual({k: got["facts"][k]["value"] for k in ("inputs", "outputs", "parameters")}, {"inputs": 6, "outputs": 2, "parameters": 41})

    def test_turned_weights_keep_their_sizes_and_biases(self):
        nodes = []
        for i, (x, y) in enumerate((("obs", "h"), ("r", "act"))):
            nodes += [("Transpose", [f"l{i}.weight"], [f"t{i}"], f"/t{i}"), ("MatMul", [x, f"t{i}"], [f"m{i}"], f"/m{i}"), ("Add", [f"m{i}", f"l{i}.bias"], [y], f"/a{i}")]
        nodes.insert(3, ("Relu", ["h"], ["r"], "/r"))
        got = self.save(nodes, {"l0.weight": (32, 10), "l0.bias": (32,), "l1.weight": (4, 32), "l1.bias": (4,)}, [("obs", 10)], [("act", 4)])
        self.assertEqual([x for p in got["parts"] for x in p["layers"] if x["op"] == "Linear"], [linear(10, 32), linear(32, 4)])
        self.assertEqual({k: got["facts"][k]["value"] for k in ("parameters", "inputs", "outputs")}, {"parameters": 484, "inputs": 10, "outputs": 4})

    def test_a_scale_after_the_last_layer_is_not_a_bias(self):
        got = self.save([("Gemm", ["obs", "a.weight", "a.bias"], ["y"], "/g", {"transB": 1}), ("Add", ["y", "default_pose"], ["act"], "/p")],
                        {"a.weight": (2, 4), "a.bias": (2,), "default_pose": (2,)}, [("obs", 4)], [("act", 2)])
        self.assertEqual(got["facts"]["parameters"]["value"], 10)

    def test_convolutions_embeddings_and_starting_states(self):
        got = self.save([("ConvTranspose", ["obs", "up.weight"], ["a"], "/up"), ("Conv", ["a", "deep.weight"], ["b"], "/deep", {"group": 8}),
                         ("LSTM", ["b", "w", "r", "b0", "", "h0", "c0"], ["act"], "/memory/LSTM", {"hidden_size": 16}),
                         ("Gather", ["tokens.weight", "obs"], ["e"], "/tokens/Gather")],
                        {"up.weight": (16, 8, 4, 4), "deep.weight": (8, 1, 3, 3), "w": (1, 64, 7), "r": (1, 64, 16), "b0": (1, 128), "h0": (1, 1, 16),
                         "c0": (1, 1, 16), "tokens.weight": (100, 32)}, [("obs", 16)], [("act", 16)])
        sizes = {x["op"]: (x["in"], x["out"], x["parameters"]) for p in got["parts"] for x in p["layers"]}
        self.assertEqual(sizes, {"ConvTranspose2d": (16, 8, 2048), "Conv2d": (8, 8, 72), "LSTM": (7, 16, 1600), "Embedding": (100, 32, 3200)})

    def test_images_have_no_input_size(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        import numpy as np

        for kind, dims, want in ((TensorProto.FLOAT, [1, 3, 16, 16], None), (TensorProto.INT64, [1, 4], None), (TensorProto.FLOAT, ["n", 4], 4)):
            graph = helper.make_graph([helper.make_node("Flatten", ["x"], ["f"]), helper.make_node("MatMul", ["f", "w"], ["y"])], "g",
                                      [helper.make_tensor_value_info("x", kind, dims)], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                                      [numpy_helper.from_array(np.zeros((4, 2), "float32"), "w")])
            onnx.save(helper.make_model(graph), self.dir / "m.onnx")
            self.assertEqual(describe(self.dir / "m.onnx")["facts"].get("inputs", {}).get("value"), want)

    def test_constants_that_are_not_weights_are_left_out(self):
        got = self.save([("Sub", ["obs", "mean"], ["x"], "/Sub"), ("Gemm", ["x", "a.weight", "a.bias"], ["y"], "/a/Gemm", {"transB": 1})],
                        {"mean": (1, 4), "a.weight": (2, 4), "a.bias": (2,)}, [("obs", 4)], [("y", 2)])
        self.assertEqual(got["facts"]["parameters"]["value"], 10)

    def test_silu_and_separate_encoders(self):
        nodes, weights = [], {}
        for name in ("robot", "human"):
            for i, (n_in, n_out) in enumerate(((4, 3), (3, 2))):
                w = f"module.encoders.{name}.module.{i}"
                weights |= {w + ".weight": (n_out, n_in), w + ".bias": (n_out,)}
                nodes.append(("Gemm", [f"{name}{i}" if i else "obs", w + ".weight", w + ".bias"], [f"{name}g{i}"], f"/{name}{i}", {"transB": 1}))
                if not i:
                    nodes += [("Sigmoid", [f"{name}g0"], [f"{name}s"], f"/{name}s"), ("Mul", [f"{name}g0", f"{name}s"], [f"{name}1"], f"/{name}m")]
        nodes.append(("Concat", ["robotg1", "humang1"], ["y"], "/c", {"axis": 1}))
        got = self.save(nodes, weights, [("obs", 4)], [("y", 4)])
        self.assertEqual(ops(got), {f"encoders.{n}": ["Linear", "SiLU", "Linear"] for n in ("robot", "human")})
        self.assertNotIn("output", got)  # both give the output

    def test_a_folder_holds_one_part_per_file(self):
        node = [("Gemm", ["obs", "w"], ["y"], "/Gemm", {"transB": 1})]
        for name in ("encoder.onnx", "decoder.onnx"):
            self.save(node, {"w": (2, 4)}, [("obs", 4)], [("y", 2)], name)
        got = describe(self.dir)
        self.assertEqual([p["id"] for p in got["parts"]], ["decoder", "encoder"])
        self.assertFalse(any("inputs" in p for p in got["parts"]))
        self.assertEqual(got["facts"]["parameters"]["value"], 16)


class Compare(unittest.TestCase):
    def test_identical_models_are_the_same_throughout(self):
        a = model([{"id": "actor", "layers": [linear(4, 8), {"op": "ELU"}, linear(8, 2)]}])
        got = compare(a, a)
        self.assertEqual([p["status"] for p in got["parts"]], ["same"])
        self.assertEqual({x["status"] for x in got["parts"][0]["layers"]}, {"same"})

    def test_an_extra_part_and_a_changed_layer(self):
        a = model([{"id": "est", "layers": [linear(9, 3)]}, {"id": "actor", "layers": [linear(7, 8), {"op": "ELU"}, linear(8, 2)]}])
        b = model([{"id": "actor", "layers": [linear(4, 8), {"op": "ELU"}, linear(8, 2)]}])
        got = compare(a, b)["parts"]
        self.assertEqual([(p["a"], p["b"], p["status"]) for p in got], [("est", None, "only in A"), ("actor", "actor", "changed")])
        self.assertEqual([x["status"] for x in got[1]["layers"]], ["changed", "same", "same"])
        self.assertEqual([p["status"] for p in compare(b, a)["parts"]], ["only in B", "changed"])

    def test_renamed_parts_are_matched_by_their_job_or_shape(self):
        layers = [linear(4, 8), {"op": "ELU"}, linear(8, 2)]
        a, b = model([{"id": "actor", "layers": layers}]), model([{"id": "pi", "layers": layers}])
        self.assertEqual([(p["a"], p["b"], p["status"]) for p in compare(a, b)["parts"]], [("actor", "pi", "same")])
        c = model([{"id": "pi", "layers": [{"op": "LSTM", "in": 3, "out": 9}]}], output="pi")
        self.assertEqual([p["status"] for p in compare({**a, "output": "actor"}, c)["parts"]], ["only in B", "only in A"])

    def test_order_matters_only_when_the_file_records_it(self):
        x, y = linear(4, 8), {"op": "Norm", "out": 4, "parameters": 4}
        for inputs, want in ({}, "same"), ({"inputs": ["input"]}, "changed"):
            a, b = model([{"id": "n", **inputs, "layers": [x, y]}]), model([{"id": "n", **inputs, "layers": [y, x]}])
            got = compare(a, b)["parts"][0]
            self.assertEqual(got["status"], want)
        self.assertIn("changed, same parameter count", as_text(a, b))

    def test_unrelated_parts_are_not_paired_by_their_activations(self):
        relu = {"op": "ReLU"}
        a = model([{"id": "vision", "layers": [linear(1024, 1024), relu, linear(1024, 512), relu]}])
        b = model([{"id": "gripper", "layers": [linear(4, 8), relu, linear(8, 1), relu]}])
        self.assertEqual([p["status"] for p in compare(a, b)["parts"]], ["only in B", "only in A"])

    def test_different_inputs_are_a_difference(self):
        def fed(*inputs, name="enc"):
            return model([{"id": name, "inputs": ["input"], "layers": [linear(9, 9)]}, {"id": "actor", "inputs": list(inputs), "layers": [linear(4, 4)]}])

        self.assertEqual([p["status"] for p in compare(fed("enc"), fed("input"))["parts"]], ["same", "changed"])
        self.assertIn("changed, different inputs", as_text(fed("enc"), fed("input")))
        self.assertEqual([p["status"] for p in compare(fed("enc"), fed("encoder", name="encoder"))["parts"]], ["same", "same"])

    def test_an_added_layer_does_not_shift_the_rest(self):
        a, b = [linear(4, 8), linear(8, 2)], [linear(4, 8), linear(8, 8), linear(8, 2)]
        self.assertEqual(align(a, b)[0], [(a[0], b[0]), (None, b[1]), (a[1], b[2])])

    def test_precision_is_compared_by_type_not_by_count(self):
        def sized(n, kind="float32"):
            return {**model([]), "facts": {"precision": {"value": {kind: n}, "from": "file"}, "parameters": {"value": n, "from": "file"}}}

        status = {f["key"]: f["status"] for f in compare(sized(5), sized(9))["facts"]}
        self.assertEqual(status, {"parameters": "changed", "precision": "same", "training_steps": "not provided"})
        self.assertIn("+80%", as_text(sized(5), sized(9)))
        self.assertIn("changed", as_text(sized(5), sized(5, "float16")))


class Recordings(Temp):
    def setUp(self):
        super().setUp()
        self.a = safetensors(self.dir / "a.safetensors", mlp("actor", 3, 4, 2))
        self.b = safetensors(self.dir / "b.safetensors", mlp("actor", 5, 4, 2))
        for name in "ab":
            rows = "".join(f"{i * 0.05},{i},{i}\n" for i in range(5))
            (self.dir / f"{name}.csv").write_text("time,state.x,action.u\n" + rows)
        self.csv = [self.dir / "a.csv", self.dir / "b.csv"]
        self.out = self.dir / "pair.json"

    def run_import(self, inputs, **kw):
        self.assertEqual(import_recordings(inputs, self.out, yes=True, stream=io.StringIO(), **kw), 0)
        return json.loads(self.out.read_text())

    def test_import_stores_the_summary_and_later_imports_keep_it(self):
        info = self.dir / "info.json"
        info.write_text(json.dumps({"training_steps": {"value": 2e6, "unit": "environment steps"}, "dataset": "walks"}))
        got = self.run_import(self.csv, policies=[self.a, self.b], policy_info=[info, "-"])
        runs = got[0]["runs"]
        self.assertEqual(runs[0]["policy"]["facts"]["dataset"], {"value": "walks", "from": "you"})
        self.assertEqual(runs[1]["policy"]["facts"]["parameters"]["value"], 34)
        self.assertNotIn(str(self.dir), json.dumps(runs[0]["policy"]))  # no folder paths
        self.assertEqual(check(got), [])
        want = [r["policy"] for r in runs]
        source = self.out.rename(self.dir / "first.json")
        for label, kw in (("copy", {}), ("resampled", {"dt": 0.1}), ("renamed", {"mapping": {"renames": {"state.x": "x"}}})):
            with self.subTest(label):
                self.assertEqual([r["policy"] for r in self.run_import([source], **kw)[0]["runs"]], want)

    def test_the_python_api_keeps_it_too(self):
        self.run_import([self.csv[0]], policies=[self.a])
        run, dt = NativeAdapter().load(self.out, NativeAdapter().episodes(self.out)[0])
        self.assertEqual(run.policy["file"], "a.safetensors")
        self.assertIs(resample(run, [i * dt for i in range(len(run.frames))], dt=dt / 2).policy, run.policy)

    def test_one_model_or_none(self):
        runs = self.run_import(self.csv, policies=["-", self.b])[0]["runs"]
        self.assertEqual(["policy" in r for r in runs], [False, True])
        self.assertFalse(any("policy" in r for r in self.run_import(self.csv)[0]["runs"]))
        with self.assertRaisesRegex(ValueError, "2 run.s. per episode, but 1 model"):
            self.run_import(self.csv, policies=[self.a])

    def test_the_command_adds_to_a_recording_and_prints(self):
        self.run_import(self.csv)

        def run(*args):
            text = io.StringIO()
            with mock.patch("sys.argv", ["policydiff", "policies", *map(str, args)]), contextlib.redirect_stdout(text):
                self.assertEqual(cli.main(), 0)
            return text.getvalue()

        self.assertIn("one policy", run("-", self.b, "--add-to", self.out, "-o", self.dir / "new.json"))
        self.assertEqual(["policy" in r for r in json.loads((self.dir / "new.json").read_text())[0]["runs"]], [False, True])
        self.assertIn("Linear 3 > 4", run(self.a, self.b))
        self.assertEqual(json.loads(run(self.a, self.b, "--json"))["parts"][0]["status"], "changed")

    def test_typed_in_details_are_checked(self):
        policy, info = describe(self.a), self.dir / "i.json"
        for bad, why in (({"parameters": 5}, "read from the model file"), ({"notes": [1]}, "number or text"), ({"gpu": True}, "number or text"),
                         ({"time": {"value": 1, "units": "h"}}, "a value and a unit")):
            info.write_text(json.dumps(bad))
            with self.subTest(bad), self.assertRaisesRegex(ValueError, why):
                with_info(policy, info)

    def test_a_broken_summary_is_reported(self):
        good = describe(self.a)
        self.assertIsNone(policy_problem(good))
        for bad in (5, {}, {**good, "parts": [{"id": "x"}]}, {**good, "parts": good["parts"] * 2}, {**good, "file": 1}, {**good, "output": 5},
                    {**good, "facts": {"parameters": {"value": -1, "from": "file"}}}, {**good, "facts": {"x": {"value": 1, "from": "elsewhere"}}}):
            self.assertIsInstance(policy_problem(bad), str)
        episodes = self.run_import(self.csv)
        attach(episodes, [{**good, "facts": 3}, None])
        self.assertEqual([i.code for i in check(episodes)], ["invalid_policy"])

    @unittest.skipUnless(has("jsonschema"), "jsonschema")
    def test_the_published_schema_accepts_it(self):
        import jsonschema

        schema = json.loads((ROOT / "docs" / "format.schema.json").read_text())
        jsonschema.validate(self.run_import(self.csv, policies=[self.a, self.b]), schema)


if __name__ == "__main__":
    unittest.main()
