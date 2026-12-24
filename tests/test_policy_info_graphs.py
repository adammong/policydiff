"""ONNX and TorchScript graphs: every weight counted, named by its part, and nothing outside the model's folder read."""

import contextlib
import io
import logging
import os
import tempfile
import unittest
import warnings
from importlib.util import find_spec
from pathlib import Path

from policydiff.policy_info import compare, describe, policy_problem


def has(*names):
    return all(find_spec(n) for n in names)


class Temp(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)


def layers(model, part):
    return [x for p in model["parts"] if p["id"] == part for x in p["layers"]]


def ops(model, part):
    return [x["op"] for x in layers(model, part)]


@unittest.skipUnless(has("torch", "onnx", "onnxscript"), "torch, onnx and onnxscript")
class Exports(Temp):
    """Real exports, with counts checked against PyTorch."""

    def export(self, model, example, how):
        import torch

        path = self.dir / f"{how}.{'onnx' if how in ('new', 'old') else 'pt'}"
        fast = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        self.addCleanup(torch.backends.mha.set_fastpath_enabled, fast)
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), torch.no_grad():
            warnings.simplefilter("ignore")
            if how == "new":
                torch.onnx.export(model.eval(), (example,), str(path), dynamo=True, verbose=False, external_data=True)
            elif how == "old":
                torch.onnx.export(model.eval(), (example,), str(path), dynamo=False)
            elif how == "trace":
                torch.jit.trace(model.eval(), (example,), check_trace=False).save(str(path))
            else:
                torch.jit.script(model.eval()).save(str(path))
        return describe(path)

    def check(self, make, example, hows=("new", "old", "trace", "script")):
        import torch

        torch.manual_seed(0)
        model = make()
        with torch.no_grad():  # exporters merge identical tensors
            for p in model.parameters():
                p.add_(torch.rand_like(p) * 0.01)
        want = sum(p.numel() for p in model.parameters())
        found = {how: self.export(model, example, how) for how in hows}
        for how, got in found.items():
            with self.subTest(how=how):
                self.assertEqual(got["facts"]["parameters"]["value"], want)
                self.assertEqual(sum(x.get("parameters", 0) for p in got["parts"] for x in p["layers"]), want)
        return found

    def test_recurrent_layers_small_and_large(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self, kind, hidden, depth, both):
                super().__init__()
                self.memory = kind(48, hidden, depth, batch_first=True, bidirectional=both)
                self.actor = nn.Linear(hidden * (1 + both), 12)

            def forward(self, obs):
                return self.actor(self.memory(obs)[0])

        example = torch.zeros(1, 4, 48)
        for kind, hidden, depth, both in ((nn.LSTM, 20, 2, False), (nn.LSTM, 256, 2, False), (nn.GRU, 20, 2, True), (nn.LSTM, 20, 1, True)):
            with self.subTest(kind=kind.__name__, hidden=hidden, depth=depth, both=both):
                for got in self.check(lambda: Policy(kind, hidden, depth, both), example).values():
                    (layer,) = layers(got, "memory")
                    self.assertEqual((layer["op"], layer["in"], layer["out"], layer.get("depth", 1), layer.get("directions", 1)),
                                     (kind.__name__, 48, hidden, depth, 1 + both))

    def test_group_norm(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(8, 64, 3)
                self.gn = nn.GroupNorm(8, 64)

            def forward(self, x):
                return self.gn(self.conv(x))

        for how, got in self.check(Policy, torch.zeros(1, 8, 16)).items():
            with self.subTest(how=how):
                self.assertEqual(layers(got, "gn"), [{"op": "Norm", "out": 64, "parameters": 128}])
                self.assertNotIn("network", [p["id"] for p in got["parts"]])

    def test_free_weights_position_embedding_and_part_names(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.state_embed = nn.Linear(32, 64)
                self.pos = nn.Parameter(torch.randn(1, 16, 64))
                self.encoder = nn.Linear(64, 64)
                self.action_head = nn.Linear(64, 7)
                self.scale = nn.Parameter(torch.tensor(0.5))

            def forward(self, x):
                return self.action_head(torch.relu(self.encoder(self.state_embed(x) + self.pos))) * self.scale

        for how, got in self.check(Policy, torch.zeros(1, 16, 32)).items():
            with self.subTest(how=how):
                self.assertEqual([p["id"] for p in got["parts"] if p["id"] != "other"], ["state_embed", "encoder", "action_head"])
                self.assertEqual(sorted(x["shape"] for x in layers(got, "other")), [[], [1, 16, 64]])
                self.assertIn("ReLU", ops(got, "encoder"))  # a plain function call, not a module

    def test_transformer_with_position_embedding(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.pos = nn.Parameter(torch.randn(1, 16, 32))
                self.proj = nn.Linear(12, 32)
                self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, 0, "gelu", batch_first=True), 2, enable_nested_tensor=False)

            def forward(self, x):
                return self.encoder(self.proj(x) + self.pos[:, : x.size(1)])

        for how, got in self.check(Policy, torch.zeros(1, 16, 12), ("new", "old", "trace")).items():
            with self.subTest(how=how):
                self.assertIn("GELU", ops(got, "encoder"))  # the legacy export spells it out with Erf
                self.assertNotIn("network", [p["id"] for p in got["parts"]])

    def test_constants_are_not_weights(self):
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(12, 8)
                self.register_buffer("obs_mean", torch.rand(12))
                self.register_buffer("obs_std", torch.rand(12) + 1)

            def forward(self, x):
                y = self.fc((x - self.obs_mean) / self.obs_std).reshape(1, 2, 4)
                mask = torch.triu(torch.full((4, 4), float("-inf")), 1)
                return torch.softmax(y.transpose(1, 2) @ y / 2.0 + mask, -1).clamp(-3.0, 3.0) * 1.5

        self.check(Policy, torch.zeros(1, 12))

    def test_outputs_of_torchscript(self):
        import torch
        from torch import nn

        class Dueling(nn.Module):
            def __init__(self):
                super().__init__()
                self.value = nn.Linear(16, 1)
                self.advantage = nn.Linear(16, 8)

            def forward(self, x):
                a = self.advantage(x)
                return self.value(x) + a - a.mean(-1, keepdim=True)

        class Mixed(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(12, 8)
                self.mix = nn.Parameter(torch.randn(8, 6))

            def forward(self, x):
                return self.fc(x) @ self.mix

        class Nested(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(4, 4)
                self.b = nn.Linear(4, 4)

            def forward(self, x):
                return self.b(torch.relu(self.a(x)))

        for how in ("trace", "script"):
            with self.subTest(how=how):
                self.assertEqual(self.export(Dueling(), torch.zeros(1, 16), how)["facts"]["outputs"]["value"], 8)
                self.assertNotIn("outputs", self.export(Mixed(), torch.zeros(1, 12), how)["facts"])  # 6, not the layer's 8
                got = self.export(Nested(), torch.zeros(1, 4), how)
                self.assertEqual((ops(got, "a"), ops(got, "b")), (["Linear", "ReLU"], ["Linear"]))


@unittest.skipUnless(has("onnx"), "onnx")
class Graphs(Temp):
    def model(self, nodes, weights, inputs=("x",), functions=(), name="m.onnx"):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        import numpy as np

        value = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 4])
        graph = helper.make_graph(nodes, "g", [value(n) for n in inputs], [value("y")],
                                  [numpy_helper.from_array(np.zeros(s, np.float32), n) for n, s in weights.items()])
        model = helper.make_model(graph, functions=list(functions), producer_name="pytorch")
        onnx.save(model, self.dir / name)
        return self.dir / name

    def apart(self, location, size=64, offset=0, length=64):
        """A model whose one weight says it is kept in ``location``."""
        import onnx
        from onnx import TensorProto, helper

        folder = self.dir / "model"
        folder.mkdir(exist_ok=True)
        weight = TensorProto(name="fc.weight", data_type=TensorProto.FLOAT, dims=[4, 4], data_location=TensorProto.EXTERNAL)
        for key, value in (("location", location), ("offset", offset), ("length", length)):
            weight.external_data.add(key=key, value=str(value))
        value = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 4])
        graph = helper.make_graph([helper.make_node("MatMul", ["x", "fc.weight"], ["y"])], "g", [value("x")], [value("y")], [weight])
        onnx.save(helper.make_model(graph), folder / "m.onnx")
        if size is not None:
            (self.dir / "model" / "m.data").write_bytes(bytes(size))
        return folder / "m.onnx"

    def test_weights_in_a_separate_file_count_towards_the_size(self):
        path = self.apart("m.data", size=1000)
        self.assertEqual(describe(path)["facts"]["file_size"]["value"], path.stat().st_size + 1000)
        self.assertEqual(describe(path.parent)["facts"]["file_size"]["value"], path.stat().st_size + 1000)

    def test_a_missing_or_short_weights_file_is_an_error(self):
        for location, size, offset, length, words in (
            ("gone.data", 64, 0, 64, "missing"), ("m.data", 63, 0, 64, "too short"), ("m.data", 64, 8, 64, "too short"),
            ("m.data", 64, 0, 8, "too short"), ("m.data", 64, "x", 64, "bad position"),
        ):
            with self.subTest(location=location, size=size, offset=offset, length=length):
                with self.assertRaisesRegex(ValueError, words):
                    describe(self.apart(location, size, offset, length))

    def test_weights_outside_the_folder_are_never_followed(self):
        outside = self.dir / "outside.data"
        outside.write_bytes(bytes(64))
        for location in (str(outside), "../outside.data", "", "a/../../outside.data"):
            with self.subTest(location=location):
                with self.assertRaisesRegex(ValueError, "isn't allowed"):
                    describe(self.apart(location))
        if hasattr(os, "symlink"):
            path = self.apart("link.data")
            (path.parent / "link.data").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "isn't allowed"):
                describe(path)
            (path.parent / "loop.data").symlink_to(path.parent / "loop.data")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                describe(self.apart("loop.data"))

    def test_weights_inside_functions_and_branches(self):
        from onnx import TensorProto, helper

        opset = [helper.make_opsetid("", 17)]
        body = [helper.make_node("Constant", [], ["w"], value=helper.make_tensor("w", TensorProto.FLOAT, [4, 4], [0.0] * 16)),
                helper.make_node("MatMul", ["a", "w"], ["b"])]
        function = helper.make_function("local", "Block", ["a"], ["b"], body, opset)
        path = self.model([helper.make_node("Block", ["x"], ["h"], domain="local"), helper.make_node("Block", ["h"], ["y"], domain="local")],
                          {}, functions=[function])
        got = describe(path)
        self.assertEqual(got["facts"]["parameters"]["value"], 32)
        self.assertEqual(ops(got, "network"), ["Linear", "Linear"])

        value = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 4])
        branch = lambda w: helper.make_graph([helper.make_node("MatMul", ["x", w], ["z"])], "b", [], [value])
        choose = helper.make_node("If", ["c"], ["y"], then_branch=branch("then.weight"), else_branch=branch("else.weight"))
        got = describe(self.model([choose], {"then.weight": (4, 4), "else.weight": (4, 2)}, inputs=("x", "c")))
        self.assertEqual(got["facts"]["parameters"]["value"], 24)

    def test_functions_that_call_each_other_are_refused(self):
        from onnx import helper

        opset = [helper.make_opsetid("", 17)]
        call = lambda name, out: helper.make_node(name, ["a"], [out], domain="local")
        many = [helper.make_function("local", f"F{n}", ["a"], ["b"], [call(f"F{n + 1}", f"o{i}") for i in range(8)], opset) for n in range(20)]
        many.append(helper.make_function("local", "F20", ["a"], ["b"], [], opset))
        for functions in ([helper.make_function("local", "F0", ["a"], ["b"], [call("F0", "b")], opset)], many):
            with self.assertRaisesRegex(ValueError, "too many steps|nested too deeply"):
                describe(self.model([helper.make_node("F0", ["x"], ["y"], domain="local")], {}, functions=functions))

    def test_made_up_input_names_stay_the_same_between_exports(self):
        from onnx import helper

        found = []
        for first, second in (("input.37", "onnx::MatMul_1"), ("input.41", "onnx::MatMul_9")):
            nodes = [helper.make_node("MatMul", [first, "left.weight"], ["a"]), helper.make_node("MatMul", [second, "right.weight"], ["b"]),
                     helper.make_node("Add", ["a", "b"], ["y"])]
            found.append(describe(self.model(nodes, {"left.weight": (4, 4), "right.weight": (4, 4)}, inputs=(first, second))))
        self.assertEqual({p["status"] for p in compare(*found)["parts"]}, {"same"})
        self.assertFalse(any(p["inputs_differ"] for p in compare(*found)["parts"]))


@unittest.skipUnless(has("onnx", "numpy"), "onnx")
class Runtime(Temp):
    """Weights packed by ONNX Runtime, and models kept as links."""

    def save(self, op, packed, name="m.onnx", **attrs):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper

        node = helper.make_node(op, ["x", "actor.weight_Q4", "actor.weight_scales"], ["y"], domain="com.microsoft", **attrs)
        ends = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, size]) for n, size in (("x", 100), ("y", 64))]
        init = [numpy_helper.from_array(np.zeros(packed, np.uint8), "actor.weight_Q4"),
                numpy_helper.from_array(np.zeros((64, 4), np.float32), "actor.weight_scales")]
        model = helper.make_model(helper.make_graph([node], "g", ends[:1], ends[1:], init))
        (self.dir / name).write_bytes(model.SerializeToString())
        return self.dir / name

    def test_packed_weights_count_at_their_true_size(self):
        got = describe(self.save("MatMulNBits", (64, 4, 16), K=100, N=64, bits=4, block_size=32))
        self.assertEqual(got["facts"]["parameters"]["value"], 6400)
        self.assertEqual(got["facts"]["precision"]["value"], {"int4": 6400})
        self.assertEqual(got["facts"]["quantization"]["value"], "ONNX Runtime 4-bit")
        self.assertEqual(layers(got, "actor"), [{"op": "Linear", "in": 100, "out": 64, "parameters": 6400}])
        with self.assertRaisesRegex(ValueError, "doesn't match"):
            describe(self.save("MatMulNBits", (64, 4, 16), K=10**6, N=64, bits=4, block_size=32))

    def test_unknown_packing_gives_no_count(self):
        got = describe(self.save("SomeNewPacking", (64, 4, 16)))
        self.assertNotIn("parameters", got["facts"])
        self.assertIn("aren't counted", got["facts"]["quantization"]["value"])
        self.assertIsNone(policy_problem(got))

    @unittest.skipIf(os.name == "nt", "links")
    def test_a_hugging_face_cache_opens_but_other_links_do_not(self):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper

        weight = numpy_helper.from_array(np.zeros((8, 4), np.float32), "actor.weight")
        weight.ClearField("raw_data")
        weight.data_location = TensorProto.EXTERNAL
        weight.external_data.add(key="location", value="model.onnx.data")
        ends = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, size]) for n, size in (("x", 8), ("y", 4))]
        model = helper.make_model(helper.make_graph([helper.make_node("MatMul", ["x", "actor.weight"], ["y"])], "g", ends[:1], ends[1:], [weight]))
        blobs, snapshot = self.dir / "blobs", self.dir / "snapshots" / "abc"
        blobs.mkdir()
        snapshot.mkdir(parents=True)
        (blobs / "aaa").write_bytes(model.SerializeToString())
        (blobs / "bbb").write_bytes(bytes(128))
        (snapshot / "model.onnx").symlink_to(blobs / "aaa")
        (snapshot / "model.onnx.data").symlink_to(blobs / "bbb")
        got = describe(snapshot / "model.onnx")
        self.assertEqual((got["file"], got["facts"]["parameters"]["value"]), ("model.onnx", 32))
        self.assertGreater(got["facts"]["file_size"]["value"], 128)
        (self.dir / "secret").write_bytes(bytes(128))
        (snapshot / "model.onnx.data").unlink()
        (snapshot / "model.onnx.data").symlink_to(self.dir / "secret")
        with self.assertRaisesRegex(ValueError, "isn't allowed"):
            describe(snapshot / "model.onnx")


if __name__ == "__main__":
    unittest.main()
