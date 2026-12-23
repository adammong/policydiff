"""Reading a model's size and structure without loading its weights or running its code."""

import contextlib
import importlib.util
import io
import json
import pickle
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from policydiff import cli
from policydiff.artifacts import check
from policydiff.importer import import_recordings
from policydiff.policy_info import align, as_text, attach, compare, describe, policy_problem, with_info

ROOT = Path(__file__).resolve().parents[1]


def has(*names):
    return all(importlib.util.find_spec(n) for n in names)


def safetensors(path, tensors, *, size=None):
    """Write only the index, as if the weights followed it."""
    index, at = {}, 0
    for name, (dtype, shape) in tensors.items():
        index[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at]}
    head = json.dumps(index).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head)
    if size:
        with path.open("r+b") as fh:
            fh.truncate(size)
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
        path = safetensors(self.dir / "big.safetensors", {"actor.0.weight": ("BF16", [60000, 50000])}, size=6_000_000_000)
        got = describe(path)
        self.assertEqual(got["facts"]["parameters"], {"value": 3_000_000_000, "from": "file"})
        self.assertEqual(got["facts"]["precision"]["value"], {"bfloat16": 3_000_000_000})
        self.assertEqual(got["facts"]["file_size"]["value"], 6_000_000_000)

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
                self.assertEqual([p["id"] for p in got["parts"]], ["actor"])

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
        for bad in (5, {}, {**good, "parts": [{"id": "x"}]}, {**good, "parts": good["parts"] * 2}, {**good, "file": 1},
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
