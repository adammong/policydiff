"""Reading quantized, cut-off, adapter, folder and whole-module model files."""

import argparse
import contextlib
import io
import json
import struct
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from policydiff import policy_info
from policydiff.policy_info import describe, policy_problem, show_layer

from tests.test_policy_info import Temp, has, mlp, safetensors


def write(path, tensors, metadata=None):
    """A safetensors file from {name: (type, shape)} or {name: (type, shape, data)}."""
    width = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1}
    index, body = {"__metadata__": metadata} if metadata else {}, b""
    for name, (dtype, shape, *data) in tensors.items():
        n = width[dtype]
        for side in shape:
            n *= side
        raw = data[0] if data else bytes(n)
        index[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    head = json.dumps(index).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(head)) + head + body)
    return path


def layers(policy):
    return [x for part in policy["parts"] for x in part["layers"]]


def value(policy, key):
    return policy["facts"][key]["value"]


def linear(n_in, n_out, parameters=None):
    return {"op": "Linear", "in": n_in, "out": n_out, "parameters": parameters or n_in * n_out}


class Quantized(Temp):
    def config(self, **settings):
        (self.dir / "config.json").write_text(json.dumps({"quantization_config": settings}))

    def check(self, tensors, method, dtype, shapes=((64, 128),), metadata=None):
        got = describe(write(self.dir / "model.safetensors", tensors, metadata))
        self.assertEqual(value(got, "quantization"), method)
        self.assertEqual(value(got, "parameters"), sum(a * b for a, b in shapes))
        self.assertEqual(value(got, "precision"), {dtype: value(got, "parameters")})
        self.assertEqual(layers(got), [linear(a, b) for a, b in shapes])
        return got

    def test_gptq_is_sized_from_its_group_index(self):
        for bits in (4, 8):
            self.check({"a.qweight": ("I32", [64 * bits // 32, 128]), "a.qzeros": ("I32", [1, 8]), "a.scales": ("F16", [1, 128]),
                        "a.g_idx": ("I32", [64])}, f"GPTQ {bits}-bit", f"int{bits}")

    def test_gptq_without_a_group_index_needs_the_bit_width(self):
        tensors = {"a.qweight": ("I32", [8, 128]), "a.scales": ("F16", [2, 128]), "b.weight": ("F16", [4, 4])}
        got = describe(write(self.dir / "model.safetensors", tensors))
        self.assertNotIn("parameters", got["facts"])
        self.assertNotIn("precision", got["facts"])
        self.assertIn("bit width unknown", value(got, "quantization"))
        self.assertNotIn("parameters", layers(got)[0])
        self.assertIsNone(policy_problem(got))
        self.config(quant_method="gptq", bits=4)
        got = describe(self.dir / "model.safetensors")
        self.assertEqual(value(got, "parameters"), 64 * 128 + 16)

    def test_awq_is_sized_from_its_scales(self):
        self.check({"a.qweight": ("I32", [64, 16]), "a.qzeros": ("I32", [1, 16]), "a.scales": ("F16", [1, 128])}, "AWQ 4-bit", "int4")

    def bnb(self, n_in, n_out, state, bias=False):
        n = (n_in * n_out + 1) // 2
        tensors = {"a.weight": ("U8", [n, 1]), "a.weight.absmax": ("U8", [8]), "a.weight.quant_map": ("F32", [16]),
                   "a.weight.quant_state.bitsandbytes__nf4": ("U8", [len(state)], state)}
        if bias:
            tensors["a.bias"] = ("BF16", [n_out])
        return describe(write(self.dir / "model.safetensors", tensors))

    def test_bitsandbytes_4bit_takes_the_shape_from_its_state(self):
        got = self.bnb(101, 7, json.dumps({"shape": [7, 101]}).encode())
        self.assertEqual(value(got, "quantization"), "bitsandbytes 4-bit NF4")
        self.assertEqual(value(got, "parameters"), 707)
        self.assertEqual(layers(got), [linear(101, 7)])

    def test_bitsandbytes_4bit_with_a_blank_state(self):
        got = self.bnb(64, 32, bytes(40), bias=True)
        self.assertEqual(layers(got), [linear(64, 32, 64 * 32 + 32)])
        got = self.bnb(64, 32, bytes(40))  # nothing says how the count splits into in and out
        self.assertEqual(value(got, "parameters"), 64 * 32)
        self.assertEqual(layers(got), [{"op": "Linear", "parameters": 64 * 32}])
        too_long = json.dumps({"shape": [32, 64], "pad": "x" * 5000}).encode()
        self.assertEqual(layers(self.bnb(64, 32, too_long)), [{"op": "Linear", "parameters": 64 * 32}])

    def test_bitsandbytes_8bit_and_fp8(self):
        self.check({"a.weight": ("I8", [128, 64]), "a.SCB": ("F32", [128])}, "bitsandbytes 8-bit", "int8")
        self.check({"a.weight": ("F8_E4M3", [128, 64]), "a.weight_scale": ("BF16", [128, 1])}, "FP8", "float8_e4m3fn")

    def test_compressed_tensors_packed(self):
        self.config(quant_method="compressed-tensors", config_groups={"group_0": {"weights": {"num_bits": 4}}})
        self.check({"a.weight_packed": ("I32", [128, 8]), "a.weight_shape": ("I64", [2], struct.pack("<2q", 128, 64)),
                    "a.weight_scale": ("F16", [128, 1])}, "compressed-tensors 4-bit", "int4")

    def test_torchao(self):
        metadata = {"a.weight": json.dumps({"_type": "Int4Tensor", "_data": {"shape": [128, 64], "block_size": [1, 32]}})}
        self.check({"a._weight_qdata": ("U8", [128, 32]), "a._weight_scale": ("F32", [2, 128]),
                    "a._weight_zero_point": ("F32", [2, 128])}, "torchao 4-bit", "int4", metadata=metadata)


class CutOff(Temp):
    def test_safetensors_offsets_must_fit_the_file(self):
        path = safetensors(self.dir / "m.safetensors", mlp("actor", 8, 16, 4))
        whole = path.read_bytes()
        for data, words in ((whole[:-10], "incomplete"), (whole[:40], "incomplete"), (whole + b"x", "longer than its index")):
            path.write_bytes(data)
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                describe(path)
        for offsets, shape, words in (([0, 8], [4], "doesn't match"), ([0, 16], [4], "overlap")):
            index = {"a": {"dtype": "F32", "shape": shape, "data_offsets": offsets},
                     "b": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
            head = json.dumps(index).encode()
            path.write_bytes(struct.pack("<Q", len(head)) + head + bytes(16))
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                describe(path)

    @unittest.skipUnless(has("torch"), "torch")
    def test_cut_pytorch_files(self):
        import torch

        for legacy in (False, True):
            path = self.dir / f"{legacy}.pt"
            torch.save(torch.nn.Linear(200, 100).state_dict(), path, _use_new_zipfile_serialization=not legacy)
            self.assertEqual(value(describe(path), "parameters"), 20100)
            path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
            with self.subTest(legacy=legacy), self.assertRaisesRegex(ValueError, "may not have finished downloading"):
                describe(path)


class Adapters(Temp):
    def test_a_lora_pair_is_one_layer(self):
        write(self.dir / "adapter_model.safetensors", {
            "base_model.model.blocks.q_proj.lora_A.weight": ("F32", [4, 32]),
            "base_model.model.blocks.q_proj.lora_B.weight": ("F32", [64, 4]),
            "base_model.model.head.weight": ("F32", [2, 8]),
        })
        (self.dir / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base", "r": 4}))
        got = describe(self.dir)
        self.assertEqual(value(got, "adapter"), "LoRA, rank 4, for org/base")
        rows = {p["id"]: p["layers"] for p in got["parts"]}
        row = {"op": "LoRA", "name": "q_proj", "in": 32, "out": 64, "rank": 4, "parameters": 384}
        self.assertEqual(rows["blocks"], [row])
        self.assertEqual(rows["head"], [linear(8, 2)])
        self.assertEqual(show_layer(row), "LoRA q_proj, 32 > 64, rank 4")
        self.assertIsNone(policy_problem(got))
        self.assertEqual(value(got, "parameters"), 400)

    def test_a_whole_model_with_lora_in_it_is_not_an_adapter(self):
        write(self.dir / "model.safetensors", {
            "model.q_proj.lora_A.default.weight": ("F32", [4, 32]),
            "model.q_proj.lora_B.default.weight": ("F32", [64, 4]),
            "model.q_proj.base_layer.weight": ("F32", [64, 32]),
            "head.weight": ("F32", [2, 8]),
        })
        got = describe(self.dir / "model.safetensors")
        self.assertNotIn("adapter", got["facts"])
        self.assertEqual(value(got, "parameters"), 2448)
        rows = {p["id"]: p["layers"] for p in got["parts"]}["model"]
        self.assertIn(linear(32, 64), rows)
        self.assertIn("LoRA", [x["op"] for x in rows])


class Pipelines(unittest.TestCase):
    def test_a_folder_of_several_models_is_not_counted_as_one(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "transformer").mkdir()
            for name in ("model.safetensors", "model_index.json", "transformer/model.safetensors"):
                (root / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "several models.*transformer"):
                describe(root)


class Folders(Temp):
    def test_checkpoints_are_not_added_together(self):
        for step in (1000, 2000):
            safetensors(self.dir / f"policy_{step}.safetensors", mlp("actor", 3, 4))
        with self.assertRaisesRegex(ValueError, "policy_1000.safetensors, policy_2000.safetensors"):
            describe(self.dir)

    def test_every_shard_in_the_index_must_be_there(self):
        safetensors(self.dir / "model-00001-of-00002.safetensors", mlp("actor", 3, 4))
        with self.assertRaisesRegex(ValueError, "1 of 2 shards"):
            describe(self.dir)
        names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        (self.dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip("ab", names))}))
        with self.assertRaisesRegex(ValueError, "Missing: model-00002"):
            describe(self.dir)
        safetensors(self.dir / names[1], mlp("critic", 3, 1))
        self.assertEqual(value(describe(self.dir), "parameters"), 20)

    @unittest.skipUnless(has("torch"), "torch")
    def test_folders_of_pytorch_files(self):
        import torch

        torch.save({"a.weight": torch.zeros(4, 3)}, self.dir / "pytorch_model-00001-of-00002.bin")
        torch.save({"b.weight": torch.zeros(2, 4)}, self.dir / "pytorch_model-00002-of-00002.bin")
        torch.save({"x": torch.zeros(9)}, self.dir / "training_args.bin")
        self.assertEqual(value(describe(self.dir), "parameters"), 20)
        (self.dir / "one").mkdir()
        torch.save({"a.weight": torch.zeros(4, 3)}, self.dir / "one" / "model_100.pt")
        self.assertEqual(value(describe(self.dir / "one"), "parameters"), 12)
        torch.save({"a.weight": torch.zeros(4, 3)}, self.dir / "one" / "model_200.pt")
        with self.assertRaisesRegex(ValueError, "model_100.pt, model_200.pt"):
            describe(self.dir / "one")


@unittest.skipUnless(has("torch"), "torch")
class Torch(Temp):
    def saved(self, what):
        import torch

        torch.save(what, self.dir / "m.pt")
        return describe(self.dir / "m.pt")

    def test_a_whole_saved_module(self):
        import torch

        net = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 2))
        for what in (net, {"model": net, "iter": 3}):
            got = self.saved(what)
            self.assertEqual(value(got, "parameters"), sum(p.numel() for p in net.parameters()))
        with self.assertRaisesRegex(ValueError, "save model.state_dict"):
            self.saved(torch.nn.Sequential(torch.nn.ReLU()))

    def test_tied_weights_show_in_both_layers_and_count_once(self):
        import torch

        w = torch.zeros(6, 4)
        got = self.saved({"encode.weight": w, "out_proj.weight": w})
        self.assertEqual([p["id"] for p in got["parts"]], ["encode", "out_proj"])
        self.assertEqual(value(got, "parameters"), 24)

    def test_step_zero_and_an_averaged_copy(self):
        import torch

        state = {"a.weight": torch.zeros(4, 3)}
        got = self.saved({"model": state, "ema": {"a.weight": torch.ones(4, 3)}, "iter": 0})
        self.assertEqual((value(got, "parameters"), value(got, "training_copies"), value(got, "training_steps")), (12, 12, 0))

    def test_a_kernel_that_is_not_last_is_left_as_plain_weights(self):
        import torch

        got = self.saved({"a.weight": torch.zeros(32, 5, 5, 5, 6), "b.weight": torch.zeros(8, 6, 3, 3, 3)})
        self.assertEqual([x["op"] for x in layers(got)], ["Weights", "Conv3d"])


class Unread(Temp):
    """Weights a PyTorch file stores in other ways, and ones that can't be read at all."""

    def setUp(self):
        super().setUp()
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        self.torch = torch

    def saved(self, content, name="m.pt"):
        self.torch.save(content, self.dir / name)
        return describe(self.dir / name)

    def test_weights_quantized_by_pytorch_count_in_full(self):
        torch = self.torch
        engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
        if not engines:
            self.skipTest("this PyTorch can't quantize")
        previous = torch.backends.quantized.engine
        torch.backends.quantized.engine = engines[-1]
        if previous != "none":  # which can't be set again
            self.addCleanup(setattr, torch.backends.quantized, "engine", previous)
        model = torch.nn.ModuleDict({
            "linear": torch.nn.Linear(8, 6), "lstm": torch.nn.LSTM(4, 5, 2, bidirectional=True),
            "gru": torch.nn.GRU(3, 4), "cell": torch.nn.LSTMCell(3, 4),
        })
        total = sum(p.numel() for p in model.parameters())
        kinds = {torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU, torch.nn.LSTMCell}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quantized = torch.ao.quantization.quantize_dynamic(model, kinds, dtype=torch.qint8)
            got = self.saved(quantized.state_dict())
        self.assertEqual(value(got, "parameters"), total)
        self.assertGreater(value(got, "precision")["qint8"], total // 2)
        self.assertIn("PyTorch 8-bit", value(got, "quantization"))

    def test_observers_scales_and_zero_points_are_not_parameters(self):
        torch = self.torch
        got = self.saved({
            "conv.weight": torch.zeros(4, 3, 3, 3), "conv.scale": torch.tensor(0.1), "conv.zero_point": torch.tensor(0),
            "conv.activation_post_process.min_val": torch.tensor(0.0),
            "conv.activation_post_process.histogram": torch.zeros(2048),
        })
        self.assertEqual(value(got, "parameters"), 108)

    def test_a_tensor_with_python_attributes(self):
        leaf = self.torch.zeros(8, 8)
        leaf.cloned = True
        self.assertEqual(value(self.saved({"a.weight": leaf}), "parameters"), 64)

    def test_no_count_when_weights_are_left_over(self):
        w = self.torch.zeros(8, 8)
        for content in ({"model": {"a.weight": w}, "discriminator": {"x.weight": w.clone()}},
                        {"a.weight": w, "more": [w.clone()]}):
            got = self.saved(content)
            self.assertNotIn("parameters", got["facts"])
            self.assertIn("aren't counted", value(got, "not_counted"))
            self.assertTrue(all("parameters" not in x for x in layers(got)))
            self.assertIsNone(policy_problem(got))

    def test_what_training_keeps_beside_the_weights_is_not_missed(self):
        torch = self.torch
        w = torch.zeros(8, 8)
        got = self.saved({
            "model": {"net.a.weight": w}, "ema": {"ema_model.net.a.weight": w.clone()},
            "optim_elsewhere": {"state": {0: {"exp_avg": w.clone()}}, "param_groups": []},
            "best_loss": torch.tensor(1.0), "norm_stats": {"action": {"mean": torch.zeros(7)}},
            "callbacks": {"checkpoint": {"best": torch.tensor(1.0)}},
            "loss_weights": torch.ones(9), "state": {"cur_reward_sum": torch.zeros(5)}, "env_state_dict": {"failures": torch.zeros(6)},
        })
        self.assertEqual(value(got, "parameters"), 64)

    def test_weights_frozen_into_torchscript(self):
        torch = self.torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frozen = torch.jit.freeze(torch.jit.script(torch.nn.Sequential(torch.nn.Linear(8, 8)).eval()))
            torch.jit.save(frozen, str(self.dir / "f.pt"))
        with self.assertRaisesRegex(ValueError, "isn't supported yet"):
            describe(self.dir / "f.pt")


class Commands(Temp):
    def run_command(self, *argv):
        parser = argparse.ArgumentParser()
        policy_info.register(parser.add_subparsers())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = policy_info.run(parser.parse_args(["policies", *map(str, argv)]))
        return code, out.getvalue(), err.getvalue()

    def test_errors_are_one_line(self):
        for name in ("m.h5", "m.gguf", "m.tflite"):
            (self.dir / name).write_bytes(b"x")
            code, _, err = self.run_command(self.dir / name, self.dir / name)
            self.assertEqual((code, err.count("\n")), (2, 1))
            self.assertIn("isn't supported. Supported: ONNX", err)

    def test_missing_packages_are_named(self):
        (self.dir / "m.onnx").write_bytes(b"x")
        with mock.patch("importlib.util.find_spec", return_value=None):
            _, _, err = self.run_command(self.dir / "m.onnx", self.dir / "m.onnx")
        self.assertIn("pip install onnx", err)
        model = safetensors(self.dir / "m.safetensors", mlp("actor", 3, 4))
        (self.dir / "a.yaml").write_text("hardware: x")
        with mock.patch("importlib.util.find_spec", return_value=None):
            _, _, err = self.run_command(model, model, "--info", self.dir / "a.yaml", "-")
        self.assertIn("pip install pyyaml", err)

    def test_json_with_add_to_is_refused(self):
        code, _, err = self.run_command("a", "b", "--json", "--add-to", "p.json", "-o", "o.json")
        self.assertEqual(code, 2)
        self.assertIn("--json", err)

    @unittest.skipUnless(has("torch"), "torch")
    def test_typed_steps_over_the_files_own_are_reported(self):
        import torch

        torch.save({"a.weight": torch.zeros(4, 3), "iter": 7}, self.dir / "m.pt")
        (self.dir / "a.json").write_text(json.dumps({"training_steps": 9}))
        code, out, err = self.run_command(self.dir / "m.pt", self.dir / "m.pt", "--info", self.dir / "a.json", "-")
        self.assertEqual(code, 0)
        self.assertIn("The model file says 7 iterations", err)

    def test_add_to_says_which_model_went_where(self):
        model = safetensors(self.dir / "m.safetensors", mlp("actor", 3, 4))
        pair = [{"signals": [], "runs": [{"name": "old"}, {"name": "new"}]}]
        with mock.patch("policydiff.artifacts.read_json", return_value=pair), mock.patch("policydiff.artifacts.validate"):
            code, out, _ = self.run_command(model, model, "--add-to", "p.json", "-o", self.dir / "o.json")
        self.assertEqual(code, 0)
        self.assertIn(f"{model} -> run 'new'", out)


if __name__ == "__main__":
    unittest.main()
