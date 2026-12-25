"""Grouping and matching in the model comparison: each past mistake, then properties on random models."""

import json
import random
import time
import unittest
from collections import Counter

from policydiff.policy_info import ACTS, Tensor, _named_parts, as_text, compare, layer_counts, policy_problem, show_layer


def linear(i, o):
    return {"op": "Linear", "in": i, "out": o, "parameters": i * o + o}


def norm(n):
    return {"op": "Norm", "out": n, "parameters": n}


def act(name="ELU"):
    return {"op": name}


def block(count, *layers):
    return {"op": "Block", "count": count, "layers": list(layers), "parameters": count * sum(x.get("parameters", 0) for x in layers)}


def model(parts, fmt="pytorch", **facts):
    return {"file": "m", "format": fmt, "facts": {"parameters": {"value": 10, "from": "file"}, **{k: {"value": v, "from": "file"} for k, v in facts.items()}},
            "parts": [{"id": k, "layers": v} for k, v in parts.items()]}


def read(*names_and_shapes):
    return [{"id": p.id, "layers": p.layers} for p in _named_parts([Tensor(n, "float32", s) for n, s in names_and_shapes])]


def rows(result, part=0):
    return [(show_layer(r["a"]), show_layer(r["b"]), r["status"]) for r in result["parts"][part]["layers"]]


class Matching(unittest.TestCase):
    camera = [linear(3, 64), norm(64), block(2, linear(64, 64), norm(64)), linear(64, 32), linear(32, 8), norm(8), linear(8, 8), norm(9)]

    def test_one_camera_against_two(self):
        got = compare(model({"rgb": self.camera}), model({"rgb": [block(2, *self.camera)]}))
        self.assertEqual(rows(got), [("1 block of 8 layers", "2 blocks of 8 layers", "changed")])
        self.assertEqual(got["parts"][0]["layers"][0]["note"], "1 vs 2 blocks")

    def test_a_changed_block_shows_its_changed_layers(self):
        a = model({"t": [block(6, norm(8), linear(8, 32), linear(32, 8))]})
        b = model({"t": [block(6, norm(8), linear(8, 64), linear(64, 8))]})
        inner = compare(a, b)["parts"][0]["layers"][0]["layers"]
        self.assertEqual([r["status"] for r in inner], ["same", "changed", "changed"])
        self.assertIn("Linear 8 > 64", as_text(a, b))

    def test_only_the_count_differs(self):
        x = [norm(8), linear(8, 8)]
        got = compare(model({"t": [block(30, *x)]}), model({"t": [block(40, *x)]}))
        self.assertEqual(rows(got), [("30 blocks of 2 layers", "40 blocks of 2 layers", "changed")])
        self.assertIn("changed: 30 vs 40 blocks", as_text(model({"t": [block(30, *x)]}), model({"t": [block(40, *x)]})))

    def test_one_block_added_in_the_middle(self):
        x, y = [norm(8), linear(8, 8)], [norm(8), linear(8, 3), linear(3, 8)]
        got = compare(model({"t": [block(6, *x)]}), model({"t": [block(3, *x), *y, block(3, *x)]}))
        self.assertEqual([r[2] for r in rows(got)], ["same", "only in B", "only in B", "only in B", "same"])

    def test_nested_expert_blocks(self):
        a = model({"m": [block(4, norm(8), block(2, linear(8, 16), linear(16, 8)))]})
        b = model({"m": [block(4, norm(8), block(4, linear(8, 16), linear(16, 8)))]})
        outer = compare(a, b)["parts"][0]["layers"][0]
        self.assertEqual([r.get("note") for r in outer["layers"]], [None, "2 vs 4 blocks"])

    def test_blocks_against_the_same_layers_written_out(self):
        x = [norm(8), linear(8, 16), act(), linear(16, 8)]
        flat = [y for _ in range(3) for y in x]
        got = compare(model({"n": flat}, "onnx"), model({"n": [block(3, *[y for y in x if y["op"] != "ELU"])]}))
        self.assertEqual([r[2] for r in rows(got)], ["same"])
        self.assertEqual(got["parts"][0]["status"], "same")

    def test_identical_layers_pair_first_when_order_is_not_recorded(self):
        by_name, as_run = [linear(8, 32), linear(32, 8), norm(8), linear(8, 24)], [norm(8), linear(8, 24), linear(8, 32), act(), linear(32, 8)]
        got = compare(model({"t": [block(3, *by_name)]}), model({"t": as_run * 3}, "onnx"))
        self.assertEqual(got["parts"][0]["status"], "same")

    def test_activations_a_file_cannot_record(self):
        a = model({"actor": [linear(4, 8), act(), linear(8, 2)]}, "torchscript")
        b = model({"actor": [linear(4, 8), linear(8, 2)]}, "safetensors")
        for x, y in (a, b), (b, a):
            got = compare(x, y)
            self.assertEqual(got["parts"][0]["status"], "same")
            self.assertIn("not recorded", [r[2] for r in rows(got)])
            self.assertEqual(next(f["status"] for f in got["facts"] if f["key"] == "activations"), "not recorded")
        self.assertIn("Not recorded", as_text(a, b))
        self.assertIn("can't be seen", compare(b, b)["notes"][0])
        self.assertEqual(compare(a, a)["notes"], [])

    def test_activations_in_another_order_are_the_same_set(self):
        a = model({"n": [linear(4, 8), act("ELU"), linear(8, 2), act("Tanh")]}, "onnx")
        b = model({"n": [linear(4, 8), act("Tanh"), linear(8, 2), act("ELU")]}, "onnx")
        self.assertEqual(next(f["status"] for f in compare(a, b)["facts"] if f["key"] == "activations"), "same")

    def test_names_count_before_shapes(self):
        a = model({"action_time_mlp_in": [linear(16, 8)], "action_time_mlp_out": [linear(8, 8)]})
        b = model({"time_mlp_in": [linear(8, 8)], "time_mlp_out": [linear(8, 8)]})
        self.assertEqual([(p["a"], p["b"]) for p in compare(a, b)["parts"]],
                         [("action_time_mlp_in", "time_mlp_in"), ("action_time_mlp_out", "time_mlp_out")])

    def test_the_same_part_under_another_prefix(self):
        a = model({"model.down_modules": [linear(28, 64), linear(64, 64)], "x": [norm(3)]})
        b = model({"unet.down_modules": [linear(3, 64), linear(64, 64)], "y": [norm(4), norm(5)]})
        self.assertIn(("model.down_modules", "unet.down_modules"), [(p["a"], p["b"]) for p in compare(a, b)["parts"]])

    def test_the_only_part_left_renamed_and_widened(self):
        a = model({"actor": [linear(48, 256), linear(256, 12)]})
        b = model({"network": [linear(48, 512), act(), linear(512, 12)]}, "onnx")
        self.assertEqual([(p["a"], p["b"], p["status"]) for p in compare(a, b)["parts"]], [("actor", "network", "changed")])
        other = model({"gripper": [linear(4, 8), linear(8, 1)]})
        self.assertEqual(len(compare(a, other)["parts"]), 2)

    def test_a_repeating_pattern_is_grouped_and_empty_rows_go(self):
        names = [(f"expert.layers.{i}.{n}.weight", (4, 8 + 8 * (i % 2))) for i in range(8) for n in ("q", "k")]
        parts = read(*names, ("expert._dummy_variable", (0,)), ("mask._dummy_variable", (0,)))
        self.assertEqual([p["id"] for p in parts], ["layers"])
        self.assertEqual([show_layer(x) for x in parts[0]["layers"]], ["4 blocks of 4 layers"])

    def test_an_adapter_keeps_the_names_of_its_base(self):
        parts = read(*[(f"base_model.model.{top}.{n}.lora_{s}.weight", (4, 4)) for top, ns in (("language", ("model.q", "head")), ("projector", ("fc1", "fc2")))
                       for n in ns for s in "AB"])
        self.assertEqual([p["id"] for p in parts], ["language", "projector"])

    def test_quantization_and_adapter_facts(self):
        a = model({"n": [{"op": "LoRA", "in": 960, "out": 720, "rank": 16, "parameters": 27}]}, adapter="LoRA, rank 16")
        b = model({"n": [linear(960, 720)]}, quantization="GPTQ 4-bit")
        b["facts"]["parameters"]["value"] = 999
        self.assertIsNone(policy_problem(a))
        text = as_text(a, b)
        for want in "one is an adapter", "Adapter", "Quantization", "LoRA 960 > 720, rank 16":
            self.assertIn(want, text)
        self.assertNotIn("times", text)
        self.assertEqual([r[2] for r in rows(compare(a, b))], ["added"])
        self.assertIn("added by the adapter", text)

    def test_no_sizes_are_compared_with_an_adapter(self):
        a = model({"n": [{"op": "LoRA", "in": 8, "out": 8, "rank": 4, "parameters": 64}]}, adapter="LoRA, rank 4")
        b = model({"n": [linear(8, 8)]})
        for side, size in ((a, 100), (b, 9000)):
            side["facts"]["file_size"] = {"value": size, "from": "file"}
        for x, y in ((a, b), (b, a)):
            got = compare(x, y)
            self.assertEqual({f["key"]: f.get("note") for f in got["facts"]}["file_size"], "one is an adapter")
            self.assertEqual(got["parts"][0]["status"], "added")
            self.assertNotRegex(as_text(x, y), r"[-+]\d+%|times")
        other = model({"n": [{"op": "LoRA", "in": 8, "out": 8, "rank": 8, "parameters": 128}]}, adapter="LoRA, rank 8")
        other["facts"]["parameters"]["value"] = 200
        self.assertEqual({f["key"]: f.get("note") for f in compare(a, other)["facts"]}["parameters"], "both are adapters")

    def test_the_same_layers_grouped_differently(self):
        one, two = linear(48, 64), linear(64, 12)
        a, b = model({"encoder": [one], "head": [two]}), model({"net": [one, {"op": "ReLU"}, two]})
        a["format"], b["format"] = "pytorch", "onnx"
        got = compare(a, b)
        self.assertEqual(got["regrouped"], 2)
        self.assertEqual(layer_counts(got, ["A", "B"]),
                         "Layers: the same 2 in both, grouped or ordered differently · 1 activation not recorded")
        self.assertIn("grouped or ordered differently", got["notes"][0])
        # One layer that really differs, and nothing is claimed.
        self.assertEqual(compare(a, model({"net": [one, linear(64, 13)]}))["regrouped"], 0)
        self.assertEqual(compare(a, a)["regrouped"], 0)

    def test_an_actor_and_critic_that_swapped_sizes_differ(self):
        wide, thin = [linear(48, 512), linear(512, 32)], [linear(48, 128), linear(128, 32)]
        got = compare(model({"actor": wide, "critic": thin}), model({"actor": thin, "critic": wide}))
        self.assertEqual(got["regrouped"], 0)
        self.assertEqual(layer_counts(got, ["A", "B"]), "Layers: 4 changed")
        deep = compare(model({"x": [linear(8, 8)] * 4, "y": [linear(8, 8)] * 2}), model({"x": [linear(8, 8)] * 2, "y": [linear(8, 8)] * 4}))
        self.assertEqual(deep["regrouped"], 0)

    def test_nothing_is_called_missing_when_weights_cannot_be_read(self):
        a, b = model({"actor": [linear(48, 64), linear(64, 12)]}), model({"actor": [linear(48, 64)]})
        del b["facts"]["parameters"], b["parts"][0]["layers"][0]["parameters"]
        b["facts"]["not_counted"] = {"value": "some stored weights can't be read", "from": "file"}
        for x, y in ((a, b), (b, a)):
            got = compare(x, y)
            self.assertEqual(got["parts"][0]["layers"][0]["status"], "same")  # it doesn't say its size, that is all
            self.assertNotIn("only in", layer_counts(got, ["A", "B"]))
            self.assertTrue(any("may be in both" in n for n in got["notes"]))

    def test_an_adapter_is_matched_to_the_part_its_layers_fit(self):
        lora = {"op": "LoRA", "name": "q_proj", "in": 20, "out": 20, "rank": 8, "parameters": 320}
        whole = model({"language_model": [block(2, linear(20, 20), linear(20, 20))], "vision_tower": [linear(10, 40)]})
        adapter = model({"layers": [block(2, lora)]}, adapter="LoRA, rank 8")
        for x, y, side in ((whole, adapter, "a"), (adapter, whole, "b")):
            found = {p[side]: p["status"] for p in compare(x, y)["parts"]}
            self.assertEqual(found["language_model"], "added")
        # Two parts that it fits equally well: no guess.
        twins = model({"left": [linear(20, 20)] * 2, "right": [linear(20, 20)] * 2})
        self.assertNotIn("added", [p["status"] for p in compare(twins, adapter)["parts"]])

    def test_adapters_for_different_layers_differ(self):
        def adapter(name):
            return model({"n": [{"op": "LoRA", "name": name, "in": 8, "out": 8, "rank": 4, "parameters": 64}]}, adapter="LoRA, rank 4")

        self.assertEqual([r[2] for r in rows(compare(adapter("q_proj"), adapter("v_proj")))], ["changed"])
        self.assertEqual([r[2] for r in rows(compare(adapter("q_proj"), adapter("q_proj")))], ["same"])

    def test_a_weight_that_may_be_stored_twice(self):
        head, table = linear(8, 90), {"op": "Embedding", "in": 90, "out": 8, "parameters": 720}
        got = compare(model({"m": [head, table]}), model({"m": [head]}))
        self.assertIn("can't tell", got["notes"][0])

    def test_hostile_counts(self):
        deep = {"op": "Block", "count": 10**12, "layers": []}
        for _ in range(15):
            deep = {"op": "Block", "count": 10**12, "layers": [deep]}
        start = time.time()
        compare(model({"n": [deep, linear(2, 2)]}), model({"n": [block(10**15, linear(2, 2))]}))
        self.assertLess(time.time() - start, 2)


R = random.Random(3)


def random_layers(sizes=(4, 8), quiet=True):
    def one():
        a, b = R.choice(sizes), R.choice(sizes)
        return R.choice([linear(a, b), norm(a)] + ([] if quiet else [act(), act("Tanh")]))

    out = []
    for _ in range(R.randint(1, 5)):
        if R.random() < .4:
            b = block(R.choice([1, 2, 3, 6]), *[one() for _ in range(R.randint(1, 3))])
            out += b["layers"] * b["count"] if R.random() < .4 else [b]
        else:
            out.append(one())
    return out


def random_model(quiet=True):
    names = R.sample(["actor", "critic", "mlp_in", "mlp_out", "model.down", "unet.down", "vision"], R.randint(1, 3))
    return model({n: random_layers(quiet=quiet) for n in names}, "pytorch" if quiet else "onnx")


def written_out(layers, times=1):
    """Every layer of a list, blocks multiplied out."""
    total = Counter()
    for x in layers:
        if x["op"] == "Block":
            total += written_out(x["layers"], times * x["count"])
        else:
            total[json.dumps(x, sort_keys=True)] += times
    return total


def shape_of(result, flip):
    """A result with its row order and, if asked, its sides taken out."""
    swap = {"only in A": "only in B", "only in B": "only in A"} if flip else {}

    def side(r):
        return (r["b"], r["a"]) if flip else (r["a"], r["b"])

    def note(text):
        if flip and text:
            m, _, n, unit = text.split()
            return f"{n} vs {m} {unit}"
        return text

    def rows(layers):
        return sorted(json.dumps([side(r), swap.get(r["status"], r["status"]), note(r.get("note")), rows(r.get("layers", []))], sort_keys=True) for r in layers)

    return sorted(json.dumps([side(p), swap.get(p["status"], p["status"]), rows(p["layers"])]) for p in result["parts"])


class Properties(unittest.TestCase):
    def test_swapping_mirrors_and_every_layer_appears_once(self):
        for n in range(4000):
            quiet = n % 2 == 0
            a, b = random_model(quiet), random_model(quiet)
            got = compare(a, b)
            self.assertEqual(shape_of(got, False), shape_of(compare(b, a), True), (a, b))
            for k, m in (("a", a), ("b", b)):
                seen = Counter()
                for part in got["parts"]:
                    seen += written_out([r[k] for r in part["layers"] if r[k]])
                want = written_out([x for p in m["parts"] for x in p["layers"]])
                self.assertEqual(seen, want, (a, b))

    def test_a_model_is_the_same_as_itself(self):
        for n in range(200):
            a = random_model(n % 2 == 0)
            self.assertEqual({p["status"] for p in compare(a, a)["parts"]}, {"same"}, a)

    def test_unrelated_networks_stay_mostly_unpaired(self):
        paired = 0
        for _ in range(300):
            a = model({n: random_layers((16, 32, 64)) for n in ("left", "gripper")})
            b = model({n: random_layers((100, 200, 300)) for n in ("depth", "language")})
            paired += sum(p["a"] is not None and p["b"] is not None for p in compare(a, b)["parts"])
        self.assertLess(paired, 60)

    def test_big_models_are_fast(self):
        a = model({"m": [y for i in range(60) for y in (block(1, *[linear(64 + i, 8)] * 6), norm(8))]})
        b = model({"m": [block(40, linear(64, 8), norm(8), block(64, linear(8, 8), linear(8, 9)))]})
        start = time.time()
        compare(a, b)
        self.assertLess(time.time() - start, 3)


if __name__ == "__main__":
    unittest.main()
