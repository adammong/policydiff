"""Write random pairs of models with the Python comparison's answers, for t18.mjs to check the page against."""
import json, random, sys

from policydiff.policy_info import compare, policy_problem, show_fact

R = random.Random(7)


def rows(layers):
    return [[r["status"], r.get("note"), r["a"], r["b"], rows(r.get("layers", []))] for r in layers]


def layer():
    a, b = R.choice([4, 8, 16]), R.choice([4, 8, 16])
    return R.choice([
        {"op": "Linear", "in": a, "out": b, "parameters": a * b + b}, {"op": R.choice(["ELU", "ReLU"])}, {"op": "Norm", "out": a, "parameters": a},
        {"op": "Block", "count": R.choice([2, 3]), "parameters": 8 * a, "layers": [{"op": "Linear", "in": a, "out": 4, "parameters": 4 * a}, {"op": "Tanh"}]},
        {"op": "Weights", "name": R.choice("xy"), "shape": [a, 2], "parameters": 2 * a}])


def block(a):
    inner = R.choice([[{"op": "Linear", "in": a, "out": 4, "parameters": 4 * a}, {"op": "Tanh"}],
                      [{"op": "Linear", "in": a, "out": 4, "parameters": 4 * a}],
                      [{"op": "Linear", "in": a, "out": 4, "parameters": 4 * a}, {"op": "ELU"}, {"op": "Norm", "out": 4, "parameters": 4}],
                      [{"op": "Block", "count": 2, "parameters": 2 * a, "layers": [{"op": "Linear", "in": a, "out": 1, "parameters": a}]}, {"op": "Norm", "out": a, "parameters": a}]])
    n = R.choice([1, 2, 3, 6])
    return {"op": "Block", "count": n, "parameters": n * sum(x.get("parameters", 0) for x in inner), "layers": inner}


def layers():
    """A list with blocks, and the same layers written out, so that folding and splitting get used."""
    out = []
    for _ in range(R.randint(1, 5)):
        if R.random() < .4:
            b = block(R.choice([4, 8]))
            out += b["layers"] * b["count"] if R.random() < .4 else [b]
        else:
            out.append(layer())
    return out


def name():
    return R.choice(["", "model.", "unet."]) + R.choice(["actor", "encoder", "mlp_in", "mlp_out", "time_mlp_in", "down_modules", "network"])


def model():
    if R.random() < .5:
        ids = list(dict.fromkeys(name() for _ in range(R.randint(1, 3))))
        parts = [{"id": i, "layers": layers()} for i in ids]
        facts = {"parameters": {"value": R.choice([5, 90]), "from": "file"}}
        if R.random() < .3:
            facts["adapter"] = {"value": "LoRA, rank 16", "from": "file"}
            parts[0]["layers"].append({"op": "LoRA", "in": R.choice([4, 8]), "out": R.choice([4, 8]), "rank": 16, "parameters": 64})
        if R.random() < .2:
            facts["activations"] = {"value": R.choice(["ELU, Tanh", "Tanh, ELU", "ELU"]), "from": "you"}
        if R.random() < .3:  # one weight stored twice, or not
            parts[0]["layers"] += [{"op": "Linear", "in": 8, "out": 90, "parameters": 720}] + [{"op": "Embedding", "in": 90, "out": 8, "parameters": 720}] * R.randint(0, 1)
        return {"file": "m", "format": R.choice(["onnx", "pytorch", "safetensors", "torchscript"]), "facts": facts, "parts": parts}
    ids = R.sample(["actor", "encoder", "pi", "critic", "vision"], R.randint(1, 4))
    parts = [{"id": i, "layers": [layer() for _ in range(R.randint(1, 7))], **({"inputs": R.choice([["input"], [ids[0]]])} if R.random() < .5 else {})} for i in ids]
    n = R.choice([5, 90, 12345, 3_616_757_520])
    facts = {"parameters": {"value": n, "from": "file"}, "precision": {"value": R.choice([{"float32": n}, {"float32": 1, "bfloat16": 3}, {"bfloat16": 9, "float32": 9}, {"float32": 9, "bfloat16": 9}, {"float32": 1, "float16": 199}, {"float32": 1, "float16": 1000}]), "from": "file"}, "file_size": {"value": n, "from": "file"}}
    if R.random() < .5:
        facts["training_steps"] = {"value": R.choice([1500, 2e6]), "unit": R.choice(["iterations", "epochs", ""]), "from": "you"}
    if R.random() < .5:
        facts["learning_rate"] = {"value": R.choice([1e-7, 3e-4, 0.00125, 1234.5, 0]), "from": "you"}
    if R.random() < .5:
        facts["dataset"] = {"value": R.choice(["walks", "runs"]), "from": "you"}
    return {"file": "m", "format": "f", "facts": facts, "parts": parts, **({"output": R.choice(ids)} if R.random() < .5 else {})}


cases = []
for _ in range(1200):
    a, b = model(), model()
    assert not policy_problem(a) and not policy_problem(b)
    c = compare(a, b)
    cases.append({"a": a, "b": b, "facts": [[f["key"], f["status"]] for f in c["facts"]],
                  "text": [show_fact(f["key"], f["a"] and {**f["a"], "from": ""}) for f in c["facts"]],
                  "parts": [[p["a"], p["b"], p["status"], p["inputs_differ"], rows(p["layers"])] for p in c["parts"]],
                  "notes": c["notes"], "factNotes": [f.get("note") for f in c["facts"]]})
json.dump(cases, open(sys.argv[1], "w"))
