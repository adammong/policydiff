"""Write random pairs of models with the Python comparison's answers, for t18.mjs to check the page against."""
import json, random, sys

from policydiff.policy_info import compare, layer_counts, policy_problem, show_fact, summary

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


def extras(m):
    """Jobs and config facts, so that the summary sentences get every branch."""
    facts = m["facts"]
    if R.random() < .05:
        facts.pop("parameters", None)
    elif R.random() < .06:  # some weights can't be read
        facts.pop("parameters", None)
        facts[R.choice(["not_counted", "quantization"])] = {"value": "4-bit, so parameters aren't counted", "from": "file"}
        m["parts"] = json.loads(json.dumps(m["parts"]))
        for x in (x for p in m["parts"] for x in p["layers"]):
            if x["op"] != "Block":
                x.pop("parameters", None)
    n = facts.get("parameters", {}).get("value")
    if n and "adapter" not in facts and R.random() < .7:
        jobs = R.sample(["vision", "language", "world", "action", "unlabelled"], R.randint(1, 5))
        jobs += R.choice([[], [jobs[0]]])
        cuts = sorted(R.choice([R.randint(0, n), n // 2, n // 100]) for _ in jobs[1:])
        got = {}
        for j, lo, hi in zip(jobs, [0, *cuts], [*cuts, n]):
            key = j, R.choice(["file", "file", "you"])
            got[key] = got.get(key, 0) + hi - lo
        m["roles"] = [{"role": j, "parameters": v, "from": source} for (j, source), v in got.items() if v]
    for key, values in (("policy_type", ["act", "pi05"]), ("state_size", [6, 8, 14, "8"]), ("action_size", [6, 7]), ("action_chunk", [50, 100]),
                        ("cameras", ["top (3 x 96 x 96)", "wrist (3 x 96 x 96)", "a (3 x 4 x 4), b (3 x 4 x 4)", "two"])):
        if R.random() < .4:
            facts[key] = {"value": R.choice(values), "from": R.choice(["config", "config", "you", "file"])}
    for key in ("inputs", "outputs"):
        if R.random() < .4:
            facts[key] = {"value": R.choice([4, 45, 270]), "from": "file"}
    return m


def stack():
    """A small control policy: a plain stack of linear layers."""
    w = [R.choice([4, 45, 64, 270])] + [R.choice([12, 64, 128]) for _ in range(R.randint(1, 4))]
    layers = [x for i, o in zip(w, w[1:]) for x in ({"op": "Linear", "in": i, "out": o, "parameters": i * o + o}, {"op": "ELU"})]
    n = sum(x.get("parameters", 0) for x in layers)
    return {"file": "m", "format": R.choice(["onnx", "pytorch"]), "facts": {"parameters": {"value": n, "from": "file"}},
            "parts": [{"id": R.choice(["actor", "network"]), "layers": layers}]}


def split():
    """A plain stack cut into several parts, or the same layers grouped another way, for widths and regrouping."""
    m = stack()
    layers, ids = m["parts"][0]["layers"], ["encoder", "body", "head", "other"]
    cuts = sorted(R.sample(range(1, len(layers)), min(R.randint(1, 3), len(layers) - 1))) if len(layers) > 1 else []
    parts = [{"id": i, "layers": layers[lo:hi]} for i, lo, hi in zip(ids, [0, *cuts], [*cuts, len(layers)])]
    if m["format"] == "onnx":
        for before, part in zip([{"id": "input"}, *parts], parts):
            part["inputs"] = [before["id"]] if R.random() < .9 else [before["id"], "input"]
        m["output"] = parts[-1]["id"]
    if R.random() < .3:
        parts.append({"id": "critic", "layers": [layer()]})
        m["facts"]["parameters"]["value"] += parts[-1]["layers"][0].get("parameters", 0)
    m["parts"] = parts
    if R.random() < .5:
        m["facts"]["training_steps"] = {"value": R.choice([0, 1000]), "unit": R.choice(["steps", "epochs"]), "from": "file"}
    return m


def model():
    if R.random() < .15:
        return extras(split())
    return extras(stack() if R.random() < .2 else plain_model())


def plain_model():
    if R.random() < .5:
        ids = list(dict.fromkeys(name() for _ in range(R.randint(1, 3))))
        parts = [{"id": i, "layers": layers()} for i in ids]
        facts = {"parameters": {"value": R.choice([5, 90]), "from": "file"}}
        if R.random() < .3:
            facts["adapter"] = {"value": "LoRA, rank 16", "from": "file"}
            for part in R.sample(parts, R.randint(1, len(parts))):
                part["layers"] = R.choice([[], part["layers"]]) + [
                    {"op": "LoRA", "in": R.choice([4, 8]), "out": R.choice([4, 8]), "rank": 16, "parameters": 64, **R.choice([{}, {"name": R.choice("qv")}])}
                    for _ in range(R.randint(1, 2))]
        if R.random() < .2:
            facts["activations"] = {"value": R.choice(["ELU, Tanh", "Tanh, ELU", "ELU"]), "from": "you"}
        if R.random() < .3:  # one weight stored twice, or not
            parts[0]["layers"] += [{"op": "Linear", "in": 8, "out": 90, "parameters": 720}] + [{"op": "Embedding", "in": 90, "out": 8, "parameters": 720}] * R.randint(0, 1)
        return {"file": "m", "format": R.choice(["onnx", "pytorch", "safetensors", "torchscript"]), "facts": facts, "parts": parts}
    ids = R.sample(["actor", "encoder", "pi", "critic", "vision"], R.randint(1, 4))
    parts = [{"id": i, "layers": [layer() for _ in range(R.randint(1, 7))], **({"inputs": R.choice([["input"], [ids[0]]])} if R.random() < .5 else {})} for i in ids]
    n = R.choice([5, 90, 12345, 18_000_001, 18_000_002, 449_250_000, 3_616_757_520])
    facts = {"parameters": {"value": n, "from": "file"}, "precision": {"value": R.choice([{"float32": n}, {"float32": 1, "bfloat16": 3}, {"bfloat16": 9, "float32": 9}, {"float32": 9, "bfloat16": 9}, {"float32": 1, "float16": 199}, {"float32": 1, "float16": 1000}]), "from": "file"}, "file_size": {"value": n, "from": "file"}}
    if R.random() < .5:
        facts["training_steps"] = {"value": R.choice([1500, 2e6]), "unit": R.choice(["iterations", "epochs", ""]), "from": "you"}
    if R.random() < .5:
        facts["learning_rate"] = {"value": R.choice([1e-7, 3e-4, 0.00125, 1234.5, 0]), "from": "you"}
    if R.random() < .5:
        facts["dataset"] = {"value": R.choice(["walks", "runs"]), "from": "you"}
    return {"file": "m", "format": "f", "facts": facts, "parts": parts, **({"output": R.choice(ids)} if R.random() < .5 else {})}


def regroup(a):
    """The same layers under one part, in swapped parts, or one with the last part left out."""
    b = json.loads(json.dumps(a))
    if R.random() < .3 and len(b["parts"]) > 1:
        x, y = b["parts"][:2]
        x["layers"], y["layers"] = y["layers"], x["layers"]
    elif R.random() < .5:
        b["parts"] = [{"id": "net", "layers": [x for p in b["parts"] for x in p["layers"]]}]
    elif len(b["parts"]) > 1:
        last = b["parts"].pop()
        if "parameters" in b["facts"]:
            left = b["facts"]["parameters"]["value"] - sum(x.get("parameters", 0) for x in last["layers"])
            b["facts"]["parameters"]["value"] = max(left, 0)
    b.pop("output", None)
    b.pop("roles", None)
    return b


cases = []
for i in range(1200):
    a = model()
    b = regroup(a) if i % 6 == 0 else model()
    assert not policy_problem(a) and not policy_problem(b)
    c = compare(a, b)
    cases.append({"a": a, "b": b, "facts": [[f["key"], f["status"]] for f in c["facts"]],
                  "text": [show_fact(f["key"], f["a"] and {**f["a"], "from": ""}) for f in c["facts"]],
                  "parts": [[p["a"], p["b"], p["status"], p["inputs_differ"], rows(p["layers"])] for p in c["parts"]],
                  "notes": c["notes"], "factNotes": [f.get("note") for f in c["facts"]],
                  "summary": summary(a, b, ["A1", "B2"]), "one": [summary(a, None, ["A1", "B2"]), summary(None, b, ["A1", "B2"])],
                  "counts": layer_counts(c, ["A1", "B2"])})
json.dump(cases, open(sys.argv[1], "w"))
