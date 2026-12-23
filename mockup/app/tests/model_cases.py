"""Write random pairs of models with the Python comparison's answers, for t18.mjs to check the page against."""
import json, random, sys

from policydiff.policy_info import compare, policy_problem, show_fact

R = random.Random(7)


def layer():
    a, b = R.choice([4, 8, 16]), R.choice([4, 8, 16])
    return R.choice([
        {"op": "Linear", "in": a, "out": b, "parameters": a * b + b}, {"op": R.choice(["ELU", "ReLU"])}, {"op": "Norm", "out": a, "parameters": a},
        {"op": "Block", "count": R.choice([2, 3]), "parameters": 8 * a, "layers": [{"op": "Linear", "in": a, "out": 4, "parameters": 4 * a}, {"op": "Tanh"}]},
        {"op": "Weights", "name": R.choice("xy"), "shape": [a, 2], "parameters": 2 * a}])


def model():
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
for _ in range(400):
    a, b = model(), model()
    assert not policy_problem(a) and not policy_problem(b)
    c = compare(a, b)
    cases.append({"a": a, "b": b, "facts": [[f["key"], f["status"]] for f in c["facts"]],
                  "text": [show_fact(f["key"], f["a"] and {**f["a"], "from": ""}) for f in c["facts"]],
                  "parts": [[p["a"], p["b"], p["status"], p["inputs_differ"], [r["status"] for r in p["layers"]]] for p in c["parts"]]})
json.dump(cases, open(sys.argv[1], "w"))
