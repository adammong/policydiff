import random
import re
import unittest

from policydiff.policy_info import JOBS, as_text, compare, layer_counts, show_fact, summary

N = ["Alpha", "Beta"]


def model(n=None, roles=None, facts=None, layers=(), **extra):
    facts = {k: {"value": v, "from": "config"} for k, v in (facts or {}).items()}
    if n is not None:
        facts["parameters"] = {"value": n, "from": "file"}
    out = {"file": "m.pt", "format": "pytorch", "facts": facts, "parts": [{"id": "net", "layers": list(layers)}], **extra}
    if roles:
        out["roles"] = [{"role": r, "parameters": p, "from": "file"} for r, p in roles.items() if p]
        out["facts"]["parameters"] = {"value": sum(roles.values()), "from": "file"}
    return out


def lin(i, o):
    return {"op": "Linear", "in": i, "out": o, "parameters": i * o + o}


def mirrored(lines):
    """What swapping the models should give: the names trade places, and so do the sides of "x vs y" set-up values."""
    lines = [line.replace("Alpha", "\0").replace("Beta", "Alpha").replace("\0", "Beta") for line in lines]
    return [re.sub(r"(size: )(\d+) vs (\d+)", r"\1\3 vs \2", line) for line in lines]


class SummaryTest(unittest.TestCase):
    def test_size_jobs_and_shares(self):
        small = model(roles={"vision": 86, "language": 252, "action": 100, "unlabelled": 12},
                      facts={"action_size": 7, "cameras": "a (3 x 4 x 4), b (3 x 4 x 4)"})
        big = model(roles={"vision": 400, "language": 2500, "action": 700},
                    facts={"action_size": 6, "cameras": "a (3 x 4 x 4), b (3 x 4 x 4), c (3 x 4 x 4)"})
        self.assertEqual(summary(small, big, N), [
            "Beta is 8 times as large. Both have vision, language and action parts. Language is a larger share of Beta (69% vs 56%).",
            "Image inputs: 2 vs 3. Action size: 7 vs 6.",
        ])

    def test_unlabelled_blocks_share_claims(self):
        a = model(roles={"vision": 10, "language": 90})
        b = model(roles={"vision": 40, "language": 10, "unlabelled": 50})
        self.assertIn("50% of Beta isn’t labelled in the file, so shares aren’t compared.", summary(a, b, N)[0])
        # 15% unlabelled could hide a 10 point gap, so it isn't called larger.
        c = model(roles={"vision": 20, "language": 65, "unlabelled": 15})
        d = model(roles={"vision": 30, "language": 70})
        self.assertNotIn("larger share", summary(c, d, N)[0])
        self.assertIn("Nothing in either file is labelled by job.",
                      summary(model(roles={"unlabelled": 5}), model(roles={"unlabelled": 9}), N)[0])
        self.assertIn("Only Beta has parts labelled action.",
                      summary(a, model(roles={"vision": 10, "language": 80, "action": 10}), N)[0])

    def test_one_side_adapters_unknown_and_identical(self):
        m = model(roles={"vision": 3, "action": 1})
        self.assertEqual(summary(m, None, N), ["Alpha has 4 parameters. It has vision and action parts.".replace("It", "Alpha")])
        self.assertEqual(summary(None, None, N), [])
        lora = model(100, facts={"adapter": "LoRA, rank 4"})
        self.assertTrue(summary(lora, m, N)[0].startswith("Alpha’s file is an adapter"))
        self.assertEqual(summary(model(), model(), N), ["Neither size is known."])
        self.assertEqual(summary(model(), model(7), N)[0], "Beta has 7 parameters; Alpha’s size isn’t known.")
        self.assertEqual(summary(m, m, N), ["Both have 4 parameters. Both have vision and action parts."])

    def test_control_policies_say_their_widths(self):
        a = model(5000, layers=[lin(270, 128), {"op": "ELU"}, lin(128, 64), lin(64, 19)], facts={"inputs": 270, "outputs": 19})
        b = model(9000, layers=[lin(45, 512), lin(512, 12)], facts={"inputs": 45, "outputs": 12})
        self.assertEqual(summary(a, b, N)[1], "Inputs: 270 vs 45. Outputs: 19 vs 12. Layer widths: 270 → 128 → 64 → 19 vs 45 → 512 → 12.")
        # Square layers in a file of names and sizes may not run one after another.
        c = model(1, layers=[lin(64, 64), lin(64, 64)])
        self.assertNotIn("widths", " ".join(summary(c, c, N)))

    def test_values_that_read_alike_are_not_compared(self):
        self.assertEqual(len(summary(model(5, facts={"state_size": 7}), model(5, facts={"state_size": "7"}), N)), 1)

    def test_bad_roles_are_ignored(self):
        bad = model(10)
        bad["roles"] = [{"role": "vision", "parameters": 3, "from": "file"}]  # doesn't add up
        self.assertEqual(summary(bad, None, N), ["Alpha has 10 parameters."])

    def test_random_pairs_are_true_and_mirrored(self):
        r = random.Random(3)

        def pick():
            roles = {j: r.choice([0, 1, 7, 1000, 10**6, 10**9]) for j in r.sample(list(JOBS), r.randint(1, 5))}
            facts = {k: r.choice([2, 6, 7]) for k in ("state_size", "action_size") if r.random() < 0.5}
            n = r.choice([None, 1, 999_999, 3 * 10**9])
            return model(roles=roles if sum(roles.values()) else None, facts=facts) if r.random() < 0.8 else model(n, facts=facts)

        for _ in range(3000):
            a, b = pick(), pick()
            lines = summary(a, b, N)
            text = " ".join(lines)
            self.assertNotRegex(text, r"undefined|NaN|None|(?<![\d.<>])0%")
            for x, y in re.findall(r"([\w.<>%,]+) vs ([\w.<>%,]+)", text):
                self.assertNotEqual(x.rstrip("."), y.rstrip("."), text)
            self.assertEqual(sorted(mirrored(summary(b, a, N))), sorted(lines))
            shares = {f"{p}" for side in (a, b) for p in re.findall(r"\d+%", " ".join(
                show_fact("precision", {"value": {x["role"]: x["parameters"], "rest": side["facts"]["parameters"]["value"] - x["parameters"]},
                                        "from": "file"}) for x in side.get("roles", [])))}
            for p in re.findall(r"\((\d+%) vs (\d+%)\)", text):
                self.assertLessEqual(set(p), shares, text)
            sizes = [s["facts"].get("parameters", {}).get("value") for s in (a, b)]
            for times in re.findall(r"is ([\d.,]+) times as large", text):
                self.assertAlmostEqual(float(times.replace(",", "")) / (max(sizes) / min(sizes)), 1, delta=0.03)
            for percent in re.findall(r"is (\d+)% larger", text):
                self.assertLessEqual(abs(int(percent) - (max(sizes) / min(sizes) - 1) * 100), 0.5)
            for label, x, y in re.findall(r"(State|Action) size: (\d+) vs (\d+)", text):
                key = f"{label.lower()}_size"
                self.assertEqual((int(x), int(y)), (a["facts"][key]["value"], b["facts"][key]["value"]))


class CarefulTest(unittest.TestCase):
    def test_widths_are_of_the_whole_model_or_not_given(self):
        def chained(*sizes):
            parts = [{"id": f"p{i}", "inputs": [f"p{i - 1}" if i else "input"], "layers": [lin(x, y)]}
                     for i, (x, y) in enumerate(zip(sizes, sizes[1:]))]
            return {**model(9), "format": "onnx", "parts": parts, "output": f"p{len(sizes) - 2}"}

        small, big = chained(10, 64, 32, 4), chained(48, 512, 32, 4)
        self.assertEqual(summary(small, big, N)[1], "Layer widths: 10 → 64 → 32 → 4 vs 48 → 512 → 32 → 4.")
        branch = chained(10, 64, 32, 4)
        branch["parts"][2]["inputs"] = ["p1", "input"]  # an estimator or a skip that joins later
        self.assertEqual(summary(branch, None, N), ["Alpha has 9 parameters."])
        unordered = {**chained(10, 64, 4), "format": "pytorch"}
        self.assertNotIn("widths", " ".join(summary(unordered, unordered, N)))

    def test_typed_labels_are_marked(self):
        a, b = model(roles={"vision": 50, "action": 50}), model(roles={"vision": 20, "action": 80})
        a["roles"][1]["from"] = "you"
        self.assertEqual(summary(a, b, N)[0], "Both have 100 parameters. Both have vision and action (partly typed in) parts. "
                         "Vision is a larger share of Alpha (50% vs 20%, counting typed-in labels).")
        a = model(roles={"vision": 50, "unlabelled": 50})
        a["roles"][1]["from"] = "you"
        self.assertIn("Some labels in Alpha were typed in.", summary(a, b, N)[0])

    def test_tiny_and_unlabelled_jobs_make_no_claims(self):
        a, b = model(roles={"vision": 500, "action": 1}), model(roles={"vision": 500})
        self.assertNotIn("action", summary(a, b, N)[0])
        a, c = model(roles={"vision": 50, "action": 50}), model(roles={"vision": 5, "unlabelled": 95})
        self.assertIn("Alpha has parts labelled action; Beta may have them too, as 95% of it isn’t labelled. "
                      "So shares aren’t compared.", summary(a, c, N)[0])

    def test_parts_only_one_file_holds(self):
        def policy(*sizes):
            parts = [{"id": i, "layers": [{"op": "Linear", "parameters": n}]} for i, n in sizes]
            return {**model(sum(n for _, n in sizes)), "parts": parts}

        full, export = policy(("actor", 100), ("critic", 90)), policy(("actor", 100))
        self.assertIn("Most of the difference is in parts only Alpha holds: critic.", summary(full, export, N)[0])
        self.assertNotIn("Most of", summary(full, policy(("actor", 99)), N)[0])
        self.assertNotIn("Most of", summary(full, policy(("net", 30), ("aux", 70)), N)[0])

    def test_steps_singulars_and_round_millions(self):
        a, b = model(1, facts={"inputs": 1}), model(999_999_999, facts={"inputs": 1})
        for side, steps in ((a, 0), (b, 1000)):
            side["facts"]["training_steps"] = {"value": steps, "unit": "steps", "from": "file"}
        self.assertEqual(summary(a, b, N), ["Beta is 1 billion times as large.", "Training steps: 0 steps vs 1,000 steps. Both take 1 input."])
        self.assertEqual(summary(a, None, N)[0], "Alpha has 1 parameter.")
        self.assertEqual(summary(b, None, N)[0], "Alpha has 1B parameters.")
        self.assertEqual(summary(model(999_999), None, N)[0], "Alpha has 1M parameters.")


class TerminalTest(unittest.TestCase):
    def test_summary_counts_jobs_and_sources(self):
        a = model(roles={"vision": 30, "unlabelled": 10}, facts={"cameras": ", ".join(f"camera{i} (3 x 256 x 256)" for i in range(4))},
                  layers=[lin(4, 8), lin(8, 2)])
        b = model(roles={"vision": 60, "unlabelled": 20}, layers=[lin(4, 8), lin(8, 3)])
        b["file"] = "n.pt"
        text = as_text(a, b)
        self.assertTrue(text.startswith("n.pt is 2 times as large."), text[:80])
        self.assertIn("Layers: 1 same · 1 changed", text)
        self.assertIn("(config)", text)
        self.assertRegex(text, r"Vision +75%, 30 +75%, 60")
        self.assertEqual(layer_counts(compare(a, b), ["x", "y"]), "Layers: 1 same · 1 changed")
        self.assertLess(max(map(len, text.splitlines())), 140)

    def test_file_sizes_round_as_the_page_does(self):
        self.assertEqual(show_fact("file_size", {"value": 449_250_000, "from": "file"}), "449.3 MB")


class Printed(unittest.TestCase):
    def policy(self, name="model.safetensors", part="net"):
        return {"file": name, "format": "safetensors", "facts": {"parameters": {"value": 4, "from": "file"}},
                "parts": [{"id": part, "layers": [{"op": "Linear", "in": 2, "out": 2, "parameters": 4}]}]}

    def test_files_of_one_name_are_called_by_their_folder(self):
        text = as_text(self.policy(), self.policy(), ["runs/old/model.safetensors", "runs/new/model.safetensors"])
        self.assertRegex(text, r"\n +old +new\n")
        self.assertNotIn("runs", text)

    def test_two_models_nothing_tells_apart_are_marked(self):
        text = as_text(self.policy(), self.policy(), ["runs/model.safetensors", "runs/model.safetensors"])
        self.assertRegex(text, r"model\.safetensors \(A\) +model\.safetensors \(B\)")

    def test_names_cannot_control_the_terminal(self):
        text = as_text(self.policy("a\x1b[2J.pt", "x\x07\r\u202ey"), self.policy())
        self.assertFalse(set(text) & set("\x1b\x07\r\u202e"))

    def test_width_follows_the_terminal(self):
        a, b = self.policy("a"), self.policy("b")
        for p in (a, b):
            p["facts"]["cameras"] = {"value": ", ".join(f"camera{i} (3 x 256 x 256)" for i in range(4)), "from": "config"}
        lines = as_text(a, b, columns=80).split("Neither file")[0].splitlines()
        self.assertLessEqual(max(map(len, lines)), 80)


if __name__ == "__main__":
    unittest.main()
