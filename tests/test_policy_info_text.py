"""How model facts and differences are written in the terminal."""
import unittest

from policydiff.policy_info import as_text, show_fact


def fact(value, **more):
    return {"value": value, "from": "file", **more}


def model(parameters, **facts):
    facts = {"parameters": fact(parameters), **facts}
    return {"file": "m.pt", "format": "PyTorch", "facts": facts, "parts": []}


def row(a, b, label):
    return next(line for line in as_text(a, b).splitlines() if line.startswith(label))


class Shares(unittest.TestCase):
    def shares(self, **counts):
        return show_fact("precision", fact(counts))

    def test_a_small_share_is_not_zero(self):
        self.assertEqual(self.shares(bfloat16=1000, float16=1), "bfloat16 >99%, float16 <1%")

    def test_round_shares_stay(self):
        self.assertEqual(self.shares(float16=1, float32=1), "float16 50%, float32 50%")


class Differences(unittest.TestCase):
    def test_large_ratios_are_readable(self):
        self.assertIn("11 million times as many", row(model(1), model(11_155_676), "Parameters"))
        self.assertIn("12,345 times as many", row(model(1), model(12_345), "Parameters"))
        self.assertIn("2.5 times as many", row(model(2), model(5), "Parameters"))

    def test_a_file_with_parameters_is_never_minus_100(self):
        self.assertTrue(row(model(1_000_000), model(10), "Parameters").endswith("over 99% fewer"))
        self.assertTrue(row(model(10), model(0), "Parameters").endswith("-100%"))

    def test_file_sizes_that_look_alike(self):
        a, b = (model(5, file_size=fact(n)) for n in (15_100_000_000, 15_100_000_100))
        self.assertTrue(row(a, b, "File size").endswith("under 1% apart"))
        self.assertTrue(row(a, a, "File size").endswith("same"))
        self.assertTrue(row(a, model(5, file_size=fact(1_000)), "File size").endswith("over 99% smaller"))

    def test_different_units(self):
        a, b = (model(5, training_steps=fact(100, unit=u)) for u in ("steps", "epochs"))
        self.assertTrue(row(a, b, "Training steps").endswith("different units"))


if __name__ == "__main__":
    unittest.main()
