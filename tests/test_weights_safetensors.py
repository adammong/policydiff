"""`diff --weights` on safetensors: types NumPy lacks, and model folders."""

import importlib.util
import struct
import subprocess
import sys
import unittest

from policydiff.artifacts import compare_weights, discover, weights

from tests.test_policy_info import Temp
from tests.test_policy_info_files import write


def bf16(*values):
    return ("BF16", [len(values)], b"".join(struct.pack("<f", v)[2:] for v in values))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
class SafetensorsWeights(Temp):
    def folder(self, name, value=1.0):
        folder = self.dir / name
        write(folder / "model.safetensors", {"model.w": bf16(value, 2.0)})
        for stage in ("preprocessor", "postprocessor"):
            write(folder / f"policy_{stage}_step_0_normalizer_processor.safetensors", {"action.mean": ("F32", [1])})
        return folder

    def test_bfloat16_keeps_its_values(self):
        got = weights(write(self.dir / "m.safetensors", {"w": bf16(1.5, -2.0, 0.0)}))
        self.assertEqual(got["w"].tolist(), [1.5, -2.0, 0.0])

    def test_float8(self):
        got = weights(write(self.dir / "m.safetensors", {
            "a": ("F8_E4M3", [4], bytes([0x38, 0xBC, 0x01, 0x7F - 1])),
            "b": ("F8_E5M2", [4], bytes([0x3C, 0xBE, 0x01, 0x7B])),
        }))
        self.assertEqual(got["a"].tolist(), [1.0, -1.5, 2.0**-9, 448.0])
        self.assertEqual(got["b"].tolist(), [1.0, -1.5, 2.0**-16, 57344.0])

    def test_float8_infinity_is_refused(self):
        with self.assertRaisesRegex(ValueError, "non-finite tensor w"):
            weights(write(self.dir / "m.safetensors", {"w": ("F8_E5M2", [1], bytes([0x7C]))}))

    def test_an_unsupported_type_is_named(self):
        path = write(self.dir / "m.safetensors", {"w": ("F8_E4M3", [1])})
        path.write_bytes(path.read_bytes().replace(b'"F8_E4M3"', b'"F8_OTHE"'))
        with self.assertRaisesRegex(ValueError, "f8_othe, which isn't supported"):
            weights(path)

    def test_a_model_folder_leaves_out_the_processor_files(self):
        a, b = self.folder("a"), self.folder("b", 3.0)
        found = [discover(x, {"weights"})["weights"] for x in (a, b)]
        self.assertEqual([p.name for p in found], ["model.safetensors"] * 2)
        rows = compare_weights(*map(weights, found))
        self.assertEqual([(r["layer"], r["status"], r["l2"]) for r in rows], [("model.w", "changed", 2.0)])

    def test_a_sharded_folder_is_one_model(self):
        folder = self.dir / "sharded"
        write(folder / "model-00001-of-00002.safetensors", {"a": bf16(1.0)})
        write(folder / "model-00002-of-00002.safetensors", {"b": bf16(2.0)})
        found = discover(folder, {"weights"})["weights"]
        self.assertEqual(found, folder)
        self.assertEqual(sorted(weights(found)), ["a", "b"])

    def test_several_models_in_a_folder_are_still_refused(self):
        folder = self.dir / "two"
        write(folder / "a.safetensors", {"w": bf16(1.0)})
        (folder / "b.pt").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Multiple weights files"):
            discover(folder, {"weights"})

    def test_a_large_tensor_is_compared_in_pieces(self):
        import numpy as np

        x = np.zeros((1 << 20) + 3, dtype=np.float32)
        y = x.copy()
        y[0] = y[-1] = 1
        self.assertAlmostEqual(compare_weights({"w": x}, {"w": y})[0]["l2"], 2**0.5)

    def test_diff_command_on_folders(self):
        run = subprocess.run([sys.executable, "-m", "policydiff", "diff", str(self.folder("a")), str(self.folder("b", 3.0)), "--weights"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("model.w", run.stdout)


if __name__ == "__main__":
    unittest.main()
