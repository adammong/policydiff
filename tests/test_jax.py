"""JAX checkpoint tests: Flax msgpack, Orbax folders and pickle refusal."""

import importlib.util
import pickle
import tempfile
import unittest
from pathlib import Path

from policydiff.artifacts import compare_weights, discover, weights

HAS = {m: importlib.util.find_spec(m) is not None for m in ("msgpack", "orbax", "numpy")}


def flax_bytes(tree):
    """Encode like flax.serialization.to_bytes, without importing Flax."""
    import msgpack
    import numpy as np

    def ext(x):
        if isinstance(x, np.ndarray):
            body = msgpack.packb((x.shape, x.dtype.name, x.tobytes()), use_bin_type=True)
            return msgpack.ExtType(1, body)
        raise TypeError(type(x))

    return msgpack.packb(tree, default=ext, strict_types=True)


@unittest.skipUnless(HAS["msgpack"] and HAS["numpy"], "requires the jax extra")
class FlaxMsgpack(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_nested_tree_and_chunks(self):
        import numpy as np

        kernel = np.arange(6, dtype=np.float32).reshape(2, 3)
        chunked = {
            "__msgpack_chunked_array__": True,
            "shape": {"0": 4},
            "chunks": {"0": np.array([1, 2], np.float32), "1": np.array([3, 4], np.float32)},
        }
        tree = {"params": {"Dense_0": {"kernel": kernel, "bias": chunked}}, "step": 3}
        a, b = self.root / "a.msgpack", self.root / "b.msgpack"
        a.write_bytes(flax_bytes(tree))
        tree["params"]["Dense_0"]["kernel"] = kernel * 2
        b.write_bytes(flax_bytes(tree))
        self.assertEqual(discover(a, {"weights"}), {"weights": a})
        ta = weights(a)
        self.assertEqual(sorted(ta), ["params/Dense_0/bias", "params/Dense_0/kernel"])
        np.testing.assert_array_equal(ta["params/Dense_0/bias"], [1, 2, 3, 4])
        rows = {r["layer"]: r["status"] for r in compare_weights(ta, weights(b))}
        self.assertEqual(rows["params/Dense_0/kernel"], "changed")
        self.assertEqual(rows["params/Dense_0/bias"], "equal")

    def test_bfloat16(self):
        import numpy as np

        if importlib.util.find_spec("ml_dtypes") is None:
            self.skipTest("requires ml_dtypes")
        import ml_dtypes

        path = self.root / "half.msgpack"
        path.write_bytes(flax_bytes({"w": np.ones(3, dtype=ml_dtypes.bfloat16)}))
        self.assertEqual(weights(path)["w"].dtype, np.float32)

    def test_corrupt(self):
        path = self.root / "bad.msgpack"
        path.write_bytes(b"\xc1\x00")
        with self.assertRaises(ValueError):
            weights(path)

    def test_key_collision(self):
        import numpy as np

        path = self.root / "collision.msgpack"
        path.write_bytes(
            flax_bytes(
                {
                    "pi/w": np.ones(2, np.float32),
                    "pi": {"w": np.zeros(2, np.float32)},
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "Duplicate tensor name"):
            weights(path)

    @unittest.skipUnless(importlib.util.find_spec("ml_dtypes"), "requires ml_dtypes")
    def test_unknown_dtype(self):
        import msgpack

        body = msgpack.packb(((3,), b"not_a_dtype", b"\x00" * 12), use_bin_type=True)
        path = self.root / "unknown.msgpack"
        path.write_bytes(
            msgpack.packb({"w": msgpack.ExtType(1, body)}, use_bin_type=True)
        )
        with self.assertRaisesRegex(ValueError, "Unknown tensor dtype"):
            weights(path)


@unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires safetensors")
class Safetensors(unittest.TestCase):
    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.safetensors"
            path.write_bytes(b"not a safetensors checkpoint")
            with self.assertRaisesRegex(ValueError, "Cannot read tensor checkpoint"):
                weights(path)


class Pickles(unittest.TestCase):
    def test_refuse_pickles(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("params", "params.pkl"):
                path = Path(root) / name
                path.write_bytes(pickle.dumps({"w": [1.0]}))
                self.assertEqual(discover(path, {"weights"}), {"weights": path})
                with self.assertRaisesRegex(ValueError, "pickle"):
                    weights(path)


@unittest.skipUnless(HAS["orbax"], "requires orbax-checkpoint")
class Orbax(unittest.TestCase):
    def test_brax_layout(self):
        import json

        import numpy as np
        import orbax.checkpoint as ocp

        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / "run"
            step = run / "000000001000"
            tree = (
                {"mean": np.zeros(3, np.float32), "std": np.ones(3, np.float32)},
                {"params": {"hidden_0": {"kernel": np.ones((3, 4), np.float32)}}},
                {"params": {"hidden_0": {"kernel": np.full((3, 8), 2, np.float32)}}},
            )
            ocp.PyTreeCheckpointer().save(str(step), tree)
            (step / "ppo_network_config.json").write_text(json.dumps({"action_size": 2}))
            self.assertEqual(discover(run, {"weights"}), {"weights": step})
            found = discover(step, {"weights", "config"})
            self.assertEqual(found["config"].name, "ppo_network_config.json")
            names = sorted(weights(step))
            self.assertEqual(names, [
                "normalizer/mean",
                "normalizer/std",
                "policy/params/hidden_0/kernel",
                "value/params/hidden_0/kernel",
            ])
            self.assertEqual(sorted(weights(run)), names)
            ocp.PyTreeCheckpointer().save(str(run / "000000002000"), tree)
            with self.assertRaises(ValueError):
                discover(run, {"weights"})
            with self.assertRaisesRegex(ValueError, "several checkpoint steps"):
                weights(run)


if __name__ == "__main__":
    unittest.main()
