import builtins
import contextlib
import importlib.util
import io
import unittest
from unittest.mock import patch

from policydiff.cli import main as cli_main
from policydiff.vla import _Tap, _names, _pin, compare


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, i):
        import numpy as np

        return np.array(self.rows[i])


class FakeVectorEnv:
    num_envs = 1

    def __init__(self, has_init_state=True):
        self.attrs = {"init_state_id": 5} if has_init_state else {}

    def get_attr(self, name):
        if name not in self.attrs:
            raise AttributeError(name)
        return [self.attrs[name]]

    def set_attr(self, name, values):
        self.attrs[name] = values[0]


class Spec:
    def __init__(self, name, names):
        self.name, self.names = name, names


class Descriptor:
    def __init__(self, names):
        self.action_feature = Spec("action", ("dx",))
        self.features = (Spec("observation.images.image", ()), Spec("observation.state", names))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy")
class VlaHelpers(unittest.TestCase):
    def test_tap_keeps_first_batch_item(self):
        sink = []
        inner = lambda d: {"observation.state": FakeTensor([[1, 2], [3, 4]]), **d}
        inner.reset = lambda: "reset"
        tap = _Tap(inner, "observation.state", sink)
        self.assertEqual(tap({"x": 1})["x"], 1)
        self.assertEqual(sink, [[1.0, 2.0]])
        self.assertEqual(tap.reset(), "reset")
        with self.assertRaises(ValueError):
            _Tap(lambda d: d, "action", sink)({})

    def test_names_fall_back_when_counts_differ(self):
        self.assertEqual(_names(Descriptor(("x", "y")), "observation.state", "State", 2), ["x", "y"])
        self.assertEqual(_names(Descriptor(("x",)), "observation.state", "State", 2), ["State 0", "State 1"])
        self.assertEqual(_names(Descriptor(()), "action", "Action", 1), ["dx"])
        self.assertEqual(_names(None, "action", "Action", 1), ["Action 0"])

    def test_pin_sets_initial_state_only_when_supported(self):
        env = FakeVectorEnv()
        _pin(env, 2)
        self.assertEqual(env.attrs["init_state_id"], 2)
        plain = FakeVectorEnv(False)
        _pin(plain, 2)
        self.assertEqual(plain.attrs, {})


def _block_lerobot():
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "lerobot" or name.startswith("lerobot."):
            raise ModuleNotFoundError("No module named 'lerobot'", name="lerobot")
        return real_import(name, globals, locals, fromlist, level)

    return patch("builtins.__import__", side_effect=guarded)


class VlaDependencyErrors(unittest.TestCase):
    def _run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["policydiff", *args]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                code = cli_main()
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_compare_missing_lerobot_on_python_lt_312(self):
        with (
            patch("policydiff.vla.sys.version_info", (3, 11, 9, "final", 0)),
            _block_lerobot(),
            self.assertRaises(ImportError) as ctx,
        ):
            compare("policy_a", "policy_b", "out.json")
        msg = str(ctx.exception)
        self.assertIn("3.11.9", msg)
        self.assertIn("3.12+", msg)
        self.assertIn("lerobot", msg)
        self.assertIn("pip install 'policydiff[vla]'", msg)
        self.assertIn("pip install '.[vla]'", msg)

    def test_compare_missing_lerobot_on_python_ge_312(self):
        with (
            patch("policydiff.vla.sys.version_info", (3, 12, 4, "final", 0)),
            _block_lerobot(),
            self.assertRaises(ImportError) as ctx,
        ):
            compare("policy_a", "policy_b", "out.json")
        msg = str(ctx.exception)
        self.assertIn("lerobot", msg)
        self.assertIn("pip install 'policydiff[vla]'", msg)
        self.assertIn("pip install '.[vla]'", msg)
        self.assertNotIn("found Python", msg)

    def test_cli_vla_missing_lerobot_on_python_lt_312(self):
        with (
            patch("policydiff.vla.sys.version_info", (3, 11, 9, "final", 0)),
            _block_lerobot(),
        ):
            code, stdout, stderr = self._run_cli("vla", "policy_a", "policy_b", "out.json")
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("3.11.9", stderr)
        self.assertIn("3.12+", stderr)
        self.assertIn("lerobot", stderr)
        self.assertIn("pip install 'policydiff[vla]'", stderr)
        self.assertIn("pip install '.[vla]'", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_cli_vla_missing_lerobot_on_python_ge_312(self):
        with (
            patch("policydiff.vla.sys.version_info", (3, 12, 4, "final", 0)),
            _block_lerobot(),
        ):
            code, stdout, stderr = self._run_cli("vla", "policy_a", "policy_b", "out.json")
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("lerobot", stderr)
        self.assertIn("pip install 'policydiff[vla]'", stderr)
        self.assertIn("pip install '.[vla]'", stderr)
        self.assertNotIn("Traceback", stderr)
        self.assertNotIn("found Python", stderr)
