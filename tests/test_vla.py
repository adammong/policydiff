import builtins
import contextlib
import importlib.util
import io
import tempfile
import types
import unittest
from unittest.mock import patch

from policydiff import Run
from policydiff.cli import main as cli_main
from policydiff.vla import _Tap, _names, _pin, _rollouts, compare

if importlib.util.find_spec("numpy"):
    import numpy  # noqa: F401  # loaded up front, since patching sys.modules would unload it again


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


class LazyVectorEnv:
    """LeRobot 0.7.1's vector env: few exposed attributes, and simulators built on first use."""

    num_envs = 2

    def __init__(self, has_init_state=True):
        self.has_init_state, self._envs = has_init_state, []

    def call(self, name):
        if name != "_max_episode_steps":
            raise AttributeError(name)
        if not self._envs:
            sims = [type("Sim", (), {"init_state_id": 5} if self.has_init_state else {})() for _ in range(2)]
            self._envs = [type("Wrapper", (), {"unwrapped": sim})() for sim in sims]
        return (520,) * self.num_envs

    get_attr = call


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
        self.assertTrue(_pin(env, 2))
        self.assertEqual(env.attrs["init_state_id"], 2)
        plain = FakeVectorEnv(False)
        plain.call = plain.get_attr
        self.assertFalse(_pin(plain, 2))
        self.assertEqual(plain.attrs, {})

    def test_pin_reaches_simulators_that_lerobot_hides_and_builds_late(self):
        env = LazyVectorEnv()
        for index in (2, 0, 0):
            self.assertTrue(_pin(env, index))
            self.assertEqual([e.unwrapped.init_state_id for e in env._envs], [index, index])
            for e in env._envs:
                e.unwrapped.init_state_id += 1  # as every reset does
        self.assertFalse(_pin(LazyVectorEnv(False), 2))

    def test_rollouts_refuse_to_run_when_initial_states_cannot_be_set(self):
        lerobot_eval = types.SimpleNamespace(rollout=lambda *a, **k: self.fail("ran unpinned"))
        modules = {"torch": types.ModuleType("torch"), "lerobot": types.ModuleType("lerobot"),
                   "lerobot.scripts": types.ModuleType("lerobot.scripts"),
                   "lerobot.scripts.lerobot_eval": lerobot_eval}
        with (
            patch.dict("sys.modules", modules),
            patch("policydiff.vla._load", return_value=(None,) * 5),
            self.assertRaisesRegex(ValueError, "Cannot set the initial state of libero_10 task 0"),
        ):
            _rollouts("p", "P", types.SimpleNamespace(init_states=True), {"libero_10": {0: LazyVectorEnv(False)}},
                      [("libero_10", 0, 0, 0)], device="cpu", rename_map=None, image_size=0, max_steps=None)


class ComparePairing(unittest.TestCase):
    def test_each_policy_gets_new_simulators_and_different_starts_warn(self):
        made, closed = [], []
        config = lambda **options: types.SimpleNamespace(fps=20, **options)
        modules = {name: types.ModuleType(name) for name in
                   ("torch", "lerobot", "lerobot.envs", "lerobot.envs.configs", "lerobot.envs.factory", "lerobot.envs.utils")}
        modules["lerobot.envs.configs"].EnvConfig = types.SimpleNamespace(get_choice_class=lambda env: config)
        modules["lerobot.envs.factory"].make_env = lambda cfg, n_envs: made.append({"suite": {0: object()}}) or made[-1]
        modules["lerobot.envs.utils"].close_envs = closed.append
        seen = []

        def rollouts(path, name, env_cfg, envs, plan, **options):
            seen.append(envs)
            out = []
            for _, _, index, _ in plan:
                run = Run(name, "Simulation")
                for step in range(3):
                    # Episode 1 of policy B starts elsewhere.
                    run.log({"x": step + (index == 1 and path == "b")}, {"u": 0.0 if path == "a" else 1.0}, 0.0)
                out.append((run, "No success in 3 steps", False, "task"))
            return out

        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("sys.modules", modules),
            patch("policydiff.vla._rollouts", side_effect=rollouts),
            contextlib.redirect_stderr(stderr),
        ):
            compare("a", "b", f"{folder}/pair.json", device="cpu", episodes=2)
        self.assertEqual(len(made), 2)
        self.assertIs(seen[0], made[0])
        self.assertIs(seen[1], made[1])
        self.assertEqual(closed, made)
        self.assertEqual(stderr.getvalue().count("warning:"), 1)
        self.assertIn("episode 1 looks different at the start", stderr.getvalue())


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
