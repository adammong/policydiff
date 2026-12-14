import importlib.util
import unittest

from policydiff.vla import _Tap, _names, _pin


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
