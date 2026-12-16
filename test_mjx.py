"""MJX and Playground-style recording tests on a tiny model (CPU)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import NamedTuple

def _has_mjx():
    if not all(importlib.util.find_spec(m) for m in ("jax", "mujoco")):
        return False
    try:
        importlib.import_module("mujoco.mjx")  # Fails when versions do not match.
    except (ImportError, AttributeError):
        return False
    return True


HAS_MJX = _has_mjx()

XML = """<mujoco><option timestep="0.01"/><worldbody>
<body name="cart"><joint name="slider" type="slide" axis="1 0 0"/>
<geom type="box" size=".1 .05 .05"/>
<body name="pole"><joint name="hinge" axis="0 1 0"/>
<geom type="capsule" fromto="0 0 0 0 0 .5" size=".02"/></body></body></worldbody>
<actuator><motor name="push" joint="slider"/></actuator></mujoco>"""


class State(NamedTuple):
    data: object
    obs: object
    reward: object
    done: object


class TinyEnv:
    """The subset of the MuJoCo Playground MjxEnv API the recorder uses."""

    dt = 0.02

    def __init__(self):
        import mujoco
        from mujoco import mjx

        self.mj_model = mujoco.MjModel.from_xml_string(XML)
        self.mjx_model = mjx.put_model(self.mj_model)
        self.action_size = 1

    def reset(self, key):
        import jax
        import jax.numpy as jp
        from mujoco import mjx

        data = mjx.make_data(self.mjx_model)
        qpos = jax.random.uniform(key, (2,), minval=-0.05, maxval=0.05)
        data = mjx.forward(self.mjx_model, data.replace(qpos=qpos))
        return State(data, self._obs(data), jp.zeros(()), jp.zeros(()))

    def step(self, state, action):
        import jax
        import jax.numpy as jp
        from mujoco import mjx

        data = state.data.replace(ctrl=action)
        data = jax.lax.fori_loop(0, 2, lambda _, d: mjx.step(self.mjx_model, d), data)
        done = jp.where(jp.abs(data.qpos[1]) > 0.3, 1.0, 0.0)
        reward = jp.cos(data.qpos[1])
        return State(data, self._obs(data), reward, jp.maximum(done, state.done))

    def _obs(self, data):
        import jax.numpy as jp

        return {"state": jp.concatenate([data.qpos, data.qvel])}


@unittest.skipUnless(HAS_MJX, "requires jax and mujoco-mjx")
class Playground(unittest.TestCase):
    def test_paired_seeds_and_termination(self):
        import jax.numpy as jp

        from policydiff.cli import read
        from policydiff.mjx import compare_playground

        env = TinyEnv()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pair.json"
            episodes = compare_playground(
                env,
                lambda obs, key: jp.zeros(1),
                lambda obs, key: (jp.full(1, 5.0), {}),
                path,
                seeds=[3, 4],
                steps=60,
                names=("Still", "Push"),
                task="Tiny",
                observations=True,
            )
            self.assertEqual([e["seed"] for e in episodes], [3, 4])
            ep = read(path)[0]
            self.assertEqual(ep["signals"][1], ["push action"])
            self.assertEqual(ep["signals"][0][:2], ["slider", "hinge"])
            self.assertEqual(ep["signals"][0][2:], [f"state {i}" for i in range(4)])
            still, push = ep["runs"]
            # Both policies reset from the same key, so frame 0 matches.
            self.assertEqual(still["frames"][0][1:3], push["frames"][0][1:3])
            self.assertEqual(push["outcome"], "Terminated")
            self.assertLess(len(push["frames"]), 60)
            self.assertEqual(len(push["motion"]["qpos"]), len(push["frames"]))
            self.assertEqual([j["name"] for j in ep["model"]["joints"]], ["slider", "hinge"])
            self.assertEqual(json.loads(path.read_text())[1]["dt"], 0.02)

    def test_plain_mjx_with_free_joint(self):
        import jax.numpy as jp
        import mujoco

        from policydiff.mjx import joint_columns, mjx_rollout

        model = mujoco.MjModel.from_xml_string(
            XML.replace('<joint name="slider" type="slide" axis="1 0 0"/>',
                        '<joint name="root" type="free"/>')
            .replace('joint="slider"', 'joint="hinge"')
        )
        self.assertEqual(joint_columns(model)[:4], ["root x (m)", "root y (m)", "root z (m)", "root qw"])
        runs = mjx_rollout(model, lambda data, key: jp.ones(1), "Torque", [0], steps=5, substeps=2)
        self.assertEqual(len(runs[0].frames), 5)
        self.assertEqual(runs[0].schema[1], ["push action"])
        self.assertEqual(len(runs[0].motion["qpos"][0]), model.nq)


if __name__ == "__main__":
    unittest.main()
