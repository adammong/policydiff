"""Unit tests for PyBullet and Genesis recording adapters."""

from __future__ import annotations

import base64
import importlib.util
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from policydiff import Run, pair_runs, save, save_episodes
from policydiff.adapters import (
    genesis_attach_model,
    genesis_sample,
    pybullet_attach_model,
    pybullet_sample,
    record_genesis,
    record_genesis_batch,
    record_pybullet,
)
from policydiff.artifacts import validate

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

CLEAN_ARM_URDF = """<robot name="two_link_arm">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 0.05"/>
      <geometry><box size="0.12 0.12 0.10"/></geometry>
      <material name="slate"><color rgba="0.3 0.35 0.42 1"/></material>
    </visual>
  </link>
  <link name="pedestal">
    <visual>
      <origin xyz="0 0 0.025"/>
      <geometry><cylinder radius="0.08" length="0.05"/></geometry>
      <material name="gray"><color rgba="0.5 0.52 0.58 1"/></material>
    </visual>
  </link>
  <link name="upper_link">
    <visual>
      <origin xyz="0 0 0.15"/>
      <geometry><box size="0.05 0.05 0.30"/></geometry>
      <material name="blue"><color rgba="0.2 0.55 0.9 1"/></material>
    </visual>
  </link>
  <link name="forearm_link">
    <visual>
      <origin xyz="0 0 0.125"/>
      <geometry><box size="0.04 0.04 0.25"/></geometry>
      <material name="orange"><color rgba="0.95 0.55 0.2 1"/></material>
    </visual>
  </link>
  <joint name="base_fixed" type="fixed">
    <parent link="base_link"/>
    <child link="pedestal"/>
    <origin xyz="0 0 0.10"/>
  </joint>
  <joint name="shoulder" type="revolute">
    <parent link="pedestal"/>
    <child link="upper_link"/>
    <origin xyz="0 0 0.05"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="10" velocity="3"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper_link"/>
    <child link="forearm_link"/>
    <origin xyz="0 0 0.30"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="10" velocity="3"/>
  </joint>
</robot>
"""

FREE_BASE_MJCF = """<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="root" type="free"/>
      <geom type="box" size="0.1 0.1 0.05"/>
      <body name="arm" pos="0 0 0.05">
        <joint name="shoulder" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.025"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class FakeTensor:
    """Minimal PyTorch-like tensor supporting .detach().cpu().tolist()."""

    def __init__(self, data):
        self._data = data
        self.detached = False
        self.on_cpu = False

    def detach(self):
        out = FakeTensor(self._data)
        out.detached = True
        out.on_cpu = self.on_cpu
        return out

    def cpu(self):
        out = FakeTensor(self._data)
        out.detached = self.detached
        out.on_cpu = True
        return out

    def tolist(self):
        return self._data


class FakePyBulletClient:
    """Stub PyBullet client mimicking pybullet API with fixed & movable joints."""

    def __init__(self, *, dt=1.0 / 240.0):
        self.dt = dt
        self.joints = [
            (0, b"base_fixed", 4),  # JOINT_FIXED
            (1, b"shoulder", 0),    # JOINT_REVOLUTE
            (2, b"elbow", 0),       # JOINT_REVOLUTE
            (3, b"tip_fixed", 4),   # JOINT_FIXED
        ]
        self.pos = {1: 0.1, 2: -0.2}
        self.vel = {1: 0.0, 2: 0.0}
        self.base_pos = (0.0, 0.0, 0.5)
        self.base_orn = (0.0, 0.0, 0.0, 1.0)  # xyzw
        self.camera_calls = 0

    def getNumJoints(self, body_id):
        return len(self.joints)

    def getJointInfo(self, body_id, idx):
        j_idx, name, j_type = self.joints[idx]
        return (j_idx, name, j_type) + (0,) * 14

    def getJointStates(self, body_id, indices):
        return [(self.pos[i], self.vel[i], (0.0,) * 6, 0.0) for i in indices]

    def getBasePositionAndOrientation(self, body_id):
        return self.base_pos, self.base_orn

    def getPhysicsEngineParameters(self):
        if self.dt is None:
            return {}
        return {"fixedTimeStep": self.dt}

    def getCameraImage(self, width, height, **kwargs):
        self.camera_calls += 1
        # Flat RGBA pixel buffer (width * height * 4 uint8 bytes)
        pixels = bytearray()
        for y in range(height):
            for x in range(width):
                pixels.extend((x % 256, y % 256, 128, 255))
        return (width, height, bytes(pixels), None, None)

    def advance(self, action):
        a0, a1 = float(action[0]), float(action[1])
        self.vel[1] = a0
        self.vel[2] = a1
        self.pos[1] += a0 * self.dt
        self.pos[2] += a1 * self.dt


class FakeGenesisEntity:
    """Stub Genesis RigidEntity with fixed + movable joints and tensor outputs."""

    def __init__(self, n_envs=None, dt=0.02, *, with_fixed=True):
        self.n_envs = n_envs
        self.dt = dt
        self.joints = []
        if with_fixed:
            self.joints.append(
                SimpleNamespace(name="base_fixed", n_dofs=0, type=SimpleNamespace(name="FIXED"))
            )
        self.joints.extend([
            SimpleNamespace(name="shoulder", n_dofs=1, type=SimpleNamespace(name="REVOLUTE")),
            SimpleNamespace(name="elbow", n_dofs=1, type=SimpleNamespace(name="REVOLUTE")),
        ])
        if n_envs is None:
            self.pos = [0.0, 0.0]
            self.vel = [0.0, 0.0]
        else:
            self.pos = [[0.0, 0.0] for _ in range(n_envs)]
            self.vel = [[0.0, 0.0] for _ in range(n_envs)]
        self.last_mode = None
        self.last_action = None

    def get_dofs_position(self):
        return FakeTensor([list(r) for r in self.pos] if self.n_envs is not None else list(self.pos))

    def get_dofs_velocity(self):
        return FakeTensor([list(r) for r in self.vel] if self.n_envs is not None else list(self.vel))

    def control_dofs_position(self, action):
        self.last_mode = "position"
        self.last_action = action

    def control_dofs_force(self, action):
        self.last_mode = "force"
        self.last_action = action


class FakeGenesisScene:
    def __init__(self, entity, dt=0.02):
        self.entity = entity
        self.sim_options = SimpleNamespace(dt=dt)
        self.steps = 0

    def step(self):
        self.steps += 1
        e = self.entity
        act = e.last_action.detach().cpu().tolist() if hasattr(e.last_action, "detach") else e.last_action
        if e.n_envs is None:
            e.vel = [float(act[0]), float(act[1])]
            e.pos = [e.pos[0] + e.vel[0] * e.dt, e.pos[1] + e.vel[1] * e.dt]
        else:
            for i in range(e.n_envs):
                e.vel[i] = [float(act[i][0]), float(act[i][1])]
                e.pos[i] = [e.pos[i][0] + e.vel[i][0] * e.dt, e.pos[i][1] + e.vel[i][1] * e.dt]


class PyBulletAdapterTests(unittest.TestCase):
    def test_sample_filters_fixed_decodes_bytes_and_logs_base(self):
        client = FakePyBulletClient()
        run = Run("PB", "PyBullet")
        pybullet_sample(
            run,
            client,
            1,
            FakeTensor([0.5, -0.25]),
            reward=1.5,
            include_velocities=True,
            include_base=True,
        )
        self.assertEqual(
            run.schema,
            [
                [
                    "shoulder",
                    "elbow",
                    "shoulder velocity",
                    "elbow velocity",
                    "base_x",
                    "base_y",
                    "base_z",
                    "base_qx",
                    "base_qy",
                    "base_qz",
                    "base_qw",
                ],
                ["action_0", "action_1"],
            ],
        )
        frame = run.frames[0]
        self.assertEqual(frame[0], 1.5)
        self.assertEqual(frame[1:3], [0.1, -0.2])
        self.assertEqual(frame[12:14], [0.5, -0.25])
        self.assertIsNone(frame[-1])

    def test_sample_without_velocities_and_explicit_joint_indices(self):
        client = FakePyBulletClient()
        run = Run("PB", "PyBullet")
        pybullet_sample(
            run,
            client,
            1,
            [0.3],
            joint_indices=[2],
            include_velocities=False,
        )
        self.assertEqual(run.schema, [["elbow"], ["action_0"]])
        self.assertEqual(run.frames[0][1], -0.2)

    @unittest.skipUnless(HAS_PIL, "requires Pillow")
    def test_camera_rgba_to_downscaled_jpeg(self):
        from PIL import Image

        client = FakePyBulletClient()
        cam_tuple = client.getCameraImage(320, 240)
        run = Run("PB", "PyBullet")
        pybullet_sample(run, client, 1, [0.1, 0.2], image=cam_tuple, image_size=64)
        b64 = run.frames[0][-1]
        self.assertIsInstance(b64, str)
        raw = base64.b64decode(b64)
        self.assertTrue(raw.startswith(b"\xff\xd8"))
        with Image.open(io.BytesIO(raw)) as img:
            self.assertEqual(img.mode, "RGB")
            self.assertLessEqual(max(img.size), 64)

        # image_size=0 disables JPEG encoding
        pybullet_sample(run, client, 1, [0.1, 0.2], image=cam_tuple, image_size=0)
        self.assertIsNone(run.frames[1][-1])

    @unittest.skipUnless(HAS_PIL and HAS_NUMPY, "requires Pillow and NumPy")
    def test_camera_hwxc_numpy_rgba(self):
        import numpy as np

        client = FakePyBulletClient()
        rgba = np.zeros((120, 160, 4), dtype=np.uint8)
        rgba[..., 0] = 200
        rgba[..., 3] = 255
        run = Run("PB", "PyBullet")
        pybullet_sample(run, client, 1, [0.1, 0.2], image=rgba, image_size=48)
        raw = base64.b64decode(run.frames[0][-1])
        self.assertTrue(raw.startswith(b"\xff\xd8"))

    def test_record_pybullet_dt_termination_and_gymnasium_tuple(self):
        client = FakePyBulletClient(dt=0.02)
        count = {"n": 0}

        def step_fn(action):
            client.advance(action)
            count["n"] += 1
            return ([client.pos[1], client.pos[2]], 0.5, count["n"] >= 4, False, {})

        run = record_pybullet(
            client,
            1,
            step_fn,
            lambda obs: [1.0, -1.0],
            "PolicyA",
            steps=20,
        )
        self.assertEqual(run.dt, 0.02)
        self.assertEqual(run.outcome, "Terminated")
        self.assertEqual(len(run.frames), 4)
        # Pre-step alignment: frame 0 records initial pos before step 0 advanced it.
        self.assertAlmostEqual(run.frames[0][1], 0.1)
        self.assertAlmostEqual(run.frames[1][1], 0.12)

    def test_record_pybullet_predict_sees_consistent_observations(self):
        client = FakePyBulletClient(dt=0.02)
        seen = []

        def step_fn(action):
            client.advance(action)
            return ({"env": "obs"}, 0.0, False, False, {})

        def predict(obs):
            seen.append(obs)
            return [1.0, -1.0]

        run = record_pybullet(client, 1, step_fn, predict, "State", steps=3)
        self.assertEqual(len(seen), 3)
        state_width = len(run.schema[0])
        for obs, frame in zip(seen, run.frames):
            self.assertIsInstance(obs, list)
            self.assertEqual(obs, frame[1 : 1 + state_width])

        seen.clear()
        record_pybullet(
            client, 1, step_fn, predict, "Custom", steps=2,
            obs_fn=lambda c, body: ["custom", body],
        )
        self.assertEqual(seen, [["custom", 1], ["custom", 1]])

    def test_invalid_dt_and_missing_model_path_rejected(self):
        for bad_dt in (0.0, -0.01, float("nan"), float("inf"), None, "bad"):
            client = FakePyBulletClient(dt=bad_dt)
            with self.assertRaises(ValueError):
                record_pybullet(
                    client,
                    1,
                    lambda a: ([0, 0], 0.0, True),
                    lambda obs: [0.0, 0.0],
                    "Bad",
                    steps=2,
                )

        client = FakePyBulletClient(dt=0.01)
        with self.assertRaises(ValueError):
            record_pybullet(
                client,
                1,
                lambda a: ([0, 0], 0.0, True),
                lambda obs: [0.0, 0.0],
                "Bad",
                steps=2,
                attach_model=True,
            )

        with self.assertRaises(ValueError):
            pybullet_sample(Run("Bad"), client, 1, [float("nan"), 0.0])

        with self.assertRaises(ValueError):
            pybullet_sample(Run("Bad"), client, 1, [0.0, 0.0], reward=float("inf"))

        with self.assertRaises(ValueError):
            pybullet_attach_model(Run("Bad"), None, [])

    @unittest.skipUnless(HAS_MUJOCO, "requires mujoco")
    def test_pybullet_urdf_attach_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "arm.urdf"
            urdf.write_text(CLEAN_ARM_URDF, encoding="utf8")

            client_a = FakePyBulletClient(dt=0.02)
            client_b = FakePyBulletClient(dt=0.02)
            run_a = record_pybullet(
                client_a,
                1,
                lambda a: (client_a.advance(a), 1.0, False),
                lambda obs: [1.0, -0.5],
                "Baseline",
                steps=6,
                model_path=urdf,
                attach_model=True,
            )
            run_b = record_pybullet(
                client_b,
                1,
                lambda a: (client_b.advance(a), 0.5, False),
                lambda obs: [0.4, 0.8],
                "Candidate",
                steps=6,
                model_path=urdf,
                attach_model=True,
            )
            self.assertEqual([j["name"] for j in run_a.model["joints"]], ["shoulder", "elbow"])
            self.assertEqual(len(run_a.motion["poses"]), 6)
            out = Path(tmp) / "pb_pair.json.gz"
            save(out, run_a, run_b, dt=run_a.dt, seed=0, task="Arm")
            import gzip, json

            ep = json.loads(gzip.decompress(out.read_bytes()).decode("utf8"))[0]
            validate(ep)

    @unittest.skipUnless(HAS_MUJOCO, "requires mujoco")
    def test_pybullet_free_base_quaternion_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            mjcf = Path(tmp) / "free_arm.xml"
            mjcf.write_text(FREE_BASE_MJCF, encoding="utf8")
            client = FakePyBulletClient(dt=0.02)
            client.joints = [(0, b"shoulder", 0)]
            client.pos = {0: 0.25}
            client.vel = {0: 0.0}
            # 90 deg rotation around Z in PyBullet xyzw order
            s = math.sqrt(0.5)
            client.base_orn = (0.0, 0.0, s, s)
            run = record_pybullet(
                client,
                1,
                lambda a: ([0.0], 0.0, False),
                lambda obs: [0.0],
                "FreeBase",
                steps=2,
                include_base=True,
                model_path=mjcf,
                attach_model=True,
            )
            # MuJoCo qpos stores (x, y, z, qw, qx, qy, qz, shoulder)
            q0 = run.motion["qpos"][0]
            self.assertEqual(len(q0), 8)
            self.assertAlmostEqual(q0[3], s)  # qw
            self.assertAlmostEqual(q0[6], s)  # qz
            self.assertAlmostEqual(q0[7], 0.25)


class GenesisAdapterTests(unittest.TestCase):
    def test_sample_unbatched_and_batched_tensor_extraction(self):
        entity_1d = FakeGenesisEntity(n_envs=None)
        entity_1d.pos = [0.2, -0.3]
        entity_1d.vel = [0.1, 0.4]
        run = Run("GS", "Genesis")
        genesis_sample(run, entity_1d, FakeTensor([0.5, -0.5]), reward=2.0)
        self.assertEqual(
            run.schema,
            [["shoulder", "elbow", "shoulder velocity", "elbow velocity"], ["action_0", "action_1"]],
        )
        self.assertEqual(run.frames[0][1:5], [0.2, -0.3, 0.1, 0.4])
        self.assertEqual(run.frames[0][5:7], [0.5, -0.5])

        entity_2d = FakeGenesisEntity(n_envs=3)
        entity_2d.pos = [[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]]
        entity_2d.vel = [[1.0, 1.1], [1.2, 1.3], [1.4, 1.5]]
        # Missing env_index for 2D output raises clearly
        with self.assertRaises(ValueError):
            genesis_sample(Run("GS"), entity_2d, [0.0, 0.0])

        run_env2 = Run("GS-2", "Genesis")
        genesis_sample(
            run_env2,
            entity_2d,
            FakeTensor([[0.0, 0.0], [0.1, 0.2], [0.9, -0.8]]),
            reward=0.75,
            env_index=2,
        )
        self.assertEqual(run_env2.frames[0][1:5], [0.4, 0.5, 1.4, 1.5])
        self.assertEqual(run_env2.frames[0][5:7], [0.9, -0.8])

    def test_record_genesis_single_and_force_mode(self):
        entity = FakeGenesisEntity(n_envs=None, dt=0.025)
        scene = FakeGenesisScene(entity, dt=0.025)
        run = record_genesis(
            scene,
            entity,
            lambda obs: FakeTensor([1.2, -0.4]),
            "Single",
            steps=5,
            control_mode="force",
            reward_fn=lambda e, a: 1.0,
            done_fn=lambda e: e.pos[0] > 0.06,
        )
        self.assertEqual(entity.last_mode, "force")
        self.assertEqual(run.dt, 0.025)
        self.assertEqual(run.outcome, "Terminated")
        self.assertEqual(len(run.frames), 3)

    def test_record_genesis_batch_early_termination(self):
        entity = FakeGenesisEntity(n_envs=3, dt=0.05)
        scene = FakeGenesisScene(entity, dt=0.05)

        def policy(obs):
            # env 0 fast, env 1 medium, env 2 slow
            return FakeTensor([[2.0, 0.0], [0.5, 0.0], [0.1, 0.0]])

        runs = record_genesis_batch(
            scene,
            entity,
            policy,
            ["Seed0", "Seed1", "Seed2"],
            seeds=[10, 20, 30],
            steps=8,
            reward_fn=lambda e, a: FakeTensor([1.0, 0.5, 0.1]),
            done_fn=lambda e: [e.pos[i][0] >= 0.15 for i in range(3)],
        )
        self.assertEqual(sorted(runs.keys()), [10, 20, 30])
        self.assertEqual(runs[10].name, "Seed0")
        self.assertEqual(runs[10].outcome, "Terminated")
        self.assertEqual(len(runs[10].frames), 2)
        self.assertEqual(runs[20].outcome, "Terminated")
        self.assertEqual(len(runs[20].frames), 6)
        self.assertEqual(runs[30].outcome, "Time limit")
        self.assertEqual(len(runs[30].frames), 8)
        for run in runs.values():
            self.assertEqual(run.dt, 0.05)

    def test_invalid_dt_and_missing_model_path_rejected(self):
        for bad_dt in (0.0, -0.02, float("nan"), float("inf"), "bad"):
            entity = FakeGenesisEntity(n_envs=None, dt=0.02)
            scene = FakeGenesisScene(entity, dt=bad_dt)
            with self.assertRaises(ValueError):
                record_genesis(scene, entity, lambda o: [0.0, 0.0], "Bad", steps=2)
            with self.assertRaises(ValueError):
                record_genesis_batch(scene, entity, lambda o: [[0.0, 0.0]], "Bad", [0], steps=2)

        entity = FakeGenesisEntity(n_envs=None, dt=0.02)
        scene_no_opts = SimpleNamespace(step=lambda: None)
        with self.assertRaises(ValueError):
            record_genesis(scene_no_opts, entity, lambda o: [0.0, 0.0], "Bad", steps=2)

        scene = FakeGenesisScene(entity, dt=0.02)
        with self.assertRaises(ValueError):
            record_genesis(scene, entity, lambda o: [0.0, 0.0], "Bad", steps=2, attach_model=True)
        with self.assertRaises(ValueError):
            record_genesis_batch(scene, entity, lambda o: [[0.0, 0.0]], "Bad", [0], steps=2, attach_model=True)
        with self.assertRaises(ValueError):
            genesis_attach_model(Run("Bad"), None, [])

    @unittest.skipUnless(HAS_MUJOCO, "requires mujoco")
    def test_genesis_urdf_attach_and_validate_batched(self):
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "arm.urdf"
            urdf.write_text(CLEAN_ARM_URDF, encoding="utf8")

            ea = FakeGenesisEntity(n_envs=3, dt=0.02)
            sa = FakeGenesisScene(ea, dt=0.02)
            runs_a = record_genesis_batch(
                sa,
                ea,
                lambda obs: FakeTensor([[1.0, -0.3], [0.8, 0.2], [0.6, 0.4]]),
                "Baseline",
                seeds=[0, 1, 2],
                steps=6,
                done_fn=lambda e: [e.pos[0][0] >= 0.04, False, False],
                model_path=urdf,
                attach_model=True,
            )

            eb = FakeGenesisEntity(n_envs=3, dt=0.02)
            sb = FakeGenesisScene(eb, dt=0.02)
            runs_b = record_genesis_batch(
                sb,
                eb,
                lambda obs: FakeTensor([[0.5, 0.6], [0.3, -0.4], [0.9, -0.5]]),
                "Candidate",
                seeds=[0, 1, 2],
                steps=6,
                done_fn=lambda e: [e.pos[0][0] >= 0.04, False, False],
                model_path=urdf,
                attach_model=True,
            )

            self.assertEqual(len(runs_a[0].frames), len(runs_a[0].motion["poses"]))
            self.assertLess(len(runs_a[0].frames), len(runs_a[1].frames))
            self.assertEqual([j["name"] for j in runs_a[0].model["joints"]], ["shoulder", "elbow"])

            eps = pair_runs(runs_a, runs_b, dt=0.02, task="GenesisArm")
            out = Path(tmp) / "gs_pair.json.gz"
            save_episodes(out, eps)
            import gzip, json

            loaded = json.loads(gzip.decompress(out.read_bytes()).decode("utf8"))
            self.assertEqual(len(loaded), 3)
            for ep in loaded:
                validate(ep)


if __name__ == "__main__":
    unittest.main()
