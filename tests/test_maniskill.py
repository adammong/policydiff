"""Unit tests for the ManiSkill (SAPIEN) recording adapter."""

from __future__ import annotations

import base64
import copy
import gzip
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from policydiff import adapters, pair_runs, save, save_episodes
from policydiff.artifacts import validate
from policydiff.maniskill import (
    maniskill_attach_model,
    maniskill_sample,
    record_maniskill,
    record_maniskill_batch,
)
from policydiff.recorder import Run

HAS_MUJOCO = all(importlib.util.find_spec(m) for m in ("mujoco", "numpy"))
HAS_PIL_NUMPY = all(importlib.util.find_spec(m) for m in ("PIL", "numpy"))

ARM_URDF = """<?xml version="1.0"?>
<robot name="mini_arm">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 0.04" rpy="0 0 0"/>
      <geometry><cylinder radius="0.06" length="0.08"/></geometry>
      <material name="slate"><color rgba="0.25 0.29 0.35 1"/></material>
    </visual>
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
  </link>
  <link name="link1">
    <visual>
      <origin xyz="0 0 0.12" rpy="0 0 0"/>
      <geometry><box size="0.05 0.05 0.24"/></geometry>
      <material name="blue"><color rgba="0.18 0.48 0.86 1"/></material>
    </visual>
    <inertial>
      <mass value="0.5"/>
      <inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link2">
    <visual>
      <origin xyz="0 0 0.10" rpy="0 0 0"/>
      <geometry><box size="0.04 0.04 0.20"/></geometry>
      <material name="teal"><color rgba="0.12 0.72 0.65 1"/></material>
    </visual>
    <inertial>
      <mass value="0.3"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="ee_link">
    <visual>
      <origin xyz="0 0 0.03" rpy="0 0 0"/>
      <geometry><sphere radius="0.03"/></geometry>
      <material name="amber"><color rgba="0.95 0.62 0.18 1"/></material>
    </visual>
    <inertial>
      <mass value="0.1"/>
      <inertia ixx="0.0005" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0005"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="2"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0 0.24" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="10" velocity="2"/>
  </joint>
  <joint name="joint3" type="revolute">
    <parent link="link2"/>
    <child link="ee_link"/>
    <origin xyz="0 0 0.20" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="10" velocity="2"/>
  </joint>
</robot>
"""


class FakeTensor:
    """Minimal PyTorch-like tensor exposing .detach().cpu().tolist()."""

    def __init__(self, data):
        self._data = copy.deepcopy(data)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return copy.deepcopy(self._data)


class FakePose:
    def __init__(self, p, q):
        self.p = FakeTensor(p)
        self.q = FakeTensor(q)


class FakeTcp:
    def __init__(self, p, q):
        self._pose_fn = (p, q)

    @property
    def pose(self):
        return FakePose(self._pose_fn[0], self._pose_fn[1])


class FakeRobot:
    def __init__(self, joint_names, qpos, qvel, *, use_attr=False):
        self._joints = [SimpleNamespace(name=n) for n in joint_names]
        self._qpos = qpos
        self._qvel = qvel
        self._use_attr = use_attr
        if use_attr:
            self.active_joints = self._joints

    def get_active_joints(self):
        if self._use_attr:
            raise AttributeError("no getter")
        return self._joints

    def get_qpos(self):
        return FakeTensor(self._qpos)

    def get_qvel(self):
        return FakeTensor(self._qvel)


class FakeManiSkillEnv:
    """Realistic mock of a single or batched ManiSkill/SAPIEN environment."""

    def __init__(
        self,
        *,
        num_envs: int = 1,
        batched: bool = False,
        control_freq: float | None = 20.0,
        sim_config_freq: float | None = None,
        agent_freq: float | None = None,
        urdf_path: str | Path | None = None,
        include_tcp: bool = True,
        reset_dict_only: bool = False,
        max_steps: int = 12,
        early_stop: dict[int, tuple[int, str]] | None = None,
        legacy_step: bool = False,
        render_rgb: bool = False,
    ):
        self.num_envs = num_envs
        self.batched = batched
        self.joint_names = ["joint1", "joint2", "joint3"]
        self.reset_dict_only = reset_dict_only
        self.max_steps = max_steps
        self.early_stop = early_stop or {}
        self.legacy_step = legacy_step
        self.render_rgb = render_rgb
        self.step_count = 0
        self.last_seed = None

        self._qpos = [[0.0, 0.0, 0.0] for _ in range(num_envs)]
        self._qvel = [[0.0, 0.0, 0.0] for _ in range(num_envs)]
        self._tcp_p = [[0.2, 0.0, 0.4] for _ in range(num_envs)]
        self._tcp_q = [[1.0, 0.0, 0.0, 0.0] for _ in range(num_envs)]

        self.robot = FakeRobot(
            self.joint_names,
            self._qpos if batched else self._qpos[0],
            self._qvel if batched else self._qvel[0],
        )
        self.agent = SimpleNamespace(
            robot=self.robot,
            urdf_path=urdf_path,
            control_freq=agent_freq,
        )
        if include_tcp:
            self.agent.tcp = FakeTcp(
                self._tcp_p if batched else self._tcp_p[0],
                self._tcp_q if batched else self._tcp_q[0],
            )
        self.control_freq = control_freq
        if sim_config_freq is not None:
            self.sim_config = SimpleNamespace(control_freq=sim_config_freq)
        self.unwrapped = self

    def _sync_robot_views(self):
        self.robot._qpos = self._qpos if self.batched else self._qpos[0]
        self.robot._qvel = self._qvel if self.batched else self._qvel[0]
        if hasattr(self.agent, "tcp"):
            self.agent.tcp._pose_fn = (
                self._tcp_p if self.batched else self._tcp_p[0],
                self._tcp_q if self.batched else self._tcp_q[0],
            )

    def _obs(self):
        if self.batched:
            return {"agent": FakeTensor([list(q) for q in self._qpos])}
        return {"agent": FakeTensor(list(self._qpos[0]))}

    def reset(self, seed=None):
        self.last_seed = seed
        self.step_count = 0
        seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed or 0] * self.num_envs
        for i in range(self.num_envs):
            offset = 0.01 * (seeds[i] % 7)
            self._qpos[i] = [offset, -offset, 0.5 * offset]
            self._qvel[i] = [0.0, 0.0, 0.0]
            self._tcp_p[i] = [0.2 + offset, 0.0, 0.4]
            self._tcp_q[i] = [1.0, 0.0, 0.0, 0.0]
        self._sync_robot_views()
        obs = self._obs()
        if self.reset_dict_only:
            return obs
        return obs, {}

    def step(self, action):
        self.step_count += 1
        act = action.tolist() if hasattr(action, "tolist") else action
        if not self.batched:
            act = [act]
        rewards = []
        terminated = []
        truncated = []
        success = []
        for i in range(self.num_envs):
            row_a = act[i]
            prev = self._qpos[i]
            nxt = [p + 0.1 * a for p, a in zip(prev, row_a)]
            self._qvel[i] = [(n - p) * 20.0 for n, p in zip(nxt, prev)]
            self._qpos[i] = nxt
            self._tcp_p[i] = [
                0.2 + 0.3 * math.sin(nxt[0]),
                0.15 * math.sin(nxt[1]),
                0.4 + 0.1 * math.cos(nxt[2]),
            ]
            angle = 0.5 * nxt[0]
            self._tcp_q[i] = [math.cos(angle), 0.0, 0.0, math.sin(angle)]
            rew = float(1.0 - abs(nxt[1]))
            rewards.append(rew)

            stop = self.early_stop.get(i)
            is_term = False
            is_trunc = False
            is_succ = False
            if stop is not None and self.step_count >= stop[0]:
                kind = stop[1]
                if kind == "success":
                    is_succ = True
                    is_term = True
                elif kind == "terminated":
                    is_term = True
                elif kind == "truncated":
                    is_trunc = True
                # Simulate vectorized autoreset contaminating post-reset state.
                if self.batched:
                    self._qpos[i] = [99.0, 99.0, 99.0]
            elif self.step_count >= self.max_steps:
                is_trunc = True

            terminated.append(is_term)
            truncated.append(is_trunc)
            success.append(is_succ)

        self._sync_robot_views()
        obs = self._obs()
        if self.batched:
            info = {"success": FakeTensor(success)}
            if self.legacy_step:
                dones = [t or tr for t, tr in zip(terminated, truncated)]
                return obs, FakeTensor(rewards), FakeTensor(dones), info
            return (
                obs,
                FakeTensor(rewards),
                FakeTensor(terminated),
                FakeTensor(truncated),
                info,
            )
        info = {"success": FakeTensor(success[0])}
        if self.legacy_step:
            return obs, FakeTensor(rewards[0]), FakeTensor(terminated[0] or truncated[0]), info
        return (
            obs,
            FakeTensor(rewards[0]),
            FakeTensor(terminated[0]),
            FakeTensor(truncated[0]),
            info,
        )

    def render(self):
        if not self.render_rgb:
            return None
        import numpy as np

        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        frame[..., 0] = (self.step_count * 25) % 255
        frame[..., 1] = 120
        frame[..., 2] = 200
        return frame


class ManiSkillTests(unittest.TestCase):
    def test_reexports_from_adapters(self):
        self.assertIs(adapters.maniskill_sample, maniskill_sample)
        self.assertIs(adapters.maniskill_attach_model, maniskill_attach_model)
        self.assertIs(adapters.record_maniskill, record_maniskill)
        self.assertIs(adapters.record_maniskill_batch, record_maniskill_batch)

    def test_lazy_imports_stay_dependency_free(self):
        code = (
            "import sys; "
            "import policydiff.maniskill, policydiff.adapters; "
            "banned = {'mani_skill', 'sapien', 'torch', 'numpy', 'mujoco', 'PIL'}; "
            "found = sorted(banned & set(sys.modules)); "
            "assert not found, f'Unexpected eager imports: {found}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_maniskill_sample_single_and_batched_options(self):
        env = FakeManiSkillEnv(batched=False, include_tcp=True)
        env.reset(seed=3)
        run = Run("Single", "ManiSkill")
        maniskill_sample(run, env, FakeTensor([0.1, -0.2, 0.3]), reward=FakeTensor(0.75))
        self.assertEqual(
            run.schema,
            [
                [
                    "joint1",
                    "joint2",
                    "joint3",
                    "joint1_vel",
                    "joint2_vel",
                    "joint3_vel",
                    "tcp_x",
                    "tcp_y",
                    "tcp_z",
                    "tcp_qw",
                    "tcp_qx",
                    "tcp_qy",
                    "tcp_qz",
                ],
                ["action_0", "action_1", "action_2"],
            ],
        )
        self.assertAlmostEqual(run.frames[0][0], 0.75)

        # Without velocities or TCP pose, and using active_joints attribute fallback.
        batched_env = FakeManiSkillEnv(num_envs=3, batched=True, include_tcp=True)
        batched_env.reset(seed=[1, 2, 3])
        batched_env.robot = SimpleNamespace(
            active_joints=[SimpleNamespace(name=n) for n in batched_env.joint_names],
            get_qpos=lambda: FakeTensor(batched_env._qpos),
            get_qvel=lambda: FakeTensor(batched_env._qvel),
        )
        batched_env.agent.robot = batched_env.robot
        run2 = Run("Slice", "ManiSkill")
        maniskill_sample(
            run2,
            batched_env,
            FakeTensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
            reward=FakeTensor([0.1, 0.2, 0.3]),
            env_index=2,
            include_velocities=False,
            include_tcp=True,
        )
        self.assertEqual(
            run2.schema[0],
            ["joint1", "joint2", "joint3", "tcp_x", "tcp_y", "tcp_z", "tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz"],
        )
        self.assertAlmostEqual(run2.frames[0][0], 0.3)
        self.assertEqual(run2.frames[0][-4:-1], [7.0, 8.0, 9.0])

    def test_maniskill_sample_missing_tcp_skipped(self):
        env = FakeManiSkillEnv(include_tcp=False)
        env.reset(seed=0)
        run = Run("NoTCP", "ManiSkill")
        maniskill_sample(run, env, [0.0, 0.1, 0.2], include_velocities=False, include_tcp=True)
        self.assertEqual(run.schema[0], ["joint1", "joint2", "joint3"])

    def test_non_finite_and_invalid_inputs_rejected(self):
        env = FakeManiSkillEnv()
        env.reset(seed=0)
        run = Run("Bad", "ManiSkill")

        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [float("nan"), 0.0, 0.0])
        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [0.0, 0.0, 0.0], reward=float("inf"))
        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [0.0, 0.0, 0.0], reward=True)

        env._qpos[0] = [0.0, float("inf"), 0.0]
        env._sync_robot_views()
        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [0.0, 0.0, 0.0])

        env._qpos[0] = [0.0, 0.0, 0.0]
        env._tcp_p[0] = [0.0, float("nan"), 0.0]
        env._sync_robot_views()
        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [0.0, 0.0, 0.0])

        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [0.0, 0.0, 0.0], env_index=-1)
        with self.assertRaises(ValueError):
            maniskill_sample(run, env, [0.0, 0.0, 0.0], env_index=True)

    def test_control_freq_lookup_and_validation(self):
        env_sim = FakeManiSkillEnv(control_freq=None, sim_config_freq=25.0)
        run, dt = record_maniskill(
            env_sim, lambda obs: [0.1, 0.0, 0.0], "SimCfg", seed=0, steps=3
        )
        self.assertAlmostEqual(dt, 1.0 / 25.0)
        self.assertEqual(len(run.frames), 3)

        env_agent = FakeManiSkillEnv(control_freq=None, agent_freq=50.0)
        _, dt_agent = record_maniskill(
            env_agent, lambda obs: [0.1, 0.0, 0.0], "AgentCfg", seed=0, steps=3
        )
        self.assertAlmostEqual(dt_agent, 1.0 / 50.0)

        for bad_freq in (None, 0.0, -5.0, float("nan"), float("inf"), True, "20"):
            bad_env = FakeManiSkillEnv(control_freq=bad_freq)
            with self.assertRaises(ValueError):
                record_maniskill(bad_env, lambda obs: [0.0, 0.0, 0.0], "Bad", steps=2)

    def test_record_maniskill_outcomes_and_reset_variants(self):
        env_succ = FakeManiSkillEnv(
            reset_dict_only=True, early_stop={0: (4, "success")}, max_steps=10
        )
        run_s, dt = record_maniskill(
            env_succ, lambda obs: FakeTensor([0.2, 0.1, 0.0]), "Succ", seed=5, steps=10
        )
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(run_s.outcome, "Success")
        self.assertEqual(len(run_s.frames), 4)

        env_term = FakeManiSkillEnv(early_stop={0: (3, "terminated")}, max_steps=10)
        run_t, _ = record_maniskill(
            env_term, lambda obs: [0.2, 0.0, 0.0], "Term", seed=5, steps=10
        )
        self.assertEqual(run_t.outcome, "Failed: terminated at step 3")
        self.assertEqual(len(run_t.frames), 3)

        env_limit = FakeManiSkillEnv(max_steps=10, legacy_step=True)
        run_l, _ = record_maniskill(
            env_limit, lambda obs: [0.1, 0.0, 0.0], "Limit", seed=5, steps=5
        )
        self.assertEqual(run_l.outcome, "No success in 5 steps")
        self.assertEqual(len(run_l.frames), 5)

    def test_env_without_a_success_signal_keeps_how_it_ended(self):
        class NoSuccess(FakeManiSkillEnv):
            def step(self, action):
                *result, _ = super().step(action)
                return (*result, {})

        env = NoSuccess(early_stop={0: (3, "terminated")}, max_steps=10)
        run, _ = record_maniskill(env, lambda obs: [0.2, 0.0, 0.0], "Term", seed=5, steps=10)
        self.assertEqual(run.outcome, "Terminated")

    @unittest.skipUnless(HAS_PIL_NUMPY, "requires Pillow and numpy")
    def test_record_maniskill_renders_jpeg_frames(self):
        env = FakeManiSkillEnv(render_rgb=True, max_steps=4)
        run, _ = record_maniskill(
            env,
            lambda obs: [0.1, 0.1, 0.0],
            "Cam",
            seed=0,
            steps=3,
            render_images=True,
            image_size=24,
        )
        self.assertEqual(len(run.frames), 3)
        raw_b64 = run.frames[0][-1]
        self.assertIsNotNone(raw_b64)
        jpeg = base64.b64decode(raw_b64)
        self.assertTrue(jpeg.startswith(b"\xff\xd8\xff"))

        # image_size=0 disables embedding
        run_no_img, _ = record_maniskill(
            env,
            lambda obs: [0.1, 0.1, 0.0],
            "NoCam",
            seed=0,
            steps=3,
            render_images=True,
            image_size=0,
        )
        self.assertIsNone(run_no_img.frames[0][-1])

    def test_record_maniskill_batch_outcomes_and_autoreset_freeze(self):
        env = FakeManiSkillEnv(
            num_envs=3,
            batched=True,
            max_steps=8,
            early_stop={
                0: (2, "terminated"),
                1: (4, "success"),
                2: (6, "truncated"),
            },
        )
        runs, dt = record_maniskill_batch(
            env,
            lambda obs: FakeTensor([[0.2, 0.1, 0.0], [0.1, 0.2, 0.1], [0.05, 0.05, 0.0]]),
            ["env_a", "env_b", "env_c"],
            [10, 11, 12],
            steps=10,
        )
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(sorted(runs), [10, 11, 12])
        self.assertEqual(runs[10].name, "env_a")
        self.assertEqual(runs[11].name, "env_b")
        self.assertEqual(runs[12].name, "env_c")
        self.assertEqual(runs[10].outcome, "Failed: terminated at step 2")
        self.assertEqual(runs[11].outcome, "Success")
        self.assertEqual(runs[12].outcome, "No success in 6 steps")
        self.assertEqual(len(runs[10].frames), 2)
        self.assertEqual(len(runs[11].frames), 4)
        self.assertEqual(len(runs[12].frames), 6)
        # Ensure post-reset sentinel 99.0 never leaked into any frozen trajectory.
        for run in runs.values():
            for frame in run.frames:
                self.assertNotIn(99.0, frame[1:4])

        # Mismatched seed count vs env.num_envs
        with self.assertRaises(ValueError):
            record_maniskill_batch(
                env, lambda obs: [[0.0, 0.0, 0.0]], "Bad", [1, 2], steps=2
            )

    def test_missing_urdf_errors(self):
        env_none = FakeManiSkillEnv(urdf_path=None)
        env_none.reset(seed=0)
        run = Run("NoURDF", "ManiSkill")
        maniskill_sample(run, env_none, [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            maniskill_attach_model(run, env_none, [[0.0, 0.0, 0.0]])

        env_missing = FakeManiSkillEnv(urdf_path="/nonexistent/robot_model.urdf")
        with self.assertRaises(FileNotFoundError):
            maniskill_attach_model(run, env_missing, [[0.0, 0.0, 0.0]])

    @unittest.skipUnless(HAS_MUJOCO, "requires mujoco and numpy")
    def test_real_urdf_attach_model_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "mini_arm.urdf"
            urdf.write_text(ARM_URDF, encoding="utf8")

            env = FakeManiSkillEnv(urdf_path=urdf, max_steps=12)
            run_a, dt = record_maniskill(
                env,
                lambda obs: FakeTensor([0.3, 0.2, -0.15]),
                "Baseline",
                seed=42,
                steps=8,
                attach_model=True,
            )
            run_b, _ = record_maniskill(
                env,
                lambda obs: FakeTensor([0.1, -0.25, 0.3]),
                "Candidate",
                seed=42,
                steps=8,
                attach_model=True,
            )
            self.assertTrue(hasattr(run_a, "model"))
            self.assertEqual(len(run_a.motion["poses"]), 8)
            self.assertEqual([j["name"] for j in run_a.model["joints"]], ["joint1", "joint2", "joint3"])

            out = Path(tmp) / "pair.json.gz"
            save(
                out,
                run_a,
                run_b,
                dt=dt,
                seed=42,
                task="ManiSkillArm",
                outcomes=(run_a.outcome, run_b.outcome),
            )
            payload = json.loads(gzip.decompress(out.read_bytes()).decode("utf8"))
            self.assertIsNone(validate(payload[0]))

            # Batched URDF attachment + pair_runs + save_episodes + validate
            vec_env = FakeManiSkillEnv(num_envs=3, batched=True, urdf_path=str(urdf), max_steps=6)
            runs_a, vec_dt = record_maniskill_batch(
                vec_env,
                lambda obs: FakeTensor([[0.2, 0.1, 0.0], [0.1, 0.2, 0.0], [0.0, 0.15, -0.1]]),
                "Baseline",
                [1, 2, 3],
                steps=5,
                attach_model=True,
            )
            runs_b, _ = record_maniskill_batch(
                vec_env,
                lambda obs: FakeTensor([[0.05, -0.1, 0.2], [0.2, -0.05, 0.1], [-0.1, 0.1, 0.2]]),
                "Candidate",
                [1, 2, 3],
                steps=5,
                attach_model=True,
            )
            episodes = pair_runs(runs_a, runs_b, dt=vec_dt, task="ManiSkillBatch")
            batch_out = Path(tmp) / "batch.json.gz"
            save_episodes(batch_out, episodes)
            batch_payload = json.loads(gzip.decompress(batch_out.read_bytes()).decode("utf8"))
            self.assertEqual(len(batch_payload), 3)
            for ep in batch_payload:
                self.assertIsNone(validate(ep))


if __name__ == "__main__":
    unittest.main()
