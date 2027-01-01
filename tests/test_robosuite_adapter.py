"""Unit and MuJoCo-backed tests for the direct robosuite recording adapter."""

import base64
import importlib.util
import io
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from policydiff.adapters import (
    record_robosuite,
    robosuite_attach_model,
    robosuite_sample,
)
from policydiff.artifacts import validate
from policydiff.recorder import Run, save

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PILLOW = importlib.util.find_spec("PIL") is not None
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None

ARM_XML = """<mujoco model="robosuite_mock_arm">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.7 0.7 0.7" specular="0.2 0.2 0.2"/>
  </visual>
  <worldbody>
    <light pos="0.4 -0.6 1.5" dir="-0.2 0.3 -1" diffuse="0.9 0.9 0.9"/>
    <body name="pedestal" pos="0 0 0.05">
      <geom name="pedestal_geom" type="cylinder" size="0.09 0.05" rgba="0.22 0.25 0.3 1"/>
      <body name="link1" pos="0 0 0.07">
        <joint name="robot0_shoulder_pan" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.5"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 0 0 0.22" size="0.036" rgba="0.82 0.85 0.9 1"/>
        <body name="link2" pos="0 0 0.22">
          <joint name="robot0_shoulder_lift" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="1.2"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 0.26 0 0.08" size="0.03" rgba="0.26 0.56 0.92 1"/>
          <body name="link3" pos="0.26 0 0.08">
            <joint name="robot0_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="0.8"/>
            <geom name="link3_geom" type="capsule" fromto="0 0 0 0.22 0 -0.05" size="0.025" rgba="0.88 0.9 0.94 1"/>
            <body name="wrist" pos="0.22 0 -0.05">
              <geom name="wrist_geom" type="box" size="0.03 0.045 0.022" rgba="0.18 0.2 0.24 1"/>
              <site name="robot0_eef" pos="0.04 0 0" size="0.015" rgba="0.98 0.45 0.15 1"/>
              <body name="finger_left" pos="0.03 0.02 0">
                <joint name="robot0_gripper_left" type="slide" axis="0 1 0" range="-0.01 0.03" damping="0.4"/>
                <geom name="finger_left_geom" type="box" size="0.032 0.008 0.014" rgba="0.96 0.62 0.14 1"/>
              </body>
              <body name="finger_right" pos="0.03 -0.02 0">
                <joint name="robot0_gripper_right" type="slide" axis="0 -1 0" range="-0.01 0.03" damping="0.4"/>
                <geom name="finger_right_geom" type="box" size="0.032 0.008 0.014" rgba="0.96 0.62 0.14 1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_pan" joint="robot0_shoulder_pan" kp="25"/>
    <position name="act_lift" joint="robot0_shoulder_lift" kp="25"/>
    <position name="act_elbow" joint="robot0_elbow" kp="18"/>
    <position name="act_grip_l" joint="robot0_gripper_left" kp="40"/>
    <position name="act_grip_r" joint="robot0_gripper_right" kp="40"/>
  </actuator>
</mujoco>
"""


def _single_arm_obs():
    return {
        "robot0_joint_pos": [0.1, -0.2, 0.3],
        "robot0_joint_pos_cos": [0.995, 0.98, 0.955],
        "robot0_joint_pos_sin": [0.1, -0.199, 0.296],
        "robot0_joint_vel": [0.01, -0.02, 0.03],
        "robot0_eef_pos": [0.4, 0.1, 0.3],
        "robot0_eef_quat": [0.0, 0.0, 0.707, 0.707],
        "robot0_gripper_qpos": [0.02, -0.02],
        "robot0_gripper_qvel": [0.001, -0.001],
        "object-state": [0.5, 0.0, 0.02],
    }


class _MockSimModel:
    def __init__(self, xml):
        self._xml = xml

    def get_xml(self):
        return self._xml


class _MockSim:
    def __init__(self, xml, data):
        self.model = _MockSimModel(xml)
        self.data = data


class MockRobosuiteArmEnv:
    """Minimal MuJoCo-backed robosuite-style arm env for testing."""

    def __init__(self, control_freq=20.0, *, gymnasium_api=False, success_step=None):
        import mujoco
        import numpy as np

        self._mj = mujoco
        self._np = np
        self.control_freq = control_freq
        self._gymnasium_api = gymnasium_api
        self._success_step = success_step
        self._xml = ARM_XML
        self._model = mujoco.MjModel.from_xml_string(self._xml)
        self._data = mujoco.MjData(self._model)
        self.sim = _MockSim(self._xml, self._data)
        self._eef_site = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "robot0_eef")
        self._step_count = 0
        self.seed_calls = []

    def seed(self, seed):
        self.seed_calls.append(seed)

    def _obs(self):
        np = self._np
        self._mj.mj_forward(self._model, self._data)
        rot = self._data.site_xmat[self._eef_site].reshape(9)
        quat_wxyz = np.zeros(4)
        self._mj.mju_mat2Quat(quat_wxyz, rot)
        # robosuite reports xyzw quaternions
        eef_quat = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        return {
            "robot0_joint_pos": self._data.qpos[:3].copy(),
            "robot0_joint_vel": self._data.qvel[:3].copy(),
            "robot0_eef_pos": self._data.site_xpos[self._eef_site].copy(),
            "robot0_eef_quat": eef_quat,
            "robot0_gripper_qpos": self._data.qpos[3:5].copy(),
            "robot0_gripper_qvel": self._data.qvel[3:5].copy(),
        }

    def reset(self):
        self._mj.mj_resetData(self._model, self._data)
        self._data.qpos[:3] = [0.0, -0.3, 0.4]
        self._data.qpos[3:5] = [0.015, 0.015]
        self._step_count = 0
        obs = self._obs()
        if self._gymnasium_api:
            return obs, {"reset": True}
        return obs

    def _check_success(self):
        return self._success_step is not None and self._step_count >= self._success_step

    def step(self, action):
        np = self._np
        act = np.asarray(action, dtype=float)
        self._data.ctrl[: len(act)] = act
        substeps = max(1, int(round((1.0 / self.control_freq) / self._model.opt.timestep)))
        for _ in range(substeps):
            self._mj.mj_step(self._model, self._data)
        self._step_count += 1
        obs = self._obs()
        eef = obs["robot0_eef_pos"]
        reward = float(-np.linalg.norm(eef - np.array([0.42, 0.12, 0.35])))
        success = self._check_success()
        info = {"success": success}
        if self._gymnasium_api:
            return obs, reward, False, False, info
        return obs, reward, success, info


class RobosuiteAdapterTests(unittest.TestCase):
    def test_lazy_imports_keep_base_dependency_free(self):
        code = (
            "import sys; "
            "import policydiff.robosuite_adapter; "
            "import policydiff.adapters; "
            "loaded = {m.split('.')[0] for m in sys.modules}; "
            "bad = loaded & {'robosuite', 'mujoco', 'numpy', 'PIL'}; "
            "assert not bad, f'Unexpected heavy imports: {sorted(bad)}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_single_arm_extraction_and_deterministic_names(self):
        run = Run("SingleArm", "robosuite")
        obs = _single_arm_obs()
        robosuite_sample(run, obs, [0.2, -0.1, 0.05, 1.0], reward=1.5)
        self.assertEqual(
            run.schema[0],
            [
                "robot0_joint_0",
                "robot0_joint_1",
                "robot0_joint_2",
                "robot0_joint_vel_0",
                "robot0_joint_vel_1",
                "robot0_joint_vel_2",
                "robot0_eef_x",
                "robot0_eef_y",
                "robot0_eef_z",
                "robot0_eef_qx",
                "robot0_eef_qy",
                "robot0_eef_qz",
                "robot0_eef_qw",
                "robot0_gripper_0",
                "robot0_gripper_1",
                "robot0_gripper_vel_0",
                "robot0_gripper_vel_1",
            ],
        )
        self.assertEqual(run.schema[1], ["action_0", "action_1", "action_2", "action_3"])
        self.assertEqual(run.frames[0][0], 1.5)
        self.assertIsNone(run.frames[0][-1])

    def test_cos_sin_fallback_only_when_joint_pos_absent(self):
        run = Run("Fallback", "robosuite")
        obs = {
            "robot0_joint_pos_cos": [1.0, 0.0],
            "robot0_joint_pos_sin": [0.0, 1.0],
            "robot0_eef_pos": [0.1, 0.2, 0.3],
        }
        robosuite_sample(run, obs, [0.5], include_velocities=False, include_gripper=False)
        self.assertEqual(
            run.schema[0],
            [
                "robot0_joint_cos_0",
                "robot0_joint_cos_1",
                "robot0_joint_sin_0",
                "robot0_joint_sin_1",
                "robot0_eef_x",
                "robot0_eef_y",
                "robot0_eef_z",
            ],
        )

    def test_dual_arm_prefix_auto_detection_and_filtering(self):
        obs = {
            "robot1_joint_pos": [1.0, 1.1],
            "robot1_eef_pos": [0.2, -0.3, 0.4],
            "robot1_gripper_qpos": [0.01],
            "robot0_joint_pos": [0.0, 0.1],
            "robot0_eef_pos": [0.2, 0.3, 0.4],
            "robot0_gripper_qpos": [0.02],
            "robot2_eye_in_hand_image": None,  # image-only prefix should be ignored
        }
        run = Run("DualArm", "robosuite")
        robosuite_sample(run, obs, [0.1, 0.2, 0.3, 0.4])
        # Sorted numerically: robot0_ before robot1_
        self.assertEqual(
            run.schema[0],
            [
                "robot0_joint_0",
                "robot0_joint_1",
                "robot0_eef_x",
                "robot0_eef_y",
                "robot0_eef_z",
                "robot0_gripper_0",
                "robot1_joint_0",
                "robot1_joint_1",
                "robot1_eef_x",
                "robot1_eef_y",
                "robot1_eef_z",
                "robot1_gripper_0",
            ],
        )

        filtered = Run("SingleFiltered", "robosuite")
        robosuite_sample(filtered, obs, [0.1, 0.2], robots=["robot1"])
        self.assertTrue(all(name.startswith("robot1_") for name in filtered.schema[0]))

    def test_optional_flags_disable_sections(self):
        run = Run("Minimal", "robosuite")
        robosuite_sample(
            run,
            _single_arm_obs(),
            [0.0],
            include_velocities=False,
            include_gripper=False,
            include_eef=False,
        )
        self.assertEqual(run.schema[0], ["robot0_joint_0", "robot0_joint_1", "robot0_joint_2"])

    def test_rejects_non_finite_values_and_bools(self):
        for bad_obs, bad_action, bad_reward in [
            ({"robot0_joint_pos": [float("nan"), 0.0]}, [0.0], 0.0),
            ({"robot0_joint_pos": [float("inf"), 0.0]}, [0.0], 0.0),
            ({"robot0_joint_pos": [0.0, 0.0]}, [float("-inf")], 0.0),
            ({"robot0_joint_pos": [0.0, 0.0]}, [0.0], float("nan")),
            ({"robot0_joint_pos": [True, 0.0]}, [0.0], 0.0),
        ]:
            run = Run("Bad", "robosuite")
            with self.assertRaises(ValueError):
                robosuite_sample(run, bad_obs, bad_action, reward=bad_reward)

    def test_rejects_invalid_control_freq_and_defaults_safely(self):
        class _FakeEnv:
            def __init__(self, freq):
                if freq != "absent":
                    self.control_freq = freq

            def reset(self):
                return {"robot0_joint_pos": [0.0]}

            def step(self, action):
                return {"robot0_joint_pos": [0.1]}, 0.0, False, {}

        for bad_freq in (0, -10, float("nan"), float("inf"), True, "20"):
            with self.assertRaises(ValueError):
                record_robosuite(_FakeEnv(bad_freq), lambda obs: [0.0], "Bad", steps=2)

        run, dt = record_robosuite(_FakeEnv("absent"), lambda obs: [0.0], "DefaultFreq", steps=3)
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(run.outcome, "Time limit")
        self.assertEqual(len(run.frames), 3)

    def test_reset_step_variants_and_outcomes(self):
        # 1) Classic dict reset + 4-tuple step + env._check_success()
        class _ClassicEnv:
            control_freq = 25.0

            def __init__(self):
                self.t = 0
                self.seeded = None

            def seed(self, s):
                self.seeded = s

            def reset(self):
                self.t = 0
                return {"robot0_joint_pos": [0.0, 0.0]}

            def _check_success(self):
                return self.t >= 3

            def step(self, action):
                self.t += 1
                return {"robot0_joint_pos": [float(self.t), 0.0]}, 1.0, False, {}

        env = _ClassicEnv()
        run, dt = record_robosuite(env, lambda o: [0.5], "Classic", seed=42, steps=10)
        self.assertAlmostEqual(dt, 0.04)
        self.assertEqual(env.seeded, 42)
        self.assertEqual(run.outcome, "Success")
        self.assertEqual(len(run.frames), 3)

        # 2) Gymnasium (obs, info) reset + 5-tuple step + info["success"]
        class _GymEnv:
            control_freq = 50.0

            def __init__(self):
                self.t = 0
                self.reset_seed = None

            def reset(self, seed=None):
                self.reset_seed = seed
                self.t = 0
                return {"robot0_joint_pos": [0.0]}, {"ok": True}

            def step(self, action):
                self.t += 1
                return {"robot0_joint_pos": [float(self.t)]}, 0.5, self.t >= 2, False, {"success": self.t >= 2}

        gym_env = _GymEnv()
        run_g, dt_g = record_robosuite(gym_env, lambda o: [0.1], "Gym", seed=7, steps=10)
        self.assertAlmostEqual(dt_g, 0.02)
        self.assertEqual(gym_env.reset_seed, 7)
        self.assertEqual(run_g.outcome, "Success")
        self.assertEqual(len(run_g.frames), 2)

        # 3) Terminated outcome without success
        class _TermEnv:
            control_freq = 10.0

            def __init__(self):
                self.t = 0

            def reset(self):
                self.t = 0
                return {"robot0_joint_pos": [0.0]}

            def step(self, action):
                self.t += 1
                return {"robot0_joint_pos": [float(self.t)]}, 0.0, self.t >= 4, False, {}

        run_t, dt_t = record_robosuite(_TermEnv(), lambda o: [0.0], "Term", steps=10)
        self.assertAlmostEqual(dt_t, 0.1)
        self.assertEqual(run_t.outcome, "Terminated")
        self.assertEqual(len(run_t.frames), 4)

        # 4) The env checks for success and never sees it
        class _FailEnv(_TermEnv):
            def _check_success(self):
                return False

        run_f, _ = record_robosuite(_FailEnv(), lambda o: [0.0], "Fail", steps=10)
        self.assertEqual(run_f.outcome, "Failed: terminated at step 4")
        run_n, _ = record_robosuite(_FailEnv(), lambda o: [0.0], "Fail", steps=2)
        self.assertEqual(run_n.outcome, "No success in 2 steps")

    @unittest.skipUnless(HAS_NUMPY and HAS_PILLOW, "requires numpy and pillow")
    def test_camera_flip_and_jpeg_downscale(self):
        import numpy as np
        from PIL import Image

        # Top half bright red, bottom half bright blue (OpenGL upside-down image).
        img = np.zeros((160, 320, 3), dtype=np.uint8)
        img[:80, :, 0] = 255
        img[80:, :, 2] = 255
        obs = {
            "robot0_joint_pos": [0.1, 0.2],
            "agentview_image": img,
            "robot0_eye_in_hand_image": img,
        }

        flipped_run = Run("Flipped", "robosuite")
        robosuite_sample(flipped_run, obs, [0.0], camera="agentview", image_size=128, flip_image=True)
        decoded_flip = Image.open(io.BytesIO(base64.b64decode(flipped_run.frames[0][-1])))
        self.assertEqual(decoded_flip.format, "JPEG")
        self.assertLessEqual(decoded_flip.width, 128)
        self.assertLessEqual(decoded_flip.height, 128)
        self.assertEqual((decoded_flip.width, decoded_flip.height), (128, 64))
        # After vertical flip, top pixel should be blue and bottom pixel should be red.
        top_px = decoded_flip.getpixel((10, 5))
        bot_px = decoded_flip.getpixel((10, 58))
        self.assertGreater(top_px[2], top_px[0])
        self.assertGreater(bot_px[0], bot_px[2])

        raw_run = Run("NoFlip", "robosuite")
        robosuite_sample(
            raw_run,
            obs,
            [0.0],
            camera="robot0_eye_in_hand_image",
            image_size=64,
            flip_image=False,
        )
        decoded_raw = Image.open(io.BytesIO(base64.b64decode(raw_run.frames[0][-1])))
        self.assertEqual((decoded_raw.width, decoded_raw.height), (64, 32))
        top_raw = decoded_raw.getpixel((10, 5))
        self.assertGreater(top_raw[0], top_raw[2])

    @unittest.skipUnless(HAS_MUJOCO and HAS_NUMPY, "requires mujoco and numpy")
    def test_mujoco_backed_record_attach_validate_and_export(self):
        import numpy as np

        from policydiff.cli import read

        env = MockRobosuiteArmEnv(control_freq=20.0)

        def baseline(obs):
            t = obs["robot0_joint_pos"][0]
            return np.array([0.45 * math.sin(t + 0.4), -0.3, 0.35, 0.02, 0.02])

        def candidate(obs):
            return np.array([0.65, -0.55, 0.75, 0.005, 0.005])

        run_a, dt_a = record_robosuite(
            env, baseline, "Baseline", seed=0, steps=20, attach_model=True
        )
        run_b, dt_b = record_robosuite(
            env, candidate, "Candidate", seed=0, steps=20, attach_model=True
        )
        self.assertAlmostEqual(dt_a, 0.05)
        self.assertAlmostEqual(dt_b, 0.05)
        self.assertEqual(len(run_a.frames), 20)
        self.assertEqual(len(run_a.motion["qpos"]), 20)
        self.assertEqual(len(run_a.motion["poses"]), 20)
        self.assertIn("geoms", run_a.model)

        with tempfile.TemporaryDirectory() as tmp:
            pair_path = Path(tmp) / "robosuite-pair.json.gz"
            html_path = Path(tmp) / "robosuite-3d.html"
            save(
                pair_path,
                run_a,
                run_b,
                dt=dt_a,
                seed=0,
                task="RobosuiteArmReach",
                outcomes=(run_a.outcome, run_b.outcome),
            )
            loaded = read(pair_path)
            validate(loaded[0])
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "export",
                    str(html_path),
                    "--file",
                    str(pair_path),
                    "--no-demos",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            html = html_path.read_text(encoding="utf8")
            self.assertIn("RobosuiteArmReach", html)
            self.assertIn("robot0_eef_x", html)

    @unittest.skipUnless(HAS_MUJOCO and HAS_NUMPY, "requires mujoco and numpy")
    def test_robosuite_attach_model_rejects_missing_model(self):
        run = Run("NoModel", "robosuite")
        robosuite_sample(run, {"robot0_joint_pos": [0.0]}, [0.0])
        with self.assertRaises(ValueError):
            robosuite_attach_model(run, object(), [[0.0]])


if __name__ == "__main__":
    unittest.main()
