import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from policydiff import report, Run, save
from policydiff.adapters import tracking, ros2_mcap, lerobot, skeleton, sb3, hdf5, hdf5_episodes
from policydiff.cli import render


class Features(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'test'
        self.a, self.b = Run('A'), Run('B','Hardware')
        for i in range(20):
            self.a.log({'q':i},{'u':i},1)
            self.b.log({'q':i-2},{'u':i},0)

    def test_report(self):
        save(self.path,self.a,self.b,dt=.02, task='</script>')
        self.assertTrue(report(self.path)[0]['regression'])
        self.assertFalse(report(self.path,20)[0]['regression'])
        self.assertIn(r'\u003c/script>',render(self.path))
        self.assertEqual(sum(r['regression'] for r in report()),1)

    def test_tracking(self):
        metrics=tracking(self.a,self.b,'q',.02,4)
        self.assertEqual(metrics['lag_seconds'],.04)
        self.assertEqual(metrics['aligned_rmse'],0)

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'logs extra')
    def test_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({'episode_index':[1,1,2],'timestamp':[.1,0,0],
            'observation.state':[[1.],[2.],[3.]],'action':[[.2],[.3],[.1]]}),self.path)
        r,dt=lerobot(self.path,1,'A')
        self.assertEqual(dt,.1)
        self.assertEqual(r.frames[0][1],2)

    @unittest.skipUnless(importlib.util.find_spec('mcap_ros2'),'logs extra')
    def test_mcap(self):
        from mcap_ros2.writer import Writer
        with Writer(str(self.path)) as writer:
            schema=writer.register_msgdef('sensor_msgs/msg/JointState','string[] name\nfloat64[] position\nfloat64[] effort')
            for i in range(5):
                writer.write_message('/joint_states',schema,{'name':['arm'],'position':[float(i)],'effort':[0.]},log_time=10**8*(i+1))
        r,dt=ros2_mcap(self.path,'A')
        self.assertAlmostEqual(dt,.1)
        self.assertEqual(len(r.frames),5)

    @unittest.skipUnless(importlib.util.find_spec('mujoco'),'sim extra')
    def test_model(self):
        import gymnasium as gym
        path=Path(gym.__file__).parent/'envs/mujoco/assets/hopper.xml'
        skeleton(self.a,path,[[0,1.25,0,0,0,0]]*20)
        self.assertEqual(len(self.a.skeleton['poses'][0]),4)

    @unittest.skipUnless(importlib.util.find_spec('stable_baselines3'),'sb3 extra')
    def test_checkpoint(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        env=gym.make('Pendulum-v1')
        PPO('MlpPolicy',env,n_steps=8,batch_size=8).save(self.path)
        self.assertEqual(len(sb3(self.path,'ppo',env,'A',42,5).frames),5)
        env.close()

    def test_hdf5_missing_extra(self):
        with patch.dict(sys.modules, {'h5py': None}):
            with self.assertRaisesRegex(ValueError, r"pip install 'policydiff\[hdf5\]'"):
                hdf5(self.path, 'A')
            with self.assertRaisesRegex(ValueError, r"pip install 'policydiff\[hdf5\]'"):
                hdf5_episodes(self.path)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_robomimic(self):
        import h5py
        import numpy as np

        h5_path = self.path.with_suffix('.hdf5')
        with h5py.File(h5_path, 'w') as f:
            data = f.create_group('data')
            data.attrs['env_args'] = json.dumps({
                'env_name': 'Lift',
                'type': 1,
                'env_kwargs': {'control_freq': 20},
            })
            for idx, offset in ((0, 0.0), (2, 10.0), (10, 20.0)):
                demo = data.create_group(f'demo_{idx}')
                obs = demo.create_group('obs')
                obs.create_dataset('robot0_eef_pos', data=np.arange(15, dtype=np.float32).reshape(5, 3) + offset)
                obs.create_dataset('robot0_gripper_qpos', data=np.full((5, 2), offset + 1.0, dtype=np.float32))
                obs.create_dataset('contact_flag', data=np.array([0, 1, 1, 0, 1], dtype=np.int32))
                obs.create_dataset('agentview_image', data=np.zeros((5, 8, 8, 3), dtype=np.uint8))
                obs.create_dataset('depth_map', data=np.zeros((5, 8, 8), dtype=np.float32))
                obs.create_dataset('compressed_cam', data=np.zeros((5, 16), dtype=np.uint8))
                demo.create_dataset('actions', data=np.linspace(0, 1, 20, dtype=np.float32).reshape(5, 4) + offset)
                demo.create_dataset('actions_abs', data=np.ones((5, 2), dtype=np.float32) * (offset + 2.0))
                demo.create_dataset('rewards', data=np.array([0.0, 0.0, 0.5, 0.5, 1.0], dtype=np.float32))

        self.assertEqual(hdf5_episodes(h5_path), ['demo_0', 'demo_2', 'demo_10'])

        run_a, dt_a = hdf5(h5_path, 'Baseline')
        self.assertAlmostEqual(dt_a, 0.05)
        self.assertEqual(run_a.source, 'Hardware')
        self.assertEqual(len(run_a.frames), 5)
        self.assertEqual(
            run_a.schema[0],
            [
                'contact_flag',
                'robot0_eef_pos 0',
                'robot0_eef_pos 1',
                'robot0_eef_pos 2',
                'robot0_gripper_qpos 0',
                'robot0_gripper_qpos 1',
            ],
        )
        self.assertEqual(run_a.schema[1], ['Action 0', 'Action 1', 'Action 2', 'Action 3'])
        self.assertAlmostEqual(sum(frame[0] for frame in run_a.frames), 2.0)

        run_b, dt_b = hdf5(h5_path, 'Candidate', demo=2, source='Simulation')
        self.assertAlmostEqual(dt_b, 0.05)
        self.assertEqual(run_b.source, 'Simulation')
        self.assertAlmostEqual(run_b.frames[0][2], 10.0)

        pair_path = self.path.with_suffix('.json')
        save(pair_path, run_a, run_b, dt=dt_a, task='Lift')
        self.assertEqual(len(report(pair_path)), 1)

        filtered, dt_override = hdf5(
            h5_path,
            'Filtered',
            demo='demo_10',
            dt=0.1,
            obs_keys=['robot0_gripper_qpos', 'robot0_eef_pos'],
            action_key='actions_abs',
        )
        self.assertAlmostEqual(dt_override, 0.1)
        self.assertEqual(
            filtered.schema[0],
            [
                'robot0_gripper_qpos 0',
                'robot0_gripper_qpos 1',
                'robot0_eef_pos 0',
                'robot0_eef_pos 1',
                'robot0_eef_pos 2',
            ],
        )
        self.assertEqual(filtered.schema[1], ['Action 0', 'Action 1'])
        self.assertAlmostEqual(filtered.frames[0][1], 21.0)
        self.assertAlmostEqual(filtered.frames[0][6], 22.0)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_libero(self):
        import h5py
        import numpy as np

        h5_path = self.path.with_suffix('.hdf5')
        with h5py.File(h5_path, 'w') as f:
            data = f.create_group('data')
            data.attrs['env_args'] = json.dumps({
                'env_name': 'LIBERO_Spatial',
                'control_freq': 20,
            })
            demo = data.create_group('demo_0')
            obs = demo.create_group('obs')
            obs.create_dataset('ee_pos', data=np.zeros((4, 3), dtype=np.float64))
            obs.create_dataset('gripper_states', data=np.ones((4, 2), dtype=np.float64))
            obs.create_dataset('joint_states', data=np.arange(28, dtype=np.float64).reshape(4, 7))
            obs.create_dataset('agentview_rgb', data=np.zeros((4, 16, 16, 3), dtype=np.uint8))
            obs.create_dataset('eye_in_hand_rgb', data=np.zeros((4, 16, 16, 3), dtype=np.uint8))
            demo.create_dataset('actions', data=np.full((4, 7), 0.25, dtype=np.float64))
            demo.create_dataset('rewards', data=np.array([[0.0], [0.0], [0.0], [1.0]], dtype=np.float64))

        self.assertEqual(hdf5_episodes(h5_path), ['demo_0'])
        run, dt = hdf5(h5_path, 'LIBERO')
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(len(run.frames), 4)
        self.assertEqual(len(run.schema[0]), 3 + 2 + 7)
        self.assertEqual(len(run.schema[1]), 7)
        self.assertFalse(any('rgb' in col for col in run.schema[0]))
        self.assertAlmostEqual(sum(frame[0] for frame in run.frames), 1.0)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_aloha(self):
        import h5py
        import numpy as np

        h5_path = self.path.with_suffix('.hdf5')
        with h5py.File(h5_path, 'w') as f:
            f.attrs['fps'] = 50
            obs = f.create_group('observations')
            obs.create_dataset('qpos', data=np.arange(12, dtype=np.float32).reshape(4, 3))
            obs.create_dataset('qvel', data=np.ones((4, 3), dtype=np.float32))
            obs.create_dataset('effort', data=np.full((4, 3), 2.0, dtype=np.float32))
            imgs = obs.create_group('images')
            imgs.create_dataset('cam_high', data=np.zeros((4, 8, 8, 3), dtype=np.uint8))
            f.create_dataset('action', data=np.full((4, 3), -0.5, dtype=np.float32))
            f.create_dataset('rewards', data=np.array([0.0, 0.25, 0.25, 0.5], dtype=np.float32))

        self.assertEqual(hdf5_episodes(h5_path), ['/'])
        run, dt = hdf5(h5_path, 'ALOHA', demo='/')
        self.assertAlmostEqual(dt, 0.02)
        self.assertEqual(
            run.schema[0],
            [
                'qpos 0', 'qpos 1', 'qpos 2',
                'qvel 0', 'qvel 1', 'qvel 2',
                'effort 0', 'effort 1', 'effort 2',
            ],
        )
        self.assertEqual(run.schema[1], ['Action 0', 'Action 1', 'Action 2'])
        self.assertAlmostEqual(sum(frame[0] for frame in run.frames), 1.0)

        qpos_only, _ = hdf5(h5_path, 'ALOHA', obs_keys=['qpos'])
        self.assertEqual(qpos_only.schema[0], ['qpos 0', 'qpos 1', 'qpos 2'])

        with self.assertRaises(ValueError):
            hdf5(h5_path, 'ALOHA', demo='demo_0')

        # Minimal ALOHA file without fps/dt attrs or optional datasets
        minimal_path = self.path.with_name('aloha_minimal.hdf5')
        with h5py.File(minimal_path, 'w') as f:
            obs = f.create_group('observations')
            obs.create_dataset('qpos', data=np.zeros((3, 2), dtype=np.float32))
            f.create_dataset('action', data=np.ones((3, 2), dtype=np.float32))

        with self.assertRaisesRegex(ValueError, r'dt'):
            hdf5(minimal_path, 'NoRate')

        run_explicit, dt_explicit = hdf5(minimal_path, 'ExplicitDt', dt=0.04)
        self.assertAlmostEqual(dt_explicit, 0.04)
        self.assertEqual(run_explicit.schema[0], ['qpos 0', 'qpos 1'])
        self.assertEqual(sum(frame[0] for frame in run_explicit.frames), 0.0)

        with h5py.File(minimal_path, 'a') as f:
            f.attrs['dt'] = 0.025
        _, dt_attr = hdf5(minimal_path, 'AttrDt')
        self.assertAlmostEqual(dt_attr, 0.025)

    @unittest.skipUnless(
        importlib.util.find_spec('h5py') and importlib.util.find_spec('numpy'),
        'hdf5 extra',
    )
    def test_hdf5_errors(self):
        import h5py
        import numpy as np

        with self.assertRaises(ValueError):
            hdf5(self.path.with_name('nonexistent.hdf5'), 'Missing')

        bad_file = self.path.with_name('not_hdf5.hdf5')
        bad_file.write_text('not an hdf5 file', encoding='utf8')
        with self.assertRaises(ValueError):
            hdf5(bad_file, 'Bad')

        unknown_path = self.path.with_name('unknown.hdf5')
        with h5py.File(unknown_path, 'w') as f:
            f.create_dataset('foo', data=np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            hdf5_episodes(unknown_path)
        with self.assertRaises(ValueError):
            hdf5(unknown_path, 'Unknown', dt=0.05)

        mismatch_path = self.path.with_name('mismatch.hdf5')
        with h5py.File(mismatch_path, 'w') as f:
            data = f.create_group('data')
            demo = data.create_group('demo_0')
            obs = demo.create_group('obs')
            obs.create_dataset('q', data=np.zeros((5, 2), dtype=np.float32))
            obs.create_dataset('img', data=np.zeros((5, 4, 4, 3), dtype=np.uint8))
            demo.create_dataset('actions', data=np.zeros((4, 2), dtype=np.float32))

        with self.assertRaisesRegex(ValueError, r'frames'):
            hdf5(mismatch_path, 'Mismatch', dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'BadDemo', demo='demo_99', dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'BadObs', obs_keys=['missing'], dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'ImgObs', obs_keys=['img'], dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'EmptyObs', obs_keys=[], dt=0.05)
        with self.assertRaises(ValueError):
            hdf5(mismatch_path, 'BadDt', dt=0.0)
