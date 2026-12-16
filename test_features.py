import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from policydiff import report, Run, save
from policydiff.adapters import (
    _lerobot_feature_names,
    _lerobot_fps,
    _lerobot_info,
    _lerobot_interval,
    _lerobot_layout,
    lerobot,
    lerobot_episodes,
    ros2_mcap,
    sb3,
    skeleton,
    tracking,
)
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

    def test_lerobot_info_and_feature_names(self):
        root = self.path.parent / 'lerobot_meta'
        (root / 'meta').mkdir(parents=True)
        info_data = {
            'codebase_version': 'v3.0',
            'fps': 25,
            'features': {
                'observation.state': {'names': ['shoulder', 'elbow']},
                'action': {'names': {'motors': ['cmd_shoulder', 'cmd_elbow']}},
                'nested': {'names': [['a', 'b']]},
                'bimanual': {'names': {'left': ['x', 'y'], 'right': ['x', 'y']}},
                'dup': {'names': ['j0', 'j0']},
                'blank': {'names': ['j0', '  ']},
                'null_names': {'names': None},
            },
        }
        (root / 'meta' / 'info.json').write_text(json.dumps(info_data), encoding='utf8')

        info = _lerobot_info(root)
        self.assertEqual(_lerobot_fps(info), 25.0)
        self.assertEqual(_lerobot_feature_names(info, 'observation.state', 'State', 2),
                         ['shoulder', 'elbow'])
        self.assertEqual(_lerobot_feature_names(info, 'action', 'Action', 2),
                         ['cmd_shoulder', 'cmd_elbow'])
        self.assertEqual(_lerobot_feature_names(info, 'nested', 'State', 2), ['a', 'b'])
        self.assertEqual(_lerobot_feature_names(info, 'bimanual', 'State', 4),
                         ['left.x', 'left.y', 'right.x', 'right.y'])
        # Width mismatch, duplicate names, blanks and missing specs fall back cleanly.
        self.assertEqual(_lerobot_feature_names(info, 'observation.state', 'State', 3),
                         ['State 0', 'State 1', 'State 2'])
        self.assertEqual(_lerobot_feature_names(info, 'dup', 'State', 2), ['State 0', 'State 1'])
        self.assertEqual(_lerobot_feature_names(info, 'blank', 'State', 2), ['State 0', 'State 1'])
        self.assertEqual(_lerobot_feature_names(info, 'null_names', 'Action', 2),
                         ['Action 0', 'Action 1'])
        self.assertEqual(_lerobot_feature_names(None, 'action', 'Action', 2),
                         ['Action 0', 'Action 1'])

        # Interval resolution supports fps fallback when timestamps are absent.
        self.assertAlmostEqual(_lerobot_interval(None, fps=25.0, sample_count=3), 0.04)
        self.assertAlmostEqual(_lerobot_interval([None, None], fps=20.0, sample_count=2), 0.05)
        self.assertAlmostEqual(_lerobot_interval([0.0, 0.1, 0.2], fps=25.0), 0.1)
        with self.assertRaises(ValueError):
            _lerobot_interval(None, fps=None, sample_count=3)
        with self.assertRaises(ValueError):
            _lerobot_interval(None, fps=25.0, sample_count=1)
        with self.assertRaises(ValueError):
            _lerobot_interval([0.0, 0.1, 0.5], fps=10.0)

        # Missing or malformed meta/info.json raises clear ValueError.
        missing = self.path.parent / 'missing_info'
        missing.mkdir()
        with self.assertRaisesRegex(ValueError, 'meta/info.json'):
            _lerobot_info(missing)
        bad = self.path.parent / 'bad_info'
        (bad / 'meta').mkdir(parents=True)
        (bad / 'meta' / 'info.json').write_text('{not json', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Invalid LeRobot meta/info.json'):
            _lerobot_info(bad)
        (bad / 'meta' / 'info.json').write_text('[1, 2]', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'expected JSON object'):
            _lerobot_info(bad)

    def test_lerobot_layout_detection_and_jsonl_episodes(self):
        # v2 layout with meta/episodes.jsonl (works without pyarrow).
        v2 = self.path.parent / 'v2_meta_only'
        (v2 / 'meta').mkdir(parents=True)
        (v2 / 'data' / 'chunk-000').mkdir(parents=True)
        (v2 / 'meta' / 'info.json').write_text(json.dumps({'codebase_version': 'v2.1', 'fps': 30}),
                                               encoding='utf8')
        (v2 / 'meta' / 'episodes.jsonl').write_text(
            '{"episode_index": 2, "length": 4}\n{"episode_index": 0, "length": 3}\n',
            encoding='utf8',
        )
        (v2 / 'data' / 'chunk-000' / 'episode_000000.parquet').write_bytes(b'')
        self.assertEqual(_lerobot_layout(v2)['layout'], 'v2')
        self.assertEqual(lerobot_episodes(v2), [0, 2])

        # v3 layout detected by file-XXX.parquet shards.
        v3 = self.path.parent / 'v3_meta_only'
        (v3 / 'meta').mkdir(parents=True)
        (v3 / 'data' / 'chunk-000').mkdir(parents=True)
        (v3 / 'meta' / 'info.json').write_text(json.dumps({'fps': 30}), encoding='utf8')
        (v3 / 'data' / 'chunk-000' / 'file-000.parquet').write_bytes(b'')
        self.assertEqual(_lerobot_layout(v3)['layout'], 'v3')

        # Unrecognized directory layouts raise ValueError.
        bad = self.path.parent / 'unrecognized'
        (bad / 'meta').mkdir(parents=True)
        (bad / 'data' / 'chunk-000').mkdir(parents=True)
        (bad / 'meta' / 'info.json').write_text(json.dumps({'fps': 30}), encoding='utf8')
        (bad / 'data' / 'chunk-000' / 'unknown.parquet').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'Unrecognized LeRobot dataset layout'):
            lerobot_episodes(bad)
        with self.assertRaisesRegex(ValueError, 'Unrecognized LeRobot dataset layout'):
            lerobot(bad, 0, 'A')

        # Unsupported codebase_version raises ValueError.
        (bad / 'meta' / 'info.json').write_text(json.dumps({'codebase_version': 'v1.6'}),
                                                encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Unsupported LeRobot dataset version'):
            _lerobot_layout(bad)

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'logs extra')
    def test_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({'episode_index':[1,1,2],'timestamp':[.1,0,0],
            'observation.state':[[1.],[2.],[3.]],'action':[[.2],[.3],[.1]]}),self.path)
        self.assertEqual(lerobot_episodes(self.path), [1, 2])
        r,dt=lerobot(self.path,1,'A')
        self.assertEqual(dt,.1)
        self.assertEqual(r.schema, [['State 0'], ['Action 0']])
        self.assertEqual(r.frames[0][1],2)
        with self.assertRaisesRegex(ValueError, 'Episode 99 not found'):
            lerobot(self.path, 99, 'A')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'logs extra')
    def test_lerobot_v2_dataset_directory(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_v2'
        (root / 'meta').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v2.1',
            'chunks_size': 1000,
            'fps': 20,
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'features': {
                'observation.state': {'names': {'motors': ['q0', 'q1']}},
                'action': {'names': ['u0', 'u1']},
            },
        }), encoding='utf8')
        (root / 'meta' / 'episodes.jsonl').write_text(
            '{"episode_index": 0, "length": 3}\n{"episode_index": 2, "length": 3}\n',
            encoding='utf8',
        )
        pq.write_table(pa.table({
            'episode_index': [0, 0, 0],
            'frame_index': [0, 1, 2],
            'timestamp': [0.0, 0.05, 0.10],
            'observation.state': [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            'action': [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],
        }), root / 'data' / 'chunk-000' / 'episode_000000.parquet')
        pq.write_table(pa.table({
            'episode_index': [2, 2, 2],
            'frame_index': [2, 0, 1],
            'timestamp': [0.10, 0.0, 0.05],
            'observation.state': [[3.0, 4.0], [1.0, 2.0], [2.0, 3.0]],
            'action': [[0.3, 0.4], [0.1, 0.2], [0.2, 0.3]],
        }), root / 'data' / 'chunk-000' / 'episode_000002.parquet')

        self.assertEqual(lerobot_episodes(root), [0, 2])
        run, dt = lerobot(root, 2, 'V2Run')
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(run.schema, [['q0', 'q1'], ['u0', 'u1']])
        self.assertEqual(len(run.frames), 3)
        self.assertEqual([f[1:5] for f in run.frames], [
            [1.0, 2.0, 0.1, 0.2],
            [2.0, 3.0, 0.2, 0.3],
            [3.0, 4.0, 0.3, 0.4],
        ])
        with self.assertRaisesRegex(ValueError, 'Episode 1 not found'):
            lerobot(root, 1, 'V2Run')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'logs extra')
    def test_lerobot_v3_dataset_directory(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_v3'
        (root / 'meta' / 'episodes' / 'chunk-000').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v3.0',
            'chunks_size': 1000,
            'fps': 10,
            'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
            'features': {
                'observation.state': {'names': ['shoulder_pan', 'elbow_flex']},
                'action': {'names': ['cmd_pan', 'cmd_elbow']},
            },
        }), encoding='utf8')
        pq.write_table(pa.table({
            'episode_index': [0, 1, 2],
            'data/chunk_index': [0, 0, 0],
            'data/file_index': [0, 0, 0],
            'length': [2, 3, 2],
        }), root / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet')
        pq.write_table(pa.table({
            'episode_index': [0, 0, 1, 1, 1, 2, 2],
            'frame_index': [0, 1, 2, 0, 1, 0, 1],
            'timestamp': [0.0, 0.1, 0.2, 0.0, 0.1, 0.0, 0.1],
            'observation.state': [
                [0.0, 0.0], [0.1, 0.1],
                [1.2, 2.2], [1.0, 2.0], [1.1, 2.1],
                [9.0, 9.0], [9.1, 9.1],
            ],
            'action': [
                [0.0, 0.0], [0.1, 0.1],
                [0.2, -0.2], [0.0, 0.0], [0.1, -0.1],
                [1.0, 1.0], [1.1, 1.1],
            ],
        }), root / 'data' / 'chunk-000' / 'file-000.parquet')

        self.assertEqual(lerobot_episodes(root), [0, 1, 2])
        run, dt = lerobot(root, 1, 'V3Run')
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run.schema, [['shoulder_pan', 'elbow_flex'], ['cmd_pan', 'cmd_elbow']])
        self.assertEqual([f[1:5] for f in run.frames], [
            [1.0, 2.0, 0.0, 0.0],
            [1.1, 2.1, 0.1, -0.1],
            [1.2, 2.2, 0.2, -0.2],
        ])
        with self.assertRaisesRegex(ValueError, 'Episode 7 not found'):
            lerobot(root, 7, 'V3Run')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'logs extra')
    def test_lerobot_v3_episode_spanning_shards(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.path.parent / 'lerobot_v3_span'
        (root / 'meta' / 'episodes' / 'chunk-000').mkdir(parents=True)
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        (root / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v3.0',
            'fps': 10,
            'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
            'features': {
                'observation.state': {'names': ['joint_a', 'joint_b']},
                'action': {'names': ['act_a']},
            },
        }), encoding='utf8')
        pq.write_table(pa.table({
            'episode_index': [0, 1, 2],
            'data/chunk_index': [0, 0, 0],
            'data/file_index': [0, 0, 1],
            'length': [2, 5, 2],
        }), root / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet')
        # Shard 0 holds episode 0 and the first two frames of episode 1.
        pq.write_table(pa.table({
            'episode_index': [0, 0, 1, 1],
            'frame_index': [0, 1, 0, 1],
            'timestamp': [0.0, 0.1, 0.0, 0.1],
            'observation.state': [[0.0, 0.0], [0.1, 0.1], [1.0, 10.0], [2.0, 20.0]],
            'action': [[0.0], [0.1], [0.1], [0.2]],
        }), root / 'data' / 'chunk-000' / 'file-000.parquet')
        # Shard 1 holds the remaining three frames of episode 1 and episode 2.
        pq.write_table(pa.table({
            'episode_index': [1, 1, 1, 2, 2],
            'frame_index': [4, 2, 3, 0, 1],
            'timestamp': [0.4, 0.2, 0.3, 0.0, 0.1],
            'observation.state': [[5.0, 50.0], [3.0, 30.0], [4.0, 40.0], [9.0, 9.0], [9.1, 9.1]],
            'action': [[0.5], [0.3], [0.4], [1.0], [1.1]],
        }), root / 'data' / 'chunk-000' / 'file-001.parquet')

        self.assertEqual(lerobot_episodes(root), [0, 1, 2])
        run, dt = lerobot(root, 1, 'Spanning')
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run.schema, [['joint_a', 'joint_b'], ['act_a']])
        self.assertEqual([f[1:4] for f in run.frames], [
            [1.0, 10.0, 0.1],
            [2.0, 20.0, 0.2],
            [3.0, 30.0, 0.3],
            [4.0, 40.0, 0.4],
            [5.0, 50.0, 0.5],
        ])

        # Also verify fps fallback without timestamp column and without meta/episodes index.
        no_ts = self.path.parent / 'lerobot_v3_no_ts'
        (no_ts / 'meta').mkdir(parents=True)
        (no_ts / 'data' / 'chunk-000').mkdir(parents=True)
        (no_ts / 'meta' / 'info.json').write_text(json.dumps({
            'codebase_version': 'v3.0',
            'fps': 25,
        }), encoding='utf8')
        pq.write_table(pa.table({
            'episode_index': [3, 3],
            'frame_index': [0, 1],
            'observation.state': [[1.0], [2.0]],
            'action': [[0.5], [0.6]],
        }), no_ts / 'data' / 'chunk-000' / 'file-000.parquet')
        pq.write_table(pa.table({
            'episode_index': [3],
            'frame_index': [2],
            'observation.state': [[3.0]],
            'action': [[0.7]],
        }), no_ts / 'data' / 'chunk-000' / 'file-001.parquet')
        self.assertEqual(lerobot_episodes(no_ts), [3])
        run_no_ts, dt_no_ts = lerobot(no_ts, 3, 'NoTS')
        self.assertAlmostEqual(dt_no_ts, 0.04)
        self.assertEqual(run_no_ts.schema, [['State 0'], ['Action 0']])
        self.assertEqual([f[1] for f in run_no_ts.frames], [1.0, 2.0, 3.0])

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
