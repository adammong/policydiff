import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from policydiff import PolicyRunner, SB3Runner, evaluate_runners, report, Run, save
from policydiff.adapters import tracking, ros2_mcap, lerobot, skeleton, sb3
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
        runner=SB3Runner.load(self.path,'ppo',name='PPO')
        self.assertIsInstance(runner,PolicyRunner)
        eps=evaluate_runners(env,runner,runner,seeds=[42],steps=5,same_input=True)
        self.assertEqual(len(eps[0]['same_input']),5)
        for frame,alt in zip(eps[0]['runs'][0]['frames'],eps[0]['same_input']):
            self.assertAlmostEqual(frame[4],alt[0],places=6)
        env.close()
