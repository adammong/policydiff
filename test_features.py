import contextlib
import importlib.metadata
import importlib.util
import io
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from policydiff import __version__, get_version, report, Run, save
from policydiff.adapters import tracking, ros2_mcap, lerobot, skeleton, sb3
from policydiff.cli import _parse_pyproject_version, _read_pyproject_version, main, render


def _pyproject_version():
    text = (Path(__file__).resolve().parent / "pyproject.toml").read_text(encoding="utf8")
    try:
        import tomllib
    except ImportError:
        match = re.search(r'(?ms)^\[project\]\s.*?^version\s*=\s*"([^"]+)"', text)
        assert match is not None
        return match.group(1)
    return tomllib.loads(text)["project"]["version"]


class Features(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'test'
        self.a, self.b = Run('A'), Run('B','Hardware')
        for i in range(20):
            self.a.log({'q':i},{'u':i},1)
            self.b.log({'q':i-2},{'u':i},0)

    def test_version(self):
        expected = _pyproject_version()
        self.assertEqual(__version__, expected)
        self.assertEqual(get_version(), expected)

        with mock.patch(
            "policydiff.cli.importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError,
        ):
            self.assertEqual(get_version(), expected)

        with mock.patch(
            "policydiff.cli.importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError,
        ), mock.patch("policydiff.cli._read_pyproject_version", return_value=None):
            self.assertEqual(get_version(), "0.0.0+unknown")

        self.assertEqual(
            _parse_pyproject_version('[tool.other]\nversion = "9.9.9"\n[project]\nversion = "1.2.3" # comment\n'),
            "1.2.3",
        )
        self.assertIsNone(_read_pyproject_version(self.path / "missing.toml"))

        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["policydiff", "--version"]), contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main()
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(buf.getvalue().strip(), f"policydiff {expected}")

        proc = subprocess.run(
            [sys.executable, "-m", "policydiff", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertTrue(proc.stdout.strip().endswith(f" {expected}"), proc.stdout)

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
