import contextlib
import importlib.metadata
import importlib.util
import io
import gzip
import json
import policydiff
from policydiff import render_site
from policydiff.cli import read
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
        html=render(self.path)
        self.assertIn(r'\u003c/script>',html)
        self.assertIn('id="dropOverlay"',html)
        self.assertIn('role="status"',html)
        self.assertIn('aria-live="polite"',html)
        self.assertIn('id="privacyNotice"',html)
        self.assertIn('.json.gz',html)
        self.assertEqual(sum(r['regression'] for r in report()),1)

    def test_viewer_server_query_params(self):
        import threading
        from http.server import ThreadingHTTPServer
        from urllib.error import HTTPError
        from urllib.request import urlopen
        from policydiff.cli import _viewer_handler

        handler=_viewer_handler('<html>ok</html>')
        handler.log_message=lambda *args:None
        server=ThreadingHTTPServer(('127.0.0.1',0),handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base=f'http://127.0.0.1:{server.server_port}'
        with urlopen(f'{base}/?url=https://example.com/pair.json.gz') as resp:
            self.assertEqual(resp.status,200)
            self.assertEqual(resp.read().decode(),'<html>ok</html>')
        with urlopen(f'{base}/index.html?url=https://example.com/pair.json') as resp:
            self.assertEqual(resp.status,200)
        with self.assertRaises(HTTPError) as ctx:
            urlopen(f'{base}/missing')
        self.assertEqual(ctx.exception.code,404)

    def test_render_default_byte_compatible(self):
        root = Path(policydiff.__file__).parent
        html = (root / "index.html").read_text(encoding="utf8")
        demo = (root / "episodes.json").read_text(encoding="utf8")
        js = (root / "app.js").read_text(encoding="utf8")
        vendor = (root / "three.min.js").read_text(encoding="utf8")
        license_text = (root / "three-LICENSE.txt").read_text(encoding="utf8")
        viewer = (root / "viewer3d.js").read_text(encoding="utf8")
        bundled_js = (
            "/*"
            + license_text
            + "*/\n"
            + vendor
            + "\n;"
            + js.replace("// MODEL_VIEW", viewer)
        )
        arm = gzip.decompress((root / "arm.json.gz").read_bytes()).decode()

        expected_default = html.replace(
            '<script src="app.js"></script>', "<script>" + bundled_js + "</script>"
        ).replace(
            "DATA_HERE",
            demo + ";const armDemo=" + arm.replace("<", r"\u003c") + ";const initial=null",
            1,
        )
        self.assertEqual(render(), expected_default)
        self.assertEqual(render(demos=True), expected_default)

        expected_arm = html.replace(
            '<script src="app.js"></script>', "<script>" + bundled_js + "</script>"
        ).replace(
            "DATA_HERE",
            demo + ";const armDemo=" + arm.replace("<", r"\u003c") + ";const initial=armDemo",
            1,
        )
        self.assertEqual(render(episodes="arm"), expected_arm)
        self.assertEqual(render(episodes="arm", demos=True), expected_arm)

        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        extra = json.dumps(read(self.path), allow_nan=False).replace("<", r"\u003c")
        expected_file = html.replace(
            '<script src="app.js"></script>', "<script>" + bundled_js + "</script>"
        ).replace(
            "DATA_HERE",
            demo + ";const armDemo=" + arm.replace("<", r"\u003c") + ";const initial=" + extra,
            1,
        )
        self.assertEqual(render(self.path), expected_file)
        self.assertEqual(render(self.path, demos=True), expected_file)

    def test_render_no_demos(self):
        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        full = render(self.path)
        slim = render(self.path, demos=False)
        self.assertLess(len(slim), 1_000_000)
        self.assertGreater(len(full) - len(slim), 6_000_000)
        self.assertIn("const demo=null;const armDemo=null;const initial=[", slim)
        self.assertNotIn("shoulder_pan_joint", slim)
        self.assertIn('"task": "Reach"', slim)

        empty = render(demos=False)
        self.assertIn("const demo=null;const armDemo=null;const initial=null;", empty)
        self.assertNotIn("shoulder_pan_joint", empty)

        with self.assertRaises(ValueError):
            render(episodes="arm", demos=False)

    def test_render_site(self):
        root = Path(policydiff.__file__).parent
        base = self.path.parent
        site_dir = base / "site"
        render_site(site_dir)
        for name in (
            "index.html",
            "app.js",
            "three.min.js",
            "three-LICENSE.txt",
            "viewer3d.js",
            "episodes.json",
            "arm.json.gz",
        ):
            self.assertTrue((site_dir / name).is_file(), name)
        self.assertFalse((site_dir / "initial.json").exists())
        arm_bytes = (site_dir / "arm.json.gz").read_bytes()
        self.assertTrue(arm_bytes.startswith(b"\x1f\x8b"))
        self.assertEqual(arm_bytes, (root / "arm.json.gz").read_bytes())

        index_html = (site_dir / "index.html").read_text(encoding="utf8")
        self.assertLess(len(index_html), 20_000)
        self.assertIn('<script src="three.min.js"></script>', index_html)
        self.assertIn('<script src="viewer3d.js"></script>', index_html)
        self.assertIn('<script src="app.js"></script>', index_html)
        self.assertIn('"demo": "episodes.json"', index_html)
        self.assertIn('"arm": "arm.json.gz"', index_html)
        self.assertNotIn("shoulder_pan_joint", index_html)

        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        no_demos_dir = base / "site_no_demos"
        render_site(no_demos_dir, path=self.path, demos=False)
        self.assertFalse((no_demos_dir / "episodes.json").exists())
        self.assertFalse((no_demos_dir / "arm.json.gz").exists())
        self.assertTrue((no_demos_dir / "initial.json").is_file())
        loaded = json.loads((no_demos_dir / "initial.json").read_text(encoding="utf8"))
        self.assertEqual(loaded[0]["task"], "Reach")
        no_demos_html = (no_demos_dir / "index.html").read_text(encoding="utf8")
        self.assertIn('"initial": "initial.json"', no_demos_html)
        self.assertNotIn("episodes.json", no_demos_html)
        self.assertNotIn("arm.json.gz", no_demos_html)

        arm_site_dir = base / "site_arm"
        render_site(arm_site_dir, episodes="arm", demos=True)
        arm_html = (arm_site_dir / "index.html").read_text(encoding="utf8")
        self.assertIn('"initial": "arm"', arm_html)

        with self.assertRaises(ValueError):
            render_site(base / "bad_site", episodes="arm", demos=False)

    def test_cli_export_and_export_site(self):
        save(self.path, self.a, self.b, dt=0.02, task="Reach")
        base = self.path.parent
        out_html = base / "slim.html"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export",
                str(out_html),
                "--file",
                str(self.path),
                "--no-demos",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            out_html.read_text(encoding="utf8"), render(self.path, demos=False)
        )

        bad_export = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export",
                str(base / "bad.html"),
                "--arm",
                "--no-demos",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_export.returncode, 0)

        site_dir = base / "cli_site"
        proc = subprocess.run(
            [sys.executable, "-m", "policydiff", "export-site", str(site_dir)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((site_dir / "index.html").is_file())
        self.assertTrue((site_dir / "arm.json.gz").is_file())

        site_slim = base / "cli_site_slim"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export-site",
                str(site_slim),
                "--no-demos",
                str(self.path),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((site_slim / "initial.json").is_file())
        self.assertFalse((site_slim / "episodes.json").exists())
        self.assertFalse((site_slim / "arm.json.gz").exists())

        site_arm = base / "cli_site_arm"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export-site",
                str(site_arm),
                "--arm",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"initial": "arm"', (site_arm / "index.html").read_text(encoding="utf8"))

        bad_site = subprocess.run(
            [
                sys.executable,
                "-m",
                "policydiff",
                "export-site",
                str(base / "cli_site_bad"),
                "--arm",
                "--no-demos",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_site.returncode, 0)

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
