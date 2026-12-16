import gzip
import json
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
from unittest.mock import patch

from policydiff.adapters import (
    _ADAPTERS,
    Adapter,
    EpisodeRef,
    FieldMapping,
    MissingExtraError,
    UnitSpec,
    detect_adapter,
    get_adapter,
    lerobot,
    list_adapters,
    load_mapping,
    register_adapter,
    ros2_mcap,
    sb3,
    skeleton,
    tracking,
)
from policydiff.artifacts import DEMO, validate
from unittest import mock
from policydiff import __version__, get_version, report, Run, save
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

FIXTURES = Path(__file__).parent / "tests" / "fixtures"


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


class AdapterRegistryTests(unittest.TestCase):
    def test_builtin_adapters_registered_and_conform_to_protocol(self):
        adapters = list_adapters()
        names = [a.name for a in adapters]
        self.assertIn("native", names)
        self.assertIn("lerobot", names)
        self.assertIn("ros2_mcap", names)
        for adapter in adapters:
            self.assertIsInstance(adapter, Adapter)
        self.assertIsNone(get_adapter("native").extra)
        self.assertEqual(get_adapter("lerobot").extra, "logs")
        self.assertEqual(get_adapter("ros2_mcap").extra, "logs")
        with self.assertRaises(KeyError):
            get_adapter("does_not_exist")

    def test_register_custom_adapter_and_reject_invalid_or_duplicate(self):
        class DummyAdapter:
            name = "dummy"
            extra = None

            def detect(self, path):
                return Path(path).suffix == ".dummy"

            def episodes(self, path):
                return [EpisodeRef(id="only")]

            def load(self, path, ref, mapping=None):
                run = Run("dummy")
                run.log({"s": 1.0}, {"a": 2.0})
                run.log({"s": 2.0}, {"a": 3.0})
                return run, 0.1

        with patch.dict(_ADAPTERS, dict(_ADAPTERS), clear=True):
            dummy = register_adapter(DummyAdapter())
            self.assertIs(get_adapter("dummy"), dummy)
            with self.assertRaises(ValueError):
                register_adapter(DummyAdapter())
            replacement = DummyAdapter()
            register_adapter(replacement, replace=True)
            self.assertIs(get_adapter("dummy"), replacement)
            with self.assertRaises(TypeError):
                register_adapter(object())

            with TemporaryDirectory() as tmp:
                p = Path(tmp) / "sample.dummy"
                p.write_text("hi", encoding="utf8")
                self.assertIs(detect_adapter(p), replacement)

    def test_detect_adapter_on_fixtures_and_errors(self):
        self.assertEqual(detect_adapter(FIXTURES / "native.json").name, "native")
        self.assertEqual(detect_adapter(FIXTURES / "lerobot.parquet").name, "lerobot")
        self.assertEqual(detect_adapter(FIXTURES / "ros2.mcap").name, "ros2_mcap")

        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                detect_adapter(missing)

            plain_cfg = Path(tmp) / "config.json"
            plain_cfg.write_text(json.dumps({"lr": 0.001}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "No adapter recognized"):
                detect_adapter(plain_cfg)

            class AlwaysMatches:
                name = "always"
                extra = None

                def detect(self, path):
                    return True

                def episodes(self, path):
                    return []

                def load(self, path, ref, mapping=None):
                    raise NotImplementedError

            with patch.dict(_ADAPTERS, dict(_ADAPTERS), clear=True):
                register_adapter(AlwaysMatches())
                with self.assertRaisesRegex(ValueError, "Multiple adapters matched"):
                    detect_adapter(FIXTURES / "native.json")

    def test_missing_optional_dependencies_give_exact_install_hint(self):
        with patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            adapter = detect_adapter(FIXTURES / "lerobot.parquet")
            self.assertEqual(adapter.name, "lerobot")
            with self.assertRaises(MissingExtraError) as ctx:
                adapter.episodes(FIXTURES / "lerobot.parquet")
            self.assertIsInstance(ctx.exception, ImportError)
            self.assertEqual(ctx.exception.extra, "logs")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

            with self.assertRaises(MissingExtraError) as ctx:
                lerobot(FIXTURES / "lerobot.parquet", 0, "A")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

        with patch.dict(sys.modules, {"mcap_ros2": None, "mcap_ros2.decoder": None}):
            adapter = detect_adapter(FIXTURES / "ros2.mcap")
            self.assertEqual(adapter.name, "ros2_mcap")
            with self.assertRaises(MissingExtraError) as ctx:
                adapter.episodes(FIXTURES / "ros2.mcap")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

            with self.assertRaises(MissingExtraError) as ctx:
                ros2_mcap(FIXTURES / "ros2.mcap", "A")
            self.assertIn("pip install 'policydiff[logs]'", str(ctx.exception))

        with TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "mapping.yaml"
            yaml_path.write_text("renames:\n  joint_0: Hip\n", encoding="utf8")
            with patch.dict(sys.modules, {"yaml": None}):
                with self.assertRaises(MissingExtraError) as ctx:
                    FieldMapping.from_file(yaml_path)
                self.assertEqual(ctx.exception.extra, "yaml")
                self.assertIn("pip install 'policydiff[yaml]'", str(ctx.exception))


class FieldMappingTests(unittest.TestCase):
    def test_json_mapping_load_and_transform(self):
        cfg = {
            "state": ["joint_0", "joint_1"],
            "action": "cmd_0",
            "renames": {"joint_0": "Hip", "cmd_0": "Hip torque"},
            "units": {
                "Hip": "rad",
                "joint_1": {"unit": "deg", "scale": 57.29577951308232},
                "Hip torque": {"unit": "Nm", "scale": 2.0},
            },
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mapping.json"
            path.write_text(json.dumps(cfg), encoding="utf8")
            mapping = load_mapping(path)

        self.assertIsInstance(mapping, FieldMapping)
        self.assertEqual(mapping.state, ["joint_0", "joint_1"])
        self.assertEqual(mapping.action, ["cmd_0"])
        self.assertEqual(mapping.units["Hip"], UnitSpec(unit="rad", scale=1.0))

        state, action = mapping.apply(
            {"joint_0": 0.5, "joint_1": 1.0},
            {"cmd_0": 3.0},
        )
        self.assertEqual(list(state), ["Hip (rad)", "joint_1 (deg)"])
        self.assertAlmostEqual(state["Hip (rad)"], 0.5)
        self.assertAlmostEqual(state["joint_1 (deg)"], 57.29577951308232)
        self.assertEqual(action, {"Hip torque (Nm)": 6.0})

    def test_unit_suffix_not_duplicated_and_scale_only_supported(self):
        mapping = FieldMapping(
            renames={"q": "Angle (rad)"},
            units={"Angle (rad)": "rad", "u": 0.5},
        )
        state, action = mapping.apply({"q": 1.0}, {"u": 4.0})
        self.assertEqual(state, {"Angle (rad)": 1.0})
        self.assertEqual(action, {"u": 2.0})

    def test_mapping_validation_errors(self):
        with self.assertRaisesRegex(ValueError, "Unknown field-mapping keys"):
            FieldMapping.from_dict({"rename": {"a": "b"}})
        with self.assertRaisesRegex(ValueError, "Unit scale"):
            UnitSpec(scale=float("nan"))
        with self.assertRaisesRegex(ValueError, "Unit scale"):
            UnitSpec(scale=True)
        with self.assertRaisesRegex(ValueError, "Duplicate signal name"):
            FieldMapping(renames={"a": "x", "b": "x"}).transform_group({"a": 1.0, "b": 2.0})

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "yaml extra")
    def test_yaml_mapping_file(self):
        yaml_text = (
            "state:\n"
            "  - joint_0\n"
            "action:\n"
            "  - cmd_0\n"
            "renames:\n"
            "  joint_0: Shoulder\n"
            "  cmd_0: Motor\n"
            "units:\n"
            "  Shoulder:\n"
            "    unit: deg\n"
            "    scale: 10.0\n"
            "  Motor: Nm\n"
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mapping.yaml"
            path.write_text(yaml_text, encoding="utf8")
            adapter = get_adapter("native")
            refs = adapter.episodes(FIXTURES / "native.json")
            run, dt = adapter.load(FIXTURES / "native.json", refs[0], mapping=path)
        self.assertEqual(dt, 0.05)
        self.assertEqual(run.schema, [["Shoulder (deg)"], ["Motor (Nm)"]])
        self.assertAlmostEqual(run.frames[2][1], 2.0)
        self.assertAlmostEqual(run.frames[2][2], 1.0)


class NativeAdapterTests(unittest.TestCase):
    def test_native_adapter_end_to_end_and_mapping(self):
        path = FIXTURES / "native.json"
        adapter = detect_adapter(path)
        self.assertEqual(adapter.name, "native")
        refs = adapter.episodes(path)
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0].id, "0:0")
        self.assertEqual(refs[0].task, "Reach")
        self.assertEqual(refs[0].seed, 7)
        self.assertEqual(refs[0].name, "Baseline")
        self.assertEqual(refs[1].id, "0:1")
        self.assertEqual(refs[1].name, "Candidate")

        run_a, dt_a = adapter.load(path, refs[0])
        run_b, dt_b = adapter.load(path, refs[1])
        self.assertEqual(dt_a, 0.05)
        self.assertEqual(dt_b, 0.05)
        self.assertEqual(run_a.schema, [["joint_0", "joint_1"], ["cmd_0", "cmd_1"]])
        self.assertEqual(len(run_a.frames), 4)
        self.assertAlmostEqual(run_a.frames[1][0], 1.0)
        self.assertAlmostEqual(run_b.frames[0][1], 0.05)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "roundtrip.json"
            save(out, run_a, run_b, dt=dt_a, seed=refs[0].seed, task=refs[0].task)
            validate(json.loads(out.read_text(encoding="utf8"))[0])

            mapping_path = Path(tmp) / "map.json"
            mapping_path.write_text(
                json.dumps(
                    {
                        "state": ["joint_1"],
                        "action": ["cmd_0"],
                        "renames": {"joint_1": "Elbow", "cmd_0": "Torque"},
                        "units": {
                            "Elbow": {"unit": "rad", "scale": 2.0},
                            "Torque": "Nm",
                        },
                    }
                ),
                encoding="utf8",
            )
            mapped, dt_m = adapter.load(path, refs[0], mapping=mapping_path)
            self.assertEqual(dt_m, 0.05)
            self.assertEqual(mapped.schema, [["Elbow (rad)"], ["Torque (Nm)"]])
            self.assertAlmostEqual(mapped.frames[3][1], 1.2)
            self.assertAlmostEqual(mapped.frames[3][2], 1.5)

    def test_native_adapter_gzip_and_legacy_hopper(self):
        adapter = get_adapter("native")
        with TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "native.json.gz"
            gz_path.write_bytes(gzip.compress((FIXTURES / "native.json").read_bytes()))
            self.assertEqual(detect_adapter(gz_path).name, "native")
            refs = adapter.episodes(gz_path)
            run, dt = adapter.load(gz_path, refs[0])
            self.assertEqual(dt, 0.05)
            self.assertEqual(len(run.frames), 4)

        self.assertTrue(adapter.detect(DEMO))
        demo_refs = adapter.episodes(DEMO)
        self.assertGreaterEqual(len(demo_refs), 2)
        hopper_run, hopper_dt = adapter.load(DEMO, demo_refs[0])
        self.assertAlmostEqual(hopper_dt, 0.008)
        self.assertEqual(hopper_run.schema[1], ["hip", "knee", "ankle"])
        self.assertEqual(len(hopper_run.schema[0]), 11)

    def test_native_adapter_errors(self):
        adapter = get_adapter("native")
        path = FIXTURES / "native.json"
        with self.assertRaises(ValueError):
            adapter.load(path, EpisodeRef(id="99:0"))
        with self.assertRaisesRegex(ValueError, "Unknown native state field"):
            adapter.load(path, EpisodeRef(id="0:0"), mapping={"state": ["nope"]})


class LeRobotAdapterTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "logs extra")
    def test_lerobot_adapter_and_mapping_and_wrapper(self):
        path = FIXTURES / "lerobot.parquet"
        adapter = detect_adapter(path)
        self.assertEqual(adapter.name, "lerobot")
        refs = adapter.episodes(path)
        self.assertEqual([r.id for r in refs], [0, 1])
        self.assertEqual(refs[0].meta["frames"], 4)
        self.assertEqual(refs[1].meta["frames"], 3)

        run0, dt0 = adapter.load(path, refs[0])
        self.assertAlmostEqual(dt0, 0.1)
        self.assertEqual(run0.schema, [["State 0", "State 1"], ["Action 0"]])
        self.assertEqual(len(run0.frames), 4)
        self.assertAlmostEqual(run0.frames[3][0], 1.0)
        self.assertAlmostEqual(run0.frames[2][1], 1.0)
        self.assertAlmostEqual(run0.frames[2][2], 2.0)

        wrapped, dt_w = lerobot(path, 0, "A")
        self.assertAlmostEqual(dt_w, dt0)
        self.assertEqual(wrapped.name, "A")
        self.assertEqual(wrapped.schema, run0.schema)
        self.assertEqual(wrapped.frames, run0.frames)

        mapping = FieldMapping(
            state=["observation.velocity"],
            action=["action"],
            renames={
                "observation.velocity 0": "Vel X",
                "observation.velocity 1": "Vel Y",
                "action 0": "Cmd",
            },
            units={
                "Vel X": {"unit": "m/s", "scale": 10.0},
                "Vel Y": "m/s",
                "Cmd": {"unit": "Nm", "scale": 2.0},
            },
        )
        mapped, dt_m = adapter.load(path, refs[1], mapping=mapping)
        self.assertAlmostEqual(dt_m, 0.1)
        self.assertEqual(
            mapped.schema, [["Vel X (m/s)", "Vel Y (m/s)"], ["Cmd (Nm)"]]
        )
        self.assertEqual(len(mapped.frames), 3)
        self.assertAlmostEqual(mapped.frames[0][1], -1.0)
        self.assertAlmostEqual(mapped.frames[0][3], -1.0)


class Ros2McapAdapterTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mcap_ros2"), "logs extra")
    def test_ros2_mcap_adapter_and_mapping_and_wrapper(self):
        path = FIXTURES / "ros2.mcap"
        adapter = detect_adapter(path)
        self.assertEqual(adapter.name, "ros2_mcap")
        refs = adapter.episodes(path)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].id, "/joint_states")
        self.assertEqual(refs[0].meta["topic"], "/joint_states")
        self.assertEqual(refs[0].meta["messages"], 4)

        run, dt = adapter.load(path, refs[0])
        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(
            run.schema, [["elbow", "shoulder"], ["elbow effort", "shoulder effort"]]
        )
        self.assertEqual(len(run.frames), 4)
        self.assertAlmostEqual(run.frames[2][1], 0.4)
        self.assertAlmostEqual(run.frames[2][2], 0.2)

        wrapped, dt_w = ros2_mcap(path, "Arm")
        self.assertAlmostEqual(dt_w, dt)
        self.assertEqual(wrapped.name, "Arm")
        self.assertEqual(wrapped.schema, run.schema)
        self.assertEqual(wrapped.frames, run.frames)

        mapping = FieldMapping(
            state=["position.shoulder", "velocity.elbow"],
            action=["effort"],
            renames={
                "position.shoulder": "Shoulder",
                "velocity.elbow": "Elbow vel",
            },
            units={
                "Shoulder": {"unit": "rad", "scale": 2.0},
                "Elbow vel": "rad/s",
                "elbow effort": "Nm",
                "shoulder effort": {"unit": "Nm", "scale": 10.0},
            },
        )
        mapped, dt_m = adapter.load(path, refs[0], mapping=mapping)
        self.assertAlmostEqual(dt_m, 0.05)
        self.assertEqual(
            mapped.schema,
            [
                ["Shoulder (rad)", "Elbow vel (rad/s)"],
                ["elbow effort (Nm)", "shoulder effort (Nm)"],
            ],
        )
        self.assertAlmostEqual(mapped.frames[2][1], 0.4)
        self.assertAlmostEqual(mapped.frames[2][2], 2.2)
        self.assertAlmostEqual(mapped.frames[2][3], -1.0)
        self.assertAlmostEqual(mapped.frames[2][4], 10.0)
