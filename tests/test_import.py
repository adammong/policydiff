"""Tests for adapter registry expansion and `policydiff import`."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from policydiff.adapters import (
    Adapter,
    detect_adapter,
    get_adapter,
    list_adapters,
)
from policydiff.artifacts import read_json, validate
from policydiff.importer import import_recordings

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_MCAP = (
    importlib.util.find_spec("mcap") is not None
    and importlib.util.find_spec("mcap_ros2") is not None
)
HAS_YAML = importlib.util.find_spec("yaml") is not None
HAS_H5PY = (
    importlib.util.find_spec("h5py") is not None
    and importlib.util.find_spec("numpy") is not None
)
HAS_ROSBAGS = importlib.util.find_spec("rosbags") is not None


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "policydiff", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(x) for x in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _make_native_single(
    path: Path,
    *,
    task: str = "Reach",
    seed: int = 7,
    dt: float = 0.05,
    signals: list[list[str]] | None = None,
    frames: list[list[object]] | None = None,
    name: str = "Run",
    source: str = "Simulation",
    timestamps: list[float] | None = None,
) -> Path:
    sigs = signals or [["joint_0", "joint_1"], ["cmd_0", "cmd_1"]]
    rows = frames or [
        [1.0, 0.0, 0.1, 0.5, -0.5, None],
        [1.0, 0.1, 0.2, 0.6, -0.4, None],
        [1.0, 0.2, 0.3, 0.7, -0.3, None],
        [1.0, 0.3, 0.4, 0.8, -0.2, None],
    ]
    run_obj: dict[str, object] = {
        "name": name,
        "source": source,
        "outcome": "Recorded",
        "score": sum(float(r[0]) for r in rows),
        "frames": rows,
    }
    if timestamps is not None:
        run_obj["timestamps"] = timestamps
    ep = {
        "format": 1,
        "task": task,
        "signals": sigs,
        "seed": seed,
        "dt": dt,
        "runs": [run_obj],
    }
    path.write_text(json.dumps([ep]), encoding="utf8")
    return path


class ImportAutoDetectTests(unittest.TestCase):
    def test_all_builtin_adapters_registered(self):
        adapters = list_adapters()
        names = {a.name for a in adapters}
        self.assertTrue(
            {"native", "lerobot", "ros2_mcap", "rosbag", "hdf5", "tabular"}.issubset(
                names
            )
        )
        for adapter in adapters:
            self.assertIsInstance(adapter, Adapter)

    def test_detect_base_fixtures(self):
        self.assertEqual(detect_adapter(FIXTURES / "native.json").name, "native")
        self.assertEqual(
            detect_adapter(FIXTURES / "tabular_sample.csv").name, "tabular"
        )

    @unittest.skipUnless(HAS_PYARROW, "requires pyarrow")
    def test_detect_parquet_fixtures(self):
        self.assertEqual(detect_adapter(FIXTURES / "lerobot.parquet").name, "lerobot")
        self.assertEqual(
            detect_adapter(FIXTURES / "tabular_sample.parquet").name, "tabular"
        )

    @unittest.skipUnless(HAS_MCAP, "requires mcap and mcap-ros2-support")
    def test_detect_mcap_fixture(self):
        self.assertEqual(detect_adapter(FIXTURES / "ros2.mcap").name, "ros2_mcap")

    def test_detect_tabular_parquet_defers_without_pyarrow(self):
        with patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            self.assertEqual(
                detect_adapter(FIXTURES / "lerobot.parquet").name, "lerobot"
            )

    @unittest.skipUnless(HAS_H5PY, "requires h5py and numpy")
    def test_detect_and_import_hdf5(self):
        import h5py
        import numpy as np

        with TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / "demos.hdf5"
            with h5py.File(h5_path, "w") as f:
                data = f.create_group("data")
                data.attrs["env_args"] = json.dumps({"env_kwargs": {"control_freq": 20}})
                d0 = data.create_group("demo_0")
                obs = d0.create_group("obs")
                obs.create_dataset("q", data=np.zeros((4, 2), dtype=np.float32))
                d0.create_dataset("actions", data=np.ones((4, 1), dtype=np.float32))
                d0.create_dataset("rewards", data=np.full((4,), 0.5, dtype=np.float32))
            self.assertEqual(detect_adapter(h5_path).name, "hdf5")
            out = Path(tmp) / "out.json.gz"
            buf = io.StringIO()
            rc = import_recordings([h5_path], out, stream=buf)
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("Detected A: hdf5", buf.getvalue())
            data_out = read_json(out)
            validate(data_out[0])
            self.assertAlmostEqual(data_out[0]["dt"], 0.05)

    def test_detect_rosbag_paths(self):
        with TemporaryDirectory() as tmp:
            bag = Path(tmp) / "sample.bag"
            bag.write_bytes(b"#ROSBAG V2.0\n")
            self.assertEqual(detect_adapter(bag).name, "rosbag")

            bag_dir = Path(tmp) / "ros2_bag"
            bag_dir.mkdir()
            (bag_dir / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
            (bag_dir / "data_0.db3").write_bytes(b"SQLite format 3\x00" + b"\x00" * 32)
            self.assertEqual(detect_adapter(bag_dir).name, "rosbag")


class ImportPipelineTests(unittest.TestCase):
    def test_import_paired_native_to_json_gz(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            rc = import_recordings([FIXTURES / "native.json"], out, stream=buf)
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("Detected A: native", buf.getvalue())
            self.assertTrue(out.read_bytes().startswith(b"\x1f\x8b"))
            data = read_json(out)
            self.assertEqual(len(data), 1)
            self.assertEqual(len(data[0]["runs"]), 2)
            validate(data[0])

    def test_import_tabular_csv_with_episode_and_json_map(self):
        with TemporaryDirectory() as tmp:
            mapping = Path(tmp) / "map.json"
            mapping.write_text(
                json.dumps(
                    {
                        "state": ["q_hip", "q_knee"],
                        "action": ["cmd_hip", "cmd_knee"],
                        "renames": {"q_hip": "hip", "q_knee": "knee"},
                    }
                ),
                encoding="utf8",
            )
            out = Path(tmp) / "ep1.json.gz"
            buf = io.StringIO()
            rc = import_recordings(
                [FIXTURES / "tabular_sample.csv"],
                out,
                mapping=mapping,
                episode="1",
                task="Walk",
                names=["Trial1"],
                source="Hardware",
                stream=buf,
            )
            self.assertEqual(rc, 0, buf.getvalue())
            data = read_json(out)
            self.assertEqual(len(data), 1)
            ep = data[0]
            validate(ep)
            self.assertEqual(ep["task"], "Walk")
            self.assertEqual(ep["seed"], 42)
            self.assertEqual(ep["signals"][0], ["hip", "knee"])
            self.assertEqual(ep["runs"][0]["name"], "Trial1")
            self.assertEqual(ep["runs"][0]["source"], "Hardware")

    def test_import_explicit_adapter(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            buf = io.StringIO()
            rc = import_recordings(
                [FIXTURES / "native.json"],
                out,
                adapter="native",
                stream=buf,
            )
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("Using adapter for A: native", buf.getvalue())
            validate(read_json(out)[0])

    @unittest.skipUnless(HAS_PYARROW, "requires pyarrow")
    def test_import_lerobot_and_cross_format_tabular_pair(self):
        with TemporaryDirectory() as tmp:
            ep_out = Path(tmp) / "lerobot_ep1.json.gz"
            buf = io.StringIO()
            rc = import_recordings(
                [FIXTURES / "lerobot.parquet"],
                ep_out,
                episode="1",
                stream=buf,
            )
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("Detected A: lerobot", buf.getvalue())
            ep_data = read_json(ep_out)
            validate(ep_data[0])
            self.assertEqual(ep_data[0]["seed"], 1)
            self.assertEqual(len(ep_data[0]["runs"][0]["frames"]), 3)

            pair_out = Path(tmp) / "csv_pq_pair.json.gz"
            buf2 = io.StringIO()
            rc2 = import_recordings(
                [
                    FIXTURES / "tabular_sample.csv",
                    FIXTURES / "tabular_sample.parquet",
                ],
                pair_out,
                episode="0",
                names=["CSV", "Parquet"],
                stream=buf2,
            )
            self.assertEqual(rc2, 0, buf2.getvalue())
            self.assertIn("Detected A: tabular", buf2.getvalue())
            self.assertIn("Detected B: tabular", buf2.getvalue())
            pair_data = read_json(pair_out)
            validate(pair_data[0])
            self.assertEqual(len(pair_data[0]["runs"]), 2)
            self.assertEqual(pair_data[0]["runs"][0]["name"], "CSV")
            self.assertEqual(pair_data[0]["runs"][1]["name"], "Parquet")

    @unittest.skipUnless(HAS_MCAP and HAS_YAML, "requires mcap, mcap-ros2-support, and pyyaml")
    def test_import_mcap_with_yaml_map_paired_with_native(self):
        with TemporaryDirectory() as tmp:
            map_yaml = Path(tmp) / "mcap_map.yaml"
            map_yaml.write_text(
                "renames:\n"
                "  elbow: joint_0\n"
                "  shoulder: joint_1\n"
                "  elbow effort: cmd_0\n"
                "  shoulder effort: cmd_1\n",
                encoding="utf8",
            )
            out = Path(tmp) / "native_mcap_pair.json.gz"
            buf = io.StringIO()
            rc = import_recordings(
                [FIXTURES / "native.json", FIXTURES / "ros2.mcap"],
                out,
                mapping=map_yaml,
                task="Reach",
                names=["Native", "ROS2"],
                stream=buf,
            )
            # native.json has seed=7, ros2.mcap has seed=0 -> unmatched_episode_key
            self.assertEqual(rc, 2)
            self.assertIn("unmatched_episode_key", buf.getvalue())

            # When paired with a matching seed=0 native run, succeeds cleanly.
            single_native = _make_native_single(
                Path(tmp) / "native_seed0.json",
                task="Reach",
                seed=0,
                dt=0.05,
                signals=[["elbow", "shoulder"], ["elbow effort", "shoulder effort"]],
                name="Native",
            )
            out2 = Path(tmp) / "pair_ok.json.gz"
            buf2 = io.StringIO()
            rc2 = import_recordings(
                [single_native, FIXTURES / "ros2.mcap"],
                out2,
                task="Reach",
                names=["Native", "ROS2"],
                stream=buf2,
            )
            self.assertEqual(rc2, 0, buf2.getvalue())
            data = read_json(out2)
            validate(data[0])
            self.assertEqual(len(data[0]["runs"]), 2)

    def test_dt_mismatch_exit_2_without_yes_and_fixes_with_yes(self):
        with TemporaryDirectory() as tmp:
            a = _make_native_single(
                Path(tmp) / "a.json", dt=0.05, name="Fast", seed=0
            )
            b = _make_native_single(
                Path(tmp) / "b.json",
                dt=0.1,
                name="Slow",
                seed=0,
                frames=[
                    [1.0, 0.0, 0.0, 0.5, -0.5, None],
                    [1.0, 0.2, 0.4, 0.7, -0.3, None],
                    [1.0, 0.4, 0.8, 0.9, -0.1, None],
                ],
            )
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            rc = import_recordings([a, b], out, stream=buf)
            self.assertEqual(rc, 2)
            self.assertIn("dt_mismatch", buf.getvalue())
            self.assertIn("--yes", buf.getvalue())
            self.assertFalse(out.exists())

            buf2 = io.StringIO()
            rc2 = import_recordings([a, b], out, yes=True, stream=buf2)
            self.assertEqual(rc2, 0, buf2.getvalue())
            self.assertIn("Applied fix:", buf2.getvalue())
            data = read_json(out)
            validate(data[0])
            self.assertAlmostEqual(data[0]["dt"], 0.05)
            # B spanned 0.2s (3 frames at 0.1s) -> 5 frames at 0.05s
            self.assertEqual(len(data[0]["runs"][1]["frames"]), 5)

    def test_signal_order_mismatch_exit_2_without_yes_and_reorders_with_yes(self):
        with TemporaryDirectory() as tmp:
            a = _make_native_single(
                Path(tmp) / "a.json",
                signals=[["j0", "j1"], ["c0", "c1"]],
                frames=[
                    [0.0, 1.0, 2.0, 10.0, 20.0, None],
                    [0.0, 1.5, 2.5, 15.0, 25.0, None],
                ],
                seed=0,
            )
            b = _make_native_single(
                Path(tmp) / "b.json",
                signals=[["j1", "j0"], ["c1", "c0"]],
                frames=[
                    [0.0, 200.0, 100.0, 2000.0, 1000.0, None],
                    [0.0, 250.0, 150.0, 2500.0, 1500.0, None],
                ],
                seed=0,
            )
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            rc = import_recordings([a, b], out, stream=buf)
            self.assertEqual(rc, 2)
            self.assertIn("signal_order_mismatch", buf.getvalue())
            self.assertFalse(out.exists())

            buf2 = io.StringIO()
            rc2 = import_recordings([a, b], out, yes=True, stream=buf2)
            self.assertEqual(rc2, 0, buf2.getvalue())
            self.assertIn("reordered", buf2.getvalue())
            data = read_json(out)
            validate(data[0])
            ep = data[0]
            self.assertEqual(ep["signals"], [["j0", "j1"], ["c0", "c1"]])
            self.assertEqual(ep["runs"][1]["frames"][0][1:5], [100.0, 200.0, 1000.0, 2000.0])

    def test_irregular_timestamps_csv_exit_2_without_yes_and_fixes_with_yes(self):
        with TemporaryDirectory() as tmp:
            irreg = _write_csv(
                Path(tmp) / "irregular.csv",
                ["t", "q_0", "q_1", "cmd_0", "cmd_1", "reward"],
                [
                    [0.00, 0.0, 0.1, 1.0, -1.0, 0.0],
                    [0.03, 0.1, 0.2, 1.0, -1.0, 0.5],
                    [0.14, 0.4, 0.5, 0.0, 0.0, 1.0],
                    [0.19, 0.5, 0.6, 0.0, 0.0, 1.5],
                    [0.25, 0.6, 0.7, -1.0, 1.0, 2.0],
                ],
            )
            out = Path(tmp) / "fixed.json.gz"
            buf = io.StringIO()
            rc = import_recordings([irreg], out, stream=buf)
            self.assertEqual(rc, 2)
            self.assertIn("irregular_timestamps", buf.getvalue())
            self.assertIn("--yes", buf.getvalue())
            self.assertFalse(out.exists())

            buf2 = io.StringIO()
            rc2 = import_recordings([irreg], out, yes=True, stream=buf2)
            self.assertEqual(rc2, 0, buf2.getvalue())
            self.assertIn("Applied fix:", buf2.getvalue())
            data = read_json(out)
            validate(data[0])

    def test_signal_name_mismatch_refuses_even_with_yes(self):
        with TemporaryDirectory() as tmp:
            a = _make_native_single(
                Path(tmp) / "a.json",
                signals=[["shoulder", "elbow"], ["cmd_0", "cmd_1"]],
                seed=0,
            )
            b = _make_native_single(
                Path(tmp) / "b.json",
                signals=[["shouldr", "elbow"], ["cmd_0", "cmd_1"]],
                seed=0,
            )
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            rc = import_recordings([a, b], out, yes=True, stream=buf)
            self.assertEqual(rc, 2)
            self.assertIn("signal_name_mismatch", buf.getvalue())
            self.assertIn("--map", buf.getvalue())
            self.assertFalse(out.exists())

    def test_explicit_dt_resamples_single_and_pair(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "resampled.json.gz"
            buf = io.StringIO()
            rc = import_recordings(
                [FIXTURES / "native.json"],
                out,
                dt=0.025,
                stream=buf,
            )
            self.assertEqual(rc, 0, buf.getvalue())
            data = read_json(out)
            validate(data[0])
            self.assertAlmostEqual(data[0]["dt"], 0.025)
            # 0.00..0.15 at 0.025 => 7 frames
            self.assertEqual(len(data[0]["runs"][0]["frames"]), 7)

    def test_cli_end_to_end_diff_and_compare_html(self):
        with TemporaryDirectory() as tmp:
            a = _make_native_single(Path(tmp) / "a.json", dt=0.05, name="Base", seed=0)
            b = _make_native_single(
                Path(tmp) / "b.json",
                dt=0.1,
                name="Cand",
                seed=0,
                frames=[
                    [1.0, 0.0, 0.0, 0.5, -0.5, None],
                    [1.0, 0.25, 0.4, 0.7, -0.3, None],
                    [1.0, 0.5, 0.8, 0.9, -0.1, None],
                ],
            )
            out = Path(tmp) / "pair.json.gz"
            res_fail = _run_cli("import", str(a), str(b), "-o", str(out))
            self.assertEqual(res_fail.returncode, 2)
            self.assertIn("Detected A: native", res_fail.stdout)
            self.assertIn("dt_mismatch", res_fail.stderr)
            self.assertFalse(out.exists())

            res_ok = _run_cli("import", str(a), str(b), "-o", str(out), "--yes")
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            self.assertTrue(out.exists())
            with gzip.open(out, "rt", encoding="utf8") as fh:
                payload = json.load(fh)
            validate(payload[0])

            res_diff = _run_cli("diff", str(out), "--stat")
            self.assertEqual(res_diff.returncode, 0, res_diff.stderr)

            html = Path(tmp) / "compare.html"
            res_cmp = _run_cli("compare", str(out), "--html", str(html))
            self.assertEqual(res_cmp.returncode, 0, res_cmp.stderr)
            self.assertTrue(html.is_file())
            self.assertGreater(html.stat().st_size, 100)

    def _native_multi(self, path, name, returns, *, seeds=None, dt=0.1):
        episodes = []
        for seed, total in zip(seeds or range(len(returns)), returns):
            _make_native_single(
                path, name=name, seed=seed, dt=dt,
                frames=[[total, 0.0, 0.0, 0.0, 0.0, None], [0.0, 0.0, 0.0, 0.0, 0.0, None]],
            )
            episodes += json.loads(path.read_text(encoding="utf8"))
        path.write_text(json.dumps(episodes), encoding="utf8")
        return path

    def test_two_multi_seed_files_import_every_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._native_multi(root / "a.json", "A", [100, 100, 100])
            b = self._native_multi(root / "b.json", "B", [10, 100, 10], seeds=[2, 0, 1])
            out = root / "pair.json"
            res = _run_cli("import", str(a), str(b), "-o", str(out))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual([ep["seed"] for ep in read_json(out)], [0, 1, 2])
            gate = _run_cli("check", str(out), "--tolerance", "5")
            self.assertEqual(gate.returncode, 1)
            self.assertEqual(sum(r["regression"] for r in json.loads(gate.stdout)), 2)

            one = _run_cli("import", str(a), str(b), "-o", str(root / "one.json"), "--episode", "0")
            self.assertEqual(one.returncode, 2)  # index 0 is seed 0 in A and seed 2 in B
            self.assertIn("unmatched_episode_key", one.stderr)

    def test_missing_or_repeated_seeds_are_not_dropped(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._native_multi(root / "a.json", "A", [1, 1, 1])
            out = root / "pair.json"
            for name, seeds, code in (
                ("fewer", [0, 1], "unmatched_episode_key"),
                ("single", [0], "unmatched_episode_key"),
                ("repeated", [0, 1, 2, 2], "duplicate_episode_key"),
            ):
                b = self._native_multi(root / f"{name}.json", "B", [1] * len(seeds), seeds=seeds)
                res = _run_cli("import", str(a), str(b), "-o", str(out), "--yes")
                with self.subTest(name):
                    self.assertEqual(res.returncode, 2)
                    self.assertIn(code, res.stderr)
                    self.assertIn("seed 2", res.stderr)
                    self.assertIn("--episode", res.stderr)
                    self.assertFalse(out.exists())

    def test_multi_seed_fixes_apply_to_every_pair_or_none(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._native_multi(root / "a.json", "A", [3, 4], dt=0.1)
            b = self._native_multi(root / "b.json", "B", [3, 4], dt=0.05)
            out = root / "pair.json"
            res = _run_cli("import", str(a), str(b), "-o", str(out))
            self.assertEqual(res.returncode, 2)
            self.assertIn("seed 1: ERROR [dt_mismatch]", res.stderr)
            self.assertIn("--yes", res.stderr)
            self.assertFalse(out.exists())

    def test_multi_episode_csv_pairs_by_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side, scale in (("a", 1.0), ("b", 0.5)):
                _write_csv(
                    root / f"{side}.csv",
                    ["t", "q_0", "cmd_0", "reward", "episode"],
                    [[i * 0.1, 0.0, 0.0, scale, ep] for ep in range(3) for i in range(4)],
                )
            out = root / "pair.json"
            res = _run_cli("import", str(root / "a.csv"), str(root / "b.csv"), "-o", str(out))
            self.assertEqual(res.returncode, 0, res.stderr)
            episodes = read_json(out)
            self.assertEqual([ep["seed"] for ep in episodes], [0, 1, 2])
            self.assertEqual([r["score"] for r in episodes[2]["runs"]], [4.0, 2.0])

    def test_yes_keeps_returns_when_rates_differ(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side, dt, hit in (("a", 0.02, 4.98), ("b", 0.01, 4.99)):
                _write_csv(
                    root / f"{side}.csv",
                    ["t", "q_0", "cmd_0", "reward"],
                    [
                        [round(i * dt, 4), 0.0, 0.0, 1.0 if round(i * dt, 4) == hit else 0.0]
                        for i in range(round(5 / dt) + 1)
                    ],
                )
            for first, second in (("a", "b"), ("b", "a")):
                out = root / "pair.json"
                res = _run_cli(
                    "import", str(root / f"{first}.csv"), str(root / f"{second}.csv"), "-o", str(out), "--yes"
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                runs = read_json(out)[0]["runs"]
                self.assertEqual([r["score"] for r in runs], [1.0, 1.0])
                self.assertEqual([sum(f[0] for f in r["frames"]) for r in runs], [1.0, 1.0])
                self.assertEqual(_run_cli("check", str(out)).returncode, 0)

    @unittest.skipUnless(HAS_H5PY, "requires h5py")
    def test_hdf5_without_rewards_is_unscored(self):
        import h5py

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side in "ab":
                with h5py.File(root / f"{side}.hdf5", "w") as f:
                    f.attrs["fps"] = 50
                    demo = f.create_group("data/demo_0")
                    demo["actions"] = [[0.0], [1.0], [2.0]]
                    demo["obs/q"] = [[0.0], [1.0], [2.0]]
            out = root / "pair.json"
            res = _run_cli(
                "import", str(root / "a.hdf5"), str(root / "b.hdf5"), "-o", str(out), "--dt", "0.02"
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(_run_cli("check", str(out)).returncode, 2)


if __name__ == "__main__":
    unittest.main()
