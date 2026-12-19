"""Unit tests for the RLDS / Open X-Embodiment adapter."""

from __future__ import annotations

import base64
import io
import json
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from policydiff.adapters import (
    Adapter,
    EpisodeRef,
    FieldMapping,
    MissingExtraError,
    detect_adapter,
    get_adapter,
    list_adapters,
    rlds,
    rlds_episodes,
    rlds_from_steps,
)
from policydiff.artifacts import validate
from policydiff.recorder import episode, save_episodes

try:
    import numpy as np
except ImportError:
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None


def _make_oxe_steps(
    *,
    num_steps: int = 4,
    offset: float = 0.0,
    terminal: bool = True,
    with_images: bool = False,
    image_size_hw: tuple[int, int] = (320, 240),
    image_key: str = "image",
):
    steps = []
    for i in range(num_steps):
        obs: dict = {
            "state": [0.1 * i + offset, -0.2 * i, 0.5],
            "ee_pose": {"x": 0.4 + 0.02 * i + offset, "z": 0.3 - 0.01 * i},
            "gripper_open": 1.0 if i < num_steps - 1 else 0.0,
            "language_instruction": "pick up the red block",
            "instruction": "pick up the red block",
        }
        if with_images:
            if np is not None:
                h, w = image_size_hw
                img = np.zeros((h, w, 3), dtype=np.uint8)
                img[:, :, 0] = (i * 50 + int(offset * 100)) % 256
                img[:, :, 1] = 120
                img[:, :, 2] = 200
                obs[image_key] = img
            else:
                obs[image_key] = [
                    [[(i * 40) % 256, 100, 180] for _ in range(4)] for _ in range(4)
                ]
        action = {
            "world_vector": [0.05 * (i + 1) + offset, 0.0, -0.02],
            "rotation_delta": [0.0, 0.01 * i, 0.0],
            "open_gripper": 1.0 if i < num_steps - 1 else -1.0,
        }
        steps.append(
            {
                "observation": obs,
                "action": action,
                "reward": 1.0 if (terminal and i == num_steps - 1) else 0.0,
                "discount": 1.0,
                "is_first": i == 0,
                "is_last": i == num_steps - 1,
                "is_terminal": terminal and i == num_steps - 1,
            }
        )
    return steps


class _FakeTensor:
    """Minimal TensorFlow-like tensor wrapper exposing .numpy()."""

    def __init__(self, value):
        self._value = value

    def numpy(self):
        return self._value


class _FakeTFDataset:
    def __init__(self, items):
        self._items = list(items)

    def as_numpy_iterator(self):
        return iter(self._items)

    def __iter__(self):
        return iter(self._items)


class RldsAdapterTests(unittest.TestCase):
    def test_adapter_registered_and_matches_protocol(self):
        adapter = get_adapter("rlds")
        self.assertIsInstance(adapter, Adapter)
        self.assertEqual(adapter.name, "rlds")
        self.assertEqual(adapter.extra, "rlds")
        self.assertIn("rlds", [a.name for a in list_adapters()])
        self.assertTrue(callable(adapter.episodes))
        self.assertTrue(callable(adapter.list_episodes))

    def test_rlds_from_steps_flattens_nested_oxe_and_skips_metadata(self):
        steps = _make_oxe_steps(num_steps=4, terminal=True, with_images=False)
        run, dt = rlds_from_steps(steps, "Baseline", dt=0.05)

        self.assertAlmostEqual(dt, 0.05)
        self.assertEqual(run.outcome, "Terminated")
        self.assertEqual(len(run.frames), 4)
        self.assertEqual(
            run.schema[0],
            [
                "observation.ee_pose.x",
                "observation.ee_pose.z",
                "observation.gripper_open",
                "observation.state[0]",
                "observation.state[1]",
                "observation.state[2]",
            ],
        )
        self.assertEqual(
            run.schema[1],
            [
                "action.open_gripper",
                "action.rotation_delta[0]",
                "action.rotation_delta[1]",
                "action.rotation_delta[2]",
                "action.world_vector[0]",
                "action.world_vector[1]",
                "action.world_vector[2]",
            ],
        )
        # language_instruction / instruction skipped
        for name in run.schema[0]:
            self.assertNotIn("language", name)
            self.assertNotIn("instruction", name)
        # Reward on last frame only
        self.assertEqual([f[0] for f in run.frames], [0.0, 0.0, 0.0, 1.0])
        self.assertTrue(all(f[-1] is None for f in run.frames))

    def test_episode_boundaries_stop_at_is_last_and_next_is_first(self):
        ep1 = _make_oxe_steps(num_steps=3, terminal=False)
        ep2 = _make_oxe_steps(num_steps=3, offset=1.0, terminal=True)
        run, _ = rlds_from_steps(ep1 + ep2, "Concat")
        self.assertEqual(len(run.frames), 3)
        self.assertEqual(run.outcome, "Recorded")

        # Even without is_last flag, a subsequent is_first=True stops the episode.
        no_last = [dict(s, is_last=False, is_terminal=False) for s in ep1]
        run2, _ = rlds_from_steps(no_last + ep2, "NoLastFlag")
        self.assertEqual(len(run2.frames), 3)
        self.assertEqual(run2.outcome, "Recorded")

    def test_dt_fps_and_metadata_resolution(self):
        steps = _make_oxe_steps(num_steps=2)
        with self.assertWarnsRegex(UserWarning, "assuming dt=0.1"):
            _, default_dt = rlds_from_steps(steps, "Default")
        self.assertAlmostEqual(default_dt, 0.1)

        _, fps_dt = rlds_from_steps(steps, "FPS", fps=20.0)
        self.assertAlmostEqual(fps_dt, 0.05)

        _, meta_dt = rlds_from_steps(
            steps, "Meta", metadata={"episode_metadata": {"control_freq": 50}}
        )
        self.assertAlmostEqual(meta_dt, 0.02)

        with self.assertRaises(ValueError):
            rlds_from_steps(steps, "Both", dt=0.1, fps=10.0)

        with self.assertRaises(ValueError):
            rlds_from_steps(steps, "BadDt", dt=0.0)

        with self.assertRaises(ValueError):
            rlds_from_steps(steps, "BadFps", fps=-5.0)

    def test_scalar_and_vector_observation_action(self):
        steps = [
            {
                "observation": [1.0, 2.0, 3.0],
                "action": 0.5,
                "reward": 0.25,
                "is_first": True,
                "is_last": False,
                "is_terminal": False,
            },
            {
                "observation": [1.5, 2.5, 3.5],
                "action": -0.5,
                "reward": 0.75,
                "is_first": False,
                "is_last": True,
                "is_terminal": True,
            },
        ]
        run, dt = rlds_from_steps(steps, "Flat", fps=10)
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run.schema[0], ["observation[0]", "observation[1]", "observation[2]"])
        self.assertEqual(run.schema[1], ["action"])
        self.assertEqual(run.outcome, "Terminated")

    def test_state_keys_action_keys_and_field_mapping(self):
        steps = _make_oxe_steps(num_steps=3)
        mapping = FieldMapping(
            renames={
                "observation.state[0]": "shoulder",
                "action.open_gripper": "gripper_cmd",
            },
            units={"shoulder": {"unit": "deg", "scale": 10.0}},
        )
        run, _ = rlds_from_steps(
            steps,
            "Mapped",
            state_keys=["state[0]", "ee_pose.x"],
            action_keys=["open_gripper"],
            mapping=mapping,
        )
        self.assertEqual(run.schema[0], ["shoulder (deg)", "observation.ee_pose.x"])
        self.assertEqual(run.schema[1], ["gripper_cmd"])
        self.assertAlmostEqual(run.frames[1][1], 0.1 * 10.0)

        with self.assertRaises(ValueError):
            rlds_from_steps(steps, "MissingKey", state_keys=["does_not_exist"])

    @unittest.skipUnless(np is not None and Image is not None, "requires numpy and Pillow")
    def test_camera_image_extraction_and_downscaling(self):
        steps = _make_oxe_steps(
            num_steps=3,
            with_images=True,
            image_size_hw=(320, 240),
            image_key="wrist_image",
        )
        # Auto-discovery finds wrist_image and downscales to <= 128 px
        run, _ = rlds_from_steps(steps, "Cam", image_size=128)
        self.assertTrue(all(f[-1] is not None for f in run.frames))
        # Image tensor is excluded from numeric state signals
        self.assertFalse(any("image" in s for s in run.schema[0]))

        raw_jpeg = base64.b64decode(run.frames[0][-1])
        self.assertTrue(raw_jpeg.startswith(b"\xff\xd8\xff"))
        with Image.open(io.BytesIO(raw_jpeg)) as img:
            self.assertLessEqual(max(img.size), 128)

        # Explicit image_key selects specific camera
        steps[0]["observation"]["image"] = np.full((64, 64, 3), 255, dtype=np.uint8)
        run_explicit, _ = rlds_from_steps(
            steps, "ExplicitCam", image_key="wrist_image", image_size=64
        )
        self.assertIsNotNone(run_explicit.frames[0][-1])

        # image_size=0 disables camera images
        run_no_img, _ = rlds_from_steps(steps, "NoCam", image_size=0)
        self.assertTrue(all(f[-1] is None for f in run_no_img.frames))

    def test_image_3d_python_list_skipped_when_disabled(self):
        steps = _make_oxe_steps(num_steps=2, with_images=True)
        run, _ = rlds_from_steps(steps, "NoImgDeps", image_size=0)
        self.assertFalse(any("image" in s for s in run.schema[0]))
        self.assertTrue(all(f[-1] is None for f in run.frames))

    def test_local_json_and_jsonl_fixtures_and_detect(self):
        ep0 = {"steps": _make_oxe_steps(num_steps=3, offset=0.0, terminal=False), "fps": 20}
        ep1 = {"steps": _make_oxe_steps(num_steps=3, offset=0.5, terminal=True), "fps": 20}
        with TemporaryDirectory() as tmp:
            single_path = Path(tmp) / "single.rlds.json"
            single_path.write_text(json.dumps(ep0), encoding="utf8")
            self.assertEqual(detect_adapter(single_path).name, "rlds")
            refs = rlds_episodes(single_path)
            self.assertEqual(len(refs), 1)
            self.assertAlmostEqual(refs[0].meta["dt"], 0.05)

            run_a, dt_a = rlds(single_path, 0, "Policy A")
            self.assertAlmostEqual(dt_a, 0.05)
            self.assertEqual(run_a.outcome, "Recorded")

            multi_path = Path(tmp) / "multi.json"
            multi_path.write_text(json.dumps({"episodes": [ep0, ep1]}), encoding="utf8")
            self.assertEqual(detect_adapter(multi_path).name, "rlds")
            adapter = get_adapter("rlds")
            m_refs = adapter.list_episodes(multi_path)
            self.assertEqual(len(m_refs), 2)
            run_b, dt_b = adapter.load(multi_path, m_refs[1])
            self.assertAlmostEqual(dt_b, 0.05)
            self.assertEqual(run_b.outcome, "Terminated")

            jsonl_path = Path(tmp) / "episodes.jsonl"
            jsonl_path.write_text(
                "\n".join(json.dumps(e) for e in (ep0, ep1)) + "\n", encoding="utf8"
            )
            self.assertEqual(detect_adapter(jsonl_path).name, "rlds")
            j_refs = rlds_episodes(jsonl_path)
            self.assertEqual(len(j_refs), 2)

            # Paired episodes pass validate()
            pair = episode(
                run_a,
                run_b,
                dt=dt_a,
                seed=0,
                task="OXE_PickPlace",
                outcomes=(run_a.outcome, run_b.outcome),
            )
            validate(pair)
            out_file = Path(tmp) / "pair.json.gz"
            save_episodes(out_file, [pair])
            self.assertTrue(out_file.is_file())

    def test_direct_episode_iterable(self):
        episodes = [
            {"steps": _make_oxe_steps(num_steps=3, offset=0.0)},
            {"steps": _make_oxe_steps(num_steps=4, offset=0.2)},
        ]
        refs = rlds_episodes(episodes)
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[1].meta["frames"], 4)

        run, dt = rlds(episodes, 1, "Ep1", dt=0.04)
        self.assertAlmostEqual(dt, 0.04)
        self.assertEqual(len(run.frames), 4)

        with self.assertRaises(ValueError):
            rlds(episodes, 5, "OOB")
        with self.assertRaises(ValueError):
            rlds(episodes, -1, "Neg")
        with self.assertRaises(ValueError):
            rlds(episodes, True, "Bool")

    def test_mocked_tfds_directory_and_dataset_name(self):
        tf_steps = []
        for s in _make_oxe_steps(num_steps=3, terminal=True):
            tf_steps.append(
                {
                    "observation": {
                        k: _FakeTensor(v) for k, v in s["observation"].items()
                    },
                    "action": {k: _FakeTensor(v) for k, v in s["action"].items()},
                    "reward": _FakeTensor(s["reward"]),
                    "is_first": _FakeTensor(s["is_first"]),
                    "is_last": _FakeTensor(s["is_last"]),
                    "is_terminal": _FakeTensor(s["is_terminal"]),
                }
            )
        fake_ep = {"steps": _FakeTFDataset(tf_steps)}
        calls: dict = {}

        class _FakeBuilder:
            def __init__(self, builder_dir):
                calls["builder_dir"] = builder_dir

            def as_dataset(self, split="train"):
                calls["builder_split"] = split
                return _FakeTFDataset([fake_ep])

        fake_tfds = types.ModuleType("tensorflow_datasets")
        fake_tfds.builder_from_directory = lambda builder_dir: _FakeBuilder(builder_dir)

        def _fake_load(name, split="train", data_dir=None, download=True):
            calls["load"] = (name, split, data_dir)
            calls["download"] = download
            if name == "not_prepared" and not download:
                raise AssertionError("Dataset not_prepared: could not find data")
            return _FakeTFDataset([fake_ep])

        fake_tfds.load = _fake_load

        with TemporaryDirectory() as tmp:
            ds_root = Path(tmp) / "oxe_sample"
            ver_dir = ds_root / "1.0.0"
            ver_dir.mkdir(parents=True)
            (ver_dir / "dataset_info.json").write_text(
                json.dumps({"name": "oxe_sample", "metadata": {"control_freq": 25}}),
                encoding="utf8",
            )
            self.assertEqual(detect_adapter(ds_root).name, "rlds")

            with patch.dict(sys.modules, {"tensorflow_datasets": fake_tfds}):
                refs = rlds_episodes(ds_root, split="val")
                self.assertEqual(len(refs), 1)
                self.assertEqual(calls["builder_dir"], str(ver_dir))
                self.assertEqual(calls["builder_split"], "val")
                self.assertAlmostEqual(refs[0].meta["dt"], 0.04)

                run_dir, dt_dir = rlds(ds_root, 0, "FromDir", split="val")
                self.assertAlmostEqual(dt_dir, 0.04)
                self.assertEqual(len(run_dir.frames), 3)
                self.assertEqual(run_dir.outcome, "Terminated")

                run_name, dt_name = rlds(
                    "bridge_dataset",
                    0,
                    "FromName",
                    split="train",
                    data_dir="/data/oxe",
                )
                self.assertEqual(calls["load"], ("bridge_dataset", "train", "/data/oxe"))
                self.assertIs(calls["download"], False)
                self.assertAlmostEqual(dt_name, 0.1)
                self.assertEqual(len(run_name.frames), 3)

                with self.assertRaisesRegex(ValueError, "not prepared locally.*download=True"):
                    rlds("not_prepared", 0, "Missing")
                rlds("not_prepared", 0, "Fetched", download=True, dt=0.05)
                self.assertIs(calls["download"], True)

    def test_missing_tfds_raises_missing_extra_error(self):
        with TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "tfds_ds"
            ds_dir.mkdir()
            (ds_dir / "dataset_info.json").write_text("{}", encoding="utf8")

            with patch.dict(sys.modules, {"tensorflow_datasets": None}):
                with self.assertRaises(MissingExtraError) as ctx:
                    rlds_episodes(ds_dir)
                self.assertEqual(ctx.exception.extra, "rlds")
                self.assertIn("pip install 'policydiff[rlds]'", str(ctx.exception))

                with self.assertRaises(MissingExtraError) as ctx2:
                    rlds("fractal20220817_data", 0, "OXE")
                self.assertIn("pip install 'policydiff[rlds]'", str(ctx2.exception))

    def test_non_finite_values_rejected(self):
        bad_obs = _make_oxe_steps(num_steps=2)
        bad_obs[1]["observation"]["state"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            rlds_from_steps(bad_obs, "BadObs")

        bad_act = _make_oxe_steps(num_steps=2)
        bad_act[0]["action"]["world_vector"][1] = float("inf")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            rlds_from_steps(bad_act, "BadAct")

        bad_rew = _make_oxe_steps(num_steps=2)
        bad_rew[1]["reward"] = float("-inf")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            rlds_from_steps(bad_rew, "BadRew")


if __name__ == "__main__":
    unittest.main()
