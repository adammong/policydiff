"""Tests for LeRobot Hub repo loading, selective downloads, video decoding, and seed pairing."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from policydiff.adapters import (
    Adapter,
    EpisodeRef,
    LeRobotAdapter,
    MissingExtraError,
    _is_hf_repo_id,
    lerobot,
    lerobot_episodes,
    pair_lerobot,
)
from policydiff.artifacts import validate
from policydiff.recorder import save_episodes

_HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
_HAS_AV = importlib.util.find_spec("av") is not None
_HAS_PIL = importlib.util.find_spec("PIL") is not None
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_MEDIA = _HAS_PYARROW and _HAS_AV and _HAS_PIL and _HAS_NUMPY


def _write_mp4(path: Path, frames_rgb, fps: int = 10) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames_rgb[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        for arr in frames_rgb:
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _make_colored_frames(count: int, width: int, height: int, base_rgb: tuple[int, int, int]):
    import numpy as np

    frames = []
    for i in range(count):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[..., 0] = (base_rgb[0] + i * 25) % 256
        arr[..., 1] = (base_rgb[1] + i * 15) % 256
        arr[..., 2] = (base_rgb[2] + i * 10) % 256
        # Add a bright moving bar so frames are visually distinct.
        x0 = min(width - 20, i * max(1, (width - 20) // max(1, count)))
        arr[height // 4 : 3 * height // 4, x0 : x0 + 20, :] = 255
        frames.append(arr)
    return frames


def _build_v2_fixture(root: Path, *, base_rgb=(20, 40, 200), offset: float = 0.0) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "chunks_size": 1000,
                "fps": 10,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": {
                    "observation.state": {"names": ["shoulder", "elbow"]},
                    "action": {"names": ["cmd_shoulder", "cmd_elbow"]},
                    "observation.images.top": {"dtype": "video", "shape": [240, 320, 3]},
                },
            }
        ),
        encoding="utf8",
    )
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 4})
        + "\n"
        + json.dumps({"episode_index": 1, "length": 3})
        + "\n",
        encoding="utf8",
    )
    for ep_id, n_frames in ((0, 4), (1, 3)):
        pq.write_table(
            pa.table(
                {
                    "episode_index": [ep_id] * n_frames,
                    "frame_index": list(range(n_frames)),
                    "timestamp": [i * 0.1 for i in range(n_frames)],
                    "observation.state": [
                        [offset + ep_id + i * 0.1, offset + ep_id * 0.5 + i * 0.2]
                        for i in range(n_frames)
                    ],
                    "action": [
                        [offset + i * 0.05, -offset - i * 0.05] for i in range(n_frames)
                    ],
                }
            ),
            root / "data" / "chunk-000" / f"episode_{ep_id:06d}.parquet",
        )
        frames = _make_colored_frames(n_frames, 320, 240, base_rgb if ep_id == 0 else (200, 50, 30))
        _write_mp4(
            root / "videos" / "chunk-000" / "observation.images.top" / f"episode_{ep_id:06d}.mp4",
            frames,
            fps=10,
        )
    return root


def _build_v3_fixture(
    root: Path,
    *,
    base_rgb=(30, 180, 70),
    alt_rgb=(210, 80, 20),
    offset: float = 0.0,
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "chunks_size": 1000,
                "fps": 10,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {
                    "observation.state": {"names": ["shoulder", "elbow"]},
                    "action": {"names": ["cmd_shoulder", "cmd_elbow"]},
                    "observation.images.top": {"dtype": "video", "shape": [240, 320, 3]},
                },
            }
        ),
        encoding="utf8",
    )
    # Shard 0 holds episode 0 (4 frames) and episode 1 (3 frames).
    # Shard 1 holds episode 2 (3 frames) — should NOT be downloaded when loading ep 0 or 1!
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1, 2],
                "data/chunk_index": [0, 0, 0],
                "data/file_index": [0, 0, 1],
                "length": [4, 3, 3],
                "videos/observation.images.top/chunk_index": [0, 0, 0],
                "videos/observation.images.top/file_index": [0, 0, 1],
                "videos/observation.images.top/from_timestamp": [0.0, 0.4, 0.0],
                "videos/observation.images.top/to_timestamp": [0.4, 0.7, 0.3],
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 0, 0, 0, 1, 1, 1],
                "frame_index": [0, 1, 2, 3, 0, 1, 2],
                "timestamp": [0.0, 0.1, 0.2, 0.3, 0.0, 0.1, 0.2],
                "observation.state": [
                    [offset + i * 0.1, offset + i * 0.2] for i in range(4)
                ]
                + [[offset + 1.0 + i * 0.1, offset + 1.0 + i * 0.2] for i in range(3)],
                "action": [
                    [offset + i * 0.05, -offset - i * 0.05] for i in range(7)
                ],
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [2, 2, 2],
                "frame_index": [0, 1, 2],
                "timestamp": [0.0, 0.1, 0.2],
                "observation.state": [[9.0 + i, 8.0 + i] for i in range(3)],
                "action": [[0.5, -0.5] for _ in range(3)],
            }
        ),
        root / "data" / "chunk-000" / "file-001.parquet",
    )
    # Concatenated video for shard 0: 4 frames of ep 0 (green) + 3 frames of ep 1 (orange).
    ep0_frames = _make_colored_frames(4, 320, 240, base_rgb)
    ep1_frames = _make_colored_frames(3, 320, 240, alt_rgb)
    _write_mp4(
        root / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4",
        ep0_frames + ep1_frames,
        fps=10,
    )
    # Unrelated video for shard 1 (ep 2).
    _write_mp4(
        root / "videos" / "observation.images.top" / "chunk-000" / "file-001.mp4",
        _make_colored_frames(3, 320, 240, (120, 120, 120)),
        fps=10,
    )
    return root


def _make_fake_hf_module(root: Path):
    """Build a fake huggingface_hub module backed by a local fixture tree."""
    all_files = sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )
    calls = {"list": [], "download": []}

    mod = types.ModuleType("huggingface_hub")

    def list_repo_files(repo_id, *, revision=None, repo_type=None):
        calls["list"].append((repo_id, revision, repo_type))
        return list(all_files)

    def hf_hub_download(repo_id, filename, *, revision=None, cache_dir=None, repo_type=None):
        calls["download"].append((repo_id, filename, revision, cache_dir, repo_type))
        target = root / filename
        if not target.is_file():
            raise FileNotFoundError(f"{filename} missing in fake repo {repo_id}")
        return str(target)

    mod.list_repo_files = list_repo_files
    mod.hf_hub_download = hf_hub_download
    return mod, calls


class LeRobotRepoDetectionTests(unittest.TestCase):
    def test_is_hf_repo_id(self):
        self.assertTrue(_is_hf_repo_id("lerobot/aloha_sim_insertion_human"))
        self.assertTrue(_is_hf_repo_id("my-org/dataset_v3.0"))
        self.assertFalse(_is_hf_repo_id("/abs/path/to/dataset"))
        self.assertFalse(_is_hf_repo_id("./rel/dataset"))
        self.assertFalse(_is_hf_repo_id("../parent/dataset"))
        self.assertFalse(_is_hf_repo_id("~/home/dataset"))
        self.assertFalse(_is_hf_repo_id("foo/bar.parquet"))
        self.assertFalse(_is_hf_repo_id("foo/bar/baz"))
        self.assertFalse(_is_hf_repo_id("onlyname"))
        self.assertFalse(_is_hf_repo_id("org/../bad"))
        self.assertFalse(_is_hf_repo_id(Path("lerobot/aloha_sim_insertion_human")))
        self.assertIsInstance(LeRobotAdapter(), Adapter)

        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "org" / "ds"
            existing.mkdir(parents=True)
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                self.assertFalse(_is_hf_repo_id("org/ds"))
            finally:
                os.chdir(cwd)

    def test_missing_huggingface_hub_raises_missing_extra(self):
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            with self.assertRaises(MissingExtraError) as ctx:
                lerobot("lerobot/example_dataset", 0, "A")
        self.assertEqual(ctx.exception.extra, "hub")
        self.assertIn("policydiff[hub]", str(ctx.exception))


@unittest.skipUnless(_HAS_MEDIA, "requires pyarrow, av, pillow, numpy")
class LeRobotHubAndVideoTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_v2_decode_video_off_by_default_and_enabled(self):
        from PIL import Image

        root = _build_v2_fixture(self.tmp / "v2")
        # Default: decode_video=False drops video bytes.
        run_no_vid, dt = lerobot(root, 0, "NoVid")
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(run_no_vid.seed, 0)
        self.assertEqual(len(run_no_vid.frames), 4)
        self.assertTrue(all(f[-1] is None for f in run_no_vid.frames))

        # image_size=0 also skips decoding even when decode_video=True.
        run_zero, _ = lerobot(root, 0, "ZeroSize", decode_video=True, image_size=0)
        self.assertTrue(all(f[-1] is None for f in run_zero.frames))

        # decode_video=True with image_size=160 embeds valid downscaled JPEGs.
        run_vid, _ = lerobot(root, 0, "WithVid", decode_video=True, image_size=160)
        self.assertEqual(len(run_vid.frames), 4)
        decoded_images = []
        for frame in run_vid.frames:
            b64 = frame[-1]
            self.assertIsInstance(b64, str)
            raw = base64.b64decode(b64)
            img = Image.open(io.BytesIO(raw))
            self.assertEqual(img.format, "JPEG")
            self.assertLessEqual(max(img.size), 160)
            self.assertEqual(img.size, (160, 120))  # aspect ratio preserved (320x240 -> 160x120)
            decoded_images.append(raw)
        # Moving bar makes frames distinct.
        self.assertNotEqual(decoded_images[0], decoded_images[-1])

    def test_v3_decode_video_timestamp_slice(self):
        from PIL import Image

        root = _build_v3_fixture(self.tmp / "v3")
        # Episode 0: green frames [0.0, 0.4) -> 4 frames.
        run0, dt0 = lerobot(root, 0, "Ep0", decode_video=True, image_size=160)
        self.assertAlmostEqual(dt0, 0.1)
        self.assertEqual(run0.seed, 0)
        self.assertEqual(len(run0.frames), 4)
        img0 = Image.open(io.BytesIO(base64.b64decode(run0.frames[0][-1])))
        self.assertEqual(img0.size, (160, 120))
        r0, g0, b0 = img0.getpixel((5, 5))
        self.assertGreater(g0, r0)
        self.assertGreater(g0, b0)

        # Episode 1: orange frames [0.4, 0.7) -> 3 frames.
        run1, dt1 = lerobot(root, 1, "Ep1", decode_video=True, image_size=160)
        self.assertAlmostEqual(dt1, 0.1)
        self.assertEqual(run1.seed, 1)
        self.assertEqual(len(run1.frames), 3)
        img1 = Image.open(io.BytesIO(base64.b64decode(run1.frames[0][-1])))
        r1, g1, b1 = img1.getpixel((5, 5))
        self.assertGreater(r1, g1)
        self.assertGreater(r1, b1)

        # Episode 1 loaded via Adapter ref.meta options also works.
        ref = EpisodeRef(
            id=1,
            name="Ep1Meta",
            source="Hardware",
            meta={"decode_video": True, "camera": "top", "image_size": 128},
        )
        run1_meta, _ = LeRobotAdapter().load(root, ref)
        img1_meta = Image.open(io.BytesIO(base64.b64decode(run1_meta.frames[0][-1])))
        self.assertEqual(img1_meta.size, (128, 96))

    def test_hub_selective_download_v3(self):
        root = _build_v3_fixture(self.tmp / "hub_v3")
        fake_hf, calls = _make_fake_hf_module(root)

        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            self.assertEqual(
                lerobot_episodes("demo/lerobot_v3", revision="main", cache_dir=str(self.tmp / "cache")),
                [0, 1, 2],
            )
            ep_downloads = [c[1] for c in calls["download"]]
            self.assertEqual(
                ep_downloads,
                ["meta/info.json", "meta/episodes/chunk-000/file-000.parquet"],
            )

            # Without decode_video: must NOT download any video or unrelated shard file-001.
            calls["download"].clear()
            run_no_vid, dt = lerobot(
                "demo/lerobot_v3",
                1,
                "HubNoVid",
                revision="rev1",
                cache_dir=str(self.tmp / "cache"),
            )
            self.assertAlmostEqual(dt, 0.1)
            self.assertEqual(run_no_vid.seed, 1)
            self.assertTrue(all(f[-1] is None for f in run_no_vid.frames))
            self.assertEqual(
                [c[1] for c in calls["download"]],
                [
                    "meta/info.json",
                    "meta/episodes/chunk-000/file-000.parquet",
                    "data/chunk-000/file-000.parquet",
                ],
            )
            self.assertTrue(all(c[2] == "rev1" for c in calls["download"]))
            self.assertTrue(all(c[4] == "dataset" for c in calls["download"]))

            # With decode_video=True: downloads ONLY matching video shard file-000.mp4.
            calls["download"].clear()
            run_vid, _ = lerobot(
                "demo/lerobot_v3",
                1,
                "HubVid",
                decode_video=True,
                camera="top",
                image_size=160,
            )
            self.assertEqual(len(run_vid.frames), 3)
            self.assertTrue(all(f[-1] is not None for f in run_vid.frames))
            self.assertEqual(
                [c[1] for c in calls["download"]],
                [
                    "meta/info.json",
                    "meta/episodes/chunk-000/file-000.parquet",
                    "data/chunk-000/file-000.parquet",
                    "videos/observation.images.top/chunk-000/file-000.mp4",
                ],
            )

    def test_hub_selective_download_v2(self):
        root = _build_v2_fixture(self.tmp / "hub_v2")
        fake_hf, calls = _make_fake_hf_module(root)

        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            run_vid, dt = lerobot(
                "demo/lerobot_v2",
                1,
                "HubV2",
                decode_video=True,
                image_size=160,
            )
            self.assertAlmostEqual(dt, 0.1)
            self.assertEqual(run_vid.seed, 1)
            self.assertEqual(len(run_vid.frames), 3)
            self.assertEqual(
                [c[1] for c in calls["download"]],
                [
                    "meta/info.json",
                    "meta/episodes.jsonl",
                    "data/chunk-000/episode_000001.parquet",
                    "videos/chunk-000/observation.images.top/episode_000001.mp4",
                ],
            )

    def test_pair_lerobot_uses_episode_index_as_seed_and_validates(self):
        ds_a = _build_v3_fixture(self.tmp / "ds_a", base_rgb=(20, 180, 60), offset=0.0)
        ds_b = _build_v3_fixture(self.tmp / "ds_b", base_rgb=(200, 60, 40), offset=0.25)

        paired = [
            pair_lerobot(
                ds_a,
                ds_b,
                ep_idx,
                names=("Baseline", "Candidate"),
                task="Insertion",
                decode_video=True,
                image_size=160,
            )
            for ep_idx in (0, 1)
        ]
        self.assertEqual([ep["seed"] for ep in paired], [0, 1])
        for ep in paired:
            validate(ep)
            self.assertEqual(len(ep["runs"]), 2)
            self.assertTrue(all(f[-1] is not None for run in ep["runs"] for f in run["frames"]))

        out = self.tmp / "paired.json"
        save_episodes(out, paired)
        loaded = json.loads(out.read_text(encoding="utf8"))
        self.assertEqual([ep["seed"] for ep in loaded], [0, 1])

    def test_missing_video_backends_raise_missing_extra(self):
        root = _build_v2_fixture(self.tmp / "no_video_backend")
        with mock.patch.dict(sys.modules, {"av": None, "torchvision": None, "torchvision.io": None}):
            with self.assertRaises(MissingExtraError) as ctx:
                lerobot(root, 0, "A", decode_video=True, image_size=160)
        self.assertEqual(ctx.exception.extra, "video")
        self.assertIn("policydiff[video]", str(ctx.exception))

    def test_torchvision_fallback_and_frame_count_mismatch(self):
        import numpy as np
        from PIL import Image

        root = _build_v2_fixture(self.tmp / "tv_fallback")
        fake_frames = _make_colored_frames(4, 320, 240, (10, 90, 210))
        tv_mod = types.ModuleType("torchvision")
        tv_io = types.ModuleType("torchvision.io")

        def fake_read_video(path, *, pts_unit="sec", start_pts=None, end_pts=None):
            return np.stack(fake_frames, axis=0), None, {"video_fps": 10.0}

        tv_io.read_video = fake_read_video
        tv_mod.io = tv_io
        with mock.patch.dict(sys.modules, {"av": None, "torchvision": tv_mod, "torchvision.io": tv_io}):
            run, dt = lerobot(root, 0, "TV", decode_video=True, image_size=160)
        self.assertAlmostEqual(dt, 0.1)
        self.assertEqual(len(run.frames), 4)
        img = Image.open(io.BytesIO(base64.b64decode(run.frames[0][-1])))
        self.assertEqual(img.format, "JPEG")
        self.assertEqual(img.size, (160, 120))

        # Frame count mismatch raises clear ValueError.
        bad_video = root / "videos" / "chunk-000" / "observation.images.top" / "episode_000000.mp4"
        _write_mp4(bad_video, _make_colored_frames(2, 320, 240, (0, 0, 255)), fps=10)
        with self.assertRaisesRegex(ValueError, "Video frame count mismatch"):
            lerobot(root, 0, "Mismatch", decode_video=True, image_size=160)


@unittest.skipUnless(
    os.environ.get("POLICYDIFF_NETWORK_TESTS"),
    "set POLICYDIFF_NETWORK_TESTS=1 to run Hub network test",
)
class LeRobotHubNetworkTests(unittest.TestCase):
    def test_real_hub_repo_episode_listing(self):
        eps = lerobot_episodes("lerobot/aloha_sim_insertion_human")
        self.assertIn(0, eps)


if __name__ == "__main__":
    unittest.main()
