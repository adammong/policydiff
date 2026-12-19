"""Regression tests for review follow-ups on the merged import, stream and LeRobot PRs."""

import gzip
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from policydiff import adapters
from policydiff.artifacts import Issue, _first_timestamp, discover
from policydiff.importer import ImportMapping, _prompt_save_mapping, _suggested_pair_dt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk" / "ros2" / "policydiff_ros"))
from policydiff_ros.record_node import parse_args  # noqa: E402

HEADER = {
    "type": "header",
    "task": "Robot",
    "seed": 0,
    "dt": 0.1,
    "signals": [["x"], ["u"]],
    "run": {"name": "A", "source": "Sim"},
}


class SuggestedPairDtTest(unittest.TestCase):
    def test_uses_issue_dt_when_present(self):
        issue = Issue("dt_mismatch", "error", "dt", "differ", {"op": "resample", "dt": 0.05})
        self.assertEqual(_suggested_pair_dt(issue, {"dt": 0.02}, {"dt": 0.04}), 0.05)

    def test_falls_back_to_coarser_dt_without_fix(self):
        for fix in (None, {"op": "resample"}, {"op": "resample", "dt": None}):
            issue = Issue("dt_mismatch", "error", "dt", "differ", fix)
            self.assertEqual(_suggested_pair_dt(issue, {"dt": 0.02}, {"dt": 0.04}), 0.04)


class SharedClockFirstTimestampTest(unittest.TestCase):
    def test_shared_alignment_uses_overlap_start(self):
        ep = {
            "clock_alignment": {
                "mode": "shared",
                "origin_a": 10.0,
                "origin_b": 12.0,
                "offset_seconds": 2.0,
                "overlap_start": 12.0,
                "overlap_end": 20.0,
            },
            "runs": [{"time_origin": 10.0}, {"time_origin": 12.0}],
        }
        self.assertEqual(_first_timestamp(ep), 12.0)

    def test_relative_alignment_keeps_time_origin(self):
        ep = {"runs": [{"time_origin": 10.0}]}
        self.assertEqual(_first_timestamp(ep), 10.0)


class StreamDiscoveryTest(unittest.TestCase):
    def test_plain_jsonl_needs_stream_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "episodes.jsonl").write_text(
                json.dumps({"episode_index": 0, "length": 10}) + "\n", encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "No requested artifacts"):
                discover(root, {"trace"})

    def test_plain_and_gzip_jsonl_with_header_are_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trace.jsonl"
            path.write_text(json.dumps(HEADER) + "\n", encoding="utf8")
            self.assertEqual(discover(root, {"trace"}), {"trace": path})
            path.unlink()
            gz = root / "results.jsonl.gz"
            with gzip.open(gz, "wt", encoding="utf8") as fh:
                fh.write(json.dumps(HEADER) + "\n")
            self.assertEqual(discover(root, {"trace"}), {"trace": gz})


class PromptSaveMappingTest(unittest.TestCase):
    def _run(self, answers, cwd):
        out = []

        class Out:
            def write(self, text):
                out.append(text)

            def flush(self):
                pass

        it = iter(answers)
        with mock.patch("builtins.input", side_effect=lambda _="": next(it)):
            written = _prompt_save_mapping(ImportMapping(dt=0.05), str(cwd / "map.json"), out=Out())
        return written, "".join(out)

    def test_reprompts_on_bad_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            written, text = self._run([str(cwd / "map.txt"), str(cwd / "ok.json")], cwd)
            self.assertEqual(written, cwd / "ok.json")
            self.assertIn("must end in .json", text)
            self.assertEqual(json.loads(written.read_text())["dt"], 0.05)

    def test_declining_overwrite_keeps_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            existing = cwd / "map.json"
            existing.write_text("keep", encoding="utf8")
            written, text = self._run(["", "n", "n"], cwd)
            self.assertIsNone(written)
            self.assertEqual(existing.read_text(), "keep")
            self.assertIn("not saved", text)

    def test_confirming_overwrite_replaces_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            existing = cwd / "map.json"
            existing.write_text("old", encoding="utf8")
            written, _ = self._run(["", "y"], cwd)
            self.assertEqual(written, existing)
            self.assertEqual(json.loads(existing.read_text())["dt"], 0.05)


class Ros2QosArgsTest(unittest.TestCase):
    def test_defaults_to_best_effort(self):
        args = parse_args(["--state", "/joint_states", "--action", "/cmd", "--rate", "10", "-o", "r.pdrec.jsonl"])
        self.assertEqual(args.qos_reliability, "best_effort")

    def test_accepts_reliable(self):
        args = parse_args(
            [
                "--state", "/joint_states", "--action", "/cmd", "--rate", "10", "-o", "r.pdrec.jsonl",
                "--qos-reliability", "reliable",
            ]
        )
        self.assertEqual(args.qos_reliability, "reliable")


class VideoFrameToleranceTest(unittest.TestCase):
    def _decode(self, decoded, expected):
        frames = [object() for _ in range(decoded)]

        class Stream:
            average_rate = 10
            time_base = None

        class Container:
            streams = type("S", (), {"video": [Stream()]})()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def decode(self, video=0):
                for i, _ in enumerate(frames):
                    yield type("F", (), {"time": i / 10, "to_image": lambda self: None})()

        av = mock.Mock()
        av.open.return_value = Container()

        def fake_try_import(name):
            return av if name == "av" else None

        with mock.patch.object(adapters, "_try_import", side_effect=fake_try_import), \
             mock.patch.object(adapters, "_require_extra", return_value=object()), \
             mock.patch.object(adapters, "_encode_jpeg_pil", side_effect=lambda img, size: b"j"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = adapters._decode_video_frames(
                    Path("v.mp4"), image_size=8, expected_count=expected
                )
        return result, caught

    def test_one_extra_frame_is_trimmed(self):
        result, caught = self._decode(5, 4)
        self.assertEqual(len(result), 4)
        self.assertTrue(any("trimmed" in str(w.message) for w in caught))

    def test_one_missing_frame_repeats_last(self):
        result, caught = self._decode(3, 4)
        self.assertEqual(len(result), 4)
        self.assertTrue(any("repeated" in str(w.message) for w in caught))

    def test_larger_mismatch_still_raises(self):
        with self.assertRaisesRegex(ValueError, "Video frame count mismatch"):
            self._decode(2, 4)


if __name__ == "__main__":
    unittest.main()
