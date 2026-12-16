"""Tests for the framework-independent episode recorder."""
import base64
import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from policydiff import recorder
from policydiff.artifacts import validate
from policydiff.cli import read

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "fixtures" / "format"
SCHEMA_PATH = ROOT / "docs" / "format.schema.json"


def _iter_episodes(data):
    return data if isinstance(data, list) else [data]


class RecorderTests(unittest.TestCase):
    def make_run(self, name, rewards=(1, 2), source="Simulation"):
        run = recorder.Run(name, source=source)
        for reward in rewards:
            run.log({"Position (m)": reward}, {"Force (N)": reward + 1}, reward)
        return run

    def test_save_json_round_trip_and_episode_schema(self):
        a = self.make_run("baseline", source="Recorded")
        b = self.make_run("candidate", rewards=(3, 4))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            recorder.save(path, a, b, dt=0.05, seed=7, task="Balance",
                          outcomes=("Success", "Failure"))
            loaded = json.loads(path.read_text())

        self.assertEqual(len(loaded), 1)
        episode = loaded[0]
        self.assertEqual(episode["format"], 1)
        self.assertEqual(episode["task"], "Balance")
        self.assertEqual(episode["signals"], [["Position (m)"], ["Force (N)"]])
        self.assertEqual(episode["seed"], 7)
        self.assertEqual(episode["dt"], 0.05)
        self.assertEqual([run["name"] for run in episode["runs"]],
                         ["baseline", "candidate"])
        self.assertEqual([run["source"] for run in episode["runs"]],
                         ["Recorded", "Simulation"])
        self.assertEqual([run["outcome"] for run in episode["runs"]],
                         ["Success", "Failure"])
        self.assertEqual([run["score"] for run in episode["runs"]], [3.0, 7.0])
        self.assertEqual(episode["runs"][0]["frames"], [
            [1.0, 1.0, 2.0, None], [2.0, 2.0, 3.0, None]
        ])

    def test_log_encodes_jpeg_and_rejects_empty_or_reordered_schema(self):
        run = recorder.Run("image")
        run.log({"x": 1}, {"u": 2}, jpeg=b"jpeg-bytes")
        self.assertEqual(run.frames[0][-1], base64.b64encode(b"jpeg-bytes").decode())
        with self.assertRaisesRegex(ValueError, "Include state and action"):
            run.log({}, {"u": 1})
        with self.assertRaisesRegex(ValueError, "Signal order changed"):
            run.log({"y": 1}, {"u": 1})

    def test_save_rejects_incompatible_runs_and_invalid_dt(self):
        a = self.make_run("a")
        b = recorder.Run("b")
        b.log({"Other (m)": 1}, {"Force (N)": 1})
        b.log({"Other (m)": 2}, {"Force (N)": 2})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            with self.assertRaises(ValueError):
                recorder.save(path, a, b, dt=0.1)
            with self.assertRaises(ValueError):
                recorder.save(path, a, a, dt=0)
            short = recorder.Run("short")
            short.log({"Position (m)": 1}, {"Force (N)": 1})
            with self.assertRaises(ValueError):
                recorder.save(path, short, short, dt=0.1)

    def test_record_gym_collects_samples_and_stops_on_termination(self):
        class FakeEnv:
            def __init__(self):
                self.steps = 0
                self.seed = None

            def reset(self, seed):
                self.seed = seed
                return [0.25, 0.5], {}

            def step(self, action):
                self.steps += 1
                return [self.steps, 0.5], 1.5, self.steps == 2, False, {}

        env = FakeEnv()
        actions = []

        def predict(obs):
            action = [obs[0] + 1]
            actions.append((list(obs), action))
            return action

        run = recorder.record_gym(env, predict, "gym-run", seed=23, steps=10)
        self.assertEqual(env.seed, 23)
        self.assertEqual(env.steps, 2)
        self.assertEqual(len(run.frames), 2)
        self.assertEqual(run.schema, [["Observation 0", "Observation 1"], ["Action 0"]])
        self.assertEqual(run.frames, [
            [1.5, 0.25, 0.5, 1.25, None],
            [1.5, 1.0, 0.5, 2.0, None],
        ])
        self.assertEqual(len(actions), 2)

    def test_format_version_written_by_all_savers_without_mutating_input(self):
        a = self.make_run("a")
        b = self.make_run("b")
        ep = recorder.episode(a, b, dt=0.02, seed=1, task="Reach")
        self.assertEqual(ep["format"], 1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            single_path = root / "single.json"
            recorder.save_run(single_path, a, dt=0.02, seed=2, task="Reach")
            single_loaded = json.loads(single_path.read_text(encoding="utf8"))
            self.assertEqual(single_loaded[0]["format"], 1)
            validate(single_loaded[0])

            manual_ep = {k: v for k, v in ep.items() if k != "format"}
            self.assertNotIn("format", manual_ep)
            multi_path = root / "multi.json"
            recorder.save_episodes(multi_path, [manual_ep])
            self.assertNotIn("format", manual_ep)
            multi_loaded = json.loads(multi_path.read_text(encoding="utf8"))
            self.assertEqual(multi_loaded[0]["format"], 1)
            validate(multi_loaded[0])

    def test_format_version_validation_in_validate_and_cli_read(self):
        a = self.make_run("a")
        b = self.make_run("b")
        base = recorder.episode(a, b, dt=0.02, seed=0, task="Check")

        # Omitted format is accepted as version 1.
        omitted = {k: v for k, v in base.items() if k != "format"}
        validate(omitted)
        validate(base)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps([omitted]), encoding="utf8")
            self.assertEqual(len(read(path)), 1)
            path.write_text(json.dumps([base]), encoding="utf8")
            self.assertEqual(len(read(path)), 1)

            for bad in (0, 2, 99, True, False, "1", None, 1.0):
                bad_ep = dict(base, format=bad)
                with self.subTest(format=bad):
                    with self.assertRaisesRegex(ValueError, "Unsupported recording format version"):
                        validate(bad_ep)
                    path.write_text(json.dumps([bad_ep]), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "Unsupported recording format version"):
                        read(path)

    def test_validate_rejects_cross_field_and_non_finite_errors(self):
        a = self.make_run("a")
        b = self.make_run("b")
        base = recorder.episode(a, b, dt=0.02, seed=0, task="Edge")

        # Non-finite float in frame value.
        nan_ep = json.loads(json.dumps(base))
        nan_ep["runs"][0]["frames"][0][1] = float("nan")
        with self.assertRaises(ValueError):
            validate(nan_ep)

        # Non-finite score.
        inf_score = json.loads(json.dumps(base))
        inf_score["runs"][0]["score"] = float("inf")
        with self.assertRaises(ValueError):
            validate(inf_score)

        # Cross-field wrong width (5 entries when 1 state + 1 action expects 4).
        wide_ep = json.loads(json.dumps(base))
        wide_ep["runs"][0]["frames"][0] = [0.0, 1.0, 2.0, 3.0, None]
        with self.assertRaisesRegex(ValueError, "expected 4 entries"):
            validate(wide_ep)

        # Boolean in numeric column.
        bool_ep = json.loads(json.dumps(base))
        bool_ep["runs"][0]["frames"][0][1] = True
        with self.assertRaises(ValueError):
            validate(bool_ep)

        # Bad alt_actions length and entry width.
        bad_alt_len = json.loads(json.dumps(base))
        bad_alt_len["runs"][0]["alt_actions"] = [[1.0]]
        with self.assertRaises(ValueError):
            validate(bad_alt_len)

        bad_alt_width = json.loads(json.dumps(base))
        bad_alt_width["runs"][0]["alt_actions"] = [[1.0, 2.0], [1.0]]
        with self.assertRaises(ValueError):
            validate(bad_alt_width)

        # Bad skeleton parent cycle / mismatch.
        bad_skel = json.loads(json.dumps(base))
        bad_skel["runs"][0]["skeleton"] = {
            "parents": [-1, 1],
            "poses": [[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 0, 0]]],
        }
        with self.assertRaises(ValueError):
            validate(bad_skel)


class FormatConformanceTests(unittest.TestCase):
    def test_valid_fixtures_pass_validate(self):
        valid_files = sorted((FIXTURES / "valid").glob("*.json"))
        self.assertTrue(valid_files, "Expected valid format fixtures")
        for path in valid_files:
            with self.subTest(fixture=path.name):
                data = json.loads(path.read_text(encoding="utf8"))
                episodes = _iter_episodes(data)
                self.assertTrue(episodes)
                for ep in episodes:
                    validate(ep)

    def test_invalid_fixtures_fail_validate(self):
        invalid_files = sorted((FIXTURES / "invalid").glob("*.json"))
        self.assertTrue(invalid_files, "Expected invalid format fixtures")
        for path in invalid_files:
            with self.subTest(fixture=path.name):
                data = json.loads(path.read_text(encoding="utf8"))
                with self.assertRaises(ValueError):
                    for ep in _iter_episodes(data):
                        validate(ep)

    def test_bundled_recordings_pass_validate(self):
        hopper = json.loads((ROOT / "policydiff" / "episodes.json").read_text(encoding="utf8"))
        for ep in hopper:
            validate(ep)
        arm = json.loads(
            gzip.decompress((ROOT / "policydiff" / "arm.json.gz").read_bytes()).decode("utf8")
        )
        for ep in arm:
            validate(ep)


@unittest.skipUnless(importlib.util.find_spec("jsonschema"), "requires schema extra")
class FormatSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jsonschema

        cls.jsonschema = jsonschema
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf8"))
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    def test_valid_fixtures_match_schema(self):
        valid_files = sorted((FIXTURES / "valid").glob("*.json"))
        self.assertTrue(valid_files, "Expected valid format fixtures")
        for path in valid_files:
            with self.subTest(fixture=path.name):
                data = json.loads(path.read_text(encoding="utf8"))
                self.validator.validate(data)

    def test_invalid_fixtures_fail_schema(self):
        invalid_files = sorted((FIXTURES / "invalid").glob("*.json"))
        self.assertTrue(invalid_files, "Expected invalid format fixtures")
        for path in invalid_files:
            with self.subTest(fixture=path.name):
                data = json.loads(path.read_text(encoding="utf8"))
                with self.assertRaises(self.jsonschema.ValidationError):
                    self.validator.validate(data)

    def test_bundled_examples_match_schema(self):
        hopper = json.loads((ROOT / "policydiff" / "episodes.json").read_text(encoding="utf8"))
        self.validator.validate(hopper)
        arm = json.loads(
            gzip.decompress((ROOT / "policydiff" / "arm.json.gz").read_bytes()).decode("utf8")
        )
        self.validator.validate(arm)


if __name__ == "__main__":
    unittest.main()
