"""Tests for the framework-independent episode recorder."""
import base64
import json
import tempfile
import unittest
from pathlib import Path

from policydiff import recorder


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


if __name__ == "__main__":
    unittest.main()
