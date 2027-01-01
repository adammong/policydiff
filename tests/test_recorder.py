"""Tests for the framework-independent episode recorder."""
import base64
import contextlib
import gzip
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import policydiff
from policydiff import (
    CallableRunner,
    HopperActorRunner,
    PolicyRunner,
    SB3Runner,
    adapters,
    artifacts,
    as_runner,
    diff,
    evaluate_runners,
    recorder,
    same_input_actions,
)
from policydiff.artifacts import validate
from policydiff.cli import read

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "format"
SCHEMA_PATH = ROOT / "docs" / "format.schema.json"


def _iter_episodes(data):
    return data if isinstance(data, list) else [data]


class _FakeTensor:
    """Minimal tensor-like wrapper to verify .detach().cpu().tolist() without torch."""

    def __init__(self, data):
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._data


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

    def test_writers_validate_dt_seed_and_task(self):
        a = self.make_run("a")
        b = self.make_run("b")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            for dt in (0, 61, 120, -0.1, float("nan"), float("inf"), True, "0.02", None):
                with self.subTest(dt=dt):
                    with self.assertRaises(ValueError):
                        recorder.episode(a, b, dt=dt)
                    with self.assertRaises(ValueError):
                        recorder.save(path, a, b, dt=dt)
                    with self.assertRaises(ValueError):
                        recorder.save_run(path, a, dt=dt)
            for seed in (True, False, "s1", 1.5, None):
                with self.subTest(seed=seed):
                    with self.assertRaises(ValueError):
                        recorder.episode(a, b, dt=0.02, seed=seed)
                    with self.assertRaises(ValueError):
                        recorder.save(path, a, b, dt=0.02, seed=seed)
                    with self.assertRaises(ValueError):
                        recorder.save_run(path, a, dt=0.02, seed=seed)
            for task in (None, 123, ["Reach"]):
                with self.subTest(task=task):
                    with self.assertRaises(ValueError):
                        recorder.episode(a, b, dt=0.02, task=task)
                    with self.assertRaises(ValueError):
                        recorder.save(path, a, b, dt=0.02, task=task)
                    with self.assertRaises(ValueError):
                        recorder.save_run(path, a, dt=0.02, task=task)

            valid = recorder.episode(a, b, dt=0.02, seed=1, task="Reach")
            for field, value in (
                ("dt", 120),
                ("dt", float("nan")),
                ("seed", True),
                ("seed", "s1"),
                ("task", None),
            ):
                bad = dict(valid)
                bad[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        recorder.save_episodes(path, [bad])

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

    def test_record_gym_takes_signal_names(self):
        class FakeEnv:
            resets = 0

            def reset(self, seed):
                FakeEnv.resets += 1
                return [0.25, 0.5], {}

            def step(self, action):
                return [0.25, 0.5], 1.0, True, False, {}

        def record(**names):
            return recorder.record_gym(FakeEnv(), lambda obs: [1.0], "named", seed=0, **names)

        run = record(state_names=("pos", "vel"), action_names=["torque"])
        self.assertEqual(run.schema, [["pos", "vel"], ["torque"]])
        self.assertEqual(run.outcome, "Terminated")
        self.assertEqual(record(state_names=["pos", "vel"]).schema[1], ["Action 0"])
        with self.assertRaisesRegex(ValueError, "Expected 1 state values, got 2"):
            record(state_names=["pos"])
        with self.assertRaisesRegex(ValueError, "Expected 2 action values, got 1"):
            record(action_names=["a", "b"])
        resets = FakeEnv.resets
        for bad in ([], ["a", "a"], ["a", ""], ["a", 1]):
            with self.assertRaisesRegex(ValueError, "State names must be unique non-empty strings"):
                record(state_names=bad)
        with self.assertRaisesRegex(ValueError, "Action names must be unique"):
            record(action_names=[])
        self.assertEqual(FakeEnv.resets, resets)

    def test_public_batched_exports(self):
        for symbol in ("BatchedRecorder", "record_vector_gym", "pair_runs"):
            self.assertIs(getattr(policydiff, symbol), getattr(recorder, symbol))
            self.assertIs(getattr(adapters, symbol), getattr(recorder, symbol))
        self.assertTrue(callable(adapters.isaac_batch_sample))

    def test_batched_recorder_staggered_termination_and_outcomes(self):
        rec = recorder.BatchedRecorder(
            "policy-a",
            seeds=[10, 3, 7],
            source="Sim",
            state_names=["Pos (m)", "Vel (m/s)"],
            action_names=["Torque (Nm)"],
        )
        self.assertEqual(list(rec.runs), [10, 3, 7])
        self.assertEqual(rec.active, 3)
        self.assertFalse(rec.all_done)

        # Step 0: all envs active
        rec.log(
            [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]],
            [[0.5], [1.5], [2.5]],
            rewards=[1.0, 2.0, 3.0],
            dones=[False, False, False],
            truncated=[False, False, False],
        )
        # Step 1: env 0 (seed 10) terminates
        rec.log(
            [[0.1, 1.1], [1.1, 2.1], [2.1, 3.1]],
            [[0.6], [1.6], [2.6]],
            rewards=[1.5, 2.5, 3.5],
            dones=[True, False, False],
            truncated=[False, False, False],
        )
        self.assertEqual(rec.done, (True, False, False))
        self.assertEqual(rec.active, 2)

        # Step 2: env 0 has post-reset garbage (must be ignored); env 1 (seed 3) truncates
        rec.log(
            [[999.0, 999.0], [1.2, 2.2], [2.2, 3.2]],
            [[999.0], [1.7], [2.7]],
            rewards=[-100.0, 3.0, 4.0],
            dones=[False, False, False],
            truncated=[True, True, False],
        )
        # Step 3: env 0 and env 1 ignored; env 2 (seed 7) continues without finishing
        rec.log(
            [[888.0, 888.0], [777.0, 777.0], [2.3, 3.3]],
            [[888.0], [777.0], [2.8]],
            rewards=[-50.0, -50.0, 4.5],
            dones=[False, True, False],
            truncated=[False, False, False],
        )

        self.assertEqual(
            rec.outcomes,
            {10: "Terminated", 3: "Time limit", 7: "Recorded"},
        )
        self.assertEqual(
            {s: r.outcome for s, r in rec.runs.items()},
            {10: "Terminated", 3: "Time limit", 7: "Recorded"},
        )
        self.assertEqual([len(rec.runs[s].frames) for s in (10, 3, 7)], [2, 3, 4])
        self.assertEqual(rec.runs[10].frames, [
            [1.0, 0.0, 1.0, 0.5, None],
            [1.5, 0.1, 1.1, 0.6, None],
        ])
        self.assertEqual(rec.runs[3].frames[-1], [3.0, 1.2, 2.2, 1.7, None])
        self.assertEqual(rec.runs[7].frames[-1], [4.5, 2.3, 3.3, 2.8, None])
        self.assertEqual(rec.runs[10].source, "Sim")

    def test_batched_recorder_tensors_dict_states_and_validation(self):
        rec = recorder.BatchedRecorder("tensor", seeds=[0, 1])
        rec.log(
            {"vel": _FakeTensor([[1.0], [2.0]]), "pos": _FakeTensor([[3.0, 4.0], [5.0, 6.0]])},
            _FakeTensor([10.0, 20.0]),
            rewards=_FakeTensor([[1.0], [2.0]]),
            done=_FakeTensor([[0], [1]]),
            jpegs=[b"img0", None],
        )
        self.assertEqual(
            rec.runs[0].schema,
            [["pos 0", "pos 1", "vel 0"], ["Action 0"]],
        )
        self.assertEqual(rec.runs[0].frames[0][-1], base64.b64encode(b"img0").decode())
        self.assertIsNone(rec.runs[1].frames[0][-1])
        self.assertEqual(rec.outcomes, {0: "Recorded", 1: "Terminated"})

        with self.assertRaises(ValueError):
            recorder.BatchedRecorder("bad", seeds=[])
        with self.assertRaises(ValueError):
            recorder.BatchedRecorder("bad", seeds=[1, 1])
        with self.assertRaises(ValueError):
            recorder.BatchedRecorder("bad", seeds=[True])
        with self.assertRaises(ValueError):
            recorder.BatchedRecorder("bad", seeds=[0], state_names=["x", "x"])
        with self.assertRaises(ValueError):
            rec.log([[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            rec.log([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0], dones=[0, 0], done=[0, 0])

    def test_batched_recorder_dict_schema_and_atomic_validation(self):
        rec = recorder.BatchedRecorder("dict-schema", seeds=[0, 1])
        rec.log(
            {"pos": [[1.0, 2.0], [3.0, 4.0]], "vel": [[0.1], [0.2]]},
            {"torque": [[5.0], [6.0]]},
            rewards=[1.0, 2.0],
        )
        self.assertEqual(rec.runs[0].schema, [["pos 0", "pos 1", "vel 0"], ["torque 0"]])

        with self.assertRaisesRegex(ValueError, "State signal names do not match schema"):
            rec.log(
                {"position": [[1.0, 2.0], [3.0, 4.0]], "vel": [[0.1], [0.2]]},
                {"torque": [[5.0], [6.0]]},
            )
        with self.assertRaisesRegex(ValueError, "Action signal names do not match schema"):
            rec.log(
                {"pos": [[1.0, 2.0], [3.0, 4.0]], "vel": [[0.1], [0.2]]},
                {"force": [[5.0], [6.0]]},
            )
        with self.assertRaisesRegex(ValueError, "State signal names do not match schema"):
            rec.log(
                {"pos": [[1.0], [3.0]], "vel": [[0.1, 0.5], [0.2, 0.6]]},
                {"torque": [[5.0], [6.0]]},
            )

        frames = [list(frame) for frame in rec.runs[0].frames]
        other_frames = [list(frame) for frame in rec.runs[1].frames]
        with self.assertRaisesRegex(ValueError, "Expected 1 action values, got 2"):
            rec.log(
                [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                [[0.7], [0.8, 0.9]],
                rewards=[3.0, 4.0],
                dones=[True, False],
            )
        self.assertEqual(rec.runs[0].frames, frames)
        self.assertEqual(rec.runs[1].frames, other_frames)
        self.assertEqual(rec.done, (False, False))
        self.assertEqual(rec.outcomes, {0: "Recorded", 1: "Recorded"})
        self.assertEqual(rec.runs[0].outcome, "Recorded")

        fresh = recorder.BatchedRecorder("fresh", seeds=[0, 1])
        with self.assertRaisesRegex(ValueError, "State signal names do not match schema"):
            fresh.log({"pos": [[1.0, 2.0], [3.0]]}, [[1.0], [2.0]])
        self.assertIsNone(fresh.state_names)
        self.assertIsNone(fresh.action_names)
        self.assertEqual(fresh.runs[0].frames, [])
        self.assertEqual(fresh.runs[1].frames, [])

    def test_batched_recorder_dict_batches_with_explicit_names(self):
        rec = recorder.BatchedRecorder(
            "named",
            seeds=[0, 1],
            state_names=["x (m)", "y (m)", "v (m/s)"],
            action_names=["tau (N m)"],
        )
        rec.log(
            {"vel": [[0.1], [0.2]], "pos": [[1.0, 2.0], [3.0, 4.0]]},
            {"torque": [[5.0], [6.0]]},
            rewards=[1.0, 2.0],
        )
        rec.log(
            {"vel": [[0.3], [0.4]], "pos": [[1.5, 2.5], [3.5, 4.5]]},
            {"torque": [[7.0], [8.0]]},
        )
        self.assertEqual(
            rec.runs[0].schema, [["x (m)", "y (m)", "v (m/s)"], ["tau (N m)"]]
        )
        self.assertEqual(rec.runs[0].frames, [
            [1.0, 1.0, 2.0, 0.1, 5.0, None],
            [0.0, 1.5, 2.5, 0.3, 7.0, None],
        ])
        self.assertEqual(rec.runs[1].frames[-1], [0.0, 3.5, 4.5, 0.4, 8.0, None])

        frames = [list(frame) for frame in rec.runs[0].frames]
        other_frames = [list(frame) for frame in rec.runs[1].frames]
        bad_steps = [
            (
                "State signal names do not match schema",
                {"position": [[1.0, 2.0], [3.0, 4.0]], "vel": [[0.1], [0.2]]},
                {"torque": [[5.0], [6.0]]},
            ),
            (
                "State signal names do not match schema",
                {"pos": [[1.0], [3.0]], "vel": [[0.1, 0.5], [0.2, 0.6]]},
                {"torque": [[5.0], [6.0]]},
            ),
            (
                "Action signal names do not match schema",
                {"pos": [[1.0, 2.0], [3.0, 4.0]], "vel": [[0.1], [0.2]]},
                {"force": [[5.0], [6.0]]},
            ),
        ]
        for message, states, actions in bad_steps:
            with self.subTest(message=message, states=states, actions=actions):
                with self.assertRaisesRegex(ValueError, message):
                    rec.log(states, actions, dones=[True, True])
        self.assertEqual(rec.runs[0].frames, frames)
        self.assertEqual(rec.runs[1].frames, other_frames)
        self.assertEqual(rec.done, (False, False))
        self.assertEqual(rec.state_names, ["x (m)", "y (m)", "v (m/s)"])
        self.assertEqual(rec.action_names, ["tau (N m)"])

        short = recorder.BatchedRecorder("short", seeds=[0], state_names=["x", "y"])
        with self.assertRaisesRegex(ValueError, "Expected 2 state values, got 3"):
            short.log({"pos": [[1.0, 2.0]], "vel": [[0.1]]}, [[1.0]])
        self.assertEqual(short.runs[0].frames, [])

        # A rejected first step must not lock in its dict key layout.
        first = recorder.BatchedRecorder("first", seeds=[0], state_names=["a", "b"])
        with self.assertRaisesRegex(ValueError, "Expected 2 state values, got 3"):
            first.log({"wrong": [[1.0, 2.0, 3.0]]}, [[1.0]])
        first.log({"pos": [[1.0, 2.0]]}, [[1.0]])
        self.assertEqual(first.runs[0].frames, [[0.0, 1.0, 2.0, 1.0, None]])

    def test_batched_recorder_rejects_non_bytes_jpeg_atomically(self):
        rec = recorder.BatchedRecorder("jpeg", seeds=[0, 1], state_names=["x"])
        with self.assertRaisesRegex(ValueError, "Expected JPEG bytes"):
            rec.log(
                [[1.0], [2.0]],
                [[0.1], [0.2]],
                dones=[True, True],
                jpegs=[b"ok", "not-bytes"],
            )
        self.assertEqual(rec.runs[0].frames, [])
        self.assertEqual(rec.runs[1].frames, [])
        self.assertEqual(rec.done, (False, False))
        self.assertEqual(rec.outcomes, {0: "Recorded", 1: "Recorded"})
        self.assertIsNone(rec.action_names)

        rec.log([[1.0], [2.0]], [[0.1], [0.2]], jpegs=[bytearray(b"a"), memoryview(b"b")])
        self.assertEqual(rec.runs[0].frames[0][-1], base64.b64encode(b"a").decode())
        self.assertEqual(rec.runs[1].frames[0][-1], base64.b64encode(b"b").decode())

    def test_record_vector_gym_dict_observations_with_state_names(self):
        class DictVectorEnv:
            num_envs = 2

            def __init__(self):
                self.t = 0

            def _obs(self):
                return {
                    "vel": [[0.5 * self.t], [-0.5 * self.t]],
                    "pos": [[1.0 + self.t, 2.0], [3.0 + self.t, 4.0]],
                }

            def reset(self, seed=None):
                self.t = 0
                return self._obs(), {}

            def step(self, actions):
                self.t += 1
                done = [self.t >= 2, self.t >= 3]
                return self._obs(), [1.0, 1.0], done, [False, False], {}

        def predict(obs):
            return [[row[0] * 10.0] for row in obs["pos"]]

        runs = recorder.record_vector_gym(
            DictVectorEnv(),
            predict,
            "dict-obs",
            seeds=[3, 4],
            steps=10,
            state_names=["x (m)", "y (m)", "v (m/s)"],
            action_names=["u"],
        )
        self.assertEqual(runs[3].schema, [["x (m)", "y (m)", "v (m/s)"], ["u"]])
        self.assertEqual(runs[3].outcome, "Terminated")
        self.assertEqual(runs[3].frames, [
            [1.0, 1.0, 2.0, 0.0, 10.0, None],
            [1.0, 2.0, 2.0, 0.5, 20.0, None],
        ])
        self.assertEqual(len(runs[4].frames), 3)
        self.assertEqual(runs[4].frames[-1], [1.0, 5.0, 4.0, -1.0, 50.0, None])

    def test_record_vector_gym_mock_autoreset_modes(self):
        class FakeVectorEnv:
            def __init__(self, horizons, mode="NextStep"):
                self.horizons = list(horizons)
                self.num_envs = len(horizons)
                self.mode = mode
                self.reset_seeds = None
                self.step_calls = 0
                self._t = [0] * self.num_envs
                self._needs_reset = [False] * self.num_envs
                self._obs = []

            def reset(self, seed=None):
                self.reset_seeds = list(seed)
                self._t = [0] * self.num_envs
                self._needs_reset = [False] * self.num_envs
                self._obs = [[float(s), 0.0] for s in self.reset_seeds]
                return [list(row) for row in self._obs], {}

            def step(self, actions):
                self.step_calls += 1
                nxt, rewards, terminated, truncated = [], [], [], []
                for i in range(self.num_envs):
                    if self.mode == "NextStep" and self._needs_reset[i]:
                        self._needs_reset[i] = False
                        self._t[i] = 0
                        self._obs[i] = [float(self.reset_seeds[i]) + 100.0, 0.0]
                        nxt.append(list(self._obs[i]))
                        rewards.append(0.0)
                        terminated.append(False)
                        truncated.append(False)
                        continue
                    self._t[i] += 1
                    done = self._t[i] == self.horizons[i] and i == 0
                    trunc = self._t[i] == self.horizons[i] and i != 0
                    rewards.append(float(actions[i][0]) + self._t[i])
                    terminated.append(done)
                    truncated.append(trunc)
                    if done or trunc:
                        if self.mode == "NextStep":
                            self._needs_reset[i] = True
                            self._obs[i] = [float(self.reset_seeds[i]), float(self._t[i])]
                        else:
                            self._t[i] = 0
                            self._obs[i] = [float(self.reset_seeds[i]) + 100.0, 0.0]
                    else:
                        self._obs[i] = [float(self.reset_seeds[i]), float(self._t[i])]
                    nxt.append(list(self._obs[i]))
                return nxt, rewards, terminated, truncated, {}

        def predict(obs):
            return [[row[1] + 0.5] for row in obs]

        for mode in ("NextStep", "SameStep"):
            env = FakeVectorEnv(horizons=[2, 4], mode=mode)
            runs = recorder.record_vector_gym(env, predict, "vec", seeds=[5, 1], steps=50)
            self.assertEqual(env.reset_seeds, [5, 1])
            self.assertEqual(env.step_calls, 4)
            self.assertEqual(list(runs), [5, 1])
            self.assertEqual(runs[5].outcome, "Terminated")
            self.assertEqual(runs[1].outcome, "Time limit")
            self.assertEqual(runs[5].schema, [["Observation 0", "Observation 1"], ["Action 0"]])
            self.assertEqual(runs[5].frames, [
                [1.5, 5.0, 0.0, 0.5, None],
                [3.5, 5.0, 1.0, 1.5, None],
            ])
            self.assertEqual(len(runs[1].frames), 4)
            self.assertEqual(runs[1].frames[-1], [7.5, 1.0, 3.0, 3.5, None])

        # Seed count mismatch against env.num_envs
        with self.assertRaisesRegex(ValueError, "Expected 2 seeds"):
            recorder.record_vector_gym(FakeVectorEnv([2, 2]), predict, "vec", seeds=[0, 1, 2])

    def test_record_vector_gym_snapshots_actions_before_step(self):
        class AliasingVectorEnv:
            num_envs = 2

            def __init__(self):
                self.obs = []

            def reset(self, seed=None):
                self.obs = [[0.0, 2.0], [1.0, 3.0]]
                return self.obs, {}

            def step(self, actions):
                # Simulate SyncVectorEnv(copy=False) reusing the live buffer.
                for row in actions:
                    row[0] += 1.0
                    row[1] += 1.0
                return self.obs, [0.0, 0.0], [False, False], [False, False], {}

        def predict(obs):
            return obs

        runs = recorder.record_vector_gym(
            AliasingVectorEnv(), predict, "alias", seeds=[0, 1], steps=1
        )
        self.assertEqual(runs[0].frames, [[0.0, 0.0, 2.0, 0.0, 2.0, None]])
        self.assertEqual(runs[1].frames, [[0.0, 1.0, 3.0, 1.0, 3.0, None]])

    def test_pair_runs_seed_ordering_round_trip_and_outcomes(self):
        rec_a = recorder.BatchedRecorder("A", seeds=[10, 2, 7], state_names=["x"], action_names=["u"])
        rec_b = recorder.BatchedRecorder("B", seeds=[7, 10, 2], state_names=["x"], action_names=["u"])

        for t in range(3):
            rec_a.log(
                [[10 + t], [2 + t], [7 + t]],
                [[0.1], [0.2], [0.3]],
                rewards=[1.0, 2.0, 3.0],
                dones=[t == 1, False, False],
                truncated=[False, t == 2, False],
            )
            rec_b.log(
                [[7 + t], [10 + t], [2 + t]],
                [[0.3], [0.1], [0.2]],
                rewards=[4.0, 0.5, 2.5],
                dones=[False, t == 2, False],
                truncated=[t == 1, False, False],
            )

        episodes = recorder.pair_runs(rec_a.runs, rec_b.runs, dt=0.02, task="Reach")
        self.assertEqual([ep["seed"] for ep in episodes], [2, 7, 10])
        self.assertEqual(
            [tuple(r["outcome"] for r in ep["runs"]) for ep in episodes],
            [
                ("Time limit", "Recorded"),
                ("Recorded", "Time limit"),
                ("Terminated", "Terminated"),
            ],
        )
        self.assertEqual(
            [(ep["runs"][0]["score"], ep["runs"][1]["score"]) for ep in episodes],
            [(6.0, 7.5), (9.0, 8.0), (2.0, 1.5)],
        )

        # Round-trip through save_episodes, artifacts.paired, and policydiff.report
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batched.json"
            recorder.save_episodes(path, episodes)
            loaded = artifacts.paired([path])
            self.assertEqual([ep["seed"] for ep in loaded], [2, 7, 10])
            summary = policydiff.report(path)
            self.assertEqual([row["seed"] for row in summary], [2, 7, 10])

        # Also accepts (seed, Run) lists, BatchedRecorder directly, and explicit outcomes forms
        from_pairs = recorder.pair_runs(
            list(rec_a.runs.items()),
            list(rec_b.runs.items()),
            dt=0.02,
            outcomes=(rec_a.outcomes, rec_b.outcomes),
        )
        self.assertEqual([ep["seed"] for ep in from_pairs], [2, 7, 10])

        from_recorders = recorder.pair_runs(
            rec_a,
            rec_b,
            dt=0.02,
            outcomes={2: ("S0", "S1"), 7: ("S2", "S3"), 10: ("S4", "S5")},
        )
        self.assertEqual(
            [tuple(r["outcome"] for r in ep["runs"]) for ep in from_recorders],
            [("S0", "S1"), ("S2", "S3"), ("S4", "S5")],
        )

        fixed_outcomes = recorder.pair_runs(
            rec_a.runs, rec_b.runs, dt=0.02, outcomes=("Pass", "Fail")
        )
        self.assertTrue(
            all(tuple(r["outcome"] for r in ep["runs"]) == ("Pass", "Fail") for ep in fixed_outcomes)
        )

    def test_pair_runs_rejects_mismatched_seeds_duplicates_and_bad_schemas(self):
        a0, a1 = self.make_run("A"), self.make_run("A")
        b0, b1 = self.make_run("B"), self.make_run("B")

        with self.assertRaisesRegex(ValueError, "Mismatched seeds"):
            recorder.pair_runs({0: a0, 1: a1}, {0: b0, 2: b1}, dt=0.02)

        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            recorder.pair_runs([(0, a0), (0, a1)], [(0, b0)], dt=0.02)

        with self.assertRaises(ValueError):
            recorder.pair_runs({}, {}, dt=0.02)

        other_a = recorder.Run("A")
        other_b = recorder.Run("B")
        for v in (1.0, 2.0):
            other_a.log({"Other (m)": v}, {"Force (N)": v})
            other_b.log({"Other (m)": v}, {"Force (N)": v})
        with self.assertRaisesRegex(ValueError, "Signal schema differs"):
            recorder.pair_runs({0: a0, 1: other_a}, {0: b0, 1: other_b}, dt=0.02)

        with self.assertRaises(ValueError):
            recorder.pair_runs({0: a0}, {0: other_b}, dt=0.02)

        with self.assertRaisesRegex(ValueError, "Missing outcomes"):
            recorder.pair_runs({0: a0, 1: a1}, {0: b0, 1: b1}, dt=0.02, outcomes={0: ("A", "B")})

    def test_isaac_batch_sample_full_and_subset_indices(self):
        class FakeArticulation:
            def __init__(self, joint_names, joint_pos):
                self.joint_names = joint_names
                self.data = type("Data", (), {"joint_pos": _FakeTensor(joint_pos)})()

        class FakeIsaacEnv:
            def __init__(self, joint_pos):
                robot = FakeArticulation(["hip", "knee"], joint_pos)
                self.unwrapped = type("Unwrapped", (), {"scene": {"robot": robot}})()

        rec = recorder.BatchedRecorder("IsaacPPO", seeds=[100, 200])
        adapters.isaac_batch_sample(
            rec,
            FakeIsaacEnv([[0.1, 0.2], [0.3, 0.4]]),
            _FakeTensor([[1.0, -1.0], [2.0, -2.0]]),
            rewards=_FakeTensor([0.5, 1.5]),
            dones=_FakeTensor([False, True]),
        )
        adapters.isaac_batch_sample(
            rec,
            FakeIsaacEnv([[0.5, 0.6], [9.9, 9.9]]),
            _FakeTensor([[1.5, -1.5], [9.9, 9.9]]),
            rewards=_FakeTensor([0.75, 99.0]),
            dones=_FakeTensor([False, False]),
            truncated=_FakeTensor([True, False]),
        )
        self.assertEqual(rec.runs[100].schema, [["hip", "knee"], ["Action 0", "Action 1"]])
        self.assertEqual(len(rec.runs[100].frames), 2)
        self.assertEqual(len(rec.runs[200].frames), 1)
        self.assertEqual(rec.outcomes, {100: "Time limit", 200: "Terminated"})

        # Subset of a 4-env Isaac scene via indices
        subset = recorder.BatchedRecorder("IsaacSubset", seeds=[10, 30])
        adapters.isaac_batch_sample(
            subset,
            FakeIsaacEnv([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            _FakeTensor([[0.0], [10.0], [20.0], [30.0]]),
            rewards=_FakeTensor([0.0, 1.0, 2.0, 3.0]),
            dones=_FakeTensor([False, False, False, True]),
            indices=[1, 3],
        )
        self.assertEqual(subset.runs[10].frames, [[1.0, 1.0, 2.0, 10.0, None]])
        self.assertEqual(subset.runs[30].frames, [[3.0, 5.0, 6.0, 30.0, None]])
        self.assertEqual(subset.outcomes, {10: "Recorded", 30: "Terminated"})

    @unittest.skipUnless(
        importlib.util.find_spec("gymnasium") and importlib.util.find_spec("mujoco"),
        "gymnasium and mujoco required",
    )
    def test_record_gym_keeps_the_outcome_and_the_robot(self):
        import gymnasium as gym

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            env = gym.make("InvertedPendulum-v5", max_episode_steps=40)
            try:
                fell = recorder.record_gym(env, lambda obs: [3.0], "Push", seed=0, attach_model=True)
                stood = recorder.record_gym(env, lambda obs: [3 * obs[1] + obs[3]], "Balance", seed=0)
                qpos = env.unwrapped.model.nq
            finally:
                env.close()
            self.assertEqual((fell.outcome, stood.outcome), ("Terminated", "Time limit"))
            self.assertEqual(len(fell.motion["qpos"]), len(fell.frames))
            # Each pose belongs to the observation the policy acted on, not the one after.
            self.assertAlmostEqual(fell.motion["qpos"][0][0], fell.frames[0][1], places=6)
            self.assertEqual(len(fell.motion["qpos"][0]), qpos)
            recorder.save_run(path, fell, dt=0.04)
            saved = json.loads(path.read_text())[0]
            self.assertEqual(saved["runs"][0]["outcome"], "Terminated")
            self.assertTrue(saved["model"]["geoms"])
            recorder.save_run(path, fell, dt=0.04, outcome="Fell")
            self.assertEqual(json.loads(path.read_text())[0]["runs"][0]["outcome"], "Fell")
            pendulum = gym.make("Pendulum-v1")
            with self.assertRaisesRegex(ValueError, "built on MuJoCo"):
                recorder.record_gym(pendulum, lambda obs: [0.0], "Zero", seed=0, attach_model=True)

    @unittest.skipUnless(
        importlib.util.find_spec("gymnasium") and importlib.util.find_spec("numpy"),
        "gymnasium and numpy required",
    )
    def test_record_vector_gym_real_sync_vector_env(self):
        import gymnasium as gym
        import numpy as np

        def make_pendulum(limit):
            return lambda: gym.make("Pendulum-v1", max_episode_steps=limit)

        def zero_policy(obs):
            return np.zeros((len(obs), 1), dtype=np.float32)

        def push_policy(obs):
            return np.full((len(obs), 1), 0.5, dtype=np.float32)

        # Verify exact parity with single-env record_gym under both NextStep and SameStep
        single_a = {}
        for seed, limit in ((11, 4), (4, 7)):
            single_env = gym.make("Pendulum-v1", max_episode_steps=limit)
            try:
                single_a[seed] = recorder.record_gym(
                    single_env,
                    lambda obs: np.zeros((1,), dtype=np.float32),
                    "Zero",
                    seed=seed,
                    steps=20,
                )
            finally:
                single_env.close()

        for mode in ("NextStep", "SameStep"):
            vec_env = gym.vector.SyncVectorEnv(
                [make_pendulum(4), make_pendulum(7)],
                autoreset_mode=mode,
                copy=False,
            )
            try:
                runs_a = recorder.record_vector_gym(
                    vec_env, zero_policy, "Zero", seeds=[11, 4], steps=20
                )
                runs_b = recorder.record_vector_gym(
                    vec_env, push_policy, "Push", seeds=[11, 4], steps=20
                )
            finally:
                vec_env.close()

            self.assertEqual([len(runs_a[11].frames), len(runs_a[4].frames)], [4, 7])
            self.assertEqual(runs_a[11].outcome, "Time limit")
            self.assertEqual(runs_a[4].outcome, "Time limit")
            self.assertEqual(runs_a[11].schema, single_a[11].schema)
            self.assertEqual(runs_a[11].frames, single_a[11].frames)
            self.assertEqual(runs_a[4].frames, single_a[4].frames)

            episodes = recorder.pair_runs(runs_a, runs_b, dt=0.05, task="Pendulum")
            self.assertEqual([ep["seed"] for ep in episodes], [4, 11])
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"pendulum_{mode}.json"
                recorder.save_episodes(path, episodes)
                summary = policydiff.report(path)
                self.assertEqual([row["seed"] for row in summary], [4, 11])

        # Verify discrete actions + early termination on CartPole-v1
        cart_env = gym.vector.SyncVectorEnv(
            [
                lambda: gym.make("CartPole-v1", max_episode_steps=50),
                lambda: gym.make("CartPole-v1", max_episode_steps=3),
            ]
        )
        try:
            cart_runs = recorder.record_vector_gym(
                cart_env,
                lambda obs: np.ones(len(obs), dtype=np.int64),
                "AlwaysRight",
                seeds=[0, 1],
                steps=50,
            )
        finally:
            cart_env.close()
        self.assertEqual(cart_runs[0].outcome, "Terminated")
        self.assertEqual(cart_runs[1].outcome, "Time limit")
        self.assertEqual(len(cart_runs[1].frames), 3)
        self.assertGreater(len(cart_runs[0].frames), 3)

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
                    validate(data)

    def test_cli_read_enforces_full_validation_and_accepts_single_episode_dict(self):
        a = recorder.Run("a")
        b = recorder.Run("b")
        for i in range(2):
            a.log({"q": i}, {"u": i}, i)
            b.log({"q": i + 1}, {"u": i + 1}, i)
        base = recorder.episode(a, b, dt=0.02, seed=0, task="Read")
        expected = {
            "paired_bad_seed_bool.json": "invalid_seed",
            "paired_bool_frame.json": "non_finite_value",
            "paired_string_frames.json": "invalid_frames",
            "paired_string_frame_value.json": "non_finite_value",
            "paired_duplicate_task_seed.json": "duplicate_episode_key",
        }
        for name, code in expected.items():
            with self.subTest(fixture=name):
                with self.assertRaisesRegex(ValueError, code):
                    read(FIXTURES / "invalid" / name)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for value in (float("nan"), float("inf")):
                bad = json.loads(json.dumps(base))
                bad["runs"][1]["frames"][1][2] = value
                path = root / "nonfinite.json"
                path.write_text(json.dumps([bad]), encoding="utf8")
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "non_finite_value"):
                        read(path)

            duplicate = json.loads(json.dumps([base, base]))
            path = root / "duplicate.json"
            path.write_text(json.dumps(duplicate), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "duplicate_episode_key"):
                read(path)

            single = root / "single.json"
            single.write_text(json.dumps(base), encoding="utf8")
            loaded = read(single)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["task"], "Read")

            unpaired = root / "single_run.json"
            unpaired.write_text(
                json.dumps([dict(base, runs=base["runs"][:1])]), encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "Expected paired runs"):
                read(unpaired)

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
                try:
                    self.validator.validate(data)
                except self.jsonschema.ValidationError:
                    continue
                # Semantic-only errors such as duplicate (task, seed) keys cannot be
                # expressed in JSON Schema, but still must fail validation.
                with self.assertRaises(ValueError):
                    validate(data)

    def test_bundled_examples_match_schema(self):
        hopper = json.loads((ROOT / "policydiff" / "episodes.json").read_text(encoding="utf8"))
        self.validator.validate(hopper)
        arm = json.loads(
            gzip.decompress((ROOT / "policydiff" / "arm.json.gz").read_bytes()).decode("utf8")
        )
        self.validator.validate(arm)

    def test_valid_streaming_fixtures_match_schema(self):
        valid_files = sorted((FIXTURES / "valid").glob("*.pdrec.jsonl"))
        self.assertTrue(valid_files, "Expected valid streaming format fixtures")
        for path in valid_files:
            with self.subTest(fixture=path.name):
                data = recorder.read_jsonl(path)
                self.validator.validate(data)


class StreamingJsonlTests(unittest.TestCase):
    def _run_cli(self, *args):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["policydiff", *map(str, args)]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                status = policydiff.cli.main()
            except SystemExit as exc:
                status = exc.code
        return status, stdout.getvalue(), stderr.getvalue()

    def test_public_streaming_exports(self):
        for symbol in ("StreamingRun", "read_jsonl", "convert_jsonl"):
            self.assertIs(getattr(policydiff, symbol), getattr(recorder, symbol))

    def test_streaming_has_rewards_false_loads_as_unscored(self):
        from policydiff.artifacts import episode_has_rewards, read_json, validate

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, flag in (("a", False), ("b", None)):
                run = policydiff.Run(name, "Hardware", has_rewards=flag is not False)
                with run.open_stream(root / f"{name}.pdrec.jsonl", dt=0.1, has_rewards=flag) as s:
                    for i in range(3):
                        s.log({"q": float(i)}, {"u": 0.0})
            a = read_json(root / "a.pdrec.jsonl")
            b = read_json(root / "b.pdrec.jsonl")
            validate(a)
            self.assertIs(a[0]["runs"][0]["has_rewards"], False)
            self.assertNotIn("has_rewards", b[0]["runs"][0])
            # A Run marked unscored writes has_rewards false without an explicit flag.
            run = policydiff.Run("c", has_rewards=False)
            with run.open_stream(root / "c.pdrec.jsonl", dt=0.1) as s:
                s.log({"q": 0.0}, {"u": 0.0})
                s.log({"q": 1.0}, {"u": 0.0})
            self.assertFalse(episode_has_rewards(read_json(root / "c.pdrec.jsonl")[0]))
            self._run_cli("convert", root / "a.pdrec.jsonl", root / "b.pdrec.jsonl", root / "pair.json")
            status, _, err = self._run_cli("check", root / "pair.json")
            self.assertEqual(status, 2)
            self.assertIn("missing rewards", err.lower())

    def test_omitted_rewards_are_unscored(self):
        def build(rewards, **kwargs):
            run = policydiff.Run("R", **kwargs)
            for i, reward in enumerate(rewards):
                run.log({"q": float(i)}, {"u": 0.0}, *([] if reward is None else [reward]))
            return run

        self.assertIs(build([None, None]).data("x")["has_rewards"], False)
        # Sparse and measured-zero rewards are still rewards, and an explicit flag wins.
        for run in (
            build([None, 1.0]), build([0, 0]), build([None, None], has_rewards=True)
        ):
            self.assertNotIn("has_rewards", run.data("x"))
        # Copies made by resampling keep the flag.
        copied = policydiff.resample(build([None, None, None]), [0.0, 0.1, 0.2], dt=0.05)
        self.assertIs(copied.has_rewards, False)

        batched = policydiff.BatchedRecorder("B", [0, 1])
        for _ in range(2):
            batched.log([[0.0], [0.0]], [[0.0], [0.0]])
        self.assertIs(batched.runs[1].has_rewards, False)

    def test_streaming_infers_missing_rewards(self):
        with tempfile.TemporaryDirectory() as tmp:
            for label, rewards, summary, scored in (
                ("none", [None, None], True, False),
                ("crash", [None, None], False, False),
                ("late", [None, 2.0], True, True),
                ("all", [0.0, 0.0], True, True),
            ):
                path = Path(tmp) / f"{label}.pdrec.jsonl"
                stream = policydiff.StreamingRun(path, "S", dt=0.1)
                for reward in rewards:
                    stream.log({"q": 0.0}, {"u": 0.0}, reward)
                stream.close(write_summary=summary)
                with self.subTest(label):
                    run = policydiff.read_jsonl(path)[0]["runs"][0]
                    self.assertIs(run.get("has_rewards", True), scored)

    def test_streaming_write_incremental_read_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for ext in (".pdrec.jsonl", ".pdrec.jsonl.gz", ".jsonl", ".jsonl.gz"):
                path = root / f"log{ext}"
                with self.subTest(ext=ext):
                    with recorder.StreamingRun(
                        path,
                        "HardwarePolicy",
                        dt=0.02,
                        seed=7,
                        task="Reach",
                        source="Hardware",
                        outcome="Recorded",
                        has_rewards=False,
                        metadata={"robot": "so101"},
                    ) as stream:
                        self.assertFalse(stream.closed)
                        stream.log({"q": 0.0}, {"u": 0.1}, reward=0.5, jpeg=b"abc", timestamp=0.0)
                        stream.log({"q": 0.2}, {"u": 0.3}, reward=1.25, timestamp=0.02)
                        # Readable incrementally BEFORE close() / summary line is written.
                        live = artifacts.read_json(path)
                        self.assertEqual(len(live), 1)
                        validate(live)
                        ep = live[0]
                        self.assertEqual(ep["format"], 1)
                        self.assertEqual(ep["task"], "Reach")
                        self.assertEqual(ep["seed"], 7)
                        self.assertEqual(ep["dt"], 0.02)
                        self.assertEqual(ep["runs"][0]["score"], 1.75)
                        self.assertEqual(ep["runs"][0]["outcome"], "Recorded")
                        self.assertEqual(ep["runs"][0]["timestamps"], [0.0, 0.02])
                        self.assertEqual(
                            ep["runs"][0]["frames"][0][-1],
                            base64.b64encode(b"abc").decode("ascii"),
                        )
                        stream.log({"q": 0.4}, {"u": 0.5}, reward=0.25, timestamp=0.04)
                        stream.outcome = "Time limit"

                    self.assertTrue(stream.closed)
                    self.assertEqual(stream.frame_count, 3)
                    final = artifacts.read_json(path)
                    validate(final)
                    self.assertEqual(len(final[0]["runs"][0]["frames"]), 3)
                    self.assertEqual(final[0]["runs"][0]["score"], 2.0)
                    self.assertEqual(final[0]["runs"][0]["outcome"], "Time limit")
                    # Extra header metadata does not leak onto normalized episode dicts.
                    self.assertNotIn("has_rewards", final[0])
                    self.assertNotIn("robot", final[0])

    def test_run_open_stream_and_prefilled_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path_a = root / "a.pdrec.jsonl"
            run_a = recorder.Run("A", source="Sim")
            with run_a.open_stream(path_a, dt=0.05, seed=3, task="Lift") as stream:
                stream.log({"z": 0.0}, {"fz": 1.0}, reward=0.0)
                stream.log({"z": 0.1}, {"fz": 2.0}, reward=1.0)
            loaded_a = recorder.read_jsonl(path_a)
            self.assertEqual(loaded_a[0]["runs"][0]["name"], "A")
            self.assertEqual(loaded_a[0]["runs"][0]["source"], "Sim")
            self.assertEqual(loaded_a[0]["runs"][0]["score"], 1.0)

            path_b = root / "b.pdrec.jsonl"
            run_b = recorder.Run("B", source="Real")
            run_b.log({"z": 0.0}, {"fz": 1.1}, reward=0.2)
            with run_b.open_stream(path_b, dt=0.05, seed=3, task="Lift") as stream:
                stream.log({"z": 0.12}, {"fz": 2.1}, reward=0.8)
            loaded_b = recorder.read_jsonl(path_b)
            self.assertEqual(len(loaded_b[0]["runs"][0]["frames"]), 2)
            self.assertAlmostEqual(loaded_b[0]["runs"][0]["score"], 1.0)

    def test_streaming_validation_and_exception_exit_omits_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "streaming JSONL path"):
                recorder.StreamingRun(root / "bad.json", "A", dt=0.02)
            with self.assertRaises(ValueError):
                recorder.StreamingRun(root / "bad.pdrec.jsonl", "A", dt=0)
            with self.assertRaisesRegex(ValueError, "reserved header keys"):
                recorder.StreamingRun(
                    root / "bad.pdrec.jsonl", "A", dt=0.02, metadata={"dt": 0.1}
                )
            self.assertFalse((root / "bad.pdrec.jsonl").exists())

            crash_path = root / "crash.pdrec.jsonl"
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with recorder.StreamingRun(
                    crash_path, "Crash", dt=0.02, seed=0, task="T"
                ) as stream:
                    stream.log({"x": 0.0}, {"u": 1.0}, reward=0.5)
                    with self.assertRaisesRegex(ValueError, "finite number"):
                        stream.log({"x": float("nan")}, {"u": 1.0})
                    with self.assertRaisesRegex(ValueError, "Signal order changed"):
                        stream.log({"y": 0.0}, {"u": 1.0})
                    with self.assertRaisesRegex(ValueError, "Expected JPEG bytes"):
                        stream.log({"x": 0.1}, {"u": 1.1}, jpeg="not-bytes")
                    stream.log({"x": 0.2}, {"u": 1.2}, reward=1.5)
                    raise RuntimeError("boom")
            lines = crash_path.read_text(encoding="utf8").splitlines()
            self.assertEqual(len(lines), 3)  # header + 2 frames, no summary
            loaded = recorder.read_jsonl(crash_path)
            self.assertEqual(loaded[0]["runs"][0]["score"], 2.0)

    def test_truncation_recovery_and_corrupt_line_rejection(self):
        header = json.dumps(
            {
                "type": "header",
                "format": 1,
                "task": "Reach",
                "seed": 1,
                "dt": 0.02,
                "signals": [["x"], ["u"]],
                "run": {"name": "A", "source": "Hardware", "outcome": "Recorded"},
            }
        )
        f0 = json.dumps({"type": "frame", "frame": [0.5, 0.0, 1.0, None]})
        f1 = json.dumps({"type": "frame", "frame": [1.5, 0.1, 0.9, None]})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Valid recovery with truncated final frame line (and computed score).
            trunc = root / "trunc.pdrec.jsonl"
            trunc.write_text(f"{header}\n{f0}\n{f1}\n{{\"type\":\"frame\",\"fra", encoding="utf8")
            loaded = recorder.read_jsonl(trunc)
            validate(loaded)
            self.assertEqual(len(loaded[0]["runs"][0]["frames"]), 2)
            self.assertEqual(loaded[0]["runs"][0]["score"], 2.0)

            # Valid recovery with truncated final UTF-8 byte sequence.
            trunc_utf8 = root / "trunc_utf8.pdrec.jsonl"
            trunc_utf8.write_bytes(f"{header}\n{f0}\n{f1}\n".encode("utf8") + b'{"type":"fr\xc3')
            self.assertEqual(len(recorder.read_jsonl(trunc_utf8)[0]["runs"][0]["frames"]), 2)

            # Valid recovery with truncated summary line.
            trunc_sum = root / "trunc_summary.pdrec.jsonl"
            trunc_sum.write_text(f"{header}\n{f0}\n{f1}\n{{\"type\":\"summary\",\"out", encoding="utf8")
            self.assertEqual(recorder.read_jsonl(trunc_sum)[0]["runs"][0]["score"], 2.0)

            # Fewer than 2 valid frames before truncation fails.
            too_short = root / "short.pdrec.jsonl"
            too_short.write_text(f"{header}\n{f0}\n{{\"type\":\"frame\",\"fra", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "fewer than 2 valid frames"):
                recorder.read_jsonl(too_short)

            # Truncated gzip recovery (missing trailer / mid-block tail cut).
            buf = io.BytesIO()
            with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
                for i in range(4):
                    line = json.dumps({"type": "frame", "frame": [float(i), 0.1 * i, 1.0, None]})
                    payload = f"{header}\n{line}\n" if i == 0 else f"{line}\n"
                    gz.write(payload.encode("utf8"))
                    gz.flush(zlib.Z_SYNC_FLUSH)
            gz_full = buf.getvalue()
            gz_trunc = root / "trunc.pdrec.jsonl.gz"
            gz_trunc.write_bytes(gz_full[:-12])
            recovered = recorder.read_jsonl(gz_trunc)
            validate(recovered)
            self.assertGreaterEqual(len(recovered[0]["runs"][0]["frames"]), 2)

            # Corrupt gzip header fails loudly.
            gz_bad = root / "bad.pdrec.jsonl.gz"
            gz_bad.write_bytes(b"not a gzip stream at all")
            with self.assertRaisesRegex(ValueError, "corrupt gzip"):
                recorder.read_jsonl(gz_bad)

            # Corrupt middle line rejected.
            bad_mid = root / "bad_mid.pdrec.jsonl"
            bad_mid.write_text(f"{header}\n{f0}\nnot-json\n{f1}\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                recorder.read_jsonl(bad_mid)

            # Non-finite constant on final line is never dropped as truncation.
            nan_last = root / "nan_last.pdrec.jsonl"
            nan_last.write_text(
                f"{header}\n{f0}\n{f1}\n"
                '{"type":"frame","frame":[Infinity,0.2,0.8,null]}\n',
                encoding="utf8",
            )
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                recorder.read_jsonl(nan_last)

            # Summary overrides score and outcome.
            override = root / "override.pdrec.jsonl"
            summary = json.dumps({"type": "summary", "outcome": "Success", "score": 99.5, "frames": 2})
            override.write_text(f"{header}\n{f0}\n{f1}\n{summary}\n", encoding="utf8")
            ov_ep = recorder.read_jsonl(override)[0]
            self.assertEqual(ov_ep["runs"][0]["outcome"], "Success")
            self.assertEqual(ov_ep["runs"][0]["score"], 99.5)

    def test_streaming_conformance_fixtures(self):
        valid_files = sorted((FIXTURES / "valid").glob("*.pdrec.jsonl"))
        self.assertTrue(valid_files)
        for path in valid_files:
            with self.subTest(fixture=path.name):
                eps = recorder.read_jsonl(path)
                validate(eps)
                self.assertEqual(eps[0]["runs"][0]["outcome"], "Time limit")
                self.assertEqual(eps[0]["runs"][0]["score"], 1.5)

        invalid_files = sorted((FIXTURES / "invalid").glob("*.pdrec.jsonl"))
        self.assertTrue(invalid_files)
        for path in invalid_files:
            with self.subTest(fixture=path.name):
                with self.assertRaises(ValueError):
                    recorder.read_jsonl(path)

    def test_artifacts_discover_cli_convert_and_diff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dir_a = root / "run_a"
            dir_a.mkdir()
            path_a = dir_a / "episode.pdrec.jsonl"
            path_b = root / "episode_b.pdrec.jsonl.gz"

            with recorder.StreamingRun(
                path_a, "Baseline", dt=0.02, seed=42, task="Arm", source="Sim"
            ) as s:
                s.log({"j0": 0.0}, {"u0": 0.1}, reward=1.0)
                s.log({"j0": 0.1}, {"u0": 0.2}, reward=1.5)
            with recorder.StreamingRun(
                path_b, "Candidate", dt=0.02, seed=42, task="Arm", source="Hardware"
            ) as s:
                s.log({"j0": 0.0}, {"u0": 0.15}, reward=1.0)
                s.log({"j0": 0.12}, {"u0": 0.25}, reward=2.0)

            self.assertEqual(artifacts.discover(dir_a, {"trace"}), {"trace": path_a})
            self.assertEqual(artifacts.discover(path_b, {"trace"}), {"trace": path_b})
            single = artifacts.traces(path_a, 1)
            self.assertIn(("Arm", 42), single)
            pair = artifacts.paired([path_a, path_b])
            self.assertEqual(len(pair[0]["runs"]), 2)

            # CLI convert single -> .json.gz
            out_single = root / "single.json.gz"
            code, out, err = self._run_cli("convert", path_a, out_single)
            self.assertEqual(code, 0, err)
            self.assertIn("1 episode(s)", out)
            single_loaded = artifacts.read_json(out_single)
            validate(single_loaded)
            self.assertEqual(len(single_loaded[0]["runs"]), 1)

            # CLI convert paired -> .json.gz
            out_pair = root / "pair.json.gz"
            code, out, err = self._run_cli("convert", path_a, path_b, out_pair)
            self.assertEqual(code, 0, err)
            self.assertIn("paired episode(s)", out)
            pair_loaded = read(out_pair)
            self.assertEqual(len(pair_loaded[0]["runs"]), 2)

            # CLI diff reads raw .pdrec.jsonl[.gz] and converted .json.gz identically
            code_raw, out_raw, err_raw = self._run_cli("diff", path_a, path_b, "--json")
            self.assertEqual(code_raw, 0, err_raw)
            code_conv, out_conv, err_conv = self._run_cli("diff", out_pair, "--json")
            self.assertEqual(code_conv, 0, err_conv)
            self.assertEqual(json.loads(out_raw), json.loads(out_conv))

            # CLI check and doctor work on streaming/converted recordings
            code_chk, _, err_chk = self._run_cli("check", out_pair)
            self.assertEqual(code_chk, 0, err_chk)
            code_doc, _, err_doc = self._run_cli("doctor", path_a, path_b)
            self.assertEqual(code_doc, 0, err_doc)

            # Invalid convert output extension fails cleanly
            code_bad, _, err_bad = self._run_cli("convert", path_a, root / "out.txt")
            self.assertNotEqual(code_bad, 0)
            self.assertIn(".json or .json.gz", err_bad)


class RunnerTests(unittest.TestCase):
    class MockEnv:
        """Lightweight Gymnasium-like env that mutates its obs buffer in place."""

        def __init__(self, dt=0.05, terminate_at=None):
            self.dt = dt
            self.terminate_at = terminate_at
            self.obs = [0.0, 0.0]
            self.step_count = 0
            self.seeds = []

        def reset(self, seed=None):
            self.seeds.append(seed)
            self.step_count = 0
            self.obs = [float(seed or 0), 0.0]
            return self.obs, {}

        def step(self, action):
            self.step_count += 1
            # Mutate in place to verify runners snapshot observations before stepping.
            self.obs[0] += float(action[0])
            self.obs[1] = float(self.step_count)
            done = self.terminate_at is not None and self.step_count >= self.terminate_at
            return self.obs, -abs(self.obs[0]), done, False, {}

    class StatefulSeededRunner:
        def __init__(self, bias=0.0, name=None):
            self.bias = bias
            self.name = name
            self.resets = []
            self.counter = 0

        def reset(self, seed=None):
            self.resets.append(seed)
            self.counter = 0

        def predict(self, obs):
            self.counter += 1
            return [float(obs[0]) * 0.5 + self.bias + self.counter]

    class ZeroArgResetRunner:
        def __init__(self):
            self.resets = 0
            self.counter = 0

        def reset(self):
            self.resets += 1
            self.counter = 0

        def predict(self, obs):
            self.counter += 1
            return [float(obs[0]) + self.counter]

    def test_protocol_reexports_and_as_runner(self):
        for symbol in (
            "PolicyRunner",
            "CallableRunner",
            "SB3Runner",
            "HopperActorRunner",
            "as_runner",
            "same_input_actions",
            "evaluate_runners",
        ):
            self.assertTrue(hasattr(policydiff, symbol))
            self.assertTrue(hasattr(adapters, symbol))

        seeded = self.StatefulSeededRunner()
        zero_arg = self.ZeroArgResetRunner()
        self.assertIsInstance(seeded, PolicyRunner)
        self.assertIsInstance(zero_arg, PolicyRunner)
        self.assertIs(as_runner(seeded), seeded)

        calls = []
        fn = lambda obs: [obs[0] + 1.0]
        self.assertNotIsInstance(fn, PolicyRunner)
        wrapped = as_runner(fn, reset_fn=lambda seed=None: calls.append(seed), name="Fn")
        self.assertIsInstance(wrapped, CallableRunner)
        self.assertIsInstance(wrapped, PolicyRunner)
        wrapped.reset(seed=9)
        self.assertEqual(calls, [9])
        self.assertEqual(wrapped([2.0]), [3.0])

        with self.assertRaises(TypeError):
            as_runner(123)
        with self.assertRaises(ValueError):
            as_runner(seeded, reset_fn=lambda: None)

    def test_record_gym_accepts_stateful_policy_runners(self):
        env = self.MockEnv()
        runner = self.StatefulSeededRunner(bias=0.25)
        run1 = recorder.record_gym(env, runner, "seeded", seed=4, steps=3)
        run2 = recorder.record_gym(env, runner, "seeded", seed=4, steps=3)
        self.assertEqual(runner.resets, [4, 4])
        # Identical seed + reset must reproduce identical trajectories.
        self.assertEqual(run1.frames, run2.frames)
        self.assertEqual(len(run1.frames), 3)

        zero_runner = self.ZeroArgResetRunner()
        run3 = recorder.record_gym(env, zero_runner, "zero-arg", seed=2, steps=2)
        self.assertEqual(zero_runner.resets, 1)
        self.assertEqual(run3.frames[0][3], 3.0)  # obs[0]=2.0, counter=1

    def test_same_input_actions_resets_runner_and_supports_run(self):
        runner = self.StatefulSeededRunner(bias=1.0)
        observations = [[1.0, 0.0], [2.0, 1.0], [4.0, 2.0]]
        acts1 = same_input_actions(runner, observations, seed=11)
        acts2 = same_input_actions(runner, observations, seed=11)
        self.assertEqual(runner.resets, [11, 11])
        self.assertEqual(acts1, [[2.5], [4.0], [6.0]])
        self.assertEqual(acts1, acts2)

        # Works with a plain callable and with a recorded Run object.
        env = self.MockEnv()
        recorded = recorder.record_gym(env, lambda obs: [obs[0]], "plain", seed=3, steps=3)
        self.assertEqual(
            same_input_actions(lambda obs: [obs[0] * 2.0], recorded),
            [[6.0], [12.0], [24.0]],
        )

    def test_evaluate_runners_paired_seeds_and_same_input(self):
        env = self.MockEnv(dt=0.04, terminate_at=3)
        runner_a = self.StatefulSeededRunner(bias=0.0, name="Baseline")
        runner_b = self.StatefulSeededRunner(bias=2.0, name="Candidate")

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "eval.json"
            episodes = evaluate_runners(
                env,
                runner_a,
                runner_b,
                seeds=[5, 8],
                steps=5,
                task="MockTask",
                same_input=True,
                output=out,
            )
            self.assertEqual(len(episodes), 2)
            # runner_a resets once per seed; runner_b resets for its rollout + same-input pass.
            self.assertEqual(runner_a.resets, [5, 8])
            self.assertEqual(runner_b.resets, [5, 5, 8, 8])

            ep0 = episodes[0]
            self.assertEqual(ep0["task"], "MockTask")
            self.assertEqual(ep0["seed"], 5)
            self.assertEqual(ep0["dt"], 0.04)
            self.assertEqual([r["name"] for r in ep0["runs"]], ["Baseline", "Candidate"])
            self.assertEqual([r["outcome"] for r in ep0["runs"]], ["Terminated", "Terminated"])
            self.assertEqual(len(ep0["same_input"]), len(ep0["runs"][0]["frames"]))
            # On A's observations, runner_b differs from runner_a by exactly bias=2.0 at every step.
            for frame_a, alt in zip(ep0["runs"][0]["frames"], ep0["same_input"]):
                self.assertAlmostEqual(alt[0] - frame_a[3], 2.0)

            # Saved file passes artifacts validation and diff.signal_stats(..., same_input=True).
            loaded = artifacts.traces(out, 2)
            loaded_ep = loaded[("MockTask", 5)]
            si_stats = diff.signal_stats(loaded_ep, observations=False, same_input=True)
            self.assertEqual(len(si_stats), 1)
            self.assertEqual(si_stats[0]["signal"], "Action 0")
            self.assertAlmostEqual(si_stats[0]["mae"], 2.0)
            self.assertAlmostEqual(si_stats[0]["peak"], 2.0)

        # Without same_input, runner_b resets only once per seed and key is omitted.
        runner_a2 = self.StatefulSeededRunner(bias=0.0)
        runner_b2 = self.StatefulSeededRunner(bias=1.0)
        eps_no_si = evaluate_runners(
            self.MockEnv(), runner_a2, runner_b2, seeds=[1], names=("A", "B"), steps=2
        )
        self.assertEqual(runner_b2.resets, [1])
        self.assertNotIn("same_input", eps_no_si[0])
        self.assertEqual(eps_no_si[0]["runs"][0]["outcome"], "Time limit")
        with self.assertRaises(ValueError):
            diff.signal_stats(eps_no_si[0], observations=False, same_input=True)

        # Validation checks.
        with self.assertRaises(ValueError):
            evaluate_runners(self.MockEnv(), runner_a2, runner_b2, seeds=[])
        with self.assertRaises(ValueError):
            evaluate_runners(self.MockEnv(), runner_a2, runner_b2, seeds=[1, 1])
        with self.assertRaises(ValueError):
            evaluate_runners(self.MockEnv(), runner_a2, runner_b2, seeds=[1], names=("only-one",))

    def test_sb3_runner_mock_model_and_missing_extra(self):
        class FakeSB3Model:
            def __init__(self):
                self.calls = []

            def predict(self, obs, deterministic=False):
                self.calls.append((list(obs), deterministic))
                return [obs[0] * 2.0], ("state",)

        model = FakeSB3Model()
        runner = SB3Runner(model, name="FakePPO")
        self.assertIsInstance(runner, PolicyRunner)
        runner.reset(seed=0)
        self.assertEqual(runner.predict([1.5]), [3.0])
        self.assertEqual(runner([2.0]), [4.0])
        self.assertEqual(model.calls, [([1.5], True), ([2.0], True)])

        with self.assertRaises(ValueError):
            SB3Runner("checkpoint.zip")
        with self.assertRaises(ValueError):
            SB3Runner("checkpoint.zip", "a2c")
        with self.assertRaises(TypeError):
            SB3Runner(object())
        with patch.dict(sys.modules, {"stable_baselines3": None}):
            with self.assertRaisesRegex(ImportError, r"policydiff\[sb3\]"):
                SB3Runner("checkpoint.zip", "ppo")

    def test_hopper_actor_runner_and_validation(self):
        actor = HopperActorRunner("sac", predict_fn=lambda obs: [obs[0] + 0.5])
        self.assertIsInstance(actor, PolicyRunner)
        actor.reset(seed=42)
        self.assertEqual(actor.predict([1.0]), [1.5])
        self.assertEqual(actor([2.0]), [2.5])

        with self.assertRaises(ValueError):
            HopperActorRunner("unknown")
        with patch.dict(sys.modules, {"policydiff.evaluate": None}):
            with self.assertRaisesRegex(ImportError, r"policydiff\[sim\]"):
                HopperActorRunner("sac")


if __name__ == "__main__":
    unittest.main()
