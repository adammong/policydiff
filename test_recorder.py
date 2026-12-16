"""Tests for the framework-independent episode recorder."""
import base64
import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import policydiff
from policydiff import adapters, artifacts, recorder
from policydiff.artifacts import validate
from policydiff.cli import read

ROOT = Path(__file__).resolve().parent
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
