"""Framework-independent, fixed-rate episode recorder for PolicyDiff."""

import base64
import json
from pathlib import Path
from .geometry import model_fields


class Run:
    def __init__(self, name, source="Simulation"):
        self.name, self.source = name, source
        self.frames = []
        self.schema = None

    def log(self, state, action, reward=0, jpeg=None):
        """Use {signal_name: scalar} mappings, including units in each label."""
        if not state or not action:
            raise ValueError("Include state and action signals")
        schema = [list(state), list(action)]
        if self.schema and self.schema != schema:
            raise ValueError("Signal order changed during the episode")
        self.schema = schema
        image = base64.b64encode(jpeg).decode() if jpeg else None
        self.frames.append(
            [
                float(reward),
                *map(float, state.values()),
                *map(float, action.values()),
                image,
            ]
        )

    def data(self, outcome):
        return dict(
            name=self.name,
            source=self.source,
            outcome=outcome,
            score=sum(f[0] for f in self.frames),
            frames=self.frames,
            **({"motion": self.motion} if hasattr(self, "motion") else {}),
            **({"skeleton": self.skeleton} if hasattr(self, "skeleton") else {}),
        )


def save(path, a, b, *, dt, seed=0, task="Robot", outcomes=("Recorded", "Recorded")):
    if a.schema != b.schema or min(len(a.frames), len(b.frames)) < 2 or dt <= 0:
        raise ValueError(
            "Supply at least two samples per run with matching schemas and a positive dt"
        )
    episode = dict(
        task=task,
        signals=a.schema,
        seed=seed,
        dt=dt,
        runs=[a.data(outcomes[0]), b.data(outcomes[1])],
        **model_fields(a, b),
    )
    Path(path).write_text(json.dumps([episode], allow_nan=False))


def record_gym(env, predict, name, seed, steps=1000):
    """Gymnasium with flat Box observations and actions, deterministic predict(obs)."""
    run = Run(name)
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        action = predict(obs)
        nxt, reward, done, truncated, _ = env.step(action)
        run.log(
            {f"Observation {i}": x for i, x in enumerate(obs)},
            {f"Action {i}": x for i, x in enumerate(action)},
            reward,
        )
        if done or truncated:
            break
        obs = nxt
    return run


def save_run(path, run, *, dt, seed=0, task="Robot", outcome="Recorded"):
    """Write one side of a future two-file diff."""
    if len(run.frames) < 2 or not 0.00001 <= dt <= 60:
        raise ValueError("Expected at least two frames and a valid timestep")
    episode = dict(
        task=task,
        signals=run.schema,
        seed=seed,
        dt=dt,
        runs=[run.data(outcome)],
        **model_fields(run),
    )
    Path(path).write_text(json.dumps([episode], allow_nan=False), encoding="utf8")
