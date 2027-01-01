"""Common policy runner protocol and generic evaluation helpers for PolicyDiff."""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

from .recorder import Run, _validate_names, episode, save_episodes

__all__ = [
    "PolicyRunner",
    "CallableRunner",
    "SB3Runner",
    "HopperActorRunner",
    "as_runner",
    "same_input_actions",
    "evaluate_runners",
]

_SB3_ALGOS = ("ppo", "sac", "td3")
_HOPPER_ACTORS = ("sac", "td3")


@runtime_checkable
class PolicyRunner(Protocol):
    """Minimal policy inference protocol shared across model formats."""

    def reset(self, seed: int | None = None) -> None:
        """Reset any internal policy state at the start of an episode."""
        ...

    def predict(self, obs: Any) -> Any:
        """Return an action for a single observation."""
        ...


def _call_reset(reset_fn: Callable[..., Any], seed: int | None = None) -> None:
    """Invoke a runner's reset hook, passing seed when accepted."""
    try:
        sig = inspect.signature(reset_fn)
    except (TypeError, ValueError):
        reset_fn()
        return
    params = list(sig.parameters.values())
    seed_param = sig.parameters.get("seed")
    if seed_param is not None:
        if seed_param.kind == inspect.Parameter.POSITIONAL_ONLY:
            reset_fn(seed)
        else:
            reset_fn(seed=seed)
    elif any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        reset_fn(seed=seed)
    elif any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    ):
        reset_fn(seed)
    else:
        reset_fn()


def _to_float_list(values: Any) -> list[float]:
    """Convert a scalar or 1D observation/action sequence into a list of floats."""
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return [float(values)]
    if hasattr(values, "ndim") and values.ndim == 0:
        return [float(values)]
    if hasattr(values, "tolist"):
        values = values.tolist()
        if isinstance(values, (int, float)) and not isinstance(values, bool):
            return [float(values)]
    return [float(x) for x in values]


def _snapshot_obs(obs: Any) -> Any:
    """Shallow-copy mutable observations so later env steps cannot overwrite them."""
    if isinstance(obs, dict):
        return {k: _snapshot_obs(v) for k, v in obs.items()}
    if hasattr(obs, "copy"):
        return obs.copy()
    if isinstance(obs, list):
        return list(obs)
    return obs


def _infer_dt(env: Any) -> float:
    unwrapped = getattr(env, "unwrapped", env)
    for obj in (env, unwrapped):
        dt = getattr(obj, "dt", None)
        if isinstance(dt, (int, float)) and not isinstance(dt, bool):
            dt_f = float(dt)
            if 0.00001 <= dt_f <= 60:
                return dt_f
    metadata = getattr(env, "metadata", None)
    if isinstance(metadata, dict):
        fps = metadata.get("render_fps")
        if isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0:
            dt_f = 1.0 / float(fps)
            if 0.00001 <= dt_f <= 60:
                return dt_f
    return 0.02


def _infer_task(env: Any) -> str:
    spec = getattr(env, "spec", None)
    spec_id = getattr(spec, "id", None)
    if isinstance(spec_id, str) and spec_id:
        return spec_id
    return "Robot"


class CallableRunner:
    """Wrap any predict(obs) callable and optional reset hook as a PolicyRunner."""

    def __init__(
        self,
        predict_fn: Callable[[Any], Any],
        reset_fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
    ) -> None:
        if not callable(predict_fn):
            raise TypeError("predict_fn must be callable")
        if reset_fn is not None and not callable(reset_fn):
            raise TypeError("reset_fn must be callable or None")
        self._predict = predict_fn
        self._reset = reset_fn
        self.name = name

    def reset(self, seed: int | None = None) -> None:
        if self._reset is not None:
            _call_reset(self._reset, seed=seed)

    def predict(self, obs: Any) -> Any:
        return self._predict(obs)

    def __call__(self, obs: Any) -> Any:
        return self.predict(obs)


class SB3Runner:
    """PolicyRunner for Stable-Baselines3 checkpoints (PPO, SAC, TD3) or models."""

    def __init__(
        self,
        model_or_path: Any,
        algo: str | None = None,
        *,
        device: str = "cpu",
        deterministic: bool = True,
        name: str | None = None,
    ) -> None:
        self.deterministic = deterministic
        self.name = name
        self._state = None
        if isinstance(model_or_path, (str, os.PathLike)):
            if algo is None:
                raise ValueError(
                    "Specify algo ('ppo', 'sac', or 'td3') when loading an SB3 checkpoint path"
                )
            self.model = self._load_model(model_or_path, algo, device=device)
        else:
            if not callable(getattr(model_or_path, "predict", None)):
                raise TypeError(
                    "SB3Runner expects a checkpoint path or a model with a predict() method"
                )
            self.model = model_or_path

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        algo: str,
        *,
        device: str = "cpu",
        deterministic: bool = True,
        name: str | None = None,
    ) -> SB3Runner:
        """Load a trusted local Stable-Baselines3 archive for CPU inference."""
        return cls(path, algo, device=device, deterministic=deterministic, name=name)

    @staticmethod
    def _load_model(
        path: str | os.PathLike[str], algo: str, *, device: str = "cpu"
    ) -> Any:
        key = algo.lower()
        if key not in _SB3_ALGOS:
            raise ValueError(
                f"Unsupported SB3 algorithm {algo!r}; expected one of {', '.join(_SB3_ALGOS)}"
            )
        try:
            from stable_baselines3 import PPO, SAC, TD3
        except ImportError as exc:
            raise ImportError(
                "SB3Runner requires stable-baselines3. Install with: pip install 'policydiff[sb3]'"
            ) from exc
        return {"ppo": PPO, "sac": SAC, "td3": TD3}[key].load(path, device=device)

    def reset(self, seed: int | None = None) -> None:
        self._state = None

    def predict(self, obs: Any) -> Any:
        result = self.model.predict(obs, deterministic=self.deterministic)
        if isinstance(result, tuple):
            action = result[0]
            if len(result) > 1:
                self._state = result[1]
            return action
        return result

    def __call__(self, obs: Any) -> Any:
        return self.predict(obs)


class HopperActorRunner:
    """PolicyRunner wrapping the bundled Hopper-v3 SAC/TD3 actors from evaluate.load."""

    def __init__(
        self, name: str, *, predict_fn: Callable[[Any], Any] | None = None
    ) -> None:
        self.name = name
        if predict_fn is not None:
            if not callable(predict_fn):
                raise TypeError("predict_fn must be callable")
            self._predict = predict_fn
        else:
            key = name.lower()
            if key not in _HOPPER_ACTORS:
                raise ValueError(
                    f"Unknown Hopper actor {name!r}; expected one of {', '.join(_HOPPER_ACTORS)}"
                )
            try:
                from .evaluate import load
            except ImportError as exc:
                raise ImportError(
                    "HopperActorRunner requires the sim extra. Install with: pip install 'policydiff[sim]'"
                ) from exc
            self._predict = load(key)

    def reset(self, seed: int | None = None) -> None:
        return None

    def predict(self, obs: Any) -> Any:
        if isinstance(obs, (list, tuple)):
            try:
                import numpy as np
            except ImportError:
                pass
            else:
                obs = np.asarray(obs, dtype=np.float32)
        return self._predict(obs)

    def __call__(self, obs: Any) -> Any:
        return self.predict(obs)


def as_runner(
    policy: Any,
    *,
    reset_fn: Callable[..., Any] | None = None,
    name: str | None = None,
) -> PolicyRunner:
    """Accept an existing PolicyRunner or wrap a plain predict(obs) callable."""
    if (
        isinstance(policy, PolicyRunner)
        and callable(getattr(policy, "reset", None))
        and callable(getattr(policy, "predict", None))
    ):
        if reset_fn is not None:
            raise ValueError("Cannot attach reset_fn to an existing PolicyRunner")
        return policy
    if callable(policy):
        return CallableRunner(policy, reset_fn=reset_fn, name=name)
    raise TypeError(
        "Expected a PolicyRunner (with reset() and predict(obs)) or a callable predict(obs)"
    )


def _rollout_gym(
    env: Any,
    policy: Any,
    name: str,
    seed: int,
    steps: int = 1000,
    *,
    capture_obs: bool = False,
    before_step: Any = None,
    state_names: Iterable[str] | None = None,
    action_names: Iterable[str] | None = None,
) -> tuple[Run, str, list[Any]]:
    state_names = None if state_names is None else _validate_names(state_names, "State")
    action_names = None if action_names is None else _validate_names(action_names, "Action")

    def named(values: list[float], given: list[str] | None, label: str, kind: str) -> dict[str, float]:
        if given is None:
            return {f"{label} {i}": x for i, x in enumerate(values)}
        if len(values) != len(given):
            raise ValueError(f"Expected {len(given)} {kind} values, got {len(values)}")
        return dict(zip(given, values))

    runner = as_runner(policy)
    run = Run(name)
    recorded_obs: list[Any] = []
    obs, _ = env.reset(seed=seed)
    _call_reset(runner.reset, seed=seed)
    done = False
    for _ in range(steps):
        if capture_obs:
            recorded_obs.append(_snapshot_obs(obs))
        obs_vals = _to_float_list(obs)
        action = runner.predict(obs)
        act_vals = _to_float_list(action)
        if before_step:
            before_step()
        nxt, reward, done, truncated, _ = env.step(action)
        run.log(
            named(obs_vals, state_names, "Observation", "state"),
            named(act_vals, action_names, "Action", "action"),
            reward,
        )
        if done or truncated:
            break
        obs = nxt
    outcome = "Terminated" if done else "Time limit"
    return run, outcome, recorded_obs


def same_input_actions(
    runner: Any,
    observations: Run | Iterable[Any],
    *,
    seed: int | None = None,
) -> list[list[float]]:
    """Evaluate a runner on a recorded sequence of observations after resetting it."""
    policy = as_runner(runner)
    if isinstance(observations, Run):
        if not observations.schema:
            obs_seq: Iterable[Any] = ()
        else:
            obs_dim = len(observations.schema[0])
            obs_seq = (frame[1 : 1 + obs_dim] for frame in observations.frames)
    else:
        obs_seq = observations
    _call_reset(policy.reset, seed=seed)
    return [_to_float_list(policy.predict(obs)) for obs in obs_seq]


def evaluate_runners(
    env: Any,
    runner_a: Any,
    runner_b: Any,
    seeds: Iterable[int],
    *,
    names: Sequence[str] | None = None,
    steps: int = 1000,
    task: str | None = None,
    dt: float | None = None,
    same_input: bool = False,
    output: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Roll out two PolicyRunners (or callables) on paired seeds and return episodes.

    When ``same_input=True``, each episode also records ``runner_b``'s counterfactual
    action predictions on ``runner_a``'s observed trajectory under the canonical
    episode-level ``ep["same_input"]`` field (matching ``docs/format.schema.json``).
    """
    ra = as_runner(runner_a)
    rb = as_runner(runner_b)
    seed_list = list(seeds)
    if (
        not seed_list
        or any(type(s) is not int for s in seed_list)
        or len(set(seed_list)) != len(seed_list)
    ):
        raise ValueError("Supply at least one unique integer seed")
    if steps < 1:
        raise ValueError("steps must be positive")
    if names is None:
        name_a = getattr(ra, "name", None) or "A"
        name_b = getattr(rb, "name", None) or "B"
    else:
        if len(names) != 2:
            raise ValueError("names must contain exactly two labels")
        name_a, name_b = str(names[0]), str(names[1])
    step_dt = _infer_dt(env) if dt is None else float(dt)
    if step_dt <= 0:
        raise ValueError("dt must be positive")
    task_name = _infer_task(env) if task is None else task

    episodes: list[dict[str, Any]] = []
    for seed in seed_list:
        run_a, outcome_a, obs_a = _rollout_gym(
            env, ra, name_a, seed, steps=steps, capture_obs=same_input
        )
        run_b, outcome_b, _ = _rollout_gym(
            env, rb, name_b, seed, steps=steps, capture_obs=False
        )
        ep = episode(
            run_a,
            run_b,
            dt=step_dt,
            seed=seed,
            task=task_name,
            outcomes=(outcome_a, outcome_b),
        )
        if same_input:
            alt = same_input_actions(rb, obs_a, seed=seed)
            act_dim = len(run_a.schema[1])
            if len(alt) != len(run_a.frames) or any(
                len(row) != act_dim or any(not math.isfinite(v) for v in row)
                for row in alt
            ):
                raise ValueError(
                    "Same-input predictions must be finite and match run A's frame count and action dimension"
                )
            ep["same_input"] = alt
        episodes.append(ep)

    if output is not None:
        save_episodes(output, episodes)
    return episodes
