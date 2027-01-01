"""ManiSkill (SAPIEN) recording adapter for PolicyDiff.

Records manipulation rollouts from single or vectorized ManiSkill environments
without requiring ``mani_skill``, ``sapien``, ``torch``, ``numpy``, ``mujoco``,
or ``Pillow`` at import time. All optional libraries are imported lazily only
when needed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import io
import math
from pathlib import Path
from typing import Any

from .geometry import attach_model as _attach_model
from .recorder import (
    BatchedRecorder,
    Run,
    _tolist,
    _validate_dt,
    _validate_names,
    _validate_seed,
    _validate_seeds,
)
from .scan import unmet_outcome

_TCP_FIELDS = ("tcp_x", "tcp_y", "tcp_z", "tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz")


def _to_python(value: Any) -> Any:
    """Coerce Python, NumPy, or PyTorch-like tensors into plain Python values."""
    return _tolist(value)


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected finite numeric {label}, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Expected finite numeric {label}, got {value!r}")
    return out


def _as_float_row(value: Any, env_index: int, label: str) -> list[float]:
    raw = _to_python(value)
    if isinstance(raw, bool):
        raise ValueError(f"Expected numeric sequence for {label}, got bool")
    if isinstance(raw, (int, float)):
        if env_index != 0:
            raise IndexError(
                f"env_index {env_index} out of range for scalar {label}"
            )
        return [_finite_float(raw, label)]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Expected non-empty {label} array or sequence")
    if isinstance(raw[0], (list, tuple)):
        if not (0 <= env_index < len(raw)):
            raise IndexError(
                f"env_index {env_index} out of range for {label} batch of size {len(raw)}"
            )
        row = raw[env_index]
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"Expected non-empty {label} row at env_index {env_index}")
        return [_finite_float(item, label) for item in row]
    if env_index != 0:
        raise IndexError(
            f"env_index {env_index} out of range for unbatched {label}"
        )
    return [_finite_float(item, label) for item in raw]


def _as_float_batch(value: Any, num_envs: int, label: str) -> list[list[float]]:
    raw = _to_python(value)
    if isinstance(raw, bool) or not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Expected non-empty batch for {label}")
    if not isinstance(raw[0], (list, tuple)):
        if num_envs == 1:
            return [[_finite_float(item, label) for item in raw]]
        if len(raw) != num_envs:
            raise ValueError(
                f"Expected {num_envs} {label} rows, got unbatched sequence of length {len(raw)}"
            )
        return [[_finite_float(item, label)] for item in raw]
    if len(raw) != num_envs:
        raise ValueError(f"Expected {num_envs} {label} rows, got {len(raw)}")
    rows: list[list[float]] = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"Expected non-empty {label} row at index {i}")
        rows.append([_finite_float(item, label) for item in row])
    return rows


def _as_scalar_float(value: Any, env_index: int, label: str) -> float:
    raw = _to_python(value)
    if isinstance(raw, bool):
        raise ValueError(f"Expected finite scalar {label}, got {raw!r}")
    if isinstance(raw, (int, float)):
        if env_index != 0:
            raise IndexError(
                f"env_index {env_index} out of range for scalar {label}"
            )
        return _finite_float(raw, label)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Expected finite scalar or batch for {label}, got {raw!r}")
    if env_index >= len(raw) or env_index < 0:
        raise IndexError(
            f"env_index {env_index} out of range for {label} batch of size {len(raw)}"
        )
    entry = raw[env_index]
    if isinstance(entry, (list, tuple)):
        if len(entry) != 1:
            raise ValueError(f"Expected scalar {label} at env_index {env_index}")
        entry = entry[0]
    return _finite_float(entry, label)


def _as_scalar_batch(value: Any, num_envs: int, label: str) -> list[float]:
    raw = _to_python(value)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if num_envs == 1:
            return [_finite_float(raw, label)]
        raise ValueError(f"Expected {num_envs} {label} scalars, got single scalar")
    if not isinstance(raw, (list, tuple)) or len(raw) != num_envs:
        got = len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__
        raise ValueError(f"Expected {num_envs} {label} scalars, got {got}")
    out: list[float] = []
    for i, entry in enumerate(raw):
        item = _to_python(entry)
        if isinstance(item, (list, tuple)):
            if len(item) != 1:
                raise ValueError(f"Expected scalar {label} at index {i}")
            item = item[0]
        out.append(_finite_float(item, label))
    return out


def _as_bool_scalar(value: Any, env_index: int = 0) -> bool:
    raw = _to_python(value)
    if isinstance(raw, (list, tuple)):
        if not (0 <= env_index < len(raw)):
            return False
        raw = raw[env_index]
        if isinstance(raw, (list, tuple)):
            if len(raw) != 1:
                raise ValueError(f"Expected scalar flag at env_index {env_index}")
            raw = raw[0]
    return bool(raw)


def _as_bool_batch(value: Any, num_envs: int, label: str) -> list[bool]:
    raw = _to_python(value)
    if not isinstance(raw, (list, tuple)):
        if num_envs == 1:
            return [bool(raw)]
        raise ValueError(f"Expected {num_envs} {label} flags, got scalar {raw!r}")
    if len(raw) != num_envs:
        raise ValueError(f"Expected {num_envs} {label} flags, got {len(raw)}")
    out: list[bool] = []
    for i, entry in enumerate(raw):
        item = _to_python(entry)
        if isinstance(item, (list, tuple)):
            if len(item) != 1:
                raise ValueError(f"Expected scalar {label} flag at index {i}")
            item = item[0]
        out.append(bool(item))
    return out


def _validate_env_index(env_index: int) -> int:
    if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
        raise ValueError(f"env_index must be a non-negative integer, got {env_index!r}")
    return env_index


def _get_unwrapped(env: Any) -> Any:
    return getattr(env, "unwrapped", env)


def _get_agent_and_robot(env: Any) -> tuple[Any, Any]:
    unwrapped = _get_unwrapped(env)
    agent = getattr(unwrapped, "agent", None)
    if agent is None:
        raise ValueError("ManiSkill environment is missing unwrapped.agent")
    robot = getattr(agent, "robot", None)
    if robot is None:
        raise ValueError("ManiSkill agent is missing .robot articulation")
    return agent, robot


def _active_joint_names(robot: Any, expected_count: int) -> list[str]:
    get_active = getattr(robot, "get_active_joints", None)
    if callable(get_active):
        joints = get_active()
    else:
        joints = getattr(robot, "active_joints", None)
    if joints is None:
        raise ValueError(
            "ManiSkill robot does not expose get_active_joints() or active_joints"
        )
    names = [
        j if isinstance(j, str) else getattr(j, "name", None)
        for j in joints
    ]
    if not names or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("ManiSkill active joints must have non-empty string names")
    if len(names) != expected_count:
        raise ValueError(
            f"Expected {expected_count} active joint names to match qpos, got {len(names)}"
        )
    return _validate_names(names, "Joint")


def _extract_tcp_pose(agent: Any, env_index: int) -> dict[str, float] | None:
    tcp = getattr(agent, "tcp", None)
    if tcp is None:
        return None
    pose = getattr(tcp, "pose", None)
    if pose is None:
        return None
    pos = _as_float_row(pose.p, env_index, "tcp.pose.p")
    quat = _as_float_row(pose.q, env_index, "tcp.pose.q")
    if len(pos) != 3:
        raise ValueError(f"Expected TCP position with 3 entries, got {len(pos)}")
    if len(quat) != 4:
        raise ValueError(f"Expected TCP quaternion (w, x, y, z) with 4 entries, got {len(quat)}")
    return dict(zip(_TCP_FIELDS, (*pos, *quat)))


def _extract_tcp_batch(agent: Any, num_envs: int) -> list[dict[str, float]] | None:
    tcp = getattr(agent, "tcp", None)
    if tcp is None:
        return None
    pose = getattr(tcp, "pose", None)
    if pose is None:
        return None
    pos_rows = _as_float_batch(pose.p, num_envs, "tcp.pose.p")
    quat_rows = _as_float_batch(pose.q, num_envs, "tcp.pose.q")
    out: list[dict[str, float]] = []
    for i, (pos, quat) in enumerate(zip(pos_rows, quat_rows)):
        if len(pos) != 3:
            raise ValueError(
                f"Expected TCP position with 3 entries at env {i}, got {len(pos)}"
            )
        if len(quat) != 4:
            raise ValueError(
                f"Expected TCP quaternion (w, x, y, z) with 4 entries at env {i}, got {len(quat)}"
            )
        out.append(dict(zip(_TCP_FIELDS, (*pos, *quat))))
    return out


def _action_dict(values: Sequence[float]) -> dict[str, float]:
    return {f"action_{i}": v for i, v in enumerate(values)}


def _extract_state_and_qpos(
    env: Any,
    *,
    env_index: int,
    include_velocities: bool,
    include_tcp: bool,
) -> tuple[dict[str, float], list[float]]:
    agent, robot = _get_agent_and_robot(env)
    qpos = _as_float_row(robot.get_qpos(), env_index, "qpos")
    joint_names = _active_joint_names(robot, len(qpos))
    state = dict(zip(joint_names, qpos))
    if include_velocities:
        qvel = _as_float_row(robot.get_qvel(), env_index, "qvel")
        if len(qvel) != len(joint_names):
            raise ValueError(
                f"Expected {len(joint_names)} qvel entries to match active joints, got {len(qvel)}"
            )
        for name, val in zip(joint_names, qvel):
            state[f"{name}_vel"] = val
    if include_tcp:
        tcp_pose = _extract_tcp_pose(agent, env_index)
        if tcp_pose is not None:
            state.update(tcp_pose)
    return state, qpos


def _extract_batch_states_and_qpos(
    env: Any,
    num_envs: int,
    *,
    include_velocities: bool,
    include_tcp: bool,
) -> tuple[list[dict[str, float]], list[list[float]]]:
    agent, robot = _get_agent_and_robot(env)
    qpos_rows = _as_float_batch(robot.get_qpos(), num_envs, "qpos")
    joint_names = _active_joint_names(robot, len(qpos_rows[0]))
    qvel_rows: list[list[float]] | None = None
    if include_velocities:
        qvel_rows = _as_float_batch(robot.get_qvel(), num_envs, "qvel")
        if any(len(row) != len(joint_names) for row in qvel_rows):
            raise ValueError(
                f"Expected {len(joint_names)} qvel entries per env to match active joints"
            )
    tcp_rows = _extract_tcp_batch(agent, num_envs) if include_tcp else None
    states: list[dict[str, float]] = []
    for i, qpos in enumerate(qpos_rows):
        if len(qpos) != len(joint_names):
            raise ValueError(
                f"Expected {len(joint_names)} qpos entries at env {i}, got {len(qpos)}"
            )
        state = dict(zip(joint_names, qpos))
        if qvel_rows is not None:
            for name, val in zip(joint_names, qvel_rows[i]):
                state[f"{name}_vel"] = val
        if tcp_rows is not None:
            state.update(tcp_rows[i])
        states.append(state)
    return states, qpos_rows


def _encode_jpeg(image: Any, image_size: int, *, env_index: int = 0) -> bytes | None:
    if image is None or not image_size:
        return None
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 0:
        raise ValueError(f"image_size must be a non-negative integer, got {image_size!r}")
    if isinstance(image, Mapping):
        if not image:
            return None
        image = next(iter(image.values()))
    import numpy as np
    from PIL import Image

    arr = np.asarray(_to_python(image))
    if arr.ndim == 4:
        if not (0 <= env_index < arr.shape[0]):
            raise IndexError(
                f"env_index {env_index} out of range for image batch of size {arr.shape[0]}"
            )
        arr = arr[env_index]
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(
            f"Expected RGB/RGBA image with shape (H, W, 3|4), got {arr.shape}"
        )
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if arr.size and float(np.nanmax(arr)) <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    picture = Image.fromarray(arr)
    picture.thumbnail((image_size, image_size))
    buf = io.BytesIO()
    picture.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _control_dt(env: Any) -> float:
    unwrapped = _get_unwrapped(env)
    sim_config = getattr(unwrapped, "sim_config", None)
    agent = getattr(unwrapped, "agent", None)
    freq = None
    for candidate in (
        getattr(unwrapped, "control_freq", None),
        getattr(sim_config, "control_freq", None) if sim_config is not None else None,
        getattr(agent, "control_freq", None) if agent is not None else None,
    ):
        if candidate is not None:
            freq = candidate
            break
    if freq is None:
        raise ValueError(
            "Cannot determine control_freq from ManiSkill environment "
            "(checked unwrapped.control_freq, sim_config.control_freq, agent.control_freq)"
        )
    if isinstance(freq, bool) or not isinstance(freq, (int, float)):
        raise ValueError(f"control_freq must be a positive finite number, got {freq!r}")
    freq_f = float(freq)
    if not math.isfinite(freq_f) or freq_f <= 0.0:
        raise ValueError(f"control_freq must be a positive finite number, got {freq!r}")
    return _validate_dt(1.0 / freq_f)


def _unpack_reset(result: Any) -> Any:
    if isinstance(result, tuple) and len(result) == 2:
        obs, _ = result
        return obs
    return result


def _unpack_step(result: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    if not isinstance(result, tuple):
        raise ValueError(f"Expected step() tuple, got {type(result).__name__}")
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, terminated, truncated, info if isinstance(info, Mapping) else {}
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, done, None, info if isinstance(info, Mapping) else {}
    raise ValueError(f"Expected 4- or 5-tuple from env.step(), got length {len(result)}")


def _info_success(info: Mapping[str, Any], env_index: int = 0) -> bool:
    if "success" not in info:
        return False
    return _as_bool_scalar(info["success"], env_index=env_index)


def _resolve_batch_names(names: str | Sequence[str], num_envs: int) -> list[str]:
    if isinstance(names, str):
        if not names:
            raise ValueError("Run name must be a non-empty string")
        return [names] * num_envs
    items = list(names)
    if len(items) != num_envs or any(not isinstance(n, str) or not n for n in items):
        raise ValueError(
            f"Expected a run name string or {num_envs} non-empty name strings"
        )
    return items


def maniskill_sample(
    run: Run,
    env: Any,
    action: Any,
    reward: Any = None,
    *,
    env_index: int = 0,
    include_velocities: bool = True,
    include_tcp: bool = True,
    image: Any = None,
    image_size: int = 224,
) -> Run:
    """Log one ManiSkill (SAPIEN) environment sample into ``run``."""
    idx = _validate_env_index(env_index)
    state, _ = _extract_state_and_qpos(
        env,
        env_index=idx,
        include_velocities=include_velocities,
        include_tcp=include_tcp,
    )
    act_row = _as_float_row(action, idx, "action")
    reward_val = None if reward is None else _as_scalar_float(reward, idx, "reward")
    jpeg = _encode_jpeg(image, image_size, env_index=idx)
    run.log(state, _action_dict(act_row), reward=reward_val, jpeg=jpeg)
    return run


def maniskill_attach_model(
    run: Run,
    env: Any,
    qpos_rows: Any,
    *,
    action_unit: str | None = None,
) -> Run:
    """Attach compiled URDF geometry and per-frame FK motion from a ManiSkill agent."""
    agent, _ = _get_agent_and_robot(env)
    urdf_path = getattr(agent, "urdf_path", None)
    if urdf_path is None or (isinstance(urdf_path, str) and not urdf_path.strip()):
        raise ValueError(
            "ManiSkill agent does not define urdf_path; cannot attach 3D model geometry"
        )
    path = Path(urdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"ManiSkill agent URDF file not found: {path}")
    coerced = _to_python(qpos_rows)
    if isinstance(coerced, (list, tuple)):
        rows = [_to_python(row) for row in coerced]
    else:
        rows = coerced
    return _attach_model(run, path, rows, action_unit=action_unit)


def record_maniskill(
    env: Any,
    predict: Any,
    name: str,
    seed: int = 0,
    *,
    steps: int = 200,
    env_index: int = 0,
    include_velocities: bool = True,
    include_tcp: bool = True,
    render_images: bool = False,
    image_size: int = 224,
    attach_model: bool = False,
    source: str = "ManiSkill",
) -> tuple[Run, float]:
    """Record a single ManiSkill rollout and return ``(run, dt)``."""
    idx = _validate_env_index(env_index)
    seed = _validate_seed(seed)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
    dt = _control_dt(env)

    obs = _unpack_reset(env.reset(seed=seed))
    run = Run(name, source)
    qpos_rows: list[list[float]] = []
    outcome = "Time limit"
    checked = False

    for _ in range(steps):
        state, qpos = _extract_state_and_qpos(
            env,
            env_index=idx,
            include_velocities=include_velocities,
            include_tcp=include_tcp,
        )
        image = env.render() if (render_images and image_size) else None
        action = predict(obs)
        act_row = _as_float_row(action, idx, "action")
        nxt_obs, reward, terminated, truncated, info = _unpack_step(env.step(action))
        reward_val = _as_scalar_float(reward, idx, "reward")
        jpeg = _encode_jpeg(image, image_size, env_index=idx)
        run.log(state, _action_dict(act_row), reward=reward_val, jpeg=jpeg)
        qpos_rows.append(qpos)

        is_success = _info_success(info, env_index=idx)
        checked = checked or "success" in info
        is_term = _as_bool_scalar(terminated, env_index=idx)
        is_trunc = _as_bool_scalar(truncated, env_index=idx) if truncated is not None else False
        if is_success:
            outcome = "Success"
            break
        if is_term:
            outcome = "Terminated"
            break
        if is_trunc:
            outcome = "Time limit"
            break
        obs = nxt_obs

    if checked and outcome != "Success":
        outcome = unmet_outcome(outcome, len(run.frames))
    run.outcome = outcome
    if attach_model:
        maniskill_attach_model(run, env, qpos_rows)
    return run, dt


def record_maniskill_batch(
    env: Any,
    predict: Any,
    names: str | Sequence[str],
    seeds: Sequence[int],
    *,
    steps: int = 200,
    include_velocities: bool = True,
    include_tcp: bool = True,
    attach_model: bool = False,
    source: str = "ManiSkill",
) -> tuple[dict[int, Run], float]:
    """Record vectorized ManiSkill environments via ``BatchedRecorder``.

    Returns ``(runs_by_seed, dt)`` where each ``Run`` carries its ``outcome``,
    written as :func:`record_maniskill` writes it.
    """
    validated_seeds = _validate_seeds(seeds)
    num_envs = len(validated_seeds)
    env_names = _resolve_batch_names(names, num_envs)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")

    unwrapped = _get_unwrapped(env)
    reported_envs = getattr(env, "num_envs", None)
    if reported_envs is None:
        reported_envs = getattr(unwrapped, "num_envs", None)
    if reported_envs is not None and int(reported_envs) != num_envs:
        raise ValueError(
            f"Expected {int(reported_envs)} seeds for ManiSkill batch env, got {num_envs}"
        )

    dt = _control_dt(env)
    obs = _unpack_reset(env.reset(seed=list(validated_seeds)))

    recorder = BatchedRecorder(env_names[0], validated_seeds, source=source)
    for seed, run_name in zip(validated_seeds, env_names):
        recorder.runs[seed].name = run_name

    qpos_buffers: list[list[list[float]]] = [[] for _ in range(num_envs)]
    checked = False

    for _ in range(steps):
        if recorder.all_done:
            break
        states, qpos_rows = _extract_batch_states_and_qpos(
            env,
            num_envs,
            include_velocities=include_velocities,
            include_tcp=include_tcp,
        )
        action = predict(obs)
        action_rows = _as_float_batch(action, num_envs, "action")
        action_dicts = [_action_dict(row) for row in action_rows]
        nxt_obs, rewards, terminated, truncated, info = _unpack_step(env.step(action))
        reward_rows = _as_scalar_batch(rewards, num_envs, "reward")
        term_flags = _as_bool_batch(terminated, num_envs, "terminated")
        trunc_flags = (
            _as_bool_batch(truncated, num_envs, "truncated")
            if truncated is not None
            else None
        )
        success_flags = (
            _as_bool_batch(info["success"], num_envs, "success")
            if "success" in info
            else [False] * num_envs
        )

        checked = checked or "success" in info
        was_done = recorder.done
        for i in range(num_envs):
            if not was_done[i]:
                qpos_buffers[i].append(qpos_rows[i])

        if trunc_flags is not None:
            recorder.log(
                states,
                action_dicts,
                rewards=reward_rows,
                terminated=term_flags,
                truncated=trunc_flags,
            )
        else:
            recorder.log(
                states,
                action_dicts,
                rewards=reward_rows,
                dones=term_flags,
            )

        for i, seed in enumerate(validated_seeds):
            if not was_done[i] and success_flags[i]:
                recorder._frozen[i] = True
                recorder.outcomes[seed] = "Success"
                recorder.runs[seed].outcome = "Success"

        obs = nxt_obs

    for seed in validated_seeds:
        if recorder.outcomes[seed] == "Recorded":
            recorder.outcomes[seed] = "Time limit"
            recorder.runs[seed].outcome = "Time limit"
        ending = recorder.outcomes[seed]
        if checked and ending != "Success":
            run = recorder.runs[seed]
            recorder.outcomes[seed] = run.outcome = unmet_outcome(ending, len(run.frames))

    if attach_model:
        for i, seed in enumerate(validated_seeds):
            maniskill_attach_model(recorder.runs[seed], env, qpos_buffers[i])

    return recorder.runs, dt
