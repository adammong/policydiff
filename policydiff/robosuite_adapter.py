"""Direct robosuite recording adapter for policies outside LeRobot.

All heavy dependencies (``robosuite``, ``mujoco``, ``numpy``, ``Pillow``) are
imported lazily so the base ``policydiff`` package stays dependency-free.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import inspect
import io
import math
from pathlib import Path
import re
import tempfile
from typing import Any

from .geometry import attach_model
from .recorder import Run, _tolist, _validate_dt
from .scan import unmet_outcome

DEFAULT_CONTROL_FREQ = 20.0
_ROBOT_PREFIX_RE = re.compile(r"^robot(\d+)_")
_ROBOT_STATE_SUFFIXES = (
    "joint_pos",
    "joint_pos_cos",
    "joint_pos_sin",
    "joint_vel",
    "eef_pos",
    "eef_quat",
    "gripper_qpos",
    "gripper_qvel",
)
_EEF_POS_AXES = ("x", "y", "z")
_EEF_QUAT_AXES = ("qx", "qy", "qz", "qw")


def _to_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Expected finite number for {label}, got bool {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected finite number for {label}, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Non-finite value {value!r} for {label}")
    return num


def _flatten_finite(value: Any, label: str) -> list[float]:
    raw = _tolist(value)
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(f"Expected numeric vector or scalar for {label}, got {type(value).__name__}")
    if isinstance(raw, (list, tuple)):
        out: list[float] = []
        for item in raw:
            out.extend(_flatten_finite(item, label))
        return out
    return [_to_finite_float(raw, label)]


def _normalize_robot_prefixes(obs: Mapping[str, Any], robots: Iterable[str | int] | str | None) -> list[str]:
    if robots is not None:
        items = [robots] if isinstance(robots, (str, int)) and not isinstance(robots, bool) else list(robots)
        if not items:
            raise ValueError("robots must not be empty")
        prefixes: list[str] = []
        for item in items:
            if isinstance(item, bool):
                raise ValueError(f"Invalid robot identifier {item!r}")
            if isinstance(item, int):
                prefix = f"robot{item}_"
            elif isinstance(item, str):
                cleaned = item.strip()
                if not cleaned:
                    raise ValueError("Robot prefix must be a non-empty string")
                prefix = cleaned if cleaned.endswith("_") else f"{cleaned}_"
            else:
                raise ValueError(f"Invalid robot identifier {item!r}")
            if prefix not in prefixes:
                prefixes.append(prefix)
        return prefixes

    detected: dict[int, str] = {}
    for key in obs:
        if not isinstance(key, str):
            continue
        match = _ROBOT_PREFIX_RE.match(key)
        if not match:
            continue
        prefix = match.group(0)
        suffix = key[len(prefix) :]
        if suffix in _ROBOT_STATE_SUFFIXES:
            detected[int(match.group(1))] = prefix
    if not detected:
        raise ValueError(
            "No robosuite robot state keys (e.g. 'robot0_joint_pos', 'robot0_eef_pos') "
            "found in observation"
        )
    return [detected[idx] for idx in sorted(detected)]


def _encode_camera_jpeg(image: Any, *, image_size: int, flip_image: bool) -> bytes:
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise ValueError(f"image_size must be a positive integer, got {image_size!r}")
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Camera capture requires Pillow. Install with: pip install pillow"
        ) from exc

    raw = _tolist(image)
    # Use NumPy when available (standard with robosuite) for fast array handling;
    # fall back cleanly to Python lists when NumPy is absent.
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        arr = np.asarray(raw)
        if arr.ndim == 2:
            pass
        elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
            if arr.shape[2] == 1:
                arr = arr[:, :, 0]
        else:
            raise ValueError(
                f"Expected HxW or HxWxC camera image, got shape {arr.shape!r}"
            )
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                if not np.isfinite(arr).all():
                    raise ValueError("Camera image contains non-finite values")
                max_val = float(arr.max()) if arr.size else 0.0
                if max_val <= 1.0:
                    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if flip_image:
            arr = arr[::-1]
        picture = Image.fromarray(arr)
    else:
        if not isinstance(raw, list) or not raw or not isinstance(raw[0], list):
            raise ValueError("Expected HxW or HxWxC camera image")
        height = len(raw)
        width = len(raw[0])
        if height == 0 or width == 0:
            raise ValueError("Camera image must be non-empty")
        first_px = raw[0][0]
        if isinstance(first_px, list):
            channels = len(first_px)
            if channels == 1:
                mode = "L"
                flat = [int(max(0, min(255, row[x][0]))) for row in raw for x in range(width)]
            elif channels == 3:
                mode = "RGB"
                flat = [
                    tuple(int(max(0, min(255, c))) for c in px)
                    for row in raw
                    for px in row
                ]
            elif channels == 4:
                mode = "RGBA"
                flat = [
                    tuple(int(max(0, min(255, c))) for c in px)
                    for row in raw
                    for px in row
                ]
            else:
                raise ValueError(f"Unsupported camera channel count: {channels}")
        else:
            mode = "L"
            flat = [int(max(0, min(255, px))) for row in raw for px in row]
        picture = Image.new(mode, (width, height))
        picture.putdata(flat)
        if flip_image:
            transpose = getattr(Image, "Transpose", Image)
            picture = picture.transpose(transpose.FLIP_TOP_BOTTOM)

    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    picture.thumbnail((image_size, image_size))
    buf = io.BytesIO()
    picture.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _resolve_camera_image(obs: Mapping[str, Any], camera: str) -> Any:
    if not isinstance(camera, str) or not camera.strip():
        raise ValueError(f"camera must be a non-empty string, got {camera!r}")
    if camera in obs:
        return obs[camera]
    candidate = f"{camera}_image"
    if candidate in obs:
        return obs[candidate]
    available = sorted(k for k in obs if isinstance(k, str) and k.endswith("_image"))
    hint = f" Available image keys: {', '.join(available)}" if available else ""
    raise ValueError(f"Camera key {camera!r} (or {candidate!r}) not found in observation.{hint}")


def robosuite_sample(
    run: Run,
    obs: Mapping[str, Any],
    action: Any,
    reward: float | None = None,
    *,
    robots: Iterable[str | int] | str | None = None,
    include_velocities: bool = True,
    include_gripper: bool = True,
    include_eef: bool = True,
    camera: str | None = None,
    image_size: int = 224,
    flip_image: bool = True,
) -> Run:
    """Log one robosuite step into ``run`` with deterministic signal names.

    Auto-detects ``robot0_``, ``robot1_``, ... prefixes when ``robots`` is
    omitted, supporting both single-arm and multi-arm environments. Captures
    joint positions (falling back to ``joint_pos_cos`` / ``joint_pos_sin`` only
    when ``joint_pos`` is absent), optional joint velocities, end-effector pose
    (position and quaternion), gripper state, and optional camera JPEG frames
    (vertically flipped by default for robosuite's OpenGL camera convention).
    """
    if not isinstance(obs, Mapping):
        raise ValueError(f"Expected robosuite observation mapping, got {type(obs).__name__}")

    prefixes = _normalize_robot_prefixes(obs, robots)
    state: dict[str, float] = {}

    for prefix in prefixes:
        jpos_key = f"{prefix}joint_pos"
        if jpos_key in obs:
            for idx, val in enumerate(_flatten_finite(obs[jpos_key], jpos_key)):
                state[f"{prefix}joint_{idx}"] = val
        else:
            cos_key = f"{prefix}joint_pos_cos"
            sin_key = f"{prefix}joint_pos_sin"
            if cos_key in obs:
                for idx, val in enumerate(_flatten_finite(obs[cos_key], cos_key)):
                    state[f"{prefix}joint_cos_{idx}"] = val
            if sin_key in obs:
                for idx, val in enumerate(_flatten_finite(obs[sin_key], sin_key)):
                    state[f"{prefix}joint_sin_{idx}"] = val

        if include_velocities:
            jvel_key = f"{prefix}joint_vel"
            if jvel_key in obs:
                for idx, val in enumerate(_flatten_finite(obs[jvel_key], jvel_key)):
                    state[f"{prefix}joint_vel_{idx}"] = val

        if include_eef:
            eef_pos_key = f"{prefix}eef_pos"
            if eef_pos_key in obs:
                vals = _flatten_finite(obs[eef_pos_key], eef_pos_key)
                if len(vals) == 3:
                    for axis, val in zip(_EEF_POS_AXES, vals):
                        state[f"{prefix}eef_{axis}"] = val
                else:
                    for idx, val in enumerate(vals):
                        state[f"{prefix}eef_pos_{idx}"] = val
            eef_quat_key = f"{prefix}eef_quat"
            if eef_quat_key in obs:
                vals = _flatten_finite(obs[eef_quat_key], eef_quat_key)
                if len(vals) == 4:
                    for axis, val in zip(_EEF_QUAT_AXES, vals):
                        state[f"{prefix}eef_{axis}"] = val
                else:
                    for idx, val in enumerate(vals):
                        state[f"{prefix}eef_quat_{idx}"] = val

        if include_gripper:
            grip_pos_key = f"{prefix}gripper_qpos"
            if grip_pos_key in obs:
                for idx, val in enumerate(_flatten_finite(obs[grip_pos_key], grip_pos_key)):
                    state[f"{prefix}gripper_{idx}"] = val
            if include_velocities:
                grip_vel_key = f"{prefix}gripper_qvel"
                if grip_vel_key in obs:
                    for idx, val in enumerate(_flatten_finite(obs[grip_vel_key], grip_vel_key)):
                        state[f"{prefix}gripper_vel_{idx}"] = val

    if not state:
        raise ValueError(
            f"No state signals extracted for robot prefix(es) {', '.join(prefixes)}"
        )

    act_vals = _flatten_finite(action, "action")
    if not act_vals:
        raise ValueError("Action vector must not be empty")
    action_map = {f"action_{idx}": val for idx, val in enumerate(act_vals)}
    reward_val = None if reward is None else _to_finite_float(reward, "reward")

    jpeg = None
    if camera is not None:
        img = _resolve_camera_image(obs, camera)
        jpeg = _encode_camera_jpeg(img, image_size=image_size, flip_image=flip_image)

    run.log(state, action_map, reward=reward_val, jpeg=jpeg)
    return run


def _resolve_control_dt(env: Any) -> float:
    freq = getattr(env, "control_freq", None)
    if freq is None:
        return 1.0 / DEFAULT_CONTROL_FREQ
    if isinstance(freq, (bool, str, bytes)):
        raise ValueError(f"env.control_freq must be a positive finite number, got {freq!r}")
    try:
        freq_val = float(freq)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"env.control_freq must be a positive finite number, got {freq!r}"
        ) from exc
    if not math.isfinite(freq_val) or freq_val <= 0:
        raise ValueError(
            f"env.control_freq must be a positive finite number, got {freq!r}"
        )
    return _validate_dt(1.0 / freq_val)


def _reset_accepts_seed(reset_fn: Any) -> bool:
    try:
        sig = inspect.signature(reset_fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "seed" in params:
        return params["seed"].kind != inspect.Parameter.POSITIONAL_ONLY
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _reset_env(env: Any, seed: int | None) -> Mapping[str, Any]:
    if seed is not None:
        if _reset_accepts_seed(env.reset):
            result = env.reset(seed=seed)
        else:
            seed_fn = getattr(env, "seed", None)
            if callable(seed_fn):
                seed_fn(seed)
            result = env.reset()
    else:
        result = env.reset()

    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], Mapping):
        obs = result[0]
    else:
        obs = result
    if not isinstance(obs, Mapping):
        raise ValueError(
            f"Expected robosuite env.reset() to return an obs dict (or (obs, info)), got {type(obs).__name__}"
        )
    return obs


def _unpack_step(step_result: Any) -> tuple[Any, float, bool, bool, Mapping[str, Any]]:
    if not isinstance(step_result, tuple):
        raise ValueError(
            f"Expected env.step() to return a 4-tuple or 5-tuple, got {type(step_result).__name__}"
        )
    if len(step_result) == 4:
        next_obs, reward, done, info = step_result
        terminated = bool(done)
        truncated = bool(info.get("TimeLimit.truncated", False)) if isinstance(info, Mapping) else False
        if truncated and terminated:
            terminated = False
    elif len(step_result) == 5:
        next_obs, reward, terminated, truncated, info = step_result
        terminated = bool(terminated)
        truncated = bool(truncated)
    else:
        raise ValueError(
            f"Expected env.step() to return a 4-tuple or 5-tuple, got length {len(step_result)}"
        )
    if info is None:
        info = {}
    return next_obs, reward, terminated, truncated, info


def _read_env_qpos(env: Any) -> list[float]:
    sim = getattr(env, "sim", None)
    data = getattr(sim, "data", None)
    qpos = getattr(data, "qpos", None)
    if qpos is None:
        raise ValueError(
            "attach_model=True requires env.sim.data.qpos to record full MuJoCo poses"
        )
    return _flatten_finite(qpos, "sim.data.qpos")


def robosuite_attach_model(
    run: Run,
    env: Any,
    qpos_rows: Any,
    *,
    action_unit: str | None = None,
) -> Run:
    """Attach compiled MuJoCo 3D geometry and FK motion from a robosuite env.

    Extracts MJCF XML from ``env.sim.model.get_xml()`` (or accepts an
    ``mujoco.MjModel`` directly or an ``xml_path``/``model_path`` attribute) and
    delegates to :func:`policydiff.geometry.attach_model`.
    """
    sim = getattr(env, "sim", None)
    model = getattr(sim, "model", None)

    get_xml = getattr(model, "get_xml", None)
    if callable(get_xml):
        xml = get_xml()
        if isinstance(xml, bytes):
            xml = xml.decode("utf8")
        if not isinstance(xml, str) or not xml.strip():
            raise ValueError("env.sim.model.get_xml() returned empty XML")
        with tempfile.TemporaryDirectory(prefix="policydiff-robosuite-") as tmpdir:
            xml_path = Path(tmpdir) / "model.xml"
            xml_path.write_text(xml, encoding="utf8")
            return attach_model(run, xml_path, qpos_rows, action_unit=action_unit)

    if model is not None:
        import mujoco as mj

        if isinstance(model, mj.MjModel):
            return attach_model(run, model, qpos_rows, action_unit=action_unit)

    for attr in ("xml_path", "model_path"):
        path = getattr(env, attr, None)
        if path is not None:
            return attach_model(run, Path(path), qpos_rows, action_unit=action_unit)

    raise ValueError(
        "Cannot extract MuJoCo model from env: expected env.sim.model.get_xml(), "
        "a compiled mujoco.MjModel at env.sim.model, or env.xml_path/env.model_path"
    )


def record_robosuite(
    env: Any,
    predict: Any,
    name: str,
    seed: int = 0,
    *,
    steps: int = 200,
    robots: Iterable[str | int] | str | None = None,
    include_velocities: bool = True,
    include_gripper: bool = True,
    include_eef: bool = True,
    camera: str | None = None,
    image_size: int = 224,
    flip_image: bool = True,
    attach_model: bool = False,
    source: str = "robosuite",
) -> tuple[Run, float]:
    """Roll out ``predict(obs)`` in a robosuite environment and return ``(Run, dt)``.

    Derives ``dt = 1.0 / env.control_freq`` (defaulting to 20 Hz when absent),
    handles both classic dict resets/4-tuple steps and Gymnasium 2-tuple
    resets/5-tuple steps, and optionally attaches 3D MuJoCo geometry via
    :func:`robosuite_attach_model`. ``run.outcome`` is ``"Success"``; else, when
    the env checks for success, ``"No success in N steps"`` or
    ``"Failed: terminated at step N"``; else ``"Time limit"`` or ``"Terminated"``.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")

    dt = _resolve_control_dt(env)
    obs = _reset_env(env, seed)
    run = Run(name, source)
    qpos_rows: list[list[float]] = []
    outcome = "Time limit"
    checked = False

    for _ in range(steps):
        if attach_model:
            qpos_rows.append(_read_env_qpos(env))
        action = predict(obs)
        next_obs, reward, terminated, truncated, info = _unpack_step(env.step(action))
        robosuite_sample(
            run,
            obs,
            action,
            reward=reward,
            robots=robots,
            include_velocities=include_velocities,
            include_gripper=include_gripper,
            include_eef=include_eef,
            camera=camera,
            image_size=image_size,
            flip_image=flip_image,
        )

        is_success = bool(info.get("success")) if isinstance(info, Mapping) else False
        checked = checked or (isinstance(info, Mapping) and "success" in info)
        if not is_success:
            check_success = getattr(env, "_check_success", None)
            if callable(check_success):
                checked = True
                is_success = bool(check_success())
        if is_success:
            outcome = "Success"
            break
        if terminated:
            outcome = "Terminated"
            break
        if truncated:
            outcome = "Time limit"
            break
        obs = next_obs

    if checked and outcome != "Success":
        outcome = unmet_outcome(outcome, len(run.frames))
    run.outcome = outcome
    if attach_model:
        robosuite_attach_model(run, env, qpos_rows)
    return run, dt
