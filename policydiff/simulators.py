"""Recording adapters for PyBullet and Genesis simulators.

Both simulators load URDF and MJCF robot descriptions directly, so recordings
can attach compiled 3D geometry and forward kinematics via
:func:`policydiff.geometry.attach_model`.

All optional runtime dependencies (``pybullet``, ``genesis``, ``torch``,
``numpy``, ``mujoco``, and ``PIL``) are imported lazily so PolicyDiff's base
installation stays dependency-free.
"""

from __future__ import annotations

from collections.abc import Mapping
import io
import math
from typing import Any

from .geometry import attach_model
from .recorder import BatchedRecorder, Run, _validate_seeds

# Matches pybullet.JOINT_FIXED without importing pybullet at module import time.
_PYBULLET_JOINT_FIXED = 4


def _coerce_raw(value: Any) -> Any:
    """Convert NumPy arrays or PyTorch-like tensors into plain Python objects."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _to_finite_float(value: Any, label: str = "value") -> float:
    """Coerce a scalar (including 0-D arrays/tensors) to a finite Python float."""
    raw = _coerce_raw(value)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Expected finite scalar number for {label}, got {value!r}")
    out = float(raw)
    if not math.isfinite(out):
        raise ValueError(f"Expected finite scalar number for {label}, got {value!r}")
    return out


def _validate_positive_dt(value: Any, label: str = "dt") -> float:
    """Validate that a simulator timestep is a positive finite number."""
    dt = _to_finite_float(value, label)
    if dt <= 0.0:
        raise ValueError(f"Expected positive finite {label}, got {value!r}")
    return dt


def _validate_int_index(value: Any, limit: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer {label}, got {value!r}")
    if not 0 <= value < limit:
        raise ValueError(f"{label} {value} out of range [0, {limit})")
    return value


def _to_finite_vector(value: Any, label: str) -> list[float]:
    """Coerce a scalar or 1-D sequence/array/tensor to finite floats."""
    raw = _coerce_raw(value)
    if isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"Expected 1-D numeric sequence for {label}, got {type(value).__name__}")
    if isinstance(raw, bool):
        raise ValueError(f"Expected numeric values for {label}, got bool")
    if isinstance(raw, (int, float)):
        return [_to_finite_float(raw, label)]
    if not isinstance(raw, (list, tuple)):
        try:
            raw = list(raw)
        except TypeError as exc:
            raise ValueError(
                f"Expected 1-D numeric sequence for {label}, got {type(value).__name__}"
            ) from exc
    out: list[float] = []
    for i, item in enumerate(raw):
        item_raw = _coerce_raw(item)
        if isinstance(item_raw, (list, tuple)):
            raise ValueError(f"Expected 1-D numeric sequence for {label}, got nested sequence")
        out.append(_to_finite_float(item_raw, f"{label}[{i}]"))
    return out


def _to_finite_matrix(value: Any, label: str) -> list[list[float]]:
    """Coerce a 2-D sequence/array/tensor to a rectangular list of finite floats."""
    raw = _coerce_raw(value)
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"Expected 2-D numeric array for {label}, got {type(value).__name__}")
    rows = [_to_finite_vector(row, f"{label}[{i}]") for i, row in enumerate(raw)]
    if not rows:
        raise ValueError(f"Expected non-empty 2-D numeric array for {label}")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"Expected rectangular 2-D numeric array for {label}")
    return rows


def _decode_name(raw: Any, fallback: str) -> str:
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="replace").strip()
    elif raw is None:
        text = ""
    else:
        text = str(raw).strip()
    return text or fallback


def _require_model_path(model_path: Any) -> Any:
    if model_path is None or (isinstance(model_path, str) and not model_path.strip()):
        raise ValueError("model_path is required when attach_model=True")
    return model_path


def _is_uint8_bytes(data: Any) -> bool:
    return isinstance(data, (bytes, bytearray, memoryview))


def _image_from_flat_pixels(Image: Any, width: int, height: int, pixels: Any) -> Any:
    """Construct a Pillow RGB/RGBA image from PyBullet-style flat or HxWxC pixels."""
    if _is_uint8_bytes(pixels):
        raw_bytes = bytes(pixels)
        n = len(raw_bytes)
        if width <= 0 or height <= 0 or n % (width * height) != 0:
            raise ValueError(f"Invalid flat camera image buffer length {n} for {width}x{height}")
        channels = n // (width * height)
        if channels == 4:
            return Image.frombytes("RGBA", (width, height), raw_bytes)
        if channels == 3:
            return Image.frombytes("RGB", (width, height), raw_bytes)
        if channels == 1:
            return Image.frombytes("L", (width, height), raw_bytes)
        raise ValueError(f"Unsupported camera image channel count: {channels}")

    raw = _coerce_raw(pixels)
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        arr = np.asarray(raw)
        if arr.ndim == 1:
            if width <= 0 or height <= 0 or arr.size % (width * height) != 0:
                raise ValueError(
                    f"Invalid flat camera image size {arr.size} for {width}x{height}"
                )
            channels = arr.size // (width * height)
            arr = arr.reshape((height, width, channels))
        if arr.dtype != np.uint8:
            if not np.isfinite(arr).all():
                raise ValueError("Camera image contains non-finite values")
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        return Image.fromarray(arr)

    # Pure-Python fallback when NumPy is not installed.
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("Expected non-empty camera pixel data")
    if isinstance(raw[0], (list, tuple)):
        flat_vals: list[int] = []
        for row in raw:
            for px in row:
                if isinstance(px, (list, tuple)):
                    flat_vals.extend(int(max(0, min(255, round(_to_finite_float(c, "pixel"))))) for c in px)
                else:
                    flat_vals.append(int(max(0, min(255, round(_to_finite_float(px, "pixel"))))))
    else:
        flat_vals = [int(max(0, min(255, round(_to_finite_float(v, "pixel"))))) for v in raw]
    n = len(flat_vals)
    if width <= 0 or height <= 0 or n % (width * height) != 0:
        raise ValueError(f"Invalid camera image size {n} for {width}x{height}")
    channels = n // (width * height)
    mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(channels)
    if mode is None:
        raise ValueError(f"Unsupported camera image channel count: {channels}")
    return Image.frombytes(mode, (width, height), bytes(flat_vals))


def _encode_jpeg(image: Any, image_size: int = 224) -> bytes | None:
    """Encode an RGB/RGBA image (or PyBullet getCameraImage tuple) as JPEG bytes."""
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 0:
        raise ValueError(f"image_size must be a non-negative integer, got {image_size!r}")
    if image is None or image_size == 0:
        return None
    if _is_uint8_bytes(image):
        return bytes(image)
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required to encode camera images. Install with: pip install pillow"
        ) from exc

    # Support PyBullet's getCameraImage(...) tuple: (width, height, rgbPixels, ...)
    if (
        isinstance(image, tuple)
        and len(image) >= 3
        and not isinstance(image[0], bool)
        and isinstance(image[0], int)
        and not isinstance(image[1], bool)
        and isinstance(image[1], int)
    ):
        picture = _image_from_flat_pixels(Image, image[0], image[1], image[2])
    else:
        raw = _coerce_raw(image)
        try:
            import numpy as np
        except ImportError:
            np = None
        if np is not None:
            arr = np.asarray(raw)
            if arr.ndim not in (2, 3):
                raise ValueError(
                    f"Expected HxW or HxWxC camera image, got shape {arr.shape}"
                )
            if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
                raise ValueError(
                    f"Unsupported camera image channel count: {arr.shape[2]}"
                )
            if arr.dtype != np.uint8:
                if not np.isfinite(arr).all():
                    raise ValueError("Camera image contains non-finite values")
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            picture = Image.fromarray(arr)
        else:
            if not isinstance(raw, (list, tuple)) or not raw or not isinstance(raw[0], (list, tuple)):
                raise ValueError("Expected HxW or HxWxC camera image")
            height = len(raw)
            width = len(raw[0])
            picture = _image_from_flat_pixels(Image, width, height, raw)

    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    picture.thumbnail((image_size, image_size))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


def _action_dict(action: Any, *, env_index: int | None = None) -> dict[str, float]:
    raw = _coerce_raw(action)
    if (
        isinstance(raw, (list, tuple))
        and raw
        and isinstance(_coerce_raw(raw[0]), (list, tuple))
    ):
        if env_index is None:
            raise ValueError("env_index is required for batched 2-D action arrays")
        idx = _validate_int_index(env_index, len(raw), "env_index")
        vec = _to_finite_vector(raw[idx], "action")
    else:
        if env_index is not None and (isinstance(env_index, bool) or env_index != 0):
            raise ValueError(f"env_index {env_index!r} out of range for unbatched action")
        vec = _to_finite_vector(raw, "action")
    if not vec:
        raise ValueError("Action vector must not be empty")
    return {f"action_{i}": v for i, v in enumerate(vec)}


# ---------------------------------------------------------------------------
# PyBullet adapter
# ---------------------------------------------------------------------------


def _pybullet_joint_specs(
    client: Any, body_id: int, joint_indices: Any = None
) -> list[tuple[int, str]]:
    num_joints = int(client.getNumJoints(body_id))
    specs: list[tuple[int, str]] = []
    if joint_indices is None:
        candidates = range(num_joints)
        filter_fixed = True
    else:
        candidates = []
        seen: set[int] = set()
        for raw_idx in joint_indices:
            idx = _validate_int_index(raw_idx, num_joints, "joint index")
            if idx in seen:
                raise ValueError(f"Duplicate joint index {idx}")
            seen.add(idx)
            candidates.append(idx)
        filter_fixed = False

    seen_names: set[str] = set()
    for idx in candidates:
        info = client.getJointInfo(body_id, idx)
        joint_type = int(info[2])
        if filter_fixed and joint_type == _PYBULLET_JOINT_FIXED:
            continue
        name = _decode_name(info[1], f"joint_{idx}")
        if name in seen_names:
            raise ValueError(f"Duplicate PyBullet joint name {name!r}")
        seen_names.add(name)
        specs.append((idx, name))
    if not specs:
        raise ValueError("No movable joints found for PyBullet body")
    return specs


def _read_pybullet_snapshot(
    client: Any,
    body_id: int,
    joint_specs: list[tuple[int, str]],
    *,
    include_velocities: bool = True,
    include_base: bool = False,
) -> tuple[dict[str, float], list[float]]:
    indices = [idx for idx, _ in joint_specs]
    joint_states = client.getJointStates(body_id, indices)
    if len(joint_states) != len(joint_specs):
        raise ValueError(
            f"Expected {len(joint_specs)} joint states from PyBullet, got {len(joint_states)}"
        )

    state: dict[str, float] = {}
    positions: list[float] = []
    velocities: list[float] = []
    for (_, name), entry in zip(joint_specs, joint_states):
        pos = _to_finite_float(entry[0], f"{name} position")
        state[name] = pos
        positions.append(pos)
        if include_velocities:
            velocities.append(_to_finite_float(entry[1], f"{name} velocity"))

    if include_velocities:
        for (_, name), vel in zip(joint_specs, velocities):
            state[f"{name} velocity"] = vel

    if include_base:
        base_pos, base_orn = client.getBasePositionAndOrientation(body_id)
        bpos = _to_finite_vector(base_pos, "base position")
        born = _to_finite_vector(base_orn, "base orientation")
        if len(bpos) != 3 or len(born) != 4:
            raise ValueError(
                f"Expected base pose (3, 4), got ({len(bpos)}, {len(born)})"
            )
        state["base_x"], state["base_y"], state["base_z"] = bpos
        state["base_qx"], state["base_qy"], state["base_qz"], state["base_qw"] = born
        # MuJoCo free joints store quaternions as (w, x, y, z); PyBullet uses (x, y, z, w).
        qpos = [bpos[0], bpos[1], bpos[2], born[3], born[0], born[1], born[2], *positions]
    else:
        qpos = positions
    return state, qpos


def _pybullet_dt(client: Any, dt: Any = None) -> float:
    if dt is not None:
        return _validate_positive_dt(dt, "dt")
    params = client.getPhysicsEngineParameters()
    if not isinstance(params, Mapping) or "fixedTimeStep" not in params:
        raise ValueError(
            "PyBullet getPhysicsEngineParameters() missing 'fixedTimeStep'; pass dt explicitly"
        )
    return _validate_positive_dt(params["fixedTimeStep"], "fixedTimeStep")


def _capture_pybullet_camera(client: Any, camera: Any) -> Any:
    if camera is None:
        return None
    if callable(camera):
        return camera(client)
    if isinstance(camera, Mapping):
        return client.getCameraImage(**camera)
    raise TypeError(
        f"Expected camera to be a dict of getCameraImage kwargs, a callable, or None, got {type(camera).__name__}"
    )


def _unpack_step_result(result: Any) -> tuple[Any, float, bool, bool]:
    if not isinstance(result, tuple):
        raise ValueError(
            f"Expected step_fn(action) to return a 3-, 4-, or 5-tuple, got {type(result).__name__}"
        )
    if len(result) == 3:
        nxt, reward, done = result
        return nxt, _to_finite_float(reward, "reward"), bool(done), False
    if len(result) == 4:
        nxt, reward, done, _info = result
        return nxt, _to_finite_float(reward, "reward"), bool(done), False
    if len(result) == 5:
        nxt, reward, terminated, truncated, _info = result
        return nxt, _to_finite_float(reward, "reward"), bool(terminated), bool(truncated)
    raise ValueError(
        f"Expected step_fn(action) to return a 3-, 4-, or 5-tuple, got length {len(result)}"
    )


def pybullet_sample(
    run: Run,
    client: Any,
    body_id: int,
    action: Any,
    reward: float | None = None,
    *,
    joint_indices: Any = None,
    include_velocities: bool = True,
    include_base: bool = False,
    image: Any = None,
    image_size: int = 224,
) -> Run:
    """Log one PyBullet simulation step before applying the action."""
    specs = _pybullet_joint_specs(client, body_id, joint_indices)
    state, _ = _read_pybullet_snapshot(
        client,
        body_id,
        specs,
        include_velocities=include_velocities,
        include_base=include_base,
    )
    act = _action_dict(action)
    rew = None if reward is None else _to_finite_float(reward, "reward")
    jpeg = _encode_jpeg(image, image_size)
    run.log(state, act, reward=rew, jpeg=jpeg)
    return run


def pybullet_attach_model(
    run: Run,
    model_path: Any,
    qpos_rows: Any,
    *,
    action_unit: str | None = None,
) -> Run:
    """Attach URDF/MJCF 3D geometry and per-frame motion to a PyBullet run."""
    path = _require_model_path(model_path)
    return attach_model(run, path, qpos_rows, action_unit=action_unit)


def record_pybullet(
    client: Any,
    body_id: int,
    step_fn: Any,
    predict: Any,
    name: str,
    seed: int = 0,
    *,
    steps: int = 200,
    obs_fn: Any = None,
    model_path: Any = None,
    joint_indices: Any = None,
    include_velocities: bool = True,
    include_base: bool = False,
    camera: Any = None,
    image_size: int = 224,
    attach_model: bool = False,
    dt: float | None = None,
    source: str = "PyBullet",
) -> Run:
    """Record a single-environment PyBullet episode using ``step_fn(action)``.

    Reads ``dt`` from ``client.getPhysicsEngineParameters()["fixedTimeStep"]``
    unless overridden explicitly. ``step_fn(action)`` may return a Gymnasium
    5-tuple ``(obs, reward, terminated, truncated, info)`` or a classic
    ``(obs, reward, done[, info])`` tuple.

    Each step, ``predict`` receives ``obs_fn(client, body_id)`` when given,
    otherwise the recorded joint state values in signal order, matching
    ``record_genesis``. The observation returned by ``step_fn`` is ignored so
    the policy sees the same kind of input on every step.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
    if attach_model:
        _require_model_path(model_path)
    step_dt = _pybullet_dt(client, dt)
    specs = _pybullet_joint_specs(client, body_id, joint_indices)

    run = Run(name, source)
    run.dt = step_dt
    qpos_rows: list[list[float]] = []

    outcome = "Time limit"
    for _ in range(steps):
        state, qpos = _read_pybullet_snapshot(
            client,
            body_id,
            specs,
            include_velocities=include_velocities,
            include_base=include_base,
        )
        obs = obs_fn(client, body_id) if obs_fn is not None else list(state.values())
        frame = _capture_pybullet_camera(client, camera)
        jpeg = _encode_jpeg(frame, image_size)
        action = predict(obs)
        act = _action_dict(action)
        _, reward, terminated, truncated = _unpack_step_result(step_fn(action))
        run.log(state, act, reward=reward, jpeg=jpeg)
        qpos_rows.append(qpos)
        if terminated:
            outcome = "Terminated"
            break
        if truncated:
            outcome = "Time limit"
            break

    run.outcome = outcome
    if attach_model and run.frames:
        pybullet_attach_model(run, model_path, qpos_rows)
    return run


# ---------------------------------------------------------------------------
# Genesis adapter
# ---------------------------------------------------------------------------


def _is_fixed_genesis_joint(joint: Any) -> bool:
    n_dofs = getattr(joint, "n_dofs", None)
    if n_dofs is not None and not isinstance(n_dofs, bool):
        try:
            if int(n_dofs) == 0:
                return True
        except (TypeError, ValueError):
            pass
    jtype = getattr(joint, "type", None)
    if jtype is not None:
        tname = getattr(jtype, "name", None)
        if isinstance(tname, str) and tname.upper().endswith("FIXED"):
            return True
        if isinstance(jtype, str) and jtype.upper().endswith("FIXED"):
            return True
    return False


def _genesis_joint_names(entity: Any, n_dofs: int) -> list[str]:
    joints = getattr(entity, "joints", None)
    if not joints:
        return [f"dof_{i}" for i in range(n_dofs)]

    names: list[str] = []
    seen: set[str] = set()
    for idx, joint in enumerate(joints):
        if _is_fixed_genesis_joint(joint):
            continue
        base = _decode_name(getattr(joint, "name", None), f"joint_{idx}")
        k_dofs = getattr(joint, "n_dofs", None)
        if k_dofs is not None and not isinstance(k_dofs, bool):
            count = int(k_dofs)
        else:
            count = 1
        if count <= 0:
            continue
        parts = [base] if count == 1 else [f"{base}_{k}" for k in range(count)]
        for part in parts:
            if part in seen:
                raise ValueError(f"Duplicate Genesis joint name {part!r}")
            seen.add(part)
            names.append(part)

    if not names:
        return [f"dof_{i}" for i in range(n_dofs)]
    if len(names) != n_dofs:
        raise ValueError(
            f"Expected {n_dofs} DOF names from entity.joints, got {len(names)}"
        )
    return names


def _select_genesis_row(raw: Any, env_index: int | None, label: str) -> list[float]:
    data = _coerce_raw(raw)
    if (
        isinstance(data, (list, tuple))
        and data
        and isinstance(_coerce_raw(data[0]), (list, tuple))
    ):
        if env_index is None:
            raise ValueError(f"env_index is required for batched 2-D {label}")
        idx = _validate_int_index(env_index, len(data), "env_index")
        return _to_finite_vector(data[idx], label)
    if env_index is not None and (isinstance(env_index, bool) or env_index != 0):
        raise ValueError(f"env_index {env_index!r} out of range for unbatched {label}")
    return _to_finite_vector(data, label)


def _read_genesis_snapshot(
    entity: Any,
    *,
    env_index: int | None = None,
    include_velocities: bool = True,
) -> tuple[dict[str, float], list[float]]:
    pos = _select_genesis_row(entity.get_dofs_position(), env_index, "DOF positions")
    if not pos:
        raise ValueError("Genesis entity reported zero DOFs")
    names = _genesis_joint_names(entity, len(pos))
    state = dict(zip(names, pos))
    if include_velocities:
        vel = _select_genesis_row(entity.get_dofs_velocity(), env_index, "DOF velocities")
        if len(vel) != len(pos):
            raise ValueError(
                f"DOF velocity length {len(vel)} does not match position length {len(pos)}"
            )
        for name, v in zip(names, vel):
            state[f"{name} velocity"] = v
    return state, pos


def _read_genesis_batch(
    entity: Any,
    num_envs: int,
    *,
    include_velocities: bool = True,
) -> tuple[list[str], list[list[float]], list[list[float]] | None]:
    raw_pos = _coerce_raw(entity.get_dofs_position())
    if (
        isinstance(raw_pos, (list, tuple))
        and raw_pos
        and isinstance(_coerce_raw(raw_pos[0]), (list, tuple))
    ):
        pos_rows = _to_finite_matrix(raw_pos, "DOF positions")
    else:
        pos_rows = [_to_finite_vector(raw_pos, "DOF positions")]
    if len(pos_rows) != num_envs:
        raise ValueError(
            f"Expected {num_envs} Genesis environments for DOF positions, got {len(pos_rows)}"
        )
    n_dofs = len(pos_rows[0])
    if n_dofs == 0:
        raise ValueError("Genesis entity reported zero DOFs")
    names = _genesis_joint_names(entity, n_dofs)

    vel_rows: list[list[float]] | None = None
    if include_velocities:
        raw_vel = _coerce_raw(entity.get_dofs_velocity())
        if (
            isinstance(raw_vel, (list, tuple))
            and raw_vel
            and isinstance(_coerce_raw(raw_vel[0]), (list, tuple))
        ):
            vel_rows = _to_finite_matrix(raw_vel, "DOF velocities")
        else:
            vel_rows = [_to_finite_vector(raw_vel, "DOF velocities")]
        if len(vel_rows) != num_envs or len(vel_rows[0]) != n_dofs:
            raise ValueError(
                f"DOF velocities shape ({len(vel_rows)}, {len(vel_rows[0])}) "
                f"does not match positions shape ({num_envs}, {n_dofs})"
            )
    return names, pos_rows, vel_rows


def _genesis_dt(scene: Any, dt: Any = None) -> float:
    if dt is not None:
        return _validate_positive_dt(dt, "dt")
    sim_options = getattr(scene, "sim_options", None)
    if sim_options is None or not hasattr(sim_options, "dt"):
        raise ValueError("Genesis scene.sim_options.dt is missing; pass dt explicitly")
    return _validate_positive_dt(sim_options.dt, "scene.sim_options.dt")


def _apply_genesis_control(
    scene: Any,
    entity: Any,
    action: Any,
    control_mode: str,
    step_fn: Any,
) -> None:
    if step_fn is not None:
        step_fn(action)
        return
    if control_mode == "position":
        entity.control_dofs_position(action)
    elif control_mode == "force":
        entity.control_dofs_force(action)
    else:
        raise ValueError(
            f"Unsupported control_mode {control_mode!r}; expected 'position' or 'force'"
        )
    scene.step()


def genesis_sample(
    run: Run,
    entity: Any,
    action: Any,
    reward: float | None = None,
    *,
    env_index: int | None = None,
    include_velocities: bool = True,
    image: Any = None,
    image_size: int = 224,
) -> Run:
    """Log one Genesis simulation step before advancing the scene."""
    state, _ = _read_genesis_snapshot(
        entity, env_index=env_index, include_velocities=include_velocities
    )
    act = _action_dict(action, env_index=env_index)
    rew = None if reward is None else _to_finite_float(reward, "reward")
    jpeg = _encode_jpeg(image, image_size)
    run.log(state, act, reward=rew, jpeg=jpeg)
    return run


def genesis_attach_model(
    run: Run,
    model_path: Any,
    qpos_rows: Any,
    *,
    action_unit: str | None = None,
) -> Run:
    """Attach URDF/MJCF 3D geometry and per-frame motion to a Genesis run."""
    path = _require_model_path(model_path)
    return attach_model(run, path, qpos_rows, action_unit=action_unit)


def record_genesis(
    scene: Any,
    entity: Any,
    predict: Any,
    name: str,
    seed: int = 0,
    *,
    steps: int = 200,
    model_path: Any = None,
    obs_fn: Any = None,
    reward_fn: Any = None,
    done_fn: Any = None,
    env_index: int | None = None,
    include_velocities: bool = True,
    attach_model: bool = False,
    control_mode: str = "position",
    step_fn: Any = None,
    dt: float | None = None,
    source: str = "Genesis",
) -> Run:
    """Record a single Genesis rollout driven by ``entity`` and ``scene``."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
    if attach_model:
        _require_model_path(model_path)
    if step_fn is None and control_mode not in ("position", "force"):
        raise ValueError(
            f"Unsupported control_mode {control_mode!r}; expected 'position' or 'force'"
        )
    step_dt = _genesis_dt(scene, dt)

    run = Run(name, source)
    run.dt = step_dt
    qpos_rows: list[list[float]] = []
    outcome = "Time limit"

    for _ in range(steps):
        state, qpos = _read_genesis_snapshot(
            entity, env_index=env_index, include_velocities=include_velocities
        )
        obs = obs_fn(entity) if obs_fn is not None else list(state.values())
        action = predict(obs)
        act = _action_dict(action, env_index=env_index)
        _apply_genesis_control(scene, entity, action, control_mode, step_fn)
        rew = _to_finite_float(reward_fn(entity, action), "reward") if reward_fn is not None else None
        done = bool(done_fn(entity)) if done_fn is not None else False
        run.log(state, act, reward=rew)
        qpos_rows.append(qpos)
        if done:
            outcome = "Terminated"
            break

    run.outcome = outcome
    if attach_model and run.frames:
        genesis_attach_model(run, model_path, qpos_rows)
    return run


def _coerce_batch_actions(actions: Any, num_envs: int) -> list[dict[str, float]]:
    raw = _coerce_raw(actions)
    if (
        isinstance(raw, (list, tuple))
        and raw
        and isinstance(_coerce_raw(raw[0]), (list, tuple))
    ):
        rows = _to_finite_matrix(raw, "actions")
    else:
        vec = _to_finite_vector(raw, "actions")
        if len(vec) != num_envs:
            raise ValueError(f"Expected {num_envs} batched actions, got {len(vec)}")
        rows = [[v] for v in vec]
    if len(rows) != num_envs:
        raise ValueError(f"Expected {num_envs} batched actions, got {len(rows)}")
    if not rows[0]:
        raise ValueError("Action vector must not be empty")
    return [{f"action_{j}": v for j, v in enumerate(row)} for row in rows]


def _coerce_batch_rewards(rewards: Any, num_envs: int) -> list[float]:
    vals = _to_finite_vector(rewards, "rewards")
    if len(vals) != num_envs:
        raise ValueError(f"Expected {num_envs} rewards, got {len(vals)}")
    return vals


def _coerce_batch_flags(flags: Any, num_envs: int, label: str) -> list[bool]:
    raw = _coerce_raw(flags)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Expected sequence of {num_envs} {label} flags")
    if len(raw) != num_envs:
        raise ValueError(f"Expected {num_envs} {label} flags, got {len(raw)}")
    return [bool(_coerce_raw(item)) for item in raw]


def record_genesis_batch(
    scene: Any,
    entity: Any,
    predict: Any,
    names: str | list[str] | tuple[str, ...],
    seeds: Any,
    *,
    steps: int = 200,
    obs_fn: Any = None,
    reward_fn: Any = None,
    done_fn: Any = None,
    include_velocities: bool = True,
    model_path: Any = None,
    attach_model: bool = False,
    control_mode: str = "position",
    step_fn: Any = None,
    dt: float | None = None,
    source: str = "Genesis",
) -> dict[int, Run]:
    """Record parallel Genesis environments into one Run per seed via BatchedRecorder."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
    if attach_model:
        _require_model_path(model_path)
    if step_fn is None and control_mode not in ("position", "force"):
        raise ValueError(
            f"Unsupported control_mode {control_mode!r}; expected 'position' or 'force'"
        )
    step_dt = _genesis_dt(scene, dt)
    validated_seeds = _validate_seeds(seeds)
    num_envs = len(validated_seeds)

    if isinstance(names, str):
        recorder_name = names
        run_names = [names] * num_envs
    else:
        run_names = list(names)
        if len(run_names) != num_envs or not all(
            isinstance(n, str) and n for n in run_names
        ):
            raise ValueError(
                f"Expected a policy name or {num_envs} non-empty run names"
            )
        recorder_name = run_names[0]

    recorder = BatchedRecorder(recorder_name, validated_seeds, source=source)
    for run_name, seed in zip(run_names, validated_seeds):
        recorder.runs[seed].name = run_name
        recorder.runs[seed].dt = step_dt

    qpos_history: list[list[list[float]]] = [[] for _ in range(num_envs)]

    for _ in range(steps):
        if recorder.all_done:
            break
        joint_names, pos_rows, vel_rows = _read_genesis_batch(
            entity, num_envs, include_velocities=include_velocities
        )
        states: list[dict[str, float]] = []
        default_obs: list[list[float]] = []
        for i in range(num_envs):
            row_state = dict(zip(joint_names, pos_rows[i]))
            if vel_rows is not None:
                for jname, v in zip(joint_names, vel_rows[i]):
                    row_state[f"{jname} velocity"] = v
            states.append(row_state)
            default_obs.append(list(row_state.values()))

        obs = obs_fn(entity) if obs_fn is not None else default_obs
        actions = predict(obs)
        action_dicts = _coerce_batch_actions(actions, num_envs)
        _apply_genesis_control(scene, entity, actions, control_mode, step_fn)

        rewards = (
            _coerce_batch_rewards(reward_fn(entity, actions), num_envs)
            if reward_fn is not None
            else None
        )
        dones = None
        truncated = None
        if done_fn is not None:
            done_out = done_fn(entity)
            if isinstance(done_out, tuple) and len(done_out) == 2:
                dones = _coerce_batch_flags(done_out[0], num_envs, "done")
                truncated = _coerce_batch_flags(done_out[1], num_envs, "truncated")
            else:
                dones = _coerce_batch_flags(done_out, num_envs, "done")

        active_before = recorder.done
        recorder.log(
            states,
            action_dicts,
            rewards=rewards,
            dones=dones,
            truncated=truncated,
        )
        for i in range(num_envs):
            if not active_before[i]:
                qpos_history[i].append(pos_rows[i])

    for i, seed in enumerate(validated_seeds):
        run = recorder.runs[seed]
        if not recorder.done[i]:
            run.outcome = "Time limit"
        if attach_model and run.frames:
            genesis_attach_model(run, model_path, qpos_history[i])

    return recorder.runs


__all__ = [
    "pybullet_sample",
    "record_pybullet",
    "pybullet_attach_model",
    "genesis_sample",
    "record_genesis",
    "record_genesis_batch",
    "genesis_attach_model",
]
