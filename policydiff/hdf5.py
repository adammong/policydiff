"""Load demonstrations and rollouts from robomimic, LIBERO and ALOHA HDF5 files.

Auto-detects two common robotics HDF5 layouts:

- **robomimic / LIBERO**: ``data/demo_<N>/obs/*`` (numeric 1D/2D low-dim vectors,
  skipping camera/uint8 tensors), ``data/demo_<N>/actions``, optional ``rewards``.
  When ``dt`` is omitted, infers the interval from ``data.attrs["env_args"]``
  (``control_freq``).
- **ALOHA**: ``/observations/qpos``, optional ``/observations/qvel`` and
  ``/observations/effort``, ``/action``, optional ``/rewards``. Uses explicit
  ``dt`` or file attributes ``dt`` / ``fps`` / ``control_freq``.
"""

from collections.abc import Sequence
import json
import math
from pathlib import Path
import re

from .recorder import Run

ALOHA_OBS_ORDER = ("qpos", "qvel", "effort")


def _import_h5py():
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        raise ValueError(
            "HDF5 support requires h5py and numpy. Install with: pip install 'policydiff[hdf5]'"
        ) from exc
    return h5py, np


def _natural_key(name: str):
    return [(0, int(part)) if part.isdigit() else (1, part) for part in re.split(r"(\d+)", name)]


def _open_hdf5(path: str | Path, h5py):
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Missing HDF5 file: {file_path}")
    try:
        return h5py.File(file_path, "r")
    except OSError as exc:
        raise ValueError(f"Cannot read HDF5 file {file_path}: {exc}") from exc


def _detect_layout(root, h5py, action_key: str | None = None) -> str:
    if "data" in root and isinstance(root["data"], h5py.Group):
        return "robomimic"
    if "observations" in root and isinstance(root["observations"], h5py.Group):
        if action_key is not None:
            if action_key in root:
                return "aloha"
        elif "action" in root or "actions" in root:
            return "aloha"
    raise ValueError(
        "Unrecognized HDF5 layout: expected robomimic/LIBERO ('data/demo_*') "
        "or ALOHA ('/observations' and '/action')"
    )


def _robomimic_episodes(data_group, h5py) -> list[str]:
    names = [k for k, v in data_group.items() if isinstance(v, h5py.Group)]
    return sorted(names, key=_natural_key)


def _validate_positive(value, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive finite number")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return num


def _scalar_attr(value, np):
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    return value


def _dt_from_env_args(raw) -> float | None:
    if isinstance(raw, bytes):
        raw = raw.decode("utf8")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in env_args attribute: {exc}") from exc
    elif isinstance(raw, dict):
        parsed = raw
    else:
        return None
    if not isinstance(parsed, dict):
        return None

    env_kwargs = parsed.get("env_kwargs")
    containers = [parsed]
    if isinstance(env_kwargs, dict):
        containers.append(env_kwargs)

    for container in containers:
        if "control_freq" in container and container["control_freq"] is not None:
            return 1.0 / _validate_positive(container["control_freq"], "control_freq")
        if "dt" in container and container["dt"] is not None:
            return _validate_positive(container["dt"], "dt")
        if "fps" in container and container["fps"] is not None:
            return 1.0 / _validate_positive(container["fps"], "fps")
    return None


def _dt_from_attrs(groups, np) -> float | None:
    for group in groups:
        attrs = group.attrs
        if "dt" in attrs:
            return _validate_positive(_scalar_attr(attrs["dt"], np), "dt")
        if "fps" in attrs:
            return 1.0 / _validate_positive(_scalar_attr(attrs["fps"], np), "fps")
        if "control_freq" in attrs:
            return 1.0 / _validate_positive(_scalar_attr(attrs["control_freq"], np), "control_freq")
    return None


def _require_finite_array(arr, label: str, np) -> None:
    if np.isfinite(arr).all():
        return
    index = tuple(int(i) for i in np.argwhere(~np.isfinite(arr))[0])
    frame = index[0] if index else 0
    column = f", column {index[1]}" if len(index) > 1 else ""
    value = arr[index]
    raise ValueError(
        f"Non-finite value {value!r} in {label} at frame {frame}{column}; "
        "remove or interpolate NaN/Inf before ingestion"
    )


def _resolve_dt(explicit_dt, layout: str, root, episode_group, np) -> float:
    if explicit_dt is not None:
        return _validate_positive(explicit_dt, "dt")

    if layout == "robomimic":
        for group in (episode_group, root["data"], root):
            if "env_args" in group.attrs:
                inferred = _dt_from_env_args(_scalar_attr(group.attrs["env_args"], np))
                if inferred is not None:
                    return inferred
        inferred = _dt_from_attrs((episode_group, root["data"], root), np)
        if inferred is not None:
            return inferred
        raise ValueError(
            "Cannot determine timestep (dt) from HDF5 env_args/attributes; pass dt=... explicitly"
        )

    inferred = _dt_from_attrs((root, root["observations"]), np)
    if inferred is not None:
        return inferred
    raise ValueError(
        "Cannot determine timestep (dt) from ALOHA HDF5 attributes ('dt', 'fps', or 'control_freq'); "
        "pass dt=... explicitly"
    )


def _is_lowdim_dataset(obj, h5py, np, *, allow_uint8_1d: bool = False) -> bool:
    if not isinstance(obj, h5py.Dataset):
        return False
    if obj.ndim not in (1, 2):
        return False
    if obj.ndim == 2 and obj.shape[1] == 0:
        return False
    if obj.dtype == np.uint8:
        return bool(allow_uint8_1d and obj.ndim == 1)
    return obj.dtype.kind in ("f", "i", "u", "b")


def _select_obs_keys(
    obs_group,
    layout: str,
    obs_keys: Sequence[str] | None,
    h5py,
    np,
) -> list[str]:
    if obs_keys is not None:
        keys = [obs_keys] if isinstance(obs_keys, str) else list(obs_keys)
        if not keys:
            raise ValueError("obs_keys must not be empty")
        seen = set()
        for key in keys:
            if key in seen:
                raise ValueError(f"Duplicate observation key {key!r}")
            seen.add(key)
            if key not in obs_group:
                raise ValueError(f"Observation key {key!r} not found")
            if not _is_lowdim_dataset(
                obs_group[key], h5py, np, allow_uint8_1d=True
            ):
                raise ValueError(
                    f"Observation key {key!r} is not a 1D/2D numeric low-dim dataset"
                )
        return keys

    if layout == "aloha":
        ordered = [
            k
            for k in ALOHA_OBS_ORDER
            if k in obs_group and _is_lowdim_dataset(obs_group[k], h5py, np)
        ]
        extras = [
            k
            for k in sorted(obs_group.keys())
            if k not in ordered and _is_lowdim_dataset(obs_group[k], h5py, np)
        ]
        selected = ordered + extras
    else:
        selected = [
            k for k in sorted(obs_group.keys()) if _is_lowdim_dataset(obs_group[k], h5py, np)
        ]

    if not selected:
        raise ValueError("No numeric low-dimensional observation datasets found")
    return selected


def _resolve_demo(root, layout: str, demo: str | int | None, h5py):
    if layout == "aloha":
        if demo is None or demo == "/":
            return root
        raise ValueError(
            f"ALOHA HDF5 files store a single episode at '/'; got demo={demo!r}"
        )

    data_group = root["data"]
    episodes = _robomimic_episodes(data_group, h5py)
    if not episodes:
        raise ValueError("No demo episodes found under 'data'")

    if demo is None:
        return data_group[episodes[0]]
    if isinstance(demo, bool):
        raise ValueError("demo must be an episode name or integer index")
    if isinstance(demo, int):
        candidate = f"demo_{demo}"
        if candidate in episodes:
            return data_group[candidate]
        if str(demo) in episodes:
            return data_group[str(demo)]
        raise ValueError(
            f"Demo {demo!r} not found; available: {', '.join(episodes[:10])}"
        )
    if isinstance(demo, str):
        if demo in episodes:
            return data_group[demo]
        raise ValueError(
            f"Demo {demo!r} not found; available: {', '.join(episodes[:10])}"
        )
    raise ValueError("demo must be an episode name or integer index")


def hdf5_episodes(path: str | Path) -> list[str]:
    """List episode keys available in a robomimic, LIBERO or ALOHA HDF5 file."""
    h5py, _ = _import_h5py()
    with _open_hdf5(path, h5py) as root:
        layout = _detect_layout(root, h5py)
        if layout == "robomimic":
            return _robomimic_episodes(root["data"], h5py)
        return ["/"]


def hdf5(
    path: str | Path,
    name: str,
    *,
    demo: str | int | None = None,
    dt: float | None = None,
    obs_keys: Sequence[str] | None = None,
    action_key: str | None = None,
    source: str = "Hardware",
) -> tuple[Run, float]:
    """Read one episode from a robomimic, LIBERO or ALOHA HDF5 file.

    Returns ``(Run, dt)`` with low-dimensional numeric observations mapped to
    state signals and actions mapped to ``Action <i>``. Image and uint8 camera
    tensors are skipped.
    """
    h5py, np = _import_h5py()
    with _open_hdf5(path, h5py) as root:
        layout = _detect_layout(root, h5py, action_key=action_key)
        episode_group = _resolve_demo(root, layout, demo, h5py)
        resolved_dt = _resolve_dt(dt, layout, root, episode_group, np)

        obs_group_name = "obs" if layout == "robomimic" else "observations"
        if obs_group_name not in episode_group or not isinstance(
            episode_group[obs_group_name], h5py.Group
        ):
            raise ValueError(f"Missing '{obs_group_name}' group in episode")
        obs_group = episode_group[obs_group_name]

        if action_key is not None:
            resolved_action_key = action_key
        elif layout == "robomimic":
            resolved_action_key = "actions"
        else:
            resolved_action_key = "action" if "action" in episode_group else "actions"

        if resolved_action_key not in episode_group:
            raise ValueError(f"Missing action dataset {resolved_action_key!r}")
        action_ds = episode_group[resolved_action_key]
        if not _is_lowdim_dataset(action_ds, h5py, np):
            raise ValueError(
                f"Action dataset {resolved_action_key!r} must be a 1D/2D numeric array"
            )

        selected_obs = _select_obs_keys(obs_group, layout, obs_keys, h5py, np)

        action_arr = np.asarray(action_ds[()], dtype=np.float64)
        _require_finite_array(action_arr, f"action dataset {resolved_action_key!r}", np)
        num_steps = action_arr.shape[0]
        if num_steps == 0:
            raise ValueError("Episode contains no frames")
        if action_arr.ndim == 1:
            action_arr = action_arr[:, None]
        action_cols = [f"Action {i}" for i in range(action_arr.shape[1])]

        obs_columns: list[tuple[str, list[float]]] = []
        seen_signal_names: set[str] = set()
        for key in selected_obs:
            arr = np.asarray(obs_group[key][()], dtype=np.float64)
            if arr.shape[0] != num_steps:
                raise ValueError(
                    f"Observation {key!r} has {arr.shape[0]} frames, expected {num_steps}"
                )
            _require_finite_array(arr, f"observation {key!r}", np)
            if arr.ndim == 1:
                col_names = [key]
                values = [arr.tolist()]
            else:
                col_names = [f"{key} {i}" for i in range(arr.shape[1])]
                values = [arr[:, i].tolist() for i in range(arr.shape[1])]
            for col_name, col_vals in zip(col_names, values):
                if col_name in seen_signal_names:
                    raise ValueError(f"Duplicate state signal name {col_name!r}")
                seen_signal_names.add(col_name)
                obs_columns.append((col_name, col_vals))

        rewards_key = (
            "rewards"
            if "rewards" in episode_group
            else ("reward" if "reward" in episode_group else None)
        )
        if rewards_key is not None:
            rew_ds = episode_group[rewards_key]
            if not isinstance(rew_ds, h5py.Dataset) or rew_ds.dtype.kind not in ("f", "i", "u", "b"):
                raise ValueError(f"Rewards dataset {rewards_key!r} must be numeric")
            rew_arr = np.asarray(rew_ds[()], dtype=np.float64)
            if rew_arr.ndim == 2 and rew_arr.shape[1] == 1:
                rew_arr = rew_arr[:, 0]
            if rew_arr.ndim != 1 or rew_arr.shape[0] != num_steps:
                raise ValueError(
                    f"Rewards dataset {rewards_key!r} must have shape ({num_steps},) or ({num_steps}, 1)"
                )
            _require_finite_array(rew_arr, f"rewards dataset {rewards_key!r}", np)
            rewards = rew_arr.tolist()
        else:
            rewards = [None] * num_steps

        action_rows = action_arr.tolist()

    run = Run(name, source)
    for t in range(num_steps):
        state = {col_name: col_vals[t] for col_name, col_vals in obs_columns}
        action = dict(zip(action_cols, action_rows[t]))
        run.log(state, action, rewards[t])
    return run, resolved_dt
