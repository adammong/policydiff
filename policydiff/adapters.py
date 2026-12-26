"""Adapter protocol, registry, field mapping, and optional format integrations.

All paired runs must share signal definitions and sampling interval.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import math
import pickle
import zipfile
import operator
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from .artifacts import validate
from .hdf5 import hdf5, hdf5_episodes
from .onnx_runner import OnnxRunner, onnx_runner, onnx_same_input
from .recorder import (
    BatchedRecorder,
    Run,
    _tolist,
    episode as _build_episode,
    pair_runs,
    record_gym,
    record_vector_gym,
)
from .robosuite_adapter import (
    record_robosuite,
    robosuite_attach_model,
    robosuite_sample,
)
from .tabular import (
    DEFAULT_DT_ABS_TOL,
    DEFAULT_DT_TOL,
    _check_dt_range,
    _dt_close,
    _make_resampling_meta,
    _snap_dt_to_fps,
    _validate_dt_tol,
    _validate_fps,
    resample_samples,
)
from .ros_commands import COMMAND_WORDS
from .rosbags_adapter import ros1_bag, ros2_db3, rosbag
from .runners import (
    CallableRunner,
    HopperActorRunner,
    PolicyRunner,
    SB3Runner,
    as_runner,
    evaluate_runners,
    same_input_actions,
)
from .ros_topics import open_mcap, ros2_mcap_topics

_MCAP_MAGIC = b"\x89MCAP0\r\n"
_PARQUET_MAGIC = b"PAR1"
_GZIP_MAGIC = b"\x1f\x8b"
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_SQLITE_MAGIC = b"SQLite format 3\x00"
_ROSBAG_MAGIC = b"#ROSBAG V"
_HOPPER_STATE = (
    "height",
    "pitch",
    "hip",
    "knee",
    "ankle",
    "x velocity",
    "z velocity",
    "pitch rate",
    "hip rate",
    "knee rate",
    "ankle rate",
)
_HOPPER_ACTION = ("hip", "knee", "ankle")


class MissingExtraError(ImportError):
    """Raised when an adapter or config format requires an uninstalled optional extra."""

    def __init__(self, extra: str, purpose: str | None = None):
        self.extra = extra
        hint = f"pip install 'policydiff[{extra}]'"
        detail = f" for {purpose}" if purpose else ""
        super().__init__(f"Missing optional dependency{detail}. Install with: {hint}")


def _require_extra(module: str, extra: str, purpose: str | None = None):
    """Import an optional dependency or raise MissingExtraError with an install hint."""
    try:
        top = module.split(".", 1)[0]
        if top != module:
            __import__(top)
        return __import__(module, fromlist=["_"])
    except ImportError as exc:
        raise MissingExtraError(extra, purpose) from exc


def _try_import(module: str):
    """Import an optional module, returning None if unavailable."""
    try:
        top = module.split(".", 1)[0]
        if top != module:
            __import__(top)
        return __import__(module, fromlist=["_"])
    except ImportError:
        return None


@dataclass
class EpisodeRef:
    """Identifies one episode (or run) within a recording file or directory."""

    id: str | int
    task: str = "Robot"
    seed: int = 0
    name: str | None = None
    source: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UnitSpec:
    """Unit label suffix and/or numeric scale factor applied to a signal."""

    unit: str | None = None
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.unit is not None and (
            not isinstance(self.unit, str) or not self.unit.strip()
        ):
            raise ValueError("Unit label must be a non-empty string")
        if (
            isinstance(self.scale, bool)
            or not isinstance(self.scale, (int, float))
            or not math.isfinite(self.scale)
        ):
            raise ValueError(f"Unit scale must be a finite number, got {self.scale!r}")

    def format_label(self, name: str) -> str:
        if not self.unit:
            return name
        suffix = f" ({self.unit})"
        return name if name.endswith(suffix) else f"{name}{suffix}"

    def convert(self, value: float) -> float:
        return float(value) * float(self.scale)


def _parse_unit_spec(value: Any) -> UnitSpec:
    if isinstance(value, UnitSpec):
        return value
    if isinstance(value, str):
        return UnitSpec(unit=value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return UnitSpec(scale=float(value))
    if isinstance(value, dict):
        unknown = set(value) - {"unit", "scale"}
        if unknown:
            raise ValueError(
                f"Unknown unit spec keys: {', '.join(sorted(unknown))}"
            )
        if not value:
            raise ValueError("Unit spec mapping must include 'unit' and/or 'scale'")
        return UnitSpec(unit=value.get("unit"), scale=value.get("scale", 1.0))
    raise ValueError(f"Invalid unit specification: {value!r}")


def _normalize_field_list(value: Any, label: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"Mapping {label!r} must be a non-empty string or list of strings")
    return list(value)


@dataclass
class FieldMapping:
    """Shared field-mapping configuration for recording adapters.

    Controls which source fields map to ``state`` and ``action``, signal
    ``renames``, and ``units`` (label suffixes and/or numeric scale factors).
    """

    state: list[str] | None = None
    action: list[str] | None = None
    renames: dict[str, str] = field(default_factory=dict)
    units: dict[str, UnitSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.state = _normalize_field_list(self.state, "state")
        self.action = _normalize_field_list(self.action, "action")
        if not isinstance(self.renames, dict) or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v
            for k, v in self.renames.items()
        ):
            raise ValueError("Mapping 'renames' must map non-empty strings to non-empty strings")
        self.renames = dict(self.renames)
        if not isinstance(self.units, dict):
            raise ValueError("Mapping 'units' must be a mapping of signal names to unit specs")
        parsed_units: dict[str, UnitSpec] = {}
        for k, v in self.units.items():
            if not isinstance(k, str) or not k:
                raise ValueError("Mapping 'units' keys must be non-empty strings")
            parsed_units[k] = _parse_unit_spec(v)
        self.units = parsed_units

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FieldMapping:
        if not isinstance(data, dict):
            raise ValueError("Field mapping must be a JSON/YAML object")
        unknown = set(data) - {"state", "action", "renames", "units"}
        if unknown:
            raise ValueError(
                f"Unknown field-mapping keys: {', '.join(sorted(unknown))}"
            )
        return cls(
            state=data.get("state"),
            action=data.get("action"),
            renames=data.get("renames") or {},
            units=data.get("units") or {},
        )

    @classmethod
    def from_file(cls, path: str | Path) -> FieldMapping:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing mapping file {p}")
        text = p.read_text(encoding="utf8")
        ext = p.suffix.lower()
        if ext == ".json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {p}: {exc}") from exc
        elif ext in (".yaml", ".yml"):
            yaml = _require_extra("yaml", "yaml", "YAML field-mapping files")
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {p}: {exc}") from exc
        else:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Unsupported mapping file extension {ext!r}; use .json, .yaml, or .yml"
                ) from exc
        return cls.from_dict(data)

    def transform_group(self, signals: dict[str, float]) -> dict[str, float]:
        """Apply renames and unit conversions/labels to one signal group."""
        out: dict[str, float] = {}
        for raw_name, raw_val in signals.items():
            renamed = self.renames.get(raw_name, raw_name)
            spec = self.units.get(raw_name)
            if spec is None:
                spec = self.units.get(renamed)
            if spec is not None:
                label = spec.format_label(renamed)
                val = spec.convert(raw_val)
            else:
                label = renamed
                val = float(raw_val)
            if label in out:
                raise ValueError(f"Duplicate signal name after mapping: {label!r}")
            out[label] = val
        return out

    def apply(
        self, state: dict[str, float], action: dict[str, float]
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Apply renames and unit conversions/labels to state and action dicts."""
        return self.transform_group(state), self.transform_group(action)


def load_mapping(
    mapping: FieldMapping | dict[str, Any] | str | Path | None,
) -> FieldMapping | None:
    """Normalize a FieldMapping, dict, or JSON/YAML file path."""
    if mapping is None or isinstance(mapping, FieldMapping):
        return mapping
    if isinstance(mapping, dict):
        return FieldMapping.from_dict(mapping)
    if isinstance(mapping, (str, Path)):
        return FieldMapping.from_file(mapping)
    raise TypeError(
        f"Expected FieldMapping, dict, path, or None, got {type(mapping).__name__}"
    )


@runtime_checkable
class Adapter(Protocol):
    """Unified interface for reading episodes from a recording format."""

    name: str
    extra: str | None

    def detect(self, path: str | Path) -> bool: ...

    def episodes(self, path: str | Path) -> list[EpisodeRef]: ...

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    ) -> tuple[Run, float]: ...


_ADAPTERS: dict[str, Adapter] = {}


def register_adapter(adapter: Adapter, *, replace: bool = False) -> Adapter:
    """Register an adapter instance by its unique name."""
    if not isinstance(adapter, Adapter):
        raise TypeError("Adapter must implement the Adapter protocol")
    if not isinstance(adapter.name, str) or not adapter.name.strip():
        raise ValueError("Adapter name must be a non-empty string")
    if adapter.name in _ADAPTERS and not replace:
        raise ValueError(f"Adapter {adapter.name!r} is already registered")
    _ADAPTERS[adapter.name] = adapter
    return adapter


def get_adapter(name: str) -> Adapter:
    """Look up a registered adapter by name."""
    if name not in _ADAPTERS:
        available = ", ".join(sorted(_ADAPTERS))
        raise KeyError(f"Unknown adapter {name!r}. Available adapters: {available}")
    return _ADAPTERS[name]


def list_adapters() -> list[Adapter]:
    """Return all registered adapters in registration order."""
    return list(_ADAPTERS.values())


def detect_adapter(path: str | Path) -> Adapter:
    """Auto-detect the registered adapter that matches a recording path."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing input {p}")
    matches = [adapter for adapter in _ADAPTERS.values() if adapter.detect(p)]
    if not matches:
        available = ", ".join(a.name for a in _ADAPTERS.values())
        raise ValueError(
            f"No adapter recognized {p}. Registered adapters: {available}"
        )
    if len(matches) > 1:
        names = ", ".join(a.name for a in matches)
        raise ValueError(
            f"Multiple adapters matched {p}: {names}. Specify an adapter explicitly."
        )
    return matches[0]


def vector(prefix, values):
    return {f"{prefix} {i}": float(x) for i, x in enumerate(values)}


DEFAULT_INTERVAL_TOL = 0.1


def interval(times, *, tol=DEFAULT_INTERVAL_TOL, fps=None, dt_tol=None):
    """Validate regular timestamps and return their uniform sampling interval.

    ``tol`` (default ``0.1``) is the maximum allowed relative deviation from a
    uniform grid. When ``fps`` is provided, a regular ``dt`` close to ``1/fps``
    (within relative tolerance ``dt_tol``, default ``1e-5``,
    ``abs_tol=min(1e-9, dt_tol)``) snaps to the exact nominal ``1/fps``.
    """
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not math.isfinite(tol)
        or tol < 0
    ):
        raise ValueError(f"Interval regularity tolerance must be finite and >= 0, got {tol!r}")
    fps_val = _validate_fps(fps)
    _validate_dt_tol(dt_tol)
    if len(times) < 2:
        raise ValueError("Need at least two samples")
    t0 = times[0]
    dt = (times[-1] - t0) / (len(times) - 1)
    if (
        not math.isfinite(dt)
        or dt <= 0
        or any(
            not math.isfinite(t) or abs(t - t0 - i * dt) > dt * tol
            for i, t in enumerate(times)
        )
    ):
        raise ValueError("Resample irregular timestamps before comparison")
    if fps_val is not None:
        return _snap_dt_to_fps(dt, fps_val, dt_tol=dt_tol)
    return dt


_OUTCOME_STEP = re.compile(r"(\bstep )(\d+)", re.I)


def _resampled_outcome(outcome: Any, times: list[float], grid: list[float]) -> Any:
    """Move the step in an outcome such as "Success at step 300" to the resampled clock."""
    match = _OUTCOME_STEP.search(outcome) if isinstance(outcome, str) else None
    if match is None or not 1 <= int(match[2]) <= len(times):
        return outcome
    when = times[int(match[2]) - 1]
    step = min(range(len(grid)), key=lambda i: abs(grid[i] - when)) + 1
    return f"{outcome[:match.start(2)]}{step}{outcome[match.end(2):]}"


def resample(run, timestamps, *, dt, method="linear", action_method="zoh"):
    """Resample a :class:`Run` onto a uniform grid with spacing ``dt``.

    Continuous state signals use ``method`` (default ``"linear"``), while action
    commands use ``action_method`` (default ``"zoh"``). Each reward moves to its nearest
    output frame, so the episode return is unchanged.
    Returns a new :class:`Run` with ``run.resampled = True`` and structured
    ``run.resampling`` metadata attached.
    """
    if not isinstance(run, Run) or run.schema is None or len(run.frames) < 2:
        raise ValueError("Expected a Run with at least two logged frames")
    time_list = list(timestamps)
    if len(time_list) != len(run.frames):
        raise ValueError(
            f"Expected {len(run.frames)} timestamps to match run frames, got {len(time_list)}"
        )
    out_dt = _check_dt_range(dt)
    state_names, action_names = run.schema
    n_state = len(state_names)
    n_action = len(action_names)
    rewards = [float(f[0]) for f in run.frames]
    states = [f[1 : 1 + n_state] for f in run.frames]
    actions = [f[1 + n_state : 1 + n_state + n_action] for f in run.frames]

    try:
        interval(time_list)
        source_irregular = False
    except ValueError:
        source_irregular = True

    grid_times, out_states, out_actions, out_rewards = resample_samples(
        time_list,
        states,
        actions,
        dt=out_dt,
        rewards=rewards,
        method=method,
        action_method=action_method,
    )
    result = Run(
        run.name,
        run.source,
        has_rewards=getattr(run, "has_rewards", True),
        time_origin=getattr(run, "time_origin", None),
    )
    for s_vec, a_vec, r_val in zip(out_states, out_actions, out_rewards):
        result.log(
            dict(zip(state_names, s_vec)),
            dict(zip(action_names, a_vec)),
            reward=r_val,
        )
    images = [f[-1] if len(f) > 1 + n_state + n_action else None for f in run.frames]
    if any(images):
        # Camera frames cannot be interpolated: hold the latest source image.
        src = 0
        for i, t in enumerate(grid_times):
            while src + 1 < len(time_list) and time_list[src + 1] <= t + 1e-9 * max(1.0, abs(t)):
                src += 1
            result.frames[i][-1] = images[src]
    result.resampled = True
    result.resampling = _make_resampling_meta(
        method=method,
        action_method=action_method,
        target_dt=out_dt,
        source_samples=len(run.frames),
        output_samples=len(result.frames),
        source_irregular=source_irregular,
    )
    for attr in ("episode", "seed", "outcome", "policy"):
        if hasattr(run, attr):
            setattr(result, attr, getattr(run, attr))
    if hasattr(result, "outcome"):
        result.outcome = _resampled_outcome(result.outcome, time_list, grid_times)
    return result


def align_pair(
    run_a,
    dt_a,
    run_b,
    dt_b,
    *,
    dt=None,
    method="linear",
    action_method="zoh",
    task="Robot",
    seed=0,
):
    """Align two :class:`Run` objects onto a shared sampling interval and pair them.

    When ``dt`` is ``None``, matching intervals are kept as-is; otherwise the
    higher-rate interval ``min(dt_a, dt_b)`` is chosen so the faster run is not
    downsampled. Resampled runs record structured ``resampling`` metadata.
    """
    dt_a = _check_dt_range(dt_a)
    dt_b = _check_dt_range(dt_b)
    if not isinstance(run_a, Run) or not isinstance(run_b, Run):
        raise TypeError("Expected Run instances for run_a and run_b")
    if run_a.schema != run_b.schema or min(len(run_a.frames), len(run_b.frames)) < 2:
        raise ValueError(
            "Supply at least two samples per run with matching schemas"
        )
    if dt is not None:
        target_dt = _check_dt_range(dt)
    elif _dt_close(dt_a, dt_b):
        target_dt = dt_a
    else:
        target_dt = min(dt_a, dt_b)

    res_a = (
        run_a
        if _dt_close(dt_a, target_dt)
        else resample(
            run_a,
            [i * dt_a for i in range(len(run_a.frames))],
            dt=target_dt,
            method=method,
            action_method=action_method,
        )
    )
    res_b = (
        run_b
        if _dt_close(dt_b, target_dt)
        else resample(
            run_b,
            [i * dt_b for i in range(len(run_b.frames))],
            dt=target_dt,
            method=method,
            action_method=action_method,
        )
    )
    outcomes = (
        getattr(run_a, "outcome", "Recorded"),
        getattr(run_b, "outcome", "Recorded"),
    )
    return _build_episode(res_a, res_b, dt=target_dt, seed=seed, task=task, outcomes=outcomes)


def _read_native_payload(path: Path) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if raw.startswith(_GZIP_MAGIC):
        raw = gzip.decompress(raw)
    data = json.loads(raw.decode("utf8"))
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty list of episodes in {path}")
    return data


def _looks_like_native_episodes(data: Any) -> bool:
    if not isinstance(data, list) or not data:
        return False
    for ep in data:
        if not isinstance(ep, dict):
            return False
        if isinstance(ep.get("seed"), bool) or not isinstance(ep.get("seed"), int):
            return False
        dt = ep.get("dt")
        if isinstance(dt, bool) or not isinstance(dt, (int, float)):
            return False
        runs = ep.get("runs")
        if not isinstance(runs, list) or not runs:
            return False
        for run in runs:
            if not isinstance(run, dict):
                return False
            if not all(
                k in run for k in ("name", "source", "outcome", "score", "frames")
            ):
                return False
            if not isinstance(run["frames"], list):
                return False
    return True


def _resolve_native_indices(ref: EpisodeRef) -> tuple[int, int]:
    if "episode_index" in ref.meta and "run_index" in ref.meta:
        return int(ref.meta["episode_index"]), int(ref.meta["run_index"])
    if isinstance(ref.id, int) and not isinstance(ref.id, bool):
        return ref.id, 0
    if isinstance(ref.id, str):
        if ":" in ref.id:
            ep_str, run_str = ref.id.split(":", 1)
            return int(ep_str), int(run_str)
        return int(ref.id), 0
    raise ValueError(f"Invalid native EpisodeRef id: {ref.id!r}")


class NativeAdapter:
    """Adapter for PolicyDiff native JSON (and .json.gz) recordings."""

    name: str = "native"
    extra: str | None = None

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            with p.open("rb") as fh:
                head = fh.read(64)
        except OSError:
            return False
        if not head:
            return False
        stripped = head.lstrip()
        if not head.startswith(_GZIP_MAGIC) and (
            not stripped or stripped[0:1] not in (b"[", b"{")
        ):
            return False
        try:
            data = _read_native_payload(p)
        except (OSError, ValueError, UnicodeDecodeError, gzip.BadGzipFile):
            return False
        return _looks_like_native_episodes(data)

    def episodes(self, path: str | Path) -> list[EpisodeRef]:
        p = Path(path)
        data = _read_native_payload(p)
        refs: list[EpisodeRef] = []
        for ep_idx, ep in enumerate(data):
            validate(ep)
            task = ep.get("task", "Hopper" if "signals" not in ep else "Robot")
            for run_idx, run_data in enumerate(ep["runs"]):
                refs.append(
                    EpisodeRef(
                        id=f"{ep_idx}:{run_idx}",
                        task=task,
                        seed=ep["seed"],
                        name=run_data["name"],
                        source=run_data["source"],
                        meta={
                            "episode_index": ep_idx,
                            "run_index": run_idx,
                            "outcome": run_data["outcome"],
                            "dt": ep["dt"],
                            "frames": len(run_data["frames"]),
                        },
                    )
                )
        return refs

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    ) -> tuple[Run, float]:
        p = Path(path)
        field_mapping = load_mapping(mapping)
        data = _read_native_payload(p)
        try:
            ep_idx, run_idx = _resolve_native_indices(ref)
        except ValueError as exc:
            raise ValueError(f"Invalid native EpisodeRef id: {ref.id!r}") from exc
        if not (0 <= ep_idx < len(data)):
            raise ValueError(f"Episode index {ep_idx} out of range for {p}")
        ep = data[ep_idx]
        validate(ep)
        runs = ep["runs"]
        if not (0 <= run_idx < len(runs)):
            raise ValueError(f"Run index {run_idx} out of range for episode {ep_idx} in {p}")
        run_data = runs[run_idx]
        result = Run(
            ref.name or run_data["name"],
            ref.source or run_data["source"],
            has_rewards=run_data.get("has_rewards"),
        )
        generic = "signals" in ep
        if generic:
            state_names, action_names = ep["signals"]
            n_state = len(state_names)
            n_action = len(action_names)
        for row in run_data["frames"]:
            if generic:
                reward = row[0]
                raw_state = dict(zip(state_names, row[1 : 1 + n_state]))
                raw_action = dict(
                    zip(action_names, row[1 + n_state : 1 + n_state + n_action])
                )
                jpeg = base64.b64decode(row[-1]) if row[-1] is not None else None
            else:
                reward = row[34]
                raw_state = dict(zip(_HOPPER_STATE, row[1:12]))
                raw_action = dict(zip(_HOPPER_ACTION, row[12:15]))
                jpeg = None
            if field_mapping is not None:
                # A joint can be in both groups, so each selection looks in its own group first.
                from_state = {**raw_action, **raw_state}
                from_action = {**raw_state, **raw_action}
                if field_mapping.state is not None:
                    missing = [k for k in field_mapping.state if k not in from_state]
                    if missing:
                        raise ValueError(
                            f"Unknown native state field(s): {', '.join(missing)}"
                        )
                    state = {k: from_state[k] for k in field_mapping.state}
                else:
                    state = raw_state
                if field_mapping.action is not None:
                    missing = [k for k in field_mapping.action if k not in from_action]
                    if missing:
                        raise ValueError(
                            f"Unknown native action field(s): {', '.join(missing)}"
                        )
                    action = {k: from_action[k] for k in field_mapping.action}
                else:
                    action = raw_action
                state, action = field_mapping.apply(state, action)
            else:
                state, action = raw_state, raw_action
            result.log(state, action, reward=reward, jpeg=jpeg)
        if "motion" in run_data:
            result.motion = run_data["motion"]
        if "skeleton" in run_data:
            result.skeleton = run_data["skeleton"]
        if "resampling" in run_data:
            result.resampling = run_data["resampling"]
        if "policy" in run_data:
            result.policy = run_data["policy"]
        return result, float(ep["dt"])


def _expand_parquet_fields(
    row: dict[str, Any], columns: list[str], names: dict[str, list[str]] | None = None
) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in columns:
        val = row[col]
        if isinstance(val, (list, tuple)):
            labels = (names or {}).get(col) or [f"{col} {i}" for i in range(len(val))]
            if len(labels) != len(val):
                raise ValueError(f"Inconsistent width of {col} in LeRobot episode")
            out.update((label, float(x)) for label, x in zip(labels, val))
        else:
            out[col] = float(val)
    return out


def _lerobot_mapped_names(
    info: dict[str, Any] | None,
    row: dict[str, Any],
    columns: list[str],
    mapping: FieldMapping,
) -> dict[str, list[str]]:
    """Signal names for mapped LeRobot columns, using the dataset's own names where it has them."""
    result: dict[str, list[str]] = {}
    for col in columns:
        if isinstance(row[col], (list, tuple)):
            numbered = [f"{col} {i}" for i in range(len(row[col]))]
            # A mapping that renames or converts "joint_state 0" relies on the numbered names.
            used = any(name in mapping.renames or name in mapping.units for name in numbered)
            result[col] = numbered if used else _lerobot_feature_names(info, col, col, len(row[col]))
    every = [name for names in result.values() for name in names] + [c for c in columns if c not in result]
    if len(set(every)) != len(every):
        result = {
            col: [n if n.startswith(f"{col} ") else f"{col}.{n}" for n in names]
            for col, names in result.items()
        }
    return result


def _lerobot_outcome(rows: list[dict[str, Any]]) -> str | None:
    """The outcome in LeRobot's `next.success` column, or None when there isn't one."""
    flags = []
    for row in rows:
        value = row.get("next.success")
        if isinstance(value, (list, tuple)):
            value = value[0] if len(value) == 1 else None
        flags.append(value)
    if all(flag is None for flag in flags):
        return None
    step = next((i for i, flag in enumerate(flags, 1) if flag), None)
    return "Failure" if step is None else f"Success at step {step}"


_V2_SHARD_RE = re.compile(r"episode_(\d+)\.parquet$")
_V3_SHARD_RE = re.compile(r"file-(\d+)\.parquet$")
_V2_VIDEO_RE = re.compile(r"episode_(\d+)\.mp4$")
_V3_VIDEO_RE = re.compile(r"file-(\d+)\.mp4$")
_CHUNK_DIR_RE = re.compile(r"chunk-(\d+)$")
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_LOCAL_FILE_SUFFIXES = (".parquet", ".mcap", ".json", ".gz", ".bag", ".db3", ".hdf5", ".h5")
_VIDEO_META_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")


def _is_hf_repo_id(path: str | Path) -> bool:
    """Return True when ``path`` looks like a Hugging Face dataset repo ID rather than a local path."""
    if not isinstance(path, str):
        return False
    raw = path.strip()
    if not raw or raw != path:
        return False
    if raw.startswith(("/", "./", "../", "~")) or "\\" in raw:
        return False
    if raw.lower().endswith(_LOCAL_FILE_SUFFIXES):
        return False
    if Path(raw).exists():
        return False
    parts = raw.split("/")
    if len(parts) != 2 or ".." in parts:
        return False
    return bool(_HF_REPO_ID_RE.match(raw))


def _natural_parts_key(parts: tuple[str, ...]):
    return tuple(
        tuple(
            (0, int(tok), "") if tok.isdigit() else (1, 0, tok)
            for tok in re.split(r"(\d+)", part)
        )
        for part in parts
    )


def _natural_key(path: Path, root: Path | None = None):
    rel = path.relative_to(root) if root is not None else path
    return _natural_parts_key(rel.parts)


def _natural_rel_key(rel: str):
    return _natural_parts_key(PurePosixPath(rel).parts)


def _hub_download(
    hf: Any,
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    kwargs: dict[str, Any] = {"repo_type": "dataset"}
    if revision is not None:
        kwargs["revision"] = revision
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    return Path(hf.hf_hub_download(repo_id, filename, **kwargs))


def _hub_list_files(
    hf: Any,
    repo_id: str,
    *,
    revision: str | None = None,
) -> list[str]:
    kwargs: dict[str, Any] = {"repo_type": "dataset"}
    if revision is not None:
        kwargs["revision"] = revision
    return list(hf.list_repo_files(repo_id, **kwargs))


def _ensure_dataset_file(dataset: dict[str, Any], rel_or_path: str | Path) -> Path:
    """Resolve a dataset file path, lazily downloading from HF Hub when needed."""
    if dataset.get("hf_repo_id") is None:
        p = Path(rel_or_path)
        return p if p.is_absolute() else Path(dataset["root"]) / p
    rel = str(rel_or_path).replace("\\", "/").lstrip("/")
    files: dict[str, Path] = dataset["hf_files"]
    if rel not in files:
        files[rel] = _hub_download(
            dataset["hf"],
            dataset["hf_repo_id"],
            rel,
            revision=dataset.get("revision"),
            cache_dir=dataset.get("cache_dir"),
        )
    return files[rel]


def _episode_id(episode: Any) -> int:
    if isinstance(episode, bool):
        raise ValueError(f"Expected integer episode index, got {episode!r}")
    try:
        return operator.index(episode)
    except TypeError as exc:
        raise ValueError(f"Expected integer episode index, got {episode!r}") from exc


def _parse_lerobot_info_text(text: str, source: Path | str) -> dict[str, Any]:
    try:
        info = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid LeRobot meta/info.json in {source}: {exc}") from exc
    if not isinstance(info, dict):
        raise ValueError(
            f"Invalid LeRobot meta/info.json in {source}: expected JSON object"
        )
    return info


def _lerobot_info(root: Path | str) -> dict[str, Any]:
    info_path = Path(root) / "meta" / "info.json"
    if not info_path.is_file():
        raise ValueError(
            f"Unrecognized LeRobot dataset layout in {root}: missing meta/info.json"
        )
    try:
        text = info_path.read_text(encoding="utf8")
    except OSError as exc:
        raise ValueError(f"Invalid LeRobot meta/info.json in {root}: {exc}") from exc
    return _parse_lerobot_info_text(text, root)


def _lerobot_fps(info: dict[str, Any] | None) -> float | None:
    if not isinstance(info, dict):
        return None
    fps = info.get("fps")
    if (
        isinstance(fps, (int, float))
        and not isinstance(fps, bool)
        and math.isfinite(fps)
        and fps > 0
    ):
        return float(fps)
    return None


def _lerobot_feature_names(
    info: dict[str, Any] | None, feature: str, prefix: str, count: int
) -> list[str]:
    """Resolve signal names for a LeRobot feature from meta/info.json, falling back to numbered names."""
    fallback = [f"{prefix} {i}" for i in range(count)]
    if not isinstance(info, dict) or count <= 0:
        return fallback
    features = info.get("features")
    if not isinstance(features, dict):
        return fallback
    spec = features.get(feature)
    if not isinstance(spec, dict):
        return fallback
    raw = spec.get("names")
    candidates = None
    if isinstance(raw, list):
        if len(raw) == 1 and isinstance(raw[0], list):
            candidates = raw[0]
        else:
            candidates = raw
    elif isinstance(raw, dict) and raw:
        values = list(raw.values())
        if all(isinstance(v, list) for v in values):
            if len(values) == 1:
                candidates = values[0]
            else:
                flat = [item for group in values for item in group]
                if (
                    all(isinstance(item, str) and item.strip() for item in flat)
                    and len(set(flat)) == len(flat)
                ):
                    candidates = flat
                else:
                    candidates = [
                        f"{key}.{item}"
                        for key, group in raw.items()
                        for item in group
                        if isinstance(key, str)
                        and key.strip()
                        and isinstance(item, str)
                        and item.strip()
                    ]
    if (
        isinstance(candidates, list)
        and len(candidates) == count
        and all(isinstance(name, str) and name.strip() for name in candidates)
        and len(set(candidates)) == count
    ):
        return list(candidates)
    return fallback


def _lerobot_interval(
    times: list[float | None] | None,
    fps: float | None = None,
    sample_count: int | None = None,
    *,
    dt_tol: float | None = None,
) -> float:
    count = len(times) if times is not None else (sample_count or 0)
    if count < 2:
        raise ValueError("Need at least two samples")
    if times is None:
        if fps is not None:
            return 1.0 / _validate_fps(fps)
        raise ValueError("Missing timestamp column and valid fps in meta/info.json")
    if any(t is None for t in times):
        if all(t is None for t in times) and fps is not None:
            return 1.0 / _validate_fps(fps)
        raise ValueError("Missing timestamp values in LeRobot episode")
    return interval(times, fps=fps, dt_tol=dt_tol)


def _classify_lerobot_layout(
    source: Path | str,
    info: dict[str, Any],
    shard_names: list[str],
    has_meta_parquet: bool,
    has_jsonl: bool,
) -> str:
    """Classify a LeRobot dataset as v2 or v3 from info.json and shard filenames."""
    version_raw = info.get("codebase_version")
    version_major = None
    if version_raw is not None and str(version_raw).strip():
        ver = str(version_raw).strip().lower()
        if ver == "2" or ver.startswith(("v2", "2.")):
            version_major = "v2"
        elif ver == "3" or ver.startswith(("v3", "3.")):
            version_major = "v3"
        else:
            raise ValueError(
                f"Unsupported LeRobot dataset version in {source}: {version_raw!r}"
            )

    data_path = str(info.get("data_path") or "")
    path_hint = None
    if "{file_index" in data_path or "file-" in data_path:
        path_hint = "v3"
    elif "{episode_index" in data_path or "episode_" in data_path:
        path_hint = "v2"

    v2_shards = [n for n in shard_names if _V2_SHARD_RE.match(n)]
    v3_shards = [n for n in shard_names if _V3_SHARD_RE.match(n)]

    if v3_shards and not v2_shards:
        layout = "v3"
    elif v2_shards and not v3_shards:
        layout = "v2"
    elif version_major is not None:
        layout = version_major
    elif path_hint is not None:
        layout = path_hint
    elif has_meta_parquet:
        layout = "v3"
    elif has_jsonl:
        layout = "v2"
    else:
        raise ValueError(
            f"Unrecognized LeRobot dataset layout in {source}: expected v2 or v3 parquet shards"
        )

    if version_major is not None and version_major != layout:
        raise ValueError(
            f"Inconsistent LeRobot dataset layout in {source}: "
            f"meta/info.json specifies {version_raw!r} but data shards match {layout}"
        )
    return layout


def _lerobot_layout(root: Path | str) -> dict[str, Any]:
    """Validate and classify a LeRobot dataset root directory as v2 or v3."""
    root = Path(root).absolute()  # shard paths are joined to root again when they are relative
    info = _lerobot_info(root)
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise ValueError(
            f"Unrecognized LeRobot dataset layout in {root}: missing data directory"
        )

    shards = sorted(
        data_dir.glob("chunk-*/*.parquet"), key=lambda p: _natural_key(p, root)
    )
    if not shards:
        candidates = sorted(
            data_dir.rglob("*.parquet"), key=lambda p: _natural_key(p, root)
        )
        shards = [
            p
            for p in candidates
            if _V2_SHARD_RE.match(p.name) or _V3_SHARD_RE.match(p.name)
        ]
    if not shards:
        raise ValueError(
            f"Unrecognized LeRobot dataset layout in {root}: no parquet data shards found"
        )

    meta_episodes_dir = root / "meta" / "episodes"
    meta_parquet = (
        sorted(
            meta_episodes_dir.rglob("*.parquet"), key=lambda p: _natural_key(p, root)
        )
        if meta_episodes_dir.is_dir()
        else []
    )
    meta_jsonl = root / "meta" / "episodes.jsonl"
    has_jsonl = meta_jsonl.is_file()

    layout = _classify_lerobot_layout(
        root, info, [p.name for p in shards], bool(meta_parquet), has_jsonl
    )

    return dict(
        root=root,
        layout=layout,
        info=info,
        shards=shards,
        meta_parquet=meta_parquet,
        meta_jsonl=meta_jsonl if has_jsonl else None,
        video_files=None,
    )


def _lerobot_hub_dataset(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a LeRobot dataset on the Hugging Face Hub, downloading only meta/info.json."""
    hf = _require_extra(
        "huggingface_hub",
        "hub",
        "loading LeRobot datasets from the Hugging Face Hub",
    )
    repo_files = _hub_list_files(hf, repo_id, revision=revision)
    if "meta/info.json" not in repo_files:
        raise ValueError(
            f"Unrecognized LeRobot dataset layout in {repo_id}: missing meta/info.json"
        )
    info_path = _hub_download(
        hf, repo_id, "meta/info.json", revision=revision, cache_dir=cache_dir
    )
    try:
        info_text = info_path.read_text(encoding="utf8")
    except OSError as exc:
        raise ValueError(f"Invalid LeRobot meta/info.json in {repo_id}: {exc}") from exc
    info = _parse_lerobot_info_text(info_text, repo_id)

    shards = sorted(
        (
            f
            for f in repo_files
            if f.startswith("data/")
            and f.endswith(".parquet")
            and (
                len(PurePosixPath(f).parts) == 3
                and _CHUNK_DIR_RE.match(PurePosixPath(f).parts[1])
            )
        ),
        key=_natural_rel_key,
    )
    if not shards:
        shards = sorted(
            (
                f
                for f in repo_files
                if f.startswith("data/")
                and f.endswith(".parquet")
                and (
                    _V2_SHARD_RE.match(PurePosixPath(f).name)
                    or _V3_SHARD_RE.match(PurePosixPath(f).name)
                )
            ),
            key=_natural_rel_key,
        )
    if not shards:
        raise ValueError(
            f"Unrecognized LeRobot dataset layout in {repo_id}: no parquet data shards found"
        )

    meta_parquet = sorted(
        (
            f
            for f in repo_files
            if f.startswith("meta/episodes/") and f.endswith(".parquet")
        ),
        key=_natural_rel_key,
    )
    has_jsonl = "meta/episodes.jsonl" in repo_files
    video_files = sorted(
        (f for f in repo_files if f.startswith("videos/") and f.lower().endswith(".mp4")),
        key=_natural_rel_key,
    )

    layout = _classify_lerobot_layout(
        repo_id,
        info,
        [PurePosixPath(f).name for f in shards],
        bool(meta_parquet),
        has_jsonl,
    )

    return dict(
        root=repo_id,
        hf=hf,
        hf_repo_id=repo_id,
        hf_files={"meta/info.json": info_path},
        revision=revision,
        cache_dir=cache_dir,
        layout=layout,
        info=info,
        shards=shards,
        meta_parquet=meta_parquet,
        meta_jsonl="meta/episodes.jsonl" if has_jsonl else None,
        video_files=video_files,
    )


def _extract_meta_entry(row: dict[str, Any]):
    ep = row.get("episode_index")
    if ep is None or isinstance(ep, bool):
        raise ValueError(
            f"Invalid episode_index in LeRobot episode metadata: {ep!r}"
        )
    ep_id = int(ep)
    chunk_idx = row.get("data/chunk_index")
    file_idx = row.get("data/file_index")
    if chunk_idx is None:
        chunk_idx = row.get("chunk_index")
    if file_idx is None:
        file_idx = row.get("file_index")
    nested = row.get("data")
    if isinstance(nested, dict):
        if chunk_idx is None:
            chunk_idx = nested.get("chunk_index")
        if file_idx is None:
            file_idx = nested.get("file_index")
    shard_hint = None
    if chunk_idx is not None and file_idx is not None:
        shard_hint = (int(chunk_idx), int(file_idx))
    length = row.get("length")
    if length is None:
        start = row.get("dataset_from_index")
        stop = row.get("dataset_to_index")
        if start is not None and stop is not None:
            length = int(stop) - int(start)
    elif length is not None:
        length = int(length)
    videos: dict[str, dict[str, Any]] = {}
    for key, val in row.items():
        if key.startswith("videos/") and val is not None:
            rest = key[len("videos/") :]
            if "/" in rest:
                cam_key, field_name = rest.rsplit("/", 1)
                if field_name in _VIDEO_META_FIELDS:
                    videos.setdefault(cam_key, {})[field_name] = (
                        int(val)
                        if field_name in ("chunk_index", "file_index")
                        else float(val)
                    )
    nested_videos = row.get("videos")
    if isinstance(nested_videos, dict):
        for cam_key, spec in nested_videos.items():
            if isinstance(spec, dict):
                entry_vid = videos.setdefault(str(cam_key), {})
                for field_name in _VIDEO_META_FIELDS:
                    val = spec.get(field_name)
                    if val is not None:
                        entry_vid[field_name] = (
                            int(val)
                            if field_name in ("chunk_index", "file_index")
                            else float(val)
                        )
    return ep_id, shard_hint, length, videos


def _merge_meta_rows(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    index: dict[int, dict[str, Any]] = {}
    for row in rows:
        ep_id, shard_hint, length, videos = _extract_meta_entry(row)
        entry = index.setdefault(ep_id, {"shards": [], "length": None, "videos": {}})
        if shard_hint is not None and shard_hint not in entry["shards"]:
            entry["shards"].append(shard_hint)
        if length is not None and length > 0:
            entry["length"] = (
                length if entry["length"] is None else max(entry["length"], length)
            )
        if videos:
            for cam_key, spec in videos.items():
                entry["videos"].setdefault(cam_key, {}).update(spec)
    return index


def _read_episodes_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    rows = []
    try:
        text = Path(path).read_text(encoding="utf8")
    except OSError as exc:
        raise ValueError(f"Failed to read {path}: {exc}") from exc
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {lineno} of {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on line {lineno} of {path}")
        rows.append(obj)
    return _merge_meta_rows(rows)


def _read_episodes_parquet(paths: list[Path]) -> dict[int, dict[str, Any]]:
    pq = _require_extra("pyarrow.parquet", "logs", "the 'lerobot' adapter")
    wanted = {
        "episode_index",
        "data/chunk_index",
        "data/file_index",
        "chunk_index",
        "file_index",
        "data",
        "length",
        "dataset_from_index",
        "dataset_to_index",
    }
    rows = []
    for meta_path in paths:
        pf = pq.ParquetFile(str(meta_path))
        available = set(pf.schema_arrow.names)
        if "episode_index" not in available:
            raise ValueError(
                f"Missing episode_index column in LeRobot metadata: {meta_path}"
            )
        cols = [
            c
            for c in available
            if c in wanted
            or (
                c.startswith("videos/")
                and c.rsplit("/", 1)[-1] in _VIDEO_META_FIELDS
            )
        ]
        rows.extend(pq.read_table(str(meta_path), columns=cols).to_pylist())
    return _merge_meta_rows(rows)


def _load_episode_index(dataset: dict[str, Any]) -> dict[int, dict[str, Any]] | None:
    meta_parquet = dataset["meta_parquet"]
    meta_jsonl = dataset["meta_jsonl"]
    if dataset["layout"] == "v3":
        if meta_parquet:
            local = [_ensure_dataset_file(dataset, p) for p in meta_parquet]
            return _read_episodes_parquet(local)
        if meta_jsonl is not None:
            return _read_episodes_jsonl(_ensure_dataset_file(dataset, meta_jsonl))
        return None
    if meta_jsonl is not None:
        return _read_episodes_jsonl(_ensure_dataset_file(dataset, meta_jsonl))
    if meta_parquet:
        local = [_ensure_dataset_file(dataset, p) for p in meta_parquet]
        return _read_episodes_parquet(local)
    return None


def _shard_may_contain_episode(pf: Any, episode: int) -> bool:
    meta = pf.metadata
    if meta is None or meta.num_row_groups == 0:
        return False
    parquet_paths = [pf.schema.column(i).path for i in range(len(pf.schema))]
    if "episode_index" not in parquet_paths:
        return True
    col_idx = parquet_paths.index("episode_index")
    for rg_idx in range(meta.num_row_groups):
        stats = meta.row_group(rg_idx).column(col_idx).statistics
        if stats is None or not stats.has_min_max:
            return True
        try:
            if stats.min <= episode <= stats.max:
                return True
        except TypeError:
            return True
    return False


def _read_shard_rows(
    shard_path: Path,
    episode: int,
    shard_order: int,
    *,
    state_cols: list[str] | None = None,
    action_cols: list[str] | None = None,
):
    pq = _require_extra("pyarrow.parquet", "logs", "the 'lerobot' adapter")
    pf = pq.ParquetFile(str(shard_path))
    names = set(pf.schema_arrow.names)
    s_cols = state_cols or ["observation.state"]
    a_cols = action_cols or ["action"]
    required = ["episode_index", *s_cols, *a_cols]
    missing = [c for c in required if c not in names]
    if missing:
        if len(missing) == 1 and state_cols is None and action_cols is None:
            raise ValueError(
                f"Missing required column {missing[0]!r} in {shard_path}"
            )
        raise ValueError(
            f"Missing column(s) in {shard_path}: {', '.join(missing)}. Available: {', '.join(sorted(names))}"
        )
    if not _shard_may_contain_episode(pf, episode):
        return []
    cols = list(dict.fromkeys([*s_cols, *a_cols]))
    for optional in ("timestamp", "frame_index", "index", "next.reward", "next.success"):
        if optional in names:
            cols.append(optional)
    table = pq.read_table(
        str(shard_path),
        filters=[("episode_index", "=", episode)],
        columns=cols,
    )
    if table.num_rows == 0:
        return []
    return [((shard_order, i), row) for i, row in enumerate(table.to_pylist())]


def _resolve_v3_shard(
    dataset: dict[str, Any], chunk_idx: int, file_idx: int, shard_lookup: dict[tuple[int, int], Any]
) -> Any:
    info = dataset["info"]
    is_hub = dataset.get("hf_repo_id") is not None
    data_path = info.get("data_path")
    candidates: list[str] = []
    if isinstance(data_path, str) and data_path:
        try:
            candidates.append(data_path.format(chunk_index=chunk_idx, file_index=file_idx))
        except (KeyError, ValueError, IndexError):
            pass
    candidates.append(f"data/chunk-{chunk_idx:03d}/file-{file_idx:03d}.parquet")
    if is_hub:
        shard_set = set(dataset["shards"])
        for rel in candidates:
            norm = rel.replace("\\", "/").lstrip("/")
            if norm in shard_set:
                return norm
        return shard_lookup.get((chunk_idx, file_idx))
    root = dataset["root"]
    for rel in candidates:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return shard_lookup.get((chunk_idx, file_idx))


def _resolve_v2_shards(dataset: dict[str, Any], episode: int) -> list[Any]:
    info = dataset["info"]
    is_hub = dataset.get("hf_repo_id") is not None
    matches: list[Any] = []
    chunks_size = info.get("chunks_size", 1000)
    data_path = info.get("data_path")
    if (
        isinstance(data_path, str)
        and data_path
        and isinstance(chunks_size, int)
        and not isinstance(chunks_size, bool)
        and chunks_size > 0
    ):
        try:
            rel = data_path.format(
                episode_chunk=episode // chunks_size,
                episode_index=episode,
            )
        except (KeyError, ValueError, IndexError):
            rel = None
        if rel is not None:
            if is_hub:
                norm = rel.replace("\\", "/").lstrip("/")
                if norm in dataset["shards"]:
                    matches.append(norm)
            else:
                candidate = dataset["root"] / rel
                if candidate.is_file():
                    matches.append(candidate)
    for shard in dataset["shards"]:
        name = PurePosixPath(shard).name if is_hub else shard.name
        m = _V2_SHARD_RE.match(name)
        if m and int(m.group(1)) == episode and shard not in matches:
            matches.append(shard)
    return matches


def _collect_dataset_rows(
    dataset: dict[str, Any],
    episode: int,
    *,
    state_cols: list[str] | None = None,
    action_cols: list[str] | None = None,
    ep_index: dict[int, dict[str, Any]] | None = None,
):
    is_hub = dataset.get("hf_repo_id") is not None
    shards = dataset["shards"]

    def shard_key(item: Any):
        return str(item).replace("\\", "/").lstrip("/") if is_hub else Path(item).resolve()

    shard_pos = {shard_key(p): i for i, p in enumerate(shards)}
    visited: set[Any] = set()
    rows = []

    def read_once(shard_ref: Any) -> int:
        key = shard_key(shard_ref)
        if key in visited:
            return 0
        visited.add(key)
        local_path = _ensure_dataset_file(dataset, shard_ref)
        found = _read_shard_rows(
            local_path,
            episode,
            shard_pos.get(key, len(shards)),
            state_cols=state_cols,
            action_cols=action_cols,
        )
        rows.extend(found)
        return len(found)

    if ep_index is None:
        ep_index = _load_episode_index(dataset)
    if ep_index is not None and episode not in ep_index:
        raise ValueError(
            f'Episode {episode} not found in LeRobot dataset {dataset["root"]}'
        )

    entry = ep_index.get(episode) if ep_index is not None else None
    expected_len = entry["length"] if entry else None
    if dataset["layout"] == "v2":
        for shard in _resolve_v2_shards(dataset, episode):
            read_once(shard)
    else:
        shard_lookup: dict[tuple[int, int], Any] = {}
        for shard in shards:
            p = PurePosixPath(shard) if is_hub else shard
            fm = _V3_SHARD_RE.match(p.name)
            cm = _CHUNK_DIR_RE.match(p.parent.name)
            if fm and cm:
                shard_lookup[(int(cm.group(1)), int(fm.group(1)))] = shard

        hinted_positions = []
        if entry and entry["shards"]:
            for chunk_idx, file_idx in entry["shards"]:
                resolved = _resolve_v3_shard(dataset, chunk_idx, file_idx, shard_lookup)
                if resolved is not None:
                    read_once(resolved)
                    pos = shard_pos.get(shard_key(resolved))
                    if pos is not None:
                        hinted_positions.append(pos)
            if hinted_positions and (expected_len is None or len(rows) < expected_len):
                pos = max(hinted_positions) + 1
                while pos < len(shards):
                    added = read_once(shards[pos])
                    if added == 0 or (expected_len is not None and len(rows) >= expected_len):
                        break
                    pos += 1
    if not rows or (expected_len is not None and len(rows) < expected_len):
        for shard in shards:
            added = read_once(shard)
            if expected_len is not None and len(rows) >= expected_len:
                break
            if expected_len is None and rows and added == 0:
                break

    if not rows:
        raise ValueError(
            f'Episode {episode} not found in LeRobot dataset {dataset["root"]}'
        )
    if expected_len is not None and len(rows) != expected_len:
        raise ValueError(
            f"Episode {episode} expected {expected_len} frames, found {len(rows)}. "
            "Check for missing or duplicate shards."
        )
    return rows, entry


def _lerobot_video_rel_paths(dataset: dict[str, Any]) -> list[str]:
    if dataset.get("video_files") is not None:
        return list(dataset["video_files"])
    root = Path(dataset["root"])
    videos_dir = root / "videos"
    if not videos_dir.is_dir():
        return []
    found = sorted(videos_dir.rglob("*.mp4"), key=lambda p: _natural_key(p, root))
    return [p.relative_to(root).as_posix() for p in found]


def _lerobot_video_cameras(info: dict[str, Any] | None, video_rels: list[str]) -> list[str]:
    cameras: list[str] = []
    if isinstance(info, dict):
        features = info.get("features")
        if isinstance(features, dict):
            for key, spec in sorted(features.items()):
                if not isinstance(spec, dict):
                    continue
                if spec.get("dtype") == "video" and (
                    key.startswith("observation.images.") or key not in cameras
                ):
                    cameras.append(key)
    for rel in video_rels:
        parts = PurePosixPath(rel).parts
        # Standard v2: videos/chunk-000/<camera>/episode_000000.mp4
        # Standard v3: videos/<camera>/chunk-000/file-000.mp4
        for part in parts[1:-1]:
            if _CHUNK_DIR_RE.match(part):
                continue
            if part not in cameras:
                cameras.append(part)
    # Prefer observation.images.* keys first when auto-selecting.
    obs_cams = [c for c in cameras if c.startswith("observation.images.")]
    other_cams = [c for c in cameras if not c.startswith("observation.images.")]
    return obs_cams + other_cams


def _select_lerobot_camera(cameras: list[str], camera: str | None, source: Path | str) -> str:
    if not cameras:
        raise ValueError(f"No video cameras found in LeRobot dataset {source}")
    if camera is None:
        return cameras[0]
    if camera in cameras:
        return camera
    prefixed = f"observation.images.{camera}"
    if prefixed in cameras:
        return prefixed
    suffix_matches = [c for c in cameras if c.endswith(f".{camera}")]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    raise ValueError(
        f"Unknown camera {camera!r} in LeRobot dataset {source}. "
        f"Available: {', '.join(cameras)}"
    )


def _resolve_lerobot_video(
    dataset: dict[str, Any],
    episode: int,
    entry: dict[str, Any] | None,
    camera: str | None,
) -> tuple[Path, float | None, float | None]:
    """Locate (and for Hub datasets, selectively download) one episode's camera video."""
    info = dataset["info"]
    source = dataset["root"]
    video_rels = _lerobot_video_rel_paths(dataset)
    video_set = set(video_rels)
    cameras = _lerobot_video_cameras(info, video_rels)
    cam_key = _select_lerobot_camera(cameras, camera, source)

    vid_meta = (entry.get("videos") or {}).get(cam_key) if entry else None
    from_ts = vid_meta.get("from_timestamp") if vid_meta else None
    to_ts = vid_meta.get("to_timestamp") if vid_meta else None
    video_path_tmpl = info.get("video_path")
    chunks_size = info.get("chunks_size", 1000)

    candidates: list[str] = []
    if dataset["layout"] == "v2":
        chunk_idx = (
            episode // chunks_size
            if isinstance(chunks_size, int) and not isinstance(chunks_size, bool) and chunks_size > 0
            else 0
        )
        if isinstance(video_path_tmpl, str) and video_path_tmpl:
            try:
                candidates.append(
                    video_path_tmpl.format(
                        episode_chunk=chunk_idx,
                        video_key=cam_key,
                        episode_index=episode,
                    )
                )
            except (KeyError, ValueError, IndexError):
                pass
        candidates.append(f"videos/chunk-{chunk_idx:03d}/{cam_key}/episode_{episode:06d}.mp4")
        candidates.append(f"videos/{cam_key}/chunk-{chunk_idx:03d}/episode_{episode:06d}.mp4")
        for rel in candidates:
            norm = rel.replace("\\", "/").lstrip("/")
            if norm in video_set:
                target = _ensure_dataset_file(dataset, norm)
                return target, from_ts, to_ts
        for rel in video_rels:
            p = PurePosixPath(rel)
            m = _V2_VIDEO_RE.match(p.name)
            if m and int(m.group(1)) == episode and cam_key in p.parts:
                target = _ensure_dataset_file(dataset, rel)
                return target, from_ts, to_ts
    else:
        shard_pair = None
        if vid_meta and "chunk_index" in vid_meta and "file_index" in vid_meta:
            shard_pair = (int(vid_meta["chunk_index"]), int(vid_meta["file_index"]))
        elif entry and entry.get("shards"):
            shard_pair = entry["shards"][0]
        if shard_pair is not None:
            chunk_idx, file_idx = shard_pair
            if isinstance(video_path_tmpl, str) and video_path_tmpl:
                try:
                    candidates.append(
                        video_path_tmpl.format(
                            chunk_index=chunk_idx,
                            video_key=cam_key,
                            file_index=file_idx,
                        )
                    )
                except (KeyError, ValueError, IndexError):
                    pass
            candidates.append(f"videos/{cam_key}/chunk-{chunk_idx:03d}/file-{file_idx:03d}.mp4")
            candidates.append(f"videos/chunk-{chunk_idx:03d}/{cam_key}/file-{file_idx:03d}.mp4")
            for rel in candidates:
                norm = rel.replace("\\", "/").lstrip("/")
                if norm in video_set:
                    target = _ensure_dataset_file(dataset, norm)
                    return target, from_ts, to_ts
            for rel in video_rels:
                p = PurePosixPath(rel)
                fm = _V3_VIDEO_RE.match(p.name)
                cm = _CHUNK_DIR_RE.match(p.parent.name)
                if fm and cm and (int(cm.group(1)), int(fm.group(1))) == shard_pair and cam_key in p.parts:
                    target = _ensure_dataset_file(dataset, rel)
                    return target, from_ts, to_ts
        cam_matches = [rel for rel in video_rels if cam_key in PurePosixPath(rel).parts]
        if len(cam_matches) == 1:
            target = _ensure_dataset_file(dataset, cam_matches[0])
            return target, from_ts, to_ts

    raise ValueError(
        f"No video found for camera {cam_key!r} in episode {episode} of {source}"
    )


def _encode_jpeg_pil(image: Any, size: int) -> bytes:
    if image.mode != "RGB":
        image = image.convert("RGB")
    if size > 0:
        image.thumbnail((size, size))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _decode_video_frames(
    video_path: Path,
    *,
    image_size: int = 224,
    from_timestamp: float | None = None,
    to_timestamp: float | None = None,
    expected_count: int | None = None,
    fps: float | None = None,
    episode: int | None = None,
) -> list[bytes] | None:
    """Decode MP4 frames to downscaled JPEG bytes using PyAV (preferred) or torchvision."""
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 0:
        raise ValueError(f"image_size must be a non-negative integer, got {image_size!r}")
    if image_size == 0:
        return None

    av_mod = _try_import("av")
    tv_io = None if av_mod is not None else _try_import("torchvision.io")
    if av_mod is None and tv_io is None:
        raise MissingExtraError("video", "decoding LeRobot video frames")
    pil_image = _require_extra("PIL.Image", "video", "encoding LeRobot video frames as JPEG")

    jpegs: list[bytes] = []
    if av_mod is not None:
        with av_mod.open(str(video_path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream found in {video_path}")
            stream = container.streams.video[0]
            rate = getattr(stream, "average_rate", None) or getattr(stream, "guessed_rate", None)
            stream_fps = float(rate) if rate else fps
            tol = min(1e-3, 0.25 / stream_fps) if stream_fps and stream_fps > 0 else 1e-3
            if (
                from_timestamp is not None
                and from_timestamp > 5.0
                and stream.time_base is not None
            ):
                seek_sec = max(0.0, from_timestamp - 1.0)
                try:
                    container.seek(
                        int(seek_sec / float(stream.time_base)),
                        stream=stream,
                        backward=True,
                        any_frame=False,
                    )
                except Exception:
                    container.seek(0)
            frame_idx = 0
            for frame in container.decode(video=0):
                if frame.time is not None:
                    ts = float(frame.time)
                elif stream_fps and stream_fps > 0:
                    ts = frame_idx / stream_fps
                else:
                    ts = None
                frame_idx += 1
                if from_timestamp is not None and ts is not None and ts < from_timestamp - tol:
                    continue
                if to_timestamp is not None and ts is not None and ts >= to_timestamp - tol:
                    break
                jpegs.append(_encode_jpeg_pil(frame.to_image(), image_size))
                if (
                    to_timestamp is None
                    and from_timestamp is not None
                    and expected_count is not None
                    and len(jpegs) >= expected_count
                ):
                    break
    else:
        assert tv_io is not None
        tol = min(1e-3, 0.25 / fps) if fps and fps > 0 else 1e-3
        read_kwargs: dict[str, Any] = {"pts_unit": "sec"}
        if from_timestamp is not None:
            read_kwargs["start_pts"] = max(0.0, from_timestamp - tol)
        if to_timestamp is not None:
            read_kwargs["end_pts"] = max(0.0, to_timestamp - tol)
        video_tensor, _audio, _info = tv_io.read_video(str(video_path), **read_kwargs)
        for frame in video_tensor:
            arr = frame.numpy() if hasattr(frame, "numpy") else frame
            jpegs.append(_encode_jpeg_pil(pil_image.fromarray(arr), image_size))
        if (
            to_timestamp is None
            and from_timestamp is not None
            and expected_count is not None
            and len(jpegs) > expected_count
        ):
            jpegs = jpegs[:expected_count]

    if (
        expected_count is not None
        and jpegs
        and abs(len(jpegs) - expected_count) == 1
    ):
        # Encoders often drop or add one frame at an episode boundary; trim or
        # hold the last frame instead of rejecting the whole episode.
        ep_label = f" for episode {episode}" if episode is not None else ""
        warnings.warn(
            f"Decoded {len(jpegs)} video frames{ep_label} from {video_path}, expected "
            f"{expected_count}; {'trimmed the extra frame' if len(jpegs) > expected_count else 'repeated the last frame'}",
            stacklevel=2,
        )
        jpegs = jpegs[:expected_count] if len(jpegs) > expected_count else [*jpegs, jpegs[-1]]
    if expected_count is not None and len(jpegs) != expected_count:
        ep_label = f" for episode {episode}" if episode is not None else ""
        raise ValueError(
            f"Video frame count mismatch{ep_label}: decoded {len(jpegs)} frames "
            f"from {video_path}, expected {expected_count}"
        )
    return jpegs


def _build_lerobot_run(
    indexed_rows: list[tuple[tuple[int, int], dict[str, Any]]],
    name: str,
    source: str,
    info: dict[str, Any] | None = None,
    *,
    field_mapping: FieldMapping | None = None,
    dt: float | None = None,
    resample_irregular: bool = False,
    fps: float | None = None,
    dt_tol: float | None = None,
    method: str = "linear",
    action_method: str = "zoh",
    jpegs: list[bytes] | None = None,
    seed: int | None = None,
) -> tuple[Run, float]:
    from statistics import median
    has_timestamp = all(
        "timestamp" in row and row["timestamp"] is not None for _, row in indexed_rows
    )
    has_frame_index = all(
        "frame_index" in row and row["frame_index"] is not None
        for _, row in indexed_rows
    )
    has_index = all(
        "index" in row and row["index"] is not None for _, row in indexed_rows
    )

    if has_timestamp and has_frame_index:
        indexed_rows.sort(
            key=lambda item: (item[1]["timestamp"], item[1]["frame_index"], item[0])
        )
    elif has_timestamp:
        indexed_rows.sort(key=lambda item: (item[1]["timestamp"], item[0]))
    elif has_frame_index:
        indexed_rows.sort(key=lambda item: (item[1]["frame_index"], item[0]))
    elif has_index:
        indexed_rows.sort(key=lambda item: (item[1]["index"], item[0]))
    else:
        indexed_rows.sort(key=lambda item: item[0])

    rows = [row for _, row in indexed_rows]
    if jpegs is not None and len(jpegs) != len(rows):
        raise ValueError(
            f"Video frame count mismatch: got {len(jpegs)} JPEG frames for {len(rows)} rows"
        )
    use_default_state = field_mapping is None or field_mapping.state is None
    use_default_action = field_mapping is None or field_mapping.action is None

    state_names: list[str] | None = None
    action_names: list[str] | None = None
    if use_default_state:
        first_state = rows[0]["observation.state"]
        if not isinstance(first_state, (list, tuple)):
            raise ValueError("Expected sequence values for observation.state and action")
        if not first_state:
            raise ValueError("Include state and action signals")
        state_names = _lerobot_feature_names(
            info, "observation.state", "State", len(first_state)
        )
    if use_default_action:
        first_action = rows[0]["action"]
        if not isinstance(first_action, (list, tuple)):
            raise ValueError("Expected sequence values for observation.state and action")
        if not first_action:
            raise ValueError("Include state and action signals")
        action_names = _lerobot_feature_names(
            info, "action", "Action", len(first_action)
        )

    has_reward = any("next.reward" in row and row["next.reward"] is not None for row in rows)
    result = Run(name, source, has_rewards=has_reward)
    if seed is not None:
        result.seed = int(seed)
    mapped_state = mapped_action = None
    if field_mapping is not None and field_mapping.state is not None:
        mapped_state = _lerobot_mapped_names(info, rows[0], field_mapping.state, field_mapping)
    if field_mapping is not None and field_mapping.action is not None:
        mapped_action = _lerobot_mapped_names(info, rows[0], field_mapping.action, field_mapping)
    for idx, row in enumerate(rows):
        if use_default_state:
            assert state_names is not None
            state_vals = row["observation.state"]
            if (
                not isinstance(state_vals, (list, tuple))
                or len(state_vals) != len(state_names)
            ):
                raise ValueError("Inconsistent state or action width in LeRobot episode")
            state = {k: float(v) for k, v in zip(state_names, state_vals, strict=True)}
        else:
            assert field_mapping is not None and field_mapping.state is not None
            state = _expand_parquet_fields(row, field_mapping.state, mapped_state)

        if use_default_action:
            assert action_names is not None
            action_vals = row["action"]
            if (
                not isinstance(action_vals, (list, tuple))
                or len(action_vals) != len(action_names)
            ):
                raise ValueError("Inconsistent state or action width in LeRobot episode")
            action = {
                k: float(v) for k, v in zip(action_names, action_vals, strict=True)
            }
        else:
            assert field_mapping is not None and field_mapping.action is not None
            action = _expand_parquet_fields(row, field_mapping.action, mapped_action)

        if field_mapping is not None:
            state, action = field_mapping.apply(state, action)
        reward = (
            float(row["next.reward"])
            if has_reward and row.get("next.reward") is not None
            else 0.0
        )
        jpeg = jpegs[idx] if jpegs is not None else None
        result.log(state, action, reward=reward, jpeg=jpeg)

    outcome = _lerobot_outcome(rows)
    if outcome is not None:
        result.outcome = outcome

    has_any_timestamp_col = any("timestamp" in row for row in rows)
    times = [row.get("timestamp") for row in rows] if has_any_timestamp_col else None
    effective_fps = _validate_fps(fps) if fps is not None else _lerobot_fps(info)
    _validate_dt_tol(dt_tol)
    if dt is not None:
        target_dt = _check_dt_range(dt)
        if times is None or any(t is None for t in times):
            raise ValueError("Cannot resample LeRobot episode without complete timestamps")
        return resample(
            result, times, dt=target_dt, method=method, action_method=action_method
        ), target_dt
    try:
        out_dt = _lerobot_interval(
            times, fps=effective_fps, sample_count=len(rows), dt_tol=dt_tol
        )
        return result, out_dt
    except ValueError:
        if not resample_irregular or times is None or any(t is None for t in times):
            raise
        deltas = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        target_dt = float(median(deltas))
        if effective_fps is not None:
            target_dt = _snap_dt_to_fps(target_dt, effective_fps, dt_tol=dt_tol)
        target_dt = _check_dt_range(target_dt)
        return resample(
            result, times, dt=target_dt, method=method, action_method=action_method
        ), target_dt


def lerobot_episodes(
    path: str | Path,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> list[int]:
    """List sorted episode indices in a LeRobot parquet shard, v2/v3 directory, or HF Hub repo ID."""
    if _is_hf_repo_id(path):
        dataset = _lerobot_hub_dataset(str(path), revision=revision, cache_dir=cache_dir)
        ep_index = _load_episode_index(dataset)
        if ep_index is not None:
            return sorted(ep_index)
        pq = _require_extra("pyarrow.parquet", "logs", "the 'lerobot' adapter")
        episodes: set[int] = set()
        for shard in dataset["shards"]:
            local = _ensure_dataset_file(dataset, shard)
            pf = pq.ParquetFile(str(local))
            if "episode_index" not in pf.schema_arrow.names:
                raise ValueError(
                    f'Missing required column "episode_index" in {shard}'
                )
            col = pq.read_table(str(local), columns=["episode_index"])["episode_index"]
            episodes.update(int(x) for x in col.to_pylist() if x is not None)
        return sorted(episodes)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"LeRobot path not found: {p}")
    if p.is_dir():
        dataset = _lerobot_layout(p)
        ep_index = _load_episode_index(dataset)
        if ep_index is not None:
            return sorted(ep_index)
        pq = _require_extra("pyarrow.parquet", "logs", "the 'lerobot' adapter")
        episodes = set()
        for shard in dataset["shards"]:
            pf = pq.ParquetFile(str(shard))
            if "episode_index" not in pf.schema_arrow.names:
                raise ValueError(
                    f'Missing required column "episode_index" in {shard}'
                )
            col = pq.read_table(str(shard), columns=["episode_index"])[
                "episode_index"
            ]
            episodes.update(int(x) for x in col.to_pylist() if x is not None)
        return sorted(episodes)
    if p.is_file():
        pq = _require_extra("pyarrow.parquet", "logs", "the 'lerobot' adapter")
        pf = pq.ParquetFile(str(p))
        if "episode_index" not in pf.schema_arrow.names:
            raise ValueError(f'Missing required column "episode_index" in {p}')
        col = pq.read_table(str(p), columns=["episode_index"])["episode_index"]
        return sorted({int(x) for x in col.to_pylist() if x is not None})
    raise ValueError(f"Unsupported LeRobot path: {p}")


class LeRobotAdapter:
    """Adapter for LeRobot Parquet shards, v2/v3 dataset directories, and HF Hub repo IDs."""

    name: str = "lerobot"
    extra: str | None = "logs"

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if p.is_dir():
            if not (p / "meta" / "info.json").is_file() or not (p / "data").is_dir():
                return False
            try:
                _lerobot_layout(p)
                return True
            except ValueError:
                return False
        if not p.is_file():
            return False
        try:
            with p.open("rb") as fh:
                head = fh.read(4)
        except OSError:
            return False
        is_parquet = head == _PARQUET_MAGIC
        if not is_parquet and p.suffix.lower() != ".parquet":
            return False
        pq = _try_import("pyarrow.parquet")
        if pq is None:
            return is_parquet or p.suffix.lower() == ".parquet"
        if not is_parquet:
            return False
        try:
            schema = pq.read_schema(p)
        except Exception:
            return False
        return {"episode_index", "timestamp"}.issubset(schema.names)

    def episodes(
        self,
        path: str | Path,
        *,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> list[EpisodeRef]:
        if _is_hf_repo_id(path):
            repo_id = str(path)
            task = repo_id.rstrip("/").split("/")[-1]
            return [
                EpisodeRef(
                    id=ep_id,
                    task=task,
                    seed=ep_id,
                    source="Hardware",
                    meta={"episode_index": ep_id},
                )
                for ep_id in lerobot_episodes(
                    repo_id, revision=revision, cache_dir=cache_dir
                )
            ]
        pq = _require_extra("pyarrow.parquet", self.extra, f"the {self.name!r} adapter")
        p = Path(path)
        if p.is_dir():
            return [
                EpisodeRef(
                    id=ep_id,
                    task=p.name,
                    seed=ep_id,
                    source="Hardware",
                    meta={"episode_index": ep_id},
                )
                for ep_id in lerobot_episodes(p)
            ]
        schema_names = set(pq.read_schema(p).names)
        if "episode_index" not in schema_names:
            raise ValueError(f"Expected 'episode_index' column in {p}")
        cols = ["episode_index"]
        has_task = "task" in schema_names
        has_task_index = "task_index" in schema_names
        if has_task:
            cols.append("task")
        elif has_task_index:
            cols.append("task_index")
        table = pq.read_table(p, columns=cols)
        counts: dict[int, int] = {}
        tasks: dict[int, str] = {}
        for row in table.to_pylist():
            ep_id = int(row["episode_index"])
            counts[ep_id] = counts.get(ep_id, 0) + 1
            if ep_id not in tasks:
                if has_task and row["task"] is not None:
                    tasks[ep_id] = str(row["task"])
                elif has_task_index and row["task_index"] is not None:
                    tasks[ep_id] = f"task_{row['task_index']}"
                else:
                    tasks[ep_id] = p.stem
        return [
            EpisodeRef(
                id=ep_id,
                task=tasks[ep_id],
                seed=ep_id,
                source="Hardware",
                meta={"episode_index": ep_id, "frames": counts[ep_id]},
            )
            for ep_id in sorted(counts)
        ]

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
        *,
        dt: float | None = None,
        resample_irregular: bool = False,
        fps: float | None = None,
        dt_tol: float | None = None,
        method: str = "linear",
        action_method: str = "zoh",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        decode_video: bool = False,
        camera: str | None = None,
        image_size: int = 224,
    ) -> tuple[Run, float]:
        revision = revision if revision is not None else ref.meta.get("revision")
        cache_dir = cache_dir if cache_dir is not None else ref.meta.get("cache_dir")
        decode_video = bool(decode_video or ref.meta.get("decode_video", False))
        camera = camera if camera is not None else ref.meta.get("camera")
        if image_size == 224 and "image_size" in ref.meta:
            image_size = ref.meta["image_size"]
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 0:
            raise ValueError(f"image_size must be a non-negative integer, got {image_size!r}")

        field_mapping = load_mapping(mapping)
        ep_id = _episode_id(ref.meta.get("episode_index", ref.id))
        state_cols = (
            field_mapping.state
            if field_mapping is not None and field_mapping.state is not None
            else None
        )
        action_cols = (
            field_mapping.action
            if field_mapping is not None and field_mapping.action is not None
            else None
        )
        name = ref.name or f"episode_{ep_id}"
        source = ref.source or "Hardware"

        dataset: dict[str, Any] | None = None
        if _is_hf_repo_id(path):
            dataset = _lerobot_hub_dataset(
                str(path), revision=revision, cache_dir=cache_dir
            )
        else:
            p = Path(path)
            if p.is_dir():
                dataset = _lerobot_layout(p)

        if dataset is not None:
            _require_extra("pyarrow.parquet", self.extra, f"the {self.name!r} adapter")
            indexed_rows, entry = _collect_dataset_rows(
                dataset, ep_id, state_cols=state_cols, action_cols=action_cols
            )
            jpegs: list[bytes] | None = None
            if decode_video and image_size > 0:
                video_path, from_ts, to_ts = _resolve_lerobot_video(
                    dataset, ep_id, entry, camera
                )
                jpegs = _decode_video_frames(
                    video_path,
                    image_size=image_size,
                    from_timestamp=from_ts,
                    to_timestamp=to_ts,
                    expected_count=len(indexed_rows),
                    fps=_lerobot_fps(dataset["info"]),
                    episode=ep_id,
                )
            return _build_lerobot_run(
                indexed_rows,
                name,
                source,
                info=dataset["info"],
                field_mapping=field_mapping,
                dt=dt,
                resample_irregular=resample_irregular,
                fps=fps,
                dt_tol=dt_tol,
                method=method,
                action_method=action_method,
                jpegs=jpegs,
                seed=ep_id,
            )

        p = Path(path)
        _require_extra("pyarrow.parquet", self.extra, f"the {self.name!r} adapter")
        if not p.exists():
            raise FileNotFoundError(f"LeRobot path not found: {p}")
        if not p.is_file():
            raise ValueError(f"Unsupported LeRobot path: {p}")
        if decode_video and image_size > 0:
            raise ValueError(
                f"Cannot decode video from a standalone parquet shard ({p}); "
                "pass a LeRobot dataset directory or Hugging Face Hub repo ID"
            )
        indexed_rows = _read_shard_rows(
            p, ep_id, 0, state_cols=state_cols, action_cols=action_cols
        )
        if not indexed_rows:
            raise ValueError(f"Episode {ep_id} not found in {p}")
        return _build_lerobot_run(
            indexed_rows,
            name,
            source,
            info=None,
            field_mapping=field_mapping,
            dt=dt,
            resample_irregular=resample_irregular,
            fps=fps,
            dt_tol=dt_tol,
            method=method,
            action_method=action_method,
            seed=ep_id,
        )


def _extract_joint_state_group(
    msg: Any,
    names: list[str],
    sorted_names: list[str],
    fields: list[str] | None,
    default_field: str,
    topic: str | None = None,
) -> dict[str, float]:
    def _array_map(attr: str) -> dict[str, float]:
        values = getattr(msg, attr, None)
        if values is None or len(values) != len(names):
            raise ValueError(
                f"JointState field {attr!r} missing or length does not match joint names"
            )
        mapped: dict[str, float] = {}
        for name, value in zip(names, values, strict=True):
            number = float(value)
            if not math.isfinite(number):
                where = f" on topic {topic!r}" if topic else ""
                raise ValueError(
                    f"Non-finite value {value!r} for JointState {attr} of joint "
                    f"{name!r}{where}; remove or interpolate NaN/Inf before ingestion"
                )
            mapped[name] = number
        return mapped

    if fields is None:
        arr = _array_map(default_field)
        if default_field == "position":
            return {k: float(arr[k]) for k in sorted_names}
        return {f"{k} {default_field}": float(arr[k]) for k in sorted_names}

    out: dict[str, float] = {}
    cache: dict[str, dict[str, float]] = {}

    def _get_map(attr: str) -> dict[str, float]:
        if attr not in cache:
            cache[attr] = _array_map(attr)
        return cache[attr]

    for selector in fields:
        if selector in ("position", "velocity", "effort"):
            arr = _get_map(selector)
            for k in sorted_names:
                label = k if selector == "position" else f"{k} {selector}"
                out[label] = float(arr[k])
        elif "." in selector:
            attr, joint = selector.split(".", 1)
            if attr not in ("position", "velocity", "effort"):
                raise ValueError(
                    f"Unknown JointState field {selector!r}; expected position, velocity, or effort"
                )
            arr = _get_map(attr)
            if joint not in arr:
                raise ValueError(
                    f"Unknown joint {joint!r} in JointState. Available: {', '.join(sorted_names)}"
                )
            out[selector] = float(arr[joint])
        else:
            arr = _get_map(default_field)
            if selector not in arr:
                raise ValueError(
                    f"Unknown JointState field or joint {selector!r}. Available: position, velocity, effort, {', '.join(sorted_names)}"
                )
            label = selector if default_field == "position" else f"{selector} {default_field}"
            out[label] = float(arr[selector])
    return out


def _topic_order(topic: str) -> tuple[bool, bool, str]:
    """Put the measured joint states ahead of command and leader topics."""
    return bool(COMMAND_WORDS.search(topic)), topic != "/joint_states", topic


class Ros2McapAdapter:
    """Adapter for ROS 2 MCAP recordings (CDR JointState messages)."""

    name: str = "ros2_mcap"
    extra: str | None = "logs"

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            with p.open("rb") as fh:
                head = fh.read(len(_MCAP_MAGIC))
        except OSError:
            return False
        return head == _MCAP_MAGIC or (not head and p.suffix.lower() == ".mcap")

    def episodes(self, path: str | Path) -> list[EpisodeRef]:
        mcap_decoder = _require_extra(
            "mcap_ros2.decoder", self.extra, f"the {self.name!r} adapter"
        )
        _require_extra(
            "mcap.reader", self.extra, f"the {self.name!r} adapter"
        )
        p = Path(path)
        joint_topics: dict[str, dict[str, Any]] = {}
        all_topics: dict[str, dict[str, Any]] = {}
        with p.open("rb") as fh:
            reader, summary = open_mcap(fh, decoder_factories=[mcap_decoder.DecoderFactory()])
            if summary is not None:
                counts = summary.statistics.channel_message_counts
                for ch_id, channel in summary.channels.items():
                    schema = summary.schemas.get(channel.schema_id)
                    schema_name = schema.name if schema is not None else ""
                    info = {
                        "topic": channel.topic,
                        "schema": schema_name,
                        "messages": counts.get(ch_id, 0),
                    }
                    all_topics[channel.topic] = info
                    if schema_name == "sensor_msgs/msg/JointState":
                        joint_topics[channel.topic] = info
            else:
                for schema, channel, _message in reader.iter_messages(log_time_order=False):
                    topic = channel.topic
                    schema_name = schema.name if schema is not None else ""
                    info = all_topics.setdefault(
                        topic, {"topic": topic, "schema": schema_name, "messages": 0}
                    )
                    info["messages"] += 1
                    if schema_name == "sensor_msgs/msg/JointState":
                        joint_topics[topic] = info
        selected = joint_topics or all_topics
        return [
            EpisodeRef(
                id=topic,
                task=p.stem,
                seed=0,
                source="Hardware",
                meta=dict(selected[topic]),
            )
            for topic in sorted(selected, key=_topic_order)
        ]

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
        *,
        dt: float | None = None,
        resample_irregular: bool = False,
        fps: float | None = None,
        dt_tol: float | None = None,
        method: str = "linear",
        action_method: str = "zoh",
    ) -> tuple[Run, float]:
        from statistics import median

        mcap_decoder = _require_extra(
            "mcap_ros2.decoder", self.extra, f"the {self.name!r} adapter"
        )
        _require_extra(
            "mcap.reader", self.extra, f"the {self.name!r} adapter"
        )
        field_mapping = load_mapping(mapping)
        fps_val = _validate_fps(fps)
        _validate_dt_tol(dt_tol)
        topic = ref.meta.get("topic")
        if topic is None:
            topic = (
                ref.id
                if isinstance(ref.id, str) and ref.id.startswith("/")
                else "/joint_states"
            )
        result = Run(ref.name or str(ref.id), ref.source or "Hardware")
        times: list[int] = []
        state_fields = field_mapping.state if field_mapping is not None else None
        action_fields = field_mapping.action if field_mapping is not None else None
        with Path(path).open("rb") as fh:
            reader, _summary = open_mcap(fh, decoder_factories=[mcap_decoder.DecoderFactory()])
            for _schema, _channel, message, msg in reader.iter_decoded_messages(
                topics=[topic]
            ):
                names = list(msg.name)
                if len(set(names)) != len(names) or not names:
                    raise ValueError("Expected unique joint names")
                sorted_names = sorted(names)
                state = _extract_joint_state_group(
                    msg, names, sorted_names, state_fields, "position", topic=topic
                )
                action = _extract_joint_state_group(
                    msg, names, sorted_names, action_fields, "effort", topic=topic
                )
                if field_mapping is not None:
                    state, action = field_mapping.apply(state, action)
                result.log(state, action)
                times.append(message.log_time)
        if len(times) < 2:
            raise ValueError("Need at least two samples")
        t0 = times[0]
        rel_times = [(t - t0) * 1e-9 for t in times]
        if dt is not None:
            target_dt = _check_dt_range(dt)
            return resample(
                result, rel_times, dt=target_dt, method=method, action_method=action_method
            ), target_dt
        try:
            out_dt = interval(rel_times, fps=fps_val, dt_tol=dt_tol)
            return result, out_dt
        except ValueError:
            if not resample_irregular:
                raise
            deltas = [rel_times[i + 1] - rel_times[i] for i in range(len(rel_times) - 1)]
            target_dt = float(median(deltas))
            if fps_val is not None:
                target_dt = _snap_dt_to_fps(target_dt, fps_val, dt_tol=dt_tol)
            target_dt = _check_dt_range(target_dt)
            return resample(
                result, rel_times, dt=target_dt, method=method, action_method=action_method
            ), target_dt


def _apply_mapping_to_run(
    run: Run, field_mapping: FieldMapping | None
) -> Run:
    """Apply a FieldMapping (selection, renames, units) to an already-loaded Run."""
    if field_mapping is None:
        return run
    if run.schema is None:
        return run
    state_names, action_names = run.schema
    n_state = len(state_names)
    n_action = len(action_names)
    out = Run(run.name, run.source)
    for row in run.frames:
        reward = row[0]
        raw_state = dict(zip(state_names, row[1 : 1 + n_state]))
        raw_action = dict(zip(action_names, row[1 + n_state : 1 + n_state + n_action]))
        jpeg = base64.b64decode(row[-1]) if row[-1] is not None else None
        # A joint can be in both groups, so each selection looks in its own group first.
        from_state = {**raw_action, **raw_state}
        from_action = {**raw_state, **raw_action}
        if field_mapping.state is not None:
            missing = [k for k in field_mapping.state if k not in from_state]
            if missing:
                raise ValueError(
                    f"Unknown state field(s): {', '.join(missing)}"
                )
            state = {k: from_state[k] for k in field_mapping.state}
        else:
            state = raw_state
        if field_mapping.action is not None:
            missing = [k for k in field_mapping.action if k not in from_action]
            if missing:
                raise ValueError(
                    f"Unknown action field(s): {', '.join(missing)}"
                )
            action = {k: from_action[k] for k in field_mapping.action}
        else:
            action = raw_action
        state, action = field_mapping.apply(state, action)
        out.log(state, action, reward=reward, jpeg=jpeg)
    for attr in ("has_rewards", "time_origin", "policy", "motion", "skeleton", "resampled", "episode", "seed"):
        if hasattr(run, attr):
            setattr(out, attr, getattr(run, attr))
    return out


class RosbagAdapter:
    """Adapter for ROS 1 .bag and ROS 2 .db3 bags via rosbags."""

    name: str = "rosbag"
    extra: str | None = "ros"

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if p.is_dir():
            return (p / "metadata.yaml").is_file() and any(p.glob("*.db3"))
        if not p.is_file():
            return False
        suffix = p.suffix.lower()
        try:
            with p.open("rb") as fh:
                head = fh.read(len(_SQLITE_MAGIC))
        except OSError:
            return False
        if head.startswith(_ROSBAG_MAGIC):
            return True
        if suffix == ".bag":
            return True
        if suffix == ".db3":
            return not head or head.startswith(_SQLITE_MAGIC)
        return False

    def episodes(self, path: str | Path) -> list[EpisodeRef]:
        _require_extra("rosbags.highlevel", self.extra, f"the {self.name!r} adapter")
        from contextlib import closing
        from .rosbags_adapter import JOINT_STATE_TYPES, _import_rosbags, _open_bag

        p = Path(path)
        any_reader_cls, any_reader_error = _import_rosbags()
        joint_topics: dict[str, dict[str, Any]] = {}
        all_topics: dict[str, dict[str, Any]] = {}
        with closing(_open_bag(p, any_reader_cls, any_reader_error)) as reader:
            for conn in reader.connections:
                info = {
                    "topic": conn.topic,
                    "schema": conn.msgtype,
                    "messages": getattr(conn, "msgcount", 0),
                }
                all_topics[conn.topic] = info
                if conn.msgtype in JOINT_STATE_TYPES:
                    joint_topics[conn.topic] = info
        selected = joint_topics or all_topics
        return [
            EpisodeRef(
                id=topic,
                task=p.stem,
                seed=0,
                source="Hardware",
                meta=dict(selected[topic]),
            )
            for topic in sorted(selected, key=_topic_order)
        ]

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    ) -> tuple[Run, float]:
        _require_extra("rosbags.highlevel", self.extra, f"the {self.name!r} adapter")
        field_mapping = load_mapping(mapping)
        topic = ref.meta.get("topic")
        if topic is None:
            topic = (
                ref.id
                if isinstance(ref.id, str) and ref.id.startswith("/")
                else "/joint_states"
            )
        action_mode = ref.meta.get("action", "auto")
        run, dt = rosbag(
            path,
            ref.name or str(ref.id),
            topic=topic,
            source=ref.source or "Hardware",
            action=action_mode,
        )
        return _apply_mapping_to_run(run, field_mapping), dt


class Hdf5Adapter:
    """Adapter for robomimic, LIBERO, and ALOHA HDF5 files."""

    name: str = "hdf5"
    extra: str | None = "hdf5"

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            with p.open("rb") as fh:
                head = fh.read(len(_HDF5_MAGIC))
        except OSError:
            return False
        if head == _HDF5_MAGIC:
            return True
        return p.suffix.lower() in (".h5", ".hdf5")

    def episodes(self, path: str | Path) -> list[EpisodeRef]:
        _require_extra("h5py", self.extra, f"the {self.name!r} adapter")
        p = Path(path)
        keys = hdf5_episodes(p)
        refs: list[EpisodeRef] = []
        for idx, key in enumerate(keys):
            m = re.fullmatch(r"demo_(\d+)", key)
            seed = int(m.group(1)) if m else idx
            refs.append(
                EpisodeRef(
                    id=key,
                    task=p.stem,
                    seed=seed,
                    source="Hardware",
                    meta={"demo": key, "episode_index": idx},
                )
            )
        return refs

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    ) -> tuple[Run, float]:
        _require_extra("h5py", self.extra, f"the {self.name!r} adapter")
        field_mapping = load_mapping(mapping)
        demo = ref.meta.get("demo")
        if demo is None:
            if isinstance(ref.id, int) and not isinstance(ref.id, bool):
                demo = ref.id
            elif isinstance(ref.id, str) and ref.id.strip():
                demo = ref.id
        run, dt = hdf5(
            path,
            ref.name or str(ref.id),
            demo=demo,
            dt=ref.meta.get("dt"),
            source=ref.source or "Hardware",
        )
        return _apply_mapping_to_run(run, field_mapping), dt


_TABULAR_TIME_NAMES = ("t", "time", "timestamp", "timestamps", "time_s", "sec", "seconds")
_TABULAR_REWARD_NAMES = ("reward", "rewards", "rew", "next.reward")
_TABULAR_EPISODE_NAMES = ("episode", "episode_index", "ep", "episode_id")
_TABULAR_SEED_NAMES = ("seed",)
_TABULAR_STATE_EXACT = frozenset({"state", "obs", "observation", "pos", "position"})
_TABULAR_STATE_PREFIXES = (
    "q_",
    "q.",
    "state_",
    "state.",
    "obs_",
    "obs.",
    "observation_",
    "observation.",
    "pos_",
    "pos.",
    "position_",
    "position.",
    "joint_",
    "joint.",
)
_TABULAR_ACTION_EXACT = frozenset({"cmd", "action", "act", "torque", "tau", "ctrl", "u"})
_TABULAR_ACTION_PREFIXES = (
    "cmd_",
    "cmd.",
    "action_",
    "action.",
    "act_",
    "act.",
    "torque_",
    "torque.",
    "tau_",
    "tau.",
    "ctrl_",
    "ctrl.",
    "u_",
    "u.",
)


def _first_matching_col(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {h.lower(): h for h in headers}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def _infer_tabular_schema(headers: list[str]) -> dict[str, Any]:
    time_col = _first_matching_col(headers, _TABULAR_TIME_NAMES)
    reward_col = _first_matching_col(headers, _TABULAR_REWARD_NAMES)
    episode_col = _first_matching_col(headers, _TABULAR_EPISODE_NAMES)
    seed_col = _first_matching_col(headers, _TABULAR_SEED_NAMES)
    reserved = {c for c in (time_col, reward_col, episode_col, seed_col) if c is not None}
    state_cols: list[str] = []
    action_cols: list[str] = []
    for col in headers:
        if col in reserved:
            continue
        low = col.lower()
        if low in _TABULAR_STATE_EXACT or low.startswith(_TABULAR_STATE_PREFIXES):
            state_cols.append(col)
        elif low in _TABULAR_ACTION_EXACT or low.startswith(_TABULAR_ACTION_PREFIXES):
            action_cols.append(col)
    return {
        "time": time_col,
        "reward": reward_col,
        "episode": episode_col,
        "seed": seed_col,
        "state": state_cols,
        "action": action_cols,
    }


def _read_tabular_headers_and_rows(path: Path) -> tuple[list[str], list[dict[str, Any]] | None]:
    import csv

    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            headers = next(reader, None)
            if not headers:
                raise ValueError(f"Empty CSV file: {path}")
            return list(headers), None
    if suffix in (".parquet", ".pq"):
        pq = _require_extra("pyarrow.parquet", "logs", "Parquet tabular files")
        schema = pq.read_schema(str(path))
        return list(schema.names), None
    raise ValueError(f"Unsupported tabular file extension {suffix!r}: {path}")


class TabularAdapter:
    """Adapter for CSV, TSV, and generic (non-LeRobot) Parquet logs."""

    name: str = "tabular"
    extra: str | None = None

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        suffix = p.suffix.lower()
        if suffix in (".csv", ".tsv"):
            try:
                with p.open("rb") as fh:
                    sample = fh.read(512)
            except OSError:
                return False
            if not sample or b"\x00" in sample:
                return False
            return True
        if suffix in (".parquet", ".pq"):
            pq = _try_import("pyarrow.parquet")
            if pq is None:
                # Defer to LeRobotAdapter when pyarrow is unavailable so
                # detection remains unambiguous.
                return False
            try:
                schema = pq.read_schema(p)
            except Exception:
                return False
            return not {"episode_index", "timestamp"}.issubset(schema.names)
        return False

    def episodes(self, path: str | Path) -> list[EpisodeRef]:
        import csv
        from .tabular import _parse_episode_id, _parse_seed

        p = Path(path)
        headers, _ = _read_tabular_headers_and_rows(p)
        inferred = _infer_tabular_schema(headers)
        ep_col = inferred["episode"]
        seed_col = inferred["seed"]
        if ep_col is None:
            seed_val = 0
            if seed_col is not None:
                if p.suffix.lower() in (".csv", ".tsv"):
                    delim = "\t" if p.suffix.lower() == ".tsv" else ","
                    with p.open("r", encoding="utf-8-sig", newline="") as fh:
                        reader = csv.DictReader(fh, delimiter=delim)
                        first = next(reader, None)
                        if first is not None and first.get(seed_col) not in (None, ""):
                            seed_val = _parse_seed(first[seed_col], column=seed_col, row=2)
                else:
                    pq = _require_extra("pyarrow.parquet", "logs", "Parquet tabular files")
                    table = pq.read_table(str(p), columns=[seed_col])
                    if table.num_rows > 0:
                        val = table.column(seed_col)[0].as_py()
                        if val is not None:
                            seed_val = _parse_seed(val, column=seed_col, row=1)
            return [
                EpisodeRef(
                    id=0,
                    task=p.stem,
                    seed=seed_val,
                    source="Hardware",
                    meta={"episode_index": 0, "episode": None, "schema": inferred},
                )
            ]

        seen: dict[str, int | None] = {}
        cols_to_read = [ep_col] + ([seed_col] if seed_col is not None else [])
        if p.suffix.lower() in (".csv", ".tsv"):
            delim = "\t" if p.suffix.lower() == ".tsv" else ","
            with p.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                for row_num, row in enumerate(reader, start=2):
                    if not row:
                        continue
                    ep_id = _parse_episode_id(row[ep_col], column=ep_col, row=row_num)
                    if ep_id not in seen:
                        s_val = None
                        if seed_col is not None and row.get(seed_col) not in (None, ""):
                            s_val = _parse_seed(row[seed_col], column=seed_col, row=row_num)
                        seen[ep_id] = s_val
        else:
            pq = _require_extra("pyarrow.parquet", "logs", "Parquet tabular files")
            table = pq.read_table(str(p), columns=cols_to_read)
            ep_vals = table.column(ep_col).to_pylist()
            s_vals = table.column(seed_col).to_pylist() if seed_col is not None else [None] * len(ep_vals)
            for row_idx, (ep_raw, s_raw) in enumerate(zip(ep_vals, s_vals)):
                ep_id = _parse_episode_id(ep_raw, column=ep_col, row=row_idx + 1)
                if ep_id not in seen:
                    s_val = (
                        _parse_seed(s_raw, column=seed_col, row=row_idx + 1)
                        if s_raw is not None
                        else None
                    )
                    seen[ep_id] = s_val

        refs: list[EpisodeRef] = []
        for idx, (ep_id, s_val) in enumerate(seen.items()):
            if s_val is None:
                try:
                    s_val = _parse_seed(ep_id, column=ep_col, row=1)
                except ValueError:
                    s_val = idx
            refs.append(
                EpisodeRef(
                    id=ep_id,
                    task=p.stem,
                    seed=s_val,
                    source="Hardware",
                    meta={"episode_index": idx, "episode": ep_id, "schema": inferred},
                )
            )
        return refs

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    ) -> tuple[Run, float]:
        p = Path(path)
        field_mapping = load_mapping(mapping)
        headers, _ = _read_tabular_headers_and_rows(p)
        inferred = _infer_tabular_schema(headers)
        time_col = ref.meta.get("time_col") or inferred["time"]
        if time_col is None:
            raise ValueError(
                f"Could not infer timestamp column in {p} (available: {', '.join(headers)}). "
                "Use `policydiff tabular --time COL --state ... --action ...` for custom schemas."
            )
        state_cols = (
            field_mapping.state
            if field_mapping is not None and field_mapping.state is not None
            else inferred["state"]
        )
        action_cols = (
            field_mapping.action
            if field_mapping is not None and field_mapping.action is not None
            else inferred["action"]
        )
        if not state_cols or not action_cols:
            raise ValueError(
                f"Could not infer state/action columns in {p} (available: {', '.join(headers)}). "
                "Pass --map mapping.yaml with 'state' and 'action' column lists, or use `policydiff tabular`."
            )
        ep_col = ref.meta.get("episode_col", inferred["episode"])
        seed_col = ref.meta.get("seed_col", inferred["seed"])
        reward_col = ref.meta.get("reward_col", inferred["reward"])
        result = tabular(
            p,
            time=time_col,
            state=state_cols,
            action=action_cols,
            reward=reward_col,
            episode=ep_col,
            seed=seed_col,
            name=ref.name or p.stem,
            source=ref.source or "Hardware",
            dt=ref.meta.get("dt"),
            resample_irregular=bool(ref.meta.get("resample_irregular", False)),
        )
        if ep_col is not None:
            target_ep = ref.meta.get("episode")
            if target_ep is None:
                target_ep = str(ref.id)
            else:
                target_ep = str(target_ep)
            chosen = next((item for item in result if item[0].episode == target_ep), None)
            if chosen is None:
                if isinstance(ref.id, int) and 0 <= ref.id < len(result):
                    chosen = result[ref.id]
                else:
                    available = ", ".join(str(item[0].episode) for item in result)
                    raise ValueError(
                        f"Episode {target_ep!r} not found in {p}. Available: {available}"
                    )
            run, dt = chosen
        else:
            run, dt = result
        if field_mapping is not None and (field_mapping.renames or field_mapping.units):
            run = _apply_mapping_to_run(run, field_mapping)
        return run, dt


register_adapter(NativeAdapter())
register_adapter(LeRobotAdapter())
register_adapter(Ros2McapAdapter())
register_adapter(RosbagAdapter())
register_adapter(Hdf5Adapter())
register_adapter(TabularAdapter())


def isaac_sample(run, env, actions, index=0, reward=None, robot="robot"):
    """Log one environment from Isaac Lab before applying the next action."""
    obj = env.unwrapped.scene[robot]
    q = obj.data.joint_pos[index].detach().cpu().tolist()
    run.log(
        dict(zip(obj.joint_names, q, strict=True)),
        vector("Action", actions[index].detach().cpu().tolist()),
        reward,
    )


def isaac_batch_sample(
    recorder,
    env,
    actions,
    rewards=None,
    dones=None,
    robot="robot",
    *,
    truncated=None,
    indices=None,
):
    """Log all (or selected) Isaac Lab environments into a BatchedRecorder."""
    obj = env.unwrapped.scene[robot]
    joint_names = list(obj.joint_names)
    q_rows = _tolist(obj.data.joint_pos)
    act_rows = _tolist(actions)
    rew_rows = _tolist(rewards) if rewards is not None else None
    done_rows = _tolist(dones) if dones is not None else None
    trunc_rows = _tolist(truncated) if truncated is not None else None

    if indices is not None:
        selected = list(indices)
        q_rows = [q_rows[i] for i in selected]
        act_rows = [act_rows[i] for i in selected]
        if rew_rows is not None:
            rew_rows = [rew_rows[i] for i in selected]
        if done_rows is not None:
            done_rows = [done_rows[i] for i in selected]
        if trunc_rows is not None:
            trunc_rows = [trunc_rows[i] for i in selected]

    states = [dict(zip(joint_names, row, strict=True)) for row in q_rows]
    recorder.log(
        states,
        act_rows,
        rewards=rew_rows,
        dones=done_rows,
        truncated=trunc_rows,
    )
    return recorder


def lerobot(
    path,
    episode,
    name,
    source="Hardware",
    *,
    mapping=None,
    dt=None,
    resample_irregular=False,
    fps=None,
    dt_tol=None,
    method="linear",
    action_method="zoh",
    revision=None,
    cache_dir=None,
    decode_video=False,
    camera=None,
    image_size=224,
):
    """Read one episode from a LeRobot parquet shard, v2/v3 directory, or HF Hub repo ID."""
    return get_adapter("lerobot").load(
        path,
        EpisodeRef(id=episode, name=name, source=source),
        mapping=mapping,
        dt=dt,
        resample_irregular=resample_irregular,
        fps=fps,
        dt_tol=dt_tol,
        method=method,
        action_method=action_method,
        revision=revision,
        cache_dir=cache_dir,
        decode_video=decode_video,
        camera=camera,
        image_size=image_size,
    )


def pair_lerobot(
    path_a,
    path_b,
    episode_index,
    names=("A", "B"),
    *,
    source="Hardware",
    task=None,
    mapping=None,
    revision=None,
    cache_dir=None,
    decode_video=False,
    camera=None,
    image_size=224,
) -> dict[str, Any]:
    """Load the same ``episode_index`` from two LeRobot datasets and pair them by seed."""
    if not isinstance(names, (tuple, list)) or len(names) != 2:
        raise ValueError("names must be a 2-tuple of run names")
    ep_id = _episode_id(episode_index)
    run_a, dt_a = lerobot(
        path_a,
        ep_id,
        names[0],
        source=source,
        mapping=mapping,
        revision=revision,
        cache_dir=cache_dir,
        decode_video=decode_video,
        camera=camera,
        image_size=image_size,
    )
    run_b, dt_b = lerobot(
        path_b,
        ep_id,
        names[1],
        source=source,
        mapping=mapping,
        revision=revision,
        cache_dir=cache_dir,
        decode_video=decode_video,
        camera=camera,
        image_size=image_size,
    )
    if not math.isclose(dt_a, dt_b, rel_tol=1e-4, abs_tol=1e-9):
        raise ValueError(
            f"Sampling interval mismatch for episode {ep_id}: {dt_a} vs {dt_b}"
        )
    if task is None:
        task = (
            str(path_a).rstrip("/").split("/")[-1]
            if _is_hf_repo_id(path_a)
            else Path(path_a).name
        )
    ep = _build_episode(run_a, run_b, dt=dt_a, seed=ep_id, task=task)
    validate(ep)
    return ep


def _ros2_mcap(
    path,
    name,
    topic="/joint_states",
    source="Hardware",
    *,
    mapping=None,
    state=None,
    action=None,
    rate_hz=None,
    clock_topic=None,
    dt=None,
    resample_irregular=False,
    fps=None,
    dt_tol=None,
    method="linear",
    action_method="zoh",
    nan_policy=None,
    drop_nan=False,
    ffill_nan=False,
    warnings_out=None,
):
    """Implementation of :func:`ros2_mcap` (which wraps MCAP format errors)."""
    if clock_topic is not None and rate_hz is not None:
        raise ValueError(
            "Pass either 'rate_hz' or 'clock_topic', not both; "
            "rate_hz samples a fixed grid while clock_topic uses message timestamps"
        )
    if state is not None or action is not None:
        if mapping is not None:
            raise ValueError("Pass either 'mapping' or 'state'/'action', not both")
        if state is None or action is None:
            raise ValueError("Specify both state and action mappings")
        return ros2_mcap_topics(
            path,
            name,
            state=state,
            action=action,
            source=source,
            rate_hz=rate_hz,
            clock_topic=clock_topic,
            dt=dt,
            resample_irregular=resample_irregular,
            fps=fps,
            dt_tol=dt_tol,
            method=method,
            action_method=action_method,
            nan_policy=nan_policy,
            drop_nan=drop_nan,
            ffill_nan=ffill_nan,
            warnings_out=warnings_out,
        )
    if (
        rate_hz is not None
        or clock_topic is not None
        or nan_policy is not None
        or drop_nan
        or ffill_nan
        or warnings_out is not None
    ):
        if mapping is not None:
            raise ValueError(
                "Pass 'state' and 'action' when using rate_hz, clock_topic, or NaN handling options"
            )
        return ros2_mcap_topics(
            path,
            name,
            state=f"{topic}:position",
            action=f"{topic}:effort",
            source=source,
            rate_hz=rate_hz,
            clock_topic=clock_topic,
            dt=dt,
            resample_irregular=resample_irregular,
            fps=fps,
            dt_tol=dt_tol,
            method=method,
            action_method=action_method,
            nan_policy=nan_policy,
            drop_nan=drop_nan,
            ffill_nan=ffill_nan,
            warnings_out=warnings_out,
        )
    return get_adapter("ros2_mcap").load(
        path,
        EpisodeRef(id=topic, name=name, source=source, meta={"topic": topic}),
        mapping=mapping,
        dt=dt,
        resample_irregular=resample_irregular,
        fps=fps,
        dt_tol=dt_tol,
        method=method,
        action_method=action_method,
    )


def ros2_mcap(
    path,
    name,
    topic="/joint_states",
    source="Hardware",
    *,
    mapping=None,
    state=None,
    action=None,
    rate_hz=None,
    clock_topic=None,
    dt=None,
    resample_irregular=False,
    fps=None,
    dt_tol=None,
    method="linear",
    action_method="zoh",
    nan_policy=None,
    drop_nan=False,
    ffill_nan=False,
    warnings_out=None,
):
    """Read ROS 2 MCAP logs using MCAP log time.

    By default, reads CDR JointState packets with effort measurements on
    ``topic`` via the registered ``ros2_mcap`` adapter (optionally applying a
    :class:`FieldMapping`). Supply ``state`` and ``action`` topic/field
    mappings to read arbitrary supported ROS 2 topics onto a synchronized
    clock.
    """
    try:
        return _ros2_mcap(
            path,
            name,
            topic,
            source,
            mapping=mapping,
            state=state,
            action=action,
            rate_hz=rate_hz,
            clock_topic=clock_topic,
            dt=dt,
            resample_irregular=resample_irregular,
            fps=fps,
            dt_tol=dt_tol,
            method=method,
            action_method=action_method,
            nan_policy=nan_policy,
            drop_nan=drop_nan,
            ffill_nan=ffill_nan,
            warnings_out=warnings_out,
        )
    except Exception as exc:
        try:
            from mcap.exceptions import InvalidMagic
        except ImportError:
            InvalidMagic = None
        if InvalidMagic is not None and isinstance(exc, InvalidMagic):
            raise ValueError(
                f"Invalid MCAP file {path}: expected MCAP magic header ({exc})"
            ) from exc
        raise


def sb3(path, algo, env, name, seed, steps=1000):
    """Load a trusted local Stable-Baselines3 archive in a flat Box environment."""
    return record_gym(env, SB3Runner(path, algo, device="cpu"), name, seed, steps)


def skeleton(run, model_path, qpos):
    """Compute animated body origins from full MuJoCo qpos rows (world frame)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    positions = []
    for row in qpos:
        if len(row) != model.nq:
            raise ValueError(f"Expected {model.nq} qpos values")
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        positions.append(data.xpos[1:].round(6).tolist())
    if len(positions) != len(run.frames) or model.nbody < 3:
        raise ValueError(
            "Expected one pose per frame and at least two moving bodies"
        )
    run.skeleton = dict(parents=(model.body_parentid[1:] - 1).tolist(), poses=positions)
    return run


def tracking(a, b, signal, dt, max_shift=20, *, signals=None):
    """Estimate B's lag vs A by minimizing RMSE over a fixed central window.

    Accepts Run objects or run dicts from a saved recording (pass
    ``signals=episode['signals']``). See policydiff.simreal.tracking.
    """
    from .simreal import tracking as _tracking

    return _tracking(a, b, signal, dt, max_shift, signals=signals)


class TorchScriptRunner:
    """Run a trusted TorchScript policy archive on CPU under torch.no_grad()."""

    def __init__(self, path, *, allow_torchscript=False, dtype=None):
        path = Path(path)
        if not allow_torchscript:
            raise ValueError(
                f"{path.name} is a TorchScript archive, which loads executable code. "
                "Only load trusted exports, and pass allow_torchscript=True to opt in"
            )
        from .artifacts import _torchscript_runtime

        torch = _torchscript_runtime()
        try:
            module = torch.jit.load(str(path), map_location="cpu")
        except (
            RuntimeError,
            OSError,
            zipfile.BadZipFile,
            pickle.UnpicklingError,
        ) as exc:
            raise ValueError(f"Cannot load TorchScript policy {path}") from exc
        module.eval()
        self._torch = torch
        self.path = path
        self.module = module
        self._input_mode = None
        if dtype is None:
            self.dtype = next(
                (p.dtype for p in module.parameters() if p.is_floating_point()),
                torch.float32,
            )
        elif isinstance(dtype, str):
            resolved = getattr(torch, dtype, None)
            if not isinstance(resolved, torch.dtype):
                raise ValueError(f"Unknown torch dtype {dtype!r}")
            self.dtype = resolved
        else:
            self.dtype = dtype

    def reset(self):
        """Reset recurrent state if the exported module defines reset() or reset_memory()."""
        for name in ("reset", "reset_memory"):
            fn = getattr(self.module, name, None)
            if callable(fn):
                with self._torch.no_grad():
                    fn()
                return

    def _detect_input_mode(self, tensor):
        """Detect whether the module expects unbatched 1D or batched 2D input.

        Probing uses a fresh copy loaded from the archive so stateful modules do
        not advance their hidden state twice.
        """
        torch = self._torch
        try:
            probe = torch.jit.load(str(self.path), map_location="cpu")
            probe.eval()
        except Exception:
            return "batched"
        with torch.no_grad():
            try:
                probe(tensor.unsqueeze(0))
                return "batched"
            except Exception:
                pass
            try:
                probe(tensor)
                return "unbatched"
            except Exception:
                return "batched"

    def predict(self, obs):
        """Compute deterministic policy action on CPU without gradients."""
        torch = self._torch
        tensor = torch.as_tensor(obs, dtype=self.dtype, device="cpu")
        unbatched = tensor.ndim == 1
        if unbatched:
            if self._input_mode is None:
                self._input_mode = self._detect_input_mode(tensor)
            if self._input_mode == "unbatched":
                inp = tensor
            else:
                inp = tensor.unsqueeze(0)
        else:
            inp = tensor
        with torch.no_grad():
            out = self.module(inp)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if not torch.is_tensor(out):
            raise TypeError(
                f"Expected tensor output from TorchScript module, got {type(out).__name__}"
            )
        out = out.detach().cpu()
        if out.dtype == torch.bfloat16:
            out = out.float()
        if unbatched and out.ndim > 1 and out.shape[0] == 1:
            out = out.squeeze(0)
        return out.numpy()

    def __call__(self, obs):
        return self.predict(obs)


def torchscript_runner(path, *, allow_torchscript=False, dtype=None):
    """Load a trusted TorchScript policy archive as a callable runner."""
    return TorchScriptRunner(path, allow_torchscript=allow_torchscript, dtype=dtype)


from .rlds import RldsAdapter, rlds, rlds_episodes, rlds_from_steps  # noqa: E402, F401
from .maniskill import (  # noqa: E402, F401
    maniskill_attach_model,
    maniskill_sample,
    record_maniskill,
    record_maniskill_batch,
)
from .tabular import csv_log, parquet_log, resample_samples, tabular  # noqa: E402, F401
from .simulators import (  # noqa: E402, F401
    genesis_attach_model,
    genesis_sample,
    pybullet_attach_model,
    pybullet_sample,
    record_genesis,
    record_genesis_batch,
    record_pybullet,
)

register_adapter(RldsAdapter())
