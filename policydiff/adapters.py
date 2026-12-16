"""Adapter protocol, registry, field mapping, and optional format integrations.

All paired runs must share signal definitions and sampling interval.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .artifacts import validate
from .hdf5 import hdf5, hdf5_episodes
from .onnx_runner import OnnxRunner, onnx_runner, onnx_same_input
from .recorder import (
    BatchedRecorder,
    Run,
    _tolist,
    pair_runs,
    record_gym,
    record_vector_gym,
)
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
from .ros_topics import ros2_mcap_topics

_MCAP_MAGIC = b"\x89MCAP0\r\n"
_PARQUET_MAGIC = b"PAR1"
_GZIP_MAGIC = b"\x1f\x8b"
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


def interval(times):
    if len(times) < 2:
        raise ValueError("Need at least two samples")
    dt = (times[-1] - times[0]) / (len(times) - 1)
    if dt <= 0 or any(abs(t - times[0] - i * dt) > dt * 0.1 for i, t in enumerate(times)):
        raise ValueError("Resample irregular timestamps before comparison")
    return dt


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
                combined = {**raw_state, **raw_action}
                if field_mapping.state is not None:
                    missing = [k for k in field_mapping.state if k not in combined]
                    if missing:
                        raise ValueError(
                            f"Unknown native state field(s): {', '.join(missing)}"
                        )
                    state = {k: combined[k] for k in field_mapping.state}
                else:
                    state = raw_state
                if field_mapping.action is not None:
                    missing = [k for k in field_mapping.action if k not in combined]
                    if missing:
                        raise ValueError(
                            f"Unknown native action field(s): {', '.join(missing)}"
                        )
                    action = {k: combined[k] for k in field_mapping.action}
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
        return result, float(ep["dt"])


def _expand_parquet_fields(row: dict[str, Any], columns: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in columns:
        val = row[col]
        if isinstance(val, (list, tuple)):
            for i, x in enumerate(val):
                out[f"{col} {i}"] = float(x)
        else:
            out[col] = float(val)
    return out


class LeRobotAdapter:
    """Adapter for LeRobot Parquet shards."""

    name: str = "lerobot"
    extra: str | None = "logs"

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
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

    def episodes(self, path: str | Path) -> list[EpisodeRef]:
        pq = _require_extra("pyarrow.parquet", self.extra, f"the {self.name!r} adapter")
        p = Path(path)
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
    ) -> tuple[Run, float]:
        pq = _require_extra("pyarrow.parquet", self.extra, f"the {self.name!r} adapter")
        p = Path(path)
        field_mapping = load_mapping(mapping)
        ep_id = int(ref.meta.get("episode_index", ref.id))
        schema_names = set(pq.read_schema(p).names)
        state_cols = (
            field_mapping.state
            if field_mapping is not None and field_mapping.state is not None
            else ["observation.state"]
        )
        action_cols = (
            field_mapping.action
            if field_mapping is not None and field_mapping.action is not None
            else ["action"]
        )
        required = ["timestamp", "episode_index", *state_cols, *action_cols]
        missing = [c for c in required if c not in schema_names]
        if missing:
            raise ValueError(
                f"Missing column(s) in {p}: {', '.join(missing)}. Available: {', '.join(sorted(schema_names))}"
            )
        has_reward = "next.reward" in schema_names
        read_cols = list(
            dict.fromkeys(
                ["timestamp", *state_cols, *action_cols]
                + (["next.reward"] if has_reward else [])
            )
        )
        table = pq.read_table(
            p, filters=[("episode_index", "=", ep_id)], columns=read_cols
        )
        rows = table.sort_by("timestamp").to_pylist()
        result = Run(ref.name or f"episode_{ep_id}", ref.source or "Hardware")
        use_default_state = field_mapping is None or field_mapping.state is None
        use_default_action = field_mapping is None or field_mapping.action is None
        for row in rows:
            if use_default_state:
                state = vector("State", row["observation.state"])
            else:
                state = _expand_parquet_fields(row, state_cols)
            if use_default_action:
                action = vector("Action", row["action"])
            else:
                action = _expand_parquet_fields(row, action_cols)
            if field_mapping is not None:
                state, action = field_mapping.apply(state, action)
            reward = float(row["next.reward"]) if has_reward else 0.0
            result.log(state, action, reward=reward)
        return result, interval([r["timestamp"] for r in rows])


def _extract_joint_state_group(
    msg: Any,
    names: list[str],
    sorted_names: list[str],
    fields: list[str] | None,
    default_field: str,
) -> dict[str, float]:
    def _array_map(attr: str) -> dict[str, float]:
        values = getattr(msg, attr, None)
        if values is None or len(values) != len(names):
            raise ValueError(
                f"JointState field {attr!r} missing or length does not match joint names"
            )
        return dict(zip(names, values, strict=True))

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
        mcap_reader = _require_extra(
            "mcap.reader", self.extra, f"the {self.name!r} adapter"
        )
        p = Path(path)
        joint_topics: dict[str, dict[str, Any]] = {}
        all_topics: dict[str, dict[str, Any]] = {}
        with p.open("rb") as fh:
            reader = mcap_reader.make_reader(
                fh, decoder_factories=[mcap_decoder.DecoderFactory()]
            )
            summary = reader.get_summary()
            if summary is not None and summary.channels:
                counts = (
                    summary.statistics.channel_message_counts
                    if summary.statistics is not None
                    else {}
                )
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
            if not all_topics:
                fh.seek(0)
                reader = mcap_reader.make_reader(
                    fh, decoder_factories=[mcap_decoder.DecoderFactory()]
                )
                for schema, channel, _message, _ros_msg in reader.iter_decoded_messages():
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
            for topic in sorted(selected)
        ]

    def load(
        self,
        path: str | Path,
        ref: EpisodeRef,
        mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    ) -> tuple[Run, float]:
        mcap_decoder = _require_extra(
            "mcap_ros2.decoder", self.extra, f"the {self.name!r} adapter"
        )
        mcap_reader = _require_extra(
            "mcap.reader", self.extra, f"the {self.name!r} adapter"
        )
        field_mapping = load_mapping(mapping)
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
            reader = mcap_reader.make_reader(
                fh, decoder_factories=[mcap_decoder.DecoderFactory()]
            )
            for _schema, _channel, message, msg in reader.iter_decoded_messages(
                topics=[topic]
            ):
                names = list(msg.name)
                if len(set(names)) != len(names) or not names:
                    raise ValueError("Expected unique joint names")
                sorted_names = sorted(names)
                state = _extract_joint_state_group(
                    msg, names, sorted_names, state_fields, "position"
                )
                action = _extract_joint_state_group(
                    msg, names, sorted_names, action_fields, "effort"
                )
                if field_mapping is not None:
                    state, action = field_mapping.apply(state, action)
                result.log(state, action)
                times.append(message.log_time)
        return result, interval(times) * 1e-9


register_adapter(NativeAdapter())
register_adapter(LeRobotAdapter())
register_adapter(Ros2McapAdapter())


def isaac_sample(run, env, actions, index=0, reward=0, robot="robot"):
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


def lerobot(path, episode, name, source="Hardware", *, mapping=None):
    """Read one LeRobot parquet shard and infer a regular frame interval."""
    return get_adapter("lerobot").load(
        path,
        EpisodeRef(id=episode, name=name, source=source),
        mapping=mapping,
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
):
    """Read ROS 2 MCAP logs using MCAP log time.

    By default, reads CDR JointState packets with effort measurements on
    ``topic`` via the registered ``ros2_mcap`` adapter (optionally applying a
    :class:`FieldMapping`). Supply ``state`` and ``action`` topic/field
    mappings to read arbitrary supported ROS 2 topics onto a synchronized
    clock.
    """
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
        )
    if rate_hz is not None or clock_topic is not None:
        if mapping is not None:
            raise ValueError(
                "Pass 'state' and 'action' when using rate_hz or clock_topic"
            )
        return ros2_mcap_topics(
            path,
            name,
            state=f"{topic}:position",
            action=f"{topic}:effort",
            source=source,
            rate_hz=rate_hz,
            clock_topic=clock_topic,
        )
    return get_adapter("ros2_mcap").load(
        path,
        EpisodeRef(id=topic, name=name, source=source, meta={"topic": topic}),
        mapping=mapping,
    )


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


def tracking(a, b, signal, dt, max_shift=20):
    """Estimate B's lag vs A by minimizing RMSE over a fixed central window."""
    from math import sqrt

    if a.schema != b.schema or dt <= 0 or max_shift < 0:
        raise ValueError("Check signal schemas, interval and lag range")
    index = a.schema[0].index(signal) + 1
    length = min(len(a.frames), len(b.frames)) - 2 * max_shift
    if length < 3:
        raise ValueError("Reduce max_shift or supply more samples")

    def rmse(shift):
        return sqrt(
            sum(
                (a.frames[i][index] - b.frames[i + shift][index]) ** 2
                for i in range(max_shift, max_shift + length)
            )
            / length
        )

    lag = min(range(-max_shift, max_shift + 1), key=lambda i: (rmse(i), abs(i)))
    return dict(
        lag_seconds=lag * dt, rmse=rmse(0), aligned_rmse=rmse(lag), samples=length
    )


class TorchScriptRunner:
    """Run a trusted TorchScript policy archive on CPU under torch.no_grad()."""

    def __init__(self, path, *, allow_torchscript=False, dtype=None):
        path = Path(path)
        if not allow_torchscript:
            raise ValueError(
                f"{path.name} is a TorchScript archive, which loads executable code. "
                "Only load trusted exports, and pass allow_torchscript=True to opt in"
            )
        try:
            import torch
        except ImportError as exc:
            raise ValueError("Install the weights extra for TorchScript policies") from exc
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

    def predict(self, obs):
        """Compute deterministic policy action on CPU without gradients."""
        torch = self._torch
        tensor = torch.as_tensor(obs, dtype=self.dtype, device="cpu")
        unbatched = tensor.ndim == 1
        inp = tensor.unsqueeze(0) if unbatched else tensor
        with torch.no_grad():
            try:
                out = self.module(inp)
            except RuntimeError as first_err:
                if not unbatched:
                    raise
                try:
                    out = self.module(tensor)
                except RuntimeError:
                    raise first_err from None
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


from .tabular import csv_log, parquet_log, resample_samples, tabular  # noqa: E402, F401
