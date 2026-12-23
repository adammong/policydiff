"""ROS 2 topic extractors, field-spec parsing, and multi-topic stream merging.

Pure Python standard library at import time. Reading MCAP files lazily imports
``mcap_ros2`` (installed via the ``logs`` extra).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Iterable
import warnings

from .recorder import Run
from .tabular import (
    _check_dt_range,
    _emit_warning,
    _make_resampling_meta,
    _resolve_nan_policy,
    _snap_dt_to_fps,
    _validate_dt_tol,
    _validate_fps,
    resample_samples,
)

SUPPORTED_MSG_TYPES = (
    "sensor_msgs/msg/JointState",
    "trajectory_msgs/msg/JointTrajectory",
    "std_msgs/msg/Float64MultiArray",
    "std_msgs/msg/Float32MultiArray",
    "nav_msgs/msg/Odometry",
    "tf2_msgs/msg/TFMessage",
    "geometry_msgs/msg/WrenchStamped",
    "geometry_msgs/msg/Wrench",
)

_SHORT_TYPE_MAP = {t.rsplit("/", 1)[-1]: t for t in SUPPORTED_MSG_TYPES}
_ALLOWED_SPEC_KEYS = frozenset(
    {"topic", "field", "prefix", "names", "joints", "frames", "point_index"}
)
_POINT_FIELD_RE = re.compile(r"^points\[(\d+)\](?:\.(.+))?$")
_ARRAY_INDEX_RE = re.compile(r"^data\[(\d+)\]$")
_ARRAY_SLICE_RE = re.compile(r"^data\[(\d*):(\d*)\]$")

_JOINT_STATE_ALIASES = {
    "position": "position",
    "positions": "position",
    "velocity": "velocity",
    "velocities": "velocity",
    "effort": "effort",
    "efforts": "effort",
}
_JOINT_STATE_SUFFIX = {
    "position": "",
    "velocity": " velocity",
    "effort": " effort",
}

_TRAJ_ALIASES = {
    "position": "positions",
    "positions": "positions",
    "velocity": "velocities",
    "velocities": "velocities",
    "effort": "effort",
    "efforts": "effort",
    "acceleration": "accelerations",
    "accelerations": "accelerations",
}
_TRAJ_SUFFIX = {
    "positions": "",
    "velocities": " velocity",
    "effort": " effort",
    "accelerations": " acceleration",
}

_ODOM_GROUPS = {
    "pose.position": ("pose.position.x", "pose.position.y", "pose.position.z"),
    "pose.orientation": (
        "pose.orientation.x",
        "pose.orientation.y",
        "pose.orientation.z",
        "pose.orientation.w",
    ),
    "twist.linear": ("twist.linear.x", "twist.linear.y", "twist.linear.z"),
    "twist.angular": ("twist.angular.x", "twist.angular.y", "twist.angular.z"),
}
_ODOM_ALL_KEYS = (
    *_ODOM_GROUPS["pose.position"],
    *_ODOM_GROUPS["pose.orientation"],
    *_ODOM_GROUPS["twist.linear"],
    *_ODOM_GROUPS["twist.angular"],
)

_WRENCH_GROUPS = {
    "force": ("force.x", "force.y", "force.z"),
    "torque": ("torque.x", "torque.y", "torque.z"),
}
_WRENCH_ALL_KEYS = (*_WRENCH_GROUPS["force"], *_WRENCH_GROUPS["torque"])

_TF_COMPONENTS = (
    "translation.x",
    "translation.y",
    "translation.z",
    "rotation.x",
    "rotation.y",
    "rotation.z",
    "rotation.w",
)
_TF_GROUP_COMPONENTS = {
    None: _TF_COMPONENTS,
    "translation": ("translation.x", "translation.y", "translation.z"),
    "rotation": ("rotation.x", "rotation.y", "rotation.z", "rotation.w"),
    **{k: (k,) for k in _TF_COMPONENTS},
}
# Ordered longest-first so suffix matching picks e.g. ".transform.translation.x"
# before ".translation.x" or ".translation".
_TF_SUFFIXES = tuple(
    sorted(
        [
            *(f".transform.{k}" for k in _TF_GROUP_COMPONENTS if k is not None),
            *(f".{k}" for k in _TF_GROUP_COMPONENTS if k is not None),
        ],
        key=len,
        reverse=True,
    )
)


@dataclass(frozen=True)
class TopicSpec:
    """Selection of numeric signals from one ROS 2 topic."""

    topic: str
    field: str | None = None
    prefix: str | None = None
    names: tuple[str, ...] | None = None
    joints: tuple[str, ...] | None = None
    frames: tuple[str, ...] | None = None
    point_index: int = 0


def open_mcap(fh: Any, **options: Any) -> tuple[Any, Any]:
    """Return (reader, summary) for an MCAP file.

    The summary and each part of it are optional. Without all of it, the summary is None
    and the reader goes front to back, because the indexed one would fail.
    """
    from mcap.reader import NonSeekingReader, make_reader

    summary = make_reader(fh).get_summary()
    fh.seek(0)
    counts = summary.statistics.channel_message_counts if summary is not None and summary.statistics else {}
    if (
        counts
        and set(counts) <= set(summary.channels)
        and all(c.schema_id in summary.schemas for c in summary.channels.values() if c.schema_id)
    ):
        return make_reader(fh, **options), summary
    return NonSeekingReader(fh, **options), None


def normalize_msg_type(msg_type: str) -> str:
    """Normalize ROS message type strings (e.g. 'sensor_msgs/JointState')."""
    if not isinstance(msg_type, str) or not msg_type.strip():
        raise ValueError("ROS message type must be a non-empty string")
    raw = msg_type.strip()
    if raw in SUPPORTED_MSG_TYPES:
        return raw
    if raw in _SHORT_TYPE_MAP:
        return _SHORT_TYPE_MAP[raw]
    if raw.count("/") == 1:
        pkg, typ = raw.split("/", 1)
        candidate = f"{pkg}/msg/{typ}"
        if candidate in SUPPORTED_MSG_TYPES:
            return candidate
    return raw


def _topic_prefix(topic: str | None) -> str:
    if not topic:
        return ""
    return topic.strip().strip("/")


def _apply_prefix(prefix: str | None, label: str) -> str:
    if prefix:
        return f"{prefix}.{label}"
    return label


def _require_finite_signals(
    signals: dict[str, float],
    *,
    topic: str | None = None,
    frame: str | None = None,
) -> None:
    for key, value in signals.items():
        if math.isfinite(value):
            continue
        where = f"topic {topic!r}" if topic else "ROS message"
        if frame is not None:
            where = f"{where} (frame {frame!r})"
        raise ValueError(
            f"Non-finite value {value!r} for signal {key!r} on {where}; "
            "remove or interpolate NaN/Inf in the recording before ingestion"
        )


def _validate_unique_strings(values: Any, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError(f"{label} must be a list or tuple of strings")
    items = tuple(str(v).strip() for v in values)
    if not items or any(not v for v in items) or len(set(items)) != len(items):
        raise ValueError(f"{label} must contain non-empty unique strings")
    return items


def parse_field_spec(spec: str) -> TopicSpec:
    """Parse a concise 'topic' or 'topic:field' specification string."""
    if not isinstance(spec, str):
        raise TypeError(f"Expected string field spec, got {type(spec).__name__}")
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty field spec")
    topic, sep, field = raw.partition(":")
    topic = topic.strip()
    if not topic:
        raise ValueError(f"Missing topic in field spec: {spec!r}")
    if sep:
        field = field.strip()
        if not field:
            raise ValueError(f"Empty field after ':' in field spec: {spec!r}")
        return TopicSpec(topic=topic, field=field)
    return TopicSpec(topic=topic, field=None)


def _spec_from_dict(data: dict[str, Any], *, default_topic: str | None = None) -> TopicSpec:
    unknown = set(data) - _ALLOWED_SPEC_KEYS
    if unknown:
        raise ValueError(f"Unknown topic spec options: {sorted(unknown)}")
    topic = data.get("topic", default_topic)
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("Topic spec requires a non-empty 'topic' string")
    topic = topic.strip()
    field = data.get("field")
    if field is not None:
        if not isinstance(field, str) or not field.strip():
            raise ValueError("'field' must be a non-empty string or None")
        field = field.strip()
    prefix = data.get("prefix")
    if prefix is not None and not isinstance(prefix, str):
        raise ValueError("'prefix' must be a string or None")
    names = (
        _validate_unique_strings(data["names"], "names")
        if data.get("names") is not None
        else None
    )
    joints = (
        _validate_unique_strings(data["joints"], "joints")
        if data.get("joints") is not None
        else None
    )
    frames = (
        _validate_unique_strings(data["frames"], "frames")
        if data.get("frames") is not None
        else None
    )
    point_index = data.get("point_index", 0)
    if isinstance(point_index, bool) or not isinstance(point_index, int) or point_index < 0:
        raise ValueError("'point_index' must be a non-negative integer")
    return TopicSpec(
        topic=topic,
        field=field,
        prefix=prefix,
        names=names,
        joints=joints,
        frames=frames,
        point_index=point_index,
    )


def _with_prefix(spec: TopicSpec, prefix: str) -> TopicSpec:
    return TopicSpec(
        topic=spec.topic,
        field=spec.field,
        prefix=prefix if spec.prefix is None else spec.prefix,
        names=spec.names,
        joints=spec.joints,
        frames=spec.frames,
        point_index=spec.point_index,
    )


def parse_mapping(mapping: Any) -> list[TopicSpec]:
    """Normalize a state or action mapping into a non-empty list of TopicSpec.

    Accepted forms:
    - Single TopicSpec or concise string: ``"/joint_states:position"``
    - Sequence of strings, TopicSpecs, or spec dicts:
      ``["/joint_states:position", {"topic": "/wrench", "field": "force", "prefix": "ft"}]``
    - Structured spec dict with ``"topic"`` key:
      ``{"topic": "/cmd", "field": "data", "names": ["hip", "knee"]}``
    - Topic-keyed dict (keys starting with ``"/"``):
      ``{"/joint_states": ["position", "velocity"], "/odom": "pose.position"}``
    - Prefix-keyed dict (non-``"/"`` keys mapping prefix -> spec):
      ``{"base": "/odom:pose.position", "ft": "/wrench:force"}``
    """
    if isinstance(mapping, TopicSpec):
        return [mapping]
    if isinstance(mapping, str):
        return [parse_field_spec(mapping)]
    if isinstance(mapping, dict):
        if not mapping:
            raise ValueError("Mapping must contain at least one topic spec")
        if "topic" in mapping and isinstance(mapping["topic"], str):
            return [_spec_from_dict(mapping)]
        if not all(isinstance(k, str) and k.strip() for k in mapping):
            raise ValueError("Mapping dict keys must be non-empty strings")
        if all(k.strip().startswith("/") for k in mapping):
            specs: list[TopicSpec] = []
            for topic, value in mapping.items():
                topic = topic.strip()
                if value is None:
                    specs.append(TopicSpec(topic=topic))
                elif isinstance(value, str):
                    if not value.strip():
                        raise ValueError(f"Empty field for topic {topic!r}")
                    specs.append(TopicSpec(topic=topic, field=value.strip()))
                elif isinstance(value, (list, tuple)):
                    if not value:
                        raise ValueError(f"Empty field list for topic {topic!r}")
                    for item in value:
                        if isinstance(item, str) and item.strip():
                            specs.append(TopicSpec(topic=topic, field=item.strip()))
                        elif isinstance(item, dict):
                            specs.append(_spec_from_dict(item, default_topic=topic))
                        else:
                            raise ValueError(
                                f"Invalid field entry {item!r} for topic {topic!r}"
                            )
                elif isinstance(value, dict):
                    specs.append(_spec_from_dict(value, default_topic=topic))
                else:
                    raise ValueError(
                        f"Unsupported mapping value {value!r} for topic {topic!r}"
                    )
            return specs
        specs = []
        for prefix, value in mapping.items():
            prefix = prefix.strip()
            if isinstance(value, TopicSpec):
                specs.append(_with_prefix(value, prefix))
            elif isinstance(value, str):
                specs.append(_with_prefix(parse_field_spec(value), prefix))
            elif isinstance(value, dict):
                specs.append(_with_prefix(_spec_from_dict(value), prefix))
            else:
                raise ValueError(
                    f"Unsupported mapping value {value!r} for prefix {prefix!r}"
                )
        return specs
    if isinstance(mapping, (list, tuple)):
        if not mapping:
            raise ValueError("Mapping must contain at least one topic spec")
        specs = []
        for item in mapping:
            if isinstance(item, TopicSpec):
                specs.append(item)
            elif isinstance(item, str):
                specs.append(parse_field_spec(item))
            elif isinstance(item, dict):
                specs.append(_spec_from_dict(item))
            else:
                raise ValueError(f"Unsupported topic spec item: {item!r}")
        return specs
    raise TypeError(f"Unsupported topic mapping type: {type(mapping).__name__}")


def _ordered_joints(
    joint_names: list[str], selected: tuple[str, ...] | None, label: str
) -> list[str]:
    if not joint_names or len(set(joint_names)) != len(joint_names):
        raise ValueError(f"Expected unique joint names in {label}")
    if selected is None:
        return sorted(joint_names)
    available = set(joint_names)
    missing = [j for j in selected if j not in available]
    if missing:
        raise ValueError(f"Joint(s) {missing} not found in {label}")
    return list(selected)


def _has_values(msg: Any, field: str) -> bool:
    values = getattr(msg, field, None)  # a list from MCAP, a numpy array from rosbags
    return values is not None and len(values) > 0


def _extract_joint_state(
    msg: Any,
    *,
    field: str | None,
    prefix: str | None,
    joints: tuple[str, ...] | None,
) -> dict[str, float]:
    joint_names = [str(n) for n in msg.name]
    ordered = _ordered_joints(joint_names, joints, "JointState")
    if field is None:
        fields = [
            f
            for f in ("position", "velocity", "effort")
            if _has_values(msg, f)
        ]
        if not fields:
            raise ValueError("JointState has no position, velocity, or effort values")
    else:
        canonical = _JOINT_STATE_ALIASES.get(field)
        if canonical is None:
            raise ValueError(
                f"Unsupported JointState field: {field!r} "
                "(expected position, velocity, or effort)"
            )
        if not _has_values(msg, canonical):
            raise ValueError(f"JointState field {canonical!r} is empty")
        fields = [canonical]

    out: dict[str, float] = {}
    for f in fields:
        values = list(getattr(msg, f))
        if len(values) != len(joint_names):
            raise ValueError(
                f"JointState {f} length ({len(values)}) does not match "
                f"name length ({len(joint_names)})"
            )
        by_name = dict(zip(joint_names, values))
        suffix = _JOINT_STATE_SUFFIX[f]
        for j in ordered:
            out[_apply_prefix(prefix, f"{j}{suffix}")] = float(by_name[j])
    return out


def _trajectory_point_values(point: Any, canonical: str) -> list[Any]:
    if canonical == "effort":
        vals = getattr(point, "effort", None)
        if vals is None or not len(vals):
            vals = getattr(point, "efforts", None)
        return list(vals) if vals is not None else []
    vals = getattr(point, canonical, None)
    return list(vals) if vals is not None else []


def _extract_joint_trajectory(
    msg: Any,
    *,
    field: str | None,
    prefix: str | None,
    joints: tuple[str, ...] | None,
    point_index: int,
) -> dict[str, float]:
    joint_names = [str(n) for n in msg.joint_names]
    ordered = _ordered_joints(joint_names, joints, "JointTrajectory")

    idx = point_index
    sub = field
    if field is not None:
        m = _POINT_FIELD_RE.match(field)
        if m:
            idx = int(m.group(1))
            sub = m.group(2)

    points = list(msg.points)
    if not points:
        raise ValueError("JointTrajectory has no points")
    if idx < 0 or idx >= len(points):
        raise ValueError(
            f"JointTrajectory point index {idx} out of range (len={len(points)})"
        )
    pt = points[idx]

    if sub is None:
        fields = [
            f
            for f in ("positions", "velocities", "effort")
            if _trajectory_point_values(pt, f)
        ]
        if not fields:
            raise ValueError(
                "JointTrajectory point has no positions, velocities, or effort values"
            )
    else:
        canonical = _TRAJ_ALIASES.get(sub)
        if canonical is None:
            raise ValueError(
                f"Unsupported JointTrajectory field: {field!r} "
                "(expected positions, velocities, efforts, or accelerations)"
            )
        if not _trajectory_point_values(pt, canonical):
            raise ValueError(f"JointTrajectory point field {canonical!r} is empty")
        fields = [canonical]

    out: dict[str, float] = {}
    for f in fields:
        values = _trajectory_point_values(pt, f)
        if len(values) != len(joint_names):
            raise ValueError(
                f"JointTrajectory {f} length ({len(values)}) does not match "
                f"joint_names length ({len(joint_names)})"
            )
        by_name = dict(zip(joint_names, values))
        suffix = _TRAJ_SUFFIX[f]
        for j in ordered:
            out[_apply_prefix(prefix, f"{j}{suffix}")] = float(by_name[j])
    return out


def _extract_multi_array(
    msg: Any,
    *,
    field: str | None,
    topic: str | None,
    prefix: str | None,
    names: tuple[str, ...] | None,
) -> dict[str, float]:
    data = list(msg.data)
    if not data:
        raise ValueError("MultiArray data is empty")

    if field is None or field == "data":
        selected = list(enumerate(data))
    else:
        m_idx = _ARRAY_INDEX_RE.match(field)
        m_slice = _ARRAY_SLICE_RE.match(field)
        if m_idx:
            i = int(m_idx.group(1))
            if i >= len(data):
                raise ValueError(
                    f"MultiArray index {i} out of range (len={len(data)})"
                )
            selected = [(i, data[i])]
        elif m_slice:
            start = int(m_slice.group(1)) if m_slice.group(1) else None
            stop = int(m_slice.group(2)) if m_slice.group(2) else None
            indices = list(range(len(data))[slice(start, stop)])
            if not indices:
                raise ValueError(f"MultiArray slice {field!r} selected no elements")
            selected = [(i, data[i]) for i in indices]
        else:
            raise ValueError(
                f"Unsupported MultiArray field: {field!r} "
                "(expected 'data', 'data[i]', or 'data[start:stop]')"
            )

    if names is not None:
        if len(names) != len(selected):
            raise ValueError(
                f"Expected {len(names)} MultiArray values for names, got {len(selected)}"
            )
        return {
            _apply_prefix(prefix, n): float(val)
            for n, (_, val) in zip(names, selected)
        }

    base = prefix if prefix is not None else (_topic_prefix(topic) or "data")
    return {
        (f"{base}[{i}]" if base else f"[{i}]"): float(val) for i, val in selected
    }


def _normalize_odom_field(field: str | None) -> tuple[str, ...]:
    if field is None:
        return _ODOM_ALL_KEYS
    f = field
    if f == "pose.pose":
        f = "pose"
    elif f.startswith("pose.pose."):
        f = "pose." + f[len("pose.pose.") :]
    elif f == "twist.twist":
        f = "twist"
    elif f.startswith("twist.twist."):
        f = "twist." + f[len("twist.twist.") :]
    elif f == "position" or f.startswith("position."):
        f = "pose." + f
    elif f == "orientation" or f.startswith("orientation."):
        f = "pose." + f
    elif f == "linear" or f.startswith("linear."):
        f = "twist." + f
    elif f == "angular" or f.startswith("angular."):
        f = "twist." + f

    if f == "pose":
        return (*_ODOM_GROUPS["pose.position"], *_ODOM_GROUPS["pose.orientation"])
    if f == "twist":
        return (*_ODOM_GROUPS["twist.linear"], *_ODOM_GROUPS["twist.angular"])
    if f in _ODOM_GROUPS:
        return _ODOM_GROUPS[f]
    if f in _ODOM_ALL_KEYS:
        return (f,)
    raise ValueError(f"Unsupported Odometry field: {field!r}")


def _extract_odometry(
    msg: Any,
    *,
    field: str | None,
    topic: str | None,
    prefix: str | None,
) -> dict[str, float]:
    keys = _normalize_odom_field(field)
    need_pose = any(k.startswith("pose.") for k in keys)
    need_twist = any(k.startswith("twist.") for k in keys)
    pose = getattr(msg.pose, "pose", msg.pose) if need_pose else None
    twist = getattr(msg.twist, "twist", msg.twist) if need_twist else None

    base = prefix if prefix is not None else _topic_prefix(topic)
    out: dict[str, float] = {}
    for key in keys:
        group, sub, axis = key.split(".")
        container = pose if group == "pose" else twist
        val = getattr(getattr(container, sub), axis)
        out[_apply_prefix(base, key)] = float(val)
    return out


def _normalize_wrench_field(field: str | None) -> tuple[str, ...]:
    if field is None or field == "wrench":
        return _WRENCH_ALL_KEYS
    f = field[len("wrench.") :] if field.startswith("wrench.") else field
    if f in _WRENCH_GROUPS:
        return _WRENCH_GROUPS[f]
    if f in _WRENCH_ALL_KEYS:
        return (f,)
    raise ValueError(f"Unsupported Wrench field: {field!r}")


def _extract_wrench(
    msg: Any,
    *,
    stamped: bool,
    field: str | None,
    topic: str | None,
    prefix: str | None,
) -> dict[str, float]:
    keys = _normalize_wrench_field(field)
    w = msg.wrench if stamped else msg
    base = prefix if prefix is not None else _topic_prefix(topic)
    out: dict[str, float] = {}
    for key in keys:
        sub, axis = key.split(".")
        val = getattr(getattr(w, sub), axis)
        out[_apply_prefix(base, key)] = float(val)
    return out


def _parse_tf_field(field: str | None) -> tuple[str | None, str | None]:
    """Return (target_frame_id, component) for a TFMessage field string."""
    if field is None:
        return None, None
    f = field
    if f.startswith("transform."):
        f = f[len("transform.") :]
    if f in _TF_GROUP_COMPONENTS:
        return None, f
    for suffix in _TF_SUFFIXES:
        if f.endswith(suffix):
            frame = f[: -len(suffix)].lstrip("/")
            if not frame:
                raise ValueError(f"Missing frame name in TFMessage field: {field!r}")
            comp = suffix[1:]
            if comp.startswith("transform."):
                comp = comp[len("transform.") :]
            return frame, comp
    if "." in f:
        raise ValueError(f"Unsupported TFMessage field: {field!r}")
    return f.lstrip("/"), None


def _extract_tf_frames(
    msg: Any,
    *,
    field: str | None,
    prefix: str | None,
    frames: tuple[str, ...] | None,
) -> dict[str, dict[str, float]]:
    """Extract {child_frame_id: {signal_name: float}} for matching transforms."""
    target_frame, component = _parse_tf_field(field)
    components = _TF_GROUP_COMPONENTS[component]

    wanted: list[str] | None = None
    if frames is not None:
        normalized_frames = [f.lstrip("/") for f in frames]
        if target_frame is not None:
            if target_frame not in normalized_frames:
                raise ValueError(
                    f"TFMessage field frame {target_frame!r} is not in frames {frames!r}"
                )
            wanted = [target_frame]
        else:
            wanted = normalized_frames
    elif target_frame is not None:
        wanted = [target_frame]

    by_frame: dict[str, Any] = {}
    for tf in msg.transforms:
        cid = str(tf.child_frame_id).strip().lstrip("/")
        if not cid:
            raise ValueError("TFMessage transform has empty child_frame_id")
        if cid in by_frame:
            raise ValueError(f"Duplicate child_frame_id {cid!r} in TFMessage")
        by_frame[cid] = tf.transform

    chosen = (
        [f for f in wanted if f in by_frame] if wanted is not None else sorted(by_frame)
    )
    out: dict[str, dict[str, float]] = {}
    for cid in chosen:
        tr = by_frame[cid]
        signals: dict[str, float] = {}
        for comp in components:
            sub, axis = comp.split(".")
            val = getattr(getattr(tr, sub), axis)
            signals[_apply_prefix(prefix, f"{cid}.{comp}")] = float(val)
        out[cid] = signals
    return out


def _extract_tf(
    msg: Any,
    *,
    field: str | None,
    prefix: str | None,
    frames: tuple[str, ...] | None,
) -> dict[str, float]:
    per_frame = _extract_tf_frames(msg, field=field, prefix=prefix, frames=frames)
    out: dict[str, float] = {}
    for signals in per_frame.values():
        out.update(signals)
    return out


def extract_message(
    msg: Any,
    msg_type: str,
    *,
    field: str | None = None,
    topic: str | None = None,
    prefix: str | None = None,
    names: tuple[str, ...] | None = None,
    joints: tuple[str, ...] | None = None,
    frames: tuple[str, ...] | None = None,
    point_index: int = 0,
    allow_nonfinite: bool = False,
) -> dict[str, float]:
    """Extract flat ``{signal_name: float}`` signals from a decoded ROS 2 message."""
    canonical = normalize_msg_type(msg_type)
    if canonical == "sensor_msgs/msg/JointState":
        result = _extract_joint_state(msg, field=field, prefix=prefix, joints=joints)
    elif canonical == "trajectory_msgs/msg/JointTrajectory":
        result = _extract_joint_trajectory(
            msg, field=field, prefix=prefix, joints=joints, point_index=point_index
        )
    elif canonical in (
        "std_msgs/msg/Float64MultiArray",
        "std_msgs/msg/Float32MultiArray",
    ):
        result = _extract_multi_array(
            msg, field=field, topic=topic, prefix=prefix, names=names
        )
    elif canonical == "nav_msgs/msg/Odometry":
        result = _extract_odometry(msg, field=field, topic=topic, prefix=prefix)
    elif canonical == "tf2_msgs/msg/TFMessage":
        result = _extract_tf(msg, field=field, prefix=prefix, frames=frames)
    elif canonical == "geometry_msgs/msg/WrenchStamped":
        result = _extract_wrench(
            msg, stamped=True, field=field, topic=topic, prefix=prefix
        )
    elif canonical == "geometry_msgs/msg/Wrench":
        result = _extract_wrench(
            msg, stamped=False, field=field, topic=topic, prefix=prefix
        )
    else:
        supported = ", ".join(SUPPORTED_MSG_TYPES)
        raise ValueError(
            f"Unsupported ROS message type {msg_type!r}; supported types: {supported}"
        )
    if not allow_nonfinite:
        _require_finite_signals(result, topic=topic)
    return result


def extract_spec(
    msg: Any, msg_type: str, spec: TopicSpec, *, allow_nonfinite: bool = False
) -> dict[str, float]:
    """Extract flat signals from ``msg`` according to a parsed ``TopicSpec``."""
    return extract_message(
        msg,
        msg_type,
        field=spec.field,
        topic=spec.topic,
        prefix=spec.prefix,
        names=spec.names,
        joints=spec.joints,
        frames=spec.frames,
        point_index=spec.point_index,
        allow_nonfinite=allow_nonfinite,
    )


def _regular_interval(
    times: list[int],
    *,
    tol: float = 0.1,
    fps: float | None = None,
    dt_tol: float | None = None,
) -> float:
    if len(times) < 2:
        raise ValueError("Need at least two samples")
    dt = (times[-1] - times[0]) / (len(times) - 1)
    if dt <= 0 or any(abs(t - times[0] - i * dt) > dt * tol for i, t in enumerate(times)):
        raise ValueError(
            "Resample irregular timestamps before comparison (or pass rate_hz=... / resample_irregular=True)"
        )
    dt_s = dt * 1e-9
    if fps is not None:
        return _snap_dt_to_fps(dt_s, fps, dt_tol=dt_tol) * 1e9
    return dt


class _SpecTracker:
    """Tracks latest-value-hold state for one TopicSpec during stream merging."""

    def __init__(
        self,
        spec: TopicSpec,
        tf_required_frames: tuple[str, ...] | None = None,
        *,
        nan_policy: str = "error",
        stats: dict[str, Any] | None = None,
    ):
        self.spec = spec
        self.tf_required_frames = tf_required_frames
        self.tf_frames: dict[str, dict[str, float]] = {}
        self.latest: dict[str, float] | None = None
        self.nan_policy = nan_policy
        self.stats = stats

    def _record_stat(self, bucket: str, key: str, count: int = 1) -> None:
        if self.stats is None:
            return
        entry = self.stats.setdefault(
            bucket, {"count": 0, "signals": set(), "topics": set()}
        )
        entry["count"] += count
        entry["signals"].add(key)
        entry["topics"].add(self.spec.topic)

    def _sanitize_signals(
        self,
        signals: dict[str, float],
        prev: dict[str, float] | None,
        *,
        frame: str | None = None,
    ) -> dict[str, float] | None:
        if self.nan_policy == "error":
            _require_finite_signals(signals, topic=self.spec.topic, frame=frame)
            return signals
        nonfinite = [k for k, v in signals.items() if not math.isfinite(v)]
        if not nonfinite:
            return signals
        if self.nan_policy == "drop":
            for k in nonfinite:
                self._record_stat("nan_dropped", k)
            return None
        # nan_policy == "ffill"
        cleaned: dict[str, float] = {}
        missing_leading: list[str] = []
        filled: list[str] = []
        for k, v in signals.items():
            if math.isfinite(v):
                cleaned[k] = v
            elif prev is not None and k in prev and math.isfinite(prev[k]):
                cleaned[k] = prev[k]
                filled.append(k)
            else:
                missing_leading.append(k)
        if missing_leading:
            for k in missing_leading:
                self._record_stat("leading_nan_dropped", k)
            return None
        for k in filled:
            self._record_stat("nan_filled", k)
        return cleaned

    @property
    def is_ready(self) -> bool:
        if self.tf_required_frames is not None:
            return all(f in self.tf_frames for f in self.tf_required_frames)
        return self.latest is not None

    def update(self, msg: Any, msg_type: str) -> bool:
        canonical = normalize_msg_type(msg_type)
        if canonical == "tf2_msgs/msg/TFMessage":
            per_frame = _extract_tf_frames(
                msg,
                field=self.spec.field,
                prefix=self.spec.prefix,
                frames=self.spec.frames,
            )
            accepted = True
            for frame, signals in per_frame.items():
                cleaned = self._sanitize_signals(
                    signals, self.tf_frames.get(frame), frame=frame
                )
                if cleaned is not None:
                    self.tf_frames[frame] = cleaned
                else:
                    accepted = False
            if self.tf_required_frames is None and self.tf_frames:
                self.latest = {}
                for signals in self.tf_frames.values():
                    self.latest.update(signals)
            return accepted
        extracted = extract_spec(
            msg, canonical, self.spec, allow_nonfinite=self.nan_policy != "error"
        )
        cleaned = self._sanitize_signals(extracted, self.latest)
        if cleaned is not None:
            self.latest = cleaned
            return True
        return False

    def values(self) -> dict[str, float]:
        if self.tf_required_frames is not None:
            out: dict[str, float] = {}
            for frame in self.tf_required_frames:
                out.update(self.tf_frames[frame])
            return out
        return self.latest or {}


def _discover_tf_frames(
    spec: TopicSpec, events: list[tuple[int, str, str, Any]]
) -> tuple[str, ...] | None:
    """For TFMessage specs, determine the ordered set of required child_frame_ids."""
    tf_events = [
        ev
        for ev in events
        if ev[1] == spec.topic
        and normalize_msg_type(ev[2]) == "tf2_msgs/msg/TFMessage"
    ]
    if not tf_events:
        return None
    target_frame, _ = _parse_tf_field(spec.field)
    if spec.frames is not None:
        normalized = tuple(f.lstrip("/") for f in spec.frames)
        if target_frame is not None:
            if target_frame not in normalized:
                raise ValueError(
                    f"TFMessage field frame {target_frame!r} is not in frames {spec.frames!r}"
                )
            return (target_frame,)
        return normalized
    if target_frame is not None:
        return (target_frame,)

    discovered: set[str] = set()
    for _, _, _, msg in tf_events:
        for tf in msg.transforms:
            cid = str(tf.child_frame_id).strip().lstrip("/")
            if cid:
                discovered.add(cid)
    if not discovered:
        raise ValueError(f"TFMessage on topic {spec.topic!r} contains no transforms")
    return tuple(sorted(discovered))


# Auto-discovered TF child frames first seen within this fraction of the
# recording (measured from when every other stream is ready) are still
# required; later ones are excluded with a warning instead of truncating.
_TF_LATE_FRAME_GRACE_FRACTION = 0.05


def _tf_auto_frame_first_seen(
    spec: TopicSpec, events: list[tuple[int, str, str, Any]]
) -> dict[str, int] | None:
    """Return {child_frame_id: first_seen_ns} when TF frames are auto-discovered."""
    tf_events = [
        ev
        for ev in events
        if ev[1] == spec.topic
        and normalize_msg_type(ev[2]) == "tf2_msgs/msg/TFMessage"
    ]
    if not tf_events:
        return None
    target_frame, _ = _parse_tf_field(spec.field)
    if spec.frames is not None or target_frame is not None:
        return None
    first_seen: dict[str, int] = {}
    for t_ns, _, _, msg in tf_events:
        for tf in msg.transforms:
            cid = str(tf.child_frame_id).strip().lstrip("/")
            if cid and cid not in first_seen:
                first_seen[cid] = t_ns
    return first_seen or None


def _first_ready_time(
    trackers: list[_SpecTracker],
    events: list[tuple[int, str, str, Any]],
    *,
    clock_topic: str | None,
    rate_hz: float | None,
) -> int | None:
    """Earliest time at which every tracker would be ready, ignoring late TF frames."""
    by_topic: dict[str, list[_SpecTracker]] = {}
    for tracker in trackers:
        by_topic.setdefault(tracker.spec.topic, []).append(tracker)

    def apply_event(ev: tuple[int, str, str, Any]) -> bool:
        _, topic, msg_type, msg = ev
        accepted = True
        for tracker in by_topic.get(topic, ()):
            if not tracker.update(msg, msg_type):
                accepted = False
        return accepted

    n = len(events)
    p = 0
    if rate_hz is None:
        for t_ns in (ev[0] for ev in events if ev[1] == clock_topic):
            while p < n and events[p][0] <= t_ns:
                apply_event(events[p])
                p += 1
            if all(tracker.is_ready for tracker in trackers):
                return t_ns
        return None

    while p < n:
        ev = events[p]
        apply_event(ev)
        p += 1
        if all(tracker.is_ready for tracker in trackers):
            return ev[0]
    return None


def _normalize_events(
    events: Iterable[Any],
) -> list[tuple[int, str, str, Any]]:
    normalized: list[tuple[int, str, str, Any]] = []
    for ev in events:
        if isinstance(ev, tuple) and len(ev) == 4:
            t_ns, topic, msg_type, msg = ev
        else:
            t_ns = ev.log_time_ns
            topic = ev.channel.topic
            msg_type = ev.schema.name
            msg = ev.ros_msg
        normalized.append((int(t_ns), str(topic), str(msg_type), msg))
    normalized.sort(key=lambda item: item[0])
    return normalized


def _merge_row(trackers: list[_SpecTracker], indices: list[int]) -> dict[str, float]:
    row: dict[str, float] = {}
    for idx in indices:
        for key, value in trackers[idx].values().items():
            if key in row:
                raise ValueError(
                    f"Duplicate signal name {key!r}; set an explicit prefix to disambiguate"
                )
            row[key] = value
    return row


def merge_topic_streams(
    events: Iterable[Any],
    *,
    state: Any,
    action: Any,
    name: str = "Run",
    source: str = "Hardware",
    rate_hz: float | None = None,
    clock_topic: str | None = None,
    dt: float | None = None,
    resample_irregular: bool = False,
    fps: float | None = None,
    dt_tol: float | None = None,
    method: str = "linear",
    action_method: str = "zoh",
    nan_policy: str | None = None,
    drop_nan: bool = False,
    ffill_nan: bool = False,
    warnings_out: list[dict[str, Any]] | None = None,
) -> tuple[Run, float]:
    """Merge multi-topic ROS 2 message streams onto a synchronized clock.

    Each event may be a ``(time_ns, topic, msg_type, msg)`` tuple or an
    ``mcap_ros2`` message event object.

    When ``rate_hz`` is None, samples are emitted on ``clock_topic`` (defaulting
    to the first state topic) using latest-value hold for all other topics, and
    the resulting timestamps must form a regular interval (unless ``dt`` or
    ``resample_irregular=True`` is supplied). When ``rate_hz`` is provided,
    signals are sampled onto a fixed ``1 / rate_hz`` grid from the first
    timestamp at which every mapped spec has data through the final event
    timestamp using latest-value hold.
    """
    if clock_topic is not None and rate_hz is not None:
        raise ValueError(
            "Pass either 'rate_hz' or 'clock_topic', not both; "
            "rate_hz samples a fixed grid while clock_topic uses message timestamps"
        )
    policy = _resolve_nan_policy(nan_policy, drop_nan, ffill_nan)
    fps = _validate_fps(fps)
    dt_tol = _validate_dt_tol(dt_tol)
    if dt is not None:
        dt = _check_dt_range(dt)
    state_specs = parse_mapping(state)
    action_specs = parse_mapping(action)
    if rate_hz is not None:
        if (
            isinstance(rate_hz, bool)
            or not isinstance(rate_hz, (int, float))
            or not math.isfinite(rate_hz)
            or rate_hz <= 0
        ):
            raise ValueError("rate_hz must be a positive finite number")
        rate_hz = float(rate_hz)

    sorted_events = _normalize_events(events)
    seen_topics = {ev[1] for ev in sorted_events}

    all_specs = [*state_specs, *action_specs]
    for spec in all_specs:
        if spec.topic not in seen_topics:
            raise ValueError(f"No messages received for topic {spec.topic!r}")

    if clock_topic is not None:
        if not isinstance(clock_topic, str) or not clock_topic.strip():
            raise ValueError("clock_topic must be a non-empty topic string")
        clock_topic = clock_topic.strip()
        if clock_topic not in seen_topics:
            raise ValueError(f"No messages received for clock topic {clock_topic!r}")
    elif rate_hz is None:
        clock_topic = state_specs[0].topic

    nan_stats: dict[str, Any] = {}
    trackers = [
        _SpecTracker(
            spec,
            _discover_tf_frames(spec, sorted_events),
            nan_policy=policy,
            stats=nan_stats,
        )
        for spec in all_specs
    ]
    auto_tf_frames: dict[int, dict[str, int]] = {}
    for idx, spec in enumerate(all_specs):
        first_seen = _tf_auto_frame_first_seen(spec, sorted_events)
        if first_seen is not None:
            auto_tf_frames[idx] = first_seen
    if auto_tf_frames:
        base_trackers = [
            _SpecTracker(
                spec,
                None if idx in auto_tf_frames else trackers[idx].tf_required_frames,
                nan_policy=policy,
            )
            for idx, spec in enumerate(all_specs)
        ]
        first_ready_ns = _first_ready_time(
            base_trackers,
            sorted_events,
            clock_topic=clock_topic,
            rate_hz=rate_hz,
        )
        if first_ready_ns is not None:
            # Frames that join shortly after the other streams are ready (e.g. a
            # second TF publisher starting a few ms later) are kept: waiting for
            # them costs only a sliver of the recording, while dropping them
            # would make the signal set depend on startup jitter and break
            # pairing across recordings. Only frames that would truncate a
            # meaningful share of the recording are excluded.
            span_ns = max(sorted_events[-1][0] - first_ready_ns, 0)
            cutoff_ns = first_ready_ns + span_ns * _TF_LATE_FRAME_GRACE_FRACTION
            for idx, first_seen in auto_tf_frames.items():
                late = {
                    frame: t_ns
                    for frame, t_ns in first_seen.items()
                    if t_ns > cutoff_ns
                }
                if not late:
                    continue
                trackers[idx].tf_required_frames = tuple(
                    sorted(frame for frame, t_ns in first_seen.items() if t_ns <= cutoff_ns)
                )
                details = ", ".join(
                    f"{frame!r} (first seen at {t_ns / 1e9:.6g}s)"
                    for frame, t_ns in sorted(late.items(), key=lambda item: item[1])
                )
                msg = (
                    f"TF topic {all_specs[idx].topic!r} has late-joining "
                    f"child_frame_id(s) {details}; excluding them so the recording "
                    "is not truncated. Pass frames="
                    f"{sorted(first_seen)!r} to select frames explicitly."
                )
                _emit_warning(
                    {
                        "code": "late_tf_frame_excluded",
                        "source": all_specs[idx].topic,
                        "frames": sorted(late),
                        "count": len(late),
                        "message": msg,
                    },
                    warnings_out,
                )
    by_topic: dict[str, list[_SpecTracker]] = {}
    for tracker in trackers:
        by_topic.setdefault(tracker.spec.topic, []).append(tracker)

    state_indices = list(range(len(state_specs)))
    action_indices = list(range(len(state_specs), len(all_specs)))

    def apply_event(ev: tuple[int, str, str, Any]) -> bool:
        _, topic, msg_type, msg = ev
        accepted = True
        for tracker in by_topic.get(topic, ()):
            if not tracker.update(msg, msg_type):
                accepted = False
        return accepted

    def check_all_ready() -> None:
        for tracker in trackers:
            if not tracker.is_ready:
                raise ValueError(
                    f"No matching data extracted for topic {tracker.spec.topic!r} "
                    f"(field={tracker.spec.field!r})"
                )

    def emit_nan_summaries() -> None:
        for code in ("leading_nan_dropped", "nan_dropped", "nan_filled"):
            info = nan_stats.get(code)
            if not info:
                continue
            cols = sorted(info["signals"])
            topics = sorted(info["topics"])
            verb = {
                "nan_dropped": "Dropped",
                "leading_nan_dropped": "Dropped",
                "nan_filled": "Forward-filled",
            }[code]
            qualifier = (
                "leading non-finite"
                if code == "leading_nan_dropped"
                else "non-finite"
            )
            _emit_warning(
                {
                    "code": code,
                    "source": ", ".join(topics),
                    "policy": policy,
                    "count": info["count"],
                    "columns": cols,
                    "message": (
                        f"{verb} {info['count']} {qualifier} value(s) in "
                        f"{', '.join(cols)} on ROS topic(s) {', '.join(topics)}"
                    ),
                },
                warnings_out,
            )

    run = Run(name, source)

    if rate_hz is None:
        from statistics import median

        tick_times = [ev[0] for ev in sorted_events if ev[1] == clock_topic]
        emitted_times: list[int] = []
        state_rows: list[dict[str, float]] = []
        action_rows: list[dict[str, float]] = []
        p = 0
        n = len(sorted_events)
        for t_ns in tick_times:
            clock_dropped = False
            while p < n and sorted_events[p][0] <= t_ns:
                ev = sorted_events[p]
                ok = apply_event(ev)
                if not ok and ev[1] == clock_topic and ev[0] == t_ns and policy == "drop":
                    clock_dropped = True
                p += 1
            if not clock_dropped and all(t.is_ready for t in trackers):
                state_rows.append(_merge_row(trackers, state_indices))
                action_rows.append(_merge_row(trackers, action_indices))
                emitted_times.append(t_ns)
        check_all_ready()
        emit_nan_summaries()
        if len(emitted_times) < 2:
            raise ValueError("Need at least two samples")
        t0_ns = emitted_times[0]
        rel_times = [(t - t0_ns) * 1e-9 for t in emitted_times]
        if dt is not None:
            try:
                _regular_interval(emitted_times, fps=fps, dt_tol=dt_tol)
                source_irregular = False
            except ValueError:
                source_irregular = True
            _, out_states, out_actions, _ = resample_samples(
                rel_times,
                state_rows,
                action_rows,
                dt=dt,
                method=method,
                action_method=action_method,
            )
            for s_row, a_row in zip(out_states, out_actions):
                run.log(s_row, a_row)
            run.resampled = True
            run.resampling = _make_resampling_meta(
                method=method,
                action_method=action_method,
                target_dt=dt,
                source_samples=len(state_rows),
                output_samples=len(out_states),
                source_irregular=source_irregular,
            )
            return run, dt
        try:
            out_dt = _regular_interval(emitted_times, fps=fps, dt_tol=dt_tol) * 1e-9
            for s_row, a_row in zip(state_rows, action_rows):
                run.log(s_row, a_row)
            return run, out_dt
        except ValueError:
            if not resample_irregular:
                raise
            deltas = [rel_times[i + 1] - rel_times[i] for i in range(len(rel_times) - 1)]
            target_dt = float(median(deltas))
            if fps is not None:
                target_dt = _snap_dt_to_fps(target_dt, fps, dt_tol=dt_tol)
            target_dt = _check_dt_range(target_dt)
            _, out_states, out_actions, _ = resample_samples(
                rel_times,
                state_rows,
                action_rows,
                dt=target_dt,
                method=method,
                action_method=action_method,
            )
            for s_row, a_row in zip(out_states, out_actions):
                run.log(s_row, a_row)
            run.resampled = True
            run.resampling = _make_resampling_meta(
                method=method,
                action_method=action_method,
                target_dt=target_dt,
                source_samples=len(state_rows),
                output_samples=len(out_states),
                source_irregular=True,
            )
            return run, target_dt

    p = 0
    n = len(sorted_events)
    ready_ns: int | None = None
    while p < n:
        ev = sorted_events[p]
        apply_event(ev)
        p += 1
        if all(t.is_ready for t in trackers):
            ready_ns = ev[0]
            break
    if ready_ns is None:
        check_all_ready()

    end_ns = sorted_events[-1][0]
    k = 0
    while True:
        t_ns = ready_ns + round(k * 1_000_000_000 / rate_hz)
        if t_ns > end_ns:
            break
        while p < n and sorted_events[p][0] <= t_ns:
            apply_event(sorted_events[p])
            p += 1
        run.log(
            _merge_row(trackers, state_indices),
            _merge_row(trackers, action_indices),
        )
        k += 1

    emit_nan_summaries()
    if len(run.frames) < 2:
        raise ValueError("Need at least two samples")
    return run, 1.0 / rate_hz


def ros2_mcap_topics(
    path: Any,
    name: str,
    *,
    state: Any,
    action: Any,
    source: str = "Hardware",
    rate_hz: float | None = None,
    clock_topic: str | None = None,
    dt: float | None = None,
    resample_irregular: bool = False,
    fps: float | None = None,
    dt_tol: float | None = None,
    method: str = "linear",
    action_method: str = "zoh",
    nan_policy: str | None = None,
    drop_nan: bool = False,
    ffill_nan: bool = False,
    warnings_out: list[dict[str, Any]] | None = None,
) -> tuple[Run, float]:
    """Read one or more ROS 2 topics from an MCAP file into a synchronized Run."""
    if clock_topic is not None and rate_hz is not None:
        raise ValueError(
            "Pass either 'rate_hz' or 'clock_topic', not both; "
            "rate_hz samples a fixed grid while clock_topic uses message timestamps"
        )
    from mcap_ros2.decoder import DecoderFactory

    state_specs = parse_mapping(state)
    action_specs = parse_mapping(action)
    topics = sorted(
        {
            *(s.topic for s in state_specs),
            *(s.topic for s in action_specs),
            *([clock_topic.strip()] if isinstance(clock_topic, str) and clock_topic.strip() else []),
        }
    )
    with open(path, "rb") as stream:
        reader, _summary = open_mcap(stream, decoder_factories=[DecoderFactory()])
        events = [
            (
                message.log_time,
                channel.topic,
                schema.name if schema is not None else "",
                ros_msg,
            )
            for schema, channel, message, ros_msg in reader.iter_decoded_messages(
                topics=topics
            )
        ]
    return merge_topic_streams(
        events,
        state=state_specs,
        action=action_specs,
        name=name,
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
