"""Pure-Python fixed-rate multi-topic recorder for PolicyDiff ROS 2.

Zero ``rclpy`` dependency so this module can be imported and tested directly
without a ROS 2 installation. When ``policydiff`` is on ``sys.path``, it reuses
``policydiff.ros_topics`` and ``policydiff.recorder.StreamingRun`` directly;
otherwise it falls back to compatible standalone implementations matching
``docs/format.md`` Section 11 and the ``topic:field`` syntax from #19.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import re
import threading
from typing import Any
import zlib

FORMAT_VERSION = 1
JSONL_SUFFIXES = (".pdrec.jsonl", ".pdrec.jsonl.gz", ".jsonl", ".jsonl.gz")

_SCALAR_REWARD_TYPES = frozenset(
    {
        "std_msgs/msg/Float64",
        "std_msgs/msg/Float32",
        "std_msgs/msg/Int64",
        "std_msgs/msg/Int32",
        "std_msgs/msg/Float64Stamped",
        "std_msgs/msg/Float32Stamped",
    }
)
_SCALAR_SHORT_MAP = {t.rsplit("/", 1)[-1]: t for t in _SCALAR_REWARD_TYPES}
_RESERVED_HEADER_KEYS = frozenset(
    {"type", "format", "task", "seed", "dt", "signals", "run", "has_rewards"}
)


def is_jsonl_path(path: str | Path) -> bool:
    """Return True if path uses a supported streaming JSONL extension."""
    return Path(path).name.lower().endswith(JSONL_SUFFIXES)


def _is_gzip_path(path: str | Path) -> bool:
    return Path(path).name.lower().endswith(".gz")


def _validate_finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return out


def _validate_dt(dt: float) -> float:
    if (
        isinstance(dt, bool)
        or not isinstance(dt, (int, float))
        or not math.isfinite(dt)
        or not 0.00001 <= dt <= 60
    ):
        raise ValueError("Expected a finite dt in [1e-5, 60] seconds")
    return float(dt)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be an integer, got {seed!r}")
    return seed


def _validate_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string, got {value!r}")
    return value


try:
    from policydiff.ros_topics import (  # type: ignore[import-not-found]
        SUPPORTED_MSG_TYPES,
        TopicSpec,
        _extract_tf_frames,
        _parse_tf_field,
        _require_finite_signals,
        extract_message,
        extract_spec,
        normalize_msg_type,
        parse_field_spec,
        parse_mapping,
    )

    _USING_POLICYDIFF_ROS_TOPICS = True
except ImportError:  # pragma: no cover - exercised in standalone colcon builds
    _USING_POLICYDIFF_ROS_TOPICS = False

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
    class TopicSpec:  # type: ignore[no-redef]
        """Selection of numeric signals from one ROS 2 topic."""

        topic: str
        field: str | None = None
        prefix: str | None = None
        names: tuple[str, ...] | None = None
        joints: tuple[str, ...] | None = None
        frames: tuple[str, ...] | None = None
        point_index: int = 0

    def normalize_msg_type(msg_type: str) -> str:  # type: ignore[misc]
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
        return topic.strip().strip("/") if topic else ""

    def _apply_prefix(prefix: str | None, label: str) -> str:
        return f"{prefix}.{label}" if prefix else label

    def _require_finite_signals(  # type: ignore[misc]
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

    def parse_field_spec(spec: str) -> TopicSpec:  # type: ignore[misc]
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

    def _spec_from_dict(
        data: dict[str, Any], *, default_topic: str | None = None
    ) -> TopicSpec:
        unknown = set(data) - _ALLOWED_SPEC_KEYS
        if unknown:
            raise ValueError(f"Unknown topic spec options: {sorted(unknown)}")
        topic = data.get("topic", default_topic)
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("Topic spec requires a non-empty 'topic' string")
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
        if (
            isinstance(point_index, bool)
            or not isinstance(point_index, int)
            or point_index < 0
        ):
            raise ValueError("'point_index' must be a non-negative integer")
        return TopicSpec(
            topic=topic.strip(),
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

    def parse_mapping(mapping: Any) -> list[TopicSpec]:  # type: ignore[misc]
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
                if len(getattr(msg, f, ()) or ()) > 0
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
            if len(getattr(msg, canonical, ()) or ()) == 0:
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
            if not vals:
                vals = getattr(point, "efforts", None)
            return list(vals) if vals else []
        vals = getattr(point, canonical, None)
        return list(vals) if vals else []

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

    def _parse_tf_field(field: str | None) -> tuple[str | None, str | None]:  # type: ignore[misc]
        if field is None:
            return None, None
        f = field[len("transform.") :] if field.startswith("transform.") else field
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

    def _extract_tf_frames(  # type: ignore[misc]
        msg: Any,
        *,
        field: str | None,
        prefix: str | None,
        frames: tuple[str, ...] | None,
    ) -> dict[str, dict[str, float]]:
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
            [f for f in wanted if f in by_frame]
            if wanted is not None
            else sorted(by_frame)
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

    def extract_message(  # type: ignore[misc]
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
    ) -> dict[str, float]:
        canonical = normalize_msg_type(msg_type)
        if canonical == "sensor_msgs/msg/JointState":
            result = _extract_joint_state(
                msg, field=field, prefix=prefix, joints=joints
            )
        elif canonical == "trajectory_msgs/msg/JointTrajectory":
            result = _extract_joint_trajectory(
                msg,
                field=field,
                prefix=prefix,
                joints=joints,
                point_index=point_index,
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
            per_frame = _extract_tf_frames(
                msg, field=field, prefix=prefix, frames=frames
            )
            result = {}
            for signals in per_frame.values():
                result.update(signals)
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
        _require_finite_signals(result, topic=topic)
        return result

    def extract_spec(msg: Any, msg_type: str, spec: TopicSpec) -> dict[str, float]:  # type: ignore[misc]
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
        )


try:
    from policydiff.recorder import StreamingRun as _StreamingRun  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised in standalone colcon builds

    class _StreamingRun:  # type: ignore[no-redef]
        """Standalone writer matching docs/format.md Section 11 byte-for-byte."""

        def __init__(
            self,
            path: str | Path,
            name: str,
            *,
            dt: float,
            seed: int = 0,
            task: str = "Robot",
            source: str = "Simulation",
            outcome: str = "Recorded",
            flush: bool = True,
            has_rewards: bool | None = None,
            metadata: Mapping[str, Any] | None = None,
        ) -> None:
            self.path = Path(path)
            if not is_jsonl_path(self.path):
                raise ValueError(
                    f"Expected a streaming JSONL path ending in {', '.join(JSONL_SUFFIXES)}, "
                    f"got {self.path.name!r}"
                )
            self.name = _validate_string(name, "Run name")
            self.source = _validate_string(source, "Run source")
            self.dt = _validate_dt(dt)
            self.seed = _validate_seed(seed)
            self.task = _validate_string(task, "Task")
            self.outcome = _validate_string(outcome, "Outcome")
            self.flush = bool(flush)
            if has_rewards is not None and not isinstance(has_rewards, bool):
                raise ValueError(
                    f"has_rewards must be a bool or None, got {has_rewards!r}"
                )
            self.has_rewards = has_rewards
            self._metadata: dict[str, Any] = {}
            if metadata is not None:
                if not isinstance(metadata, Mapping):
                    raise ValueError("metadata must be a mapping")
                overlap = _RESERVED_HEADER_KEYS & set(metadata.keys())
                if overlap:
                    raise ValueError(
                        f"metadata cannot override reserved header keys: {sorted(overlap)}"
                    )
                json.dumps(dict(metadata), allow_nan=False)
                self._metadata = dict(metadata)

            self.schema: list[list[str]] | None = None
            self.frame_count = 0
            self.score = 0.0
            self.closed = False
            self._header_written = False
            self._gzip = _is_gzip_path(self.path)
            self._raw_fh = self.path.open("wb")
            if self._gzip:
                try:
                    self._gz_fh: gzip.GzipFile | None = gzip.GzipFile(
                        filename="", mode="wb", fileobj=self._raw_fh, mtime=0
                    )
                except Exception:
                    self._raw_fh.close()
                    raise
            else:
                self._gz_fh = None

        def _write_record(self, obj: dict[str, Any]) -> None:
            if self.closed:
                raise ValueError("StreamingRun is already closed")
            line = json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"
            encoded = line.encode("utf8")
            if self._gz_fh is not None:
                self._gz_fh.write(encoded)
                if self.flush:
                    self._gz_fh.flush(zlib.Z_SYNC_FLUSH)
                    self._raw_fh.flush()
            else:
                self._raw_fh.write(encoded)
                if self.flush:
                    self._raw_fh.flush()

        def _write_header(self, schema: list[list[str]]) -> None:
            header: dict[str, Any] = {
                "type": "header",
                "format": FORMAT_VERSION,
                "task": self.task,
                "seed": self.seed,
                "dt": self.dt,
                "signals": schema,
                "run": {
                    "name": self.name,
                    "source": self.source,
                    "outcome": self.outcome,
                },
            }
            if self.has_rewards is not None:
                header["has_rewards"] = self.has_rewards
            if self._metadata:
                header.update(self._metadata)
            self._write_record(header)
            self.schema = schema
            self._header_written = True

        def log(
            self,
            state: Mapping[str, float],
            action: Mapping[str, float],
            reward: float = 0.0,
            jpeg: bytes | None = None,
            *,
            timestamp: float | None = None,
        ) -> None:
            if self.closed:
                raise ValueError("StreamingRun is already closed")
            if not state or not action:
                raise ValueError("Include state and action signals")
            schema = [list(state), list(action)]
            if not all(isinstance(n, str) and n for grp in schema for n in grp):
                raise ValueError("Signal names must be non-empty strings")
            if len(set(schema[0])) != len(schema[0]) or len(set(schema[1])) != len(
                schema[1]
            ):
                raise ValueError("Signal names must be unique within state and action")
            if self.schema is not None and self.schema != schema:
                raise ValueError("Signal order changed during the episode")
            if jpeg is not None:
                raise ValueError("Standalone recorder does not support JPEG frames")
            rew = _validate_finite_number(reward, "Reward")
            state_vals = [
                _validate_finite_number(v, f"State[{k}]") for k, v in state.items()
            ]
            action_vals = [
                _validate_finite_number(v, f"Action[{k}]") for k, v in action.items()
            ]
            ts = (
                _validate_finite_number(timestamp, "Timestamp")
                if timestamp is not None
                else None
            )
            if not self._header_written:
                self._write_header(schema)
            record: dict[str, Any] = {
                "type": "frame",
                "frame": [rew, *state_vals, *action_vals, None],
            }
            if ts is not None:
                record["timestamp"] = ts
            self._write_record(record)
            self.frame_count += 1
            self.score += rew

        def close(
            self, outcome: str | None = None, *, write_summary: bool = True
        ) -> None:
            if self.closed:
                return
            if outcome is not None:
                self.outcome = _validate_string(outcome, "Outcome")
            try:
                if write_summary and self._header_written:
                    self._write_record(
                        {
                            "type": "summary",
                            "outcome": self.outcome,
                            "score": self.score,
                            "frames": self.frame_count,
                        }
                    )
            finally:
                self.closed = True
                try:
                    if self._gz_fh is not None:
                        self._gz_fh.close()
                finally:
                    self._raw_fh.close()


def _normalize_scalar_reward_type(msg_type: str) -> str:
    raw = msg_type.strip() if isinstance(msg_type, str) else ""
    if raw in _SCALAR_REWARD_TYPES:
        return raw
    if raw in _SCALAR_SHORT_MAP:
        return _SCALAR_SHORT_MAP[raw]
    if raw.count("/") == 1:
        pkg, typ = raw.split("/", 1)
        candidate = f"{pkg}/msg/{typ}"
        if candidate in _SCALAR_REWARD_TYPES:
            return candidate
    return raw


def extract_reward(msg: Any, msg_type: str, spec: TopicSpec) -> float:
    """Extract a single finite scalar reward value from a ROS 2 message."""
    scalar_type = _normalize_scalar_reward_type(msg_type)
    if scalar_type in _SCALAR_REWARD_TYPES and spec.field in (None, "data"):
        return _validate_finite_number(msg.data, f"Reward[{spec.topic}]")
    values = extract_spec(msg, msg_type, spec)
    if len(values) != 1:
        raise ValueError(
            f"Reward spec {spec.topic!r} (field={spec.field!r}) must extract "
            f"exactly 1 scalar value, got {len(values)}"
        )
    return _validate_finite_number(next(iter(values.values())), f"Reward[{spec.topic}]")


class _LiveSpecTracker:
    """Latest-value-hold tracker for one TopicSpec."""

    def __init__(self, spec: TopicSpec) -> None:
        self.spec = spec
        self._required_tf_frames: tuple[str, ...] | None = None
        self._tf_initialized = False
        self._tf_frames: dict[str, dict[str, float]] = {}
        self._latest: dict[str, float] | None = None
        self._is_tf = False

    def _init_tf_requirements(self) -> None:
        if self._tf_initialized:
            return
        self._tf_initialized = True
        if self.spec.frames is not None:
            target_frame, _ = _parse_tf_field(self.spec.field)
            normalized = tuple(f.lstrip("/") for f in self.spec.frames)
            if target_frame is not None and target_frame not in normalized:
                raise ValueError(
                    f"TFMessage field frame {target_frame!r} is not in frames "
                    f"{self.spec.frames!r}"
                )
            self._required_tf_frames = (
                (target_frame,) if target_frame is not None else normalized
            )
        elif self.spec.field is not None:
            target_frame, _ = _parse_tf_field(self.spec.field)
            if target_frame is not None:
                self._required_tf_frames = (target_frame,)

    @property
    def is_ready(self) -> bool:
        if self._is_tf and self._required_tf_frames is not None:
            return all(f in self._tf_frames for f in self._required_tf_frames)
        return self._latest is not None

    def update(self, msg: Any, msg_type: str) -> None:
        canonical = normalize_msg_type(msg_type)
        if canonical == "tf2_msgs/msg/TFMessage":
            self._is_tf = True
            self._init_tf_requirements()
            per_frame = _extract_tf_frames(
                msg,
                field=self.spec.field,
                prefix=self.spec.prefix,
                frames=self.spec.frames,
            )
            for frame, signals in per_frame.items():
                _require_finite_signals(signals, topic=self.spec.topic, frame=frame)
            self._tf_frames.update(per_frame)
            if self._required_tf_frames is None and self._tf_frames:
                merged: dict[str, float] = {}
                for frame in sorted(self._tf_frames):
                    merged.update(self._tf_frames[frame])
                self._latest = merged
            return
        self._latest = extract_spec(msg, canonical, self.spec)

    def values(self) -> dict[str, float]:
        if self._is_tf and self._required_tf_frames is not None:
            out: dict[str, float] = {}
            for frame in self._required_tf_frames:
                out.update(self._tf_frames[frame])
            return out
        return dict(self._latest) if self._latest is not None else {}


class TopicRecorder:
    """Fixed-rate latest-value sampler writing streaming ``.pdrec.jsonl[.gz]``.

    Lifecycle:
    - ``start()`` opens the output file (if not already open) and begins
      recording on subsequent ``tick()`` calls. Returns ``False`` if already
      recording; raises ``RuntimeError`` if already finalized.
    - ``stop(finalize=False)`` (or ``pause()``) pauses emission so ``start()``
      can resume cleanly into the same file.
    - ``stop(finalize=True)`` (the default) flushes, writes the trailing
      ``summary`` line (when at least one frame was written), and closes the
      file so it is immediately readable by PolicyDiff tools.
    - ``close()`` finalizes idempotently (safe for SIGINT handlers and
      context-manager exit).
    """

    def __init__(
        self,
        output_path: str | Path,
        *,
        state: Any,
        action: Any,
        rate_hz: float,
        task: str = "ROS2",
        seed: int = 0,
        name: str = "ROS2",
        source: str = "Hardware",
        outcome: str = "Recorded",
        reward: Any = None,
        has_rewards: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
        flush: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        if not is_jsonl_path(self.output_path):
            raise ValueError(
                f"Expected a streaming JSONL path ending in {', '.join(JSONL_SUFFIXES)}, "
                f"got {self.output_path.name!r}"
            )
        if (
            isinstance(rate_hz, bool)
            or not isinstance(rate_hz, (int, float))
            or not math.isfinite(rate_hz)
            or rate_hz <= 0
        ):
            raise ValueError("rate_hz must be a positive finite number")
        self.rate_hz = float(rate_hz)
        self.dt = _validate_dt(1.0 / self.rate_hz)
        self.task = _validate_string(task, "Task")
        self.seed = _validate_seed(seed)
        self.name = _validate_string(name, "Run name")
        self.source = _validate_string(source, "Run source")
        self.outcome = _validate_string(outcome, "Outcome")
        self.flush = bool(flush)
        self.metadata = dict(metadata) if metadata is not None else None

        self.state_specs = parse_mapping(state)
        self.action_specs = parse_mapping(action)
        self.reward_spec: TopicSpec | None = None
        if reward is not None:
            if isinstance(reward, TopicSpec):
                self.reward_spec = reward
            elif isinstance(reward, str):
                self.reward_spec = parse_field_spec(reward)
            else:
                parsed = parse_mapping(reward)
                if len(parsed) != 1:
                    raise ValueError("reward must specify a single topic spec")
                self.reward_spec = parsed[0]

        if has_rewards is None:
            self.has_rewards: bool | None = self.reward_spec is not None
        else:
            if not isinstance(has_rewards, bool):
                raise ValueError(
                    f"has_rewards must be a bool or None, got {has_rewards!r}"
                )
            self.has_rewards = has_rewards

        self._state_trackers = [_LiveSpecTracker(spec) for spec in self.state_specs]
        self._action_trackers = [_LiveSpecTracker(spec) for spec in self.action_specs]
        self._by_topic: dict[str, list[_LiveSpecTracker]] = {}
        for tracker in (*self._state_trackers, *self._action_trackers):
            self._by_topic.setdefault(tracker.spec.topic, []).append(tracker)

        self._latest_reward = 0.0
        self._writer: _StreamingRun | None = None
        self._recording = False
        self._closed = False
        self._lock = threading.RLock()

    @property
    def topics(self) -> list[str]:
        """Sorted list of unique topic names referenced by this recorder."""
        names = set(self._by_topic)
        if self.reward_spec is not None:
            names.add(self.reward_spec.topic)
        return sorted(names)

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def is_ready(self) -> bool:
        """True once every state and action spec has received valid data."""
        with self._lock:
            return all(
                t.is_ready for t in (*self._state_trackers, *self._action_trackers)
            )

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._writer.frame_count if self._writer is not None else 0

    @property
    def score(self) -> float:
        with self._lock:
            return self._writer.score if self._writer is not None else 0.0

    @property
    def schema(self) -> list[list[str]] | None:
        with self._lock:
            return self._writer.schema if self._writer is not None else None

    @property
    def missing_topics(self) -> list[str]:
        """Topics that have not yet supplied valid data for all mapped specs."""
        with self._lock:
            missing = {
                t.spec.topic
                for t in (*self._state_trackers, *self._action_trackers)
                if not t.is_ready
            }
            return sorted(missing)

    def _ensure_writer(self) -> _StreamingRun:
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = _StreamingRun(
                self.output_path,
                self.name,
                dt=self.dt,
                seed=self.seed,
                task=self.task,
                source=self.source,
                outcome=self.outcome,
                flush=self.flush,
                has_rewards=self.has_rewards,
                metadata=self.metadata,
            )
        return self._writer

    def start(self) -> bool:
        """Start or resume recording.

        Returns ``True`` if transitioned to recording, ``False`` if already
        recording. Raises ``RuntimeError`` if the recording was already
        finalized/closed.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "Recording is already finalized; create a new TopicRecorder "
                    "to start another recording"
                )
            if self._recording:
                return False
            self._ensure_writer()
            self._recording = True
            return True

    def pause(self) -> bool:
        """Pause recording without writing a summary or closing the file."""
        return self.stop(finalize=False)

    def stop(self, *, outcome: str | None = None, finalize: bool = True) -> bool:
        """Stop recording, optionally finalizing the output file.

        When ``finalize=True`` (default), writes the trailing summary line (if
        at least one frame was recorded), flushes, and closes the file. Returns
        ``True`` if state changed (stopped or finalized), ``False`` otherwise.
        """
        with self._lock:
            if self._closed:
                return False
            if outcome is not None:
                self.outcome = _validate_string(outcome, "Outcome")
            if not finalize:
                if not self._recording:
                    return False
                self._recording = False
                return True
            was_active = self._recording or self._writer is not None
            self._recording = False
            self._closed = True
            if self._writer is not None:
                self._writer.close(outcome=self.outcome, write_summary=True)
            return was_active

    def close(self, outcome: str | None = None, *, write_summary: bool = True) -> None:
        """Idempotently flush and close the underlying streaming writer."""
        with self._lock:
            if self._closed:
                return
            if outcome is not None:
                self.outcome = _validate_string(outcome, "Outcome")
            self._recording = False
            self._closed = True
            if self._writer is not None:
                self._writer.close(outcome=self.outcome, write_summary=write_summary)

    def on_message(self, topic: str, msg_type: str, msg: Any) -> None:
        """Ingest one ROS 2 message and update latest-value trackers."""
        with self._lock:
            if self.reward_spec is not None and topic == self.reward_spec.topic:
                self._latest_reward = extract_reward(msg, msg_type, self.reward_spec)
            for tracker in self._by_topic.get(topic, ()):
                tracker.update(msg, msg_type)

    @staticmethod
    def _merge_trackers(trackers: list[_LiveSpecTracker]) -> dict[str, float]:
        row: dict[str, float] = {}
        for tracker in trackers:
            for key, value in tracker.values().items():
                if key in row:
                    raise ValueError(
                        f"Duplicate signal name {key!r}; set an explicit prefix to disambiguate"
                    )
                row[key] = value
        return row

    def tick(self, timestamp: float | None = None) -> bool:
        """Sample latest values onto the fixed-rate stream if recording and ready.

        Returns ``True`` if a frame was emitted, ``False`` if paused, stopped,
        or still waiting for one or more topics to publish.
        """
        with self._lock:
            if not self._recording or self._closed:
                return False
            if not all(
                t.is_ready for t in (*self._state_trackers, *self._action_trackers)
            ):
                return False
            writer = self._ensure_writer()
            state_row = self._merge_trackers(self._state_trackers)
            action_row = self._merge_trackers(self._action_trackers)
            ts = (
                _validate_finite_number(timestamp, "Timestamp")
                if timestamp is not None
                else writer.frame_count * self.dt
            )
            writer.log(
                state_row,
                action_row,
                reward=self._latest_reward,
                timestamp=ts,
            )
            return True

    def __enter__(self) -> TopicRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close(write_summary=exc_type is None)
        return False


__all__ = [
    "FORMAT_VERSION",
    "JSONL_SUFFIXES",
    "SUPPORTED_MSG_TYPES",
    "TopicRecorder",
    "TopicSpec",
    "extract_message",
    "extract_reward",
    "extract_spec",
    "is_jsonl_path",
    "normalize_msg_type",
    "parse_field_spec",
    "parse_mapping",
]
