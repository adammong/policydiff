"""Read ROS 1 .bag files and ROS 2 .db3 bags via rosbags without a ROS install."""

from contextlib import closing
import math
from pathlib import Path

from .recorder import Run

JOINT_STATE_TYPES = frozenset({"sensor_msgs/msg/JointState", "sensor_msgs/JointState"})
VALID_ACTIONS = frozenset({"effort", "velocity", "auto"})


def _import_rosbags():
    try:
        from rosbags.highlevel import AnyReader, AnyReaderError
        return AnyReader, AnyReaderError
    except ImportError as exc:
        try:
            from rosbags.highlevel import AnyReader
            from rosbags.highlevel.anyreader import AnyReaderError
            return AnyReader, AnyReaderError
        except ImportError:
            raise ValueError(
                "Reading ROS bags (.bag, .db3) requires rosbags. "
                "Install it with: pip install 'policydiff[ros]'"
            ) from exc


def _default_typestore(is_ros1):
    try:
        from rosbags.typesys import Stores, get_typestore
    except ImportError:
        return None
    if is_ros1:
        store = getattr(Stores, "ROS1_NOETIC", None)
    else:
        store = getattr(Stores, "ROS2_HUMBLE", None) or getattr(Stores, "LATEST", None)
    return get_typestore(store) if store is not None else None


def _make_reader(any_reader_cls, paths, typestore):
    if typestore is not None:
        return any_reader_cls(paths, default_typestore=typestore)
    return any_reader_cls(paths)


def _open_bag(path, any_reader_cls, any_reader_error):
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Missing ROS bag path: {path}")

    is_ros1 = path.is_file() and path.suffix.lower() == ".bag"
    typestore = _default_typestore(is_ros1)

    candidates = []
    if is_ros1:
        candidates.append([path])
    elif path.is_dir():
        if (path / "metadata.yaml").is_file():
            candidates.append([path])
        else:
            db3_files = sorted(path.glob("*.db3"))
            if not db3_files:
                raise ValueError(
                    f"Expected metadata.yaml or .db3 files in ROS 2 bag directory: {path}"
                )
            candidates.append(db3_files)
    elif path.is_file() and path.suffix.lower() == ".db3":
        candidates.append([path])
        if (path.parent / "metadata.yaml").is_file():
            candidates.append([path.parent])
    else:
        candidates.append([path])

    last_exc = None
    for bag_paths in candidates:
        try:
            reader = _make_reader(any_reader_cls, bag_paths, typestore)
            reader.open()
            return reader
        except (any_reader_error, OSError) as exc:
            last_exc = exc
    raise ValueError(f"Could not read ROS bag {path}: {last_exc}") from last_exc


def rosbag(path, name, topic="/joint_states", source="Hardware", action="effort"):
    """Read JointState messages from a ROS 1 .bag or ROS 2 .db3 bag via rosbags.

    Matches ``ros2_mcap`` conventions: sorted joint positions become state signals
    and sorted ``<joint> effort`` (or ``<joint> velocity``) values become action
    signals. Pass ``action='velocity'`` or ``action='auto'`` (effort with fallback
    to velocity) when effort measurements are absent.
    """
    any_reader_cls, any_reader_error = _import_rosbags()
    if action not in VALID_ACTIONS:
        raise ValueError(
            f"Unsupported action field {action!r}; choose 'effort', 'velocity', or 'auto'"
        )

    from .adapters import interval

    result = Run(name, source)
    times = []
    chosen_action = None if action == "auto" else action

    with closing(_open_bag(path, any_reader_cls, any_reader_error)) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections:
            available = sorted({c.topic for c in reader.connections})
            detail = (
                f" (available: {', '.join(available)})"
                if available
                else " (bag has no topics)"
            )
            raise ValueError(f"Topic {topic!r} not found in {path}{detail}")

        bad_types = sorted({c.msgtype for c in connections if c.msgtype not in JOINT_STATE_TYPES})
        if bad_types:
            raise ValueError(
                f"Expected sensor_msgs/msg/JointState on {topic!r}, got {', '.join(bad_types)}"
            )

        for connection, timestamp, rawdata in reader.messages(connections=connections):
            try:
                msg = reader.deserialize(rawdata, connection.msgtype)
            except (any_reader_error, OSError) as exc:
                raise ValueError(
                    f"Could not deserialize {connection.msgtype} on {topic!r}: {exc}"
                ) from exc

            names = list(msg.name)
            if not names or len(set(names)) != len(names):
                raise ValueError("Expected unique joint names")

            positions = [float(x) for x in msg.position]
            if len(positions) != len(names):
                raise ValueError(
                    f"Expected {len(names)} joint positions on {topic!r}, got {len(positions)}"
                )
            for joint, value in zip(names, positions, strict=True):
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite position {value!r} for joint {joint!r} on topic "
                        f"{topic!r} at timestamp {int(timestamp)}; remove or interpolate "
                        "NaN/Inf before ingestion"
                    )

            if chosen_action is None:
                if len(msg.effort) == len(names):
                    chosen_action = "effort"
                elif len(msg.velocity) == len(names):
                    chosen_action = "velocity"
                else:
                    raise ValueError(
                        f"JointState on {topic!r} has neither effort nor velocity "
                        f"matching {len(names)} joints"
                    )

            action_values = [float(x) for x in getattr(msg, chosen_action)]
            if len(action_values) != len(names):
                hint = ""
                if chosen_action == "effort" and len(msg.velocity) == len(names):
                    hint = "; pass action='velocity' or action='auto' to use velocity instead"
                elif chosen_action == "velocity" and len(msg.effort) == len(names):
                    hint = "; pass action='effort' or action='auto' to use effort instead"
                raise ValueError(
                    f"Expected {len(names)} joint {chosen_action} values on {topic!r}, "
                    f"got {len(action_values)}{hint}"
                )
            for joint, value in zip(names, action_values, strict=True):
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite {chosen_action} {value!r} for joint {joint!r} on "
                        f"topic {topic!r} at timestamp {int(timestamp)}; remove or "
                        "interpolate NaN/Inf before ingestion"
                    )

            state = dict(zip(names, positions, strict=True))
            act = dict(zip(names, action_values, strict=True))
            ordered = sorted(names)
            result.log(
                {k: state[k] for k in ordered},
                {f"{k} {chosen_action}": act[k] for k in ordered},
            )
            times.append(int(timestamp))

    if not times:
        raise ValueError(f"No messages found on topic {topic!r} in {path}")
    return result, interval(times) * 1e-9


def ros1_bag(path, name, topic="/joint_states", source="Hardware", action="effort"):
    """Read JointState messages from a ROS 1 .bag file via rosbags."""
    return rosbag(path, name, topic=topic, source=source, action=action)


def ros2_db3(path, name, topic="/joint_states", source="Hardware", action="effort"):
    """Read JointState messages from a ROS 2 sqlite3 (.db3) bag via rosbags."""
    return rosbag(path, name, topic=topic, source=source, action=action)
