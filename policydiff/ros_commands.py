"""Find the commands a policy sent in a ROS bag, so `policydiff import` can compare them.

A JointState message holds what the robot measured. What the policy asked for is
published on other topics: joint trajectories, command joint states or plain
number arrays. This module picks those topics, reads them beside the joint
positions, and says which ones it used.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from .recorder import Run
from .ros_topics import TopicSpec, extract_spec, normalize_msg_type, parse_field_spec

JOINT_STATE = "sensor_msgs/msg/JointState"
TRAJECTORY = "trajectory_msgs/msg/JointTrajectory"
ARRAYS = ("std_msgs/msg/Float64MultiArray", "std_msgs/msg/Float32MultiArray")
COMMAND_WORDS = re.compile(r"command|cmd|target|desired|setpoint|action|leader|goal", re.I)
GENERIC_NAME = re.compile(r"[\d_\-]*|rosbag2?|bag|data|episode|recording|my_bag(_\d+)?", re.I)


def friendly_name(path: str | Path) -> str:
    """Name a bag after its folder when the file itself is called something like 0_0."""
    p = Path(path)
    stem = p.stem if p.is_file() else p.name
    # rosbag2 splits a bag called NAME into NAME/NAME_0, NAME/NAME_1 and so on.
    if re.fullmatch(re.escape(p.parent.name) + r"_\d+", stem) and p.parent.name:
        stem = p.parent.name
        p = p.parent
    if not GENERIC_NAME.fullmatch(stem):
        return stem
    for folder in p.resolve().parents:
        if folder.name and not GENERIC_NAME.fullmatch(folder.name):
            return folder.name
    return stem


def _open_topics(path: Path, adapter: str):
    """Return ({topic: (type, message count)}, read(topics)) for an MCAP file or a rosbag."""
    if adapter == "ros2_mcap":
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory

        with path.open("rb") as fh:
            summary = make_reader(fh).get_summary()
        topics: dict[str, tuple[str, int]] = {}
        if summary is not None:
            counts = summary.statistics.channel_message_counts if summary.statistics else {}
            for cid, channel in summary.channels.items():
                schema = summary.schemas.get(channel.schema_id)
                kind = normalize_msg_type(schema.name) if schema is not None and schema.name else ""
                seen = topics.get(channel.topic, (kind, 0))[1]
                topics[channel.topic] = (kind, seen + counts.get(cid, 0))

        def read(names: Sequence[str]) -> Iterator[tuple[int, str, Any]]:
            with path.open("rb") as fh:
                reader = make_reader(fh, decoder_factories=[DecoderFactory()])
                for _schema, channel, message, msg in reader.iter_decoded_messages(topics=list(names)):
                    yield message.log_time, channel.topic, msg

        return topics, read

    from .rosbags_adapter import _import_rosbags, _open_bag

    cls, error = _import_rosbags()
    with closing(_open_bag(path, cls, error)) as bag:
        topics = {}
        for c in bag.connections:
            seen = topics.get(c.topic, ("", 0))[1]
            topics[c.topic] = (normalize_msg_type(c.msgtype), seen + getattr(c, "msgcount", 0))

    def read(names: Sequence[str]) -> Iterator[tuple[int, str, Any]]:
        with closing(_open_bag(path, cls, error)) as bag:
            chosen = [c for c in bag.connections if c.topic in names]
            for c, stamp, raw in bag.messages(connections=chosen):
                yield int(stamp), c.topic, bag.deserialize(raw, c.msgtype)

    return topics, read


def _first(read, topic: str) -> Any:
    return next((msg for _t, _name, msg in read([topic])), None)


def find_command_specs(topics, read, state_topic: str, joints: Sequence[str]):
    """Pick the topics that carry position commands for these joints.

    Returns (specs, topics left out because another topic already commands the same joints).
    Named joints win over number arrays, whose order a bag does not record.
    """
    known, named, arrays = set(joints), [], []
    for topic, (kind, count) in sorted(topics.items()):
        if topic == state_topic or not count:
            continue
        if kind == TRAJECTORY:
            msg = _first(read, topic)
            names = {str(n) for n in msg.joint_names} if msg is not None else set()
            if names & known and len(msg.points) and len(msg.points[0].positions):
                named.append((count, topic, names, TopicSpec(topic, "positions")))
        elif kind == JOINT_STATE and COMMAND_WORDS.search(topic):
            msg = _first(read, topic)
            names = {str(n) for n in msg.name} if msg is not None else set()
            if names and names <= known and len(msg.position) == len(names):
                named.append((count, topic, names, TopicSpec(topic, "position")))
        elif kind in ARRAYS and COMMAND_WORDS.search(topic):
            arrays.append(TopicSpec(topic, "data"))
    specs, taken, skipped = [], set(), []
    for _count, topic, names, spec in sorted(named, key=lambda n: (-n[0], n[1])):
        if names & taken:
            skipped.append(topic)
            continue
        specs.append(spec)
        taken |= names
    specs.sort(key=lambda s: s.topic)
    if specs:
        return specs, skipped + [s.topic for s in arrays]
    return arrays, skipped


def read_run(
    path: str | Path,
    adapter: str,
    state_topic: str,
    name: str,
    source: str,
    actions: Sequence[str] | None = None,
) -> tuple[Run, list[float], list[str]] | None:
    """Read joint positions with the policy's commands, sampled at each joint-state message.

    ``actions`` are explicit ``topic`` or ``topic:field`` choices. Without them the command
    topics are detected. Returns None when there are none, so the caller can fall back.
    """
    path = Path(path)
    topics, read = _open_topics(path, adapter)
    notes: list[str] = []
    if topics.get(state_topic, ("", 0))[0] != JOINT_STATE:
        if actions:
            raise ValueError(f"--action needs a JointState topic to pair with, but {state_topic!r} is not one")
        if not any(kind == JOINT_STATE and n for kind, n in topics.values()):
            found = ", ".join(f"{t} ({k.rsplit('/', 1)[-1]})" for t, (k, n) in sorted(topics.items()) if n)
            raise ValueError(f"{path.name} has no joint states to compare. It holds {found or 'no messages'}")
        return None
    first = _first(read, state_topic)
    if first is None:
        raise ValueError(f"No messages found on topic {state_topic!r} in {path}")
    joints = [str(n) for n in first.name]
    if actions:
        specs = [parse_field_spec(a) for a in actions]
        missing = [s.topic for s in specs if not topics.get(s.topic, ("", 0))[1]]
        if missing:
            options = ", ".join(t for t, (_k, n) in sorted(topics.items()) if n)
            raise ValueError(f"No messages on {', '.join(missing)}. Topics in {path.name}: {options}")
    else:
        specs, skipped = find_command_specs(topics, read, state_topic, joints)
        if not specs:
            return None
        if skipped:
            notes.append(f"left out {', '.join(skipped)} (use --action TOPIC to choose)")
    kinds = {t: k for t, (k, _n) in topics.items()}
    by_topic: dict[str, list[TopicSpec]] = {}
    for spec in specs:
        by_topic.setdefault(spec.topic, []).append(spec)
    latest: dict[str, dict[str, float]] = {}
    run, times, early = Run(name, source), [], 0
    started = first_time = None
    state_spec = TopicSpec(state_topic, "position")
    for stamp, topic, msg in read([state_topic, *(t for t in by_topic if t != state_topic)]):
        if topic in by_topic:
            values: dict[str, float] = {}
            for spec in by_topic[topic]:
                values.update(extract_spec(msg, kinds[topic], spec))
            latest[topic] = values
        if topic != state_topic:
            continue
        first_time = stamp if first_time is None else first_time
        if len(latest) < len(by_topic):
            early += 1  # nothing has been commanded yet
            continue
        started = stamp if started is None else started
        state = extract_spec(msg, JOINT_STATE, state_spec)
        action: dict[str, float] = {}
        for chosen in by_topic:
            for key, value in latest[chosen].items():
                if key in action:
                    raise ValueError(f"Two --action topics both set {key!r}. Choose one of them")
                action[key] = value
        run.log({k: state[k] for k in sorted(state)}, action)
        times.append(stamp)
    if len(times) < 2:
        raise ValueError(f"The chosen command topics have no overlap with {state_topic!r} in {path}")
    if early and started - first_time > 5e7:
        notes.append(f"starts {(started - first_time) * 1e-9:.1f} s in, at the first command")
    steps = [(b - a) * 1e-9 for a, b in zip(times, times[1:])]
    gaps = [g for g in steps if g > max(1.0, 20 * sorted(steps)[len(steps) // 2])]
    if gaps:
        count = "a pause" if len(gaps) == 1 else f"{len(gaps)} pauses"
        notes.append(f"has {count} of up to {max(gaps):.1f} s, so it may hold several episodes; the pauses are filled in")
    notes.insert(0, "commands from " + ", ".join(by_topic) + f" ({len(run.schema[1])} signals)")
    run.has_rewards = False
    return run, [(t - times[0]) * 1e-9 for t in times], notes


def fallback_note(run: Run) -> str:
    """Say plainly when the actions are measurements, not commands."""
    names = run.schema[1] if run.schema else []
    kind = "motor effort" if any(n.endswith(" effort") for n in names) else "joint velocity"
    return f"no command topic found, so the actions are measured {kind} (use --action TOPIC to choose one)"
