"""Find the commands a policy sent in a ROS bag, so `policydiff import` can compare them.

A JointState message holds what the robot measured. What the policy asked for is
published on other topics: joint trajectories, command joint states or plain
number arrays. This module picks those topics, reads them beside the joint
positions, and says which ones it used.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from .recorder import Run
from .ros_topics import TopicSpec, extract_spec, normalize_msg_type, open_mcap, parse_field_spec

JOINT_STATE = "sensor_msgs/msg/JointState"
TRAJECTORY = "trajectory_msgs/msg/JointTrajectory"
ARRAYS = ("std_msgs/msg/Float64MultiArray", "std_msgs/msg/Float32MultiArray")
COMMAND_WORDS = re.compile(r"command|cmd|target|desired|setpoint|action|leader|goal", re.I)
GENERIC_NAME = re.compile(r"[\d_\-]*|rosbag2?|bag|data|episode|recording|my_bag(_\d+)?", re.I)


def friendly_name(path: str | Path) -> str:
    """Name a bag after its folder when the file itself is called something like 0_0."""
    p = Path(os.path.abspath(path))  # "." and ".." have no name of their own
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
        from mcap_ros2.decoder import DecoderFactory

        topics: dict[str, tuple[str, int]] = {}

        def add(channel, schema, count: int) -> None:
            kind = normalize_msg_type(schema.name) if schema is not None and schema.name else ""
            topics[channel.topic] = (kind, topics.get(channel.topic, (kind, 0))[1] + count)

        with path.open("rb") as fh:
            reader, summary = open_mcap(fh)
            if summary is not None:
                counts = summary.statistics.channel_message_counts
                for cid, channel in summary.channels.items():
                    add(channel, summary.schemas.get(channel.schema_id), counts.get(cid, 0))
            else:
                for schema, channel, _message in reader.iter_messages(log_time_order=False):
                    add(channel, schema, 1)

        def read(names: Sequence[str]) -> Iterator[tuple[int, str, Any]]:
            with path.open("rb") as fh:
                reader, _summary = open_mcap(fh, decoder_factories=[DecoderFactory()])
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


def _empty(msg: Any, kind: str) -> bool:
    """True for a message that commands nothing, such as the empty trajectory that cancels a goal."""
    if kind == TRAJECTORY:
        return not len(msg.points)
    if kind in ARRAYS:
        return not len(msg.data)
    if kind == JOINT_STATE:
        return not (len(msg.position) or len(msg.velocity) or len(msg.effort))
    return False


def _first(read, topic: str, kind: str = "") -> Any:
    """The first message on a topic; with ``kind``, the first that is not empty."""
    return next((msg for _t, _name, msg in read([topic]) if not _empty(msg, kind)), None)


def find_command_specs(topics, read, state_topic: str, joints: Sequence[str]):
    """Pick the topics that carry position commands for these joints.

    Returns (specs, topics left out because another topic already commands the same joints).
    Trajectories come before joint states, and wider ones before narrower ones.
    Named joints win over number arrays, whose order a bag does not record.
    """
    known, named, arrays = set(joints), [], []
    for topic, (kind, count) in sorted(topics.items()):
        if topic == state_topic or not count:
            continue
        if kind == TRAJECTORY:
            msg = _first(read, topic, kind)
            names = {str(n) for n in msg.joint_names} if msg is not None else set()
            if names & known and len(msg.points[0].positions):
                rank = (0, -len(names & known), -count, topic)
                named.append((rank, names, TopicSpec(topic, "positions")))
        elif kind == JOINT_STATE and COMMAND_WORDS.search(topic):
            msg = _first(read, topic, kind)
            names = {str(n) for n in msg.name} if msg is not None else set()
            if names and names <= known and len(msg.position) == len(names):
                rank = (1, -len(names), -count, topic)
                named.append((rank, names, TopicSpec(topic, "position")))
        elif kind in ARRAYS and COMMAND_WORDS.search(topic):
            if _first(read, topic, kind) is not None:
                arrays.append(TopicSpec(topic, "data"))
    specs, taken, skipped = [], set(), []
    for _rank, names, spec in sorted(named, key=lambda n: n[0]):
        if names & taken:
            skipped.append(spec.topic)
            continue
        specs.append(spec)
        taken |= names
    specs.sort(key=lambda s: s.topic)
    if specs:
        return specs, skipped + [s.topic for s in arrays]
    return arrays, skipped


def _with_position_field(spec: TopicSpec, kind: str, msg: Any) -> TopicSpec:
    """A topic chosen without a field means its positions, as when it is detected."""
    if spec.field is None:
        if kind == TRAJECTORY and len(msg.points[0].positions):
            return replace(spec, field="positions")
        if kind == JOINT_STATE and len(msg.position):
            return replace(spec, field="position")
    return spec


def read_run(
    path: str | Path,
    adapter: str,
    state_topic: str,
    name: str,
    source: str,
    actions: Sequence[str] | None = None,
    info: dict[str, Any] | None = None,
) -> tuple[Run, list[float], list[str]] | None:
    """Read joint positions with the policy's commands, sampled at each joint-state message.

    ``actions`` are explicit ``topic`` or ``topic:field`` choices. Without them the command
    topics are detected. Returns None when there are none, so the caller can fall back.
    ``info``, when given, is filled with what was read, for the import report.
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
        used = {state_topic, *skipped, *(s.topic for s in specs)}
        empty = [
            t for t, (kind, n) in sorted(topics.items())
            if t not in used and n and (kind == TRAJECTORY or kind in ARRAYS and COMMAND_WORDS.search(t))
            and _first(read, t, kind) is None
        ]
        if empty:
            notes.append(f"left out {', '.join(empty)}, which only sent empty messages")
        if skipped:
            notes.append(f"left out {', '.join(skipped)} (use --action TOPIC to choose)")
    kinds = {t: k for t, (k, _n) in topics.items()}
    firsts = {t: _first(read, t, kinds[t]) for t in {s.topic for s in specs}}
    silent = sorted(t for t, msg in firsts.items() if msg is None)
    if silent:
        raise ValueError(f"Every message on {', '.join(silent)} is empty, so there is no command to read")
    if actions:
        specs = [_with_position_field(s, kinds[s.topic], firsts[s.topic]) for s in specs]
    by_topic: dict[str, list[TopicSpec]] = {}
    for spec in specs:
        by_topic.setdefault(spec.topic, []).append(spec)
    latest: dict[str, dict[str, float]] = {t: {} for t in by_topic}
    began: dict[str, dict[str, int]] = {t: {} for t in by_topic}  # when each signal is first commanded
    sent: dict[str, list[int]] = {}
    points: dict[str, list[int]] = {}  # trajectories seen, those with several points, the most
    rows: list[tuple[int, dict[str, float], dict[str, dict[str, float]]]] = []
    state_spec = TopicSpec(state_topic, "position")
    for stamp, topic, msg in read([state_topic, *(t for t in by_topic if t != state_topic)]):
        if topic in by_topic and not _empty(msg, kinds[topic]):
            values: dict[str, float] = {}
            for spec in by_topic[topic]:
                values.update(extract_spec(msg, kinds[topic], spec))
            latest[topic] = {**latest[topic], **values}  # a message may name only some of the joints
            for key in values:
                began[topic].setdefault(key, stamp)
            sent.setdefault(topic, []).append(stamp)
            if kinds[topic] == TRAJECTORY:
                seen = points.setdefault(topic, [0, 0, 0])
                size = len(msg.points)
                seen[:] = seen[0] + 1, seen[1] + (size > 1), max(seen[2], size)
        if topic == state_topic:
            rows.append((stamp, extract_spec(msg, JOINT_STATE, state_spec), dict(latest)))
    owner: dict[str, str] = {}
    for topic, keys in began.items():
        for key in keys:
            if key in owner:
                raise ValueError(f"{owner[key]} and {topic} both command {key!r}. Choose one with --action TOPIC")
            owner[key] = topic
    # Joints can be commanded late: until then they hold their measured position.
    # Other signals have no measurement to hold, so the recording starts once they all exist.
    waits = {k: began[t][k] for k, t in owner.items() if k not in joints}
    first_command = min(min(keys.values()) for keys in began.values())
    run, times = Run(name, source), []
    for stamp, state, sent_so_far in rows:
        commands = {k: v for values in sent_so_far.values() for k, v in values.items()}
        if not commands or any(k not in commands for k in waits):
            continue
        action = {k: commands[k] if k in commands else state[k] for k in owner}
        run.log({k: state[k] for k in sorted(state)}, action)
        times.append(stamp)
    if len(times) < 2:
        raise ValueError(f"The chosen command topics have no overlap with {state_topic!r} in {path}")
    started, last = times[0], times[-1]
    if started - rows[0][0] > 5e7:
        note = f"starts {(started - rows[0][0]) * 1e-9:.1f} s in, at the first command"
        if waits and max(waits.values()) - first_command > 5e7:
            note += f" from {owner[max(waits, key=waits.get)]}"
        notes.append(note)
    ended: dict[str, str] = {}
    for topic, keys in began.items():
        late = {k: t for k, t in keys.items() if t - started > 5e7}
        if late:
            at = (min(late.values()) - started) * 1e-9
            if len(late) < len(keys):
                listed = ", ".join(late) if len(late) < 5 else f"{len(late)} of its joints"
                notes.append(f"{topic} first commands {listed} at {at:.1f} s; until then the measured position is used")
            else:
                notes.append(f"{topic} sends its first command at {at:.1f} s; until then its joints use the measured position")
        stamps = sent[topic]
        if len(stamps) > 1 and last - stamps[-1] > max(1e9, 20 * (stamps[-1] - stamps[0]) / (len(stamps) - 1)):
            ended[topic] = f"{(stamps[-1] - started) * 1e-9:.1f} s"
    if len(ended) == len(by_topic) > 1 and len(set(ended.values())) == 1:
        notes.append(f"the last commands come at {ended[topic]} and are held to the end")
    else:
        notes += [f"{t} sends its last command at {at}, which is held to the end" for t, at in ended.items()]
    steps = [(b - a) * 1e-9 for a, b in zip(times, times[1:])]
    gaps = [g for g in steps if g > max(1.0, 20 * sorted(steps)[len(steps) // 2])]
    if gaps:
        count = "a pause" if len(gaps) == 1 else f"{len(gaps)} pauses"
        notes.append(f"has {count} of up to {max(gaps):.1f} s, so it may hold several episodes; the pauses are filled in")
    notes.insert(0, "commands from " + ", ".join(by_topic) + f" ({len(run.schema[1])} signal{'s' if len(run.schema[1]) != 1 else ''})")
    if info is not None:
        late = {
            t: (len(joined), (max(joined) - started) * 1e-9)
            for t, keys in began.items()
            if (joined := [at for k, at in keys.items() if k in joints and at - started > 5e7])
        }
        state_steps = sorted(b[0] - a[0] for a, b in zip(rows, rows[1:]))
        info.update(
            specs=specs,
            joints=joints,
            sent=sent,
            points=points,
            late=late,
            first_state=rows[0][0],
            last_state=rows[-1][0],
            state_dt=state_steps[len(state_steps) // 2] * 1e-9,
            start_offset_s=(started - rows[0][0]) * 1e-9,
        )
    run.has_rewards = False
    return run, [(t - times[0]) * 1e-9 for t in times], notes


def fallback_note(run: Run, topic: str) -> str:
    """Say plainly when the actions are measurements, not commands."""
    names = run.schema[1] if run.schema else []
    kind = "motor effort" if any(n.endswith(" effort") for n in names) else "joint velocity"
    return f"no command topic found for the joints in {topic}, so the actions are measured {kind} (use --action TOPIC to choose one)"
