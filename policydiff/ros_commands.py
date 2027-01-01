"""Find the commands a policy sent in a ROS bag, so `policydiff import` can compare them.

A JointState message holds what the robot measured. What the policy asked for is
published on other topics: joint trajectories, command joint states or plain
number arrays. This module picks those topics, reads them beside the joint
positions, and says which ones it used.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

from .recorder import Run
from .ros_topics import TopicSpec, extract_spec, normalize_msg_type, open_mcap, parse_field_spec

JOINT_STATE = "sensor_msgs/msg/JointState"
TRAJECTORY = "trajectory_msgs/msg/JointTrajectory"
ARRAYS = ("std_msgs/msg/Float64MultiArray", "std_msgs/msg/Float32MultiArray")
COMMAND_WORDS = re.compile(r"command|cmd|target|desired|setpoint|action|leader|goal", re.I)
_POINT = re.compile(r"points\[\d+\]")
_GOAL_SECONDS = 0.5  # a single trajectory point this far ahead is a move, not the next setpoint
_FINEST_DT = 0.002  # commands faster than 500 Hz don't make the grid finer
_MOST_SAMPLES = 200_000  # nor do they when that would give a run more samples than this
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


def find_command_specs(topics, read, state_topics: Sequence[str], joints: Sequence[str]):
    """Pick the topics that carry position commands for these joints.

    Returns (specs, topics left out because another topic already commands the same joints).
    Trajectories come before joint states, and wider ones before narrower ones.
    Named joints win over number arrays, whose order a bag does not record.
    """
    known, named, arrays = set(joints), [], []
    for topic, (kind, count) in sorted(topics.items()):
        if topic in state_topics or not count:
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


class _Segment:
    """What one command message asks of one signal, from the moment it arrives."""

    def __init__(self, arrive: int, value, times: list[int] | None = None, origin: float | None = None):
        self.arrive = arrive
        self.times = times  # when each trajectory point is due, None for a value that applies at once
        self.origin = origin  # what was commanded when the trajectory arrived
        self._value = value
        self._read: dict[int, float] = {}

    def point(self, index: int) -> float:
        if index not in self._read:
            self._read[index] = self._value(index)
        return self._read[index]

    def at(self, stamp: int) -> float:
        if self.times is None:
            return self.point(0)
        i = bisect_right(self.times, stamp) - 1
        if i == len(self.times) - 1:
            return self.point(i)
        if i >= 0:
            done = (stamp - self.times[i]) / (self.times[i + 1] - self.times[i])
            return self.point(i) + (self.point(i + 1) - self.point(i)) * done
        first = self.point(0)
        if self.origin is None or self.times[0] <= self.arrive:
            return first
        done = (stamp - self.arrive) / (self.times[0] - self.arrive)
        return self.origin + (first - self.origin) * done

    @property
    def end(self) -> int:
        return max(self.arrive, self.times[-1]) if self.times else self.arrive


def _constant(value: float, arrive: int) -> _Segment:
    return _Segment(arrive, lambda _index: value)


def _interpolate(times: list[int], values: list[float], stamp: int) -> float:
    """A measured value at ``stamp``, held at the first and last reading outside them."""
    i = bisect_right(times, stamp) - 1
    if i < 0:
        return values[0]
    if i == len(times) - 1 or times[i] == stamp:
        return values[i]
    done = (stamp - times[i]) / (times[i + 1] - times[i])
    return values[i] + (values[i + 1] - values[i]) * done


def _median_step(stamps: Sequence[int]) -> float:
    """The usual interval in seconds between messages, or 0 when there is none."""
    steps = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
    return median(steps) * 1e-9 if steps else 0.0


def _named(names: Sequence[str]) -> str:
    return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


def _read_states(read, path: Path, topics: Sequence[str]):
    """Joint positions by source: one per topic and set of joint names.

    Publishers that share a topic each list their own joints. They are merged by name
    when no joint is in two of those lists, and refused otherwise.
    """
    sources: dict[tuple[str, frozenset], tuple[list[int], list[dict[str, float]]]] = {}
    joints: dict[str, str] = {}
    specs = {topic: TopicSpec(topic, "position") for topic in topics}
    for stamp, topic, msg in read(list(topics)):
        names = [str(n) for n in msg.name]
        key = (topic, frozenset(names))
        found = sources.get(key)
        if found is None:
            shared = sorted(set(names) & set(joints))
            if shared:
                other = joints[shared[0]]
                if other == topic:
                    raise ValueError(
                        f"{topic} in {path.name} lists different joints from one message to the next, and "
                        f"{_named(shared)} appears in more than one of those lists, so they can't be merged. "
                        "Pick joint state topics whose joints don't overlap with --state TOPIC"
                    )
                raise ValueError(
                    f"{other} and {topic} both report {_named(shared)}, so they can't be merged. "
                    "Pass --state only for the topics to keep"
                )
            joints.update(dict.fromkeys(names, topic))
            found = sources[key] = ([], [])
        found[0].append(stamp)
        found[1].append(extract_spec(msg, JOINT_STATE, specs[topic]))
    for topic in topics:
        if not any(source == topic for source, _names in sources):
            raise ValueError(f"No messages found on topic {topic!r} in {path}")
    return sources, list(joints)


def _trajectory_times(msg: Any, arrive: int) -> list[int] | None:
    """When the controller reaches each point, or None if time_from_start can't be followed."""
    offsets = []
    for point in msg.points:
        since = getattr(point, "time_from_start", None)
        if since is None:
            return None
        offsets.append(int(since.sec) * 1_000_000_000 + int(since.nanosec))
    if offsets[-1] <= 0 or offsets[0] < 0 or any(b <= a for a, b in zip(offsets, offsets[1:])):
        return None
    # A header stamp from another clock (simulation time, say) can't be used, so count from arrival.
    header = getattr(msg, "header", None)
    stamp = 0
    if header is not None:
        stamp = int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)
    begin = stamp if stamp and -1_000_000_000 <= stamp - arrive <= 10_000_000_000 else arrive
    return [begin + offset for offset in offsets]


def _segments(messages, kind: str, specs: Sequence[TopicSpec], measured) -> tuple[dict, dict]:
    """Turn one command topic's messages into segments per signal.

    A trajectory of several points is followed in time_from_start, as a controller does: a newer
    message replaces the rest of the one before. A single point is the command from the moment it
    is sent, unless it asks for a move lasting _GOAL_SECONDS or more. A field that names a point,
    such as points[0].positions, is always that point and nothing else.
    """
    segments: dict[str, list[_Segment]] = {}
    stats = {"messages": 0, "multi": 0, "most": 0, "untimed": 0}
    for arrive, msg in messages:
        if _empty(msg, kind):
            # An empty trajectory cancels the goal: the controller stops where it is.
            if kind == TRAJECTORY:
                for made in segments.values():
                    made.append(_constant(made[-1].at(arrive), arrive))
            continue
        if kind == TRAJECTORY:
            stats["messages"] += 1
            stats["multi"] += len(msg.points) > 1
            stats["most"] = max(stats["most"], len(msg.points))
        for spec in specs:
            times = None
            if kind == TRAJECTORY and not _POINT.search(spec.field or ""):
                times = _trajectory_times(msg, arrive)
                if times is None:
                    stats["untimed"] += len(msg.points) > 1
                elif len(times) == 1 and times[0] - arrive < _GOAL_SECONDS * 1e9:
                    times = None
            if times is None:
                for key, value in extract_spec(msg, kind, spec).items():
                    segments.setdefault(key, []).append(_constant(value, arrive))
                continue
            for key in extract_spec(msg, kind, replace(spec, point_index=0)):

                def point(i, key=key, msg=msg, spec=spec):
                    field = f"points[{i}].{spec.field}" if spec.field else None
                    return extract_spec(msg, kind, replace(spec, field=field, point_index=i))[key]

                made = segments.setdefault(key, [])
                origin = made[-1].at(arrive) if made else measured(key, arrive)
                made.append(_Segment(arrive, point, times, origin))
    return segments, stats


def _never_reached(segments: dict[str, list[_Segment]], last: int) -> tuple[int, int, int]:
    """(points sent, points no controller gets to, messages holding such points)."""
    messages: dict[int, tuple[int, int]] = {}
    for made in segments.values():
        for i, segment in enumerate(made):
            if not segment.times or len(segment.times) < 2:
                continue
            times = segment.times
            # Points whose successor was already due when the message arrived are skipped.
            late = sum(t <= segment.arrive for t in times[1:])
            if i + 1 < len(made):
                # A point is used if the one before it is passed with time to spare.
                end = made[i + 1].arrive
                cut = late + sum(times[k - 1] >= end - 0.1 * (times[k] - times[k - 1]) for k in range(1, len(times)))
            else:
                # A plan that runs a moment past the end of the recording is not worth a warning.
                cut = late + sum(t > last + 500_000_000 for t in times[1:])
            seen = messages.get(segment.arrive, (0, 0))
            messages[segment.arrive] = (max(seen[0], len(times)), max(seen[1], cut))
    return (
        sum(size for size, _ in messages.values()),
        sum(cut for _, cut in messages.values()),
        sum(cut > 0 for _, cut in messages.values()),
    )


def _lost_commands(made: list[_Segment], samples: list[int]) -> int:
    """Commands that fell between two samples and asked for something neither sample shows."""
    arrivals = [s.arrive for s in made]
    values, lost = [], []
    for i, segment in enumerate(made):
        if segment.times is not None:
            continue
        values.append(segment.point(0))
        k = bisect_left(samples, segment.arrive)
        if not 0 < k < len(samples) or i + 1 == len(made) or samples[k] < arrivals[i + 1]:
            continue
        seen = [made[bisect_right(arrivals, t) - 1].at(t) for t in samples[k - 1 : k + 1] if t >= arrivals[0]]
        lost.append((segment.point(0), seen))
    if not lost:
        return 0
    allowed = max(0.01, 0.02 * (max(values) - min(values)))
    return sum(bool(seen) and (v > max(seen) + allowed or v < min(seen) - allowed) for v, seen in lost)


def _sample_times(start: int, end: int, dt: float, states: Sequence[int], state_dt: float) -> list[int]:
    """A grid every ``dt`` from ``start``. Where a joint state is close to a grid point, sample there."""
    step = dt * 1e9
    near = dt >= 0.999 * state_dt
    out = []
    for i in range(int((end - start) / step + 0.1) + 1):
        at = start + round(i * step)
        if near:
            k = bisect_left(states, at)
            close = min(states[max(0, k - 1) : k + 1], key=lambda s: abs(s - at))
            if abs(close - at) <= 0.25 * step:
                at = close
        out.append(at)
    return out


def read_run(
    path: str | Path,
    adapter: str,
    state_topic: str,
    name: str,
    source: str,
    actions: Sequence[str] | None = None,
    info: dict[str, Any] | None = None,
    *,
    more_states: Sequence[str] = (),
    dt: float | None = None,
) -> tuple[Run, list[float], list[str]] | None:
    """Read joint positions and the policy's commands on one time grid.

    Each command is held from the moment it was sent and joint positions are interpolated.
    Without ``dt`` the grid is the usual joint state interval, or the command interval when
    commands come faster. ``more_states`` are further JointState topics to merge by joint name.
    ``actions`` are explicit ``topic`` or ``topic:field`` choices. Without them the command
    topics are detected. Returns None when there are none, so the caller can fall back.
    ``info``, when given, is filled with what was read, for the import report.
    """
    path = Path(path)
    topics, read = _open_topics(path, adapter)
    notes: list[str] = []
    state_topics = list(dict.fromkeys([state_topic, *more_states]))
    for topic in state_topics:
        if topics.get(topic, ("", 0))[0] == JOINT_STATE:
            continue
        if more_states:
            raise ValueError(f"--state needs JointState topics, but {topic!r} is not one")
        if actions:
            raise ValueError(f"--action needs a JointState topic to pair with, but {topic!r} is not one")
        if not any(kind == JOINT_STATE and n for kind, n in topics.values()):
            found = ", ".join(f"{t} ({k.rsplit('/', 1)[-1]})" for t, (k, n) in sorted(topics.items()) if n)
            raise ValueError(f"{path.name} has no joint states to compare. It holds {found or 'no messages'}")
        return None
    sources, joints = _read_states(read, path, state_topics)
    if actions:
        specs = [parse_field_spec(a) for a in actions]
        missing = [s.topic for s in specs if not topics.get(s.topic, ("", 0))[1]]
        if missing:
            options = ", ".join(t for t, (_k, n) in sorted(topics.items()) if n)
            raise ValueError(f"No messages on {', '.join(missing)}. Topics in {path.name}: {options}")
    else:
        specs, skipped = find_command_specs(topics, read, state_topics, joints)
        if not specs:
            return None
        used = {*state_topics, *skipped, *(s.topic for s in specs)}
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

    series: dict[str, tuple[list[int], list[float]]] = {}
    for (_topic, names), (stamps, values) in sources.items():
        for joint in names:
            series[joint] = (stamps, [v[joint] for v in values])
    state_stamps = sorted({s for stamps, _values in sources.values() for s in stamps})
    state_dt = min((d for d in (_median_step(s) for s, _v in sources.values()) if d), default=0.0) or 0.02

    def measured(key: str, stamp: int) -> float | None:
        return _interpolate(*series[key], stamp) if key in series else None

    raw: dict[str, list[tuple[int, Any]]] = {t: [] for t in by_topic}
    for stamp, topic, msg in read(list(by_topic)):
        raw[topic].append((stamp, msg))
    segments: dict[str, list[_Segment]] = {}
    owner: dict[str, str] = {}
    sent: dict[str, list[int]] = {}
    stats: dict[str, dict[str, int]] = {}
    for topic, messages in raw.items():
        made, stats[topic] = _segments(messages, kinds[topic], by_topic[topic], measured)
        for key, found in made.items():
            if key in owner:
                raise ValueError(f"{owner[key]} and {topic} both command {key!r}. Choose one with --action TOPIC")
            owner[key] = topic
            segments[key] = found
        sent[topic] = [stamp for stamp, msg in messages if not _empty(msg, kinds[topic])]

    # The recording starts with the arm: the topics that command the most signals. A narrower
    # one, such as a gripper, may speak later. Joints hold their measured position until they
    # are commanded. Other signals have no measurement, so the arm's are waited for.
    width = {t: sum(1 for k in owner if owner[k] == t) for t in by_topic}
    arm = [t for t in by_topic if 2 * width[t] >= max(width.values())]
    began = {k: made[0].arrive for k, made in segments.items()}
    first_command = min(began[k] for k, t in owner.items() if t in arm)
    waits = [k for k, t in owner.items() if t in arm and k not in series]
    ready = max([first_command, *(began[k] for k in waits)])
    last = state_stamps[-1]
    last_command = max(sent[t][-1] for t in arm)
    if last_command - last > max(1e8, 3e9 * state_dt):
        last = last_command  # the joint states stopped while the policy carried on

    # Sample often enough for the commands, without letting a long log grow out of hand.
    command_steps = [d for d in (_median_step(s) for s in sent.values() if len(s) > 2) if d]
    finest = min(command_steps, default=state_dt)
    wanted = state_dt
    if finest < 0.9 * state_dt:
        longest = max(0.0, (last - ready) * 1e-9)
        wanted = min(state_dt, max(finest, _FINEST_DT, longest / _MOST_SAMPLES))
    wanted = round(wanted, 6)
    chosen = dt if dt is not None else wanted
    if not 1e-5 <= chosen <= 60:
        chosen = 0.02
    if chosen < 0.999 * state_dt:
        # Commands set the interval, so the grid follows them: just after the first one.
        started = max(ready + round(min(chosen / 10, 0.001) * 1e9), state_stamps[0])
        slack = 0
    else:
        # Start at a joint state. One logged a moment before the first command is from the same tick.
        slack = round(0.25 * state_dt * 1e9)
        k = bisect_left(state_stamps, ready - slack)
        at_state = k < len(state_stamps) and state_stamps[k] - ready <= 1.5e9 * state_dt
        started = state_stamps[k] if at_state else max(ready, state_stamps[0])
    samples = _sample_times(started, last, chosen, state_stamps, state_dt) if last > started else []
    if len(samples) < 2:
        raise ValueError(f"The chosen command topics have no overlap with {', '.join(state_topics)!r} in {path}")

    run = Run(name, source)
    cursor = dict.fromkeys(segments, -1)
    state_keys = sorted(series)
    for at in samples:
        state = {key: _interpolate(*series[key], at) for key in state_keys}
        action = {}
        for key, made in segments.items():
            i = cursor[key]
            while i + 1 < len(made) and made[i + 1].arrive <= at:
                i += 1
            cursor[key] = i
            if i < 0 and at == started and made[0].arrive - at <= slack:
                action[key] = made[0].at(made[0].arrive)
            elif i >= 0:
                action[key] = made[i].at(at)
            else:
                action[key] = state[key] if key in state else made[0].point(0)
        run.log(state, action)

    if started - state_stamps[0] > 5e7:
        note = f"starts {(started - state_stamps[0]) * 1e-9:.1f} s in, at the first command"
        if waits and ready - first_command > 5e7:
            note += f" from {owner[max(waits, key=began.get)]}"
        notes.append(note)
    late: dict[str, tuple[int, float]] = {}
    borrowed: dict[str, float] = {}
    ended: dict[str, str] = {}
    for topic in by_topic:
        keys = [k for k in owner if owner[k] == topic]
        after = {k: began[k] for k in keys if began[k] - started > 5e7}
        if after:
            at = (min(after.values()) - started) * 1e-9
            if any(k not in series for k in after):
                borrowed[topic] = at
                notes.append(
                    f"{topic} sends its first command at {at:.1f} s; until then that first value is used, "
                    "as there is no measurement to hold"
                )
            elif len(after) < len(keys):
                listed = ", ".join(after) if len(after) < 5 else f"{len(after)} of its joints"
                notes.append(f"{topic} first commands {listed} at {at:.1f} s; until then the measured position is used")
            else:
                notes.append(f"{topic} sends its first command at {at:.1f} s; until then its joints use the measured position")
            joined = [t for k, t in after.items() if k in series]
            if joined:
                late[topic] = (len(joined), (max(joined) - started) * 1e-9)
        stamps = sent[topic]
        covered = max(segments[k][-1].end for k in keys)
        if len(stamps) > 1 and last - covered > max(1e9, 20 * (stamps[-1] - stamps[0]) / (len(stamps) - 1)):
            ended[topic] = f"{(covered - started) * 1e-9:.1f} s"
    if len(ended) == len(by_topic) > 1 and len(set(ended.values())) == 1:
        notes.append(f"the last commands come at {ended[topic]} and are held to the end")
    else:
        notes += [f"{t} sends its last command at {at}, which is held to the end" for t, at in ended.items()]
    pauses = []
    for stamps, _values in sources.values():
        usual = _median_step(stamps)
        steps = [(b - a) * 1e-9 for a, b in zip(stamps, stamps[1:]) if b > started and a < last]
        pauses.append([g for g in steps if g > max(1.0, 20 * usual)])
    gaps = max(pauses, key=lambda g: max(g, default=0))
    if gaps:
        count = "a pause" if len(gaps) == 1 else f"{len(gaps)} pauses"
        notes.append(f"has {count} of up to {max(gaps):.1f} s, so it may hold several episodes; the pauses are filled in")
    if len(sources) > 1:
        who = f"{len(sources)} publishers on " if len(sources) > len(state_topics) else ""
        notes.append(f"merged joint states by name from {who}{', '.join(state_topics)}")
    followed = [t for t in by_topic if stats[t]["multi"] > stats[t]["untimed"]]
    if followed:
        notes.append(f"follows the trajectories on {', '.join(followed)} in time_from_start")
    if abs(chosen - state_dt) > 0.1 * state_dt:
        why = "because commands come faster than joint states" if dt is None else "as asked"
        notes.append(f"sampled every {chosen:g} s {why}")
    signals = len(run.schema[1])
    notes.insert(0, "commands from " + ", ".join(by_topic) + f" ({signals} signal{'s' if signals != 1 else ''})")

    if info is not None:
        points, lost, covered = {}, {}, {}
        for topic in by_topic:
            mine = {k: segments[k] for k in owner if owner[k] == topic}
            total, cut, cut_messages = _never_reached(mine, last)
            points[topic] = {**stats[topic], "points": total, "unreached": cut, "cut_messages": cut_messages}
            lost[topic] = max(_lost_commands(made, samples) for made in mine.values())
            covered[topic] = [(s.arrive, s.end) for s in max(mine.values(), key=len)]
        info.update(
            specs=specs,
            joints=joints,
            sent=sent,
            points=points,
            lost=lost,
            covered=covered,
            late=late,
            borrowed=borrowed,
            state_topics=state_topics,
            # The stamps that bear on the recording, with one on each side of it.
            state_series=[
                (topic, [(s - state_stamps[0]) * 1e-9 for s in
                         stamps[max(0, bisect_right(stamps, started) - 1) : bisect_left(stamps, last) + 1]])
                for (topic, _names), (stamps, _values) in sources.items()
            ],
            # Publishers that are silent at an end of the recording, where their joints are held.
            state_held=[
                (topic, len(names), max(0, stamps[0] - started) * 1e-9, max(0, last - stamps[-1]) * 1e-9)
                for (topic, names), (stamps, _values) in sources.items()
                if max(stamps[0] - started, last - stamps[-1]) > max(5e8, 5e9 * _median_step(stamps))
            ],
            state_messages=sum(len(stamps) for stamps, _values in sources.values()),
            first_state=state_stamps[0],
            last_state=last,
            state_dt=state_dt,
            wanted_dt=wanted,
            start_offset_s=(started - state_stamps[0]) * 1e-9,
        )
    run.has_rewards = False
    return run, [round(i * chosen, 9) for i in range(len(samples))], notes


def fallback_note(run: Run, topic: str) -> str:
    """Say plainly when the actions are measurements, not commands."""
    names = run.schema[1] if run.schema else []
    kind = "motor effort" if any(n.endswith(" effort") for n in names) else "joint velocity"
    return f"no command topic found for the joints in {topic}, so the actions are measured {kind} (use --action TOPIC to choose one)"
