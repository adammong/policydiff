"""Say what `policydiff import` did to the logs, and warn where the pair may be wrong.

Nothing here changes a recording. The importer hands over what it read and what it is
about to write, and this module looks at the source files again to list what was left out.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, TextIO

from . import ros_commands as ros

CODES = {
    "several_command_sources": "more than one topic or column could be the commands",
    "several_state_sources": "more than one topic could be the measured joints",
    "episode_not_chosen": "only the first of several episodes was imported",
    "measured_actions": "no command topic, so the actions are measurements",
    "trajectory_points_ignored": "some trajectory points cannot show up in the comparison",
    "command_samples_dropped": "some commands fall between two samples",
    "unnamed_command_array": "a command array is matched to joints by position",
    "columns_look_swapped": "unnamed signals look like they are in a different order",
    "gaps_filled": "a stretch with no data was filled",
    "duration_mismatch": "the two runs differ a lot in length",
    "start_mismatch": "the two runs do not start alike",
    "unit_mismatch": "the two runs differ by about 57.3, as degrees and radians do",
    "implausible_dt": "the sampling interval is not believable",
    "truncated_file": "a file seems to end early",
    "report_incomplete": "a file could not be checked",
}

_ARRAY_NAME = re.compile(r"\[\d+\]$")
_UNNAMED = re.compile(r"\[\d+\]$|^(Action|State|action|state|qpos|qvel|effort|actions)[ _]\d+$|_(pos|vel)[ _]\d+$|^\d+$")
_COMMAND_PREFIX = re.compile(r"^(action|act|command|cmd|ctrl|torque|tau|u)[._]", re.I)
_POINT = re.compile(r"points\[\d+\]")
_MCAP_MAGIC = b"\x89MCAP0\r\n"


def parse_allowed(values: list[str] | None) -> set[str]:
    codes = {code.strip() for value in values or () for code in value.split(",") if code.strip()}
    unknown = sorted(codes - set(CODES))
    if unknown:
        raise ValueError(
            f"Unknown warning code(s) {', '.join(unknown)}. Codes: {', '.join(CODES)}"
        )
    return codes


@dataclass
class Warn:
    code: str
    message: str
    next: str
    side: str = ""
    episode: str = ""
    count: int = 1

    def to_dict(self, allowed: set[str]) -> dict[str, Any]:
        return {
            "code": self.code,
            "side": self.side or None,
            "message": self.message,
            "next": self.next,
            "episode": self.episode or None,
            "episodes_affected": self.count,
            "accepted": self.code in allowed,
        }


@dataclass
class Record:
    """What the importer learned while reading one input."""

    path: Path
    adapter: str
    topic: str | None = None
    picked_by_user: bool = False  # --episode reached this input
    field_names: dict[str, list[str]] = field(default_factory=dict)
    other_episodes: int = 0
    took_dt: bool = False  # --dt supplied an interval the file doesn't store
    ros: dict[str, Any] = field(default_factory=dict)
    loaded: dict[str, Any] | None = None

    def first_of(self, count: int) -> None:
        self.other_episodes = count - 1


def _times(ep: dict[str, Any], run: dict[str, Any]) -> list[float]:
    stamps = run.get("timestamps") or ep.get("timestamps")
    if stamps:
        return [float(t) for t in stamps]
    return [i * float(ep["dt"]) for i in range(len(run["frames"]))]


def _columns(ep: dict[str, Any], run: dict[str, Any]) -> list[dict[str, list[float]]]:
    """State and action values of one run, by signal name."""
    if "signals" not in ep:
        return [{}, {}]
    out, start = [], 1
    for names in ep["signals"]:
        out.append({n: [row[start + i] for row in run["frames"]] for i, n in enumerate(names)})
        start += len(names)
    return out


def _spread(values: list[float]) -> float:
    return max(values) - min(values)


def _rate(dt: float) -> str:
    return f"{1 / dt:.4g} Hz" if dt > 0 else "unknown rate"


def _steps(times: list[float]) -> list[float]:
    return [b - a for a, b in zip(times, times[1:])]


def _listed(items, limit: int = 6) -> str:
    items = list(items)
    return ", ".join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


class ImportReport:
    def __init__(
        self,
        *,
        mapping: Any = None,
        actions: list[str] | None = None,
        output: Path | None = None,
        strict: bool = False,
        allow: list[str] | None = None,
        report_path: Path | None = None,
        details: bool = False,
    ) -> None:
        self.mapping = getattr(mapping, "field_mapping", None)
        self.actions = list(actions or ())
        self.output = output
        self.strict = strict
        self.allowed = parse_allowed(allow)
        self.path = report_path
        self.details = details
        self.warnings: dict[tuple[str, str, str], Warn] = {}
        self.episodes: list[dict[str, Any]] = []
        self._files: dict[tuple[str, str], Any] = {}
        self._episode = ""
        if report_path is not None and output is not None and report_path.resolve() == output.resolve():
            raise ValueError("--report must be a different file from --output")

    def warn(self, code: str, message: str, next_step: str, side: str = "", key: str = "") -> None:
        found = self.warnings.get((code, side, key))
        if found is None:
            self.warnings[code, side, key] = Warn(code, message, next_step, side, self._episode)
        elif found.episode != self._episode:
            found.count += 1

    # --- collecting ---------------------------------------------------------

    def add(
        self,
        records: list[Record],
        before: list[tuple[dict, dict]],
        after: list[tuple[dict, dict]],
        *,
        applied: list[str] | None = None,
    ) -> None:
        """Take one episode: each side as it was read, and as it will be written."""
        try:
            self._add(records, before, after, applied)
        except Exception as exc:  # reporting must never stop an import
            self.warn(
                "report_incomplete",
                f"an episode could not be checked ({type(exc).__name__}: {exc})",
                "check the files by hand, then accept with --allow-warning report_incomplete",
            )

    def _add(self, records, before, after, applied) -> None:
        ep = after[0][0]
        self._episode = f"seed {ep.get('seed')}"
        sides = []
        for i, (loaded, final) in enumerate(zip(before, after)):
            record = records[min(i, len(records) - 1)]
            label = "AB"[i] if len(after) == 2 else ""
            try:
                sides.append(self._side(label, record, loaded, final))
            except Exception as exc:  # reporting must never stop an import
                self.warn(
                    "report_incomplete",
                    f"{record.path.name} could not be checked ({type(exc).__name__}: {exc})",
                    "check the file by hand, then accept with --allow-warning report_incomplete",
                    label,
                )
                sides.append({"label": label, "file": str(record.path), "adapter": record.adapter})
        entry = {"seed": ep.get("seed"), "task": ep.get("task"), "sides": sides, "applied": list(applied or ())}
        if len(after) == 2:
            entry["comparison"] = self._compare(records, after, sides)
        self.episodes.append(entry)

    def _side(self, label: str, record: Record, loaded, final) -> dict[str, Any]:
        raw_ep, raw_run = loaded
        ep, run = final
        raw_times = _times(raw_ep, raw_run)
        times = _times(ep, run)
        # A bag with commands arrives here already sampled, so its own joint states are what was read.
        series = record.ros.get("state_series") or [(None, raw_times)]
        read_count = record.ros.get("state_messages") or len(raw_run["frames"])
        raw_times = max(series, key=lambda s: len(s[1]))[1]
        if len(raw_times) < 2:
            raw_times = times
        steps = [s for s in _steps(raw_times) if s > 0]
        step = median(steps) if steps else float(raw_ep["dt"])
        duration = times[-1] - times[0] if times else 0.0
        state, action = _columns(ep, run)
        info: dict[str, Any] = {
            "label": label,
            "file": str(record.path),
            "adapter": record.adapter,
            "run": run.get("name"),
            "state": {"source": None, "signals": list(state)},
            "action": {"source": None, "signals": list(action)},
            "ignored": [],
            "samples": {
                "read": read_count,
                "written": len(run["frames"]),
                "read_rate_hz": round(1 / step, 4) if step > 0 else None,
                "written_dt_s": ep["dt"],
                "duration_s": round(duration, 6),
                "resampled": not math.isclose(step, float(ep["dt"]), rel_tol=1e-3)
                or read_count != len(run["frames"]),
                "added": max(0, len(run["frames"]) - read_count),
                "dropped": max(0, read_count - len(run["frames"])),
            },
            "start_offset_s": None,
            "gaps": [],
            "ranges": {
                group: {n: [min(v), max(v)] for n, v in values.items() if v}
                for group, values in (("state", state), ("action", action))
            },
            "unavailable": [],
        }
        renames = self.mapping.renames if self.mapping is not None else {}
        info["renames"] = {old: new for old, new in renames.items() if new in state or new in action}
        info["renames"].update(
            {
                old: new
                for before, after in zip(raw_ep.get("signals", ()), ep.get("signals", ()))
                if set(before) != set(after) and len(before) == len(after)
                for old, new in zip(before, after)
                if old != new
            }
        )
        info["reordered"] = any(
            set(a) == set(b) and a != b for a, b in zip(raw_ep.get("signals", ()), ep.get("signals", ()))
        )

        if not 2e-4 <= step <= 1.0:
            self.warn(
                "implausible_dt",
                f"samples are {step:.6g} s apart ({_rate(step)}) over {raw_times[-1] - raw_times[0]:.6g} s",
                "check the unit of the time column; convert milliseconds to seconds, "
                "or use `policydiff tabular --time-unit ms`",
                label,
            )
        for topic, stamps in series:
            own = [s for s in _steps(stamps) if s > 0]
            if len(stamps) < 2:
                continue
            self._gaps(label, info, stamps, median(own) if own else step, float(ep["dt"]), topic)
        for i, (topic, joints, lead, tail) in enumerate(record.ros.get("state_held") or ()):
            quiet = [f"starts {lead:.2f} s after the recording does"] if lead > 0 else []
            quiet += [f"stops {tail:.2f} s before it ends"] if tail > 0 else []
            self.warn(
                "gaps_filled",
                f"the positions of {joints} joint(s) on {topic} {' and '.join(quiet)}; the nearest reading is held",
                "record that stretch again",
                label,
                f"state held {i}",
            )

        inspect = {
            "ros2_mcap": self._ros,
            "rosbag": self._ros,
            "tabular": self._tabular,
            "hdf5": self._hdf5,
            "lerobot": self._lerobot,
        }.get(record.adapter)
        if inspect is None:
            info["unavailable"].append("source topics and columns (a native file has only signals)")
        else:
            inspect(label, record, info, float(ep["dt"]))
        if not raw_run.get("timestamps") and not raw_ep.get("timestamps"):
            info["unavailable"].append("gap detection (no per-sample timestamps; samples are evenly spaced by dt)")
        if record.other_episodes:
            self.warn(
                "episode_not_chosen",
                f"{record.path.name} holds {record.other_episodes + 1} episodes and only the first was read",
                "pass --episode N",
                label,
            )
        return info

    def _gaps(
        self, label: str, info: dict, times: list[float], step: float, out_dt: float, topic: str | None = None
    ) -> None:
        limit = max(5 * step, 0.2)
        gaps = [(a - times[0], b - a) for a, b in zip(times, times[1:]) if b - a > limit]
        if not gaps:
            return
        how = "state interpolated, last command held"
        info["gaps"] += [
            {"at_s": round(at, 4), "length_s": round(length, 4), "filled": how,
             "frames_filled": max(0, round(length / out_dt) - 1) if out_dt > 0 else 0}
            for at, length in gaps
        ]
        worst = max(gaps, key=lambda g: g[1])
        on = f" on {topic}" if topic else ""
        self.warn(
            "gaps_filled",
            f"{len(gaps)} gap(s) with no samples{on}, the longest {worst[1]:.2f} s at {worst[0]:.2f} s "
            f"(usual spacing {step:.4g} s); {how}",
            "record that stretch again, or import each part as its own episode",
            label,
            f"state {topic}",
        )

    # --- per format ---------------------------------------------------------

    def _cached(self, record: Record, build):
        key = (str(record.path), record.topic or "")
        if key not in self._files:
            self._files[key] = build()
        return self._files[key]

    def _truncated(self, label: str, path: Path, what: str) -> None:
        self.warn(
            "truncated_file",
            f"{path.name} {what}",
            "copy or record the file again",
            label,
        )

    def _ros(self, label: str, record: Record, info: dict, out_dt: float) -> None:
        if record.path.is_file() and record.adapter == "ros2_mcap":
            with record.path.open("rb") as fh:
                fh.seek(max(0, record.path.stat().st_size - len(_MCAP_MAGIC)))
                if fh.read() != _MCAP_MAGIC:
                    self._truncated(label, record.path, "has no end marker, so its last messages may be missing")

        def build():
            topics, read = ros._open_topics(record.path, record.adapter)
            firsts = {
                t: ros._first(read, t, kind)
                for t, (kind, n) in topics.items()
                if n and (kind in (ros.TRAJECTORY, ros.JOINT_STATE) or kind in ros.ARRAYS)
            }
            return topics, firsts

        topics, firsts = self._cached(record, build)
        seen = record.ros
        state_topic = record.topic
        specs = seen.get("specs") or []
        used = [s.topic for s in specs]
        read_states = seen.get("state_topics") or [state_topic]
        info["state"]["source"] = [f"{t}:position" for t in read_states] if len(read_states) > 1 else (
            f"{state_topic}:position" if specs else state_topic
        )
        if specs:
            info["action"]["source"] = [f"{s.topic}:{s.field or 'data'}" for s in specs]
            info["joints"] = seen.get("joints")
            info["start_offset_s"] = seen.get("start_offset_s")
            info["samples"]["state_messages"] = seen.get("state_messages")
        else:
            fields = sorted({n.rsplit(" ", 1)[1] for n in info["action"]["signals"] if n.endswith((" effort", " velocity"))})
            info["action"]["source"] = [f"{state_topic}:{'/'.join(fields) or 'mapped fields'}"]
        joints = set(seen.get("joints") or ())
        width = len(joints) or (len(info["state"]["signals"]))

        commands, states = [], []
        for topic, (kind, count) in sorted(topics.items()):
            if topic in (seen.get("state_topics") or [state_topic]) or topic in used:
                continue
            msg = firsts.get(topic)
            wordy = bool(ros.COMMAND_WORDS.search(topic))
            role = None
            if msg is not None:
                if kind == ros.TRAJECTORY:
                    role = "command"
                elif kind == ros.JOINT_STATE:
                    role = "command" if wordy else "state"
                elif wordy or len(msg.data) == width:
                    role = "command"
            # Having picked the joints, commands for other joints (a second arm) are no longer a choice.
            if role == "command" and record.picked_by_user and kind not in ros.ARRAYS:
                named = msg.joint_names if kind == ros.TRAJECTORY else msg.name
                if joints and not joints & {str(n) for n in named}:
                    role = "other"
            if role is None and count and wordy:
                role = "other"
            if role is None and not (count and re.search(r"state|joint|odom|pose|wrench|^/tf", topic, re.I)):
                continue
            info["ignored"].append({"name": topic, "type": kind, "messages": count})
            line = f"{topic} ({kind.rsplit('/', 1)[-1]}, {count} messages)"
            if role == "command":
                commands.append(line)
            elif role == "state":
                states.append(line)

        explicit_measure = self.mapping is not None and self.mapping.action is not None and all(
            re.match(r"(position|velocity|effort)(\.|$)", k) for k in self.mapping.action
        )
        # Topics whose joints aren't read yet can be merged with the ones that are.
        others = [
            line.split(" ", 1)[0] for line in states
            if joints and not joints & {str(n) for n in firsts[line.split(" ", 1)[0]].name}
        ]
        both = " ".join(f"--state {t}" for t in [state_topic, *others])
        if states and not record.picked_by_user:
            merge = f", or {both} to compare all of their joints" if others else ""
            self.warn(
                "several_state_sources",
                f"measured joints came from {state_topic}; ignored {_listed(states)}",
                f"pass --episode {state_topic} to keep that one, or --episode /other_topic for another{merge}",
                label,
            )
        if specs and not self.actions:
            same_joints = [
                s.topic for s in specs
                if topics.get(s.topic, ("",))[0] in ros.ARRAYS and len(firsts[s.topic].data) == width
            ]
            chosen = " ".join(f"--action {t}" for t in used)
            if commands:
                self.warn(
                    "several_command_sources",
                    f"commands came from {_listed(used)}; ignored {_listed(commands)}",
                    f"pass {chosen} to keep this choice, or --action with the topic the policy publishes"
                    + (f"; commands for the joints of {_listed(others)} need {both}" if others else ""),
                    label,
                )
            elif len(same_joints) > 1:
                self.warn(
                    "several_command_sources",
                    f"{len(same_joints)} arrays of {width} values were all read as commands: {_listed(same_joints)}",
                    f"pass {chosen} to keep them all, or only the --action the policy publishes",
                    label,
                )
        if not specs and not self.actions and not explicit_measure and record.loaded is not None:
            also = f"; other topics: {_listed(commands)}" if commands else ""
            self.warn(
                "measured_actions",
                f"no command topic was found, so the actions are {info['action']['source'][0]} "
                f"as measured{also}",
                "pass --action TOPIC with the policy's commands",
                label,
            )

        for spec in specs:
            points = seen.get("points", {}).get(spec.topic) or {}
            if points.get("untimed") and not _POINT.search(spec.field or ""):
                self.warn(
                    "trajectory_points_ignored",
                    f"{points['untimed']} of {points['messages']} trajectories on {spec.topic} hold several "
                    f"points (up to {points['most']}) without increasing time_from_start, so only point 0 "
                    "of each is read",
                    f"pass --action {spec.topic}:points[0].positions if point 0 is the command "
                    "(or another index); the other points are never read",
                    label,
                    spec.topic,
                )
            if points.get("unreached"):
                self.warn(
                    "trajectory_points_ignored",
                    f"{points['unreached']} of {points['points']} points on {spec.topic} are never reached: a newer "
                    f"trajectory replaces them, or the recording ends first ({points['cut_messages']} of "
                    f"{points['messages']} trajectories). A difference in those points does not show up",
                    f"accept this if only what the controller was sent matters, or compare one predicted point "
                    f"with --action {spec.topic}:points[N].positions",
                    label,
                    spec.topic + " unreached",
                )
            prefix = spec.topic.strip("/") + "["
            unnamed = [n for n in info["action"]["signals"] if n.startswith(prefix)]
            if unnamed and topics.get(spec.topic, ("",))[0] in ros.ARRAYS:
                self.warn(
                    "unnamed_command_array",
                    f"{spec.topic} sends {len(unnamed)} numbers without joint names; "
                    "they are matched between runs by position",
                    f"check the controller's joint order, then name them in a --map file, for example "
                    f'renames: {{"{unnamed[0]}": "joint_name"}}',
                    label,
                    spec.topic,
                )
            self._command_timing(label, seen, spec.topic, info, out_dt)

    def _command_timing(self, label: str, seen: dict, topic: str, info: dict, out_dt: float) -> None:
        sent = seen.get("sent", {}).get(topic) or []
        late = seen.get("late", {}).get(topic)
        if late:
            self.warn(
                "gaps_filled",
                f"{topic} first commands {late[0]} joint(s) {late[1]:.2f} s in; "
                "until then the measured position stands in for the command",
                "start recording after the controller is publishing",
                label,
                topic + " late",
            )
        borrowed = seen.get("borrowed", {}).get(topic)
        if borrowed is not None:
            self.warn(
                "gaps_filled",
                f"{topic} sends its first command {borrowed:.2f} s in; that value is also used before then, "
                "so a difference in when it was first sent does not show up",
                "start recording after every controller is publishing",
                label,
                topic + " borrowed",
            )
        lost = seen.get("lost", {}).get(topic) or 0
        steps = _steps([t * 1e-9 for t in sent])
        step = median(steps) if steps else 0.0
        faster = len(sent) >= 20 and step > 0 and out_dt > 1.5 * step
        if faster or lost:
            share = f"so about {1 - step / out_dt:.0%} of commands are never read" if faster else "some are never read"
            if lost:
                share += f"; {lost} of them asked for something the comparison does not show"
            self.warn(
                "command_samples_dropped",
                f"{topic} publishes at {_rate(step)} but is sampled at {_rate(out_dt)}, {share}",
                f"pass a smaller --dt, such as --dt {max(step / 2, 1e-5):.4g}",
                label,
                topic,
            )
        if len(sent) < 20:
            return
        limit = max(10 * step, 0.5)
        origin = seen["first_state"]
        # Stretches that no message covers. A trajectory covers the time up to its last point.
        covered = seen.get("covered", {}).get(topic) or [(s, s) for s in sent]
        starts = [arrive for arrive, _end in covered[1:]] + [seen["last_state"]]
        worst = (0.0, 0.0, "")
        for i, ((_arrive, end), following) in enumerate(zip(covered, starts)):
            quiet = (following - end) * 1e-9
            if quiet > worst[0]:
                what = "no more commands" if i == len(covered) - 1 else "no commands"
                worst = (quiet, (end - origin) * 1e-9, what)
        if worst[0] > limit:
            info["gaps"].append({"topic": topic, "at_s": round(worst[1], 4),
                                 "length_s": round(worst[0], 4), "filled": "last command held"})
            self.warn(
                "gaps_filled",
                f"{topic} has {worst[2]} for {worst[0]:.2f} s after {worst[1]:.2f} s; the last one is held",
                "check that the policy kept publishing, or record the run again",
                label,
                topic,
            )

    def _tabular(self, label: str, record: Record, info: dict, out_dt: float) -> None:
        from .adapters import _infer_tabular_schema, _read_tabular_headers_and_rows
        from .tabular import resolve_columns

        headers, _ = _read_tabular_headers_and_rows(record.path)
        inferred = _infer_tabular_schema(headers)
        used = {}
        for group in ("state", "action"):
            chosen = getattr(self.mapping, group, None) if self.mapping is not None else None
            used[group] = resolve_columns(headers, chosen, label=group) if chosen is not None else inferred[group]
            info[group]["source"] = used[group]
        info["time_column"] = inferred["time"]
        taken = {*used["state"], *used["action"], inferred["time"], inferred["reward"],
                 inferred["episode"], inferred["seed"]}
        ignored = [h for h in headers if h not in taken]
        info["ignored"] = [{"name": h, "type": "column", "messages": None} for h in ignored]
        bases = [_COMMAND_PREFIX.sub("", c) for c in used["action"]]
        twice = sorted({b for b in bases if bases.count(b) > 1})
        wordy = [h for h in ignored if ros.COMMAND_WORDS.search(h)]
        if (self.mapping is None or self.mapping.action is None) and (twice or wordy):
            what = f"ignored {_listed(wordy)}" if wordy else f"{_listed(twice)} is commanded by two columns"
            self.warn(
                "several_command_sources",
                f"actions came from {_listed(used['action'])}; {what}",
                "list the command columns under `action:` in a --map file",
                label,
            )
        if record.path.suffix.lower() in (".csv", ".tsv"):
            self._cut_row(label, record.path)

    def _cut_row(self, label: str, path: Path) -> None:
        with path.open("rb") as fh:
            head = fh.readline()
            fh.seek(max(0, path.stat().st_size - 65536))
            tail = fh.read()
        if not tail or tail.endswith((b"\n", b"\r")):
            return
        delim = b"\t" if path.suffix.lower() == ".tsv" else b","
        rows = tail.splitlines()
        last = rows[-1].split(delim)
        others = [r.split(delim) for r in rows[-21:-1] if r + b"\n" != head]
        others = [r for r in others if len(r) == len(head.split(delim))]
        short = len(last) < len(head.split(delim)) or (
            others and len(last) == len(others[0]) and len(last[-1]) + 2 < median(len(r[-1]) for r in others)
        )
        if short:
            self._truncated(label, path, "ends in the middle of a row")

    def _hdf5(self, label: str, record: Record, info: dict, out_dt: float) -> None:
        from .hdf5 import _import_h5py, _open_hdf5

        h5py, _ = _import_h5py()
        demo = record.field_names.get("demo", [None])[0]
        with _open_hdf5(record.path, h5py) as root:
            group = root["data"][demo] if demo and demo != "/" and "data" in root else root
            obs = "obs" if "obs" in group else "observations"
            action = "actions" if "actions" in group and "action" not in group else "action"
            used_obs = {re.sub(r" \d+$", "", n) for n in info["state"]["signals"]}
            info["state"]["source"] = [f"{obs}/{k}" for k in sorted(group[obs]) if k in used_obs] or obs
            info["action"]["source"] = action
            others: list[tuple[str, tuple]] = []

            def visit(name, item):
                if isinstance(item, h5py.Dataset) and name != action and not (
                    name.startswith(obs + "/") and name.split("/", 1)[1] in used_obs
                ):
                    others.append((name, item.shape))

            group.visititems(visit)
            length = group[action].shape[0]
        info["ignored"] = [{"name": n, "type": f"dataset {shape}", "messages": None} for n, shape in others]
        info["unavailable"].append("joint names (HDF5 stores arrays; signals are numbered)")
        rivals = [n for n, shape in others if "/" not in n and ros.COMMAND_WORDS.search(n)
                  and len(shape) == 2 and shape[0] == length]
        if rivals and (self.mapping is None or self.mapping.action is None):
            self.warn(
                "several_command_sources",
                f"actions came from {action!r}; ignored {_listed(rivals)}",
                f"accept with --allow-warning several_command_sources if {action!r} is the policy's output",
                label,
            )

    def _lerobot(self, label: str, record: Record, info: dict, out_dt: float) -> None:
        from .adapters import _lerobot_layout

        info["state"]["source"] = "observation.state"
        info["action"]["source"] = "action"
        if not record.path.is_dir():
            info["unavailable"].append("other features (a single shard has no info.json)")
            return
        dataset = _lerobot_layout(record.path)
        features = (dataset["info"] or {}).get("features") or {}
        others = [
            k for k, v in features.items()
            if k not in ("observation.state", "action") and k.startswith(("action", "observation"))
        ]
        info["ignored"] = [
            {"name": k, "type": str(features[k].get("dtype", "feature")), "messages": None} for k in others
        ]
        rivals = [k for k in others if k.startswith("action")]
        if rivals and (self.mapping is None or self.mapping.action is None):
            self.warn(
                "several_command_sources",
                f"actions came from 'action'; ignored {_listed(rivals)}",
                "list the command fields under `action:` in a --map file",
                label,
            )
        expected = self._lerobot_length(record)
        if expected and info["samples"]["read"] < expected:
            self._truncated(
                label, record.path,
                f"has {info['samples']['read']} rows for this episode but its metadata says {expected}",
            )

    def _lerobot_length(self, record: Record) -> int | None:
        from .adapters import _lerobot_layout, _load_episode_index

        index = self._files.get(("lengths", str(record.path)))
        if index is None:
            index = self._files["lengths", str(record.path)] = (
                _load_episode_index(_lerobot_layout(record.path)) or {}
            )
        episode = record.field_names.get("episode_index", [None])[0]
        entry = index.get(episode) or {}
        return entry.get("length")

    # --- comparing the two runs ----------------------------------------------

    def _compare(self, records: list[Record], after, sides) -> dict[str, Any]:
        (ep_a, run_a), (ep_b, run_b) = after
        times = [_times(ep_a, run_a), _times(ep_b, run_b)]
        lengths = [t[-1] - t[0] if t else 0.0 for t in times]
        diff = abs(lengths[0] - lengths[1])
        columns = [_columns(ep_a, run_a), _columns(ep_b, run_b)]
        if not self._units(columns):  # degrees against radians would also look like a different pose
            self._start(columns, [float(ep_a["dt"]), float(ep_b["dt"])])
        self._swapped(columns, sides)
        offsets = [s.get("start_offset_s") for s in sides]
        joints = [s.get("joints") for s in sides]
        return {
            "duration_s": [round(x, 6) for x in lengths],
            "duration_difference_s": round(diff, 6),
            "start_offset_s": offsets,
            "joint_order_differs_in_files": bool(all(joints) and joints[0] != joints[1]),
        }

    def _start(self, columns, dts) -> None:
        a, b = columns[0][0], columns[1][0]
        shared = [n for n in a if n in b and a[n] and b[n]]
        if not shared:
            return
        spread = {n: max(_spread(a[n]), _spread(b[n])) for n in shared}
        largest = max(spread.values())
        moving = [n for n in shared if spread[n] > max(0.1 * largest, 1e-6)]
        if not moving:
            return
        onsets = []
        for side, dt in zip((a, b), dts):
            first = min(
                (next((i for i, v in enumerate(side[n]) if abs(v - side[n][0]) > 0.05 * spread[n]),
                      len(side[n])) for n in moving),
            )
            onsets.append(first * dt)
        worst = max(moving, key=lambda n: abs(a[n][0] - b[n][0]) / spread[n])
        posed = abs(a[worst][0] - b[worst][0]) > 0.25 * spread[worst]
        late = abs(onsets[0] - onsets[1]) > 1.0
        if not (posed or late):
            return
        seen = []
        if posed:
            seen.append(f"{worst} starts at {a[worst][0]:.4g} in A and {b[worst][0]:.4g} in B")
        if late:
            seen.append(f"motion begins at {onsets[0]:.2f} s in A and {onsets[1]:.2f} s in B")
        self.warn(
            "start_mismatch",
            "; ".join(seen),
            "start both runs from the same pose at the same moment, or trim the lead-in with "
            "`lag_trim: {side: a, samples: N}` in a --map file",
        )

    def _units(self, columns) -> bool:
        found = False
        for group, name in enumerate(("state", "action")):
            a, b = columns[0][group], columns[1][group]
            ratios, comparable = [], 0
            for n in a:
                if n not in b or not a[n] or not b[n]:
                    continue
                spreads = (_spread(a[n]), _spread(b[n]))
                peaks = (max(map(abs, a[n])), max(map(abs, b[n])))
                if min(spreads) <= 1e-9 or min(peaks) <= 1e-9:
                    continue
                comparable += 1
                big = 1 if spreads[1] > spreads[0] else 0
                by_spread = spreads[big] / spreads[1 - big]
                if 45 <= by_spread <= 70 and 45 <= peaks[big] / peaks[1 - big] <= 70:
                    ratios.append((by_spread, "AB"[big]))
            if ratios and 2 * len(ratios) >= comparable:
                found = True
                ratio, big_side = median(r for r, _ in ratios), ratios[0][1]
                self.warn(
                    "unit_mismatch",
                    f"{len(ratios)} of {comparable} {name} signals are about {ratio:.1f} times larger in "
                    f"{big_side}, as degrees are against radians",
                    f"convert {big_side} in the file itself, or label its columns with (deg) and set "
                    "`units:` in a --map file",
                    key=name,
                )
        return found

    def _swapped(self, columns, sides) -> None:
        arrays = any(
            str(src).endswith(":data")
            for s in sides
            for src in (s.get("action", {}).get("source") or [])
        )
        for group, name in enumerate(("state", "action")):
            a, b = columns[0][group], columns[1][group]
            names = [
                n for n in a
                if n in b and a[n] and b[n]
                and (_UNNAMED.search(n) or (name == "action" and (arrays or _ARRAY_NAME.search(n))))
            ]
            if len(names) < 2:
                continue
            mean = [{n: sum(s[n]) / len(s[n]) for n in names} for s in (a, b)]
            scale = max(max(_spread(a[n]), _spread(b[n])) for n in names)
            moved = {}
            for n in names:
                own = abs(mean[1][n] - mean[0][n])
                if own <= 0.3 * scale or own <= 1e-6:
                    continue
                other = min((m for m in names if m != n), key=lambda m: abs(mean[1][n] - mean[0][m]))
                if abs(mean[1][n] - mean[0][other]) < 0.1 * own:
                    moved[n] = other
            if len(moved) >= 2:
                shown = _listed((f"B's {n} looks like A's {m}" for n, m in moved.items()), 3)
                self.warn(
                    "columns_look_swapped",
                    f"{name} signals seem to be in a different order: {shown}",
                    "check the joint order of both logs and put them in the same order before importing",
                    key=name,
                )

    def check_lengths(self, episodes: list[dict[str, Any]]) -> None:
        """Compare the two runs' lengths, after any --outcomes labels are on them."""
        for ep in episodes:
            if len(ep["runs"]) != 2:
                continue
            self._episode = f"seed {ep.get('seed')}"
            lengths = []
            for run in ep["runs"]:
                times = _times(ep, run)
                lengths.append(times[-1] - times[0] if times else 0.0)
            shorter = ep["runs"][lengths[1] < lengths[0]]
            # A run that succeeded, or that the task or simulator ended, is meant to be shorter.
            outcome = str(shorter.get("outcome", ""))
            ended = outcome.startswith("Success") or outcome == "Terminated"
            if abs(lengths[0] - lengths[1]) > max(0.5, 0.2 * max(lengths)) and not ended:
                self.warn(
                    "duration_mismatch",
                    f"A is {lengths[0]:.2f} s and B is {lengths[1]:.2f} s",
                    "check that neither recording was cut short and that both cover the same attempt",
                )

    # --- output ---------------------------------------------------------------

    def blocking(self) -> list[str]:
        if not self.strict:
            return []
        return list(dict.fromkeys(w.code for w in self.warnings.values() if w.code not in self.allowed))

    def to_dict(self, written: bool) -> dict[str, Any]:
        return {
            "format": "policydiff-import-report",
            "version": 1,
            "output": str(self.output) if self.output is not None else None,
            "written": written,
            "strict": self.strict,
            "warnings": [w.to_dict(self.allowed) for w in self.warnings.values()],
            "episodes": self.episodes,
        }

    def finish(self, out: TextIO, err: TextIO, *, failed: bool = False) -> bool:
        """Print the warnings and summary, save the JSON report, and say whether to write."""
        for w in self.warnings.values():
            where = f" {w.side}" if w.side else ""
            many = f" (and {w.count - 1} more episode(s))" if w.count > 1 else ""
            at = f" {w.episode}" if len(self.episodes) > 1 else ""
            accepted = " (accepted)" if w.code in self.allowed else ""
            print(f"WARNING [{w.code}]{where}{at}: {w.message}{many}{accepted}\n  next: {w.next}", file=err)
        if self.details:
            self._print_details(out)
        elif self.episodes:
            self._print_summary(out)
        blocking = self.blocking()
        written = not failed and not blocking
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.to_dict(written), indent=2, default=str) + "\n", encoding="utf8"
            )
            print(f"Wrote import report to {self.path}", file=out)
        if blocking:
            print(
                f"--strict: nothing was written because of {', '.join(blocking)}. "
                "Fix each as shown above, or accept it with --allow-warning CODE.",
                file=err,
            )
        return not blocking

    def _print_summary(self, out: TextIO) -> None:
        sides = self.episodes[0]["sides"]
        parts = []
        for s in sides:
            if "samples" in s:
                shape = s["samples"]
                parts.append(
                    f"{s['label'] + ' ' if s['label'] else ''}{shape['duration_s']:.2f} s at "
                    f"{_rate(shape['written_dt_s'])}"
                )
        count = len(self.warnings)
        first = "first episode: " if len(self.episodes) > 1 else ""
        print(
            f"Import report: {first}{', '.join(parts)}; {count or 'no'} warning{'' if count == 1 else 's'} "
            "(--details shows topics, names and ranges)",
            file=out,
        )

    def _print_details(self, out: TextIO) -> None:
        say = lambda text: print(text, file=out)
        say("Import report")
        for ep in self.episodes:
            say(f"Episode: task {ep['task']!r}, seed {ep['seed']}")
            for s in ep["sides"]:
                say(f"  {s['label'] or 'Run'}: {s['file']} (format {s['adapter']})")
                if "samples" not in s:
                    say("    could not be checked")
                    continue
                for group in ("state", "action"):
                    source = s[group]["source"]
                    source = ", ".join(source) if isinstance(source, list) else source
                    say(f"    {group} from: {source or 'the file itself'}")
                    say(f"    {group} signals: {', '.join(s[group]['signals']) or 'unavailable'}")
                for item in s["ignored"]:
                    count = "" if item["messages"] is None else f", {item['messages']} messages"
                    say(f"    ignored: {item['name']} ({item['type']}{count})")
                if not s["ignored"]:
                    say("    ignored: nothing that looks like a command or state")
                renames = ", ".join(f"{old} -> {new}" for old, new in s["renames"].items())
                say(f"    renames: {renames or 'none'}; reordered: {'yes' if s['reordered'] else 'no'}")
                n = s["samples"]
                offset = "" if s["start_offset_s"] is None else f", starts {s['start_offset_s']:.2f} s into the file"
                say(
                    f"    samples: {n['read']} read at {n['read_rate_hz']} Hz, {n['written']} written at "
                    f"{_rate(n['written_dt_s'])}, {n['duration_s']:.2f} s{offset}"
                )
                say(
                    f"    resampled: {'yes' if n['resampled'] else 'no'} "
                    f"({n['added']} frames added, {n['dropped']} dropped)"
                )
                for gap in s["gaps"]:
                    on = f" on {gap['topic']}" if "topic" in gap else ""
                    say(f"    gap{on}: {gap['length_s']:.2f} s at {gap['at_s']:.2f} s, {gap['filled']}")
                if not s["gaps"]:
                    say("    gaps: none found")
                for group, ranges in s["ranges"].items():
                    for name, (low, high) in ranges.items():
                        say(f"    range {group} {name}: {low:.4g} to {high:.4g}")
                for text in s["unavailable"]:
                    say(f"    unavailable: {text}")
            if "comparison" in ep:
                c = ep["comparison"]
                say(
                    f"  A is {c['duration_s'][0]:.2f} s, B is {c['duration_s'][1]:.2f} s "
                    f"(difference {c['duration_difference_s']:.2f} s)"
                )
                if all(x is not None for x in c["start_offset_s"]):
                    a, b = c["start_offset_s"]
                    say(f"  start offsets in the files: A {a:.2f} s, B {b:.2f} s")
                if c["joint_order_differs_in_files"]:
                    say("  the files list the joints in different orders; they were matched by name")
            for text in ep["applied"]:
                say(f"  applied: {text}")
        say(f"{len(self.warnings)} warning(s)")
