"""Task milestones: switches of a two-level signal, such as a gripper closing and opening.

Mirrors the viewer's milestone sync (policydiff/app.js) so the CLI and the browser report the
same events and per-segment timings.
"""

from __future__ import annotations

import math
import re

GRIP = re.compile(r"grip|claw|finger", re.I)
HOLD_SECONDS = 0.3
ONSET_FRACTION = 0.2
PARTIAL_FRACTION = 0.25
PARTIAL_SECONDS = 1.0
HOPPER_STATES = (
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
HOPPER_ACTIONS = ("hip", "knee", "ankle")


def _round_half_up(x):
    """Round non-negative numbers half-up, matching Math.floor(x + 0.5) in app.js."""
    return math.floor(x + 0.5)


def _columns(ep):
    if "signals" in ep:
        states, actions = ep["signals"]
        cols = [("state", name, 1 + i) for i, name in enumerate(states)]
        cols += [("action", name, 1 + len(states) + i) for i, name in enumerate(actions)]
        return cols
    cols = [("state", name, 1 + i) for i, name in enumerate(HOPPER_STATES)]
    cols += [("action", name, 12 + i) for i, name in enumerate(HOPPER_ACTIONS)]
    return cols


def _sample(ep, row, group, col):
    value = row[col]
    if "signals" not in ep and group == "state" and col >= 6:
        return min(10, max(-10, value))
    return value


def resolve_signal(ep, signal=None):
    """Return (group, name, column) for a signal name, 'state:NAME' or 'action:NAME'.

    Without a name, picks the first gripper-like signal, preferring state over action.
    Returns None when nothing matches.
    """
    cols = _columns(ep)
    if signal is None:
        return next((c for c in cols if GRIP.search(c[1])), None)
    prefix, sep, rest = signal.partition(":")
    if sep and prefix in ("state", "action"):
        for c in cols:
            if c[0] == prefix and c[1] == rest:
                return c
    for c in cols:
        if c[1] == signal:
            return c
    available = ", ".join(f"{g}:{n}" for g, n, _ in cols)
    raise ValueError(f"Unknown milestone signal {signal!r}. Available: {available}")


def detect(series, dt, name="", hold_seconds=HOLD_SECONDS):
    """Find switches between two levels in each run's values.

    Thresholds use hysteresis around the midpoint of the pooled 5th-95th percentile range, and a
    switch must persist for hold_seconds so brief chatter is ignored. Events are named by
    direction: for gripper-like signals a drop is Close and a rise is Open, assuming lower values
    are more closed; other signals use Fall and Rise.

    A gripper holding a wide object may never reach the midpoint. So gripper-like signals also
    switch when they move PARTIAL_FRACTION of the range away from their most open or closed value
    since the last switch. If the midpoint rule is met within PARTIAL_SECONDS, its time is used.
    """
    pooled = sorted(v for values in series for v in values)
    if not pooled:
        return [[] for _ in series]
    q = lambda p: pooled[_round_half_up(p * (len(pooled) - 1))]
    lo, hi = q(0.05), q(0.95)
    if not hi - lo > 1e-9:
        return [[] for _ in series]
    mid, band = (lo + hi) / 2, 0.1 * (hi - lo)
    hold = max(1, _round_half_up(hold_seconds / dt))
    grip = bool(GRIP.search(name))
    words = {True: "Open" if grip else "Rise", False: "Close" if grip else "Fall"}
    past_mid = lambda v, high: v > mid + band if high else v < mid - band
    out = []
    for values in series:
        if not values:
            out.append([])
            continue
        rows, high, run, first = [], values[0] > mid, 0, values[0] > mid
        clipped = [min(hi, max(lo, v)) for v in values]
        extreme = clipped[0]
        for i in range(1, len(values)):
            if grip:
                v = clipped[i]
                extreme = max(extreme, v) if high else min(extreme, v)
                crossed = abs(v - extreme) > PARTIAL_FRACTION * (hi - lo)
            else:
                crossed = past_mid(values[i], not high)
            run = run + 1 if crossed else 0
            if run >= hold:
                high, run = not high, 0
                rows.append(i - hold + 1)
                held = clipped[i - hold + 1 : i + 1]
                extreme = max(held) if high else min(held)
        if grip:
            limit = _round_half_up(PARTIAL_SECONDS / dt)
            starts, high = rows + [len(values)], first
            for k, start in enumerate(rows):
                high = not high
                for row in range(start, min(starts[k + 1] - 1, start + limit) + 1):
                    held = values[row : row + hold]
                    if len(held) == hold and all(past_mid(v, high) for v in held):
                        rows[k] = row
                        break
        high, counts, events = first, {True: 0, False: 0}, []
        for row in rows:
            high = not high
            counts[high] += 1
            events.append({"label": f"{words[high]} {counts[high]}", "high": high, "row": row, "seconds": round(row * dt, 6)})
        out.append(events)
    return out


def pair(events_a, events_b):
    """Pair events in order by direction, skipping the earlier event on a mismatch.

    A run that starts with the gripper closed opens it first; skipping that unmatched event keeps
    the rest of the sequence paired with a run that started open.
    """
    pairs, i, j = [], 0, 0
    while i < len(events_a) and j < len(events_b):
        if events_a[i]["high"] == events_b[j]["high"]:
            pairs.append((events_a[i], events_b[j]))
            i, j = i + 1, j + 1
        elif events_a[i]["row"] <= events_b[j]["row"]:
            i += 1
        else:
            j += 1
    return pairs


def motion_onsets(ep, fraction=ONSET_FRACTION, hold_seconds=HOLD_SECONDS):
    """First sample where each run leaves its starting pose, as in the viewer's motion start sync."""
    state_cols = [col for group, _, col in _columns(ep) if group == "state"]
    runs = [
        [[_sample(ep, row, "state", col) for col in state_cols] for row in run["frames"]]
        for run in ep["runs"]
    ]
    stats = []
    for j in range(len(state_cols)):
        values = [r[j] for run in runs for r in run]
        if not values:
            continue
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        if sd > 1e-9:
            stats.append((j, mean, sd))
    if not stats:
        return [0 for _ in runs]
    hold = max(1, _round_half_up(hold_seconds / ep["dt"]))
    distances = []
    for run in runs:
        z = [[(r[j] - m) / sd for j, m, sd in stats] for r in run]
        distances.append([math.dist(v, z[0]) for v in z])
    # One threshold for both runs, so runs that start alike get the same onset. It comes
    # from the run that moves least, so that a crash in one cannot hide the other's motion.
    peaks = [max(d) for d in distances if d and max(d) > 0]
    limit = fraction * min(peaks) if peaks else 0
    onsets = []
    for dist in distances:
        streak, found = 0, 0
        for i, d in enumerate(dist):
            streak = streak + 1 if d > limit else 0
            if streak >= hold:
                found = i - hold + 1
                break
        onsets.append(found)
    return onsets


def analyze(ep, signal=None):
    """Milestones and per-segment durations for a paired episode, or None if unavailable."""
    runs = ep.get("runs") or []
    if len(runs) < 2:
        return None
    col = resolve_signal(ep, signal)
    if col is None:
        return None
    group, name, j = col
    dt = ep["dt"]
    events = detect(
        [[_sample(ep, row, group, j) for row in run["frames"]] for run in runs],
        dt,
        name,
    )
    pairs = pair(*events)
    matched = {id(e) for p in pairs for e in p}
    for run_events in events:
        for e in run_events:
            e["matched"] = id(e) in matched
    starts = motion_onsets(ep)
    pre_motion = bool(pairs) and (
        pairs[0][0]["row"] < starts[0] or pairs[0][1]["row"] < starts[1]
    )
    start_bound = ("Start", 0, 0) if pre_motion else ("Motion start", starts[0], starts[1])
    bounds = [start_bound]
    bounds += [(a["label"], a["row"], b["row"]) for a, b in pairs]
    bounds.append(("End", max(0, len(runs[0]["frames"]) - 1), max(0, len(runs[1]["frames"]) - 1)))
    segments = []
    for (l0, a0, b0), (l1, a1, b1) in zip(bounds, bounds[1:]):
        a_s, b_s = (a1 - a0) * dt, (b1 - b0) * dt
        segments.append(
            {"segment": f"{l0} → {l1}", "a_seconds": round(a_s, 6), "b_seconds": round(b_s, 6), "delta_seconds": round(b_s - a_s, 6)}
        )
    return {
        "signal": name,
        "group": group,
        "matched": len(pairs),
        "events": [[{k: e[k] for k in ("label", "seconds", "matched")} for e in run_events] for run_events in events],
        "segments": segments,
    }


def format_lines(result, names):
    """Terminal lines for one episode's milestone analysis."""
    if result is None:
        return ["  milestones: no gripper-like signal; pass --milestone-signal NAME"]
    head = f"  milestones ({result['group']} {result['signal']}) · {result['matched']} matched"
    lines = [head, f"  {'segment':32} {'A (s)':>8} {'B (s)':>8} {'Δ B−A':>8}"]
    for s in result["segments"]:
        lines.append(f"  {s['segment']:32} {s['a_seconds']:8.1f} {s['b_seconds']:8.1f} {s['delta_seconds']:+8.1f}")
    for k, run_events in enumerate(result["events"]):
        extra = [e for e in run_events if not e["matched"]]
        if extra:
            lines.append(f"  only in {names[k]}: " + ", ".join(f"{e['label']} at {e['seconds']:.1f} s" for e in extra))
        if not run_events:
            lines.append(f"  {names[k]} never switches {result['signal']}")
    return lines
