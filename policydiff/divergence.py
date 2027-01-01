"""Which state and action signals of a paired episode diverge, and in what order.

A signal diverges once |B - A| exceeds a fraction of that signal's range for a while.
The range covers both runs over the samples they share. `policydiff diff --divergence`
and `scan` use this; `divergences` in frontend/src/data.ts mirrors it for the viewer.
"""

from __future__ import annotations

import math

FRACTION = 0.1
HOLD_SECONDS = 0.2
# A range this small next to the signal's size (or to 1) is rounding noise, not movement.
NOISE = 1e-6

# Recordings without `signals` are the bundled Hopper layout.
_HOPPER = (
    [("Torso height", 1, "m"), ("Position X", 0, "m")]
    + [(name, col, "rad") for col, name in enumerate(("Pitch", "Hip", "Knee", "Ankle"), 2)]
    + [("Forward speed", 6, "m/s"), ("Vertical speed", 7, "m/s")]
    + [
        (name, col, "rad/s")
        for col, name in enumerate(("Pitch velocity", "Hip velocity", "Knee velocity", "Ankle velocity"), 8)
    ],
    [("Hip action", 12, ""), ("Knee action", 13, ""), ("Ankle action", 14, "")],
)


def _channels(ep):
    """(kind, name, column, unit) for every state signal, then every action signal."""
    if "signals" not in ep:
        return [(kind, *item) for kind, group in zip(("state", "action"), _HOPPER) for item in group]
    states, actions = ep["signals"]
    return [("state", name, 1 + i, "") for i, name in enumerate(states)] + [
        ("action", name, 1 + len(states) + i, "") for i, name in enumerate(actions)
    ]


def divergences(ep, fraction=FRACTION, hold_seconds=HOLD_SECONDS, *, noise=NOISE):
    """Every signal with a sustained gap between A and B, earliest first.

    Each entry has signal, kind ("state" or "action"), step, seconds, gap (the largest
    |B - A| while that first stretch lasts, in the signal's own units), relative (gap
    divided by the signal's range) and unit. Ties keep states first, in signal order.
    """
    if not 0 < fraction <= 1:
        raise ValueError("--fraction must be in (0, 1]")
    if hold_seconds < 0 or not math.isfinite(hold_seconds):
        raise ValueError("--hold must be finite and nonnegative")
    a, b = (run["frames"] for run in ep["runs"])
    length = min(len(a), len(b))
    if length < 2:
        return []
    dt = ep["dt"]
    required = max(1, math.ceil(hold_seconds / dt - 1e-9))
    found = []
    for kind, name, col, unit in _channels(ep):
        xs = [a[k][col] for k in range(length)]
        ys = [b[k][col] for k in range(length)]
        low, high = min(min(xs), min(ys)), max(max(xs), max(ys))
        span = high - low
        if not math.isfinite(span) or span <= noise * max(1.0, abs(low), abs(high)):
            continue
        threshold = fraction * span
        count, gap = 0, 0.0
        for k in range(length):
            diff = abs(ys[k] - xs[k])
            if diff > threshold:
                count += 1
                gap = max(gap, diff)
            elif count >= required:
                break
            else:
                count, gap = 0, 0.0
        if count >= required:
            # The loop ends either inside the stretch or on the first sample after it.
            end = k if diff > threshold else k - 1
            step = end - count + 1
            found.append({
                "signal": name,
                "kind": kind,
                "step": step,
                "seconds": round(step * dt, 6),
                "gap": gap,
                "relative": gap / span,
                "unit": unit,
            })
    found.sort(key=lambda item: item["step"])
    return found
