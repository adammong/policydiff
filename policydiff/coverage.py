"""What `check` and `test` can require of a paired recording, beyond its scores.

A gate only judges the episodes it is given, so a run that died after 7 of 10 seeds looks like a
short evaluation. And a candidate that stops early can score well: with cost rewards, fewer
steps means less cost, and signal metrics only compare the steps both runs have.
"""

from __future__ import annotations

import math
import re

from .scan import succeeded

# Half: runs that reach a time limit are as long as each other, and a successful run that
# ended early is left out, so what is left below this stopped well before the baseline did.
SHORT = 0.5
_MOST_SEEDS = 100_000
_SEEDS = re.compile(r"\s*(-?\d+)(?:\s*-\s*(-?\d+))?\s*")
_SHOWN = 8


def expected_seeds(value):
    """Seeds from "0-4,7", or a list of integers and such strings."""
    items = value if isinstance(value, list) else [value]
    seeds = set()
    for item in items:
        if type(item) is int:
            seeds.add(item)
            continue
        for part in item.split(",") if isinstance(item, str) else [item]:
            match = _SEEDS.fullmatch(part) if isinstance(part, str) else None
            first, last = (int(match[1]), int(match[2] or match[1])) if match else (1, 0)
            if not 0 <= last - first < _MOST_SEEDS:
                raise ValueError(f"expect_seeds takes seeds and ranges such as 0-9 or 1,4,7, not {part!r}")
            seeds.update(range(first, last + 1))
    if not seeds:
        raise ValueError("expect_seeds is empty")
    return sorted(seeds)


def _join(values):
    more = f" and {len(values) - _SHOWN} more" if len(values) > _SHOWN else ""
    return ", ".join(map(str, values[:_SHOWN])) + more


def missing(episodes, expect_seeds=None, min_episodes=None):
    """One sentence for each requirement the episodes don't meet."""
    have = {(ep.get("task"), ep["seed"]) for ep in episodes}
    problems = []
    if expect_seeds is not None:
        seeds = expected_seeds(expect_seeds)
        tasks = list(dict.fromkeys(ep.get("task") for ep in episodes))
        for task in tasks:
            absent = [seed for seed in seeds if (task, seed) not in have]
            if absent:
                where = f" of task {task!r}" if len(tasks) > 1 else ""
                problems.append(f"missing seed(s){where}: {_join(absent)}")
    if min_episodes is not None:
        if type(min_episodes) is not int or min_episodes < 1:
            raise ValueError("min_episodes must be a whole number, 1 or more")
        if len(have) < min_episodes:
            problems.append(f"{len(have)} episode(s), but at least {min_episodes} are required")
    return problems


def durations(episodes, success_outcomes=()):
    """(episode, baseline seconds, candidate seconds, candidate succeeded) for each pair.

    A run that succeeded ended because it was done, so it never counts as stopping early.
    """
    wanted = {str(o).strip().lower() for o in success_outcomes}
    result = []
    for ep in episodes:
        a, b = ep["runs"]
        done = str(b.get("outcome") or "").strip().lower() in wanted if wanted else succeeded(b) is True
        result.append((ep, len(a["frames"]) * ep["dt"], len(b["frames"]) * ep["dt"], done))
    return result


def _named(rows):
    tasks = len({ep.get("task") for ep, *_ in rows}) > 1
    return _join([
        f"{ep.get('task')} " * tasks + f"seed {ep['seed']}: {new:g} s against {base:g} s"
        for ep, base, new, _ in rows
    ])


def early_warning(episodes, success_outcomes=()):
    """A warning when the candidate ran much shorter than the baseline, else None."""
    rows = durations(episodes, success_outcomes)
    short = [row for row in rows if not row[3] and row[2] < SHORT * row[1]]
    if not short:
        return None
    return (
        f"warning: the candidate ran less than half as long as the baseline in {len(short)} of {len(rows)} "
        f"episode(s) without reporting success ({_named(short)}). Its scores and signals cover less, so they "
        "can look better than they are."
    )


def check_limit(limit):
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
        raise ValueError("duration_drop must be a number of seconds, 0 or more")
    return limit


def too_short(episodes, limit, success_outcomes=()):
    """The pairs whose unsuccessful candidate run is shorter than the baseline by more than `limit` s."""
    check_limit(limit)
    return [
        row for row in durations(episodes, success_outcomes)
        if not row[3] and round(row[1] - row[2], 8) > limit
    ]


def describe_short(rows, limit):
    return f"{len(rows)} episode(s) ended more than {limit:g} s before the baseline ({_named(rows)})"
