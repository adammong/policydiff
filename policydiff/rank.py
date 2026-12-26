"""Rank many policies recorded on the same scenes, and say which could still be the best.

Each policy only needs to run once on a shared set of scenes (a task and seed). With 20
policies and a few dozen scenes the top score is partly luck, so `policydiff rank` also
tests every policy against the leader, scene by scene, and draws a line under the ones
that could still be the best.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import shlex
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from statistics import NormalDist, fmean, stdev

from .scan import SUFFIXES, group_key, succeeded, success_step

RECORDINGS = SUFFIXES + (".pdrec.jsonl", ".pdrec.jsonl.gz")
CONFIDENCE = 0.95
FLIPS = 10_000
_EPS = 1e-9
_ENDED = re.compile(r"\s*(time limit|terminated|truncated)[\s.!]*$", re.I)


# --- Reading -------------------------------------------------------------------------

STATS = {
    "min": min,
    "max": max,
    "mean": fmean,
    "final": lambda values: values[-1],
    "travel": lambda values: sum(abs(b - a) for a, b in zip(values, values[1:])),
}


def parse_column(text):
    """`Lowest torso=min:Observation 0` becomes (label, stat, signal)."""
    label, equals, rest = text.partition("=")
    if not equals or rest.partition(":")[0] not in STATS:
        label, rest = text, text
    stat, colon, signal = rest.partition(":")
    if stat not in STATS or not colon or not signal or not label:
        raise ValueError(f"--column expects [LABEL=]STAT:SIGNAL with STAT one of {', '.join(STATS)}, got {text!r}")
    return label, stat, signal


def _measure(ep, run, columns):
    """What sets two equally successful policies apart, from one run."""
    frames, dt, n = run["frames"], ep["dt"], len(run["frames"])
    step = success_step(run) if succeeded(run) else None
    result = {
        "dt": dt,
        "seconds": n * dt,
        "success_seconds": None if step is None else step * dt,
        "ended_early": str(run.get("outcome") or "").lower().startswith("terminated"),
        "size": {},
        "change": {},
        "custom": {},
        "distance": None,
        "view": "signals",
    }
    states, actions = ep.get("signals") or ([], [])
    if actions or columns:
        series = list(zip(*(row[: 1 + len(states) + len(actions)] for row in frames)))
        for name, values in zip(actions, series[1 + len(states):]):
            result["size"][name] = sum(v * v for v in values) / n
            steps = sum((b - a) ** 2 for a, b in zip(values, values[1:]))
            result["change"][name] = steps / max(1, n - 1) / dt**2
        names = [*states, *actions]
        for label, stat, signal in columns:
            if signal in names:
                result["custom"][label] = STATS[stat](series[1 + names.index(signal)])
    poses = (run.get("motion") or {}).get("poses")
    if ep.get("model") and poses:
        result["view"] = "3d"
        if len(poses[0]) > 1:
            (x, y), (u, v) = poses[0][1][:2], poses[-1][1][:2]
            result["distance"] = math.hypot(u - x, v - y)
    elif any(isinstance(row[-1], str) for row in frames):
        result["view"] = "camera"
    return result


def _is_recording(path):
    return path.is_file() and path.name.lower().endswith(RECORDINGS) and ".partial." not in path.name


def _stem(path):
    if path.is_file():
        for suffix in sorted(RECORDINGS, key=len, reverse=True):
            if path.name.lower().endswith(suffix):
                return path.name[: -len(suffix)]
    return path.name


def locate(inputs):
    """Map each policy location to its files: (label, [paths]), one entry per policy.

    One directory means its direct children are the policies. Several inputs are one
    policy each.
    """
    inputs = [Path(p) for p in inputs]
    for path in inputs:
        if not path.exists():
            raise ValueError(f"{path} does not exist")
    if len(inputs) == 1 and inputs[0].is_dir():
        inputs = sorted(
            p for p in inputs[0].iterdir()
            if not p.name.startswith(".") and (p.is_dir() or _is_recording(p))
        )
    # resolve() names inputs such as "." and "..", and catches the same path given twice.
    inputs = list(OrderedDict((p.resolve(), p) for p in inputs).values())
    repeated = Counter(_stem(p.resolve()) for p in inputs)
    result = []
    for path in inputs:
        stem = _stem(path.resolve())
        label = str(path) if repeated[stem] > 1 else stem
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if _is_recording(p))
        result.append((label, files))
    return result


def _load(path):
    """Validated episodes, or None for a JSON file that isn't a recording (a config, say)."""
    from .artifacts import read_json, validate

    try:
        data = read_json(path)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    episodes = [data] if isinstance(data, dict) else data
    if not isinstance(episodes, list) or not any(isinstance(e, dict) and "runs" in e for e in episodes):
        return None
    for ep in episodes:
        try:
            validate(ep)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return episodes


def _read_file(path, columns):
    """Every run in one file, reduced to what ranking needs, so video never piles up."""
    episodes = _load(path)
    if episodes is None:
        return []
    # Two files can open side by side only when all of this matches.
    shape = frozenset((ep.get("task"), ep["seed"], ep["dt"], json.dumps(ep.get("signals"))) for ep in episodes)
    return [
        {
            **_measure(ep, run, columns),
            "episode": index,
            "run": side,
            "run_name": run.get("name") or "",
            "paired": len(ep["runs"]) > 1,
            "scene": (ep.get("task"), ep["seed"]),
            "outcome": run.get("outcome"),
            "score": run["score"],
            "has_rewards": ep.get("has_rewards") is not False and run.get("has_rewards") is not False,
            "file": path,
            "shape": shape,
        }
        for index, ep in enumerate(episodes)
        for side, run in enumerate(ep["runs"])
    ]


def _read_files(paths, columns, jobs):
    """Read files in order. Large sets use several processes, since reading is mostly parsing."""
    jobs = min(jobs, len(paths) // 16)
    if jobs < 2:
        return [_read_file(path, columns) for path in paths]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(_read_file, paths, [columns] * len(paths), chunksize=4))


def collect(inputs, by=None, columns=(), jobs=1):
    """Read every run once and work out which policy each one belongs to."""
    located = locate(inputs)
    found = iter(_read_files([path for _, files in located for path in files], columns, jobs))
    rows, notes = [], []
    for label, files in located:
        mine = [{**row, "location": label} for _ in files for row in next(found)]
        rows += mine
        if not mine:
            notes.append(f"{label} has no recordings, so it is not ranked.")
    if not rows:
        raise ValueError("No recordings found")

    paired = any(row["paired"] for row in rows)
    if by == "folder" and paired:
        raise ValueError("Some files hold two policies, so folders can't name them. Use --by name")
    if by is None:
        by = "name" if paired else "folder"
        if by == "folder":
            for label in OrderedDict.fromkeys(row["location"] for row in rows):
                found = sorted({row["run_name"] for row in rows if row["location"] == label})
                if len(found) > 1:
                    raise ValueError(
                        f"{label} holds runs with {len(found)} names ({', '.join(found[:4])}"
                        f"{', …' if len(found) > 4 else ''}). Use --by name if those are different "
                        "policies, or --by folder if they are all one policy"
                    )
    for row in rows:
        row["policy"] = row["run_name"] if by == "name" else row["location"]
    return rows, notes, by


# --- Statistics ----------------------------------------------------------------------


def wilson(rate, n):
    """95% range for a success rate."""
    z = NormalDist().inv_cdf(0.5 + CONFIDENCE / 2)
    scale = 1 + z * z / n
    middle = (rate + z * z / (2 * n)) / scale
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)


def mean_range(values):
    """95% range for a mean, or None below three scenes, where it would say nothing."""
    n = len(values)
    if n < 3:
        return None
    z, v = NormalDist().inv_cdf(0.5 + CONFIDENCE / 2), n - 1
    # Cornish-Fisher expansion of the t quantile. The base install has no SciPy.
    t = (
        z
        + (z**3 + z) / (4 * v)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3)
    )
    half = t * stdev(values) / math.sqrt(n)
    return fmean(values) - half, fmean(values) + half


def scenes_needed(diffs, cutoff):
    """Fewest scenes likely to tell two policies apart, if the gap seen so far is real.

    This leans low, because the leader was picked for its score and part of its gap is luck.
    """
    if len(diffs) < 3 or fmean(diffs) <= _EPS:
        return None
    z = NormalDist().inv_cdf(1 - cutoff) + NormalDist().inv_cdf(0.8)
    needed = math.ceil((z * stdev(diffs) / fmean(diffs)) ** 2)
    return needed if needed > len(diffs) else None


def p_ahead(diffs, rng=None):
    """Chance of a lead at least this large if the two policies were equally good.

    `diffs` is leader minus rival on each shared scene. Under equal policies each
    difference is as likely to point either way, so this flips their signs. When every
    difference has one size, as with single success or failure results, that is the exact
    sign test. Otherwise the flips are sampled.
    """
    diffs = [d for d in diffs if abs(d) > _EPS]
    if not diffs:
        return 1.0
    n = len(diffs)
    if max(map(abs, diffs)) - min(map(abs, diffs)) <= _EPS:
        ahead = sum(d > 0 for d in diffs)
        return sum(math.comb(n, k) for k in range(ahead, n + 1)) / 2**n
    # A flipped lead is at least the real one exactly when the flipped differences sum to
    # zero or less. Look those sums up a byte of random signs at a time.
    rng = rng or random.Random(0)
    tables = []
    for start in range(0, n, 8):
        sums = [0.0]
        for d in diffs[start:start + 8]:
            sums += [s + d for s in sums]
        tables.append((sums, len(sums) - 1))
    slack = _EPS * max(map(abs, diffs))
    hits = 0
    for _ in range(FLIPS):
        signs = rng.randbytes(len(tables))
        hits += sum(sums[byte & mask] for (sums, mask), byte in zip(tables, signs)) <= slack
    return (hits + 1) / (FLIPS + 1)


# --- Tie-breakers --------------------------------------------------------------------


def tie_breakers(table, runs_by_policy, metric, custom):
    """Fill `columns` in each table entry. Returns what each column means.

    A column appears only when the recordings have it and it differs between policies. Its
    `best` policy is set only when that one beats every other policy above the line, scene by
    scene, by more than luck.
    """
    everyone = [r for scenes in runs_by_policy.values() for runs in scenes for r in runs]
    contenders = [p["policy"] for p in table if p["could_be_best"]]
    leader = table[0]["policy"]
    columns = []
    for p in table:
        p["columns"] = {}

    def add(key, label, unit, better, note, measure, *, scenes=None, only=None, relative=False, always=False):
        """`measure` maps a run to a number, or None when the run doesn't have it."""
        per_scene, values = {}, {}
        for p in table:
            name = p["policy"]
            runs = runs_by_policy[name]
            found = [
                [v for v in map(measure, runs[i]) if v is not None]
                for i in (range(len(runs)) if scenes is None else scenes)
            ]
            per_scene[name] = [fmean(v) if v else None for v in found]
            known = [v for v in per_scene[name] if v is not None]
            values[name] = fmean(known) if known and (only is None or name in only) else None
        shown = [v for v in values.values() if v is not None]
        if not shown or (not always and max(shown) - min(shown) <= _EPS):
            return
        base = 1
        if relative:
            base = values[leader] or fmean(shown)
            note = note.format(leader if values[leader] else "the average policy")
        best = None
        rivals = [name for name in contenders if values[name] is not None]
        if better and len(rivals) > 1:
            sign = 1 if better == "high" else -1
            top = max(rivals, key=lambda name: sign * values[name])
            leads = [
                [sign * (x - y) for x, y in zip(per_scene[top], per_scene[name]) if None not in (x, y)]
                for name in rivals if name != top
            ]
            if all(p_ahead(lead) <= (1 - CONFIDENCE) / len(leads) for lead in leads):
                best = top
        columns.append({"key": key, "label": label, "unit": unit, "better": better, "note": note, "best": best})
        for p in table:
            value = values[p["policy"]]
            p["columns"][key] = None if value is None else value / base

    # Averaging each policy over its own successes would flatter one that only solves the
    # quick scenes, so time the contenders on scenes that all of them solved.
    solved = [
        i for i in range(len(table[0]["results"]))
        if all(
            runs_by_policy[name][i] and all(r["success_seconds"] is not None for r in runs_by_policy[name][i])
            for name in contenders
        )
    ]
    if solved:
        count = f"{len(solved)} scene{'s' * (len(solved) != 1)}"
        add(
            "time", "Time to success", "s", "low",
            f"Average over the {count} that every policy above the line solved. Not measured below the line",
            lambda r: r["success_seconds"], scenes=solved, only=contenders,
        )
    if metric == "success" and all(r["has_rewards"] for r in everyone):
        add("reward", "Reward", "", "high", "Average total reward", lambda r: r["score"])
    add(
        "early", "Ended early", "%", "low",
        "Runs the simulator stopped before the time limit, such as falls (outcome Terminated)",
        lambda r: 100.0 * r["ended_early"],
    )
    if not solved:
        add("length", "Length", "s", None, "Average run length", lambda r: r["seconds"])
    if all(r["distance"] is not None for r in everyone) and max(r["distance"] for r in everyone) > 1.5:
        add(
            "distance", "Distance", "m", None, "Straight-line distance the robot's base moved",
            lambda r: r["distance"],
        )
    for key, name, label, better, note in (
        ("change", "jerk", "Action change", "low", "How fast the commands change, compared with {}. Lower is smoother"),
        ("size", "size", "Action size", None, "How large the commands are, compared with {}. With torque control this is effort"),
    ):
        # Channels mix radians, metres and gripper commands. Dividing each by its own average
        # over every run lets them count equally.
        pool = {}
        for r in everyone:
            for channel, value in r[key].items():
                pool.setdefault(channel, []).append(value)
        scale = {channel: fmean(v) for channel, v in pool.items() if fmean(v) > _EPS**2}

        def measure(r, key=key, scale=scale):
            channels = [v / scale[c] for c, v in r[key].items() if c in scale]
            return math.sqrt(fmean(channels)) if channels else None

        add(name, label, "×", better, note, measure, relative=True)
    for label, stat, signal in custom:
        if not any(label in r["custom"] for r in everyone):
            raise ValueError(f"No recording has a signal named {signal!r} for --column")
        add(
            f"custom:{label}", label, "", None, f"Average over runs of the {stat} of {signal}",
            lambda r, label=label: r["custom"].get(label), always=True,
        )
    return columns


# --- Ranking -------------------------------------------------------------------------


def _side_by_side(first, second, scenes):
    """Files that show the top two's biggest disagreement, or None if they can't pair up."""
    best, best_gap = None, 0
    for scene in scenes:
        if scene not in first or scene not in second:
            continue
        gap = abs(fmean(r["value"] for r in first[scene]) - fmean(r["value"] for r in second[scene]))
        if gap <= best_gap:
            continue
        for a in first[scene]:
            for b in second[scene]:
                if a["file"] == b["file"] and a["paired"]:
                    best, best_gap = [a["file"]], gap
                elif not a["paired"] and not b["paired"] and a["shape"] == b["shape"]:
                    best, best_gap = [a["file"], b["file"]], gap
                if best_gap == gap:
                    break
            if best_gap == gap:
                break
    return None if best is None else [str(p) for p in best]


def rank(inputs, *, by=None, metric=None, success_score=None, task=None, group_by="suite", min_scenes=1,
         columns=(), success_outcomes=(), missing="skip", detail=False, jobs=1):
    """Rank policies on the scenes they all ran. Returns a JSON-ready summary.

    `detail` adds every run behind the ranking under "runs", for the viewer. `jobs` is how
    many processes may read files; a script that sets it needs an `if __name__` guard.
    """
    columns = [parse_column(c) for c in columns]
    if metric == "reward" and success_score is not None:
        raise ValueError("--success-score needs --metric success")
    if metric == "reward" and success_outcomes:
        raise ValueError("--success-outcome needs --metric success")
    wanted = {str(o).strip().lower() for o in success_outcomes}
    rows, notes, by = collect(inputs, by, columns, jobs)
    if task:
        rows = [r for r in rows if task.lower() in str(r["scene"][0] or "").lower()]
        if not rows:
            raise ValueError(f"No recordings have {task!r} in their task name")
    for row in rows:
        if wanted:
            row["success"] = str(row["outcome"] or "").strip().lower() in wanted
            if row["success"] and success_score is not None:
                row["success"] = row["has_rewards"] and row["score"] >= success_score
        else:
            row["success"] = succeeded(row, success_score)
    if any(r["success"] for r in rows) and metric != "reward":
        # Runs marked as successes make plain endings failures. Dropping them would keep only scenes everyone solved.
        ended = [r for r in rows if r["success"] is None and _ENDED.match(r["outcome"] or "")]
        for row in ended:
            row["success"] = False
        if ended:
            seen = ", ".join(f"'{text}'" for text in OrderedDict.fromkeys(r["outcome"] for r in ended))
            notes.append(
                f"{len(ended)} runs ended with {seen} and count as failures, because other runs are marked as "
                "successes. If those endings are successes too, use --success-outcome."
            )
    if metric is None:
        known = success_score is not None or any(r["success"] is not None for r in rows)
        metric = "success" if known else "reward"
    if missing == "fail" and metric != "success":
        raise ValueError("--missing fail needs --metric success")

    ignored = Counter(r["outcome"] for r in rows if wanted and not r["success"] and succeeded(r))
    if ignored:
        seen = ", ".join(f"'{text}'" for text, _ in ignored.most_common(3)) + ", …" * (len(ignored) > 3)
        notes.append(
            f"{sum(ignored.values())} runs count as failures although their outcome reads like a success ({seen}). "
            "Add those to --success-outcome if they should count."
        )

    policies = OrderedDict()
    skipped, unclear = Counter(), Counter()
    for row in rows:
        scenes = policies.setdefault(row["policy"], OrderedDict())
        if metric == "success":
            value = None if row["success"] is None else float(row["success"])
        else:
            value = float(row["score"]) if row["has_rewards"] else None
        if value is None:
            skipped[row["policy"]] += 1
            unclear[row["outcome"] or "no outcome"] += 1
            if missing == "fail":
                value, row["success"] = 0.0, False
        if value is not None:
            scenes.setdefault(row["scene"], []).append(dict(row, value=value))
    if skipped:
        worst, count = skipped.most_common(1)[0]
        action = "count as failures" if missing == "fail" else "are left out"
        if metric == "success":
            seen = ", ".join(f"'{text}'" for text, _ in unclear.most_common(4)) + ", …" * (len(unclear) > 4)
            notes.append(
                f"{sum(skipped.values())} of {len(rows)} runs don't say whether they succeeded and {action}. "
                f"{worst} has the most, {count}. Their outcomes: {seen}. Name the ones that mean success "
                "with --success-outcome."
            )
        else:
            notes.append(f"{sum(skipped.values())} of {len(rows)} runs have no rewards and are left out. {worst} has the most, {count}.")
        if sum(skipped.values()) == len(rows):
            raise ValueError(
                f"No run says whether it succeeded. Their outcomes: {seen}. Name the one that means success with "
                "--success-outcome, judge by reward with --success-score, or use --metric reward"
                if metric == "success"
                else "The recordings have no success outcomes and no rewards, so there is nothing to rank by"
            )

    short = [name for name, scenes in policies.items() if len(scenes) < max(1, min_scenes)]
    for name in short:
        notes.append(f"{name} is left out: it has {len(policies[name])} usable scene(s).")
        del policies[name]
    if len(policies) < 2:
        only = f" ({next(iter(policies))})" if policies else ""
        raise ValueError(
            f"Found {len(policies)} policies to rank{only}, and ranking needs at least 2. Give one folder "
            "per policy, or --by name when the recordings themselves name the policy"
        )

    every = OrderedDict.fromkeys(scene for scenes in policies.values() for scene in scenes)
    # Tasks keep the order they were found in. Seeds within a task go up.
    tasks = {name: i for i, name in enumerate(OrderedDict.fromkeys(t for t, _ in every))}
    ordered = sorted(every, key=lambda scene: (tasks[scene[0]], scene[1]))
    absent = {name: sum(scene not in scenes for scene in ordered) for name, scenes in policies.items()}
    if missing == "fail":
        shared = ordered
        for name, count in absent.items():
            if count:
                notes.append(f"{name} did not run {count} of {len(shared)} scenes. They count as failures.")
    else:
        shared = [scene for scene in ordered if all(scene in scenes for scenes in policies.values())]
    fewest = min(policies, key=lambda name: len(policies[name]))
    if not shared:
        raise ValueError(
            "No scene (task and seed) was run by every policy, so they can't be compared fairly. "
            f"{fewest} has the fewest, {len(policies[fewest])}. Use --min-scenes to leave out incomplete policies"
        )
    if len(shared) < len(every):
        gaps = [f"{name} lacks {count}" for name, count in sorted(absent.items(), key=lambda x: -x[1]) if count]
        notes.append(
            f"Only {len(shared)} of {len(every)} scenes have a result from every policy, and only those count "
            f"({', '.join(gaps[:4])}{', …' if len(gaps) > 4 else ''}). If a policy crashed on the rest, this hides its "
            "failures. "
            + ("Use --missing fail to count them against it, or " if metric == "success" else "Use ")
            + "--min-scenes to leave out incomplete policies."
        )
    repeats = sum(len(policies[name].get(scene, ())) > 1 for name in policies for scene in shared)
    if repeats:
        notes.append(f"{repeats} results are averages, because the policy ran that scene more than once.")

    groups = OrderedDict()
    for i, (name, _) in enumerate(shared):
        groups.setdefault(group_key({"task": name}, Path(), group_by), []).append(i)

    table = []
    for name, scenes in policies.items():
        results = [fmean([r["value"] for r in scenes.get(scene, ())] or [0.0]) for scene in shared]
        value = fmean(results)
        limits = wilson(value, len(results)) if metric == "success" else mean_range(results)
        table.append({
            "policy": name,
            "value": value,
            "low": limits[0] if limits else None,
            "high": limits[1] if limits else None,
            "groups": {g: fmean(results[i] for i in index) for g, index in groups.items()},
            "results": results,
            "missing": absent[name],
            "unclear": skipped[name],
        })
    table.sort(key=lambda p: (-p["value"], p["policy"]))

    # The best policy is dropped only if some rival beats it by luck, and it has K-1 rivals.
    # Splitting the 5% between them keeps it above the line at least 95% of the time.
    leader = table[0]
    cutoff = (1 - CONFIDENCE) / (len(table) - 1)
    for entry in table:
        entry["p_value"] = None if entry is leader else p_ahead(
            [a - b for a, b in zip(leader["results"], entry["results"])]
        )
        entry["could_be_best"] = entry is leader or entry["p_value"] > cutoff
    # A survivor can score below a dropped policy when it wins scenes the leader loses.
    table.sort(key=lambda p: not p["could_be_best"])
    low = min((p for p in table if p["could_be_best"]), key=lambda p: p["value"])
    above = next((p for p in table if not p["could_be_best"] and p["value"] > low["value"] + _EPS), None)
    if above:
        notes.append(
            f"{low['policy']} scores lower than {above['policy']} but stays above the line, because it wins scenes "
            f"that {leader['policy']} loses."
        )
    kept = [r for name in policies for scene in shared for r in policies[name].get(scene, ())]
    if len({r["dt"] for r in kept}) > 1:
        notes.append("The recordings have different timesteps. Check that every policy ran at its intended control rate.")
    early = sum(r["success"] is True and r["ended_early"] for r in kept)
    if metric == "success" and early and not wanted:
        notes.append(
            f"{early} runs count as successful although the simulator ended them early. If that means a fall, "
            "add --success-outcome 'Time limit'."
        )

    shown = tie_breakers(
        table, {name: [scenes.get(s, []) for s in shared] for name, scenes in policies.items()}, metric, columns
    )
    summary = {
        "metric": metric,
        "by": by,
        "columns": shown,
        "scenes_needed": scenes_needed(
            [a - b for a, b in zip(table[0]["results"], table[1]["results"])], cutoff
        ) if table[1]["could_be_best"] else None,
        "scenes": [{"task": t, "seed": s} for t, s in shared],
        "policies": table,
        "compare": _side_by_side(policies[table[0]["policy"]], policies[table[1]["policy"]], shared),
        "notes": notes,
    }
    if detail:
        summary["runs"] = {
            p["policy"]: [policies[p["policy"]].get(scene, []) for scene in shared] for p in table
        }
    return summary


# --- Output --------------------------------------------------------------------------

MAX_GROUPS = 6


def _show(value, metric):
    if value is None:
        return "–"
    if metric == "success":
        # Round halves up, as the page does. Python would show 42.5% as 42%.
        return f"{math.floor(100 * value + 0.5 + _EPS)}%"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _cell(value, unit):
    if value is None:
        return "–"
    if unit == "×":
        return f"{value:.2f}×"
    if unit == "%":
        return f"{value:.0f}%"
    text = f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"
    return f"{text} {unit}".strip()


def terminal(summary):
    metric, table = summary["metric"], summary["policies"]
    leader = table[0]["policy"]
    n = len(summary["scenes"])
    groups = list(table[0]["groups"])
    split = len(groups)
    groups = groups if 2 <= split <= MAX_GROUPS else []
    title = "success rate" if metric == "success" else "average total reward"
    lines = [f"{len(table)} policies on the same {n} scene{'s' * (n != 1)}, ranked by {title}", ""]

    header = ["policy", "success" if metric == "success" else "reward", "95% range", *(g[:20] for g in groups),
              *(c["label"].lower() for c in summary["columns"])]
    body = [
        [
            p["policy"],
            _show(p["value"], metric),
            "–" if p["low"] is None else f"{_show(p['low'], metric)} to {_show(p['high'], metric)}",
            *(_show(p["groups"][g], metric) for g in groups),
            *(_cell(p["columns"][c["key"]], c["unit"]) for c in summary["columns"]),
        ]
        for p in table
    ]
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]

    def line(row):
        return "  ".join([row[0].ljust(widths[0]), *(c.rjust(w) for c, w in zip(row[1:], widths[1:]))])

    lines.append(line(header))
    for i, (p, row) in enumerate(zip(table, body)):
        if not p["could_be_best"] and table[i - 1]["could_be_best"]:
            lines.append(f"--- clearly worse than {leader} ---")
        lines.append(line(row))

    left = sum(p["could_be_best"] for p in table)
    if left == 1:
        lines.append(f"\n{leader} is clearly the best of these on these scenes.")
    elif left == len(table):
        lines.append(f"\nAny of these could still be the best. {n} scene{'s' * (n != 1)} can't separate them, so run more.")
    else:
        lines.append(f"\nAny of the top {left} could still be the best. Run those on more scenes to separate them.")
    tied = sum(math.isclose(p["value"], table[0]["value"], rel_tol=1e-9) for p in table)
    if tied > 1:
        lines.append(f"{tied} policies tie for the top score.")
    elif left > 1:
        lines.append(f"{leader} leads partly by luck, so expect it to score a little lower on new seeds.")
    if summary["scenes_needed"]:
        lines.append(
            f"Separating {leader} from {table[1]['policy']} would take at least {summary['scenes_needed']:,} "
            "scenes in total, as a rough guess."
        )
    timed = next((c for c in summary["columns"] if c["key"] == "time"), None)
    if timed:
        lines.append(f"Time to success: {timed['note'][0].lower()}{timed['note'][1:]}.")
    if split > MAX_GROUPS:
        lines.append(f"{split} groups are too many for columns. Use --open or --csv to see each one, or --task to pick some.")
    if summary["compare"]:
        lines.append(f"\nWatch {table[0]['policy']} and {table[1]['policy']} where they differ:")
        lines.append("  policydiff compare " + " ".join(shlex.quote(p) for p in summary["compare"]))
    return "\n".join(lines)


def write_csv(path, summary):
    """One row per policy and scene, for a spreadsheet or notebook."""
    with open(path, "w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "could_be_best", "task", "seed", summary["metric"]])
        for p in summary["policies"]:
            for scene, value in zip(summary["scenes"], p["results"]):
                writer.writerow([p["policy"], p["could_be_best"], scene["task"], scene["seed"], value])


def register(cmd):
    p = cmd.add_parser(
        "rank",
        help="Rank many policies run on the same scenes and show which could still be the best",
    )
    p.add_argument(
        "inputs", nargs="+", type=Path,
        help="A folder with one subfolder or recording per policy, or one path per policy",
    )
    p.add_argument(
        "--by", choices=("folder", "name"),
        help="What tells policies apart: where the file is, or the run name inside it "
        "(default: folder, or name when files hold two policies)",
    )
    p.add_argument(
        "--metric", choices=("success", "reward"),
        help="What to rank by (default: success when the recordings say so, else total reward)",
    )
    p.add_argument(
        "--success-score", type=float,
        help="Count a run as successful when its total reward reaches this value "
        "(used when outcomes don't say Success/No success)",
    )
    p.add_argument(
        "--success-outcome", action="append", default=[], metavar="TEXT",
        help="Count only runs with this exact outcome as successful, such as 'Time limit' when finishing means the "
        "robot never fell (repeat for more). With --success-score, a run needs both",
    )
    p.add_argument(
        "--missing", choices=("skip", "fail"), default="skip",
        help="What to do with scenes a policy has no clear result for: skip them for every policy (default), or "
        "count them as that policy's failures",
    )
    p.add_argument(
        "--strict", action="store_true",
        help="Exit with code 1 when runs are missing or unclear, or anything else needs a note",
    )
    p.add_argument("--task", help="Rank only on tasks whose name contains this text")
    p.add_argument(
        "--group", choices=("suite", "task"), default="suite",
        help=f"Show a column per benchmark suite (default) or per task, up to {MAX_GROUPS}",
    )
    p.add_argument("--min-scenes", type=int, default=1, help="Leave out policies with fewer usable scenes")
    p.add_argument(
        "--column", action="append", default=[], metavar="[LABEL=]STAT:SIGNAL",
        help=f"Add a tie-breaker from a recorded signal, such as 'Lowest torso=min:Observation 0'. STAT is {', '.join(STATS)}",
    )
    p.add_argument("--open", action="store_true", help="Open the ranking in a browser and replay up to four policies together")
    p.add_argument("--html", type=Path, help="Save that page as one offline file, with the runs most worth watching")
    p.add_argument("--port", type=int, help="Port for --open (default: 8765, or a free one if that is taken)")
    p.add_argument("--no-browser", action="store_true", help="With --open, only start the server")
    p.add_argument("--json", action="store_true", help="Machine-readable output, with every result")
    p.add_argument("--csv", type=Path, help="Write one row per policy and scene")


def run(args):
    if args.json and args.open:
        raise ValueError("--json and --open can't be used together")
    summary = rank(
        args.inputs,
        by=args.by,
        metric=args.metric,
        success_score=args.success_score,
        task=args.task,
        group_by=args.group,
        min_scenes=args.min_scenes,
        columns=args.column,
        success_outcomes=args.success_outcome,
        missing=args.missing,
        detail=args.open or bool(args.html),
        jobs=os.cpu_count() or 1,
    )
    runs = summary.pop("runs", None)
    if args.csv:
        write_csv(args.csv, summary)
    failed = int(args.strict and bool(summary["notes"]))
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        print(terminal(summary))
        if args.csv:
            print(f"\nWrote {args.csv}")
    if runs:
        from .rank_view import Board

        board = Board(summary, runs)
        if args.html:
            size = board.save(args.html)
            print(f"\nWrote {args.html} ({size / 1e6:.1f} MB)", file=sys.stderr if args.json else sys.stdout)
    sys.stdout.flush()
    for note in summary["notes"]:
        print(f"note: {note}", file=sys.stderr)
    if args.open:
        board.serve(args.port, not args.no_browser)
    return failed
