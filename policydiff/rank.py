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
import random
import shlex
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from statistics import NormalDist, fmean, stdev

from .scan import SUFFIXES, group_key, succeeded

RECORDINGS = SUFFIXES + (".pdrec.jsonl", ".pdrec.jsonl.gz")
CONFIDENCE = 0.95
FLIPS = 10_000
_EPS = 1e-9


# --- Reading -------------------------------------------------------------------------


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


def collect(inputs, by=None):
    """Read every run once and keep only what ranking needs, so video never piles up."""
    rows, notes = [], []
    for label, files in locate(inputs):
        before = len(rows)
        for path in files:
            episodes = _load(path)
            if episodes is None:
                continue
            # Two files can open side by side only when all of this matches.
            shape = frozenset(
                (ep.get("task"), ep["seed"], ep["dt"], json.dumps(ep.get("signals"))) for ep in episodes
            )
            for ep in episodes:
                for run in ep["runs"]:
                    rows.append({
                        "location": label,
                        "run_name": run.get("name") or "",
                        "paired": len(ep["runs"]) > 1,
                        "scene": (ep.get("task"), ep["seed"]),
                        "outcome": run.get("outcome"),
                        "score": run["score"],
                        "has_rewards": ep.get("has_rewards") is not False and run.get("has_rewards") is not False,
                        "file": path,
                        "shape": shape,
                    })
        if len(rows) == before:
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


# --- Ranking -------------------------------------------------------------------------


def _side_by_side(first, second, scenes):
    """Files that show the top two's biggest disagreement, or None if they can't pair up."""
    best, best_gap = None, 0
    for scene in scenes:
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


def rank(inputs, *, by=None, metric=None, success_score=None, task=None, group_by="suite", min_scenes=1):
    """Rank policies on the scenes they all ran. Returns a JSON-ready summary."""
    if metric == "reward" and success_score is not None:
        raise ValueError("--success-score needs --metric success")
    rows, notes, by = collect(inputs, by)
    if task:
        rows = [r for r in rows if task.lower() in str(r["scene"][0] or "").lower()]
        if not rows:
            raise ValueError(f"No recordings have {task!r} in their task name")
    for row in rows:
        row["success"] = succeeded(row, success_score)
    if metric is None:
        known = success_score is not None or any(r["success"] is not None for r in rows)
        metric = "success" if known else "reward"

    policies = OrderedDict()
    skipped = Counter()
    for row in rows:
        scenes = policies.setdefault(row["policy"], OrderedDict())
        if metric == "success":
            value = None if row["success"] is None else float(row["success"])
        else:
            value = float(row["score"]) if row["has_rewards"] else None
        if value is None:
            skipped[row["policy"]] += 1
        else:
            scenes.setdefault(row["scene"], []).append(dict(row, value=value))
    if skipped:
        what = "no clear success or failure" if metric == "success" else "no rewards"
        notes.append(
            f"{sum(skipped.values())} of {len(rows)} runs have {what} and are left out "
            f"(most: {skipped.most_common(1)[0][0]}, {skipped.most_common(1)[0][1]})."
        )
        if len(skipped) == len(policies) and not any(policies.values()):
            raise ValueError(
                "No run says whether it succeeded. Use --metric reward, or --success-score to judge by reward"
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
    shared = [scene for scene in every if all(scene in scenes for scenes in policies.values())]
    fewest = min(policies, key=lambda name: len(policies[name]))
    if not shared:
        raise ValueError(
            "No scene (task and seed) was run by every policy, so they can't be compared fairly. "
            f"{fewest} has the fewest, {len(policies[fewest])}. Use --min-scenes to leave out incomplete policies"
        )
    if len(shared) < len(every):
        notes.append(
            f"Only {len(shared)} of {len(every)} scenes were run by every policy, so the ranking uses those "
            f"{len(shared)}. {fewest} has the fewest, {len(policies[fewest])}. Use --min-scenes to leave out "
            "incomplete policies."
        )
    repeats = sum(len(policies[name][scene]) > 1 for name in policies for scene in shared)
    if repeats:
        notes.append(f"{repeats} results are averages, because the policy ran that scene more than once.")

    groups = OrderedDict()
    for i, (name, _) in enumerate(shared):
        groups.setdefault(group_key({"task": name}, Path(), group_by), []).append(i)

    table = []
    for name, scenes in policies.items():
        results = [fmean(r["value"] for r in scenes[scene]) for scene in shared]
        value = fmean(results)
        limits = wilson(value, len(results)) if metric == "success" else mean_range(results)
        table.append({
            "policy": name,
            "value": value,
            "low": limits[0] if limits else None,
            "high": limits[1] if limits else None,
            "groups": {g: fmean(results[i] for i in index) for g, index in groups.items()},
            "results": results,
        })
    table.sort(key=lambda p: (-p["value"], p["policy"]))

    # The best policy is dropped only if some rival beats it by luck, and it has K-1 rivals.
    # Splitting the 5% between them keeps it above the line at least 95% of the time.
    leader = table[0]
    cutoff = (1 - CONFIDENCE) / (len(table) - 1)
    rng = random.Random(0)
    for entry in table:
        entry["p_value"] = None if entry is leader else p_ahead(
            [a - b for a, b in zip(leader["results"], entry["results"])], rng
        )
        entry["could_be_best"] = entry is leader or entry["p_value"] > cutoff
    # A survivor can score below a dropped policy when it wins scenes the leader loses.
    table.sort(key=lambda p: not p["could_be_best"])

    return {
        "metric": metric,
        "by": by,
        "scenes": [{"task": t, "seed": s} for t, s in shared],
        "policies": table,
        "compare": _side_by_side(policies[table[0]["policy"]], policies[table[1]["policy"]], shared),
        "notes": notes,
    }


# --- Output --------------------------------------------------------------------------

MAX_GROUPS = 6


def _show(value, metric):
    if value is None:
        return "–"
    if metric == "success":
        return f"{100 * value:.0f}%"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def terminal(summary):
    metric, table = summary["metric"], summary["policies"]
    leader = table[0]["policy"]
    n = len(summary["scenes"])
    groups = list(table[0]["groups"])
    groups = groups if 2 <= len(groups) <= MAX_GROUPS else []
    title = "success rate" if metric == "success" else "average total reward"
    lines = [f"{len(table)} policies on the same {n} scene{'s' * (n != 1)}, ranked by {title}", ""]

    header = ["policy", "success" if metric == "success" else "reward", "95% range", *(g[:20] for g in groups)]
    body = [
        [
            p["policy"],
            _show(p["value"], metric),
            "–" if p["low"] is None else f"{_show(p['low'], metric)} to {_show(p['high'], metric)}",
            *(_show(p["groups"][g], metric) for g in groups),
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
    p.add_argument("--task", help="Rank only on tasks whose name contains this text")
    p.add_argument(
        "--group", choices=("suite", "task"), default="suite",
        help=f"Show a column per benchmark suite (default) or per task, up to {MAX_GROUPS}",
    )
    p.add_argument("--min-scenes", type=int, default=1, help="Leave out policies with fewer usable scenes")
    p.add_argument("--json", action="store_true", help="Machine-readable output, with every result")
    p.add_argument("--csv", type=Path, help="Write one row per policy and scene")


def run(args):
    summary = rank(
        args.inputs,
        by=args.by,
        metric=args.metric,
        success_score=args.success_score,
        task=args.task,
        group_by=args.group,
        min_scenes=args.min_scenes,
    )
    if args.csv:
        write_csv(args.csv, summary)
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    for note in summary["notes"]:
        print(f"note: {note}", file=sys.stderr)
    print(terminal(summary))
    if args.csv:
        print(f"\nWrote {args.csv}")
    return 0
