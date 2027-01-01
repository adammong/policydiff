"""Scan many paired recordings for success flips: episodes one policy solves and the other fails.

A benchmark sweep produces hundreds of paired episodes. Most are uninteresting because both
policies succeed or both fail. `policydiff scan` finds the episodes whose outcomes differ,
groups them by suite, task or file, explains each with the first sustained state
divergence and gripper milestones, and can write only those episodes to one file for the
viewer.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import OrderedDict
from pathlib import Path

SUFFIXES = (".json", ".json.gz")
WIN_A, WIN_B, BOTH, NEITHER, UNKNOWN = "A only", "B only", "both", "neither", "unknown"
# Match whole outcomes: "Success rate 0.0" or "Success: False" must not count as a success.
_SUCCESS = re.compile(r"\s*success(ful)?(\s+at step \d+)?[\s.!]*", re.I)
_FAILURE = re.compile(r"\s*(no success|fail)", re.I)
_STEP = re.compile(r"step (\d+)", re.I)
_ENDED = re.compile(r"\s*(time limit|terminated|truncated)[\s.!]*$", re.I)


def discover(inputs):
    """Expand files and directories into a sorted list of recording paths."""
    paths = []
    for item in map(Path, inputs):
        if item.is_dir():
            found = sorted(
                p for p in item.rglob("*")
                if p.is_file() and p.name.lower().endswith(SUFFIXES)
                and ".partial." not in p.name
            )
            paths += found
        elif item.is_file():
            paths.append(item)
        else:
            raise ValueError(f"{item} does not exist")
    if not paths:
        raise ValueError("No .json or .json.gz recordings found")
    return paths


def succeeded(run, success_score=None):
    """True, False or None (unknown) from a run's outcome text, else its score.

    "Terminated" and "Time limit" only say how an episode ended. Reaching the time limit
    is a success in Hopper and a failure in a pick-and-place task, so they need a score.
    """
    outcome = run.get("outcome") or ""
    if _SUCCESS.fullmatch(outcome):
        return True
    if _FAILURE.match(outcome):
        return False
    if success_score is not None and run.get("has_rewards", True):
        return run.get("score", 0) >= success_score
    return None


def mark_success(rows, success_score=None, success_outcomes=(), *, plain_endings=True):
    """Set `success` on every run of a comparison, as `rank` and `check` decide it.

    Each row has `outcome`, `score` and `has_rewards`. With `success_outcomes`, only those
    outcomes count. Otherwise, once any run is marked a success, runs that only say how they
    ended are failures. Returns the rows that rule turned into failures.
    """
    wanted = {str(o).strip().lower() for o in success_outcomes}
    for row in rows:
        if wanted:
            row["success"] = str(row["outcome"] or "").strip().lower() in wanted
            if row["success"] and success_score is not None:
                row["success"] = row["has_rewards"] and row["score"] >= success_score
        else:
            row["success"] = succeeded(row, success_score)
    if not plain_endings or not any(row["success"] for row in rows):
        return []
    # Dropping them instead would keep only the episodes everyone solved.
    ended = [row for row in rows if row["success"] is None and _ENDED.match(row["outcome"] or "")]
    for row in ended:
        row["success"] = False
    return ended


def unmet_outcome(ending, steps):
    """The outcome of a run that ended without the success its environment checks for."""
    return f"Failed: terminated at step {steps}" if ending == "Terminated" else f"No success in {steps} steps"


def endings_note(ended):
    seen = ", ".join(f"'{text}'" for text in dict.fromkeys(r["outcome"] for r in ended))
    return (
        f"{len(ended)} run(s) ended with {seen} and count as failures, because other runs are marked as "
        "successes. If those endings are successes too, use --success-outcome."
    )


def success_step(run):
    match = _STEP.search(run.get("outcome") or "")
    return int(match.group(1)) if match else None


def classify(ok_a, ok_b):
    if ok_a is None or ok_b is None:
        return UNKNOWN
    if ok_a and ok_b:
        return BOTH
    if ok_a:
        return WIN_A
    return WIN_B if ok_b else NEITHER


def group_key(ep, path, by):
    task = str(ep.get("task") or "")
    if by == "dir":
        return str(path.parent)
    if by == "file":
        name = path.name
        for suffix in SUFFIXES:
            if name.lower().endswith(suffix):
                name = name[: -len(suffix)]
        return str(path.parent / name) if path.parent != Path(".") else name
    if by == "task":
        return task.split(":", 1)[0].strip() or "(no task)"
    return task.split()[0] if task.split() else "(no task)"


def first_divergence(ep, fraction=0.1, hold_seconds=0.2):
    """Earliest sustained gap between A and B on any state signal.

    A signal diverges once |B - A| exceeds `fraction` of that signal's range over both
    runs for `hold_seconds`, matching the viewer's First divergence rule with a per-signal
    threshold. Returns {"signal", "seconds", "step"} or None.
    """
    states = ep.get("signals", [[], []])[0]
    a, b = (run["frames"] for run in ep["runs"])
    length = min(len(a), len(b))
    if not states or length < 2:
        return None
    dt = ep["dt"]
    required = max(1, math.ceil(hold_seconds / dt - 1e-9))
    best = None
    for i, name in enumerate(states):
        col = 1 + i
        xs = [a[k][col] for k in range(length)]
        ys = [b[k][col] for k in range(length)]
        span = max(max(xs), max(ys)) - min(min(xs), min(ys))
        if not span or not math.isfinite(span):
            continue
        threshold = fraction * span
        count = 0
        stop = length if best is None else min(length, best["step"] + required)
        for k in range(stop):
            count = count + 1 if abs(ys[k] - xs[k]) > threshold else 0
            if count == required:
                step = k + 1 - count
                if best is None or step < best["step"]:
                    best = {"signal": name, "step": step, "seconds": round(step * dt, 6)}
                break
    return best


def _grasps(ep):
    from .milestones import analyze

    try:
        result = analyze(ep)
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    if not result:
        return None
    return [run_events[0]["seconds"] if run_events else None for run_events in result["events"]]


def scan(inputs, *, group_by="suite", fraction=0.1, hold_seconds=0.2, success_score=None, success_outcomes=()):
    """Classify every paired episode and summarize flips per group."""
    from .cli import read

    if not 0 < fraction <= 1:
        raise ValueError("--fraction must be in (0, 1]")
    if hold_seconds < 0 or not math.isfinite(hold_seconds):
        raise ValueError("--hold must be finite and nonnegative")
    names = None
    rows, flips, runs = [], [], []
    for path in discover(inputs):
        for index, ep in enumerate(read(path)):
            a, b = ep["runs"]
            pair_names = (a.get("name", "A"), b.get("name", "B"))
            if names is None:
                names = pair_names
            elif pair_names != names:
                print(
                    f"warning: {path} episode {index} compares {pair_names[0]} vs "
                    f"{pair_names[1]}, not {names[0]} vs {names[1]}",
                    file=sys.stderr,
                )
            pair = [
                {
                    "outcome": run.get("outcome"),
                    "score": run["score"],
                    "has_rewards": ep.get("has_rewards") is not False and run.get("has_rewards") is not False,
                }
                for run in (a, b)
            ]
            runs += pair
            row = {
                "group": group_key(ep, path, group_by),
                "task": ep.get("task"),
                "seed": ep.get("seed"),
                "file": str(path),
                "index": index,
                "result": None,
                "a_success": None,
                "b_success": None,
                "a_outcome": a.get("outcome"),
                "b_outcome": b.get("outcome"),
                "a_success_seconds": None,
                "b_success_seconds": None,
                "divergence_signal": None,
                "divergence_seconds": None,
                "a_first_grasp_seconds": None,
                "b_first_grasp_seconds": None,
            }
            # A flip needs one success in the pair, and that alone settles how mark_success reads
            # the other run. So flips are known here, while the episode is still in memory.
            here = [dict(r) for r in pair]
            mark_success(here, success_score, success_outcomes)
            if {r["success"] for r in here} == {True, False}:
                div = first_divergence(ep, fraction, hold_seconds)
                if div:
                    row["divergence_signal"] = div["signal"]
                    row["divergence_seconds"] = div["seconds"]
                grasps = _grasps(ep)
                if grasps:
                    row["a_first_grasp_seconds"], row["b_first_grasp_seconds"] = grasps
                flips.append((ep, path))
            for side, run, mine in zip("ab", (a, b), here):
                step = success_step(run)
                if step is not None and mine["success"] and succeeded(run):
                    row[f"{side}_success_seconds"] = round((step - 1) * ep["dt"], 6)
            rows.append(row)
    # Judged over every run at once, as `rank` and `check` do.
    ended = mark_success(runs, success_score, success_outcomes)
    for row, a, b in zip(rows, runs[::2], runs[1::2]):
        row["a_success"], row["b_success"] = a["success"], b["success"]
        row["result"] = classify(a["success"], b["success"])
    groups = OrderedDict()
    for row in rows:
        g = groups.setdefault(
            row["group"],
            {"group": row["group"], "episodes": 0, "a_success": 0, "b_success": 0,
             "a_known": 0, "b_known": 0,
             WIN_A: 0, WIN_B: 0, BOTH: 0, NEITHER: 0, UNKNOWN: 0},
        )
        g["episodes"] += 1
        g["a_success"] += bool(row["a_success"])
        g["b_success"] += bool(row["b_success"])
        g["a_known"] += row["a_success"] is not None
        g["b_known"] += row["b_success"] is not None
        g[row["result"]] += 1
    names = names or ("A", "B")
    notes = [endings_note(ended)] if ended else []
    return {"names": list(names), "groups": list(groups.values()), "episodes": rows, "notes": notes}, flips


def _rate(n, known, episodes):
    """A success rate, saying how many runs it covers when that isn't all of them."""
    if not known:
        return "–"
    return f"{100 * n / known:.1f}%" + (f" of {known}" if known < episodes else "")


def _seconds(value):
    return "–" if value is None else f"{value:.2f} s"


def terminal(summary, *, limit=None):
    a, b = summary["names"]
    lines = [f"A = {a}", f"B = {b}", ""]
    width = max([5, *(len(g["group"]) for g in summary["groups"])])
    total = {"group": "all", "episodes": 0, "a_success": 0, "b_success": 0, "a_known": 0, "b_known": 0,
             WIN_A: 0, WIN_B: 0}
    for g in summary["groups"]:
        for key in total:
            if key != "group":
                total[key] += g[key]
    shown_groups = [*summary["groups"], total] if len(summary["groups"]) > 1 else summary["groups"]
    rates = [[_rate(g[f"{s}_success"], g[f"{s}_known"], g["episodes"]) for s in "ab"] for g in shown_groups]
    wide = max([6, *(len(text) for pair in rates for text in pair)])
    lines.append(
        f"{'group':{width}}  {'n':>4}  {'A succ':>{wide}}  {'B succ':>{wide}}  {'A only':>6}  {'B only':>6}"
    )
    for g, (rate_a, rate_b) in zip(shown_groups, rates):
        lines.append(
            f"{g['group']:{width}}  {g['episodes']:>4}  {rate_a:>{wide}}  {rate_b:>{wide}}"
            f"  {g[WIN_A]:>6}  {g[WIN_B]:>6}"
        )
    flips = [r for r in summary["episodes"] if r["result"] in (WIN_A, WIN_B)]
    unknown = sum(r["result"] == UNKNOWN for r in summary["episodes"])
    if unknown:
        lines.append(
            f"\n{unknown} of {len(summary['episodes'])} episode(s) have a run with no clear success or "
            "failure. Rates leave those runs out; name the outcomes that mean success with "
            "--success-outcome, or pass --success-score to judge them by total reward."
        )
    lines += [f"{chr(10) if i == 0 else ''}note: {note}" for i, note in enumerate(summary.get("notes", []))]
    if not flips:
        lines.append("\nNo success flips." if unknown < len(summary["episodes"])
                     else "\nCannot look for success flips.")
        return "\n".join(lines)
    lines.append(f"\n{len(flips)} success flip(s):")
    shown = flips if limit is None else flips[:limit]
    for r in shown:
        winner = a if r["result"] == WIN_A else b
        side = "a" if r["result"] == WIN_A else "b"
        won_at = r[side + "_success_seconds"]
        detail = [f"{winner} succeeds" + ("" if won_at is None else f" at {_seconds(won_at)}")]
        if r["divergence_signal"] is not None:
            detail.append(f"diverges on {r['divergence_signal']} at {_seconds(r['divergence_seconds'])}")
        if r["a_first_grasp_seconds"] is not None or r["b_first_grasp_seconds"] is not None:
            detail.append(
                f"first grasp A {_seconds(r['a_first_grasp_seconds'])} / B {_seconds(r['b_first_grasp_seconds'])}"
            )
        lines.append(f"  [{r['result']}] {r['task']} · seed {r['seed']}")
        lines.append("      " + " · ".join(detail))
    if len(shown) < len(flips):
        lines.append(f"  … {len(flips) - len(shown)} more (use --json or --csv for all)")
    return "\n".join(lines)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["group"])
        writer.writeheader()
        writer.writerows(rows)


def write_flips(path, flips):
    """Write flip episodes as one paired file the viewer can open.

    Episodes from different files may share a (task, seed) key, for example the same
    LIBERO task under two perturbations, so colliding tasks get their file name appended.
    """
    if not flips:
        raise ValueError("No success flips to write")
    seen, out = set(), []
    for ep, source in flips:
        key = (ep.get("task"), ep.get("seed"))
        if key in seen:
            stem = source.name.split(".")[0]
            ep = dict(ep, task=f"{ep.get('task')} [{stem}]")
            key = (ep["task"], ep.get("seed"))
        if key in seen:
            raise ValueError(f"Duplicate episode {key[0]!r} seed {key[1]} in {source}")
        seen.add(key)
        out.append(ep)
    text = json.dumps(out, allow_nan=False)
    if str(path).lower().endswith(".gz"):
        import gzip

        Path(path).write_bytes(gzip.compress(text.encode("utf8"), mtime=0))
    else:
        Path(path).write_text(text, encoding="utf8")


def register(cmd):
    p = cmd.add_parser(
        "scan",
        help="Find episodes one policy solves and the other fails across many paired files",
    )
    p.add_argument("inputs", nargs="+", type=Path, help="Paired recordings or directories of them")
    p.add_argument(
        "--group", choices=("suite", "task", "dir", "file"), default="suite",
        help="Summarize per benchmark suite (default), per task, per directory or per file",
    )
    p.add_argument(
        "--fraction", type=float, default=0.1,
        help="Divergence threshold as a fraction of each state signal's range (default 0.1)",
    )
    p.add_argument(
        "--hold", type=float, default=0.2,
        help="Seconds a gap must persist to count as divergence (default 0.2)",
    )
    p.add_argument(
        "--success-score", type=float,
        help="Treat a run as successful when its total reward reaches this value "
        "(used when outcomes don't say Success/No success)",
    )
    p.add_argument(
        "--success-outcome", action="append", default=[], metavar="TEXT",
        help="Count only runs with this exact outcome as successful (repeat for more). "
        "With --success-score, a run needs both",
    )
    p.add_argument("--limit", type=int, default=50, help="Flips listed in the terminal (default 50)")
    p.add_argument("--json", action="store_true", help="Machine-readable output")
    p.add_argument("--csv", type=Path, help="Write one row per episode")
    p.add_argument(
        "--extract", type=Path, metavar="OUT",
        help="Write only flip episodes to OUT (.json or .json.gz) for `policydiff compare OUT`",
    )


def run(args):
    summary, flips = scan(
        args.inputs,
        group_by=args.group,
        fraction=args.fraction,
        hold_seconds=args.hold,
        success_score=args.success_score,
        success_outcomes=args.success_outcome,
    )
    if args.csv:
        write_csv(args.csv, summary["episodes"])
    if args.extract and flips:
        write_flips(args.extract, flips)
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        print(terminal(summary, limit=args.limit))
        if args.csv:
            print(f"\nWrote {args.csv}")
        if args.extract:
            if flips:
                print(f"Wrote {len(flips)} flip episode(s) to {args.extract}. "
                      f"Open with: policydiff compare {args.extract}")
            else:
                print(f"No flips, so {args.extract} was not written")
    return 0
