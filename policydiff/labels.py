"""Read success labels people filled in by hand, and write them as run outcomes.

The file is a CSV with a header row: run, episode, outcome, and optionally task, time and
note. See docs/integrations.md.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .scan import succeeded

REQUIRED = ("run", "episode", "outcome")
OPTIONAL = ("task", "time", "note")
_OUTCOMES = {"success": True, "failure": False}
_SHOWN = 8


def _problems(path, problems):
    shown = "".join(f"\n  {text}" for text in problems[:_SHOWN])
    more = f"\n  and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
    return ValueError(f"{path} has problems, so nothing was written:{shown}{more}")


def read_labels(path):
    """Parse the CSV. Raises on anything it can't use, naming every bad line."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            table = [(number, [cell.strip() for cell in row]) for number, row in enumerate(csv.reader(handle), 1)]
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not a UTF-8 text file. Save it as CSV") from exc
    except csv.Error as exc:
        raise ValueError(f"{path} is not a readable CSV file: {exc}") from exc
    table = [(number, row) for number, row in table if any(row)]
    if not table:
        raise ValueError(f"{path} is empty")
    header = [name.lower() for name in table[0][1]]
    while header and not header[-1]:
        header.pop()
    missing = [name for name in REQUIRED if name not in header]
    unknown = [name for name in header if name not in REQUIRED + OPTIONAL]
    if missing or unknown or len(set(header)) != len(header):
        raise ValueError(
            f"{path} needs a header line with {', '.join(REQUIRED)} and optionally {', '.join(OPTIONAL)}. "
            f"It has: {', '.join(table[0][1])}"
        )
    labels, problems = [], []
    for number, row in table[1:]:
        if any(row[len(header):]):
            problems.append(f"line {number}: more cells than the header. Quote a note that contains commas")
            continue
        cells = dict(zip(header, row + [""] * len(header)))
        label = {"line": number, "run": cells["run"], "task": cells.get("task") or None, "time": None}
        if not label["run"]:
            problems.append(f"line {number}: run is empty")
        try:
            label["episode"] = int(cells["episode"])
        except ValueError:
            problems.append(f"line {number}: episode must be a whole number, not {cells['episode']!r}")
        outcome = cells["outcome"].lower()
        if outcome not in _OUTCOMES:
            problems.append(f"line {number}: outcome must be success or failure, not {cells['outcome']!r}")
        label["success"] = _OUTCOMES.get(outcome)
        if cells.get("time"):
            try:
                label["time"] = float(cells["time"])
            except ValueError:
                label["time"] = math.nan
            if not (math.isfinite(label["time"]) and label["time"] >= 0):
                problems.append(f"line {number}: time must be seconds from the start, not {cells['time']!r}")
            elif label["success"] is False:
                problems.append(f"line {number}: time is when a run succeeded, so leave it empty for a failure")
        labels.append(label)
    if problems:
        raise _problems(path, problems)
    if not labels:
        raise ValueError(f"{path} has a header and no rows")
    return {"path": path, "rows": labels}


def _find_run(ep, wanted):
    """Index of the run a row names: A or B by input order, or the run's own name."""
    runs = ep["runs"]
    found = {i for i, run in enumerate(runs) if run.get("name") == wanted}
    letter = {"a": 0, "b": 1}.get(wanted.lower())
    if letter is not None and letter < len(runs):
        found.add(letter)
    return found.pop() if len(found) == 1 else None


def apply_labels(episodes, labels, stream):
    """Set the outcome of every labelled run. Changes nothing unless every row matches."""
    rows, problems, chosen = labels["rows"], [], {}
    for label in rows:
        line, number = label["line"], label["episode"]
        found = [
            i for i, ep in enumerate(episodes)
            if ep.get("seed") == number and label["task"] in (None, ep.get("task"))
        ]
        if not found:
            seeds = list(dict.fromkeys(ep.get("seed") for ep in episodes))
            have = ", ".join(map(str, seeds[:12])) + (", ..." if len(seeds) > 12 else "")
            task = f" of task {label['task']!r}" if label["task"] else ""
            problems.append(f"line {line}: this import has no episode {number}{task} (it has {have})")
            continue
        if len(found) > 1:
            tasks = ", ".join(repr(episodes[i].get("task")) for i in found[:4])
            problems.append(f"line {line}: episode {number} is in several tasks ({tasks}). Add a task column")
            continue
        ep = episodes[found[0]]
        side = _find_run(ep, label["run"])
        if side is None:
            names = ", ".join(f"{'AB'[i]} = {run.get('name')!r}" for i, run in enumerate(ep["runs"]))
            problems.append(f"line {line}: run {label['run']!r} doesn't name one run of episode {number} ({names})")
            continue
        key = (found[0], side)
        if key in chosen:
            problems.append(f"line {line}: same run and episode as line {chosen[key]['line']}")
            continue
        duration = len(ep["runs"][side]["frames"]) * ep["dt"]
        if label["time"] is not None and label["time"] > duration + 1e-9:
            problems.append(
                f"line {line}: time {label['time']:g} s is past the end of that {duration:g} s recording"
            )
        chosen[key] = label
    if problems:
        raise _problems(labels["path"], problems)

    replaced = []
    for (index, side), label in chosen.items():
        ep = episodes[index]
        run = ep["runs"][side]
        before = run.get("outcome")
        known = succeeded(run)
        if known is not None and known != label["success"]:
            replaced.append(f"{'AB'[side]} episode {ep['seed']} ({before!r})")
        if not label["success"]:
            run["outcome"] = "Failure"
        elif label["time"] is not None:
            step = min(len(run["frames"]), int(label["time"] / ep["dt"] + 1e-9) + 1)
            run["outcome"] = f"Success at step {step}"
        elif known is not True:
            run["outcome"] = "Success"

    total = sum(len(ep["runs"]) for ep in episodes)
    wins = sum(label["success"] for label in chosen.values())
    print(
        f"Labelled {len(chosen)} of {total} run(s) from {labels['path']}: "
        f"{wins} success, {len(chosen) - wins} failure.",
        file=stream,
    )
    if len(chosen) < total:
        print(f"  {total - len(chosen)} run(s) have no label and keep the outcome they had", file=stream)
    if replaced:
        more = f" and {len(replaced) - _SHOWN} more" if len(replaced) > _SHOWN else ""
        print(f"  labels replaced a different recorded outcome: {', '.join(replaced[:_SHOWN])}{more}", file=stream)
