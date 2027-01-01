"""The success gate of `policydiff check`: does the candidate succeed clearly less often?"""

from __future__ import annotations

import math
from statistics import NormalDist

from .rank import CONFIDENCE, wilson
from .scan import mark_success

EXIT = {"acceptable": 0, "worse": 1, "inconclusive": 2}
_Z = NormalDist().inv_cdf(0.5 + CONFIDENCE / 2)
_FAR = 10_000


# Tango's score test for a difference of paired proportions (Statistics in Medicine, 1998).
# Only episodes where the two runs differ move the estimate, and the variance is estimated
# under the difference being tested, so it stays above zero when no episode differs. A Wald
# range would then have no width and pass anything. The 95% range is every difference the
# test does not reject, so a pass wrongly allows too large a drop about 2.5% of the time.
def score(won, lost, n, change):
    """z statistic for the true change in success rate being `change`."""
    top = won - lost - n * change
    b = -won - lost + (2 * n - won + lost) * change
    c = -lost * change * (1 - change)
    losing = (math.sqrt(max(0.0, b * b - 8 * n * c)) - b) / (4 * n)
    variance = n * (2 * losing + change * (1 - change))
    if variance <= 1e-12:
        return 0.0 if abs(top) <= 1e-9 else math.copysign(math.inf, top)
    return top / math.sqrt(variance)


def change_range(won, lost, n):
    """95% range for candidate minus baseline success rate."""
    estimate = (won - lost) / n
    limits = []
    for edge, target in ((-1.0, _Z), (1.0, -_Z)):
        inside, outside = estimate, edge
        for _ in range(50):
            middle = (inside + outside) / 2
            # The score falls as the tested change rises.
            z = score(won, lost, n, middle)
            if z < target if edge < 0 else z > target:
                inside = middle
            else:
                outside = middle
        limits.append((inside + outside) / 2)
    return tuple(limits)


def verdict(won, lost, n, max_drop, unknown=()):
    """'acceptable', 'worse' or 'inconclusive'.

    `unknown` holds (baseline, candidate) results with a None in them. They rule out a pass,
    and a drop only counts as too large if it still would with each None going the
    candidate's way.
    """
    for a, b in unknown:
        a = False if a is None else a
        b = True if b is None else b
        won, lost, n = won + (b and not a), lost + (a and not b), n + 1
    if not n:
        return "inconclusive"
    z = score(won, lost, n, -max_drop)
    if z < -_Z:
        return "worse"
    return "acceptable" if z > _Z and not unknown else "inconclusive"


def more_episodes(won, lost, n, max_drop):
    """Roughly how many more episodes would settle it if the pattern so far held, or None."""
    if not n:
        return None
    z = abs(score(won, lost, n, -max_drop))
    if z >= _Z or z <= _Z * math.sqrt(n / _FAR):
        return None
    return max(1, math.ceil(n * (_Z / z) ** 2) - n)


def gate(episodes, max_drop, *, success_score=None, success_outcomes=()):
    """Judge paired episodes, baseline first. Returns a JSON-ready summary."""
    if not 0 < max_drop < 1:
        raise ValueError(
            "--max-success-drop must be more than 0 and less than 1, such as 0.1 or 10%. A drop of 0 can't "
            "be shown by any number of episodes"
        )
    rows = [
        {
            "episode": index,
            "outcome": run.get("outcome"),
            "score": run["score"],
            "has_rewards": ep.get("has_rewards") is not False and run.get("has_rewards") is not False,
        }
        for index, ep in enumerate(episodes)
        for run in ep["runs"]
    ]
    ended = mark_success(rows, success_score, success_outcomes)
    notes = []
    if ended:
        seen = ", ".join(f"'{text}'" for text in dict.fromkeys(r["outcome"] for r in ended))
        notes.append(
            f"{len(ended)} run(s) ended with {seen} and count as failures, because other runs are marked as "
            "successes. If those endings are successes too, use --success-outcome."
        )

    won, lost, unknown, unclear, pairs = [], [], [], [], []
    for index, ep in enumerate(episodes):
        a, b = (rows[2 * index + side]["success"] for side in (0, 1))
        where = {"task": ep.get("task"), "seed": ep["seed"]}
        if a is None or b is None:
            unknown.append((a, b))
            unclear.append({
                **where, "baseline_success": a, "candidate_success": b,
                "baseline_outcome": ep["runs"][0].get("outcome"), "candidate_outcome": ep["runs"][1].get("outcome"),
            })
            continue
        pairs.append((a, b))
        if b and not a:
            won.append(where)
        elif a and not b:
            lost.append(where)

    n = len(pairs)
    result = verdict(len(won), len(lost), n, max_drop, unknown)
    sides = []
    for side in (0, 1):
        names = list(dict.fromkeys(ep["runs"][side].get("name") for ep in episodes))
        if len(names) > 1:
            notes.append(
                f"The {('baseline', 'candidate')[side]} runs have {len(names)} different names "
                f"({', '.join(map(repr, names[:4]))}). Check that they are one policy."
            )
        count = sum(pair[side] for pair in pairs)
        low, high = wilson(count / n, n) if n else (None, None)
        sides.append({
            "name": names[0], "successes": count, "n": n,
            "rate": count / n if n else None, "low": low, "high": high,
        })
    low, high = change_range(len(won), len(lost), n) if n else (None, None)
    more = None
    if result == "inconclusive" and not unknown:
        more = more_episodes(len(won), len(lost), n, max_drop)
    return {
        "verdict": result,
        "exit_code": EXIT[result],
        "max_success_drop": max_drop,
        "confidence": CONFIDENCE,
        "method": "Tango score interval for paired success or failure",
        "episodes": len(episodes),
        "baseline": sides[0],
        "candidate": sides[1],
        "change": {"value": (len(won) - len(lost)) / n if n else None, "low": low, "high": high},
        "won": won,
        "lost": lost,
        "unknown": unclear,
        "more_episodes": more,
        "notes": notes,
    }


def _percent(value):
    return f"{100 * value:.0f}%"


def terminal(summary):
    base, new, change = summary["baseline"], summary["candidate"], summary["change"]
    n, allowed = base["n"], f"{100 * summary['max_success_drop']:g}"
    points = f"{allowed} point" + "s" * (allowed != "1")
    lines = []
    for role, side in (("baseline", base), ("candidate", new)):
        if n:
            lines.append(
                f"{role:9} {side['name']}: {side['successes']} of {n} succeeded, {_percent(side['rate'])} "
                f"(95% range {_percent(side['low'])} to {_percent(side['high'])})"
            )
        else:
            lines.append(f"{role:9} {side['name']}: no episode with a known result for both runs")
    if n:
        lines.append(
            f"change    {100 * change['value']:+.0f} points (95% range {100 * change['low']:+.0f} to "
            f"{100 * change['high']:+.0f}). Candidate won {len(summary['won'])} episode(s) the baseline failed "
            f"and lost {len(summary['lost'])}."
        )
    unknown = len(summary["unknown"])
    if unknown:
        seeds = ", ".join(str(item["seed"]) for item in summary["unknown"][:12])
        lines.append(
            f"unknown   {unknown} of {summary['episodes']} episode(s) don't say whether both runs succeeded "
            f"(seed(s): {seeds}{', ...' if unknown > 12 else ''}). Label them with `policydiff import --outcomes`."
        )
    said = {
        "acceptable": f"ACCEPTABLE: any drop in success rate is smaller than the {points} allowed.",
        "worse": f"WORSE: the success rate dropped by more than the {points} allowed.",
        "inconclusive": f"NOT ENOUGH EVIDENCE to say whether the drop is within {points}.",
    }[summary["verdict"]]
    lines.append(said)
    if summary["more_episodes"]:
        lines.append(
            f"About {summary['more_episodes']} more episode(s) would settle it, if they look like these. "
            "This is a rough lower guess."
        )
    elif summary["verdict"] == "inconclusive" and not unknown and n:
        lines.append("The drop seen is about the limit itself, so more episodes may not settle it.")
    lines += [f"note: {note}" for note in summary["notes"]]
    return "\n".join(lines)
