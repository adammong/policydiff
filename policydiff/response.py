"""Command response: what a policy does for each command it is given.

Tracking error on one episode hides dead zones. A walking policy can follow 0.3 m/s well and
ignore 0.1 m/s completely. `policydiff response` reads paired episodes recorded at different
constant commands, and plots what each policy did against what it was asked to do.
"""

from __future__ import annotations

import html as _html
import json
import math
from pathlib import Path

RESPONDS = 0.25  # a run responds when it reaches this fraction of the command


def _window(values, dt, settle):
    """Frames where the final command has been held for at least `settle` seconds."""
    start = len(values) - 1
    while start and values[start - 1] == values[-1]:
        start -= 1
    return start + round(settle / dt)


def _side(points):
    return {
        "runs": len(points),
        "failed": sum(p is None for p in points),
        **({"mean": sum(ok) / len(ok), "min": min(ok), "max": max(ok)}
           if (ok := [p for p in points if p is not None])
           else {"mean": None, "min": None, "max": None}),
    }


def response(episodes, command, measured, *, settle=1.0, responds=RESPONDS):
    """Average `measured` against a constant `command` for both runs of each episode.

    Each run gives one point: the mean of `measured` once its final command has been held for
    `settle` seconds. Runs whose outcome is a failure, such as a fall, are counted but not
    averaged. Episodes are grouped by command.
    """
    from .scan import succeeded

    if not math.isfinite(settle) or settle < 0:
        raise ValueError("--settle must be finite and nonnegative")
    if not 0 < responds <= 1:
        raise ValueError("--responds must be in (0, 1]")
    names, groups = None, {}
    for ep in episodes:
        label = f"{ep.get('task')} seed {ep.get('seed')}"
        states = ep.get("signals", [[], []])[0]
        for name in (command, measured):
            if name not in states:
                raise ValueError(f"{label} has no state signal {name!r}. It has: {', '.join(states)}")
        pair = tuple(run.get("name", side) for run, side in zip(ep["runs"], "AB"))
        if names is None:
            names = pair
        elif pair != names:
            raise ValueError(f"{label} compares {pair[0]} vs {pair[1]}, not {names[0]} vs {names[1]}")
        c, m = 1 + states.index(command), 1 + states.index(measured)
        given, points = [], []
        for run in ep["runs"]:
            asked = [frame[c] for frame in run["frames"]]
            given.append(round(asked[-1], 6))
            start = _window(asked, ep["dt"], settle)
            if succeeded(run) is False:
                points.append(None)
            elif start >= len(asked):
                raise ValueError(
                    f"{label}: {run.get('name')} holds its last command for less than {settle:g} s"
                )
            else:
                tail = [frame[m] for frame in run["frames"][start:]]
                points.append(sum(tail) / len(tail))
        if given[0] != given[1]:
            raise ValueError(f"{label} gives the two runs different commands: {given[0]:g} and {given[1]:g}")
        groups.setdefault(given[0], ([], []))
        for side, point in zip(groups[given[0]], points):
            side.append(point)
    if not groups:
        raise ValueError("Supply at least one episode")

    rows = []
    for asked in sorted(groups):
        sides = []
        for points in groups[asked]:
            side = _side(points)
            side["responding"] = (
                sum(p is not None and p * math.copysign(1, asked) >= responds * abs(asked) for p in points)
                if asked else None
            )
            sides.append(side)
        rows.append({"command": asked, "a": sides[0], "b": sides[1]})
    summary = {}
    for side in "ab":
        moving = [r for r in rows if r["command"] and r[side]["mean"] is not None]
        first = {}
        for sign, key in ((1, "positive"), (-1, "negative")):
            reached = [abs(r["command"]) for r in rows if r["command"] * sign > 0
                       and 2 * r[side]["responding"] >= r[side]["runs"]]
            first[key] = sign * min(reached) if reached else None
        summary[side] = {
            "mean_error": sum(abs(r[side]["mean"] - r["command"]) for r in moving) / len(moving) if moving else None,
            "responds_from": first,
        }
    return {"command": command, "measured": measured, "settle": settle, "responds": responds,
            "names": list(names), "rows": rows, "summary": summary}


def _num(value, digits=3):
    return "–" if value is None else f"{value:.{digits}f}"


def _from(result, side):
    """Where a policy starts to respond, in words, for the directions that were tested."""
    tested = [k for k, sign in (("negative", -1), ("positive", 1))
              if any(r["command"] * sign > 0 for r in result["rows"])]
    first = result["summary"][side]["responds_from"]
    found = [f"{first[k]:g}" for k in tested if first[k] is not None]
    if not found:
        return "responds to no command"
    missing = [k for k in tested if first[k] is None]
    return f"responds from {' and '.join(found)}" + (f", to no {missing[0]} command" if missing else "")


def terminal(result):
    a, b = result["names"]
    lines = [f"A = {a}", f"B = {b}", f"{result['measured']} for each {result['command']}", "",
             f"{'command':>9}  {'A':>8}  {'B':>8}  {'A responds':>11}  {'B responds':>11}"]
    for r in result["rows"]:
        cells = ["" if r[s]["responding"] is None else f"{r[s]['responding']}/{r[s]['runs']}" for s in "ab"]
        lines.append(f"{r['command']:>9g}  {_num(r['a']['mean']):>8}  {_num(r['b']['mean']):>8}"
                     f"  {cells[0]:>11}  {cells[1]:>11}")
    lines.append("")
    for side, name in zip("ab", (a, b)):
        failed = sum(r[side]["failed"] for r in result["rows"])
        lines.append(f"{name}: {_from(result, side)}, mean error "
                     f"{_num(result['summary'][side]['mean_error'])}"
                     + (f", {failed} failed run(s) left out of the averages" if failed else ""))
    return "\n".join(lines)


CSS = """
.pd-response{--a:#2a78d6;--b:#eb6834;--line:#8886;--soft:#777;margin:0 0 28px;font-variant-numeric:tabular-nums}
@media(prefers-color-scheme:dark){.pd-response{--a:#3987e5;--b:#d95926;--soft:#aaa}}
.pd-response h2{font-size:16px;margin:0 0 4px}.pd-response p{margin:0 0 8px;color:var(--soft)}
.pd-response svg{width:100%;height:auto;display:block;font-size:12px}
.pd-response text{fill:currentColor}.pd-response .tick{fill:var(--soft)}
.pd-response .a{--c:var(--a)}.pd-response .b{--c:var(--b)}
.pd-response path.a,.pd-response path.b{fill:none;stroke:var(--c);stroke-width:2}
.pd-response line.a,.pd-response line.b{stroke:var(--c);stroke-width:1.5}
.pd-response circle.a,.pd-response circle.b{fill:var(--c)}
.pd-response .hit{fill:transparent}.pd-response .hit:hover{fill:#8883}
.pd-response .key{display:flex;flex-wrap:wrap;gap:4px 18px;margin:0 0 6px}
.pd-response .key i{display:inline-block;width:10px;height:10px;border-radius:5px;background:var(--c);margin-right:6px}
.pd-response .key i.ideal{height:0;width:18px;border-radius:0;background:none;border-top:2px dashed var(--soft);vertical-align:4px}
.pd-response table{border-collapse:collapse;font-size:13px}.pd-response td,.pd-response th{padding:3px 12px 3px 0;text-align:right}
"""


def _ticks(low, high):
    raw = (high - low) / 5
    base = 10 ** math.floor(math.log10(raw))
    step = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= raw - 1e-12)
    first = math.ceil(low / step - 1e-9)
    return [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]


def chart(result, title=None):
    """One response map as an HTML section. Page styles are in `CSS`."""
    esc = _html.escape
    a, b = result["names"]
    rows = result["rows"]
    xs = [r["command"] for r in rows]
    ys = [v for r in rows for s in "ab" for v in (r[s]["min"], r[s]["max"]) if v is not None]
    low, high = min(xs + ys + [0]), max(xs + ys + [0])
    pad = (high - low) * 0.05 or 1
    low, high = low - pad, high + pad
    xlow, xhigh = min(xs + [0]), max(xs + [0])
    xpad = (xhigh - xlow) * 0.05 or 1
    xlow, xhigh = xlow - xpad, xhigh + xpad
    width, height, left, top, right, bottom = 700, 340, 52, 10, 12, 42

    def x(v):
        return left + (v - xlow) / (xhigh - xlow) * (width - left - right)

    def y(v):
        return height - bottom - (v - low) / (high - low) * (height - top - bottom)

    svg = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="'
           f'{esc(result["measured"])} against {esc(result["command"])}">']
    for v in _ticks(low, high):
        svg.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)" '
                   f'stroke-width="{1 if abs(v) < 1e-12 else .5}"/><text class="tick" x="{left - 8}" y="{y(v) + 4:.1f}" '
                   f'text-anchor="end">{v:.4g}</text>')
    for v in _ticks(xlow, xhigh):
        svg.append(f'<text class="tick" x="{x(v):.1f}" y="{height - bottom + 18}" text-anchor="middle">{v:.4g}</text>')
    svg.append(f'<text class="tick" x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle">'
               f'Asked for: {esc(result["command"])}</text>')
    svg.append(f'<line x1="{x(min(xs)):.1f}" y1="{y(min(xs)):.1f}" x2="{x(max(xs)):.1f}" y2="{y(max(xs)):.1f}" '
               'stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="5 4"/>')
    for s in "ab":
        got = [(r["command"], r[s]) for r in rows if r[s]["mean"] is not None]
        svg += [f'<line class="{s}" x1="{x(c):.1f}" x2="{x(c):.1f}" y1="{y(v["min"]):.1f}" y2="{y(v["max"]):.1f}"/>'
                for c, v in got]
        if got:
            svg.append(f'<path class="{s}" d="M' + "L".join(f'{x(c):.1f} {y(v["mean"]):.1f}' for c, v in got) + '"/>')
        svg += [f'<circle class="{s}" cx="{x(c):.1f}" cy="{y(v["mean"]):.1f}" r="4"/>' for c, v in got]
    gap = min([x(q) - x(p) for p, q in zip(xs, xs[1:])] or [40])
    for r in rows:
        tip = f'Asked for {r["command"]:g}' + "".join(
            f'\n{n}: {_num(r[s]["mean"])}' + (f' ({r[s]["responding"]} of {r[s]["runs"]} responded)' if r["command"] else "")
            for s, n in zip("ab", (a, b)))
        svg.append(f'<rect class="hit" x="{x(r["command"]) - gap / 2:.1f}" y="{top}" width="{gap:.1f}" '
                   f'height="{height - top - bottom}"><title>{esc(tip)}</title></rect>')
    svg.append("</svg>")
    table = "".join(
        f'<tr><td>{r["command"]:g}</td>' + "".join(
            f'<td>{_num(r[s]["mean"])}</td><td>'
            f'{"–" if r[s]["responding"] is None else "%d/%d" % (r[s]["responding"], r[s]["runs"])}</td>'
            for s in "ab") + "</tr>" for r in rows)
    return (
        f'<section class="pd-response"><h2>{esc(title or result["measured"])}</h2>'
        f'<div class="key"><span class="a"><i></i>{esc(a)}: {esc(_from(result, "a"))}</span>'
        f'<span class="b"><i></i>{esc(b)}: {esc(_from(result, "b"))}</span>'
        '<span><i class="ideal"></i>exactly as asked</span></div>'
        + "".join(svg)
        + f'<details><summary>Table</summary><table><tr><th>Asked for</th><th>{esc(a)}</th><th>responds</th>'
        f'<th>{esc(b)}</th><th>responds</th></tr>{table}</table></details></section>'
    )


def page(body, title):
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"<title>{_html.escape(title)}</title><style>:root{{color-scheme:light dark}}"
        "body{font:14px/1.5 system-ui,sans-serif;max-width:760px;margin:24px auto;padding:0 16px}"
        f"{CSS}</style>{body}</html>"
    )


def register(cmd):
    p = cmd.add_parser("response", help="Plot what each policy does for each command it is given")
    p.add_argument("inputs", nargs="+", type=Path, help="Paired recordings, or folders of them, at different commands")
    p.add_argument("--command", required=True, dest="command_signal", help="State signal holding the command")
    p.add_argument("--measured", required=True, help="State signal that should follow it, in the same unit")
    p.add_argument("--settle", type=float, default=1.0,
                   help="Seconds to skip after the last command change (default 1)")
    p.add_argument("--responds", type=float, default=RESPONDS,
                   help="Fraction of the command a run must reach to count as responding (default 0.25)")
    p.add_argument("--json", action="store_true", help="Machine-readable output")
    p.add_argument("--html", type=Path, help="Save the chart as a standalone page")


def run(args):
    from .cli import read
    from .scan import discover

    episodes = (ep for path in discover(args.inputs) for ep in read(path))
    result = response(episodes, args.command_signal, args.measured, settle=args.settle, responds=args.responds)
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else terminal(result))
    if args.html:
        args.html.write_text(page(chart(result), "Command response"), encoding="utf8")
        if not args.json:
            print(f"\nWrote {args.html}")
    return 0
