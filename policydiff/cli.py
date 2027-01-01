import argparse
import gzip
import importlib.metadata
import json
import math
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .artifacts import check, episode_has_rewards, read_json
from . import coverage
from .geometry import bind_recordings

ROOT = Path(__file__).parent


def _parse_pyproject_version(text):
    in_project = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            in_project = re.fullmatch(r"\[\s*project\s*\]", line) is not None
            continue
        if in_project:
            match = re.match(r'^version\s*=\s*["\']([^"\']+)["\']$', line)
            if match:
                return match.group(1)
    return None


def _read_pyproject_version(pyproject=None):
    path = Path(pyproject) if pyproject is not None else ROOT.parent / "pyproject.toml"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf8")
    except OSError:
        return None
    try:
        import tomllib
    except ImportError:
        return _parse_pyproject_version(text)
    try:
        data = tomllib.loads(text)
    except ValueError:
        return None
    version = data.get("project", {}).get("version")
    return version if isinstance(version, str) else None


def get_version():
    try:
        return importlib.metadata.version("policydiff")
    except importlib.metadata.PackageNotFoundError:
        return _read_pyproject_version() or "0.0.0+unknown"


__version__ = get_version()


def read(path):
    if path is not None and not str(path).strip():
        raise ValueError("Recording path is empty")
    data = read_json(ROOT / "episodes.json" if path is None else path)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("Expected an episode object or nonempty list of episodes")
    errors = [issue for issue in check(data) if issue.severity == "error"]
    if errors:
        issue = errors[0]
        location = f" {issue.location}" if issue.location else ""
        message = f"[{issue.code}]{location}: {issue.message}"
        if len(errors) > 1:
            message += f" (and {len(errors) - 1} more error(s))"
        raise ValueError(message)
    for ep in data:
        if len(ep["runs"]) != 2:
            raise ValueError("Expected paired runs at a shared positive timestep")
    return data


def report(path=None, tolerance=0):
    """Return paired regression records, assuming higher rewards are better."""
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("Tolerance must be finite and nonnegative")
    from .diff import score_delta

    result = []
    for ep in read(path):
        a, b = ep["runs"]
        scored = episode_has_rewards(ep)
        if scored:
            delta = score_delta(a["score"], b["score"])
            regression = delta < -tolerance
            status = "regression" if regression else "pass"
        else:
            delta = None
            regression = False
            status = "unscored"
        result.append(
            {
                "seed": ep["seed"],
                "baseline": a["name"],
                "candidate": b["name"],
                "scored": scored,
                "delta": delta,
                "regression": regression,
                "status": status,
                "duration_delta": round(
                    (len(b["frames"]) - len(a["frames"])) * ep["dt"], 8
                ),
            }
        )
    return result


def render(path=None, *, episodes=None, demos=True):
    if not demos and episodes == "arm":
        raise ValueError("Cannot select --arm when demos are disabled")
    html = (ROOT / "index.html").read_text(encoding="utf8")
    js = (ROOT / "app.js").read_text(encoding="utf8")
    vendor = (ROOT / "three.min.js").read_text(encoding="utf8")
    license_text = (ROOT / "three-LICENSE.txt").read_text(encoding="utf8")
    viewer = (ROOT / "viewer3d.js").read_text(encoding="utf8")
    js = (
        "/*"
        + license_text
        + "*/\n"
        + vendor
        + "\n;"
        + js.replace("// MODEL_VIEW", viewer)
    )
    extra = (
        json.dumps(episodes if episodes is not None else read(path), allow_nan=False)
        if path or episodes is not None
        else "null"
    )
    if demos:
        demo = (ROOT / "episodes.json").read_text(encoding="utf8")
        arm = gzip.decompress((ROOT / "arm.json.gz").read_bytes()).decode()
        payload = (
            demo
            + ";const armDemo="
            + arm.replace("<", r"\u003c")
            + ";const initial="
            + ("armDemo" if episodes == "arm" else extra.replace("<", r"\u003c"))
        )
    else:
        payload = "null;const armDemo=null;const initial=" + extra.replace(
            "<", r"\u003c"
        )
    return html.replace(
        '<script src="app.js"></script>', "<script>" + js + "</script>"
    ).replace("DATA_HERE", payload, 1)


def render_comparison(inputs, *, classic=False):
    """Build a self-contained comparison from paired or separate recordings."""
    from .artifacts import discover, paired

    if len(inputs) > 2:
        raise ValueError("Provide one paired recording or two single-run traces")
    paths = []
    for source in inputs:
        trace = discover(source, {"trace"}).get("trace")
        if not trace:
            raise ValueError(f"Expected a recording in {source}")
        paths.append(trace)
    return render_episodes(paired(paths) if paths else read(None), classic=classic)


def render_episodes(episodes, *, classic=False):
    """Build the comparison page from paired episodes already in memory."""
    if any(
        ep.get("model")
        or any(r.get("skeleton") or r.get("motion") for r in ep["runs"])
        for ep in episodes
    ):
        # Preserve mesh rendering and joint heatmaps for articulated recordings.
        return render(episodes=episodes, demos=False)
    from .milestones import detect, resolve_signal

    for episode in episodes:
        episode.pop("gripperEvents", None)
        signal = resolve_signal(episode) if "signals" in episode else None
        if signal:
            _, name, column = signal
            runs = episode["runs"]
            values = [[row[column] for row in run["frames"]] for run in runs]
            events = detect(values, episode["dt"], name)
            episode["gripperEvents"] = [
                {"row": event["row"], "run": i, "label": event["label"], "column": column}
                for i, switches in enumerate(events)
                for event in switches
            ]
    payload = json.dumps(episodes, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    classic_attr = " data-classic" if classic else ""
    css = (ROOT / "compare.css").read_text(encoding="utf8")
    js = (ROOT / "compare.js").read_text(encoding="utf8")
    notices = (ROOT / "compare-LICENSE.txt").read_text(encoding="utf8")
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta name="color-scheme" content="dark"><title>PolicyDiff · Compare</title><style>{css}</style>'
        f'<div id="root"{classic_attr}></div>'
        f'<script type="application/json" id="recordings">{payload}</script>'
        f'<script>{js}</script><!--{notices}--></html>'
    )


# Demos a split-asset site lazily loads. Hopper and UR5e are also inlined by render();
# the larger humanoid, quadruped and bimanual demos ship only with export-site.
SITE_DEMOS = {
    "demo": "episodes.json",
    "arm": "arm.json.gz",
    "humanoid": "humanoid.json.gz",
    "quadruped": "quadruped.json.gz",
    "bimanual": "bimanual.json.gz",
}


def render_site(out_dir, *, path=None, episodes=None, demos=True):
    if not demos and episodes == "arm":
        raise ValueError("Cannot select --arm when demos are disabled")
    initial_data = None
    if episodes != "arm" and (path or episodes is not None):
        initial_data = episodes if episodes is not None else read(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("app.js", "three.min.js", "three-LICENSE.txt", "viewer3d.js"):
        (out / name).write_bytes((ROOT / name).read_bytes())
    sources = {}
    if demos:
        for kind, name in SITE_DEMOS.items():
            (out / name).write_bytes((ROOT / name).read_bytes())
            sources[kind] = name
    if episodes == "arm":
        sources["initial"] = "arm"
    elif initial_data is not None:
        (out / "initial.json").write_text(
            json.dumps(initial_data, allow_nan=False), encoding="utf8"
        )
        sources["initial"] = "initial.json"
    html = (ROOT / "index.html").read_text(encoding="utf8")
    sources_js = json.dumps(sources).replace("<", r"\u003c")
    demo_site = demos and not path and episodes is None
    picker = ""
    if demo_site:
        for name in ("compare.css", "compare.js", "compare-LICENSE.txt"):
            (out / name).write_bytes((ROOT / name).read_bytes())
        template = (ROOT / "site.html").read_text(encoding="utf8")
        (out / "index.html").write_text(
            template.replace("DEMO_SOURCES", sources_js), encoding="utf8"
        )
        picker = (
            'const selectedDemo=new URLSearchParams(location.search).get("demo");'
            'if(Object.hasOwn(sources,selectedDemo))sources.initial=selectedDemo;'
        )
    scripts = (
        f"<script>const demo=null,armDemo=null,initial=null,sources={sources_js};{picker}</script>"
        '<script src="three.min.js"></script>'
        '<script src="viewer3d.js"></script>'
        '<script src="app.js"></script>'
    )
    (out / ("classic.html" if demo_site else "index.html")).write_text(
        html.replace(
            '<script>const demo=DATA_HERE;</script><script src="app.js"></script>',
            scripts,
            1,
        ),
        encoding="utf8",
    )
    return out


def _viewer_handler(html, classic=False):
    content = html.encode()

    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            home = url.path in ("/", "/index.html")
            if classic and (url.path == "/classic" or (home and "url" in parse_qs(url.query))):
                page = render().encode()
            elif home:
                page = content
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    return Viewer


def serve(html, port, launch, *, classic=False):
    with ThreadingHTTPServer(("127.0.0.1", port), _viewer_handler(html, classic)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"PolicyDiff at {url} (Ctrl+C to stop)", flush=True)
        if launch:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def _fraction(text):
    try:
        return float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a fraction such as 0.1 or 10%, got {text!r}") from None


def check_success(args):
    """`check --max-success-drop`: JSON on stdout, the same in words on stderr."""
    from . import success_gate

    # The return check runs alongside only when asked for: at its default of 0 it fails equal policies.
    rows = None if args.tolerance is None else report(args.file, args.tolerance)
    episodes = read(args.file)
    summary = success_gate.gate(
        episodes, args.max_success_drop,
        success_score=args.success_score, success_outcomes=args.success_outcome,
    )
    code = summary.pop("exit_code")
    if rows is not None:
        if any(r["regression"] for r in rows):
            code = 1
        elif any(not r["scored"] for r in rows):
            code = code or 2
    code, required = requirements(args, episodes, code, args.success_outcome)
    extra = {"required": required} if required else {}
    result = {"exit_code": code, "success": summary, "returns": rows, **extra}
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.stdout.flush()
    print(success_gate.terminal(summary), file=sys.stderr)
    if rows is not None:
        regressed = sum(r["regression"] for r in rows)
        unscored = sum(not r["scored"] for r in rows)
        print(
            f"returns   {regressed} of {len(rows)} episode(s) dropped by more than {args.tolerance:g}"
            + (f", {unscored} without rewards" if unscored else ""),
            file=sys.stderr,
        )
    print_requirements(args, episodes, required, args.success_outcome)
    return code


def requirements(args, episodes, code, success_outcomes=()):
    """Apply `check`'s opt-in requirements to its exit code. A failure (1) outranks a gap (2)."""
    required = {}
    if args.expect_seeds or args.min_episodes is not None:
        required["missing"] = coverage.missing(episodes, args.expect_seeds or None, args.min_episodes)
        if required["missing"]:
            code = code or 2
    if args.duration_drop is not None:
        short = coverage.too_short(episodes, args.duration_drop, success_outcomes)
        required["too_short"] = [{"task": ep.get("task"), "seed": ep["seed"]} for ep, *_ in short]
        if short:
            code = 1
    return code, required


def print_requirements(args, episodes, required, success_outcomes=()):
    warning = coverage.early_warning(episodes, success_outcomes)
    if warning:
        tip = "" if args.duration_drop is not None else " Use --duration-drop SECONDS to fail on it."
        print(warning + tip, file=sys.stderr)
    if required.get("too_short"):
        short = coverage.too_short(episodes, args.duration_drop, success_outcomes)
        print(f"FAIL: {coverage.describe_short(short, args.duration_drop)}", file=sys.stderr)
    for problem in required.get("missing", ()):
        print(f"INCOMPLETE: {problem}", file=sys.stderr)


def pairs(items, separator, flag):
    out = {}
    for item in items:
        name, sep, value = item.partition(separator)
        if not sep or not name:
            raise ValueError(f"{flag} expects NAME{separator}VALUE, got {item!r}")
        out[name] = value
    return out


def playground(args):
    from mujoco_playground import registry

    from .mjx import compare_playground, load_brax_policy

    env = registry.load(args.env)
    names = args.names or [args.a.resolve().parent.name or "A", args.b.resolve().parent.name or "B"]
    if names[0] == names[1]:
        names = [f"A ({names[0]})", f"B ({names[1]})"]
    episodes = compare_playground(
        env,
        load_brax_policy(args.a, args.algo),
        load_brax_policy(args.b, args.algo),
        args.output,
        args.seeds,
        steps=args.steps,
        names=names,
        task=args.env,
        observations=args.observations,
        attach=not args.no_model,
    )
    for ep in episodes:
        a, b = ep["runs"]
        print(f"seed {ep['seed']}: {a['name']} {a['score']:.3f} ({len(a['frames'])} steps)"
              f" vs {b['name']} {b['score']:.3f} ({len(b['frames'])} steps)")
    print(f"Wrote {args.output}. Open it with: policydiff serve {args.output}")
    return 0


def replay_command(args):
    from .recorder import episode as make_episode, save_episodes
    from .simreal import format_lag, lag, parse_view, replay

    if args.camera and args.view:
        raise ValueError("Choose --camera or --view")
    if (args.camera or args.view) and not args.images:
        raise ValueError("--camera and --view require --images")
    try:
        size = tuple(int(v) for v in args.image_size.lower().split("x"))
    except ValueError:
        size = ()
    if len(size) != 2 or min(size) < 16:
        raise ValueError("--image-size takes WIDTHxHEIGHT, e.g. 400x300")
    eps = read(args.input)
    if args.episode is not None:
        if not 0 <= args.episode < len(eps):
            raise ValueError(f"--episode must be between 0 and {len(eps) - 1}")
        eps = [eps[args.episode]]
    out = []
    for ep in eps:
        if not 0 <= args.run < len(ep["runs"]):
            raise ValueError(f"--run must be between 0 and {len(ep['runs']) - 1}")
        sim, real = replay(
            ep,
            args.model,
            run=args.run,
            units=args.units,
            flip=args.flip,
            joints=args.joints,
            images=args.images,
            camera=args.camera,
            view=parse_view(args.view) if args.view else None,
            image_size=size,
            name=args.name,
        )
        paired = make_episode(sim, real, dt=ep["dt"], seed=ep["seed"], task=ep.get("task", "Robot"))
        out.append(paired)
        print(f"{paired['task']} seed {paired['seed']}: {sim.name} vs {real.name}, {len(sim.frames)} steps")
        try:
            print("\n".join(format_lag(lag(paired, max_shift=args.max_shift))))
        except ValueError as exc:
            print(f"  lag not estimated: {exc}")
    save_episodes(args.output, out)
    print(f"Wrote {args.output}. Open it with: policydiff compare {args.output}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Compare two robot policy recordings")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {get_version()}"
    )
    cmd = parser.add_subparsers(dest="command")
    from . import (
        diff,
        importer,
        parity,
        policy_info,
        rank,
        response,
        revisions,
        scan,
        video,
    )

    diff.register(cmd)
    scan.register(cmd)
    rank.register(cmd)
    response.register(cmd)
    importer.register(cmd)
    parity.register(cmd)
    policy_info.register(cmd)
    revisions.register(cmd)
    video.register(cmd)
    compare = cmd.add_parser("compare", help="Explore paired recordings in the React viewer")
    compare.add_argument("inputs", nargs="*", type=Path)
    compare.add_argument("--html", type=Path, help="Save an offline comparison instead of serving")
    compare.add_argument("--port", type=int, default=8765)
    compare.add_argument("--no-browser", action="store_true")
    view = cmd.add_parser("serve", help="Start the viewer with optional paired JSON")
    view.add_argument("file", nargs="?")
    view.add_argument("--arm", action="store_true", help="Open the UR5e mesh demo")
    view.add_argument("--port", type=int, default=8765)
    view.add_argument("--no-browser", action="store_true")
    export = cmd.add_parser("export", help="Write a standalone HTML viewer")
    export.add_argument("output")
    export.add_argument("--file")
    export.add_argument("--arm", action="store_true")
    export.add_argument(
        "--no-demos", action="store_true", help="Skip embedding built-in demos"
    )
    site = cmd.add_parser("export-site", help="Write a split-asset viewer directory")
    site.add_argument("output", metavar="DIR")
    site.add_argument("file", nargs="?")
    site.add_argument("--file", dest="file_opt", help=argparse.SUPPRESS)
    site.add_argument("--arm", action="store_true", help="Open the UR5e mesh demo")
    site.add_argument("--no-demos", action="store_true", help="Skip built-in demos")
    for target in (view, export, site):
        target.add_argument(
            "--model",
            type=Path,
            help="Local MJCF/URDF/xacro/SDF/USD with joint names matching state columns",
        )
        target.add_argument(
            "--action-unit", help="Unit of corresponding named joint commands"
        )
        target.add_argument(
            "--package",
            action="append",
            default=[],
            metavar="NAME=DIR",
            help="ROS package or Gazebo model directory for package://, model:// and $(find NAME)",
        )
        target.add_argument(
            "--xacro-arg",
            action="append",
            default=[],
            metavar="NAME:=VALUE",
            help="Argument for a .xacro model",
        )
    check = cmd.add_parser(
        "check",
        help="Exit 1 for paired reward or success regressions, 2 for unscored or undecided results",
    )
    check.add_argument("file", nargs="?", help="Paired recording to check")
    check.add_argument("--demo", action="store_true", help="Check the bundled Hopper demo")
    check.add_argument(
        "--tolerance", type=float,
        help="Largest allowed drop in each episode's return (default 0, or no return check with --max-success-drop)",
    )
    check.add_argument(
        "--max-success-drop", type=_fraction, metavar="DROP",
        help="Gate on success rate instead: the largest acceptable drop, such as 0.1 or 10%%",
    )
    check.add_argument(
        "--success-score", type=float,
        help="With --max-success-drop, count a run as successful when its total reward reaches this value",
    )
    check.add_argument(
        "--success-outcome", action="append", default=[], metavar="TEXT",
        help="With --max-success-drop, count only runs with this exact outcome as successful (repeat for more)",
    )
    check.add_argument(
        "--expect-seeds", action="append", metavar="SEEDS",
        help="Exit 2 unless every task has these seeds, such as 0-9 or 1,4,7",
    )
    check.add_argument("--min-episodes", type=int, metavar="N", help="Exit 2 with fewer than N episodes")
    check.add_argument(
        "--duration-drop", type=float, metavar="SECONDS",
        help="Exit 1 if a candidate run that did not succeed is shorter than the baseline by more than this",
    )
    sim = cmd.add_parser("evaluate", help="Run the two pinned Hopper actors")
    sim.add_argument("output")
    sim.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 19, 23, 88, 101])
    sim.add_argument("--reverse", action="store_true")
    vla = cmd.add_parser(
        "vla", help="Run two LeRobot policies (e.g. VLAs from Hugging Face) side by side in sim"
    )
    vla.add_argument("policy_a", help="Hugging Face repo id or local checkpoint folder")
    vla.add_argument("policy_b")
    vla.add_argument("output", help="Paired recording to write, e.g. pair.json")
    vla.add_argument("--env", default="libero", help="LeRobot env type (libero, metaworld, ...)")
    vla.add_argument("--task", default="libero_spatial", help="Suite or task for that env")
    vla.add_argument("--task-ids", nargs="*", type=int, default=[0])
    vla.add_argument("--episodes", type=int, default=1, help="Episodes per task")
    vla.add_argument("--seed", type=int, default=0)
    vla.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    vla.add_argument("--max-steps", type=int)
    vla.add_argument("--image-size", type=int, default=224, help="0 records no frames")
    vla.add_argument("--names", nargs=2, metavar=("A", "B"))
    vla.add_argument(
        "--rename",
        action="append",
        metavar="SIM_KEY=POLICY_KEY",
        help="Map simulator observation keys to checkpoint keys (default: match cameras)",
    )
    vla.add_argument("--open", action="store_true", help="Open the viewer afterwards")
    pg = cmd.add_parser(
        "playground", help="Run two Brax checkpoints in a MuJoCo Playground env"
    )
    pg.add_argument("env", help="Playground environment name, e.g. Go1JoystickFlatTerrain")
    pg.add_argument("a", type=Path, help="Checkpoint step folder for policy A")
    pg.add_argument("b", type=Path, help="Checkpoint step folder for policy B")
    pg.add_argument("output", type=Path)
    pg.add_argument("--seeds", nargs="+", type=int, default=[0])
    pg.add_argument("--steps", type=int, help="Defaults to the env episode length")
    pg.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    pg.add_argument("--names", nargs=2, default=None, metavar=("A", "B"))
    pg.add_argument("--observations", action="store_true", help="Also record observations")
    pg.add_argument("--no-model", action="store_true", help="Skip 3D geometry")
    conv = cmd.add_parser(
        "convert",
        help="Convert streaming .pdrec.jsonl[.gz] recording(s) to .json or .json.gz",
    )
    conv.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Input recording and output JSON(.gz), or two inputs and output JSON(.gz)",
    )
    tab = cmd.add_parser(
        "tabular", help="Convert CSV or Parquet logs to PolicyDiff JSON"
    )
    tab.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Input CSV/Parquet and output JSON (or two inputs and output JSON; or pass -o/--output)",
    )
    tab.add_argument(
        "-o", "--output", type=Path, help="Output PolicyDiff JSON file"
    )
    tab.add_argument("--time", required=True, metavar="COL", help="Timestamp column name")
    tab.add_argument(
        "--state",
        required=True,
        action="append",
        metavar="COLS",
        help="State column names or globs (comma-separated or repeated)",
    )
    tab.add_argument(
        "--action",
        required=True,
        action="append",
        metavar="COLS",
        help="Action column names or globs (comma-separated or repeated)",
    )
    tab.add_argument("--reward", metavar="COL", help="Optional reward column name")
    tab.add_argument("--episode", metavar="COL", help="Optional episode grouping column")
    tab.add_argument("--seed", metavar="COL", help="Optional integer seed column")
    tab.add_argument(
        "--dt",
        type=float,
        help="Target sample interval in seconds (resamples onto uniform grid)",
    )
    tab.add_argument(
        "--resample-irregular",
        action="store_true",
        help="Resample irregular timestamps onto a uniform interval (shared A+B median grid when pairing two inputs)",
    )
    tab.add_argument(
        "--time-unit",
        choices=["s", "ms", "us", "ns"],
        default="s",
        help="Timestamp column unit (default: s)",
    )
    tab.add_argument(
        "--fps",
        type=float,
        help="Nominal sampling rate in Hz; snaps near-matching dt to 1/fps",
    )
    tab.add_argument(
        "--dt-tol",
        type=float,
        help="Relative tolerance for dt matching and 1/fps snapping (default: 1e-5, abs_tol=min(1e-9, dt_tol))",
    )
    tab.add_argument(
        "--nan-policy",
        choices=["error", "drop", "ffill"],
        default=None,
        help="How to handle non-finite values in numeric columns (default: error)",
    )
    tab.add_argument(
        "--drop-nan",
        action="store_true",
        help="Shorthand for --nan-policy drop",
    )
    tab.add_argument(
        "--ffill-nan",
        action="store_true",
        help="Shorthand for --nan-policy ffill (forward-fill within each episode)",
    )
    tab.add_argument(
        "--clock",
        choices=["relative", "shared"],
        default="relative",
        help=(
            "Clock alignment when pairing two inputs: 'relative' pairs from each run's "
            "first sample (default), 'shared' aligns onto the overlapping absolute time window"
        ),
    )
    tab.add_argument(
        "--format",
        choices=["csv", "parquet"],
        help="Explicit input format (default: infer from extension)",
    )
    tab.add_argument(
        "--delimiter",
        help="CSV field delimiter (default: ',' for .csv, tab for .tsv)",
    )
    tab.add_argument("--task", default="Robot", help="Task name stored in the output")
    tab.add_argument(
        "--name",
        action="append",
        dest="names",
        metavar="NAME",
        help="Run name (repeat twice when pairing two inputs)",
    )
    tab.add_argument(
        "--source", default="Hardware", help="Run source label (default: Hardware)"
    )
    rp = cmd.add_parser(
        "replay",
        help="Replay a hardware recording's commands in MuJoCo and pair sim with real",
    )
    rp.add_argument("input", type=Path, help="Recording with joint positions and commands")
    rp.add_argument("--model", required=True, type=Path, help="MJCF scene with position actuators")
    rp.add_argument("-o", "--output", required=True, type=Path, help="Paired sim/real recording to write")
    rp.add_argument("--run", type=int, default=0, help="Run index to replay in each episode (default 0)")
    rp.add_argument("--episode", type=int, help="Only replay this episode index")
    rp.add_argument(
        "--units",
        choices=["rad", "deg", "lerobot"],
        default="rad",
        help="Units of the recorded joints. lerobot maps -100..100 (0..100 for grippers) onto model joint ranges",
    )
    rp.add_argument("--flip", action="append", default=[], metavar="SIGNAL", help="Reverse one joint's direction (repeatable)")
    rp.add_argument("--joints", nargs="+", metavar="JOINT", help="Model joints for the state signals, in order")
    rp.add_argument("--images", action="store_true", help="Render a JPEG per frame")
    rp.add_argument("--camera", help="Named model camera for --images")
    rp.add_argument("--view", help="Free camera AZ,EL,DIST[,X,Y,Z] for --images")
    rp.add_argument("--image-size", default="400x300", metavar="WxH")
    rp.add_argument("--name", default="MuJoCo replay", help="Name of the simulated run")
    rp.add_argument("--max-shift", type=int, default=20, metavar="N", help="Largest lag searched, in samples")
    argv = sys.argv[1:]
    if argv[:1] == ["export-site"]:
        args = site.parse_intermixed_args(argv[1:])
        args.command = "export-site"
    else:
        args = parser.parse_args(argv)
    try:
        if args.command is None:
            html = render_comparison([], classic=True)
            serve(html, 8765, True, classic=True)
            return 0
        if args.command == "compare":
            html = render_comparison(args.inputs)
            if args.html:
                args.html.write_text(html, encoding="utf8")
            else:
                serve(html, args.port, not args.no_browser)
            return 0
        if args.command == "test" and args.demo != (args.trace not in (None, Path(""))):
            from .artifacts import DEMO, paired

            warning = coverage.early_warning(paired([DEMO if args.demo else args.trace]))
            if warning:
                print(f"{warning} Set duration_drop in the suite to fail on it.", file=sys.stderr)
        if args.command in ("diff", "doctor", "test"):
            return diff.run(args)
        if args.command == "policies":
            return policy_info.run(args)
        if args.command == "import":
            return importer.run(args)
        if args.command == "scan":
            return scan.run(args)
        if args.command == "response":
            return response.run(args)
        if args.command == "rank":
            return rank.run(args)
        if args.command == "replay":
            return replay_command(args)
        if args.command == "parity":
            return parity.run(args)
        if args.command == "track":
            return revisions.run(args)
        if args.command == "video":
            return video.run(args)
        if args.command == "convert":
            from .recorder import convert_jsonl

            if len(args.paths) not in (2, 3):
                parser.error(
                    "Provide <input> <output> or <input_a> <input_b> <output>"
                )
            sources, out_path = args.paths[:-1], args.paths[-1]
            episodes = convert_jsonl(sources, out_path)
            if len(sources) == 2:
                print(
                    f"Wrote {out_path} ({len(episodes)} paired episode(s)). "
                    f"Open it with: policydiff compare {out_path}"
                )
            else:
                total_frames = sum(
                    len(r["frames"]) for ep in episodes for r in ep["runs"]
                )
                print(
                    f"Wrote {out_path} ({len(episodes)} episode(s), {total_frames} frame(s))."
                )
            return 0
        if args.command == "tabular":
            import warnings as _warnings
            from .tabular import convert_tabular, format_clock_alignment

            if args.output is not None:
                sources, out_path = args.paths, args.output
                if len(sources) not in (1, 2):
                    parser.error("Provide 1 or 2 input files with -o/--output")
            else:
                if len(args.paths) not in (2, 3):
                    parser.error(
                        "Provide <input> <output> or <input_a> <input_b> <output> (or pass -o/--output)"
                    )
                sources, out_path = args.paths[:-1], args.paths[-1]
            ingestion_warnings = []
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                episodes = convert_tabular(
                    sources,
                    out_path,
                    time=args.time,
                    state=args.state,
                    action=args.action,
                    reward=args.reward,
                    episode=args.episode,
                    seed=args.seed,
                    dt=args.dt,
                    resample_irregular=args.resample_irregular,
                    format=args.format,
                    delimiter=args.delimiter,
                    task=args.task,
                    names=args.names,
                    source=args.source,
                    time_unit=args.time_unit,
                    fps=args.fps,
                    dt_tol=args.dt_tol,
                    nan_policy=args.nan_policy,
                    drop_nan=args.drop_nan,
                    ffill_nan=args.ffill_nan,
                    warnings_out=ingestion_warnings,
                    clock=args.clock,
                )
            for item in ingestion_warnings:
                print(f"warning [{item['code']}]: {item['message']}", file=sys.stderr)
            if len(sources) == 2:
                print(
                    f"Wrote {out_path} ({len(episodes)} paired episode(s)). "
                    f"Open it with: policydiff serve {out_path}"
                )
                for ep in episodes:
                    ca = ep.get("clock_alignment")
                    if ca is not None:
                        summary = format_clock_alignment(ca)
                        print(f"  seed {ep['seed']}: {summary}")
                        if ca["mode"] == "relative" and ca["offset_seconds"] != 0:
                            print(
                                f"WARNING: seed {ep['seed']} paired with --clock relative despite "
                                f"differing start times ({ca['origin_a']:.7g} s vs {ca['origin_b']:.7g} s, "
                                f"offset {ca['offset_seconds']:+.7g} s). "
                                "Pass --clock shared to align on overlapping wall time.",
                                file=sys.stderr,
                            )
                    else:
                        t0_a = ep["runs"][0].get("time_origin")
                        t0_b = ep["runs"][1].get("time_origin")
                        if t0_a is not None and t0_b is not None:
                            print(
                                f"  seed {ep['seed']}: clock {args.clock}: "
                                f"start {t0_a:.7g} s vs {t0_b:.7g} s (offset 0 s)"
                            )
            else:
                print(f"Wrote {out_path} ({len(episodes)} episode(s)).")
            return 0
        arm = getattr(args, "arm", False)
        no_demos = getattr(args, "no_demos", False)
        if getattr(args, "file_opt", None):
            if getattr(args, "file", None):
                parser.error("Provide at most one recording file")
            args.file = args.file_opt
        if arm and args.file:
            parser.error("Choose --arm or a recording")
        if arm and no_demos:
            parser.error("Cannot combine --arm and --no-demos")
        selected = "arm" if arm else None
        if args.command == "playground":
            return playground(args)
        if getattr(args, "model", None):
            if not args.file:
                parser.error("--model requires a trace file")
            selected = bind_recordings(
                read(args.file),
                args.model,
                action_unit=args.action_unit,
                packages=pairs(args.package, "=", "--package"),
                xacro_args=pairs(args.xacro_arg, ":=", "--xacro-arg"),
            )
        elif getattr(args, "action_unit", None):
            parser.error("--action-unit requires --model")
        elif getattr(args, "package", None) or getattr(args, "xacro_arg", None):
            parser.error("--package and --xacro-arg require --model")
        if args.command == "check":
            if args.demo and args.file is not None:
                parser.error("Choose a recording or --demo")
            if not args.demo and not (args.file or "").strip():
                # Never gate the bundled demo when an unset variable leaves the path empty.
                parser.error("check needs a recording; pass a file, or --demo for the bundled demo")
            if args.max_success_drop is not None:
                return check_success(args)
            if args.success_score is not None or args.success_outcome:
                parser.error("--success-score and --success-outcome need --max-success-drop")
            rows = report(args.file, 0 if args.tolerance is None else args.tolerance)
            episodes = read(args.file)
            code = int(any(r["regression"] for r in rows))
            if not code and any(not r["scored"] for r in rows):
                code = 2
            code, required = requirements(args, episodes, code)
            print(json.dumps(rows, indent=2, allow_nan=False))
            sys.stdout.flush()
            unscored = [r for r in rows if not r["scored"]]
            if unscored:
                seeds = ", ".join(str(r["seed"]) for r in unscored)
                print(
                    f"Unscored episode(s) missing rewards (seed(s): {seeds}); "
                    "cannot run reward regression check. Record rewards with these runs, or use `policydiff diff`.",
                    file=sys.stderr,
                )
            print_requirements(args, episodes, required)
            return code
        if args.command == "vla":
            from .vla import compare

            if any("=" not in r for r in args.rename or []):
                parser.error("Use --rename SIM_KEY=POLICY_KEY")
            try:
                rows = compare(
                    args.policy_a,
                    args.policy_b,
                    args.output,
                    env=args.env,
                    task=args.task,
                    task_ids=args.task_ids,
                    episodes=args.episodes,
                    seed=args.seed,
                    device=args.device,
                    rename_map=dict(r.split("=", 1) for r in args.rename) if args.rename else None,
                    image_size=args.image_size,
                    max_steps=args.max_steps,
                    names=args.names,
                )
            except ImportError as exc:
                print(exc, file=sys.stderr)
                return 2
            for name, key in (("A", "a"), ("B", "b")):
                wins = sum(r[key] for r in rows)
                print(f"{name}: {wins}/{len(rows)} successful episodes")
            print(f"Wrote {args.output}. Open it with: policydiff serve {args.output}")
            if args.open:
                serve(render(args.output), 8765, True)
            return 0
        if args.command == "evaluate":
            from .evaluate import evaluate

            evaluate(args.output, args.seeds, args.reverse)
        elif args.command == "export":
            Path(args.output).write_text(
                render(args.file, episodes=selected, demos=not no_demos),
                encoding="utf8",
            )
        elif args.command == "export-site":
            render_site(
                args.output,
                path=args.file,
                episodes=selected,
                demos=not no_demos,
            )
        else:
            serve(
                render(getattr(args, "file", None), episodes=selected),
                getattr(args, "port", 8765),
                not getattr(args, "no_browser", False),
            )
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except ImportError as exc:
        msg = str(exc)
        parser.error(msg if "pip install" in msg else f"{msg}. Install the appropriate optional extra.")
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.error(str(exc))
