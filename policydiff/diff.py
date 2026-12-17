"""Pair recordings by task and seed, then compare synchronized samples."""

import json
import math
from html import escape
from pathlib import Path
from statistics import fmean

from .milestones import analyze as analyze_milestones, format_lines as format_milestones
from .artifacts import (
    DEMO,
    Issue,
    check,
    check_pair,
    compare_weights,
    config,
    config_diff,
    discover,
    onnx_interface,
    paired,
    weights,
)

KINDS = {"trace", "config", "weights"}
CONFIG_COMPARE_KEYS = (
    "control_hz",
    "joint_names",
    "observation_dim",
    "action_dim",
    "units",
)
OBS = [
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
]


def signal_stats(ep, observations, same_input, frequency=False):
    a, b = ep["runs"]
    generic = "signals" in ep
    if generic:
        names = ep["signals"][0 if observations else 1]
        start = 1 if observations else 1 + len(ep["signals"][0])
    else:
        names = OBS if observations else ["hip", "knee", "ankle"]
        start = 1 if observations else 12
    if same_input:
        if generic:
            alt = ep.get("same_input")
            if (
                not isinstance(alt, list)
                or len(alt) != len(a["frames"])
                or any(
                    not isinstance(row, list)
                    or len(row) != len(names)
                    or any(
                        not isinstance(v, (int, float))
                        or isinstance(v, bool)
                        or not math.isfinite(v)
                        for v in row
                    )
                    for row in alt
                )
            ):
                raise ValueError("No verified same-input predictions")
            rows = list(zip(a["frames"], alt))
        else:
            if any(None in f[15:18] for f in a["frames"]):
                raise ValueError("No verified same-input predictions")
            rows = [(f, f) for f in a["frames"]]
    else:
        rows = list(zip(a["frames"], b["frames"]))
    result = []
    for idx, (j, name) in enumerate(zip(range(start, start + len(names)), names)):

        def sample(row, k):
            x = row[k]
            return (
                min(10, max(-10, x)) if not generic and observations and k >= 6 else x
            )

        x = [sample(r, j) for r, _ in rows]
        if same_input and generic:
            y = [float(r[idx]) for _, r in rows]
        else:
            y = [sample(r, j + 3 if same_input else j) for _, r in rows]
        d = [abs(u - v) for u, v in zip(x, y)]
        peak = d.index(max(d))
        mx, my = fmean(x), fmean(y)
        xx = sum((v - mx) ** 2 for v in x)
        yy = sum((v - my) ** 2 for v in y)
        corr = (
            sum((u - mx) * (v - my) for u, v in zip(x, y)) / math.sqrt(xx * yy)
            if xx and yy
            else None
        )
        stats = {
            "signal": name,
            "samples": len(d),
            "mae": fmean(d),
            "rmse": math.sqrt(fmean(v * v for v in d)),
            "peak": d[peak],
            "step": peak,
            "seconds": peak * ep["dt"],
            "correlation": corr,
        }
        if frequency:
            import numpy as np

            def dominant(values):
                if len(values) < 4 or min(values) == max(values):
                    return None
                spectrum = np.abs(
                    np.fft.rfft(
                        (np.array(values) - fmean(values)) * np.hanning(len(values))
                    )
                )
                return (int(np.argmax(spectrum[1:])) + 1) / (len(values) * ep["dt"])

            stats.update(a_hz=dominant(x), b_hz=dominant(y))
        result.append(stats)
    return result


def compare(args):
    selected = {k for k in ("config", "weights") if getattr(args, k)}
    if args.interface:
        selected.add("weights")
    milestones = args.milestones or args.milestone_signal is not None
    explicit = (
        args.actions or args.observations or args.same_input or args.frequency or milestones
    )
    if explicit or args.failures_only:
        selected.add("trace")
    sources = args.inputs or [DEMO]
    if len(sources) > 2:
        raise ValueError("Provide one paired trace or two inputs")
    files = [discover(p, selected or KINDS) for p in sources]
    kinds = selected or set.union(*(set(f) for f in files))
    if any(kinds - set(f) for f in files):
        raise ValueError(
            "Artifact types differ or are missing. Select a shared section explicitly."
        )
    if len(files) == 1 and kinds != {"trace"}:
        raise ValueError("Config and weight comparisons require two inputs")
    out = {}
    episodes = []
    if "config" in kinds:
        out["config"] = config_diff(*(config(f["config"]) for f in files))
    onnx = "weights" in kinds and all(
        f["weights"].suffix.lower() == ".onnx" for f in files
    )
    if args.interface and not onnx:
        raise ValueError("--interface compares two ONNX models")
    if onnx:
        out["interface"] = config_diff(
            *(onnx_interface(f["weights"]) for f in files)
        )
    # --interface alone skips tensor statistics; add --weights for both.
    if "weights" in kinds and (args.weights or not args.interface):
        allow_torchscript = getattr(args, "allow_torchscript", False)
        out["weights"] = compare_weights(
            *(weights(f["weights"], allow_torchscript=allow_torchscript) for f in files)
        )
    if "trace" in kinds:
        all_eps = paired([f["trace"] for f in files])
        details = []
        for ep in all_eps:
            a, b = ep["runs"]
            delta = b["score"] - a["score"]
            if args.failures_only and delta >= 0:
                continue
            episodes.append(ep)
            row = {
                "task": ep.get("task", "Hopper"),
                "seed": ep["seed"],
                "a": a["name"],
                "b": b["name"],
                "a_return": a["score"],
                "b_return": b["score"],
                "delta": round(delta, 9),
                "a_steps": len(a["frames"]),
                "b_steps": len(b["frames"]),
            }
            if not args.stat:
                if (
                    args.actions
                    or (args.frequency and not args.same_input)
                    or not explicit
                ):
                    row["actions"] = signal_stats(ep, False, False, args.frequency)
                if args.same_input:
                    row["same_input"] = signal_stats(ep, False, True, args.frequency)
                if args.observations or not explicit:
                    row["observations"] = signal_stats(ep, True, False, args.frequency)
                if milestones:
                    row["milestones"] = analyze_milestones(ep, args.milestone_signal)
            details.append(row)
        out["summary"] = {
            "total": len(all_eps),
            "shown": len(details),
            "lower_returns": sum(r["delta"] < 0 for r in details),
            "mean_delta": fmean(r["delta"] for r in details) if details else None,
        }
        out["episodes"] = details
    if args.stat:
        for k in ("weights", "config", "interface"):
            if k in out:
                rows = out[k]
                out[k] = {
                    status: sum(r["status"] == status for r in rows)
                    for status in sorted({r["status"] for r in rows})
                }
    return out, episodes


def _format_issue_error(issue):
    loc = f" {issue['location']}" if issue.get("location") else ""
    return f"[{issue['code']}]{loc}: {issue['message']}"


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def doctor(args):
    second = getattr(args, "second", None)
    files = discover(args.input or DEMO, KINDS)
    second_files = discover(second, KINDS) if second is not None else None
    all_files = [files] + ([second_files] if second_files is not None else [])
    messages = []
    errors = []
    issues = []
    mismatches = []
    config_entries = []
    role_paths = {}
    trace_episodes = []

    def add_issue(code, severity, location, message, fix=None, error_text=None):
        item = Issue(code, severity, location, message, fix).to_dict()
        issues.append(item)
        if severity == "error":
            errors.append(
                _format_issue_error(item) if error_text is None else error_text
            )
        return item

    def add_config(role, path):
        role_paths[role] = str(path)
        try:
            loaded = config(Path(path))
        except OSError as exc:
            add_issue(
                "config_io_error",
                "error",
                str(path),
                f"Cannot read configuration {path}: {exc}",
            )
            return
        except json.JSONDecodeError as exc:
            add_issue(
                "config_parse_error",
                "error",
                str(path),
                f"Invalid JSON in {path}: {exc}",
            )
            return
        except UnicodeDecodeError as exc:
            add_issue(
                "config_parse_error",
                "error",
                str(path),
                f"Cannot decode configuration {path}: {exc}",
            )
            return
        except ValueError as exc:
            message = str(exc)
            code = (
                "config_parse_error"
                if "yaml" in message.lower() or "json" in message.lower()
                else "invalid_config"
            )
            add_issue(code, "error", str(path), message)
            return
        except TypeError as exc:
            add_issue("invalid_config", "error", str(path), str(exc))
            return
        for key in ("control_hz", "action_dim", "observation_dim"):
            if key not in loaded:
                continue
            value = loaded[key]
            if (
                not _finite_number(value)
                or value <= 0
                or (key != "control_hz" and type(value) is not int)
            ):
                message = f"Invalid {key}"
                add_issue(
                    "invalid_config_field",
                    "error",
                    f"{role}.{key}",
                    message,
                    error_text=message,
                )
        if "joint_names" in loaded:
            names = loaded["joint_names"]
            if (
                not isinstance(names, list)
                or not names
                or not all(isinstance(n, str) and n for n in names)
                or len(names) != len(set(names))
            ):
                message = "Invalid or duplicate joint_names"
                add_issue(
                    "invalid_joint_names",
                    "error",
                    f"{role}.joint_names",
                    message,
                    error_text=message,
                )
            elif "action_dim" in loaded and len(names) != loaded["action_dim"]:
                message = "joint_names length differs from action_dim"
                add_issue(
                    "joint_names_dimension_mismatch",
                    "error",
                    f"{role}.joint_names",
                    message,
                    error_text=message,
                )
        config_entries.append({"role": role, "path": Path(path), "config": loaded})
        messages.append("Configuration parsed")

    if "config" in files:
        add_config("baseline", files["config"])
    if second_files is not None and "config" in second_files:
        add_config("candidate", second_files["config"])
    if args.deployment:
        add_config("deployment", Path(args.deployment))

    robot_joints = None
    if args.robot:
        from xml.etree import ElementTree

        role_paths["robot"] = str(args.robot)
        try:
            try:
                from .description import load_urdf_root, urdf_binding_joints

                robot_root = load_urdf_root(args.robot)
                if robot_root is None:
                    robot_root = ElementTree.parse(args.robot).getroot()
                joints, _ = urdf_binding_joints(robot_root)
            except ElementTree.ParseError as exc:
                raise ValueError("Malformed URDF") from exc
        except (OSError, ValueError, KeyError) as exc:
            message = str(exc) or "Malformed URDF"
            add_issue(
                "invalid_robot",
                "error",
                str(args.robot),
                message,
                error_text=message,
            )
        else:
            robot_joints = joints
            messages.append(f"{len(joints)} movable non-mimic URDF joints")
            if not any("joint_names" in e["config"] for e in config_entries):
                message = "Provide joint_names to check URDF mapping"
                add_issue(
                    "robot_joint_names_missing",
                    "error",
                    "robot.joint_names",
                    message,
                    error_text=message,
                )
            for entry in config_entries:
                config_value = entry["config"]
                if (
                    "joint_names" in config_value
                    and joints != config_value["joint_names"]
                ):
                    message = "joint_names differ from URDF document order"
                    add_issue(
                        "robot_joint_mismatch",
                        "error",
                        f"{entry['role']}.joint_names",
                        message,
                        error_text=message,
                    )
                    mismatches.append(
                        {
                            "key": "joint_names",
                            "reference": "robot",
                            "role": entry["role"],
                            "expected": joints,
                            "actual": config_value["joint_names"],
                            "code": "robot_joint_mismatch",
                        }
                    )

    by_role = {entry["role"]: entry["config"] for entry in config_entries}
    role_order = [role for role in ("baseline", "candidate", "deployment") if role in by_role]
    reference_role = None

    def compare_pair(role, reference, code, prefix):
        for key in CONFIG_COMPARE_KEYS:
            if (
                key in by_role[role]
                and key in by_role[reference]
                and by_role[role][key] != by_role[reference][key]
            ):
                message = f"{prefix} in {key}"
                add_issue(
                    code,
                    "error",
                    f"{role}.{key}",
                    message,
                    error_text=message,
                )
                mismatches.append(
                    {
                        "key": key,
                        "reference": reference,
                        "role": role,
                        "expected": by_role[reference][key],
                        "actual": by_role[role][key],
                        "code": code,
                    }
                )

    if "deployment" in by_role:
        reference_role = "deployment"
        for role in role_order:
            if role != "deployment":
                compare_pair(role, "deployment", "deployment_mismatch", "Deployment mismatch")
    elif "baseline" in by_role and "candidate" in by_role:
        reference_role = "baseline"
        compare_pair("candidate", "baseline", "config_mismatch", "Configuration mismatch")

    for f in all_files:
        if "weights" in f:
            tensors = weights(
                f["weights"],
                allow_torchscript=getattr(args, "allow_torchscript", False),
            )
            messages.append(f"{len(tensors)} finite tensors")
            if f["weights"].suffix.lower() == ".onnx":
                io = onnx_interface(f["weights"])
                for side, key in (("inputs", "observation_dim"), ("outputs", "action_dim")):
                    rows = list(io[side].values())
                    messages.append(
                        f"ONNX {side}: "
                        + ", ".join(f"{r['name']} {r['dtype']} {r['shape']}" for r in rows)
                    )
                    # Only a single tensor with a fixed last axis has an unambiguous width.
                    last = rows[0]["shape"][-1] if len(rows) == 1 and rows[0]["shape"] else None
                    for entry in config_entries:
                        config_value = entry["config"]
                        if isinstance(last, int) and key in config_value and config_value[key] != last:
                            message = (
                                f"{key} {config_value[key]} differs from ONNX {side} width {last}"
                            )
                            add_issue(
                                "onnx_dim_mismatch",
                                "error",
                                f"{entry['role']}.{key}",
                                message,
                                error_text=message,
                            )

    def check_trace_configs(eps_list):
        for ep in eps_list:
            if not isinstance(ep, dict):
                continue
            dt = ep.get("dt")
            if not _finite_number(dt) or dt <= 0:
                continue
            signals = ep.get("signals")
            if signals is not None:
                if not isinstance(signals, list) or len(signals) != 2 or not all(isinstance(g, list) for g in signals):
                    continue
                obs, act = len(signals[0]), len(signals[1])
            else:
                obs, act = len(OBS), 3
            for entry in config_entries:
                config_value = entry["config"]
                for key, value in [
                    ("observation_dim", obs),
                    ("action_dim", act),
                    ("control_hz", 1 / dt),
                ]:
                    if key not in config_value:
                        continue
                    actual = config_value[key]
                    if not _finite_number(actual):
                        continue
                    try:
                        same = math.isclose(actual, value, rel_tol=0.0001)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if not same:
                        message = (
                            f"Seed {ep.get('seed')} {key} differs from trace ({value:g})"
                        )
                        add_issue(
                            "trace_config_mismatch",
                            "error",
                            f"{entry['role']}.{key}",
                            message,
                            error_text=message,
                        )

    if second_files is not None:
        has_a, has_b = "trace" in files, "trace" in second_files
        if has_a != has_b:
            message = "Only one input contains a trace file"
            add_issue("trace_pair_mismatch", "error", "trace", message, error_text=message)
        elif has_a and has_b:
            data_a = json.loads(files["trace"].read_text(encoding="utf8"))
            data_b = json.loads(second_files["trace"].read_text(encoding="utf8"))
            found = check_pair(data_a, data_b)
            for issue in found:
                item = issue.to_dict()
                issues.append(item)
                if issue.severity == "error":
                    errors.append(_format_issue_error(item))
            list_a = [data_a] if isinstance(data_a, dict) else (data_a if isinstance(data_a, list) else [])
            list_b = [data_b] if isinstance(data_b, dict) else (data_b if isinstance(data_b, list) else [])
            pair_run_ok = True
            for side, path, items in (
                ("a", files["trace"], list_a),
                ("b", second_files["trace"], list_b),
            ):
                if not isinstance(items, list):
                    continue
                for i, ep in enumerate(items):
                    if not isinstance(ep, dict):
                        continue
                    runs = ep.get("runs")
                    if isinstance(runs, list) and len(runs) == 1:
                        continue
                    message = (
                        f"Expected 1 run(s) per episode in {path}. "
                        "Use one paired file or two single-run files."
                    )
                    add_issue(
                        "invalid_run_count",
                        "error",
                        f"{side}[{i}].runs",
                        message,
                        error_text=message,
                    )
                    pair_run_ok = False
            check_trace_configs(list_a + list_b)
            trace_episodes.extend(ep for ep in list_a + list_b if isinstance(ep, dict))
            if not any(i.severity == "error" for i in found) and pair_run_ok:
                messages.append(f"{len(list_a)} valid paired episode(s)")
    elif "trace" in files:
        data = json.loads(files["trace"].read_text(encoding="utf8"))
        eps_list = [data] if isinstance(data, dict) else data
        found = check(eps_list)
        for issue in found:
            item = issue.to_dict()
            issues.append(item)
            if issue.severity == "error":
                errors.append(_format_issue_error(item))
        if isinstance(eps_list, list):
            check_trace_configs(eps_list)
            trace_episodes.extend(ep for ep in eps_list if isinstance(ep, dict))
        if not any(i.severity == "error" for i in found) and isinstance(eps_list, list):
            messages.append(f"{len(eps_list)} valid episode(s)")

    if robot_joints is not None:
        for index, ep in enumerate(trace_episodes):
            if "signals" not in ep:
                message = "Expected a generic PolicyDiff recording"
                add_issue(
                    "robot_requires_generic_trace",
                    "error",
                    f"episodes[{index}]",
                    message,
                    error_text=message,
                )
                continue
            signals = ep.get("signals")
            if (
                not isinstance(signals, list)
                or len(signals) != 2
                or not isinstance(signals[0], list)
            ):
                continue
            state = signals[0]
            missing = [name for name in robot_joints if state.count(name) != 1]
            if missing:
                message = f"Expected exactly one state column per joint. Check {missing}"
                add_issue(
                    "robot_state_joint_mismatch",
                    "error",
                    f"episodes[{index}].signals[0]",
                    message,
                    error_text=message,
                )

    matrix = {}
    for key in CONFIG_COMPARE_KEYS:
        row = {
            role: (by_role[role][key] if key in by_role[role] else None)
            for role in role_order
        }
        if robot_joints is not None:
            row["robot"] = robot_joints if key == "joint_names" else None
        present = {
            role: by_role[role][key]
            for role in role_order
            if key in by_role[role]
        }
        if robot_joints is not None and key == "joint_names":
            present["robot"] = robot_joints
        if not present:
            continue
        reference = (
            "deployment"
            if "deployment" in present
            else ("baseline" if "baseline" in present else next(iter(present)))
        )
        expected = present[reference]
        mismatched_roles = [role for role, value in present.items() if value != expected]
        row["match"] = not mismatched_roles
        row["status"] = "match" if not mismatched_roles else "mismatch"
        row["mismatched_roles"] = mismatched_roles
        matrix[key] = row

    if not config_entries and not any(
        role in role_paths for role in ("baseline", "candidate", "deployment")
    ):
        messages.append("No configuration supplied. Deployment checks skipped.")
    comparison = {
        "roles": [role for role in ("baseline", "candidate", "deployment", "robot") if role in role_paths],
        "reference": reference_role,
        "matrix": matrix,
        "mismatches": mismatches,
    }
    return {
        "checks": messages,
        "errors": errors,
        "issues": issues,
        "roles": role_paths,
        "matrix": matrix,
        "comparison": comparison,
    }


def fmt(v):
    return "—" if v is None else f"{v:.7g}" if isinstance(v, float) else str(v)


def terminal(data):
    lines = ["PolicyDiff"]
    for section in ("interface", "config", "weights"):
        if section not in data:
            continue
        rows = data[section]
        lines.append(section.upper())
        if isinstance(rows, dict):
            lines.append(json.dumps(rows))
            continue
        if not rows:
            lines.append("No changes")
        for r in rows:
            if section in ("config", "interface"):
                for sign, key, skip in [
                    ("-", "before", "added"),
                    ("+", "after", "removed"),
                ]:
                    if r["status"] != skip:
                        lines.append(f"{sign} {r['path']}  {json.dumps(r[key])}")
            else:
                metrics = " ".join(
                    f"{k}={fmt(r[k])}" for k in ("l2", "relative", "cosine") if k in r
                )
                lines.append(
                    f"{r['status']:15} {r['layer']}  {r['a_shape']} → {r['b_shape']} {metrics}"
                )
    if "summary" in data:
        s = data["summary"]
        lines.append(
            f"{s['shown']}/{s['total']} episodes · lower returns {s['lower_returns']} · mean Δ {fmt(s['mean_delta'])}"
        )
    for r in data.get("episodes", []):
        lines.append(
            f"{r['task']} seed {r['seed']}  {r['a']} {fmt(r['a_return'])} → {r['b']} {fmt(r['b_return'])}  Δ {fmt(r['delta'])}  steps {r['a_steps']} → {r['b_steps']}"
        )
        for section in ("actions", "observations", "same_input"):
            if section not in r:
                continue
            freq = "a_hz" in r[section][0]
            lines.append(
                f"  {section:20}      MAE      RMSE      Peak    Time(s)      Corr"
                + ("    A Hz    B Hz" if freq else "")
            )
            for row in r[section]:
                keys = ["mae", "rmse", "peak", "seconds", "correlation"] + (
                    ["a_hz", "b_hz"] if freq else []
                )
                lines.append(
                    f"  {row['signal']:20} "
                    + " ".join(f"{fmt(row[k]):>9}" for k in keys)
                )
        if "milestones" in r:
            lines.extend(format_milestones(r["milestones"], (r["a"], r["b"])))
    return "\n".join(lines)


def register(cmd):
    d = cmd.add_parser(
        "diff", help="Compare recordings, configs or checkpoints (default: demo)"
    )
    d.add_argument("inputs", nargs="*", type=Path)
    for flag, helptext in {
        "stat": "Summaries only",
        "config": "Compare JSON or YAML settings",
        "weights": "Compare tensor values",
        "allow_torchscript": "Load trusted TorchScript archives (executes archive code)",
        "interface": "Compare ONNX inputs, outputs, opsets and metadata",
        "actions": "Executed controls",
        "observations": "Recorded states or Hopper observations",
        "same_input": "Use both actors on A observations",
        "frequency": "Estimate dominant non-DC frequency",
        "failures_only": "Only show lower candidate returns",
        "milestones": "Gripper grasp/release events and per-segment timings",
        "json": "Machine-readable output",
        "visual": "Launch browser report",
        "no_browser": "Disable browser launch",
    }.items():
        d.add_argument(
            "--" + flag.replace("_", "-"), action="store_true", help=helptext
        )
    d.add_argument(
        "--milestone-signal",
        metavar="NAME",
        help="Signal whose two-level switches mark milestones (NAME, state:NAME or action:NAME)",
    )
    d.add_argument("--html", type=Path, help="Save self-contained HTML")
    d.add_argument("--port", type=int, default=8765)
    p = cmd.add_parser(
        "doctor", help="Validate recordings, checkpoints and deployment metadata"
    )
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument(
        "second",
        nargs="?",
        type=Path,
        help="Optional second recording or directory to check pairing compatibility",
    )
    p.add_argument("--deployment", type=Path)
    p.add_argument(
        "--robot", type=Path, help="Check declared joint names against URDF order"
    )
    p.add_argument(
        "--allow-torchscript",
        action="store_true",
        help="Load trusted TorchScript archives (executes archive code)",
    )
    p.add_argument("--json", action="store_true")
    suite = cmd.add_parser("test", help="Run offline behavioral thresholds")
    suite.add_argument("suite", type=Path)
    suite.add_argument("trace", type=Path, nargs="?")
    suite.add_argument("--json", action="store_true")


def run(args):
    from .cli import render, serve

    if args.command == "test":
        from .gates import test_suite

        rows = test_suite(args.suite, args.trace)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                t = r["test"]
                print(
                    "PASS" if r["passed"] else "FAIL",
                    r["task"],
                    r["seed"],
                    t.get("name", t["metric"]),
                    fmt(r["value"]),
                )
            print(f"{sum(not r['passed'] for r in rows)} failed / {len(rows)} checks")
        return int(any(not r["passed"] for r in rows))
    if args.command == "doctor":
        try:
            result = doctor(args)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            result = {
                "checks": [],
                "errors": [str(exc)],
                "issues": [],
                "roles": {},
                "matrix": {},
                "comparison": {"roles": [], "reference": None, "matrix": {}, "mismatches": []},
            }
        if args.json:
            print(json.dumps(result))
        else:
            for s in result["checks"]:
                print("  ", s)
            matrix = result.get("matrix") or {}
            if matrix:
                print("Configuration comparison")
                for key, row in matrix.items():
                    cells = []
                    for role in ("baseline", "candidate", "deployment", "robot"):
                        if role in row:
                            value = json.dumps(row[role], default=str)
                            if len(value) > 60:
                                value = value[:57] + "..."
                            cells.append(f"{role}={value}")
                    tag = "OK  " if row.get("status") == "match" else "DIFF"
                    print(f"  {tag} {key}: " + ", ".join(cells))
            issue_error_msgs = set()
            for issue in result.get("issues", []):
                tag = issue["severity"].upper()
                loc = f" ({issue['location']})" if issue.get("location") else ""
                print(f"{tag} [{issue['code']}]{loc}: {issue['message']}")
                if issue.get("fix") is not None:
                    print(f"  fix: {json.dumps(issue['fix'])}")
                if issue["severity"] == "error":
                    issue_error_msgs.add(_format_issue_error(issue))
            for s in result["errors"]:
                if s not in issue_error_msgs:
                    print("ERROR", s)
            has_errors = bool(result["errors"]) or any(
                i["severity"] == "error" for i in result.get("issues", [])
            )
            print("FAIL" if has_errors else "PASS")
        has_errors = bool(result["errors"]) or any(
            i["severity"] == "error" for i in result.get("issues", [])
        )
        return int(has_errors)
    if args.stat and (args.same_input or args.frequency):
        raise ValueError("Remove --stat for signal metrics")
    if args.json and args.visual:
        raise ValueError("Use --html with --json instead of --visual")
    data, eps = compare(args)
    text = terminal(data)
    print(json.dumps(data, indent=2, allow_nan=False) if args.json else text)
    if args.visual or args.html:
        block = (
            '<pre style="padding:20px;overflow:auto;background:#13161c;color:#d6e3fa">'
            + escape(text)
            + "</pre>"
        )
        if eps:
            panels = []
            for i, (episode, record) in enumerate(zip(eps, data["episodes"])):
                rows = []
                for key, mode in [
                    ("actions", "actions"),
                    ("same_input", "replay"),
                    ("observations", "state"),
                ]:
                    for j, row in enumerate(record.get(key, [])):
                        if "signals" in episode:
                            col = (
                                j
                                + 1
                                + (len(episode["signals"][0]) if mode != "state" else 0)
                            )
                        else:
                            col = j + (1 if mode == "state" else 12)
                        label = f"Seed {record['seed']} · {key} · {row['signal']} · {row['seconds']:.3f} s"
                        cells = "".join(
                            f"<td>{fmt(row[k])}</td>"
                            for k in ("mae", "rmse", "correlation", "peak")
                        )
                        rows.append(
                            f"""<tr><td>{key.replace("_", " ").title()}</td><td>{escape(row["signal"])}</td>{cells}<td><button class="push" aria-label="{escape(label)}" onclick="inspectPeak({i},'{mode}',{col},{row["step"]})">Jump to {row["seconds"]:.3f} s →</button></td></tr>"""
                        )
                if rows:
                    panels.append(
                        f"""<section id="peak-{i}" {"hidden" if i else ""}><div class="panel scroll" style="max-height:40vh"><table>
                    <tr><th>Group</th><th>Signal</th><th>MAE</th><th>RMSE</th><th>Correlation</th><th>Peak |Δ|</th><th>Playback</th></tr>"""
                        + "".join(rows)
                        + "</table></div></section>"
                    )
            if panels:
                options = "".join(
                    f"""<option value="{i}">{escape(r["task"])} · Seed {r["seed"]} · Δ return {fmt(r["delta"])}</option>"""
                    for i, r in enumerate(data["episodes"])
                )
                block = (
                    '<div class="row" style="margin:16px 0;flex-wrap:wrap"><h2>Peak differences</h2><select id="peakEpisode" aria-label="Report episode" onchange="showPeaks(this.value)">'
                    + options
                    + "</select></div>"
                    + "".join(panels)
                    + '<details><summary style="cursor:pointer;margin-top:12px">Full report</summary>'
                    + block
                    + "</details>"
                )
            html = render(episodes=eps).replace(
                "<main>",
                '<main><details id="diffReport"><summary style="cursor:pointer;padding-top:16px">Comparison report</summary>'
                + block
                + "</details>",
                1,
            )
        else:
            html = (
                '<!doctype html><meta charset="utf-8"><title>PolicyDiff</title><body style="background:#13161c">'
                + block
            )
        if args.html:
            if args.html.suffix.lower() != ".html":
                raise ValueError("Use an .html output path")
            args.html.write_text(html, encoding="utf8")
        if args.visual:
            serve(html, args.port, not args.no_browser)
    return 0
