"""Pair recordings by task and seed, then compare synchronized samples."""

import json
import math
import sys
from html import escape
from pathlib import Path
from statistics import fmean

from .milestones import analyze as analyze_milestones, format_lines as format_milestones
from .simreal import format_lag, lag as lag_rows
from .divergence import FRACTION, HOLD_SECONDS, divergences
from .artifacts import (
    DEMO,
    Issue,
    check,
    check_pair,
    compare_weights,
    config,
    config_diff,
    discover,
    episode_has_rewards,
    onnx_interface,
    paired,
    read_json,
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
DELTA_DIGITS = 9
DELTA_EPSILON = 10.0**-DELTA_DIGITS
# Normalized signals whose RMS deviation is below this fraction of their peak
# magnitude are treated as constant (floating-point noise, not variation).
RELATIVE_NOISE = 1e-12


def score_delta(baseline, candidate):
    """Return candidate - baseline with float noise suppressed.

    Deltas within DELTA_EPSILON become exactly 0.0, and the rest are rounded to
    DELTA_DIGITS, so `check`, `test` and `diff` (including --failures-only and
    the summary counts) all agree on the sign. Any delta larger than the
    epsilon keeps a nonzero rounded value, so no "-0.0" regression is shown.
    """
    delta = candidate - baseline
    if not math.isfinite(delta):
        raise ValueError("Score delta overflows the finite range")
    if abs(delta) <= DELTA_EPSILON:
        return 0.0
    return round(delta, DELTA_DIGITS)


def _finite_or_max(value):
    if math.isfinite(value):
        return value
    return math.copysign(sys.float_info.max, value)


def _safe_mean(values):
    try:
        result = fmean(values)
    except OverflowError:
        result = math.inf
    if math.isfinite(result):
        return result
    scale = max((abs(v) for v in values), default=0.0)
    if not scale:
        return 0.0
    return _finite_or_max(
        scale * (math.fsum(v / scale for v in values) / len(values))
    )


def _safe_rms(values):
    # Always scale before squaring: v * v overflows above ~1e154 and
    # underflows to 0.0 below ~1e-162, which would make rmse < mae.
    scale = max((abs(v) for v in values), default=0.0)
    if not scale:
        return 0.0
    scaled = math.sqrt(
        math.fsum((v / scale) ** 2 for v in values) / len(values)
    )
    return _finite_or_max(scale * scaled)


def _differences(x, y):
    d = [abs(u - v) for u, v in zip(x, y)]
    if all(math.isfinite(v) for v in d):
        return d
    scale = max([*(abs(v) for v in x), *(abs(v) for v in y), 0.0])
    if not scale:
        return [0.0] * len(d)
    return [
        _finite_or_max(scale * abs(u / scale - v / scale))
        for u, v in zip(x, y)
    ]


def _normalized(values):
    # Correlation is scale invariant, so normalize each signal by its own peak;
    # a shared scale would underflow a tiny signal compared with a huge one.
    scale = max((abs(v) for v in values), default=0.0)
    return [v / scale for v in values] if scale else None


def _correlation(x, y):
    xs, ys = _normalized(x), _normalized(y)
    if xs is None or ys is None:
        return None
    mx, my = fmean(xs), fmean(ys)
    dx = [v - mx for v in xs]
    dy = [v - my for v in ys]
    xx = math.fsum(v * v for v in dx)
    yy = math.fsum(v * v for v in dy)
    tolerance = len(x) * RELATIVE_NOISE**2
    if xx <= tolerance or yy <= tolerance:
        return None
    xy = math.fsum(u * v for u, v in zip(dx, dy))
    denominator = math.sqrt(xx * yy)
    if not denominator or not math.isfinite(denominator):
        return None
    return max(-1.0, min(1.0, xy / denominator))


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
    steps = None
    if same_input:
        if generic:
            if "same_input" in ep:
                ep_alt = ep["same_input"]
                if not isinstance(ep_alt, list):
                    raise ValueError("No verified same-input predictions")
            else:
                ep_alt = None
            run_alt = a.get("alt_actions")
            if ep_alt is not None and run_alt is not None and ep_alt != run_alt:
                raise ValueError("Episode same_input disagrees with runs[0].alt_actions")
            alt = ep_alt if ep_alt is not None else run_alt
            if (
                not isinstance(alt, list)
                or len(alt) != len(a["frames"])
                or any(
                    row is not None
                    and (
                        not isinstance(row, list)
                        or len(row) != len(names)
                        or any(
                            not isinstance(v, (int, float))
                            or isinstance(v, bool)
                            or not math.isfinite(v)
                            for v in row
                        )
                    )
                    for row in alt
                )
            ):
                raise ValueError("No verified same-input predictions")
            valid_pairs = [
                (step, frame_a, row)
                for step, (frame_a, row) in enumerate(zip(a["frames"], alt))
                if row is not None
            ]
            if not valid_pairs:
                raise ValueError("No verified same-input predictions")
            steps = [step for step, _, _ in valid_pairs]
            rows = [(frame_a, row) for _, frame_a, row in valid_pairs]
        else:
            if any(None in f[15:18] for f in a["frames"]):
                raise ValueError("No verified same-input predictions")
            rows = [(f, f) for f in a["frames"]]
    else:
        rows = list(zip(a["frames"], b["frames"]))
    contiguous = steps is None or steps == list(range(steps[0], steps[0] + len(steps)))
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
        d = _differences(x, y)
        peak_pos = d.index(max(d))
        peak_step = steps[peak_pos] if steps is not None else peak_pos
        stats = {
            "signal": name,
            "samples": len(d),
            "mae": _safe_mean(d),
            "rmse": _safe_rms(d),
            "peak": d[peak_pos],
            "step": peak_step,
            "seconds": peak_step * ep["dt"],
            "correlation": _correlation(x, y),
        }
        if frequency:
            import numpy as np

            def dominant(values):
                if not contiguous or len(values) < 4 or min(values) == max(values):
                    return None
                normalized = np.array(_normalized(values))
                spectrum = np.abs(
                    np.fft.rfft(
                        (normalized - normalized.mean()) * np.hanning(len(values))
                    )
                )
                # A Hanning window zeroes both endpoints, so short boundary
                # signals such as [1, 0, 0, -1] can leave no non-DC power.
                if spectrum.size < 2 or not np.isfinite(spectrum).all():
                    return None
                if spectrum[1:].max() <= len(values) * RELATIVE_NOISE:
                    return None
                return (int(np.argmax(spectrum[1:])) + 1) / (len(values) * ep["dt"])

            stats.update(a_hz=dominant(x), b_hz=dominant(y))
        result.append(stats)
    return result


def compare(args):
    selected = {k for k in ("config", "weights") if getattr(args, k)}
    if args.interface:
        selected.add("weights")
    milestones = args.milestones or args.milestone_signal is not None
    lag = getattr(args, "lag", False) or getattr(args, "lag_signal", None) is not None
    explicit = (
        args.actions
        or args.observations
        or args.same_input
        or args.frequency
        or milestones
        or lag
        or args.divergence
    )
    if not args.divergence and (args.fraction is not None or args.hold is not None):
        raise ValueError("--fraction and --hold need --divergence")
    fraction = FRACTION if args.fraction is None else args.fraction
    hold = HOLD_SECONDS if args.hold is None else args.hold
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
            scored = episode_has_rewards(ep)
            delta = score_delta(a["score"], b["score"]) if scored else None
            if args.failures_only and scored and delta >= 0:
                continue
            episodes.append(ep)
            row = {
                "task": ep.get("task", "Hopper"),
                "seed": ep["seed"],
                "a": a["name"],
                "b": b["name"],
                "scored": scored,
                "a_return": a["score"] if scored else None,
                "b_return": b["score"] if scored else None,
                "delta": delta,
                "a_steps": len(a["frames"]),
                "b_steps": len(b["frames"]),
            }
            if "clock_alignment" in ep:
                row["clock_alignment"] = dict(ep["clock_alignment"])
            else:
                t0_a, t0_b = a.get("time_origin"), b.get("time_origin")
                if (
                    _finite_number(t0_a)
                    and _finite_number(t0_b)
                    and abs(t0_b - t0_a)
                    > max(1e-9, 4.0 * math.ulp(max(1.0, abs(t0_a), abs(t0_b))))
                ):
                    row["clock_alignment"] = {
                        "mode": "relative",
                        "origin_a": float(t0_a),
                        "origin_b": float(t0_b),
                        "offset_seconds": float(t0_b - t0_a),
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
                if lag:
                    row["lag"] = lag_rows(ep, args.lag_signal, args.max_shift)
                if args.divergence:
                    row["divergence"] = divergences(ep, fraction, hold)
            details.append(row)
        scored_deltas = [r["delta"] for r in details if r["scored"]]
        out["summary"] = {
            "total": len(all_eps),
            "shown": len(details),
            "lower_returns": sum(r["scored"] and r["delta"] < 0 for r in details),
            "unscored": sum(not r["scored"] for r in details),
            "mean_delta": _safe_mean(scored_deltas) if scored_deltas else None,
        }
        out["episodes"] = details
        if args.divergence and not args.stat:
            out["divergence_rule"] = {"fraction": fraction, "hold_seconds": hold}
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


CONFIG_ROLES = ("baseline", "candidate", "deployment")
DOCTOR_ROLES = CONFIG_ROLES + ("robot",)


def _config_error_code(exc):
    """Map a ``config()`` failure to a stable doctor issue code."""
    if isinstance(exc, OSError):
        return "config_io_error"
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return "config_parse_error"
    cause = exc.__cause__
    if isinstance(cause, ImportError):
        return "config_dependency_missing"
    if isinstance(cause, (EOFError, OSError)) or (
        cause is not None and type(cause).__module__.split(".")[0] in ("yaml", "zlib")
    ):
        return "config_parse_error"
    return "invalid_config"


def _config_comparison(by_role, robot_joints):
    """Compare each config key across roles against one reference.

    ``--deployment`` is the reference whenever it declares the key, so every
    supplied run/trace config (baseline, candidate) is checked against it.
    Otherwise the baseline (then candidate) config is the reference. A URDF
    passed with ``--robot`` contributes its movable non-mimic joints to the
    ``joint_names`` row and is checked separately.
    """
    matrix = {}
    mismatches = []
    roles = [role for role in CONFIG_ROLES if role in by_role]
    for key in CONFIG_COMPARE_KEYS:
        present = {role: by_role[role][key] for role in roles if key in by_role[role]}
        if robot_joints is not None and key == "joint_names":
            present["robot"] = robot_joints
        if not present:
            continue
        reference = next(r for r in ("deployment",) + DOCTOR_ROLES if r in present)
        expected = present[reference]
        row = dict(present)
        mismatched = [
            role for role, value in present.items()
            if role != reference and value != expected
        ]
        for role in mismatched:
            if role != "robot":
                mismatches.append(
                    {
                        "key": key,
                        "reference": reference,
                        "role": role,
                        "expected": expected,
                        "actual": present[role],
                        "code": "deployment_mismatch"
                        if reference == "deployment"
                        else "config_mismatch",
                    }
                )
        # The URDF is authoritative for joint order: check every config role.
        if "robot" in present:
            for role in roles:
                if role in present and present[role] != robot_joints:
                    mismatches.append(
                        {
                            "key": key,
                            "reference": "robot",
                            "role": role,
                            "expected": robot_joints,
                            "actual": present[role],
                            "code": "robot_joint_mismatch",
                        }
                    )
        row.update(
            reference=reference,
            missing_roles=[role for role in roles if role not in present],
            match=not mismatched,
            status="match" if not mismatched else "mismatch",
            mismatched_roles=mismatched,
        )
        matrix[key] = row
    return matrix, mismatches


def doctor(args):
    second = getattr(args, "second", None)
    files = discover(args.input or DEMO, KINDS)
    second_files = discover(second, KINDS) if second is not None else None
    all_files = [files] + ([second_files] if second_files is not None else [])
    messages = []
    errors = []
    issues = []
    config_entries = []
    role_paths = {}
    trace_episodes = []

    def add_issue(code, location, message, *, coded_error=False):
        """Record an error issue; legacy errors keep their plain message."""
        item = Issue(code, "error", location, message, None).to_dict()
        issues.append(item)
        errors.append(_format_issue_error(item) if coded_error else message)

    def add_found(found):
        for issue in found:
            item = issue.to_dict()
            issues.append(item)
            if issue.severity == "error":
                errors.append(_format_issue_error(item))

    def add_config(role, path):
        role_paths[role] = str(path)
        try:
            loaded = config(Path(path))
        except (OSError, ValueError, TypeError) as exc:
            code = _config_error_code(exc)
            message = str(exc)
            if code == "config_io_error":
                message = f"Cannot read configuration {path}: {exc}"
            elif isinstance(exc, json.JSONDecodeError):
                message = f"Invalid JSON in {path}: {exc}"
            elif isinstance(exc, UnicodeDecodeError):
                message = f"Cannot decode configuration {path}: {exc}"
            add_issue(code, role, message, coded_error=True)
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
                add_issue("invalid_config_field", f"{role}.{key}", f"Invalid {key}")
        if "joint_names" in loaded:
            names = loaded["joint_names"]
            if (
                not isinstance(names, list)
                or not names
                or not all(isinstance(n, str) and n for n in names)
                or len(names) != len(set(names))
            ):
                add_issue(
                    "invalid_joint_names",
                    f"{role}.joint_names",
                    "Invalid or duplicate joint_names",
                )
            elif "action_dim" in loaded and len(names) != loaded["action_dim"]:
                add_issue(
                    "joint_names_dimension_mismatch",
                    f"{role}.joint_names",
                    "joint_names length differs from action_dim",
                )
        config_entries.append({"role": role, "config": loaded})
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

        from .description import urdf_movable_joints

        role_paths["robot"] = str(args.robot)
        try:
            try:
                robot = ElementTree.parse(args.robot).getroot()
            except ElementTree.ParseError as exc:
                raise ValueError("Malformed URDF") from exc
            # Same joint selection as --model binding (mimic joints are derived).
            joints = urdf_movable_joints(robot)
            if robot.tag != "robot" or not joints or len(joints) != len(set(joints)):
                raise ValueError("Expected URDF with unique movable joints")
        except (OSError, ValueError) as exc:
            add_issue("invalid_robot", "robot", str(exc))
        else:
            robot_joints = joints
            messages.append(f"{len(joints)} movable non-mimic URDF joints")
            if not any("joint_names" in e["config"] for e in config_entries):
                add_issue(
                    "robot_joint_names_missing",
                    "robot",
                    "Provide joint_names to check URDF mapping",
                )

    by_role = {entry["role"]: entry["config"] for entry in config_entries}
    matrix, mismatches = _config_comparison(by_role, robot_joints)
    for m in mismatches:
        if m["code"] == "robot_joint_mismatch":
            message = "joint_names differ from URDF document order"
        elif m["code"] == "deployment_mismatch":
            message = f"Deployment mismatch in {m['key']}"
        else:
            message = (
                f"Configuration mismatch in {m['key']} ({m['role']} vs {m['reference']})"
            )
        add_issue(m["code"], f"{m['role']}.{m['key']}", message)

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
                        c = entry["config"]
                        if isinstance(last, int) and key in c and c[key] != last:
                            add_issue(
                                "onnx_dim_mismatch",
                                f"{entry['role']}.{key}",
                                f"{key} {c[key]} differs from ONNX {side} width {last}",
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
                c = entry["config"]
                for key, value in [
                    ("observation_dim", obs),
                    ("action_dim", act),
                    ("control_hz", 1 / dt),
                ]:
                    # Non-numeric values were already reported as invalid_config_field.
                    if key not in c or not _finite_number(c[key]):
                        continue
                    try:
                        same = math.isclose(c[key], value, rel_tol=0.0001)
                    except OverflowError:
                        same = False
                    if not same:
                        add_issue(
                            "trace_config_mismatch",
                            f"{entry['role']}.{key}",
                            f"Seed {ep.get('seed')} {key} differs from trace ({value:g})",
                        )

    if second_files is not None:
        has_a, has_b = "trace" in files, "trace" in second_files
        if has_a != has_b:
            add_issue("trace_pair_mismatch", "trace", "Only one input contains a trace file")
        elif has_a and has_b:
            data_a = read_json(files["trace"])
            data_b = read_json(second_files["trace"])
            found = check_pair(data_a, data_b)
            add_found(found)
            list_a = [data_a] if isinstance(data_a, dict) else (data_a if isinstance(data_a, list) else [])
            list_b = [data_b] if isinstance(data_b, dict) else (data_b if isinstance(data_b, list) else [])
            # Two-file mode pairs single-run recordings, exactly like ``diff``.
            run_count_ok = True
            for side, path, items in (
                ("a", files["trace"], list_a),
                ("b", second_files["trace"], list_b),
            ):
                for i, ep in enumerate(items):
                    runs = ep.get("runs") if isinstance(ep, dict) else None
                    # Missing or malformed runs are already reported by check_pair.
                    if isinstance(runs, list) and len(runs) != 1:
                        run_count_ok = False
                        add_issue(
                            "invalid_run_count",
                            f"{side}[{i}].runs",
                            f"Expected 1 run(s) per episode in {path}. "
                            "Use one paired file or two single-run files.",
                            coded_error=True,
                        )
            check_trace_configs(list_a + list_b)
            trace_episodes.extend(ep for ep in list_a + list_b if isinstance(ep, dict))
            if run_count_ok and not any(i.severity == "error" for i in found):
                messages.append(f"{len(list_a)} valid paired episode(s)")
    elif "trace" in files:
        data = read_json(files["trace"])
        eps_list = [data] if isinstance(data, dict) else data
        found = check(eps_list)
        add_found(found)
        if isinstance(eps_list, list):
            check_trace_configs(eps_list)
            trace_episodes.extend(ep for ep in eps_list if isinstance(ep, dict))
        if not any(i.severity == "error" for i in found) and isinstance(eps_list, list):
            messages.append(f"{len(eps_list)} valid episode(s)")

    # Mirror bind_recordings(): every movable non-mimic joint needs exactly one
    # state column so a passing recording binds cleanly with --model. The
    # built-in demo (no input) is a Hopper trace and is not checked.
    if robot_joints is not None and args.input is not None:
        for index, ep in enumerate(trace_episodes):
            signals = ep.get("signals")
            if signals is None:
                add_issue(
                    "robot_requires_generic_trace",
                    f"episodes[{index}]",
                    "Expected a generic PolicyDiff recording",
                    coded_error=True,
                )
                continue
            if not isinstance(signals, list) or not signals or not isinstance(signals[0], list):
                continue
            state = signals[0]
            missing = [name for name in robot_joints if state.count(name) != 1]
            if missing:
                add_issue(
                    "robot_state_joint_mismatch",
                    f"episodes[{index}].signals[0]",
                    f"Expected exactly one state column per joint. Check {missing}",
                    coded_error=True,
                )

    if not any(role in role_paths for role in CONFIG_ROLES):
        messages.append("No configuration supplied. Deployment checks skipped.")
    reference = "deployment" if "deployment" in by_role else next(
        (role for role in CONFIG_ROLES if role in by_role), None
    )
    return {
        "checks": messages,
        "errors": errors,
        "issues": issues,
        "roles": role_paths,
        "comparison": {
            "roles": [role for role in DOCTOR_ROLES if role in role_paths],
            "reference": reference,
            "matrix": matrix,
            "mismatches": mismatches,
        },
    }


def fmt(v):
    return "—" if v is None else f"{v:.7g}" if isinstance(v, float) else str(v)


def _divergence_lines(record, rule):
    hold = rule["hold_seconds"]
    lines = [
        f"  diverging signals, earliest first (gap over {fmt(100 * rule['fraction'])}% of the "
        f"signal's range for {fmt(hold)} s, raw time)"
    ]
    entries = record["divergence"]
    if entries:
        lines.append(f"  {'Time(s)':>9}  {'Kind':6}  {'Signal':24} {'Gap':>12}  % range")
        for item in entries:
            gap = f"{item['gap']:.4g} {item['unit']}".rstrip()
            lines.append(
                f"  {item['seconds']:>9.3f}  {item['kind']:6}  {item['signal']:24} {gap:>12}"
                f"  {100 * item['relative']:6.0f}%"
            )
    else:
        lines.append("  No signal holds a gap that large.")
    if record["a_steps"] != record["b_steps"]:
        lines.append(
            f"  The runs differ in length. Only shared samples count, so a gap that starts less "
            f"than {fmt(hold)} s before the shorter run ends is not listed."
        )
    return lines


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
        unscored_note = f" · unscored {s['unscored']}" if s.get("unscored") else ""
        lines.append(
            f"{s['shown']}/{s['total']} episodes · lower returns {s['lower_returns']}{unscored_note} · mean Δ {fmt(s['mean_delta'])}"
        )
    for r in data.get("episodes", []):
        if r.get("scored", True):
            returns_text = f"{r['a']} {fmt(r['a_return'])} → {r['b']} {fmt(r['b_return'])}  Δ {fmt(r['delta'])}"
        else:
            returns_text = f"{r['a']} vs {r['b']}  unscored"
        lines.append(
            f"{r['task']} seed {r['seed']}  {returns_text}  steps {r['a_steps']} → {r['b_steps']}"
        )
        if "clock_alignment" in r:
            ca = r["clock_alignment"]
            offset = ca["offset_seconds"]
            offset_str = "0" if offset == 0 else f"{offset:+.7g}"
            align_line = (
                f"  clock {ca['mode']}: start {fmt(ca['origin_a'])} s vs {fmt(ca['origin_b'])} s"
                f" (offset {offset_str} s)"
            )
            if "overlap_start" in ca and "overlap_end" in ca:
                align_line += (
                    f"  overlap [{fmt(ca['overlap_start'])}, {fmt(ca['overlap_end'])}] s"
                )
            elif offset != 0:
                align_line += "  [relative alignment; start times differ]"
            lines.append(align_line)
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
        if "lag" in r:
            lines.extend(format_lag(r["lag"]))
        if "divergence" in r:
            lines.extend(_divergence_lines(r, data["divergence_rule"]))
    if "divergence_rule" in data:
        lines.append(
            "Healthy runs drift apart too, and the earliest gap is not necessarily the cause."
        )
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
        "failures_only": "Only show lower candidate returns and unscored episodes",
        "milestones": "Gripper grasp/release events and per-segment timings",
        "lag": "Estimate B's delay behind A on each state signal (sim-to-real)",
        "divergence": "List every state and action signal that diverges, earliest first",
        "json": "Machine-readable output",
        "visual": "Launch browser report",
        "no_browser": "Disable browser launch",
        "no_demos": "Skip embedding built-in demos in HTML reports",
    }.items():
        d.add_argument(
            "--" + flag.replace("_", "-"), action="store_true", help=helptext
        )
    d.add_argument(
        "--milestone-signal",
        metavar="NAME",
        help="Signal whose two-level switches mark milestones (NAME, state:NAME or action:NAME)",
    )
    d.add_argument(
        "--lag-signal",
        metavar="NAME",
        help="Estimate lag on one state or action signal (NAME, state:NAME or action:NAME)",
    )
    d.add_argument(
        "--max-shift",
        type=int,
        default=20,
        metavar="N",
        help="Largest shift in samples searched by --lag (default 20)",
    )
    d.add_argument(
        "--fraction",
        type=float,
        help="With --divergence: gap threshold as a fraction of each signal's range (default 0.1)",
    )
    d.add_argument(
        "--hold",
        type=float,
        help="With --divergence: seconds a gap must persist (default 0.2)",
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
    suite.add_argument("trace", type=Path, nargs="?", help="Recording to test")
    suite.add_argument("--demo", action="store_true", help="Test the bundled Hopper demo")
    suite.add_argument("--json", action="store_true")


def run(args):
    from .cli import render, serve

    if args.command == "test":
        from .gates import test_suite

        if args.demo and args.trace is not None:
            raise ValueError("Choose a recording or --demo")
        if not args.demo and args.trace in (None, Path("")):
            raise ValueError("test needs a recording; pass a file, or --demo for the bundled demo")
        rows = test_suite(args.suite, args.trace)
        if args.json:
            print(json.dumps(rows, indent=2, allow_nan=False))
        else:
            for r in rows:
                t = r["test"]
                print(
                    "UNSCORED" if r.get("unscored") else "PASS" if r["passed"] else "FAIL",
                    r["task"],
                    r["seed"],
                    t.get("name", t["metric"]),
                    fmt(r["value"]),
                )
            failed = sum(not r["passed"] and not r.get("unscored") for r in rows)
            unscored = sum(bool(r.get("unscored")) for r in rows)
            summary = f"{failed} failed / {len(rows)} checks"
            if unscored:
                summary += f" ({unscored} unscored)"
            print(summary)
            if any(r.get("unscored") for r in rows):
                print(
                    "Reward checks cannot run on episodes without rewards. "
                    "Record rewards with these runs, or drop return metrics from the suite.",
                    file=sys.stderr,
                )
        if any(not r["passed"] and not r.get("unscored") for r in rows):
            return 1
        return 2 if any(r.get("unscored") for r in rows) else 0
    if args.command == "doctor":
        try:
            result = doctor(args)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            result = {
                "checks": [],
                "errors": [str(exc)],
                "issues": [],
                "roles": {},
                "comparison": {
                    "roles": [],
                    "reference": None,
                    "matrix": {},
                    "mismatches": [],
                },
            }
        if args.json:
            print(json.dumps(result, allow_nan=False))
        else:
            for s in result["checks"]:
                print("  ", s)
            matrix = result["comparison"]["matrix"]
            if matrix:
                print("Configuration comparison")
                for key, row in matrix.items():
                    cells = []
                    for role in DOCTOR_ROLES:
                        if role in row:
                            value = json.dumps(row[role], default=str)
                            if len(value) > 60:
                                value = value[:57] + "..."
                            cells.append(f"{role}={value}")
                        elif role in row["missing_roles"]:
                            cells.append(f"{role}=(missing)")
                    tag = "OK  " if row["status"] == "match" else "DIFF"
                    print(
                        f"  {tag} {key}: "
                        + ", ".join(cells)
                        + f" (reference: {row['reference']})"
                    )
            issue_error_msgs = set()
            for issue in result.get("issues", []):
                tag = issue["severity"].upper()
                loc = f" ({issue['location']})" if issue.get("location") else ""
                print(f"{tag} [{issue['code']}]{loc}: {issue['message']}")
                if issue.get("fix") is not None:
                    print(f"  fix: {json.dumps(issue['fix'])}")
                if issue["severity"] == "error":
                    # Errors may be listed coded or by their plain message.
                    issue_error_msgs.add(_format_issue_error(issue))
                    issue_error_msgs.add(issue["message"])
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
    if args.html and args.html.suffix.lower() != ".html":
        raise ValueError("Use an .html output path")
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
                    f"""<option value="{i}">{escape(r["task"])} · Seed {r["seed"]} · {("Δ return " + fmt(r["delta"])) if r.get("scored", True) else "unscored"}</option>"""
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
            html = render(
                episodes=eps, demos=not getattr(args, "no_demos", False)
            ).replace(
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
            args.html.write_text(html, encoding="utf8")
        if args.visual:
            serve(html, args.port, not args.no_browser)
    return 0
