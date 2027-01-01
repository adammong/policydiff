"""Discover local artifacts and check their compatibility before comparing them."""

from collections.abc import Mapping
from dataclasses import dataclass
import difflib
import gzip
import io
import json
import math
import pickle
import struct
from statistics import median
import zipfile
import zlib
from math import isfinite
from pathlib import Path

from .jax_checkpoints import is_orbax, is_pickle
from .recorder import FORMAT_VERSION, is_jsonl_path, read_jsonl

WEIGHTS = {".pt", ".pth", ".safetensors", ".npz", ".zip", ".onnx", ".msgpack"}
DEMO = Path(__file__).with_name("episodes.json")


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str
    location: str
    message: str
    fix: dict | None = None

    def to_dict(self):
        return {
            "code": self.code,
            "severity": self.severity,
            "location": self.location,
            "message": self.message,
            "fix": self.fix,
        }


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_valid_dt(value):
    return _is_number(value) and isfinite(value) and 0.00001 <= value <= 60


def _join_loc(prefix, loc):
    if not prefix:
        return loc
    if not loc:
        return prefix
    return f"{prefix}.{loc}"


def _prefix_issues(issues, prefix):
    if not prefix:
        return list(issues)
    return [
        Issue(i.code, i.severity, _join_loc(prefix, i.location), i.message, i.fix)
        for i in issues
    ]


def _first_timestamp(ep):
    if not isinstance(ep, dict):
        return None
    ts = ep.get("timestamps")
    if isinstance(ts, list) and ts and _is_number(ts[0]) and isfinite(ts[0]):
        return ts[0]
    ca = ep.get("clock_alignment")
    if isinstance(ca, dict) and ca.get("mode") == "shared":
        # Shared-clock pairs start at the overlap, not at either run's time_origin.
        start = ca.get("overlap_start")
        if _is_number(start) and isfinite(start):
            return start
    runs = ep.get("runs")
    if isinstance(runs, list) and runs and isinstance(runs[0], dict):
        ts = runs[0].get("timestamps")
        if isinstance(ts, list) and ts and _is_number(ts[0]) and isfinite(ts[0]):
            return ts[0]
        origin = runs[0].get("time_origin")
        if _is_number(origin) and isfinite(origin):
            return origin
    return None


def _infer_dt_from_ep(ep):
    candidates = []
    if isinstance(ep.get("timestamps"), list):
        candidates.append(ep["timestamps"])
    if isinstance(ep.get("runs"), list):
        for r in ep["runs"]:
            if isinstance(r, dict) and isinstance(r.get("timestamps"), list):
                candidates.append(r["timestamps"])
    for ts in candidates:
        if len(ts) >= 2 and all(_is_number(t) and isfinite(t) for t in ts):
            diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
            pos = [d for d in diffs if d > 0]
            if pos:
                med = median(pos)
                if _is_valid_dt(med):
                    return round(med, 6)
    return None


def check_timestamps(timestamps, *, dt=None, expected_len=None, location="timestamps"):
    """Validate a sequence of frame timestamps and suggest resampling if irregular."""
    issues = []
    if not isinstance(timestamps, list):
        return [
            Issue(
                "invalid_timestamps",
                "error",
                location,
                "Timestamps must be a list of finite numbers",
                None,
            )
        ]
    if expected_len is not None and len(timestamps) != expected_len:
        issues.append(
            Issue(
                "timestamps_length_mismatch",
                "error",
                location,
                f"Timestamp count {len(timestamps)} differs from frame count {expected_len}",
                None,
            )
        )
    invalid = False
    for i, t in enumerate(timestamps):
        if not _is_number(t) or not isfinite(t):
            issues.append(
                Issue(
                    "invalid_timestamps",
                    "error",
                    f"{location}[{i}]",
                    f"Non-finite or invalid timestamp {t!r} at index {i}",
                    None,
                )
            )
            invalid = True
    if invalid:
        return issues
    if len(timestamps) < 2:
        fix = {"op": "resample", "dt": dt} if _is_valid_dt(dt) else None
        issues.append(
            Issue(
                "irregular_timestamps",
                "error",
                location,
                f"Expected at least 2 timestamps, got {len(timestamps)}",
                fix,
            )
        )
        return issues
    diffs = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
    pos = [d for d in diffs if d > 0]
    span_dt = (timestamps[-1] - timestamps[0]) / (len(timestamps) - 1)
    if _is_valid_dt(dt):
        target_dt = dt
    elif pos and _is_valid_dt(median(pos)):
        target_dt = round(median(pos), 6)
    elif _is_valid_dt(span_dt):
        target_dt = round(span_dt, 6)
    else:
        target_dt = 0.02
    if any(d <= 0 for d in diffs):
        issues.append(
            Issue(
                "irregular_timestamps",
                "error",
                location,
                "Timestamps are not strictly increasing; resample to a uniform interval",
                {"op": "resample", "dt": target_dt},
            )
        )
        return issues
    irregular = (
        span_dt <= 0
        or any(
            abs(t - timestamps[0] - i * span_dt) > span_dt * 0.1
            for i, t in enumerate(timestamps)
        )
        or any(abs(d - span_dt) > span_dt * 0.1 for d in diffs)
    )
    if irregular:
        issues.append(
            Issue(
                "irregular_timestamps",
                "error",
                location,
                f"Irregular timestamps (steps {min(diffs):.6g}s..{max(diffs):.6g}s, mean {span_dt:.6g}s); resample to uniform dt={target_dt:g}s",
                {"op": "resample", "dt": target_dt},
            )
        )
    elif _is_valid_dt(dt) and not math.isclose(span_dt, dt, rel_tol=0.05):
        issues.append(
            Issue(
                "dt_mismatch",
                "error",
                location,
                f"Timestamp interval {span_dt:.6g}s differs from declared dt={dt:g}s",
                {"op": "resample", "dt": dt},
            )
        )
    return issues


def read_json(path):
    if is_jsonl_path(path):
        return read_jsonl(path)
    raw = Path(path).read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        try:
            raw = gzip.decompress(raw)
        except (EOFError, zlib.error, OSError) as exc:
            raise ValueError(
                f"{path} is a truncated or corrupt gzip file ({exc})"
            ) from exc
    return json.loads(raw.decode("utf8"))


def _is_json_name(path):
    name = Path(path).name.lower()
    return name.endswith(".json") or name.endswith(".json.gz")


def config(path):
    path = Path(path)
    if _is_json_name(path):
        value = read_json(path)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("Install the yaml extra for YAML files") from exc
        try:
            value = yaml.safe_load(path.read_text(encoding="utf8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a configuration mapping")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        problem = _json_problem(value) or "contains a value JSON cannot represent"
        raise ValueError(f"{path} {problem}") from exc
    return value


def _json_problem(value, active=frozenset()):
    """Describe why a loaded config cannot be represented as strict JSON."""
    if isinstance(value, float):
        return None if isfinite(value) else f"contains a non-finite number ({value})"
    if value is None or isinstance(value, (str, int)):
        return None
    if isinstance(value, (dict, list)):
        if id(value) in active:
            return "contains a self-referencing value (recursive YAML anchor)"
        active = active | {id(value)}
        if isinstance(value, dict):
            for key in value:
                if not (key is None or isinstance(key, (str, int, float))):
                    return (
                        f"contains a key JSON cannot represent ({type(key).__name__} {key}); "
                        "quote it as a string"
                    )
                if isinstance(key, float) and not isfinite(key):
                    return f"contains a non-finite number ({key})"
            items = value.values()
        else:
            items = value
        for item in items:
            problem = _json_problem(item, active)
            if problem:
                return problem
        return None
    return (
        f"contains a value JSON cannot represent ({type(value).__name__} {value}); "
        "quote it as a string"
    )


def _is_stream_recording(path):
    """Return True if a .jsonl[.gz] file starts with a PolicyDiff stream header."""
    from .recorder import _iter_jsonl_lines

    try:
        for raw in _iter_jsonl_lines(path):
            if raw.strip():
                obj = json.loads(raw.decode("utf8"))
                return isinstance(obj, dict) and obj.get("type") == "header"
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return False


def discover(source, wanted):
    path = Path(source)
    if is_orbax(path):
        found = {"weights": path} if "weights" in wanted else {}
        configs = sorted(path.glob("*_network_config.json"))
        if "config" in wanted and len(configs) == 1:
            found["config"] = configs[0]
        if not found:
            raise ValueError(f"{path} is a checkpoint folder. Request weights")
        return found
    if path.is_dir():
        found = {}
        items = sorted(path.iterdir())
        # LeRobot keeps its normalisation statistics beside the model, in files of their own.
        model = [p for p in items if p.suffix.lower() in WEIGHTS and not _is_processor_file(p)]
        # Several safetensors files may be the shards of one model, which is then the folder.
        sharded = len(model) > 1 and all(p.suffix.lower() == ".safetensors" for p in model)
        if sharded and "weights" in wanted:
            _safetensors_files(path)
            found["weights"] = path
        for item in items:
            if is_orbax(item):
                kind = "weights"
            elif not item.is_file():
                continue
            elif (ext := item.suffix.lower()) in WEIGHTS:
                if sharded or model and _is_processor_file(item):
                    continue
                kind = "weights"
            elif (
                Path(item_name := item.name.lower().removesuffix(".gz")).stem
                in ("config", "params", "args")
                and (
                    item_name.endswith(".json")
                    or item.name.lower().endswith((".yaml", ".yml"))
                )
            ):
                kind = "config"
            elif item.name.lower().removesuffix(".gz") in (
                "episodes.json",
                "trace.json",
                "results.json",
            ) or item.name.lower().removesuffix(".gz").endswith(".pdrec.jsonl"):
                kind = "trace"
            elif item.name.lower().removesuffix(".gz") in (
                "episodes.jsonl",
                "trace.jsonl",
                "results.jsonl",
            ) and _is_stream_recording(item):
                # Plain .jsonl names are shared with other tools (LeRobot meta/episodes.jsonl);
                # only pick them up when they start with a PolicyDiff stream header.
                kind = "trace"
            else:
                continue
            if kind not in wanted:
                continue
            if kind in found:
                raise ValueError(
                    f"Multiple {kind} files in {path}. Pass explicit files."
                )
            found[kind] = item
        if not found:
            raise ValueError(f"No requested artifacts in {path}")
        return found
    if not path.is_file():
        raise ValueError(f"Missing input {path}")
    ext = path.suffix.lower()
    if ext in WEIGHTS or is_pickle(path) or is_torchscript(path):
        kind = "weights"
    elif ext in (".yaml", ".yml"):
        kind = "config"
    elif is_jsonl_path(path):
        kind = "trace"
    elif _is_json_name(path):
        obj = read_json(path)
        kind = (
            "trace"
            if isinstance(obj, list) or isinstance(obj, dict) and "runs" in obj
            else "config"
        )
    else:
        raise ValueError(f"Unknown input format {ext}")
    return {kind: path}


def _is_finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def check_format(ep):
    if not isinstance(ep, dict):
        raise ValueError("Expected episode object")
    if "format" in ep:
        fmt = ep["format"]
        if type(fmt) is not int or fmt != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported recording format version {fmt!r}; expected {FORMAT_VERSION}"
            )


def _check_clock_alignment(ca, location):
    issues = []
    if not isinstance(ca, dict):
        return [
            Issue(
                "invalid_clock_alignment",
                "error",
                location,
                "clock_alignment must be a mapping",
                None,
            )
        ]
    required = ("mode", "origin_a", "origin_b", "offset_seconds")
    allowed = set(required) | {"overlap_start", "overlap_end"}
    for key in sorted(set(ca.keys()) - allowed):
        issues.append(
            Issue(
                "invalid_clock_alignment",
                "error",
                f"{location}.{key}",
                f"Unexpected clock_alignment field {key!r}",
                None,
            )
        )
    mode = ca.get("mode")
    if not isinstance(mode, str) or mode not in ("relative", "shared"):
        issues.append(
            Issue(
                "invalid_clock_alignment",
                "error",
                f"{location}.mode",
                f"Expected clock_alignment mode 'relative' or 'shared', got {mode!r}",
                None,
            )
        )
    for key in ("origin_a", "origin_b", "offset_seconds"):
        if key not in ca:
            issues.append(
                Issue(
                    "invalid_clock_alignment",
                    "error",
                    f"{location}.{key}",
                    f"Missing required clock_alignment field {key!r}",
                    None,
                )
            )
        elif not _is_number(ca[key]) or not isfinite(ca[key]):
            issues.append(
                Issue(
                    "invalid_clock_alignment",
                    "error",
                    f"{location}.{key}",
                    f"Expected finite number for clock_alignment.{key}, got {ca[key]!r}",
                    None,
                )
            )
    has_start = "overlap_start" in ca
    has_end = "overlap_end" in ca
    if has_start != has_end:
        issues.append(
            Issue(
                "invalid_clock_alignment",
                "error",
                location,
                "clock_alignment.overlap_start and overlap_end must be provided together",
                None,
            )
        )
    elif has_start:
        valid_bounds = True
        for key in ("overlap_start", "overlap_end"):
            if not _is_number(ca[key]) or not isfinite(ca[key]):
                valid_bounds = False
                issues.append(
                    Issue(
                        "invalid_clock_alignment",
                        "error",
                        f"{location}.{key}",
                        f"Expected finite number for clock_alignment.{key}, got {ca[key]!r}",
                        None,
                    )
                )
        if valid_bounds and ca["overlap_end"] < ca["overlap_start"]:
            issues.append(
                Issue(
                    "invalid_clock_alignment",
                    "error",
                    location,
                    f"clock_alignment.overlap_end ({ca['overlap_end']:g}) must be >= overlap_start ({ca['overlap_start']:g})",
                    None,
                )
            )
    return issues


_RESAMPLING_KEYS = frozenset(
    {
        "method",
        "action_method",
        "target_dt",
        "source_samples",
        "output_samples",
        "source_irregular",
    }
)
_RESAMPLING_METHODS = frozenset({"linear", "zoh"})


def _check_resampling(meta, *, expected_len=None, location="resampling"):
    """Validate optional per-run resampling metadata."""
    issues = []
    if not isinstance(meta, dict):
        return [
            Issue(
                "invalid_resampling",
                "error",
                location,
                "Resampling metadata must be a mapping",
                None,
            )
        ]
    missing = sorted(_RESAMPLING_KEYS - meta.keys())
    if missing:
        issues.append(
            Issue(
                "invalid_resampling",
                "error",
                location,
                f"Resampling metadata missing required field(s): {', '.join(missing)}",
                None,
            )
        )
    extra = sorted(meta.keys() - _RESAMPLING_KEYS)
    if extra:
        issues.append(
            Issue(
                "invalid_resampling",
                "error",
                location,
                f"Resampling metadata has unknown field(s): {', '.join(extra)}",
                None,
            )
        )
    for key in ("method", "action_method"):
        if key in meta and meta[key] not in _RESAMPLING_METHODS:
            issues.append(
                Issue(
                    "invalid_resampling",
                    "error",
                    f"{location}.{key}",
                    f"Expected 'linear' or 'zoh' for resampling.{key}, got {meta[key]!r}",
                    None,
                )
            )
    if "target_dt" in meta and not _is_valid_dt(meta["target_dt"]):
        issues.append(
            Issue(
                "invalid_resampling",
                "error",
                f"{location}.target_dt",
                f"Expected target_dt in [1e-5, 60], got {meta['target_dt']!r}",
                None,
            )
        )
    for key in ("source_samples", "output_samples"):
        if key in meta and (not _is_int(meta[key]) or meta[key] < 2):
            issues.append(
                Issue(
                    "invalid_resampling",
                    "error",
                    f"{location}.{key}",
                    f"Expected integer >= 2 for resampling.{key}, got {meta[key]!r}",
                    None,
                )
            )
    if (
        expected_len is not None
        and "output_samples" in meta
        and _is_int(meta["output_samples"])
        and meta["output_samples"] != expected_len
    ):
        issues.append(
            Issue(
                "invalid_resampling",
                "error",
                f"{location}.output_samples",
                f"Resampling output_samples {meta['output_samples']} differs from frame count {expected_len}",
                None,
            )
        )
    if "source_irregular" in meta and not isinstance(meta["source_irregular"], bool):
        issues.append(
            Issue(
                "invalid_resampling",
                "error",
                f"{location}.source_irregular",
                f"Expected boolean for resampling.source_irregular, got {meta['source_irregular']!r}",
                None,
            )
        )
    return issues


def _valid_skeleton(skel, frames):
    if not isinstance(skel, dict):
        return False
    parents = skel.get("parents")
    poses = skel.get("poses")
    if (
        not isinstance(parents, list)
        or len(parents) < 2
        or any(type(p) is not int or not -1 <= p < i for i, p in enumerate(parents))
        or not isinstance(poses, list)
        or len(poses) != len(frames)
        or any(
            not isinstance(frame_poses, list)
            or len(frame_poses) != len(parents)
            or any(
                not isinstance(pt, list)
                or len(pt) != 3
                or not all(_is_finite_number(c) for c in pt)
                for pt in frame_poses
            )
            for frame_poses in poses
        )
    ):
        return False
    return True


def _check_episode(ep, prefix=""):
    from .geometry import geometry_issues

    issues = []
    if not isinstance(ep, dict):
        return [
            Issue(
                "invalid_episode",
                "error",
                prefix or "episode",
                "Episode must be a mapping",
                None,
            )
        ]

    def loc(field):
        return _join_loc(prefix, field)

    try:
        check_format(ep)
    except ValueError as exc:
        issues.append(Issue("unsupported_format", "error", loc("format"), str(exc), None))

    seed = ep.get("seed")
    if "seed" not in ep or not _is_int(seed):
        issues.append(
            Issue(
                "invalid_seed",
                "error",
                loc("seed"),
                f"Expected integer seed, got {seed!r}",
                None,
            )
        )

    dt = ep.get("dt")
    valid_dt = _is_valid_dt(dt)
    if not valid_dt:
        inferred = _infer_dt_from_ep(ep)
        fix = {"op": "resample", "dt": inferred} if inferred is not None else None
        issues.append(
            Issue(
                "invalid_dt",
                "error",
                loc("dt"),
                f"Expected sampling interval dt in [1e-5, 60], got {dt!r}",
                fix,
            )
        )

    generic = "signals" in ep
    width = None
    action_dim = None
    if generic:
        if not isinstance(ep.get("task"), str):
            issues.append(
                Issue(
                    "invalid_task",
                    "error",
                    loc("task"),
                    f"Expected task name string, got {ep.get('task')!r}",
                    None,
                )
            )
        groups = ep["signals"]
        if not isinstance(groups, list) or len(groups) != 2:
            issues.append(
                Issue(
                    "invalid_signals",
                    "error",
                    loc("signals"),
                    "Expected two signal groups [state_signals, action_signals]",
                    None,
                )
            )
        else:
            valid_groups = True
            for gi, g in enumerate(groups):
                gname = "state" if gi == 0 else "action"
                if not isinstance(g, list) or not g:
                    valid_groups = False
                    issues.append(
                        Issue(
                            "invalid_signals",
                            "error",
                            loc(f"signals[{gi}]"),
                            f"Expected non-empty list of {gname} signal names",
                            None,
                        )
                    )
                else:
                    seen = set()
                    for si, s in enumerate(g):
                        if not isinstance(s, str) or not s:
                            issues.append(
                                Issue(
                                    "invalid_signal_name",
                                    "error",
                                    loc(f"signals[{gi}][{si}]"),
                                    f"Signal name must be a non-empty string, got {s!r}",
                                    None,
                                )
                            )
                        elif s in seen:
                            issues.append(
                                Issue(
                                    "duplicate_signal_name",
                                    "error",
                                    loc(f"signals[{gi}]"),
                                    f"Duplicate {gname} signal name {s!r}",
                                    None,
                                )
                            )
                        else:
                            seen.add(s)
            if valid_groups:
                width = len(groups[0]) + len(groups[1]) + 2
            if isinstance(groups[1], list) and groups[1]:
                action_dim = len(groups[1])
    else:
        width = 35
        action_dim = 3

    runs = ep.get("runs")
    if not isinstance(runs, list) or len(runs) not in (1, 2):
        got = len(runs) if isinstance(runs, list) else type(runs).__name__
        issues.append(
            Issue(
                "invalid_runs",
                "error",
                loc("runs"),
                f"Expected 1 or 2 runs per episode, got {got}",
                None,
            )
        )

    if isinstance(runs, list):
        for ri, run in enumerate(runs):
            rloc = loc(f"runs[{ri}]")
            if not isinstance(run, dict):
                issues.append(
                    Issue(
                        "invalid_run",
                        "error",
                        rloc,
                        "Run entry must be a mapping",
                        None,
                    )
                )
                continue
            for key in ("name", "source", "outcome"):
                if key not in run or not isinstance(run[key], str):
                    issues.append(
                        Issue(
                            "invalid_run_metadata",
                            "error",
                            f"{rloc}.{key}",
                            f"Run {key!r} must be text",
                            None,
                        )
                    )
            if (
                "score" not in run
                or not _is_number(run["score"])
                or not isfinite(run["score"])
            ):
                issues.append(
                    Issue(
                        "invalid_score",
                        "error",
                        f"{rloc}.score",
                        f"Expected finite score, got {run.get('score')!r}",
                        None,
                    )
                )
            if "has_rewards" in run and not isinstance(run["has_rewards"], bool):
                issues.append(
                    Issue(
                        "invalid_has_rewards",
                        "error",
                        f"{rloc}.has_rewards",
                        f"Expected boolean has_rewards, got {run['has_rewards']!r}",
                        None,
                    )
                )
            if "policy" in run:
                from .policy_info import policy_problem

                problem = policy_problem(run["policy"])
                if problem:
                    issues.append(Issue("invalid_policy", "error", f"{rloc}.policy", f"Model info: {problem}", None))
            frames = run.get("frames")
            if not isinstance(frames, list):
                issues.append(
                    Issue(
                        "invalid_frames",
                        "error",
                        f"{rloc}.frames",
                        "Expected frames list",
                        None,
                    )
                )
            else:
                if len(frames) < 2:
                    issues.append(
                        Issue(
                            "too_few_frames",
                            "error",
                            f"{rloc}.frames",
                            f"Expected at least 2 frames, got {len(frames)}",
                            None,
                        )
                    )
                for fi, row in enumerate(frames):
                    floc = f"{rloc}.frames[{fi}]"
                    if not isinstance(row, list):
                        issues.append(
                            Issue(
                                "frame_width_mismatch",
                                "error",
                                floc,
                                f"Frame {fi} must be a list",
                                None,
                            )
                        )
                        continue
                    if width is not None and len(row) != width:
                        issues.append(
                            Issue(
                                "frame_width_mismatch",
                                "error",
                                floc,
                                f"Frame {fi} expected {width} entries, got {len(row)}",
                                None,
                            )
                        )
                    if generic and row:
                        if (
                            (width is None or len(row) == width)
                            and row[-1] is not None
                            and not isinstance(row[-1], str)
                        ):
                            issues.append(
                                Issue(
                                    "invalid_image",
                                    "error",
                                    f"{floc}[{len(row) - 1}]",
                                    f"Expected base64 image string or null, got {type(row[-1]).__name__}",
                                    None,
                                )
                            )
                    if generic:
                        if width is not None and len(row) == width:
                            num_cols = row[:-1]
                        elif row and (row[-1] is None or isinstance(row[-1], str)):
                            num_cols = row[:-1]
                        else:
                            num_cols = row
                    else:
                        num_cols = row
                    for ci, v in enumerate(num_cols):
                        if not generic and 15 <= ci < 18 and v is None:
                            continue
                        if not _is_number(v) or not isfinite(v):
                            issues.append(
                                Issue(
                                    "non_finite_value",
                                    "error",
                                    f"{floc}[{ci}]",
                                    f"Non-finite or invalid value {v!r} at frame {fi}, column {ci}",
                                    None,
                                )
                            )
                if "timestamps" in run and run["timestamps"] is not None:
                    issues.extend(
                        check_timestamps(
                            run["timestamps"],
                            dt=dt if valid_dt else None,
                            expected_len=len(frames),
                            location=f"{rloc}.timestamps",
                        )
                    )
                if "resampling" in run and run["resampling"] is not None:
                    issues.extend(
                        _check_resampling(
                            run["resampling"],
                            expected_len=len(frames),
                            location=f"{rloc}.resampling",
                        )
                    )
            if "time_origin" in run:
                t0 = run["time_origin"]
                if not _is_number(t0) or not isfinite(t0):
                    issues.append(
                        Issue(
                            "invalid_time_origin",
                            "error",
                            f"{rloc}.time_origin",
                            f"Expected finite number for time_origin, got {t0!r}",
                            None,
                        )
                    )
            if isinstance(frames, list):
                if run.get("skeleton") is not None and not _valid_skeleton(run["skeleton"], frames):
                    issues.append(Issue("invalid_skeleton", "error", f"{rloc}.skeleton", "Invalid skeleton", None))
                if "alt_actions" in run and run["alt_actions"] is not None:
                    alt = run["alt_actions"]
                    if not generic:
                        issues.append(
                            Issue(
                                "invalid_alt_actions",
                                "error",
                                f"{rloc}.alt_actions",
                                "alt_actions is only supported on generic recordings",
                                None,
                            )
                        )
                    elif not isinstance(alt, list):
                        issues.append(
                            Issue(
                                "invalid_alt_actions",
                                "error",
                                f"{rloc}.alt_actions",
                                "alt_actions must be a list",
                                None,
                            )
                        )
                    else:
                        if len(alt) != len(frames):
                            issues.append(
                                Issue(
                                    "alt_actions_length_mismatch",
                                    "error",
                                    f"{rloc}.alt_actions",
                                    f"alt_actions length {len(alt)} differs from frame count {len(frames)}",
                                    None,
                                )
                            )
                        for fi, entry in enumerate(alt):
                            if entry is None:
                                continue
                            if not isinstance(entry, list):
                                issues.append(
                                    Issue(
                                        "alt_actions_width_mismatch",
                                        "error",
                                        f"{rloc}.alt_actions[{fi}]",
                                        f"alt_actions[{fi}] must be a list of {action_dim if action_dim is not None else 'action'} numeric values",
                                        None,
                                    )
                                )
                                continue
                            if action_dim is not None and len(entry) != action_dim:
                                issues.append(
                                    Issue(
                                        "alt_actions_width_mismatch",
                                        "error",
                                        f"{rloc}.alt_actions[{fi}]",
                                        f"alt_actions[{fi}] has {len(entry)} entries, expected {action_dim}",
                                        None,
                                    )
                                )
                            for ai, v in enumerate(entry):
                                if not _is_number(v) or not isfinite(v):
                                    issues.append(
                                        Issue(
                                            "alt_actions_non_finite",
                                            "error",
                                            f"{rloc}.alt_actions[{fi}][{ai}]",
                                            f"Non-finite or invalid value {v!r} in alt_actions[{fi}][{ai}]",
                                            None,
                                        )
                                    )
        if len(runs) == 2 and all(isinstance(r, dict) for r in runs):
            ts_a, ts_b = runs[0].get("timestamps"), runs[1].get("timestamps")
            ca = ep.get("clock_alignment")
            ca_mode = ca.get("mode") if isinstance(ca, dict) else None
            if (
                isinstance(ts_a, list)
                and ts_a
                and _is_number(ts_a[0])
                and isfinite(ts_a[0])
                and isinstance(ts_b, list)
                and ts_b
                and _is_number(ts_b[0])
                and isfinite(ts_b[0])
            ):
                tol = dt * 0.5 if valid_dt else 0.0
                if abs(ts_a[0] - ts_b[0]) > tol:
                    issues.append(
                        Issue(
                            "time_origin_mismatch",
                            "warning",
                            loc("runs"),
                            f"Run start timestamps differ ({ts_a[0]:g}s vs {ts_b[0]:g}s)",
                            {"op": "align_lag"},
                        )
                    )
            elif ca_mode != "shared":
                t0_a, t0_b = runs[0].get("time_origin"), runs[1].get("time_origin")
                if (
                    _is_number(t0_a)
                    and isfinite(t0_a)
                    and _is_number(t0_b)
                    and isfinite(t0_b)
                ):
                    tol = max(1e-9, 4.0 * math.ulp(max(1.0, abs(t0_a), abs(t0_b))))
                    if abs(t0_a - t0_b) > tol:
                        issues.append(
                            Issue(
                                "time_origin_mismatch",
                                "warning",
                                loc("runs"),
                                f"Run time origins differ ({t0_a:g}s vs {t0_b:g}s, offset {t0_b - t0_a:+g}s)",
                                {"op": "align_lag"},
                            )
                        )

    if "same_input" in ep:
        alt = ep["same_input"]
        if not generic:
            issues.append(
                Issue(
                    "invalid_same_input",
                    "error",
                    loc("same_input"),
                    "same_input is only supported on generic recordings",
                    None,
                )
            )
        else:
            a_frames = (
                runs[0]["frames"]
                if isinstance(runs, list)
                and runs
                and isinstance(runs[0], dict)
                and isinstance(runs[0].get("frames"), list)
                else None
            )
            if not isinstance(alt, list):
                issues.append(
                    Issue(
                        "invalid_same_input",
                        "error",
                        loc("same_input"),
                        "same_input must be a list",
                        None,
                    )
                )
            else:
                bad_same_input = a_frames is not None and len(alt) != len(a_frames)
                if not bad_same_input:
                    for row in alt:
                        if row is None:
                            continue
                        if (
                            not isinstance(row, list)
                            or (action_dim is not None and len(row) != action_dim)
                            or any(not _is_number(v) or not isfinite(v) for v in row)
                        ):
                            bad_same_input = True
                            break
                if bad_same_input:
                    issues.append(
                        Issue(
                            "invalid_same_input",
                            "error",
                            loc("same_input"),
                            "Expected finite same_input actions (or null) matching run A frames",
                            None,
                        )
                    )
                elif (
                    isinstance(runs, list)
                    and runs
                    and isinstance(runs[0], dict)
                    and isinstance(runs[0].get("alt_actions"), list)
                    and runs[0]["alt_actions"] != alt
                ):
                    issues.append(
                        Issue(
                            "same_input_mismatch",
                            "error",
                            loc("same_input"),
                            "Episode same_input disagrees with runs[0].alt_actions",
                            None,
                        )
                    )

    if "timestamps" in ep and ep["timestamps"] is not None:
        frame_lens = (
            {
                len(r["frames"])
                for r in runs
                if isinstance(r, dict) and isinstance(r.get("frames"), list)
            }
            if isinstance(runs, list)
            else set()
        )
        exp_len = next(iter(frame_lens)) if len(frame_lens) == 1 else None
        issues.extend(
            check_timestamps(
                ep["timestamps"],
                dt=dt if valid_dt else None,
                expected_len=exp_len,
                location=loc("timestamps"),
            )
        )

    if "clock_alignment" in ep:
        issues.extend(_check_clock_alignment(ep["clock_alignment"], loc("clock_alignment")))

    issues.extend(_prefix_issues(geometry_issues(ep), prefix))
    return issues


def check(ep):
    """Collect every validation issue in an episode dict or list of episodes."""
    if isinstance(ep, list):
        if not ep:
            return [
                Issue(
                    "empty_trace",
                    "error",
                    "episodes",
                    "Empty trace: expected at least one episode",
                    None,
                )
            ]
        issues = []
        seen_keys = set()
        run_counts = set()
        for i, item in enumerate(ep):
            prefix = f"episodes[{i}]"
            issues.extend(_check_episode(item, prefix=prefix))
            if isinstance(item, dict):
                if (
                    "seed" in item
                    and _is_int(item["seed"])
                    and (item.get("task") is None or isinstance(item.get("task"), str))
                ):
                    key = (item.get("task"), item["seed"])
                    if key in seen_keys:
                        issues.append(
                            Issue(
                                "duplicate_episode_key",
                                "error",
                                prefix,
                                f"Duplicate task and seed {key!r}",
                                None,
                            )
                        )
                    else:
                        seen_keys.add(key)
                runs = item.get("runs")
                if isinstance(runs, list) and len(runs) in (1, 2):
                    if run_counts and len(runs) not in run_counts:
                        issues.append(
                            Issue(
                                "inconsistent_run_count",
                                "error",
                                f"{prefix}.runs",
                                f"Episode has {len(runs)} run(s), expected {next(iter(run_counts))}",
                                None,
                            )
                        )
                    run_counts.add(len(runs))
        return issues
    return _check_episode(ep)


def _check_signal_pair(sa, sb, group_idx, prefix=""):
    loc = _join_loc(prefix, f"signals[{group_idx}]")
    gname = "state" if group_idx == 0 else "action"
    if sa == sb:
        return []
    if len(sa) == len(sb) and set(sa) == set(sb):
        return [
            Issue(
                "signal_order_mismatch",
                "error",
                loc,
                f"{gname.title()} signals match in name but differ in order: a={sa}, b={sb}",
                {"op": "reorder"},
            )
        ]
    set_a, set_b = set(sa), set(sb)
    only_a = [s for s in sa if s not in set_b]
    only_b = [s for s in sb if s not in set_a]
    remaining_a = list(only_a)
    renames = {}
    issues = []
    for name_b in only_b:
        matches = difflib.get_close_matches(name_b, remaining_a, n=1, cutoff=0.6)
        if matches:
            target = matches[0]
            remaining_a.remove(target)
            renames[name_b] = target
            issues.append(
                Issue(
                    "signal_name_mismatch",
                    "error",
                    loc,
                    f"{gname.title()} signal {name_b!r} in b does not match a; did you mean {target!r}?",
                    {"op": "rename", "from": name_b, "to": target},
                )
            )
        else:
            issues.append(
                Issue(
                    "signal_name_mismatch",
                    "error",
                    loc,
                    f"Extra {gname} signal {name_b!r} in b not present in a",
                    None,
                )
            )
    for name_a in remaining_a:
        issues.append(
            Issue(
                "signal_name_mismatch",
                "error",
                loc,
                f"Missing {gname} signal {name_a!r} from a in b",
                None,
            )
        )
    if renames:
        renamed_b = [renames.get(s, s) for s in sb]
        if len(renamed_b) == len(sa) and set(renamed_b) == set(sa) and renamed_b != sa:
            issues.append(
                Issue(
                    "signal_order_mismatch",
                    "error",
                    loc,
                    f"{gname.title()} signals would still differ in order after renaming",
                    {"op": "reorder"},
                )
            )
    if not issues:
        issues.append(
            Issue(
                "signal_name_mismatch",
                "error",
                loc,
                f"{gname.title()} signals differ between a and b",
                None,
            )
        )
    return issues


def _check_pair_compat(a, b, prefix=""):
    issues = []
    if not isinstance(a, dict) or not isinstance(b, dict):
        return issues

    def loc(field):
        return _join_loc(prefix, field)

    if ("signals" in a) != ("signals" in b):
        issues.append(
            Issue(
                "format_mismatch",
                "error",
                prefix or "pair",
                "Cannot pair a generic recording (with signals) and a Hopper recording (without signals)",
                None,
            )
        )

    dt_a, dt_b = a.get("dt"), b.get("dt")
    if (
        _is_valid_dt(dt_a)
        and _is_valid_dt(dt_b)
        and not math.isclose(dt_a, dt_b, rel_tol=1e-6, abs_tol=1e-9)
    ):
        issues.append(
            Issue(
                "dt_mismatch",
                "error",
                loc("dt"),
                f"Sampling interval differs: a has dt={dt_a}s, b has dt={dt_b}s",
                {"op": "resample", "dt": dt_a},
            )
        )

    if "signals" in a and "signals" in b:
        ga, gb = a["signals"], b["signals"]
        if (
            isinstance(ga, list)
            and len(ga) == 2
            and isinstance(gb, list)
            and len(gb) == 2
            and all(
                isinstance(g, list) and all(isinstance(s, str) for s in g)
                for g in ga + gb
            )
        ):
            for gi in (0, 1):
                issues.extend(_check_signal_pair(ga[gi], gb[gi], gi, prefix))

    ma, mb = a.get("model"), b.get("model")
    if ma != mb:
        if ma is None or mb is None:
            msg = "Model geometry is attached to only one side of the pair"
        elif isinstance(ma, dict) and isinstance(mb, dict):
            diff_keys = sorted(
                k for k in ma.keys() | mb.keys() if ma.get(k) != mb.get(k)
            )
            msg = f"Model geometry differs between a and b ({', '.join(diff_keys)})"
        else:
            msg = "Model geometry differs between a and b"
        issues.append(Issue("geometry_mismatch", "error", loc("model"), msg, None))

    t0_a, t0_b = _first_timestamp(a), _first_timestamp(b)
    if t0_a is not None and t0_b is not None:
        ref_dt = dt_a if _is_valid_dt(dt_a) else (dt_b if _is_valid_dt(dt_b) else 0.0)
        if abs(t0_a - t0_b) > ref_dt * 0.5:
            issues.append(
                Issue(
                    "time_origin_mismatch",
                    "warning",
                    loc("timestamps"),
                    f"Start timestamps differ between a ({t0_a:g}s) and b ({t0_b:g}s)",
                    {"op": "align_lag"},
                )
            )

    return issues


def _check_pair_lists(a, b, *, check_items=True):
    issues = []
    list_a = [a] if isinstance(a, dict) else a
    list_b = [b] if isinstance(b, dict) else b
    if not isinstance(list_a, list):
        issues.append(
            Issue("invalid_trace", "error", "a", "Expected episode or list of episodes on side a", None)
        )
    if not isinstance(list_b, list):
        issues.append(
            Issue("invalid_trace", "error", "b", "Expected episode or list of episodes on side b", None)
        )
    if issues:
        return issues
    if not list_a:
        issues.append(Issue("empty_trace", "error", "a", "Empty trace on side a", None))
    if not list_b:
        issues.append(Issue("empty_trace", "error", "b", "Empty trace on side b", None))

    maps = {}
    for side, items in (("a", list_a), ("b", list_b)):
        key_map = {}
        for i, ep in enumerate(items):
            prefix = f"{side}[{i}]"
            if check_items:
                issues.extend(_check_episode(ep, prefix=prefix))
            if (
                isinstance(ep, dict)
                and "seed" in ep
                and _is_int(ep["seed"])
                and (ep.get("task") is None or isinstance(ep.get("task"), str))
            ):
                key = (ep.get("task"), ep["seed"])
                if key in key_map:
                    issues.append(
                        Issue(
                            "duplicate_episode_key",
                            "error",
                            prefix,
                            f"Duplicate task and seed {key!r} in {side}",
                            None,
                        )
                    )
                else:
                    key_map[key] = (i, ep)
        maps[side] = key_map

    map_a, map_b = maps["a"], maps["b"]
    for key, (idx_a, _) in map_a.items():
        if key not in map_b:
            issues.append(
                Issue(
                    "unmatched_episode_key",
                    "error",
                    f"a[{idx_a}]",
                    f"Episode {key!r} present in a but missing in b",
                    None,
                )
            )
    for key, (idx_b, _) in map_b.items():
        if key not in map_a:
            issues.append(
                Issue(
                    "unmatched_episode_key",
                    "error",
                    f"b[{idx_b}]",
                    f"Episode {key!r} present in b but missing in a",
                    None,
                )
            )
    for key, (_, ep_a) in map_a.items():
        if key in map_b:
            _, ep_b = map_b[key]
            pair_prefix = (
                f"pair[{key[0]!r},{key[1]}]"
                if key[0] is not None
                else f"pair[seed={key[1]}]"
            )
            issues.extend(_check_pair_compat(ep_a, ep_b, prefix=pair_prefix))
    return issues


def check_pair(a, b):
    """Collect every validation and compatibility issue across a pair of episodes or episode lists."""
    if isinstance(a, dict) and isinstance(b, dict):
        issues = []
        issues.extend(_check_episode(a, prefix="a"))
        issues.extend(_check_episode(b, prefix="b"))
        key_a = (a.get("task"), a.get("seed"))
        key_b = (b.get("task"), b.get("seed"))
        if key_a != key_b:
            issues.append(
                Issue(
                    "unmatched_episode_key",
                    "error",
                    "pair",
                    f"Episode task/seed keys differ: a={key_a!r}, b={key_b!r}",
                    None,
                )
            )
        issues.extend(_check_pair_compat(a, b, prefix=""))
        return issues
    return _check_pair_lists(a, b, check_items=True)


def episode_has_rewards(ep):
    """Return False if any run in the episode marks rewards as unavailable."""
    runs = ep.get("runs") if isinstance(ep, dict) else None
    if not isinstance(runs, list):
        return True
    return all(
        not (isinstance(run, dict) and run.get("has_rewards") is False)
        for run in runs
    )


def validate(ep):
    for issue in check(ep):
        if issue.severity == "error":
            raise ValueError(issue.message)


def traces(path, count):
    data = read_json(path)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("Empty trace")
    result = {}
    for ep in data:
        if not isinstance(ep, dict) or not isinstance(ep.get("runs"), list) or len(ep["runs"]) != count:
            raise ValueError(
                f"Expected {count} run(s) per episode in {path}. Use one paired file or two single-run files."
            )
        validate(ep)
        key = (ep.get("task"), ep["seed"])
        if key in result:
            raise ValueError(f"Duplicate task and seed {key}")
        result[key] = ep
    return result


def paired(paths):
    left = traces(paths[0], 3 - len(paths))
    if len(paths) == 1:
        return list(left.values())
    right = traces(paths[1], 1)
    for issue in _check_pair_lists(
        list(left.values()), list(right.values()), check_items=False
    ):
        if issue.severity == "error":
            raise ValueError(issue.message)
    pairs = []
    for key, a in left.items():
        b = right[key]
        if "signals" not in a:
            # Each file's alternate predictions may belong to an unrelated actor.
            for run in a["runs"] + b["runs"]:
                for row in run["frames"]:
                    row[15:18] = [None] * 3
            pairs.append(dict(a, runs=a["runs"] + b["runs"]))
        else:
            # Independent single-run generic files cannot carry verified same-input predictions.
            combined_runs = [
                {k: v for k, v in run.items() if k != "alt_actions"}
                for run in a["runs"] + b["runs"]
            ]
            combined = {k: v for k, v in a.items() if k != "same_input"}
            combined["runs"] = combined_runs
            pairs.append(combined)
    return pairs


_STATE_DICT_KEYS = ("state_dict", "model_state_dict", "model")
_NORM_STAT_KEYS = ("running_mean_std", "value_mean_std", "obs_rms")
_IGNORED_STATE_KEYS = frozenset(
    {
        "optimizer",
        "optimizer_state_dict",
        "optimizer_states",
        "optim",
        "lr_scheduler",
        "scheduler",
        "scaler",
        "grad_scaler",
        "env_state",
    }
)
_METADATA_TYPES = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    list,
    tuple,
    set,
)


def _flatten_tensors(mapping, out, prefix="", is_tensor=None, skip=()):
    """Flatten nested tensor dicts into dotted keys without clobbering flat keys."""
    nested = []
    for k, v in mapping.items():
        if k in skip:
            continue
        part = str(k)
        key = f"{prefix}.{part}" if prefix and part else (prefix or part)
        if isinstance(v, dict):
            nested.append((key, v))
        elif is_tensor(v):
            out.setdefault(key, v)
    for key, sub in nested:
        _flatten_tensors(sub, out, prefix=key, is_tensor=is_tensor)


def _unwrap_state_dict(raw, is_tensor=None):
    """Extract a flat {dotted_name: tensor} dict from a PyTorch checkpoint mapping.

    Unwraps standard ``state_dict`` / ``model_state_dict`` containers as well as
    ``rl_games`` checkpoints storing weights under ``model`` alongside optimizer
    state and metadata. Nested normalization statistics (``running_mean_std``,
    ``value_mean_std``, ``obs_rms``) and nested tensor dicts inside the model
    are flattened into dotted keys without clobbering existing flat keys.
    """
    if not isinstance(raw, dict):
        raise ValueError("Expected tensor state dictionary")
    if is_tensor is None:
        is_tensor = lambda v: not isinstance(v, _METADATA_TYPES)
    body = raw
    unwrapped = False
    for key in _STATE_DICT_KEYS:
        if isinstance(raw.get(key), dict):
            body = raw[key]
            unwrapped = True
            break
    out = {}
    _flatten_tensors(body, out, is_tensor=is_tensor, skip=_IGNORED_STATE_KEYS)
    if unwrapped:
        for key in _NORM_STAT_KEYS:
            if isinstance(raw.get(key), dict):
                _flatten_tensors(raw[key], out, prefix=key, is_tensor=is_tensor)
    return out


def is_torchscript(path):
    """Return True if path is a TorchScript zip archive (inspected without executing code)."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (zipfile.BadZipFile, OSError):
        return False
    for name in names:
        parts = [p for p in name.split("/") if p]
        if not parts:
            continue
        if parts[0] == "code" and (len(parts) > 1 or name.endswith("/")):
            return True
        if (
            len(parts) >= 2
            and parts[1] == "code"
            and (len(parts) > 2 or name.endswith("/"))
        ):
            return True
        if parts == ["constants.pkl"] or (
            len(parts) == 2 and parts[1] == "constants.pkl"
        ):
            return True
    return False


def _torchscript_runtime():
    try:
        import torch
        if callable(getattr(getattr(torch, "jit", None), "load", None)):
            return torch
    except ImportError:
        pass
    raise ValueError(
        "TorchScript requires PyTorch >=2.6,<2.16. "
        "Install with pip install 'policydiff[torchscript]'"
    )


def _is_processor_file(path):
    return path.suffix.lower() == ".safetensors" and "processor" in path.name


def _safetensors_files(folder):
    """The shards of the one model in a folder, as `policydiff policies` picks them."""
    from .policy_info import _files

    files = _files(folder)
    if not files or files[0].suffix.lower() != ".safetensors":
        raise ValueError(f"No model weights in {folder}. Pass explicit files.")
    return files


def _float8_table(np, exponent_bits):
    """Every value of an 8-bit float: float8_e4m3fn (4) or float8_e5m2 (5)."""
    code = np.arange(256)
    mantissa_bits = 7 - exponent_bits
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    bias = (1 << (exponent_bits - 1)) - 1
    fraction = mantissa / (1 << mantissa_bits)
    value = np.where(exponent == 0, fraction * 2.0 ** (1 - bias), (1 + fraction) * 2.0 ** (exponent - bias))
    top = exponent == (1 << exponent_bits) - 1
    if exponent_bits == 5:  # infinity and NaN, as in IEEE
        value = np.where(top, np.where(mantissa == 0, np.inf, np.nan), value)
    else:  # e4m3fn has no infinity and one NaN
        value = np.where(top & (mantissa == (1 << mantissa_bits) - 1), np.nan, value)
    return np.where(code >= 128, -value, value).astype(np.float32)


class _SafeTensors(Mapping):
    """The tensors of safetensors files, each read when asked for and not kept.

    NumPy has no bfloat16 or float8, so those come as float32, which holds them exactly.
    """

    _TYPES = {
        "float64": "<f8", "float32": "<f4", "float16": "<f2", "int64": "<i8", "int32": "<i4", "int16": "<i2",
        "int8": "i1", "uint8": "u1", "bool": "?", "u16": "<u2", "u32": "<u4", "u64": "<u8",
        "bfloat16": "<u2", "float8_e4m3fn": "u1", "float8_e5m2": "u1",
    }

    def __init__(self, files):
        from .policy_info import _safetensors

        self._tensors = {}
        for path in files:
            for t in _safetensors(path):
                if t.name in self._tensors:
                    raise ValueError(f"Tensor {t.name} is in two files. They are not parts of one model")
                if t.dtype not in self._TYPES:
                    raise ValueError(f"Tensor {t.name} is {t.dtype}, which isn't supported")
                self._tensors[t.name] = t

    def __len__(self):
        return len(self._tensors)

    def __iter__(self):
        return iter(self._tensors)

    def __getitem__(self, name):
        import numpy as np

        t = self._tensors[name]
        path, start, _ = t.at
        raw = np.fromfile(path, dtype=self._TYPES[t.dtype], count=t.size, offset=start)
        if raw.size != t.size:
            raise ValueError(f"Cannot read tensor checkpoint {path}")
        if t.dtype == "bfloat16":  # the high half of a float32
            wide = raw.astype(np.uint32)
            del raw
            wide <<= 16
            raw = wide.view(np.float32)
        elif t.dtype.startswith("float8"):
            raw = _float8_table(np, 4 if t.dtype == "float8_e4m3fn" else 5)[raw]
        return raw.reshape(t.shape)


def weights(path, *, allow_torchscript=False):
    from . import jax_checkpoints as jc

    path = Path(path)
    # Refuse pickles and opt-in TorchScript archives before requiring optional extras.
    if is_pickle(path):
        jc.refuse_pickle(path)
    torchscript = is_torchscript(path)
    if torchscript and not allow_torchscript:
        raise ValueError(
            f"{path.name} is a TorchScript archive, which loads executable code. "
            "Only load trusted exports, and pass --allow-torchscript "
            "(or allow_torchscript=True in Python) to opt in"
        )
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("Install the weights extra for checkpoints") from exc
    ext = path.suffix.lower()
    try:
        if path.is_dir() and not is_orbax(path) and any(path.glob("*.safetensors")):
            raw = _SafeTensors(_safetensors_files(path))
        elif path.is_dir():
            raw = jc.orbax_tensors(path)
        elif ext == ".msgpack":
            raw = jc.msgpack_tensors(path)
        elif ext == ".onnx":
            raw = onnx_tensors(path)
        elif ext == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                raw = dict(archive)
        elif ext == ".safetensors":
            try:
                raw = _SafeTensors([path])
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, struct.error) as exc:
                raise ValueError(f"Cannot read tensor checkpoint {path}: {exc}") from exc
        elif torchscript:
            torch = _torchscript_runtime()

            module = torch.jit.load(str(path), map_location="cpu")
            raw = {
                k: v.detach().cpu().double().numpy()
                for k, v in module.state_dict().items()
                if torch.is_tensor(v) and not v.is_complex()
            }
        else:
            import torch

            stream = path
            if ext == ".zip":
                with zipfile.ZipFile(path) as archive:
                    stream = io.BytesIO(archive.read("policy.pth"))
            raw = torch.load(stream, map_location="cpu", weights_only=True)
            raw = _unwrap_state_dict(
                raw, is_tensor=lambda v: torch.is_tensor(v) and not v.is_complex()
            )
            raw = {k: v.detach().double().numpy() for k, v in raw.items()}
    except ImportError as exc:
        raise ValueError("Install the weights extra for this format") from exc
    except (
        zipfile.BadZipFile,
        pickle.UnpicklingError,
        RuntimeError,
        EOFError,
        IndexError,
        KeyError,
    ) as exc:
        raise ValueError(f"Cannot read tensor checkpoint {path}") from exc
    if not raw:
        raise ValueError("No tensors found")
    for name, v in raw.items():
        if v.dtype.kind not in "fiub" or not v.size or not np.isfinite(v).all():
            raise ValueError(f"Empty, nonnumeric or non-finite tensor {name}")
    return raw


def load_onnx(path, tensors=True):
    """Parse an ONNX graph without executing it. External weight files load only when needed."""
    try:
        import onnx
        from google.protobuf.message import DecodeError
    except ImportError as exc:
        raise ValueError("Install the onnx extra for ONNX models") from exc
    try:
        return onnx.load(str(path), load_external_data=tensors)
    except (DecodeError, OSError) as exc:
        raise ValueError(f"Cannot read ONNX model {path}") from exc


def onnx_tensors(path):
    """Numeric initializers and Constant node values, keyed by tensor name."""
    import numpy as np
    from onnx import numpy_helper

    graph = load_onnx(path).graph
    found = [(t.name, numpy_helper.to_array(t)) for t in graph.initializer]
    for node in graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        for attribute in node.attribute:
            if attribute.name == "value":
                value = numpy_helper.to_array(attribute.t)
            elif attribute.name == "value_float":
                value = np.array(attribute.f, dtype=np.float32)
            elif attribute.name == "value_floats":
                value = np.array(list(attribute.floats), dtype=np.float32)
            elif attribute.name == "value_int":
                value = np.array(attribute.i, dtype=np.int64)
            elif attribute.name == "value_ints":
                value = np.array(list(attribute.ints), dtype=np.int64)
            else:
                continue
            found.append((node.output[0], value))
    raw = {}
    for name, value in found:
        # Shape scalars and empty placeholders are graph plumbing, not learned weights.
        if value.size and value.dtype.kind in "fiub":
            raw[name] = value
    return raw


def onnx_interface(path):
    """Inputs, outputs, opsets, producer and metadata as a config-diffable mapping."""
    from onnx import TensorProto

    model = load_onnx(path, tensors=False)
    weights = {t.name for t in model.graph.initializer}

    def describe(values, skip=(), flag=()):
        rows = {}
        for i, v in enumerate(x for x in values if x.name not in skip):
            kind = v.type.tensor_type
            rows[str(i)] = {
                "name": v.name,
                "dtype": TensorProto.DataType.Name(kind.elem_type),
                "shape": [d.dim_param or (d.dim_value if d.HasField("dim_value") else None)
                          for d in kind.shape.dim],
            }
            if v.name in flag:
                # Outputs that just re-export a stored weight, not computed values.
                rows[str(i)]["initializer"] = True
        return rows

    metadata = {}
    for prop in model.metadata_props:
        try:
            value = json.loads(prop.value, parse_constant=str)
        except ValueError:
            value = prop.value
        metadata[prop.key] = value
    return {
        "inputs": describe(model.graph.input, weights),
        "outputs": describe(model.graph.output, flag=weights),
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "metadata": metadata,
    }


def _integer_norms(x, y):
    """Exact L2 statistics for 64-bit integer tensors, where float loses precision."""
    import numpy as np

    u, v = x.ravel().astype(object), y.ravel().astype(object)
    delta = math.sqrt(int(np.sum((v - u) ** 2)))
    na = math.sqrt(int(np.sum(u**2)))
    nb = math.sqrt(int(np.sum(v**2)))
    dot = int(np.sum(u * v))
    return delta, na, nb, dot


def _float_norms(x, y, chunk=1 << 20):
    """|y - x|, |x|, |y| and x·y in float64, a piece at a time so a large tensor isn't copied whole."""
    import numpy as np

    x, y = x.reshape(-1), y.reshape(-1)
    delta = na = nb = dot = np.float64(0)
    for i in range(0, x.size, chunk):
        u, v = x[i : i + chunk].astype(float), y[i : i + chunk].astype(float)
        na += u @ u
        nb += v @ v
        dot += u @ v
        v -= u
        delta += v @ v
    return float(np.sqrt(delta)), float(np.sqrt(na)), float(np.sqrt(nb)), float(dot)


def compare_weights(a, b):
    import numpy as np

    result = []
    for name in sorted(a.keys() | b.keys()):
        x, y = a.get(name), b.get(name)
        row = {
            "layer": name,
            "a_shape": None if x is None else list(x.shape),
            "b_shape": None if y is None else list(y.shape),
        }
        if x is None or y is None:
            row["status"] = "added" if x is None else "removed"
        elif x.shape != y.shape:
            row["status"] = "shape mismatch"
        else:
            integers = x.dtype.kind in "iu" and y.dtype.kind in "iu"
            if integers and max(x.dtype.itemsize, y.dtype.itemsize) > 4:
                delta, na, nb, dot = _integer_norms(x, y)
            else:
                delta, na, nb, dot = _float_norms(x, y)
            row.update(
                status="changed" if delta else "equal",
                l2=delta,
                relative=delta / na if na else None,
                cosine=dot / (na * nb) if na and nb else None,
            )
        result.append(row)
    return result


def _same_value(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    return a == b


def config_diff(a, b, path=""):
    changes = []
    for key in sorted(a.keys() | b.keys()):
        label = path + "/" + key.replace("~", "~0").replace("/", "~1")
        x, y = a.get(key), b.get(key)
        if isinstance(x, dict) and isinstance(y, dict):
            changes.extend(config_diff(x, y, label))
        elif key not in a or key not in b or not _same_value(x, y):
            changes.append(
                {
                    "path": label,
                    "status": "added"
                    if key not in a
                    else "removed"
                    if key not in b
                    else "changed",
                    "before": x,
                    "after": y,
                }
            )
    return changes
