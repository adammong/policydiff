"""The normalisation statistics beside a model, and how two models' differ.

LeRobot keeps them in processor files, MolmoAct2 in norm_stats.json, and older LeRobot
checkpoints inside the weights. A policy run with the wrong ones gives wrong actions,
though its weights are the same. Only statistics for states and actions are read.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any

# The statistics each mode reads. A mode that isn't listed may read any of them.
USED = {
    "MEAN_STD": {"mean", "std"},
    "MIN_MAX": {"min", "max"},
    "QUANTILES": {"q01", "q99"},
    "QUANTILE10": {"q10", "q90"},
    "IDENTITY": set(),
}
NAMES = ("mean", "std", "min", "max", "q01", "q10", "q50", "q90", "q99", "mask")
_NORM_STATS_MODES = {"mean_std": "MEAN_STD", "min_max": "MIN_MAX", "q01_q99": "QUANTILES", "q10_q90": "QUANTILE10"}
# Older LeRobot: normalize_inputs.buffer_observation_state.mean, unnormalize_outputs.buffer_action.std.
_BUFFER = re.compile(r"(?:^|\.)((?:un)?normalize_\w+)\.buffer_(action|observation_state|observation_environment_state)\.(\w+)$")
_FLAG = re.compile(r"^(normalize_|use_percentiles|use_mean_std|use_relative|clip_|libero_gripper)")
_FORMATS = {"float64": "d", "float32": "f", "float16": "e", "bfloat16": "H", "int64": "q", "int32": "i",
            "int16": "h", "int8": "b", "uint8": "B", "bool": "?"}
_LIMIT = 1_000_000  # bytes of one statistic
SHOWN = 8  # dimensions listed per state or action in the text output


# --- reading -------------------------------------------------------------------------------------


def _values(tensor) -> list[float] | None:
    from .policy_info import _small

    code = _FORMATS.get(tensor.dtype)
    data = _small(tensor, _LIMIT) if code else None
    if data is None:
        return None
    found = struct.unpack(f"<{len(data) // struct.calcsize(code)}{code}", data)
    if tensor.dtype == "bfloat16":
        found = [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in found]
    # JSON has no NaN or infinity, so they are kept as text.
    return [float(v) if math.isfinite(v) else str(float(v)) for v in found]


def _kind(key: str, declared: Any = None) -> str | None:
    """"state" or "action", or None for images and the dataset's own counters."""
    if declared in ("ACTION", "STATE", "ENV"):
        return "action" if declared == "ACTION" else "state"
    if declared:
        return None
    if key == "action" or key.startswith("action."):
        return "action"
    return "state" if key.startswith(("observation.state", "observation.environment_state")) else None


def _names(value: Any) -> list[str] | None:
    good = isinstance(value, list) and value and len(value) <= 10_000 and all(isinstance(x, str) and len(x) < 100 for x in value)
    return value if good else None


def _steps(folder: Path, notes: list[str]) -> list[tuple[str, str, dict]]:
    """(stage, file name, step) of each processor step that normalises."""
    from .policy_info import _beside

    out = []
    for stage in ("preprocessor", "postprocessor"):
        for path in sorted(folder.glob(f"*{stage}.json")):
            steps = _beside(folder, path.name).get("steps")
            for step in steps if isinstance(steps, list) else []:
                config = step.get("config") if isinstance(step, dict) else None
                if not isinstance(config, dict):
                    continue
                label = f"{step.get('registry_name') or step.get('class') or ''} {step.get('state_file') or ''}"
                if "normaliz" in label or isinstance(config.get("norm_map"), dict) or "normalize_min_max" in config:
                    out.append((stage, path.name, step))
                for kind in ("action", "state"):
                    if names := _names(config.get(f"{kind}_feature_names")):
                        out.append((stage, path.name, {"names": (kind, names)}))
    return out


def _unlisted(folder: Path, seen: set[str]) -> list[tuple[str, str, dict]]:
    """Statistics files that no processor JSON mentions, as steps whose mode isn't known."""
    return [
        ("postprocessor" if "postprocessor" in p.name or "unnormaliz" in p.name else "preprocessor", p.name,
         {"state_file": p.name, "config": {}})
        for p in sorted(folder.glob("*processor*.safetensors"))
        if p.name not in seen and not p.name.startswith(".")
    ]


def _state_file(folder: Path, name: Any, notes: list[str]) -> dict[str, dict[str, list]]:
    """{feature: {statistic: values}} from one processor's safetensors file."""
    from .policy_info import _safetensors

    if not isinstance(name, str) or Path(name).name != name:
        return {}
    if not (folder / name).is_file():
        notes.append(f"{name}, which holds normalisation statistics, is missing.")
        return {}
    try:
        tensors = _safetensors(folder / name)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, struct.error):
        notes.append(f"{name}, which holds normalisation statistics, can't be read.")
        return {}
    out: dict[str, dict[str, list]] = {}
    for t in tensors:
        key, _, statistic = t.name.rpartition(".")
        if key and statistic in NAMES and (values := _values(t)) is not None:
            out.setdefault(key, {})[statistic] = values
    return out


def _mode(config: dict, declared: Any, kind: str) -> str | None:
    table = config.get("norm_map")
    if isinstance(table, dict):
        found = table.get(declared or kind.upper())
        return found if isinstance(found, str) else None
    # GR00T states its mode as switches.
    flags = [f"{k}={str(v).lower()}" for k, v in sorted(config.items()) if _FLAG.match(k) and isinstance(v, bool)]
    return ", ".join(flags) or None


def _processors(folder: Path, notes: list[str]) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """What each processor states, as {feature: {stage: entry}}, and any names for the dimensions."""
    found: dict[str, dict] = {}
    names: dict[str, list[str]] = {}
    steps = _steps(folder, notes)
    listed = {str(step["config"].get("state_file") or step.get("state_file")) for *_, step in steps if "config" in step}
    for stage, file, step in [*steps, *_unlisted(folder, listed)]:
        if "names" in step:
            names.setdefault(*step["names"])
            continue
        config = step["config"]
        features = config.get("features") if isinstance(config.get("features"), dict) else {}
        stats = _state_file(folder, step.get("state_file"), notes)
        for key in dict.fromkeys([*features, *stats]):
            declared = features.get(key, {}).get("type") if isinstance(features.get(key), dict) else None
            kind = _kind(key, declared)
            if kind is None:
                continue
            entry = {"kind": kind, "mode": _mode(config, declared, kind), "stats": stats.get(key, {}),
                     "from": step.get("state_file") or file}
            seen = found.setdefault(key, {}).get(stage)
            if seen is None or entry["stats"] and not seen["stats"]:
                found[key][stage] = entry
    return found, names


def _buffers(tensors: list, config: dict) -> dict[str, dict]:
    """The statistics older LeRobot checkpoints keep in the weights, as {feature: {stage: entry}}."""
    found: dict[str, dict] = {}
    mapping = config.get("normalization_mapping") if isinstance(config.get("normalization_mapping"), dict) else {}
    for t in tensors:
        m = _BUFFER.search(t.name)
        if not m or m.group(3) not in NAMES or (values := _values(t)) is None:
            continue
        module, buffer, statistic = m.groups()
        key = "action" if buffer == "action" else buffer.replace("observation_", "observation.", 1)
        kind = _kind(key)
        # normalize_targets only serves training, so it stands in for the preprocessor.
        stage = "postprocessor" if module.startswith("unnormalize") else "preprocessor"
        by_key = config.get("output_normalization_modes" if kind == "action" else "input_normalization_modes")
        mode = by_key.get(key) if isinstance(by_key, dict) else mapping.get("ACTION" if kind == "action" else "STATE")
        entry = found.setdefault(key, {}).setdefault(
            stage, {"kind": kind, "mode": mode.upper() if isinstance(mode, str) else None, "stats": {}, "from": "the weights"})
        entry["stats"][statistic] = values
    return found


def _norm_stats(folder: Path) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """MolmoAct2's norm_stats.json, with one set of statistics for each robot it names."""
    from .policy_info import _beside

    saved = _beside(folder, "norm_stats.json")
    tags = saved.get("metadata_by_tag")
    if not isinstance(tags, dict):
        return {}, {}
    mode = _NORM_STATS_MODES.get(str(saved.get("norm_mode")), str(saved.get("norm_mode")))
    found: dict[str, dict] = {}
    names: dict[str, list[str]] = {}
    for tag, info in tags.items():
        for kind, fallback in (("state", "observation.state"), ("action", "action")):
            stats = info.get(f"{kind}_stats") if isinstance(info, dict) else None
            if not isinstance(stats, dict):
                continue
            key = str(info.get(f"{kind}_key") or fallback)
            key = key if len(tags) == 1 else f"{tag}/{key}"
            good = {
                s: [float(x) if math.isfinite(x) else str(float(x)) for x in v]
                for s, v in stats.items()
                if s in NAMES and isinstance(v, list) and len(v) <= 10_000 and all(isinstance(x, (int, float)) for x in v)
            }
            found[key] = {"file": {"kind": kind, "mode": mode, "stats": good, "from": "norm_stats.json"}}
            if listed := _names(stats.get("names")):
                names[key] = listed
    return found, names


def _agree(x: dict, y: dict) -> bool:
    used = USED.get(x["mode"], set(NAMES)) | {"mask"}
    return all(_same_values(x["stats"][s], y["stats"][s]) for s in used & x["stats"].keys() & y["stats"].keys())


def read(path: Path, tensors: list) -> dict[str, Any] | None:
    """{"features": {name: {kind, mode, stats, from, names?}}, "notes": []} for a model, or None.

    ``tensors`` are the weights' own, which is where older checkpoints keep statistics.
    The action's come from the postprocessor, which turns the model's output into
    commands, and the state's from the preprocessor.
    """
    from .policy_info import _beside

    folder = path if path.is_dir() else path.parent
    notes: list[str] = []
    config = _beside(folder, "config.json")
    found, names = _processors(folder, notes)
    if not any(e["stats"] for by in found.values() for e in by.values()):
        inside = _buffers(tensors, config)
        if not inside:
            inside, listed = _norm_stats(folder)
            names = {**listed, **names}
        for key, by in inside.items():
            found[key] = by
    features = {}
    for key, by in sorted(found.items()):
        kind = next(iter(by.values()))["kind"]
        first = ("postprocessor", "preprocessor") if kind == "action" else ("preprocessor", "postprocessor")
        ordered = sorted(by.items(), key=lambda s: (not s[1]["stats"], first.index(s[0]) if s[0] in first else 0))
        entry = dict(ordered[0][1])
        for _, other in ordered[1:]:
            if not _agree(entry, other):
                notes.append(f"{path.name}: {entry['from']} and {other['from']} disagree about {key}; {entry['from']} is compared.")
        listed = names.get(key) or names.get(kind) or _names(config.get(f"{kind}_feature_names"))
        if listed and all(len(v) == len(listed) for v in entry["stats"].values()):
            entry["names"] = listed
        features[key] = entry
    if not features and not notes:
        return None
    return {"features": features, "notes": notes}


def problem(saved: Any) -> str | None:
    """What is wrong with a recording's ``policy.normalization``, or None."""
    def entry(x):
        return (isinstance(x, dict) and x.get("kind") in ("state", "action") and isinstance(x.get("stats"), dict)
                and isinstance(x.get("mode"), (str, type(None))) and ("names" not in x or _names(x["names"]))
                and all(k in NAMES and isinstance(v, list) and all(isinstance(n, (int, float, str)) for n in v)
                        for k, v in x["stats"].items()))

    good = (isinstance(saved, dict) and isinstance(saved.get("features"), dict) and all(map(entry, saved["features"].values()))
            and isinstance(saved.get("notes", []), list) and all(isinstance(n, str) for n in saved.get("notes", [])))
    return None if good else "its normalisation statistics are not valid"


# --- comparing -----------------------------------------------------------------------------------


def _same(x: Any, y: Any) -> bool:
    if isinstance(x, str) or isinstance(y, str):
        return x == y
    return math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9)  # the same number saved as float32 and float64


def _same_values(x: list, y: list) -> bool:
    return len(x) == len(y) and all(map(_same, x, y))


def _matters(entry: dict) -> bool:
    """Whether running the model depends on this entry."""
    return entry["mode"] != "IDENTITY" and bool(entry["stats"] or entry["mode"])


def _feature(key: str, x: dict | None, y: dict | None) -> dict[str, Any] | None:
    one = x or y
    row = {"feature": key, "kind": one["kind"], "mode": {"a": x and x["mode"], "b": y and y["mode"]}, "statistics": []}
    if not (x and y):
        return {**row, "status": "only in A" if x else "only in B"} if _matters(one) else None
    used = USED.get(x["mode"], set(NAMES)) | USED.get(y["mode"], set(NAMES))
    if used:
        used = used | {"mask"}
    names = x.get("names") or y.get("names")
    for s in NAMES:
        u, v = x["stats"].get(s), y["stats"].get(s)
        if u is None and v is None or u is not None and v is not None and _same_values(u, v):
            continue
        width = max(len(u or ()), len(v or ()))
        differing = [
            {"dimension": i, **({"name": names[i]} if names and i < len(names) else {}),
             "a": u[i] if u and i < len(u) else None, "b": v[i] if v and i < len(v) else None}
            for i in range(width)
            if u is None or v is None or i >= len(u) or i >= len(v) or not _same(u[i], v[i])
        ]
        row["statistics"].append({"statistic": s, "used": s in used, "size": {"a": u and len(u), "b": v and len(v)},
                                  "differing": differing})
    # A mode reads nothing from a model that lacks its statistics.
    lacking = [t for t, e in (("a", x), ("b", y)) if _matters(e) and not e["stats"]]
    if x["mode"] != y["mode"] or len(lacking) == 1 or any(s["used"] for s in row["statistics"]):
        status = "differs"
    elif len(lacking) == 2:
        status = "not compared"
    else:
        status = "unused differ" if row["statistics"] else "same"
    return {**row, "status": status}


def compare(a: dict | None, b: dict | None) -> dict[str, Any] | None:
    """How two models' statistics differ, or None if neither holds anything that matters.

    status is "differs", "only in A", "only in B", "same" or "not compared".
    """
    x, y = (dict((side or {}).get("features", {})) for side in (a, b))
    notes = [n for side in (a, b) for n in (side or {}).get("notes", [])]
    held = [any(_matters(e) for e in side.values()) for side in (x, y)]
    rows = [row for key in sorted({*x, *y}) if (row := _feature(key, x.get(key), y.get(key)))]
    if not any(held) and not notes and all(r["status"] == "same" for r in rows):
        return None
    if held[0] != held[1]:
        status = "only in A" if held[0] else "only in B"
    elif any(r["status"] in ("differs", "only in A", "only in B") for r in rows):
        status = "differs"
    elif not any(held) or any(r["status"] == "not compared" for r in rows):
        status = "not compared" if notes or any(held) else "same"
    else:
        status = "same"
    return {"status": status, "features": rows, "notes": list(dict.fromkeys(notes))}


# --- text ----------------------------------------------------------------------------------------


def _short(x: Any, y: Any) -> tuple[str, str]:
    def text(v, digits):
        return "-" if v is None else v if isinstance(v, str) else f"{v:.{digits}g}"

    for digits in (4, 7, 12):
        pair = text(x, digits), text(y, digits)
        if pair[0] != pair[1]:
            break
    return pair


def _listed(words: list[str]) -> str:
    return "".join(words) if len(words) < 2 else ", ".join(words[:-1]) + " and " + words[-1]


def _table(row: dict, names: list[str]) -> list[str]:
    shown = [s for s in row["statistics"] if s["used"]]
    cells = [{d["dimension"]: d for d in s["differing"]} for s in shown]
    dims = sorted({i for c in cells for i in c})
    if not dims:
        return []
    labels = {i: d.get("name") for c in cells for i, d in c.items()}
    table = [["", *(f"{s['statistic']} {names[0]} → {names[1]}" for s in shown)]]
    for i in dims[:SHOWN]:
        label = f"[{i}]" + (f" {labels[i]}" if labels.get(i) else "")
        table.append([label, *(" → ".join(_short(c[i]["a"], c[i]["b"])) if i in c else "same" for c in cells)])
    widths = [max(len(r[k]) for r in table) for k in range(len(table[0]))]
    out = ["    " + "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in table]
    if len(dims) > SHOWN:
        out.append(f"    and {len(dims) - SHOWN} more dimensions (--json lists all)")
    return out


def lines(result: dict | None, names: list[str]) -> list[str]:
    """The text report of ``compare``. Empty if there is nothing to say."""
    if not result:
        return []
    rows, status = result["features"], result["status"]
    out: list[str] = []
    if status in ("only in A", "only in B"):
        have = 0 if status == "only in A" else 1
        side, other = "ab"[have], "ab"[1 - have]
        what = _listed([r["feature"] for r in rows if r["mode"][side] != "IDENTITY"])
        declared = {r["mode"][other] for r in rows} == {"IDENTITY"}
        out.append(f"NORMALISATION DIFFERS: only {names[have]} normalises {what}. "
                   + (f"{names[1 - have]} states IDENTITY (no normalisation)." if declared
                      else f"No statistics were found for {names[1 - have]}."))
    elif status == "differs":
        out.append("NORMALISATION DIFFERS: matching weights would still give different actions.")
    elif status == "same":
        kinds = _listed(sorted({r["kind"] for r in rows}, reverse=True))
        if kinds:
            out.append(f"Normalisation: the same for {kinds}.")
    else:
        out.append("Normalisation statistics couldn't be compared.")
    for r in rows:
        if status in ("only in A", "only in B"):
            break
        modes = r["mode"]
        if r["status"] in ("only in A", "only in B"):
            out.append(f"  {r['feature']}: only in {names[0 if r['status'] == 'only in A' else 1]}")
        elif r["status"] == "differs":
            mode = (f"mode {modes['a'] or 'not stated'} vs {modes['b'] or 'not stated'}" if modes["a"] != modes["b"]
                    else f"mode {modes['a'] or 'not stated'}")
            used = [s for s in r["statistics"] if s["used"]]
            said = [mode]
            if used:
                dims = {d["dimension"] for s in used for d in s["differing"]}
                width = max(max(s["size"]["a"] or 0, s["size"]["b"] or 0) for s in used)
                said.append(f"{_listed([s['statistic'] for s in used])} differ in {len(dims)} of {width} dimensions")
                sizes = {(s["size"]["a"], s["size"]["b"]) for s in used if None not in s["size"].values()}
                said += [f"{x} values vs {y}" for x, y in sorted(sizes) if x != y]
            out.append(f"  {r['feature']}: {'; '.join(said)}")
            # Long names, such as a snapshot's hash, would make the table too wide to read.
            out += _table(r, names if max(map(len, names)) <= 12 else ["A", "B"])
        unused = [s["statistic"] for s in r["statistics"] if not s["used"]]
        if unused:
            reader = f"mode {modes['a'] or 'not stated'} doesn't read" if modes["a"] == modes["b"] else "neither mode reads"
            also = "" if r["status"] == "differs" else "only "
            out.append(f"  {r['feature']}: {also}{_listed(unused)} {'also ' if not also else ''}differ, which {reader}.")
    if status == "differs" and max(map(len, names)) > 12 and any("→" in line for line in out):
        out.insert(1, f"  A is {names[0]}, B is {names[1]}.")
    return out + result["notes"]
