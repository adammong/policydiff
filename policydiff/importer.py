"""Import recordings from any registered adapter into validated PolicyDiff JSON."""

from __future__ import annotations

import base64
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
import difflib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from typing import Any, TextIO
from xml.etree import ElementTree

from .adapters import (
    EpisodeRef,
    FieldMapping,
    UnitSpec,
    _apply_mapping_to_run,
    _expand_parquet_fields,
    _lerobot_mapped_names,
    _lerobot_outcome,
    _resampled_outcome,
    _infer_tabular_schema,
    _lerobot_feature_names,
    _lerobot_layout,
    _read_native_payload,
    _read_tabular_headers_and_rows,
    _collect_dataset_rows,
    _read_shard_rows,
    _require_extra,
    _try_import,
    _extract_joint_state_group,
    detect_adapter,
    get_adapter,
)
from .artifacts import Issue, check, check_pair, validate
from .import_report import ImportReport, Record
from .labels import apply_labels, read_labels
from .ros_commands import fallback_note, friendly_name, read_run
from .policy_info import attach, load_policies
from .recorder import FORMAT_VERSION, Run, _validate_dt, _write_json
from .ros_topics import open_mcap
from .simreal import tracking
from .tabular import resample_samples


def _is_close_dt(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


_FIELD_MAPPING_KEYS = frozenset({"state", "action", "renames", "units"})
_IMPORT_MAPPING_KEYS = _FIELD_MAPPING_KEYS | frozenset(
    {"dt", "reorder", "lag_trim", "task", "seed"}
)
_UNIT_RE = re.compile(r"^(?P<base>.+?)\s*\((?P<unit>[^()]+)\)\s*$")
_UNIT_CONVERSIONS: dict[tuple[str, str], float] = {
    ("deg", "rad"): math.pi / 180.0,
    ("rad", "deg"): 180.0 / math.pi,
    ("mm", "m"): 0.001,
    ("m", "mm"): 1000.0,
    ("cm", "m"): 0.01,
    ("m", "cm"): 100.0,
    ("km", "m"): 1000.0,
    ("m", "km"): 0.001,
}


@dataclass(frozen=True)
class LagTrimSpec:
    """Leading-sample trim applied to one side to compensate for clock lag."""

    side: str
    samples: int

    def __post_init__(self) -> None:
        if self.side not in ("a", "b"):
            raise ValueError(f"lag_trim.side must be 'a' or 'b', got {self.side!r}")
        if (
            isinstance(self.samples, bool)
            or not isinstance(self.samples, int)
            or self.samples < 0
        ):
            raise ValueError(
                f"lag_trim.samples must be a non-negative integer, got {self.samples!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"side": self.side, "samples": self.samples}


def _serialize_unit_spec(spec: UnitSpec) -> str | float | dict[str, Any]:
    if spec.unit is not None and math.isclose(spec.scale, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        return spec.unit
    if spec.unit is None:
        return float(spec.scale)
    return {"unit": spec.unit, "scale": float(spec.scale)}


@dataclass
class ImportMapping:
    """Saved import configuration extending FieldMapping with alignment choices."""

    field_mapping: FieldMapping | None = None
    dt: float | None = None
    reorder: bool = False
    lag_trim: LagTrimSpec | None = None
    task: str | None = None
    seed: int | None = None

    def is_empty(self) -> bool:
        fm = self.field_mapping
        has_fm = fm is not None and bool(
            fm.state or fm.action or fm.renames or fm.units
        )
        return not (
            has_fm
            or self.dt is not None
            or self.reorder
            or (self.lag_trim is not None and self.lag_trim.samples > 0)
            or self.task is not None
            or self.seed is not None
        )

    def ensure_field_mapping(self) -> FieldMapping:
        if self.field_mapping is None:
            self.field_mapping = FieldMapping()
        return self.field_mapping

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        fm = self.field_mapping
        if fm is not None:
            if fm.state:
                out["state"] = list(fm.state)
            if fm.action:
                out["action"] = list(fm.action)
            if fm.renames:
                out["renames"] = dict(fm.renames)
            if fm.units:
                out["units"] = {
                    k: _serialize_unit_spec(v) for k, v in fm.units.items()
                }
        if self.dt is not None:
            out["dt"] = float(self.dt)
        if self.reorder:
            out["reorder"] = True
        if self.lag_trim is not None and self.lag_trim.samples > 0:
            out["lag_trim"] = self.lag_trim.to_dict()
        if self.task is not None:
            out["task"] = self.task
        if self.seed is not None:
            out["seed"] = int(self.seed)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImportMapping:
        if not isinstance(data, dict):
            raise ValueError("Import mapping must be a JSON/YAML object")
        unknown = set(data) - _IMPORT_MAPPING_KEYS
        if unknown:
            raise ValueError(
                f"Unknown import-mapping keys: {', '.join(sorted(unknown))}"
            )
        fm_data = {k: data[k] for k in _FIELD_MAPPING_KEYS if k in data}
        fm = FieldMapping.from_dict(fm_data) if fm_data else None
        dt_val = None
        if data.get("dt") is not None:
            dt_val = float(_validate_dt(data["dt"]))
        reorder_raw = data.get("reorder", False)
        if not isinstance(reorder_raw, bool):
            raise ValueError(f"Mapping 'reorder' must be a boolean, got {reorder_raw!r}")
        lag_trim: LagTrimSpec | None = None
        if data.get("lag_trim") is not None:
            lt_raw = data["lag_trim"]
            if not isinstance(lt_raw, dict):
                raise ValueError("Mapping 'lag_trim' must be a mapping with 'side' and 'samples'")
            unknown_lt = set(lt_raw) - {"side", "samples"}
            if unknown_lt:
                raise ValueError(
                    f"Unknown lag_trim keys: {', '.join(sorted(unknown_lt))}"
                )
            if "side" not in lt_raw or "samples" not in lt_raw:
                raise ValueError("Mapping 'lag_trim' requires both 'side' and 'samples'")
            lag_trim = LagTrimSpec(side=lt_raw["side"], samples=lt_raw["samples"])
        task_val = data.get("task")
        if task_val is not None and (not isinstance(task_val, str) or not task_val.strip()):
            raise ValueError(f"Mapping 'task' must be a non-empty string, got {task_val!r}")
        seed_val = data.get("seed")
        if seed_val is not None and (
            isinstance(seed_val, bool) or not isinstance(seed_val, int)
        ):
            raise ValueError(f"Mapping 'seed' must be an integer, got {seed_val!r}")
        return cls(
            field_mapping=fm,
            dt=dt_val,
            reorder=reorder_raw,
            lag_trim=lag_trim,
            task=task_val,
            seed=seed_val,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ImportMapping:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing mapping file {p}")
        text = p.read_text(encoding="utf8")
        ext = p.suffix.lower()
        if ext == ".json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {p}: {exc}") from exc
        elif ext in (".yaml", ".yml"):
            yaml = _require_extra("yaml", "yaml", "YAML mapping files")
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {p}: {exc}") from exc
        else:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Unsupported mapping file extension {ext!r}; use .json, .yaml, or .yml"
                ) from exc
        return cls.from_dict(data)


def load_import_mapping(
    mapping: ImportMapping | FieldMapping | dict[str, Any] | str | Path | None,
) -> ImportMapping | None:
    """Normalize an ImportMapping, FieldMapping, dict, or JSON/YAML path."""
    if mapping is None or isinstance(mapping, ImportMapping):
        return mapping
    if isinstance(mapping, FieldMapping):
        return ImportMapping(field_mapping=copy.deepcopy(mapping))
    if isinstance(mapping, dict):
        return ImportMapping.from_dict(mapping)
    if isinstance(mapping, (str, Path)):
        return ImportMapping.from_file(mapping)
    raise TypeError(
        f"Expected ImportMapping, FieldMapping, dict, path, or None, got {type(mapping).__name__}"
    )


def default_map_filename() -> str:
    """Return default saved mapping filename (.yaml when PyYAML is available, else .json)."""
    return "policydiff-map.yaml" if _try_import("yaml") is not None else "policydiff-map.json"


def save_import_mapping(imp_map: ImportMapping, path: str | Path) -> Path:
    """Write an ImportMapping to YAML (requires PyYAML) or JSON."""
    p = Path(path)
    payload = imp_map.to_dict()
    ext = p.suffix.lower()
    if ext in (".yaml", ".yml"):
        yaml = _require_extra("yaml", "yaml", "YAML mapping files")
        content = yaml.safe_dump(payload, sort_keys=False)
    elif ext == ".json":
        content = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    else:
        raise ValueError(
            f"Unsupported mapping file extension {ext!r}; use .json, .yaml, or .yml"
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf8")
    return p


def _clone_import_mapping(imp_map: ImportMapping | None) -> ImportMapping:
    if imp_map is None:
        return ImportMapping()
    return copy.deepcopy(imp_map)


def _split_unit(name: str) -> tuple[str, str | None]:
    match = _UNIT_RE.match(name)
    if not match:
        return name.strip(), None
    return match.group("base").strip(), match.group("unit").strip()


def _unit_conversion_scale(src_unit: str, dst_unit: str) -> float | None:
    s = src_unit.lower()
    d = dst_unit.lower()
    if s == d:
        return 1.0
    return _UNIT_CONVERSIONS.get((s, d))


def _load_robot_joints(robot_path: str | Path) -> list[str]:
    """Load movable joint names from a URDF (stdlib) or MJCF/xacro/SDF model."""
    p = Path(robot_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing robot description {p}")
    from .description import load_model, urdf_movable_joints

    if p.suffix.lower() == ".urdf":
        try:
            root = ElementTree.parse(p).getroot()
        except ElementTree.ParseError as exc:
            raise ValueError(f"Malformed URDF XML in {p}: {exc}") from exc
        if root.tag != "robot":
            raise ValueError(f"Expected a URDF <robot> in {p}")
        joints = urdf_movable_joints(root)
        if not joints:
            raise ValueError(f"No movable joints found in URDF {p}")
        return joints

    mj = _require_extra("mujoco", "sim", "loading non-URDF robot descriptions")
    model = load_model(p)
    joints = [
        name
        for i in range(model.njnt)
        if (name := mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i))
    ]
    if not joints:
        raise ValueError(f"No named joints found in robot description {p}")
    return joints


def _is_tty(stream: Any) -> bool:
    isatty = getattr(stream, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


class _PromptEOF(Exception):
    """Raised when interactive input hits EOF."""


def _ask(prompt: str, *, out: TextIO | None = None) -> str:
    if out is not None:
        try:
            out.flush()
        except OSError:
            pass
    try:
        return input(prompt).strip()
    except EOFError as exc:
        raise _PromptEOF() from exc


def _ask_yes_no(prompt: str, *, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        ans = _ask(f"{prompt} {hint}: ").lower()
        if not ans:
            return default
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  Please answer y or n.")


def _ask_float(prompt: str, *, default: float | None = None) -> float | None:
    suffix = f" [{default:g}]" if default is not None else ""
    while True:
        ans = _ask(f"{prompt}{suffix}: ")
        if not ans:
            return default
        if ans.lower() in ("s", "skip"):
            return None
        try:
            return float(_validate_dt(float(ans)))
        except ValueError:
            print("  Enter a positive interval in seconds (1e-5..60), or 'skip'.")


def _ask_int(prompt: str, *, default: int) -> int:
    while True:
        ans = _ask(f"{prompt} [{default}]: ")
        if not ans:
            return default
        try:
            return int(ans)
        except ValueError:
            print("  Enter an integer.")


def _ask_scale(prompt: str, *, default: float | None = None) -> float | None:
    suffix = f" [{default:g}]" if default is not None else ""
    while True:
        ans = _ask(f"{prompt}{suffix}: ")
        if not ans:
            return default
        if ans.lower() in ("s", "skip"):
            return None
        try:
            val = float(ans)
        except ValueError:
            print("  Enter a finite numeric scale factor, or 'skip'.")
            continue
        if not math.isfinite(val):
            print("  Scale factor must be finite.")
            continue
        return val


def _apply_renames_to_episode(
    ep: dict[str, Any], renames: dict[str, str]
) -> dict[str, Any]:
    if not renames or "signals" not in ep:
        return ep
    out = copy.deepcopy(ep)
    new_groups: list[list[str]] = []
    for g in out["signals"]:
        renamed = [renames.get(name, name) for name in g]
        if len(set(renamed)) != len(renamed):
            raise ValueError(f"Duplicate signal name after renaming: {renamed}")
        new_groups.append(renamed)
    out["signals"] = new_groups
    return out


def _apply_units_to_episode(
    ep: dict[str, Any], units: dict[str, UnitSpec]
) -> dict[str, Any]:
    if not units or "signals" not in ep:
        return ep
    out = copy.deepcopy(ep)
    state_names, action_names = out["signals"]
    n_s = len(state_names)
    n_a = len(action_names)
    new_state: list[str] = []
    state_scales: list[float] = []
    for name in state_names:
        spec = units.get(name)
        if spec is not None:
            new_state.append(spec.format_label(name))
            state_scales.append(float(spec.scale))
        else:
            new_state.append(name)
            state_scales.append(1.0)
    new_action: list[str] = []
    action_scales: list[float] = []
    for name in action_names:
        spec = units.get(name)
        if spec is not None:
            new_action.append(spec.format_label(name))
            action_scales.append(float(spec.scale))
        else:
            new_action.append(name)
            action_scales.append(1.0)
    if len(set(new_state)) != len(new_state) or len(set(new_action)) != len(new_action):
        raise ValueError("Duplicate signal name after applying units")
    out["signals"] = [new_state, new_action]
    need_scale = any(s != 1.0 for s in state_scales) or any(s != 1.0 for s in action_scales)
    if need_scale:
        for run in out["runs"]:
            new_frames = []
            for row in run["frames"]:
                reward = row[0]
                s_vals = [float(v) * sc for v, sc in zip(row[1 : 1 + n_s], state_scales)]
                a_vals = [
                    float(v) * sc
                    for v, sc in zip(row[1 + n_s : 1 + n_s + n_a], action_scales)
                ]
                new_frames.append([reward, *s_vals, *a_vals, row[-1]])
            run["frames"] = new_frames
    return out


def _trim_episode_leading(ep: dict[str, Any], samples: int) -> dict[str, Any]:
    """Drop the first ``samples`` frames from each run in an episode."""
    if samples <= 0:
        return ep
    out = copy.deepcopy(ep)
    generic = "signals" in out
    for run in out["runs"]:
        frames = run["frames"]
        if len(frames) - samples < 2:
            raise ValueError(
                f"Cannot trim {samples} leading sample(s) from run {run.get('name')!r} "
                f"with only {len(frames)} frame(s)"
            )
        new_frames = frames[samples:]
        run["frames"] = new_frames
        if generic:
            run["score"] = sum(float(row[0]) for row in new_frames)
        else:
            run["score"] = sum(float(row[34]) for row in new_frames)
        if isinstance(run.get("timestamps"), list):
            ts = run["timestamps"][samples:]
            if ts and abs(ts[0]) > 0.0 and len(run["timestamps"]) > samples:
                orig_t0 = float(run["timestamps"][0])
                # If trimming brought timestamps closer to zero (e.g. pre-roll starting at -0.15s),
                # keep the sliced values; otherwise preserve the original start time.
                if abs(float(ts[0])) >= abs(orig_t0):
                    offset = float(ts[0]) - orig_t0
                    ts = [round(float(t) - offset, 9) for t in ts]
            run["timestamps"] = ts
        if isinstance(run.get("alt_actions"), list):
            run["alt_actions"] = run["alt_actions"][samples:]
        skel = run.get("skeleton")
        if isinstance(skel, dict) and isinstance(skel.get("poses"), list):
            skel["poses"] = skel["poses"][samples:]
    if isinstance(out.get("timestamps"), list):
        out["timestamps"] = out["timestamps"][samples:]
    if isinstance(out.get("same_input"), list):
        out["same_input"] = out["same_input"][samples:]
    return out


def _estimate_lag_between_runs(
    ep_a: dict[str, Any],
    ep_b: dict[str, Any],
    *,
    run_a: dict[str, Any] | None = None,
    run_b: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """A clock lag that most moving signals agree on, or None.

    One signal that shifting happens to suit is usually the one that changed, so a lag counts
    only when more than half of the moving signals show it and it brings each of them together.
    """
    if "signals" not in ep_a or "signals" not in ep_b:
        return None
    if ep_a["signals"] != ep_b["signals"]:
        return None
    dt_a, dt_b = float(ep_a["dt"]), float(ep_b["dt"])
    if not _is_close_dt(dt_a, dt_b):
        return None
    ra = run_a if run_a is not None else ep_a["runs"][0]
    rb = run_b if run_b is not None else ep_b["runs"][0]
    min_len = min(len(ra["frames"]), len(rb["frames"]))
    max_shift = min(20, (min_len - 3) // 2)
    if max_shift < 1:
        return None
    names = ep_a["signals"][0]
    spreads = []
    for i in range(len(names)):
        values = [[row[1 + i] for row in run["frames"]] for run in (ra, rb)]
        spreads.append(max(max(v) - min(v) for v in values))
    moving = [n for n, spread in zip(names, spreads) if spread > 0.1 * max(spreads, default=0.0)]
    aligned: list[dict[str, Any]] = []
    for sig in moving:
        try:
            res = tracking(ra, rb, sig, dt_a, max_shift=max_shift, signals=ep_a["signals"])
        except ValueError:
            continue
        if res.get("lag_seconds") is None:
            continue
        shift = int(round(res["lag_seconds"] / dt_a))
        # A best shift at the edge of the search is not a lag that was found.
        if not 0 < abs(shift) < max_shift or res["aligned_rmse"] >= 0.5 * res["rmse"]:
            continue
        aligned.append(
            {
                "signal": sig,
                "lag_seconds": float(res["lag_seconds"]),
                "shift_samples": shift,
                "rmse": float(res["rmse"]),
                "aligned_rmse": float(res["aligned_rmse"]),
                "samples": int(res["samples"]),
            }
        )
    best, support = None, 0
    for c in aligned:
        near = sum(
            abs(o["shift_samples"] - c["shift_samples"]) <= 1 and o["shift_samples"] * c["shift_samples"] > 0
            for o in aligned
        )
        if near > support:
            best, support = c, near
    if 2 * support <= len(moving):
        return None
    return {**best, "agreeing": support, "moving": len(moving)}


def _find_unit_mismatches(
    sig_a: list[str], sig_b: list[str]
) -> list[tuple[str, str, str, str]]:
    """Return (name_a, name_b, unit_a, unit_b) where base names match but units differ."""
    by_base_a: dict[str, tuple[str, str]] = {}
    for name in sig_a:
        base, unit = _split_unit(name)
        if unit is not None:
            by_base_a[base.lower()] = (name, unit)
    mismatches: list[tuple[str, str, str, str]] = []
    for name_b in sig_b:
        if name_b in sig_a:
            continue
        base_b, unit_b = _split_unit(name_b)
        if unit_b is None:
            continue
        match = by_base_a.get(base_b.lower())
        if match is None:
            continue
        name_a, unit_a = match
        if unit_a.lower() != unit_b.lower():
            mismatches.append((name_a, name_b, unit_a, unit_b))
    return mismatches


def _robot_alignment_summary(
    signal_names: list[str], robot_joints: list[str]
) -> tuple[list[str], list[tuple[str, list[str]]], list[str]]:
    """Compare state signals against robot joint names (ignoring unit suffix)."""
    robot_set = set(robot_joints)
    matched: list[str] = []
    unmatched: list[tuple[str, list[str]]] = []
    used_joints: set[str] = set()
    for name in signal_names:
        base, _ = _split_unit(name)
        if name in robot_set:
            matched.append(name)
            used_joints.add(name)
        elif base in robot_set:
            matched.append(name)
            used_joints.add(base)
        else:
            suggestions = difflib.get_close_matches(base, robot_joints, n=3, cutoff=0.5)
            unmatched.append((name, suggestions))
    missing_joints = [j for j in robot_joints if j not in used_joints]
    return matched, unmatched, missing_joints


def _prompt_missing_units_for_episodes(
    episodes: list[dict[str, Any]],
    saved_map: ImportMapping,
    *,
    robot_joints: list[str] | None,
    out: TextIO,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Prompt for missing unit suffixes across unique signal names and apply them."""
    applied: list[str] = []
    if not any("signals" in ep for ep in episodes):
        return episodes, applied
    robot_set = set(robot_joints) if robot_joints else set()
    existing_units = saved_map.field_mapping.units if saved_map.field_mapping else {}
    state_missing: list[str] = []
    action_missing: list[str] = []
    seen_s: set[str] = set()
    seen_a: set[str] = set()
    for ep in episodes:
        if "signals" not in ep:
            continue
        for name in ep["signals"][0]:
            if name not in seen_s and _split_unit(name)[1] is None and name not in existing_units:
                state_missing.append(name)
                seen_s.add(name)
        for name in ep["signals"][1]:
            if name not in seen_a and _split_unit(name)[1] is None and name not in existing_units:
                action_missing.append(name)
                seen_a.add(name)
    if not state_missing and not action_missing:
        return episodes, applied

    print("\nMissing units:", file=out)
    new_units: dict[str, UnitSpec] = {}
    for group_label, names in (("state", state_missing), ("action", action_missing)):
        for name in names:
            hint = ""
            if group_label == "state" and robot_set:
                if name in robot_set:
                    hint = " [matches URDF joint]"
                else:
                    close = difflib.get_close_matches(name, list(robot_set), n=1, cutoff=0.5)
                    if close:
                        hint = f" [closest robot joint: {close[0]}]"
            ans = _ask(
                f"  Unit for {group_label} signal {name!r}{hint} (e.g. rad, deg, m, Nm; blank to skip): "
            )
            if ans:
                new_units[name] = UnitSpec(unit=ans)
    if new_units:
        fm = saved_map.ensure_field_mapping()
        fm.units.update(new_units)
        updated = [_apply_units_to_episode(ep, new_units) for ep in episodes]
        summary = ", ".join(f"{k} ({v.unit})" for k, v in new_units.items())
        applied.append(f"added units: {summary}")
        return updated, applied
    return episodes, applied


def _prompt_robot_alignment(
    ep: dict[str, Any],
    robot_joints: list[str],
    saved_map: ImportMapping,
    *,
    out: TextIO,
) -> tuple[dict[str, Any], list[str]]:
    """Report state signal alignment with robot joints and offer fuzzy renames."""
    applied: list[str] = []
    if "signals" not in ep:
        return ep, applied
    state_signals = ep["signals"][0]
    matched, unmatched, missing = _robot_alignment_summary(state_signals, robot_joints)
    print(
        f"\nRobot model check ({len(robot_joints)} joint(s)): "
        f"{len(matched)} matched, {len(unmatched)} unmatched signal(s), {len(missing)} unused joint(s).",
        file=out,
    )
    if missing:
        print(f"  robot joints without matching signal: {', '.join(missing)}", file=out)
    renames: dict[str, str] = {}
    for sig, suggestions in unmatched:
        base, unit = _split_unit(sig)
        if suggestions:
            top = suggestions[0]
            target_label = f"{top} ({unit})" if unit else top
            alts = f" (alternatives: {', '.join(suggestions[1:])})" if len(suggestions) > 1 else ""
            ans = _ask(
                f"  Signal {sig!r} not in robot joints; rename to [{target_label}]{alts} "
                "(Enter=accept, name=custom, s=skip): "
            )
            if not ans:
                renames[sig] = target_label
            elif ans.lower() in ("s", "skip", "n", "no"):
                continue
            else:
                renames[sig] = ans
        else:
            ans = _ask(
                f"  Signal {sig!r} not in robot joints (enter robot joint name to rename, blank to keep): "
            )
            if ans:
                renames[sig] = f"{ans} ({unit})" if unit and _split_unit(ans)[1] is None else ans
    if renames:
        fm = saved_map.ensure_field_mapping()
        fm.renames.update(renames)
        ep = _apply_renames_to_episode(ep, renames)
        applied.append(
            "renamed signals for robot model: "
            + ", ".join(f"{k} -> {v}" for k, v in renames.items())
        )
    return ep, applied


def _interactive_wizard_single(
    episodes: list[dict[str, Any]],
    saved_map: ImportMapping,
    *,
    robot_joints: list[str] | None,
    dt_override: float | None,
    save_map_path: Path | None,
    out: TextIO,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Walk through single-file/paired-native issues interactively."""
    applied: list[str] = []
    cur_eps = [copy.deepcopy(ep) for ep in episodes]
    aborted = False
    try:
        # 1. Irregular timestamps / dt mismatch
        for idx, ep in enumerate(cur_eps):
            ep_issues = [
                i for i in check(ep) if i.code in ("irregular_timestamps", "dt_mismatch")
            ]
            if ep_issues:
                suggested = dt_override
                if suggested is None:
                    for i in ep_issues:
                        if i.fix and i.fix.get("op") == "resample" and i.fix.get("dt"):
                            suggested = float(i.fix["dt"])
                            break
                print(f"\nTimestamp issue in episode {idx}:", file=out)
                for i in ep_issues:
                    print(f"  {format_issue(i)}", file=out)
                target = _ask_float("  Resample to uniform dt (seconds, or 'skip')", default=suggested)
                if target is not None:
                    cur_eps[idx] = _resample_episode_dict(ep, target)
                    saved_map.dt = target
                    applied.append(f"resampled episode {idx} to uniform dt={target:g}s")

        # 2. Robot joint alignment
        if robot_joints:
            new_eps = []
            for ep in cur_eps:
                ep, r_applied = _prompt_robot_alignment(ep, robot_joints, saved_map, out=out)
                new_eps.append(ep)
                applied.extend(r_applied)
            cur_eps = new_eps

        # 3. Missing units
        cur_eps, u_applied = _prompt_missing_units_for_episodes(
            cur_eps, saved_map, robot_joints=robot_joints, out=out
        )
        applied.extend(u_applied)

        # 4. Clock lag on paired native episode
        for idx, ep in enumerate(cur_eps):
            if len(ep.get("runs", [])) != 2:
                continue
            origin_warnings = [
                i for i in check(ep) if i.code == "time_origin_mismatch"
            ]
            lag_info = _estimate_lag_between_runs(
                ep, ep, run_a=ep["runs"][0], run_b=ep["runs"][1]
            )
            if not origin_warnings and lag_info is None:
                continue
            print(f"\nClock lag check (episode {idx}):", file=out)
            for w in origin_warnings:
                print(f"  {format_issue(w)}", file=out)
            if lag_info is None:
                print("  no lag that most signals agree on, so no trim is offered", file=out)
            else:
                print(
                    f"  estimated via tracking({lag_info['signal']!r}), with {lag_info['agreeing']} of "
                    f"{lag_info['moving']} moving signals agreeing: "
                    f"lag={lag_info['lag_seconds']:+.4g}s ({lag_info['shift_samples']:+d} sample(s)), "
                    f"rmse={lag_info['rmse']:.4g} -> aligned_rmse={lag_info['aligned_rmse']:.4g}",
                    file=out,
                )
                shift = lag_info["shift_samples"]
                if shift != 0:
                    side = "b" if shift > 0 else "a"
                    run_idx = 1 if side == "b" else 0
                    trim_n = abs(shift)
                    if len(ep["runs"][run_idx]["frames"]) - trim_n >= 2:
                        if _ask_yes_no(
                            f"  Trim {trim_n} leading sample(s) from run {side.upper()}?",
                            default=False,
                        ):
                            single_run_ep = dict(ep, runs=[ep["runs"][run_idx]])
                            trimmed = _trim_episode_leading(single_run_ep, trim_n)
                            ep = copy.deepcopy(ep)
                            ep["runs"][run_idx] = trimmed["runs"][0]
                            cur_eps[idx] = ep
                            saved_map.lag_trim = LagTrimSpec(side=side, samples=trim_n)
                            applied.append(
                                f"trimmed {trim_n} leading sample(s) from run {side.upper()} (lag={lag_info['lag_seconds']:+.4g}s)"
                            )

        # 5. Prompt to save mapping file
        if save_map_path is None and not saved_map.is_empty():
            default_name = default_map_filename()
            if _ask_yes_no(f"\nSave choices to a mapping file ({default_name})?", default=True):
                written = _prompt_save_mapping(saved_map, default_name, out=out)
                if written is not None:
                    print(f"Saved mapping to {written}", file=out)
    except _PromptEOF:
        print("\nInput ended (EOF); stopping interactive prompts.", file=out)
        aborted = True
    return cur_eps, applied, aborted


def _interactive_wizard_pair(
    ep_a: dict[str, Any],
    ep_b: dict[str, Any],
    saved_map: ImportMapping,
    *,
    robot_joints: list[str] | None,
    dt_override: float | None,
    save_map_path: Path | None,
    out: TextIO,
) -> tuple[dict[str, Any], dict[str, Any], list[str], bool]:
    """Walk through all pair import issues interactively."""
    applied: list[str] = []
    cur_a, cur_b = copy.deepcopy(ep_a), copy.deepcopy(ep_b)
    raw_a, raw_b = cur_a, cur_b
    aborted = False
    try:
        # 1. Irregular timestamps on either side
        for side_label in ("A", "B"):
            ep = cur_a if side_label == "A" else cur_b
            side_issues = [
                i for i in check(ep) if i.code in ("irregular_timestamps", "dt_mismatch")
            ]
            if not side_issues:
                continue
            suggested = dt_override
            if suggested is None:
                for i in side_issues:
                    if i.fix and i.fix.get("op") == "resample" and i.fix.get("dt"):
                        suggested = float(i.fix["dt"])
                        break
            print(f"\nTimestamp issue on {side_label}:", file=out)
            for i in side_issues:
                print(f"  {format_issue(i)}", file=out)
            target = _ask_float(
                f"  Resample {side_label} to uniform dt (seconds, or 'skip')",
                default=suggested,
            )
            if target is not None:
                resampled = _resample_episode_dict(ep, target)
                if side_label == "A":
                    cur_a = resampled
                else:
                    cur_b = resampled
                saved_map.dt = target
                applied.append(f"resampled {side_label} to uniform dt={target:g}s")

        # 2. Rate mismatch (dt_mismatch) between A and B
        pair_issues = check_pair(cur_a, cur_b)
        dt_issues = [
            i
            for i in pair_issues
            if i.code == "dt_mismatch" and not i.location.startswith(("a.", "b."))
        ]
        if dt_issues:
            suggested = (
                dt_override
                if dt_override is not None
                else _suggested_pair_dt(dt_issues[0], cur_a, cur_b)
            )
            print("\nSampling rate mismatch:", file=out)
            print(f"  {format_issue(dt_issues[0])}", file=out)
            target = _ask_float(
                "  Shared target dt to resample to (seconds, or 'skip')",
                default=suggested,
            )
            if target is not None:
                cur_a, cur_b, shared = _share_dt((raw_a, raw_b), (cur_a, cur_b), target)
                applied.extend(shared)
                saved_map.dt = target
        elif saved_map.dt is not None and _is_close_dt(float(cur_a["dt"]), float(cur_b["dt"])):
            cur_a, cur_b, _ = _share_dt((raw_a, raw_b), (cur_a, cur_b), float(cur_a["dt"]))
            saved_map.dt = float(cur_a["dt"])

        # 3. Task / seed pairing confirmation
        key_a = (cur_a.get("task"), cur_a.get("seed"))
        key_b = (cur_b.get("task"), cur_b.get("seed"))
        if key_a != key_b:
            print(
                f"\nTask/seed pairing mismatch: A=({key_a[0]!r}, {key_a[1]}) "
                f"vs B=({key_b[0]!r}, {key_b[1]})",
                file=out,
            )
            default_task = str(key_a[0]) if key_a[0] is not None else "Robot"
            default_seed = int(key_a[1]) if isinstance(key_a[1], int) else 0
            if _ask_yes_no("  Pair these recordings under a shared task and seed?", default=True):
                chosen_task = _ask(f"  Task [{default_task}]: ") or default_task
                chosen_seed = _ask_int("  Seed", default=default_seed)
                cur_a["task"] = chosen_task
                cur_b["task"] = chosen_task
                cur_a["seed"] = chosen_seed
                cur_b["seed"] = chosen_seed
                saved_map.task = chosen_task
                saved_map.seed = chosen_seed
                applied.append(f"paired as task={chosen_task!r}, seed={chosen_seed}")
        else:
            print(f"\nPairing: task={key_a[0]!r}, seed={key_a[1]}", file=out)

        # 4. Unit mismatches (same base name, different unit suffix)
        if "signals" in cur_a and "signals" in cur_b:
            unit_renames: dict[str, str] = {}
            unit_scales: dict[str, UnitSpec] = {}
            for gi, gname in ((0, "state"), (1, "action")):
                for name_a, name_b, unit_a, unit_b in _find_unit_mismatches(
                    cur_a["signals"][gi], cur_b["signals"][gi]
                ):
                    default_scale = _unit_conversion_scale(unit_b, unit_a)
                    print(
                        f"\nUnit mismatch ({gname}): A has {name_a!r}, B has {name_b!r}",
                        file=out,
                    )
                    scale = _ask_scale(
                        f"  Scale factor to convert B ({unit_b}) -> A ({unit_a}) (or 'skip')",
                        default=default_scale,
                    )
                    if scale is not None:
                        unit_renames[name_b] = name_a
                        unit_scales[name_b] = UnitSpec(unit=None, scale=scale)
            if unit_scales:
                fm = saved_map.ensure_field_mapping()
                fm.renames.update(unit_renames)
                fm.units.update(unit_scales)
                # Scale first while raw name exists, then rename to match A.
                cur_b = _apply_units_to_episode(cur_b, unit_scales)
                cur_b = _apply_renames_to_episode(cur_b, unit_renames)
                applied.append(
                    "converted units on B: "
                    + ", ".join(
                        f"{k} -> {unit_renames[k]} (*{unit_scales[k].scale:g})"
                        for k in unit_renames
                    )
                )

        # 5. Signal name mismatches (fuzzy rename via difflib.get_close_matches)
        if "signals" in cur_a and "signals" in cur_b:
            renames_b: dict[str, str] = {}
            scales_b: dict[str, UnitSpec] = {}
            for gi, gname in ((0, "state"), (1, "action")):
                sa, sb = cur_a["signals"][gi], cur_b["signals"][gi]
                only_a = [s for s in sa if s not in set(sb)]
                only_b = [s for s in sb if s not in set(sa)]
                if not only_b:
                    continue
                remaining_a = list(only_a)
                print(f"\nSignal name mismatch ({gname}):", file=out)
                for name_b in only_b:
                    matches = difflib.get_close_matches(name_b, remaining_a, n=3, cutoff=0.5)
                    if matches:
                        top = matches[0]
                        alts = (
                            f" (alternatives: {', '.join(matches[1:])})"
                            if len(matches) > 1
                            else ""
                        )
                        ans = _ask(
                            f"  Rename B {name_b!r} -> [{top}]{alts} "
                            "(Enter=accept, name=custom, s=skip): "
                        )
                        if not ans:
                            target = top
                        elif ans.lower() in ("s", "skip", "n", "no"):
                            continue
                        else:
                            target = ans
                    else:
                        ans = _ask(
                            f"  No close match for B {name_b!r} "
                            f"(unmatched in A: {', '.join(remaining_a) or 'none'}; enter target or blank to skip): "
                        )
                        if not ans or ans.lower() in ("s", "skip"):
                            continue
                        target = ans
                    renames_b[name_b] = target
                    if target in remaining_a:
                        remaining_a.remove(target)
                    _, unit_src = _split_unit(name_b)
                    _, unit_dst = _split_unit(target)
                    if unit_src and unit_dst and unit_src.lower() != unit_dst.lower():
                        default_scale = _unit_conversion_scale(unit_src, unit_dst)
                        scale = _ask_scale(
                            f"    Units differ ({unit_src} -> {unit_dst}); scale factor (or 'skip')",
                            default=default_scale,
                        )
                        if scale is not None:
                            scales_b[name_b] = UnitSpec(unit=None, scale=scale)
            if renames_b:
                fm = saved_map.ensure_field_mapping()
                fm.renames.update(renames_b)
                if scales_b:
                    fm.units.update(scales_b)
                    cur_b = _apply_units_to_episode(cur_b, scales_b)
                cur_b = _apply_renames_to_episode(cur_b, renames_b)
                applied.append(
                    "renamed signals on B: "
                    + ", ".join(f"{k} -> {v}" for k, v in renames_b.items())
                )

        # 6. Signal order mismatch
        pair_issues = check_pair(cur_a, cur_b)
        order_issues = [i for i in pair_issues if i.code == "signal_order_mismatch"]
        if order_issues and "signals" in cur_a and "signals" in cur_b:
            sa, aa = cur_a["signals"]
            sb, ab = cur_b["signals"]
            if len(sa) == len(sb) and set(sa) == set(sb) and len(aa) == len(ab) and set(aa) == set(ab):
                print("\nSignal order mismatch:", file=out)
                for oi in order_issues:
                    print(f"  {format_issue(oi)}", file=out)
                if _ask_yes_no("  Reorder B's signal columns to match A?", default=True):
                    cur_b = _reorder_episode_signals(cur_b, cur_a["signals"])
                    saved_map.reorder = True
                    applied.append("reordered B's signal columns to match A")

        # 7. Robot URDF/model joint alignment check
        if robot_joints and "signals" in cur_a:
            matched, unmatched, missing = _robot_alignment_summary(
                cur_a["signals"][0], robot_joints
            )
            print(
                f"\nRobot model check ({len(robot_joints)} joint(s)): "
                f"{len(matched)} matched, {len(unmatched)} unmatched signal(s), "
                f"{len(missing)} unused joint(s).",
                file=out,
            )
            if unmatched:
                for sig, suggestions in unmatched:
                    hint = f" (closest: {', '.join(suggestions)})" if suggestions else ""
                    print(f"  unmatched state signal: {sig!r}{hint}", file=out)
            if missing:
                print(f"  robot joints without matching signal: {', '.join(missing)}", file=out)

        # 8. Missing units prompt
        pair_eps, u_applied = _prompt_missing_units_for_episodes(
            [cur_a, cur_b], saved_map, robot_joints=robot_joints, out=out
        )
        cur_a, cur_b = pair_eps
        applied.extend(u_applied)

        # 9. Clock lag estimation via tracking() and leading-offset trim
        origin_warnings = [
            i for i in check_pair(cur_a, cur_b) if i.code == "time_origin_mismatch"
        ]
        lag_info = _estimate_lag_between_runs(cur_a, cur_b)
        if origin_warnings or lag_info is not None:
            print("\nClock lag check:", file=out)
            for w in origin_warnings:
                print(f"  {format_issue(w)}", file=out)
            if lag_info is None:
                print("  no lag that most signals agree on, so no trim is offered", file=out)
            else:
                print(
                    f"  estimated via tracking({lag_info['signal']!r}), with {lag_info['agreeing']} of "
                    f"{lag_info['moving']} moving signals agreeing: "
                    f"lag={lag_info['lag_seconds']:+.4g}s ({lag_info['shift_samples']:+d} sample(s)), "
                    f"rmse={lag_info['rmse']:.4g} -> aligned_rmse={lag_info['aligned_rmse']:.4g}",
                    file=out,
                )
                shift = lag_info["shift_samples"]
                if shift != 0:
                    side = "b" if shift > 0 else "a"
                    trim_n = abs(shift)
                    target_ep = cur_b if side == "b" else cur_a
                    if len(target_ep["runs"][0]["frames"]) - trim_n >= 2:
                        if _ask_yes_no(
                            f"  Trim {trim_n} leading sample(s) from {side.upper()}?",
                            default=False,
                        ):
                            trimmed = _trim_episode_leading(target_ep, trim_n)
                            if side == "b":
                                cur_b = trimmed
                            else:
                                cur_a = trimmed
                            saved_map.lag_trim = LagTrimSpec(side=side, samples=trim_n)
                            applied.append(
                                f"trimmed {trim_n} leading sample(s) from {side.upper()} "
                                f"(lag={lag_info['lag_seconds']:+.4g}s)"
                            )

        # 10. Save mapping file prompt
        if save_map_path is None and not saved_map.is_empty():
            default_name = default_map_filename()
            if _ask_yes_no(f"\nSave choices to a mapping file ({default_name})?", default=True):
                written = _prompt_save_mapping(saved_map, default_name, out=out)
                if written is not None:
                    print(f"Saved mapping to {written}", file=out)
    except _PromptEOF:
        print("\nInput ended (EOF); stopping interactive prompts.", file=out)
        aborted = True
    return cur_a, cur_b, applied, aborted


def _prompt_save_mapping(
    saved_map: ImportMapping, default_name: str, *, out: TextIO
) -> Path | None:
    """Ask for a mapping path, re-prompting on bad extensions and confirming overwrites."""
    while True:
        chosen = _ask(f"  Path [{default_name}]: ") or default_name
        path = Path(chosen)
        ext = path.suffix.lower()
        if ext not in (".json", ".yaml", ".yml"):
            print("  Mapping files must end in .json, .yaml or .yml.", file=out)
            continue
        if ext in (".yaml", ".yml") and _try_import("yaml") is None:
            print("  Saving YAML needs PyYAML; choose a .json path instead.", file=out)
            continue
        if path.exists() and not _ask_yes_no(f"  {path} exists. Overwrite?", default=False):
            if _ask_yes_no("  Choose another path?", default=True):
                continue
            print("  Mapping not saved.", file=out)
            return None
        return save_import_mapping(saved_map, path)


def _suggested_pair_dt(issue: Issue, ep_a: dict[str, Any], ep_b: dict[str, Any]) -> float:
    """Return the dt a pair mismatch suggests, else the coarser of the two runs' dt."""
    fix = issue.fix if isinstance(issue.fix, dict) else {}
    dt = fix.get("dt")
    if isinstance(dt, (int, float)) and not isinstance(dt, bool) and math.isfinite(dt) and dt > 0:
        return float(dt)
    return max(float(ep_a["dt"]), float(ep_b["dt"]))


def _format_fix_hint(issue: Issue) -> str | None:
    fix = issue.fix
    if not isinstance(fix, dict):
        return None
    op = fix.get("op")
    if op == "resample":
        target = fix.get("dt")
        if target is not None:
            return f"resample to dt={target:g}s (re-run with --yes or --dt {target:g})"
        return "resample to a uniform sampling interval (re-run with --yes or --dt SEC)"
    if op == "reorder":
        return "reorder B's signals to match A (re-run with --yes)"
    if op == "rename":
        src = fix.get("from")
        dst = fix.get("to")
        if src and dst:
            base_src, unit_src = _split_unit(src)
            base_dst, unit_dst = _split_unit(dst)
            if unit_src and unit_dst and base_src == base_dst and unit_src.lower() != unit_dst.lower():
                scale = _unit_conversion_scale(unit_src, unit_dst)
                if scale is None:
                    return f"convert {src!r} to {unit_dst} in the file; renaming it would leave the values as they are"
                return (
                    f"convert the values, not only the name: in a --map file set renames: {{{json.dumps(src)}: "
                    f"{json.dumps(dst)}}} and units: {{{json.dumps(src)}: {scale:.10g}}}"
                )
            return f"pass --map mapping.yaml to rename {src!r} -> {dst!r}"
        return "pass --map mapping.yaml to align signal names"
    if op == "align_lag":
        return "runs may have different time origins; inspect alignment with `policydiff diff --lag`"
    return None


def format_issue(issue: Issue) -> str:
    """Format an Issue with code, location, message, and fix suggestion."""
    sev = issue.severity.upper()
    loc = f" {issue.location}" if issue.location else ""
    lines = [f"{sev} [{issue.code}]{loc}: {issue.message}"]
    hint = _format_fix_hint(issue)
    if hint:
        lines.append(f"  fix: {hint}")
    return "\n".join(lines)


def _resolve_adapter(path: Path, adapter_name: str | None):
    if not path.exists():
        raise FileNotFoundError(f"Missing input {path}")
    if adapter_name is not None:
        return get_adapter(adapter_name), False
    return detect_adapter(path), True


def _episode_label(ref: EpisodeRef) -> str:
    return str(ref.id)


def _select_episode_ref(
    refs: list[EpisodeRef], episode_arg: str | int | None, path: Path
) -> tuple[EpisodeRef, int]:
    if not refs:
        raise ValueError(f"No episodes found in {path}")
    if episode_arg is None:
        return refs[0], 0
    raw = str(episode_arg).strip()
    for idx, ref in enumerate(refs):
        if str(ref.id) == raw:
            return ref, idx
    for idx, ref in enumerate(refs):
        ep_meta = ref.meta.get("episode")
        if ep_meta is not None and str(ep_meta) == raw:
            return ref, idx
    int_val: int | None = None
    try:
        int_val = int(raw)
    except ValueError:
        int_val = None
    if int_val is not None:
        for idx, ref in enumerate(refs):
            if isinstance(ref.id, int) and not isinstance(ref.id, bool) and ref.id == int_val:
                return ref, idx
            if str(ref.id) == f"demo_{int_val}":
                return ref, idx
        for idx, ref in enumerate(refs):
            if ref.meta.get("episode_index") == int_val:
                return ref, idx
        if 0 <= int_val < len(refs):
            return refs[int_val], int_val
    available = ", ".join(_episode_label(r) for r in refs[:10])
    extra = f" (and {len(refs) - 10} more)" if len(refs) > 10 else ""
    raise ValueError(
        f"Episode {episode_arg!r} not found in {path}. Available: {available}{extra}"
    )


_ROS_ADAPTERS = ("ros2_mcap", "rosbag")


@contextmanager
def _plain_bag_errors(path: Path):
    """Explain a bag that can't be read, rather than showing the reader's own error."""
    try:
        yield
    except ValueError as exc:
        if "Signal order changed" in str(exc):
            raise ValueError(
                f"{path.name} has a topic that lists different joints from one message to the next, "
                "which import can't read as measurements. Compare commands instead, with --action TOPIC"
            ) from exc
        raise
    except Exception as exc:
        if not type(exc).__module__.startswith(("mcap", "struct", "zstandard", "lz4", "_lz4")) and type(exc) is not EOFError:
            raise
        fix = f". Try: mcap recover {path.name} -o recovered.mcap" if path.suffix == ".mcap" else ""
        raise ValueError(f"{path.name} is incomplete or damaged{fix}") from exc


@contextmanager
def _naming_the_file(path: Path):
    """Put the file's path on a reader's error that doesn't say which input it is about."""
    try:
        yield
    except ValueError as exc:
        if str(path) in str(exc):
            raise
        raise ValueError(f"{path}: {exc}") from exc


def _episode_refs(adapter, path: Path) -> list[EpisodeRef]:
    if adapter.name not in _ROS_ADAPTERS:
        return adapter.episodes(path)
    with _plain_bag_errors(path):
        return adapter.episodes(path)


def _episode_number(raw: str, path: Path) -> int:
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"--episode needs a number for {path.name}, got {raw!r}") from None


def _pair_episode_args(
    sides: list[tuple[Any, Path]], episode: str | int
) -> tuple[list[str | int | None], bool]:
    """``--episode`` for each of two inputs, and whether it was read as a number.

    None means that input doesn't take it. A bag's JointState topics are not numbered
    episodes, so a bag is one run unless ``--episode`` names one of its topics.
    """
    raw = str(episode).strip()
    named = [
        a.name in _ROS_ADAPTERS
        and (raw.startswith("/") or any(str(r.id) == raw for r in _episode_refs(a, p)))
        for a, p in sides
    ]
    if any(named):
        return [episode if a.name in _ROS_ADAPTERS else None for a, _ in sides], False
    counts = [
        1 if a.name in _ROS_ADAPTERS
        else len(_read_native_payload(p) if a.name == "native" else _episode_refs(a, p))
        for a, p in sides
    ]
    args: list[str | int | None] = []
    for (a, p), count, other in zip(sides, counts, reversed(counts)):
        # "1:0" also picks a run inside a native file, so that file keeps it.
        if count == 1 and other > 1 and not (a.name == "native" and ":" in raw):
            args.append(None)
            continue
        if a.name in _ROS_ADAPTERS:
            _select_episode_ref(_episode_refs(a, p)[:1], episode, p)
        args.append(episode)
    return args, True


def _median_positive_dt(times: list[float]) -> float:
    if len(times) >= 2:
        diffs = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        pos = [d for d in diffs if d > 0 and math.isfinite(d)]
        if pos:
            med = float(median(pos))
            if 1e-5 <= med <= 60:
                return round(med, 6)
    return 0.02


def _extract_raw_tabular(
    path: Path, ref: EpisodeRef, field_mapping: FieldMapping | None
) -> tuple[Run, list[float]]:
    from .tabular import _detect_format, _read_csv_rows, _read_parquet_rows

    headers, _ = _read_tabular_headers_and_rows(path)
    inferred = _infer_tabular_schema(headers)
    time_col = ref.meta.get("time_col") or inferred["time"]
    if time_col is None:
        raise ValueError(f"Could not infer timestamp column in {path}")
    state_cols = (
        field_mapping.state
        if field_mapping is not None and field_mapping.state is not None
        else inferred["state"]
    )
    action_cols = (
        field_mapping.action
        if field_mapping is not None and field_mapping.action is not None
        else inferred["action"]
    )
    if not state_cols or not action_cols:
        raise ValueError(
            f"Could not infer state/action columns in {path}. Pass --map mapping.yaml."
        )
    ep_col = ref.meta.get("episode_col", inferred["episode"])
    seed_col = ref.meta.get("seed_col", inferred["seed"])
    reward_col = ref.meta.get("reward_col", inferred["reward"])
    fmt = _detect_format(path, None)
    if fmt == "csv":
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        state_cols, action_cols, records = _read_csv_rows(
            path,
            delimiter=delim,
            time=time_col,
            state=state_cols,
            action=action_cols,
            reward=reward_col,
            episode=ep_col,
            seed=seed_col,
        )
    else:
        state_cols, action_cols, records = _read_parquet_rows(
            path,
            time=time_col,
            state=state_cols,
            action=action_cols,
            reward=reward_col,
            episode=ep_col,
            seed=seed_col,
        )
    if ep_col is not None:
        target_ep = str(ref.meta.get("episode", ref.id))
        records = [r for r in records if r[4] == target_ep]
    ordered = sorted(records, key=lambda rec: rec[0])
    times = [float(rec[0]) for rec in ordered]
    run = Run(ref.name or path.stem, ref.source or "Hardware")
    for rec in ordered:
        s_dict = dict(zip(state_cols, rec[1]))
        a_dict = dict(zip(action_cols, rec[2]))
        if field_mapping is not None and (field_mapping.renames or field_mapping.units):
            s_dict, a_dict = field_mapping.apply(s_dict, a_dict)
        run.log(s_dict, a_dict, reward=rec[3] if reward_col is not None else None)
    return run, times


def _extract_raw_mcap(
    path: Path, ref: EpisodeRef, field_mapping: FieldMapping | None
) -> tuple[Run, list[float]]:
    mcap_decoder = _require_extra("mcap_ros2.decoder", "logs", "the 'ros2_mcap' adapter")
    _require_extra("mcap.reader", "logs", "the 'ros2_mcap' adapter")
    topic = ref.meta.get("topic")
    if topic is None:
        topic = ref.id if isinstance(ref.id, str) and ref.id.startswith("/") else "/joint_states"
    run = Run(ref.name or str(ref.id), ref.source or "Hardware")
    times_ns: list[int] = []
    state_fields = field_mapping.state if field_mapping is not None else None
    action_fields = field_mapping.action if field_mapping is not None else None
    with path.open("rb") as fh:
        reader, _summary = open_mcap(fh, decoder_factories=[mcap_decoder.DecoderFactory()])
        for _schema, _channel, message, msg in reader.iter_decoded_messages(topics=[topic]):
            names = list(msg.name)
            if len(set(names)) != len(names) or not names:
                raise ValueError("Expected unique joint names")
            sorted_names = sorted(names)
            state = _extract_joint_state_group(
                msg, names, sorted_names, state_fields, "position", topic=topic
            )
            action = _extract_joint_state_group(
                msg, names, sorted_names, action_fields, "effort", topic=topic
            )
            if field_mapping is not None:
                state, action = field_mapping.apply(state, action)
            run.log(state, action)
            times_ns.append(message.log_time)
    if not times_ns:
        raise ValueError(f"No messages found on topic {topic!r} in {path}")
    t0 = times_ns[0]
    return run, [(t - t0) * 1e-9 for t in times_ns]


def _extract_raw_rosbag(
    path: Path, ref: EpisodeRef, field_mapping: FieldMapping | None
) -> tuple[Run, list[float]]:
    from contextlib import closing
    from .rosbags_adapter import JOINT_STATE_TYPES, _import_rosbags, _open_bag

    any_reader_cls, any_reader_error = _import_rosbags()
    topic = ref.meta.get("topic")
    if topic is None:
        topic = ref.id if isinstance(ref.id, str) and ref.id.startswith("/") else "/joint_states"
    run = Run(ref.name or str(ref.id), ref.source or "Hardware")
    times_ns: list[int] = []
    chosen_action: str | None = None
    with closing(_open_bag(path, any_reader_cls, any_reader_error)) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections:
            raise ValueError(f"Topic {topic!r} not found in {path}")
        if any(c.msgtype not in JOINT_STATE_TYPES for c in connections):
            raise ValueError(f"Expected JointState messages on {topic!r}")
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            msg = reader.deserialize(rawdata, connection.msgtype)
            names = list(msg.name)
            if not names or len(set(names)) != len(names):
                raise ValueError("Expected unique joint names")
            if chosen_action is None:
                chosen_action = "effort" if len(msg.effort) == len(names) else "velocity"
            positions = [float(x) for x in msg.position]
            actions = [float(x) for x in getattr(msg, chosen_action)]
            ordered = sorted(names)
            s_map = dict(zip(names, positions, strict=True))
            a_map = dict(zip(names, actions, strict=True))
            run.log(
                {k: s_map[k] for k in ordered},
                {f"{k} {chosen_action}": a_map[k] for k in ordered},
            )
            times_ns.append(int(timestamp))
    if not times_ns:
        raise ValueError(f"No messages found on topic {topic!r} in {path}")
    run = _apply_mapping_to_run(run, field_mapping)
    t0 = times_ns[0]
    return run, [(t - t0) * 1e-9 for t in times_ns]


def _extract_raw_lerobot(
    path: Path, ref: EpisodeRef, field_mapping: FieldMapping | None
) -> tuple[Run, list[float]]:
    ep_id = int(ref.meta.get("episode_index", ref.id))
    state_cols = field_mapping.state if field_mapping is not None else None
    action_cols = field_mapping.action if field_mapping is not None else None
    info = None
    if path.is_dir():
        dataset = _lerobot_layout(path)
        info = dataset["info"]
        indexed_rows, _ = _collect_dataset_rows(
            dataset, ep_id, state_cols=state_cols, action_cols=action_cols
        )
    else:
        indexed_rows = _read_shard_rows(
            path, ep_id, 0, state_cols=state_cols, action_cols=action_cols
        )
    indexed_rows.sort(
        key=lambda item: (item[1].get("timestamp", 0.0), item[1].get("frame_index", 0), item[0])
    )
    rows = [r for _, r in indexed_rows]
    times = [float(r["timestamp"]) for r in rows]
    use_default_state = field_mapping is None or field_mapping.state is None
    use_default_action = field_mapping is None or field_mapping.action is None
    state_names = (
        _lerobot_feature_names(info, "observation.state", "State", len(rows[0]["observation.state"]))
        if use_default_state
        else None
    )
    action_names = (
        _lerobot_feature_names(info, "action", "Action", len(rows[0]["action"]))
        if use_default_action
        else None
    )
    mapped_state = None if state_names else _lerobot_mapped_names(info, rows[0], state_cols, field_mapping)
    mapped_action = None if action_names else _lerobot_mapped_names(info, rows[0], action_cols, field_mapping)
    run = Run(ref.name or f"episode_{ep_id}", ref.source or "Hardware")
    outcome = _lerobot_outcome(rows)
    if outcome is not None:
        run.outcome = outcome
    for row in rows:
        state = (
            {k: float(v) for k, v in zip(state_names, row["observation.state"], strict=True)}
            if use_default_state and state_names is not None
            else _expand_parquet_fields(row, field_mapping.state, mapped_state)  # type: ignore[arg-type]
        )
        action = (
            {k: float(v) for k, v in zip(action_names, row["action"], strict=True)}
            if use_default_action and action_names is not None
            else _expand_parquet_fields(row, field_mapping.action, mapped_action)  # type: ignore[arg-type]
        )
        if field_mapping is not None:
            state, action = field_mapping.apply(state, action)
        reward = float(row["next.reward"]) if row.get("next.reward") is not None else None
        run.log(state, action, reward=reward)
    return run, times


def _extract_raw_irregular(
    adapter, path: Path, ref: EpisodeRef, field_mapping: FieldMapping | None
) -> tuple[Run, list[float]]:
    if adapter.name == "tabular":
        return _extract_raw_tabular(path, ref, field_mapping)
    if adapter.name == "ros2_mcap":
        return _extract_raw_mcap(path, ref, field_mapping)
    if adapter.name == "rosbag":
        return _extract_raw_rosbag(path, ref, field_mapping)
    if adapter.name == "lerobot":
        return _extract_raw_lerobot(path, ref, field_mapping)
    raise ValueError(f"Resample irregular timestamps in {path} before importing")


def _episode_from_run(
    run: Run,
    dt: float,
    *,
    seed: int,
    task: str,
    outcome: str | None = None,
    timestamps: list[float] | None = None,
) -> dict[str, Any]:
    run_dict = run.data(outcome or getattr(run, "outcome", None) or "Recorded")
    if timestamps is not None:
        run_dict["timestamps"] = timestamps
    ep: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "task": task,
        "signals": run.schema,
        "seed": seed,
        "dt": dt,
        "runs": [run_dict],
    }
    return ep


def _extract_series_for_resample(
    ep: dict[str, Any], run_dict: dict[str, Any]
) -> tuple[list[float], list[list[float]], list[list[float]], list[float], list[str | None]]:
    frames = run_dict["frames"]
    generic = "signals" in ep
    if generic:
        n_state = len(ep["signals"][0])
        n_action = len(ep["signals"][1])
        rewards = [float(row[0]) for row in frames]
        states = [[float(x) for x in row[1 : 1 + n_state]] for row in frames]
        actions = [
            [float(x) for x in row[1 + n_state : 1 + n_state + n_action]] for row in frames
        ]
        images = [row[-1] for row in frames]
    else:
        rewards = [float(row[34]) for row in frames]
        states = [[float(x) for x in row[1:12]] for row in frames]
        actions = [[float(x) for x in row[12:15]] for row in frames]
        images = [None for _ in frames]
    ts = run_dict.get("timestamps")
    if ts is None:
        ts = ep.get("timestamps")
    if ts is not None:
        times = [float(t) for t in ts]
    else:
        dt = float(ep["dt"])
        times = [i * dt for i in range(len(frames))]
    return times, states, actions, rewards, images


def _resample_run_dict(
    ep: dict[str, Any], run_dict: dict[str, Any], target_dt: float
) -> dict[str, Any]:
    times, states, actions, rewards, images = _extract_series_for_resample(ep, run_dict)
    grid_times, new_states, new_actions, new_rewards = resample_samples(
        times, states, actions, dt=target_dt, rewards=rewards
    )
    generic = "signals" in ep
    new_frames: list[list[Any]] = []
    idx = 0
    n = len(times)
    for g_idx, (t_val, s_row, a_row, r_val) in enumerate(
        zip(grid_times, new_states, new_actions, new_rewards or [])
    ):
        while idx + 1 < n and times[idx + 1] <= t_val + target_dt * 1e-9:
            idx += 1
        if generic:
            new_frames.append([float(r_val), *s_row, *a_row, images[idx]])
        else:
            src_row = list(run_dict["frames"][idx])
            src_row[0] = float(g_idx * target_dt)
            src_row[1:12] = s_row
            src_row[12:15] = a_row
            src_row[15:18] = [None, None, None]
            src_row[34] = float(r_val)
            new_frames.append(src_row)
    updated = {
        k: copy.deepcopy(v)
        for k, v in run_dict.items()
        if k not in ("timestamps", "alt_actions", "skeleton")
    }
    updated["frames"] = new_frames
    updated["outcome"] = _resampled_outcome(updated.get("outcome"), times, grid_times)
    return updated


def _resample_episode_dict(
    ep: dict[str, Any], target_dt: float, *, run_indices: list[int] | None = None
) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in ep.items() if k not in ("timestamps", "same_input")}
    indices = set(range(len(ep["runs"]))) if run_indices is None else set(run_indices)
    out["runs"] = [
        _resample_run_dict(ep, r, target_dt) if i in indices else copy.deepcopy(r)
        for i, r in enumerate(ep["runs"])
    ]
    out["dt"] = float(target_dt)
    return out


# Column prefixes that say "measured" or "commanded", which the two signal groups already say.
# Torque prefixes are left out: a torque and a position command are different quantities.
_ROLE_PREFIXES = (
    re.compile(r"(state|obs|observation|position|pos|q)[._]", re.I),
    re.compile(r"(action|act|command|cmd|ctrl)[._]", re.I),
)
# Prefixes that mean the same thing. Any other two different prefixes may name different quantities.
_SAME_PREFIX = {
    "obs": "state",
    "observation": "state",
    "position": "pos",
    "act": "action",
    "command": "action",
    "cmd": "action",
}


def _drop_role_prefixes(
    ep_a: dict[str, Any], ep_b: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Match names like ``state.elbow`` and ``elbow`` when dropping the prefix makes a whole group agree."""
    if "signals" not in ep_a or "signals" not in ep_b:
        return ep_a, ep_b, []
    new_a, new_b, dropped = [], [], []
    for prefix, sa, sb in zip(_ROLE_PREFIXES, ep_a["signals"], ep_b["signals"]):
        ca, cb = ([prefix.sub("", n, count=1) if prefix.match(n) else n for n in s] for s in (sa, sb))
        ma, mb = (
            {
                c: _SAME_PREFIX.get(m.group(1).lower(), m.group(1).lower())
                for n, c in zip(s, cut)
                if (m := prefix.match(n))
            }
            for s, cut in ((sa, ca), (sb, cb))
        )
        if (
            set(sa) != set(sb)
            and set(ca) == set(cb)
            and len(set(ca)) == len(sa) == len(sb)
            and not all(re.fullmatch(r"\[?\d+\]?", n) for n in ca)
            and all(ma[n] == mb[n] for n in ma.keys() & mb.keys())
        ):
            found = {m.group() for n in [*sa, *sb] if (m := prefix.match(n))}
            dropped.extend(sorted(found))
            sa, sb = ca, cb
        new_a.append(list(sa))
        new_b.append(list(sb))
    if not dropped:
        return ep_a, ep_b, []
    # A saved rename applies to both groups of both files, so it must give these same names.
    renames = _changed_names((ep_a, ep_b), (new_a, new_b))
    for ep, new in ((ep_a, new_a), (ep_b, new_b)):
        if [[renames.get(n, n) for n in g] for g in ep["signals"]] != new:
            return ep_a, ep_b, []
    return {**ep_a, "signals": new_a}, {**ep_b, "signals": new_b}, dropped


def _changed_names(
    episodes: tuple[dict[str, Any], dict[str, Any]], new_signals: tuple[list, list]
) -> dict[str, str]:
    return {
        old: new
        for ep, groups in zip(episodes, new_signals)
        for before, after in zip(ep["signals"], groups)
        for old, new in zip(before, after)
        if old != new
    }


def _record_renames(saved_map: ImportMapping, renames: dict[str, str]) -> None:
    """Save renames keyed by the names in the files, which is what a replay starts from."""
    fm = saved_map.ensure_field_mapping()
    for old, new in renames.items():
        base, unit = _split_unit(old)
        raw = next((k for k, v in fm.renames.items() if v == base), base)
        spec = fm.units.get(raw) or fm.units.get(base)
        if unit and spec is not None and spec.unit == unit:  # the map added this label
            old, new = base, _split_unit(new)[0]
        sources = [k for k, v in fm.renames.items() if v == old] or [old]
        if old not in sources and old in fm.units:
            # Keyed by the file's name, so a signal of the other group doesn't pick the unit up too.
            moved = fm.units.pop(old)
            fm.units.update(dict.fromkeys(sources, moved))
        fm.renames.update(dict.fromkeys(sources, new))


def _unnamed_hint(ep_a: dict[str, Any], ep_b: dict[str, Any]) -> str | None:
    """Explain a mismatch caused by a file that stores numbered columns instead of joint names."""
    if "signals" not in ep_a or "signals" not in ep_b:
        return None
    for g, label in enumerate(("state", "action")):
        sides = {"A": ep_a["signals"][g], "B": ep_b["signals"][g]}
        numbered = [k for k, s in sides.items() if s and all(re.search(r"(\[\d+\]|[ _]\d+)$", n) for n in s)]
        if len(numbered) == 1 and set(sides["A"]) != set(sides["B"]):
            k = numbered[0]
            other = sides["B" if k == "A" else "A"]
            return (
                f"{k} numbers its {label} signals ({sides[k][0]} to {sides[k][-1]}) instead of naming them, so "
                f"PolicyDiff can't tell which joint is which. List them in a mapping file, for example "
                f"renames: {{\"{sides[k][0]}\": \"{other[0]}\"}}, and pass it with --map."
            )
    return None


def _reorder_episode_signals(
    ep: dict[str, Any], target_signals: list[list[str]]
) -> dict[str, Any]:
    sa, aa = target_signals
    sb, ab = ep["signals"]
    s_perm = [sb.index(name) for name in sa]
    a_perm = [ab.index(name) for name in aa]
    n_s = len(sb)
    n_a = len(ab)
    out = copy.deepcopy(ep)
    out["signals"] = [list(sa), list(aa)]
    for run in out["runs"]:
        new_frames = []
        for row in run["frames"]:
            reward = row[0]
            raw_s = row[1 : 1 + n_s]
            raw_a = row[1 + n_s : 1 + n_s + n_a]
            img = row[-1]
            new_frames.append(
                [reward, *[raw_s[i] for i in s_perm], *[raw_a[i] for i in a_perm], img]
            )
        run["frames"] = new_frames
    return out


def _apply_mapping_to_native_episode(
    ep: dict[str, Any], field_mapping: FieldMapping | None
) -> dict[str, Any]:
    if field_mapping is None or "signals" not in ep:
        return ep
    state_names, action_names = ep["signals"]
    n_state = len(state_names)
    n_action = len(action_names)
    out = copy.deepcopy(ep)
    new_runs = []
    new_schema = None
    for run_data in out["runs"]:
        run = Run(run_data["name"], run_data["source"])
        for row in run_data["frames"]:
            reward = row[0]
            raw_state = dict(zip(state_names, row[1 : 1 + n_state]))
            raw_action = dict(zip(action_names, row[1 + n_state : 1 + n_state + n_action]))
            jpeg = base64.b64decode(row[-1]) if row[-1] is not None else None
            from_state = {**raw_action, **raw_state}
            from_action = {**raw_state, **raw_action}
            if field_mapping.state is not None:
                missing = [k for k in field_mapping.state if k not in from_state]
                if missing:
                    raise ValueError(f"Unknown native state field(s): {', '.join(missing)}")
                state = {k: from_state[k] for k in field_mapping.state}
            else:
                state = raw_state
            if field_mapping.action is not None:
                missing = [k for k in field_mapping.action if k not in from_action]
                if missing:
                    raise ValueError(f"Unknown native action field(s): {', '.join(missing)}")
                action = {k: from_action[k] for k in field_mapping.action}
            else:
                action = raw_action
            state, action = field_mapping.apply(state, action)
            run.log(state, action, reward=reward, jpeg=jpeg)
        rebuilt = run.data(run_data["outcome"])
        for key in ("has_rewards", "time_origin", "policy", "timestamps", "motion", "skeleton"):
            if key in run_data:
                rebuilt[key] = run_data[key]
        new_schema = run.schema
        new_runs.append(rebuilt)
    out["signals"] = new_schema
    out["runs"] = new_runs
    return out


def _has_irregular_issue(ep: dict[str, Any]) -> bool:
    return any(i.code == "irregular_timestamps" for i in check(ep))


def _load_one_side(
    path: Path, adapter, *, record: Record, **options: Any
) -> tuple[dict[str, Any], bool]:
    if adapter.name not in _ROS_ADAPTERS:
        with _naming_the_file(path):
            ep, native = _read_side(path, adapter, record=record, **options)
    else:
        with _plain_bag_errors(path):
            ep, native = _read_side(path, adapter, record=record, **options)
    record.loaded = ep
    return ep, native


def _read_side(
    path: Path,
    adapter,
    *,
    mapping: FieldMapping | None,
    episode_arg: str | int | EpisodeRef | dict[str, Any] | None,
    run_name: str | None,
    source: str | None,
    task_override: str | None,
    stream: TextIO,
    actions: list[str] | None = None,
    dt: float | None = None,
    states: list[str] | None = None,
    record: Record,
) -> tuple[dict[str, Any], bool]:
    """Load one episode. ``episode_arg`` may be an entry already picked from _episode_catalog()."""
    if states and adapter.name in _ROS_ADAPTERS:
        if str(episode_arg or "").startswith("/"):
            raise ValueError("Choose joint state topics with --state or with --episode, not both")
        episode_arg = states[0]
    picked = isinstance(episode_arg, (EpisodeRef, dict))
    refs = _episode_refs(adapter, path) if adapter.name != "native" and not picked else None
    if adapter.name == "native":
        raw_eps = [episode_arg] if picked else _read_native_payload(path)
        if picked:
            episode_arg = None
        if episode_arg is not None:
            raw_str = str(episode_arg).strip()
            if ":" in raw_str:
                ep_idx_s, run_idx_s = raw_str.split(":", 1)
                ep_idx = int(ep_idx_s)
                run_idx = int(run_idx_s)
            else:
                ep_idx = _episode_number(raw_str, path)
                run_idx = 0
            if not 0 <= ep_idx < len(raw_eps):
                raise ValueError(
                    f"Episode index {ep_idx} out of range for {path} (0..{len(raw_eps) - 1})"
                )
            ep = copy.deepcopy(raw_eps[ep_idx])
            runs = ep.get("runs", [])
            if len(runs) > 1:
                if not 0 <= run_idx < len(runs):
                    raise ValueError(
                        f"Run index {run_idx} out of range for episode {ep_idx} in {path}"
                    )
                ep["runs"] = [runs[run_idx]]
        else:
            if len(raw_eps) > 1:
                record.first_of(len(raw_eps))
                print(
                    f"  selected episode 0 from {len(raw_eps)} episodes in {path} "
                    "(use --episode N to choose another)",
                    file=stream,
                )
            ep = copy.deepcopy(raw_eps[0])
            if len(ep.get("runs", [])) > 1:
                ep["runs"] = [ep["runs"][0]]
        ep = _apply_mapping_to_native_episode(ep, mapping)
        if run_name is not None and ep.get("runs"):
            ep["runs"][0]["name"] = run_name
        if source is not None and ep.get("runs"):
            ep["runs"][0]["source"] = source
        if task_override is not None:
            ep["task"] = task_override
        return ep, True

    if picked:
        chosen_ref = episode_arg
    else:
        chosen_ref, _ = _select_episode_ref(refs, episode_arg, path)
    record.field_names = {k: [v] for k, v in chosen_ref.meta.items() if k in ("demo", "episode_index")}
    if not picked and len(refs) > 1 and episode_arg is None:
        if adapter.name not in _ROS_ADAPTERS:  # a bag lists topics, not episodes
            record.first_of(len(refs))
        avail = ", ".join(_episode_label(r) for r in refs[:8])
        more = f", ..." if len(refs) > 8 else ""
        choice = "/topic" if adapter.name in _ROS_ADAPTERS else "N"
        print(
            f"  selected episode {_episode_label(chosen_ref)!r} "
            f"(available: {avail}{more}; use --episode {choice} to choose another)",
            file=stream,
        )
    chosen_ref = copy.deepcopy(chosen_ref)
    if run_name is not None:
        chosen_ref.name = run_name
    elif chosen_ref.name is None:
        chosen_ref.name = friendly_name(path) or str(chosen_ref.id)
    if source is not None:
        chosen_ref.source = source
    elif chosen_ref.source is None:
        chosen_ref.source = "Hardware"
    ep_task = task_override if task_override is not None else chosen_ref.task
    if task_override is None and ep_task == path.stem:
        ep_task = friendly_name(path)
    ros = adapter.name in _ROS_ADAPTERS
    record.picked_by_user = episode_arg is not None and not picked
    # An action such as "effort" asks for a measurement. A joint name asks for its command.
    detect = mapping is None or mapping.action is None or not all(
        re.match(r"(position|velocity|effort)(\.|$)", k) for k in mapping.action
    )
    missed = None  # why the actions of a ROS bag are not commands

    def note(run: Run) -> None:
        run.has_rewards = False
        if detect:
            print(f"  {run.name}: {missed or fallback_note(run, topic)}", file=stream)

    topic = chosen_ref.meta.get("topic") or str(chosen_ref.id)
    if ros:
        record.topic = topic
    if ros and states and not (actions or detect):
        raise ValueError("--state merges topics for command recordings; the map asks for measured actions")
    if ros and (actions or detect):
        record.ros = {}
        found = read_run(
            path, adapter.name, topic, chosen_ref.name, chosen_ref.source, actions, record.ros,
            more_states=(states or [])[1:], dt=dt,
        )
        if found is None and len(states or ()) > 1:
            raise ValueError(
                f"{path.name} has no command topic for the joints of {', '.join(states)}, so --state can't "
                "merge them. Choose the command topics with --action"
            )
        if found is not None and not actions and mapping is not None:
            # "velocity" and the like select JointState fields, which a command recording lacks.
            states, commands = map(set, found[0].schema)
            unread = [k for k in mapping.state or () if k not in states | commands]
            unread += [k for k in mapping.action or () if k not in commands]
            if unread:
                missed = (
                    f"the map asks for {', '.join(unread)}, which the commands in this bag don't include, "
                    "so the actions are measurements (use --action TOPIC to choose a command topic)"
                )
                found = None
                record.ros = {"joints": record.ros.get("joints")}
        if found is not None:
            ros_run, ros_times, notes = found
            print(f"  {ros_run.name}: {'; '.join(notes)}", file=stream)
            ros_run = _apply_mapping_to_run(ros_run, mapping)
            ros_run.has_rewards = False
            return (
                _episode_from_run(
                    ros_run,
                    _median_positive_dt(ros_times),
                    seed=chosen_ref.seed,
                    task=ep_task,
                    timestamps=ros_times,
                ),
                False,
            )
    try:
        try:
            loaded_run, loaded_dt = adapter.load(path, chosen_ref, mapping=mapping)
        except ValueError as exc:
            if adapter.name != "hdf5" or "Cannot determine timestep" not in str(exc):
                raise
            if dt is None:
                raise ValueError(
                    f"{path} stores no sampling interval. Pass --dt SEC with the interval it was recorded at"
                ) from exc
            # The file has no interval of its own, so --dt is what it was recorded at.
            chosen_ref.meta["dt"] = dt
            record.took_dt = True
            print(f"  {chosen_ref.name}: the file stores no sampling interval; reading it as {dt:g} s", file=stream)
            loaded_run, loaded_dt = adapter.load(path, chosen_ref, mapping=mapping)
        if ros:
            note(loaded_run)
        return (
            _episode_from_run(loaded_run, loaded_dt, seed=chosen_ref.seed, task=ep_task),
            False,
        )
    except ValueError as exc:
        if ros and "JointState field 'effort' missing" in str(exc):
            raise ValueError(
                f"{path.name} has no commands for the joints in {topic}, and no motor effort to use instead. "
                f"Choose a command topic with --action, or use --action {topic} to compare positions only"
            ) from exc
        if "irregular timestamps" not in str(exc).lower():
            raise
        raw_run, raw_times = _extract_raw_irregular(adapter, path, chosen_ref, mapping)
        if ros:
            note(raw_run)
        inferred_dt = _median_positive_dt(raw_times)
        return (
            _episode_from_run(
                raw_run,
                inferred_dt,
                seed=chosen_ref.seed,
                task=ep_task,
                timestamps=raw_times,
            ),
            False,
        )


def _episode_catalog(path: Path, adapter) -> list[tuple[Any, str | None, int]] | None:
    """List (selection, task, seed) for each episode, or None if entries aren't episodes."""
    if adapter.name == "native":
        payload = _read_native_payload(path)
        if not all(isinstance(ep, dict) for ep in payload):
            return None
        return [(ep, ep.get("task"), ep.get("seed")) for ep in payload]
    if adapter.name in _ROS_ADAPTERS:
        return None  # A bag lists the topics of a single run.
    with _naming_the_file(path):
        return [(ref, ref.task, ref.seed) for ref in adapter.episodes(path)]


def _match_episodes(
    catalog_a: list[tuple[Any, str | None, int]],
    catalog_b: list[tuple[Any, str | None, int]],
    *,
    by_task: bool,
) -> tuple[list[tuple[int, Any, Any]], list[Issue]]:
    """Pair every episode by seed (and task). Returns (seed, a, b) rows and any issues."""

    def label(key):
        return f"{key[0]} seed {key[1]}" if key[0] is not None else f"seed {key[1]}"

    def listed(keys):
        shown = ", ".join(label(k) for k in keys[:8])
        return shown + (f" and {len(keys) - 8} more" if len(keys) > 8 else "")

    issues: list[Issue] = []
    sides: list[dict[tuple[str | None, int], Any]] = []
    for name, catalog in (("a", catalog_a), ("b", catalog_b)):
        keyed: dict[tuple[str | None, int], Any] = {}
        repeated = []
        for selection, task, seed in catalog:
            key = (task if by_task else None, seed)
            if key in keyed:
                repeated.append(key)
            keyed.setdefault(key, selection)
        if repeated:
            issues.append(
                Issue(
                    "duplicate_episode_key", "error", name,
                    f"More than one episode for {listed(repeated)}",
                )
            )
        sides.append(keyed)
    left, right = sides
    for name, own, other in (("a", left, right), ("b", right, left)):
        missing = [key for key in own if key not in other]
        if missing:
            issues.append(
                Issue(
                    "unmatched_episode_key", "error", name,
                    f"{len(missing)} of {len(own)} episode(s) have no match in the other "
                    f"input: {listed(missing)}",
                )
            )
    return [(key[1], left[key], right[key]) for key in left if key in right], issues


def _combine_pair(ep_a: dict[str, Any], ep_b: dict[str, Any]) -> dict[str, Any]:
    if "signals" not in ep_a:
        runs = copy.deepcopy(ep_a["runs"] + ep_b["runs"])
        for run in runs:
            for row in run["frames"]:
                row[15:18] = [None, None, None]
        combined = {
            k: copy.deepcopy(v)
            for k, v in ep_a.items()
            if k not in ("timestamps", "same_input")
        }
        combined["runs"] = runs
        return combined
    combined_runs = []
    for r in ep_a["runs"] + ep_b["runs"]:
        rc = {
            k: copy.deepcopy(v)
            for k, v in r.items()
            if k not in ("alt_actions", "timestamps")
        }
        combined_runs.append(rc)
    combined = {
        k: copy.deepcopy(v)
        for k, v in ep_a.items()
        if k not in ("same_input", "timestamps")
    }
    combined["runs"] = combined_runs
    if "format" not in combined:
        combined["format"] = FORMAT_VERSION
    return combined


def _resampled_note(label: str, old: float, new: float) -> str:
    if _is_close_dt(old, new):
        return f"resampled {label} to uniform dt={new:g}s"
    return f"resampled {label} from dt={old:g}s to dt={new:g}s"


def _share_dt(
    raw: tuple[dict[str, Any], dict[str, Any]],
    cur: tuple[dict[str, Any], dict[str, Any]],
    target: float,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Put both sides on one interval, always sampling from the original data.

    Sampling twice would blur the signals, and replaying a saved map samples only once.
    """
    done, applied = [], []
    for label, original, ep in zip("AB", raw, cur):
        old = float(ep["dt"])
        if old != target and (ep is not original or not _is_close_dt(old, target)):
            ep = _resample_episode_dict(original, target)
            if not _is_close_dt(old, target):
                applied.append(f"resampled {label} from dt={old:g}s to dt={target:g}s")
        done.append(ep)
    return done[0], done[1], applied


def _apply_safe_fixes_single(
    episodes: list[dict[str, Any]], *, dt_override: float | None
) -> tuple[list[dict[str, Any]], list[str]]:
    applied: list[str] = []
    fixed: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        cur = ep
        issues = check(cur)
        needs_resample = any(i.code in ("irregular_timestamps", "dt_mismatch") for i in issues)
        if needs_resample:
            target = dt_override
            if target is None:
                for i in issues:
                    if i.fix and i.fix.get("op") == "resample" and i.fix.get("dt"):
                        target = float(i.fix["dt"])
                        break
            if target is not None:
                try:
                    cur = _resample_episode_dict(cur, target)
                    applied.append(f"resampled episode {idx} to uniform dt={target:g}s")
                except ValueError as exc:
                    applied.append(f"could not resample episode {idx}: {exc}")
        fixed.append(cur)
    return fixed, applied


def _apply_safe_fixes_pair(
    ep_a: dict[str, Any],
    ep_b: dict[str, Any],
    issues: list[Issue],
    *,
    dt_override: float | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    applied: list[str] = []
    cur_a, cur_b = ep_a, ep_b

    # 1. Fix irregular timestamps on either side first.
    for side_label, ep in (("A", cur_a), ("B", cur_b)):
        side_issues = [i for i in check(ep) if i.code in ("irregular_timestamps", "dt_mismatch")]
        if side_issues:
            target = dt_override
            if target is None:
                for i in side_issues:
                    if i.fix and i.fix.get("op") == "resample" and i.fix.get("dt"):
                        target = float(i.fix["dt"])
                        break
            if target is not None:
                try:
                    resampled = _resample_episode_dict(ep, target)
                    if side_label == "A":
                        cur_a = resampled
                    else:
                        cur_b = resampled
                    applied.append(f"resampled {side_label} to uniform dt={target:g}s")
                except ValueError as exc:
                    # Leave unresampled so validation reports the failure clearly.
                    applied.append(f"could not resample {side_label}: {exc}")

    # 2. Fix dt mismatch between A and B.
    pair_issues = check_pair(cur_a, cur_b)
    dt_issues = [i for i in pair_issues if i.code == "dt_mismatch" and not i.location.startswith(("a.", "b."))]
    if dt_issues:
        target = (
            dt_override
            if dt_override is not None
            else _suggested_pair_dt(dt_issues[0], cur_a, cur_b)
        )
    else:
        target = float(cur_a["dt"])
    if dt_issues or _is_close_dt(float(cur_b["dt"]), target):
        cur_a, cur_b, shared = _share_dt((ep_a, ep_b), (cur_a, cur_b), target)
        applied.extend(shared)

    # 3. Fix unambiguous signal order mismatch (same set of names, different order).
    pair_issues = check_pair(cur_a, cur_b)
    order_issues = [i for i in pair_issues if i.code == "signal_order_mismatch"]
    if order_issues and "signals" in cur_a and "signals" in cur_b:
        sa, aa = cur_a["signals"]
        sb, ab = cur_b["signals"]
        if len(sa) == len(sb) and set(sa) == set(sb) and len(aa) == len(ab) and set(aa) == set(ab):
            cur_b = _reorder_episode_signals(cur_b, cur_a["signals"])
            applied.append("reordered B's signal columns to match A")

    return cur_a, cur_b, applied


def import_recordings(
    inputs: list[str | Path],
    output: str | Path,
    *,
    adapter: str | None = None,
    mapping: ImportMapping | FieldMapping | dict[str, Any] | str | Path | None = None,
    episode: str | int | None = None,
    dt: float | None = None,
    yes: bool = False,
    task: str | None = None,
    names: list[str] | None = None,
    source: str | None = None,
    actions: list[str] | None = None,
    states: list[str] | None = None,
    robot: str | Path | None = None,
    save_map: str | Path | None = None,
    non_interactive: bool = False,
    interactive: bool | None = None,
    stream: TextIO | None = None,
    policies: list[str | Path] | None = None,
    policy_info: list[str | Path] | None = None,
    strict: bool = False,
    allow_warnings: list[str] | None = None,
    report: str | Path | None = None,
    details: bool = False,
    outcomes: str | Path | None = None,
) -> int:
    """Import one paired/single recording or two single-run inputs into PolicyDiff JSON.

    Returns 0 on success (output written and passed validate()), or 2 when
    validation/compatibility issues block writing without ``yes=True`` (or
    cannot be safely auto-fixed).
    """
    out = stream if stream is not None else sys.stdout
    err = sys.stderr if stream is None else stream

    if len(inputs) not in (1, 2):
        raise ValueError("Provide 1 recording file (single or paired) or 2 single-run inputs")
    if names is not None and len(names) != len(inputs):
        raise ValueError(f"Expected {len(inputs)} run name(s) for --names, got {len(names)}")
    if dt is not None:
        dt = float(_validate_dt(dt))
    if policy_info and not policies:
        raise ValueError("--policy-info adds details to the models given with --policies")
    if states:
        states = [topic.removesuffix(":position") for topic in states]
    # Read the models first, so a bad one stops the import before any questions are asked.
    described = load_policies(policies, policy_info) if policies else None
    labels = read_labels(outcomes) if outcomes is not None else None

    loaded_map = load_import_mapping(mapping)
    saved_map = _clone_import_mapping(loaded_map)
    field_mapping = loaded_map.field_mapping if loaded_map is not None else None
    effective_dt = dt if dt is not None else (loaded_map.dt if loaded_map is not None else None)
    effective_task = (
        task if task is not None else (loaded_map.task if loaded_map is not None else None)
    )
    effective_seed = loaded_map.seed if loaded_map is not None else None
    save_map_path = Path(save_map) if save_map is not None else None
    robot_joints = _load_robot_joints(robot) if robot is not None else None
    if yes or non_interactive:
        interactive_mode = False
    elif interactive is not None:
        interactive_mode = bool(interactive)
    else:
        interactive_mode = _is_tty(sys.stdin) and _is_tty(out)
    has_map = loaded_map is not None

    paths = [Path(p) for p in inputs]
    out_path = Path(output)
    if report is not None and Path(report).resolve() in {p.resolve() for p in paths}:
        raise ValueError("--report must not be one of the input files")
    audit = ImportReport(
        mapping=loaded_map,
        actions=actions,
        output=out_path,
        strict=strict,
        allow=allow_warnings,
        report_path=Path(report) if report is not None else None,
        details=details,
    )

    resolved: list[tuple[Any, bool]] = []
    for idx, p in enumerate(paths):
        label = "A" if idx == 0 else "B"
        adp, auto = _resolve_adapter(p, adapter)
        mode = "Detected" if auto else "Using adapter for"
        print(f"{mode} {label}: {adp.name} ({p})", file=out)
        resolved.append((adp, auto))
    if actions and not any(adp.name in _ROS_ADAPTERS for adp, _ in resolved):
        raise ValueError("--action chooses ROS topics. Use --map to choose columns in other formats")
    if states and not any(adp.name in _ROS_ADAPTERS for adp, _ in resolved):
        raise ValueError("--state chooses ROS joint state topics. Use --map to choose columns in other formats")

    # --- Single input path (paired native file OR single-run recording) ---
    if len(paths) == 1:
        p = paths[0]
        adp, _ = resolved[0]
        record = Record(p, adp.name)
        if adp.name == "native":
            raw_eps = _read_native_payload(p)
            if episode is not None:
                raw_str = str(episode).strip()
                ep_idx = _episode_number(raw_str.split(":", 1)[0], p)
                if not 0 <= ep_idx < len(raw_eps):
                    raise ValueError(
                        f"Episode index {ep_idx} out of range for {p} (0..{len(raw_eps) - 1})"
                    )
                episodes = [copy.deepcopy(raw_eps[ep_idx])]
            else:
                episodes = [copy.deepcopy(e) for e in raw_eps]
            episodes = [_apply_mapping_to_native_episode(e, field_mapping) for e in episodes]
            if effective_task is not None:
                for e in episodes:
                    e["task"] = effective_task
            if effective_seed is not None:
                for e in episodes:
                    e["seed"] = effective_seed
            if names is not None:
                for e in episodes:
                    if e.get("runs"):
                        e["runs"][0]["name"] = names[0]
            if source is not None:
                for e in episodes:
                    for r in e.get("runs", []):
                        r["source"] = source
        else:
            run_name = names[0] if names is not None else None
            ep, _ = _load_one_side(
                p,
                adp,
                mapping=field_mapping,
                episode_arg=episode,
                run_name=run_name,
                source=source,
                task_override=effective_task,
                stream=out,
                actions=actions,
                dt=effective_dt,
                states=states,
                record=record,
            )
            if effective_seed is not None:
                ep["seed"] = effective_seed
            episodes = [ep]

        as_read = episodes
        applied_fixes: list[str] = []
        if effective_dt is not None and (record.ros.get("specs") or record.took_dt):
            saved_map.dt = effective_dt  # it was used while reading, so no resampling records it
        if effective_dt is not None:
            new_eps = []
            for idx, ep in enumerate(episodes):
                if not _is_close_dt(float(ep["dt"]), effective_dt) or _has_irregular_issue(ep):
                    ep = _resample_episode_dict(ep, effective_dt)
                    saved_map.dt = effective_dt
                    applied_fixes.append(f"resampled episode {idx} to dt={effective_dt:g}s")
                new_eps.append(ep)
            episodes = new_eps

        if loaded_map is not None and loaded_map.lag_trim is not None and loaded_map.lag_trim.samples > 0:
            lt = loaded_map.lag_trim
            new_eps = []
            for idx, ep in enumerate(episodes):
                runs = ep.get("runs", [])
                if len(runs) == 2:
                    run_idx = 1 if lt.side == "b" else 0
                    trimmed = _trim_episode_leading(dict(ep, runs=[runs[run_idx]]), lt.samples)
                    ep = copy.deepcopy(ep)
                    ep["runs"][run_idx] = trimmed["runs"][0]
                    applied_fixes.append(
                        f"trimmed {lt.samples} leading sample(s) from run {lt.side.upper()} (episode {idx})"
                    )
                elif lt.side == "a" and len(runs) == 1:
                    ep = _trim_episode_leading(ep, lt.samples)
                    applied_fixes.append(
                        f"trimmed {lt.samples} leading sample(s) from episode {idx}"
                    )
                new_eps.append(ep)
            episodes = new_eps

        if effective_task is not None and task is not None:
            saved_map.task = effective_task

        issues = check(episodes)
        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]

        should_wizard = interactive_mode and (
            bool(errors)
            or bool(warnings)
            or (not has_map and robot_joints is not None)
        )
        if should_wizard:
            episodes, wiz_applied, _ = _interactive_wizard_single(
                episodes,
                saved_map,
                robot_joints=robot_joints,
                dt_override=effective_dt,
                save_map_path=save_map_path,
                out=out,
            )
            applied_fixes.extend(wiz_applied)
            issues = check(episodes)
            errors = [i for i in issues if i.severity == "error"]
            warnings = [i for i in issues if i.severity == "warning"]
        elif errors and yes:
            episodes, auto_applied = _apply_safe_fixes_single(episodes, dt_override=effective_dt)
            applied_fixes.extend(auto_applied)
            steps = [float(e["dt"]) for e in episodes]
            if any(fix.startswith("resampled") for fix in auto_applied):
                if all(step == steps[0] for step in steps):
                    saved_map.dt = steps[0]
                elif save_map_path is not None:
                    print("  the episodes have different intervals, so the saved map leaves dt out", file=out)
            issues = check(episodes)
            errors = [i for i in issues if i.severity == "error"]
            warnings = [i for i in issues if i.severity == "warning"]

        for w in warnings:
            print(format_issue(w), file=err)

        for loaded, final in zip(as_read, episodes):
            if loaded["runs"] and final["runs"]:
                audit.add(
                    [record],
                    [(loaded, r) for r in loaded["runs"][:2]],
                    [(final, r) for r in final["runs"][:2]],
                    applied=applied_fixes,
                )

        if errors:
            audit.check_lengths(episodes)
            audit.finish(out, err, failed=True)
            for issue in errors:
                print(format_issue(issue), file=err)
            if not yes and any(i.fix and i.fix.get("op") in ("resample", "reorder") for i in errors):
                print("Re-run with --yes to apply safe automatic fixes.", file=err)
            return 2

        if labels:
            apply_labels(episodes, labels, out)
        audit.check_lengths(episodes)
        if not audit.finish(out, err):
            return 2

        if save_map_path is not None:
            written = save_import_mapping(saved_map, save_map_path)
            print(f"Saved mapping to {written}", file=out)

        for msg in applied_fixes:
            print(f"Applied fix: {msg}", file=out)

        payload = [
            e if "format" in e else {"format": FORMAT_VERSION, **e} for e in episodes
        ]
        if described:
            attach(payload, described)
        for ep in payload:
            validate(ep)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(out_path, payload)
        run_count = len(payload[0]["runs"]) if payload else 0
        kind = "paired" if run_count == 2 else "single-run"
        print(f"Wrote {out_path} ({len(payload)} {kind} episode(s)).", file=out)
        return 0

    # --- Two input paths (pair A and B) ---
    adp_a, _ = resolved[0]
    adp_b, _ = resolved[1]
    name_a = names[0] if names is not None else None
    name_b = names[1] if names is not None else None

    # A bag usually holds one run, while a dataset holds many: --episode then picks from the dataset only.
    episode_a = episode_b = None
    numbered = False
    if episode is not None:
        (episode_a, episode_b), numbered = _pair_episode_args(
            [(adp_a, paths[0]), (adp_b, paths[1])], episode
        )
    def build_pair(pick_a, pick_b, *, prefix: str, prompt: bool):
        """Load, fix and combine one pair.

        Returns the episode and the fixes applied, or None and advice for the user.
        """
        records = [Record(paths[0], adp_a.name), Record(paths[1], adp_b.name)]

        def load(side: int, dt: float | None, stream: TextIO):
            records[side] = Record(paths[side], (adp_a, adp_b)[side].name)
            return _load_one_side(
                paths[side],
                (adp_a, adp_b)[side],
                mapping=field_mapping,
                episode_arg=(pick_a, pick_b)[side],
                run_name=(name_a, name_b)[side],
                source=source,
                task_override=effective_task,
                stream=stream,
                actions=actions,
                dt=dt,
                states=states,
                record=records[side],
            )

        ep_a, native_a = load(0, effective_dt, out)
        ep_b, native_b = load(1, effective_dt, out)

        if any(r.took_dt for r in records):
            saved_map.dt = effective_dt

        # Two bags with commands are sampled from their messages at one interval, so neither
        # is resampled afterwards and no command is lost to the other run's rate.
        read = [r.ros for r in records]
        if all(r.get("specs") for r in read):
            if effective_dt is not None:
                saved_map.dt = effective_dt
            else:
                needed = [r["wanted_dt"] for r in read if r["wanted_dt"] < 0.9 * r["state_dt"]]
                shared = min([max(float(ep_a["dt"]), float(ep_b["dt"])), *needed])
                if float(ep_a["dt"]) != shared or float(ep_b["dt"]) != shared:
                    if not _is_close_dt(float(ep_a["dt"]), float(ep_b["dt"])):
                        print(f"  {prefix}sampling both runs every {shared:g} s", file=out)
                    ep_a, ep_b = (load(side, shared, io.StringIO())[0] for side in (0, 1))

        for side, chosen, ep, other in (("A", pick_a, ep_a, ep_b), ("B", pick_b, ep_b, ep_a)):
            if numbered and chosen is None:
                print(f"  {side} holds a single run, so --episode {episode} applies to the other file", file=out)
                ep["seed"] = other["seed"]

        if effective_seed is not None:
            ep_a["seed"] = effective_seed
            ep_b["seed"] = effective_seed

        if names is None:
            ra = ep_a["runs"][0]
            rb = ep_b["runs"][0]
            if ra["name"] == rb["name"]:
                ra["name"] = f"A ({ra['name']})"
                rb["name"] = f"B ({rb['name']})"

        # For non-native inputs where task defaults to the filename stem, unify
        # task name cleanly unless the user supplied --task or both inputs are native.
        if effective_task is None and not (native_a and native_b):
            shared_task = ep_a.get("task") if ep_a.get("task") == ep_b.get("task") else "Robot"
            ep_a["task"] = shared_task
            ep_b["task"] = shared_task

        if task is not None:
            saved_map.task = task

        applied_fixes: list[str] = []
        if effective_dt is not None:
            if not _is_close_dt(float(ep_a["dt"]), effective_dt) or _has_irregular_issue(ep_a):
                old_a = float(ep_a["dt"])
                ep_a = _resample_episode_dict(ep_a, effective_dt)
                saved_map.dt = effective_dt
                applied_fixes.append(_resampled_note("A", old_a, effective_dt))
            if not _is_close_dt(float(ep_b["dt"]), effective_dt) or _has_irregular_issue(ep_b):
                old_b = float(ep_b["dt"])
                ep_b = _resample_episode_dict(ep_b, effective_dt)
                saved_map.dt = effective_dt
                applied_fixes.append(_resampled_note("B", old_b, effective_dt))

        if loaded_map is not None and loaded_map.reorder and "signals" in ep_a and "signals" in ep_b:
            sa, aa = ep_a["signals"]
            sb, ab = ep_b["signals"]
            if len(sa) == len(sb) and set(sa) == set(sb) and len(aa) == len(ab) and set(aa) == set(ab):
                if ep_a["signals"] != ep_b["signals"]:
                    ep_b = _reorder_episode_signals(ep_b, ep_a["signals"])
                    applied_fixes.append("reordered B's signal columns to match A")

        if loaded_map is not None and loaded_map.lag_trim is not None and loaded_map.lag_trim.samples > 0:
            lt = loaded_map.lag_trim
            if lt.side == "b":
                ep_b = _trim_episode_leading(ep_b, lt.samples)
                applied_fixes.append(f"trimmed {lt.samples} leading sample(s) from B")
            else:
                ep_a = _trim_episode_leading(ep_a, lt.samples)
                applied_fixes.append(f"trimmed {lt.samples} leading sample(s) from A")

        if yes or prompt:
            cut_a, cut_b, dropped = _drop_role_prefixes(ep_a, ep_b)
            if dropped:
                listed = ", ".join(map(repr, dropped))
                accept = yes
                if not accept:
                    try:
                        accept = _ask_yes_no(f"\nMatch signal names without {listed}?", default=True)
                    except _PromptEOF:
                        print("\nInput ended (EOF); leaving signal names as they are.", file=out)
                if accept:
                    _record_renames(
                        saved_map,
                        _changed_names((ep_a, ep_b), (cut_a["signals"], cut_b["signals"])),
                    )
                    ep_a, ep_b = cut_a, cut_b
                    applied_fixes.append(f"matched signal names without {listed}")

        issues = check_pair(ep_a, ep_b)
        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]

        lag_detected = False
        if prompt and not has_map and not errors:
            lag_detected = _estimate_lag_between_runs(ep_a, ep_b) is not None

        should_wizard = prompt and (
            bool(errors)
            or bool(warnings)
            or lag_detected
            or (not has_map and robot_joints is not None)
        )
        if should_wizard:
            ep_a, ep_b, wiz_applied, _ = _interactive_wizard_pair(
                ep_a,
                ep_b,
                saved_map,
                robot_joints=robot_joints,
                dt_override=effective_dt,
                save_map_path=save_map_path,
                out=out,
            )
            applied_fixes.extend(wiz_applied)
            issues = check_pair(ep_a, ep_b)
            errors = [i for i in issues if i.severity == "error"]
            warnings = [i for i in issues if i.severity == "warning"]
        elif errors and yes:
            ep_a, ep_b, auto_applied = _apply_safe_fixes_pair(
                ep_a, ep_b, issues, dt_override=effective_dt
            )
            applied_fixes.extend(auto_applied)
            if "reordered B's signal columns to match A" in auto_applied:
                saved_map.reorder = True
            if any(fix.startswith("resampled") for fix in auto_applied):
                saved_map.dt = float(ep_a["dt"])
            issues = check_pair(ep_a, ep_b)
            errors = [i for i in issues if i.severity == "error"]
            warnings = [i for i in issues if i.severity == "warning"]

        for w in warnings:
            print(prefix + format_issue(w), file=err)

        audit.add(
            records,
            [(r.loaded, r.loaded["runs"][0]) for r in records],
            [(ep_a, ep_a["runs"][0]), (ep_b, ep_b["runs"][0])],
            applied=applied_fixes,
        )

        if errors:
            for issue in errors:
                print(prefix + format_issue(issue), file=err)
            advice = []
            if not yes and any(i.fix and i.fix.get("op") in ("resample", "reorder") for i in errors):
                advice.append("Re-run with --yes to apply safe automatic fixes.")
            elif not yes and _drop_role_prefixes(ep_a, ep_b)[2]:
                advice.append("Re-run with --yes to match these names without their prefixes.")
            advice.append(_unnamed_hint(ep_a, ep_b))
            return None, [text for text in advice if text]

        applied_fixes = [prefix + msg for msg in applied_fixes]
        return _combine_pair(ep_a, ep_b), applied_fixes

    # Import every episode the two files share. Taking only the first would let a gate
    # pass without ever seeing the other seeds.
    catalogs = (
        (None, None)
        if episode is not None
        else (_episode_catalog(paths[0], adp_a), _episode_catalog(paths[1], adp_b))
    )
    if all(catalogs) and max(map(len, catalogs)) > 1:
        if effective_seed is not None:
            raise ValueError("The mapping sets one seed for several episodes; pass --episode N")
        both_native = adp_a.name == adp_b.name == "native"
        same_keys = {c[1:] for c in catalogs[0]} == {c[1:] for c in catalogs[1]}
        matched, issues = _match_episodes(
            *catalogs, by_task=effective_task is None and (both_native or same_keys)
        )
        if issues:
            for issue in issues:
                print(format_issue(issue), file=err)
            print("Pass --episode N to import a single pair.", file=err)
            return 2
        print(f"Pairing all {len(matched)} episodes by seed (use --episode N for one)", file=out)
        results = [
            build_pair(pick_a, pick_b, prefix=f"seed {seed}: ", prompt=False)
            for seed, pick_a, pick_b in matched
        ]
    else:
        results = [build_pair(episode_a, episode_b, prefix="", prompt=interactive_mode)]

    payload = [ep for ep, _ in results if ep is not None]
    if labels and len(payload) == len(results):
        apply_labels(payload, labels, out)
    audit.check_lengths(payload)
    allowed = audit.finish(out, err, failed=len(payload) < len(results))
    if len(payload) < len(results):
        if len(results) > 1:
            print(
                f"{len(results) - len(payload)} of {len(results)} episodes cannot be paired; "
                "nothing was written.",
                file=err,
            )
        for text in dict.fromkeys(t for ep, advice in results if ep is None for t in advice):
            print(text, file=err)
        if interactive_mode and len(results) > 1:
            print("Pass --episode N --save-map PATH to fix one pair interactively, "
                  "then --map PATH for the rest.", file=err)
        return 2
    if not allowed:
        return 2

    if effective_dt is None and len({ep["dt"] for ep in payload}) > 1 and saved_map.dt is not None:
        saved_map.dt = None
        if save_map_path is not None:
            print("  the episodes have different intervals, so the saved map leaves dt out", file=out)
    if save_map_path is not None:
        written = save_import_mapping(saved_map, save_map_path)
        print(f"Saved mapping to {written}", file=out)

    for _, applied in results:
        for msg in applied:
            print(f"Applied fix: {msg}", file=out)

    if described:
        attach(payload, described)
    for ep in payload:
        validate(ep)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, payload)
    ra, rb = payload[0]["runs"]
    if len(payload) > 1:
        print(
            f"Wrote {out_path} ({len(payload)} paired episodes: {ra['name']} vs {rb['name']}).",
            file=out,
        )
    else:
        print(
            f"Wrote {out_path} ({payload[0]['task']} seed {payload[0]['seed']}: "
            f"{ra['name']} [{len(ra['frames'])} steps] vs {rb['name']} [{len(rb['frames'])} steps], "
            f"dt={payload[0]['dt']:g}s).",
            file=out,
        )
    return 0


def register(subparsers) -> None:
    """Register the `policydiff import` subcommand."""
    imp = subparsers.add_parser(
        "import",
        help="Auto-detect and import recordings into validated PolicyDiff JSON",
    )
    imp.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        metavar="INPUT",
        help="One paired/single recording or two single-run inputs (A B)",
    )
    imp.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output PolicyDiff JSON or .json.gz file",
    )
    imp.add_argument(
        "--adapter",
        help="Explicit adapter name (default: auto-detect per input)",
    )
    imp.add_argument(
        "--map",
        dest="mapping",
        type=Path,
        help="Field-mapping YAML or JSON file (state, action, renames, units)",
    )
    imp.add_argument(
        "--episode",
        help="Episode index or ID to import (default: all episodes when importing two files "
        "or a native file, first otherwise)",
    )
    imp.add_argument(
        "--dt",
        type=float,
        help="Target sampling interval in seconds (resamples onto uniform grid)",
    )
    imp.add_argument(
        "--yes",
        action="store_true",
        help="Apply safe automatic fixes (resampling, signal reordering) without prompting",
    )
    imp.add_argument(
        "--robot",
        type=Path,
        metavar="PATH",
        help="Robot URDF/MJCF/xacro/SDF description to check joint names and guide interactive fixes",
    )
    imp.add_argument(
        "--save-map",
        type=Path,
        metavar="PATH",
        help="Save resolved import mapping choices to a YAML (.yaml/.yml) or JSON (.json) file",
    )
    imp.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive prompts even when stdin is a TTY",
    )
    imp.add_argument("--task", help="Task name stored in the output recording")
    imp.add_argument(
        "--outcomes",
        type=Path,
        metavar="CSV",
        help="Say which runs succeeded: a CSV with columns run (A or B), episode, outcome (success or failure) "
        "and optionally task, time (seconds) and note",
    )
    imp.add_argument(
        "--names",
        nargs="+",
        metavar="NAME",
        help="Run name(s) (one for single input, two for paired inputs)",
    )
    imp.add_argument("--source", help="Run source label override (e.g. Hardware, Simulation)")
    imp.add_argument(
        "--action",
        action="append",
        metavar="TOPIC[:FIELD]",
        help="ROS topic holding the policy's commands, repeatable (default: detected)",
    )
    imp.add_argument(
        "--state",
        action="append",
        metavar="TOPIC",
        help="ROS JointState topic to read; repeat it to merge several by joint name (default: one is detected)",
    )
    imp.add_argument(
        "--policies",
        nargs="+",
        metavar="MODEL",
        help="Model file behind each run, to compare size and structure (- for none)",
    )
    imp.add_argument(
        "--policy-info",
        nargs="+",
        metavar="FILE",
        help="YAML or JSON file with each model's training details (- for none)",
    )
    imp.add_argument(
        "--details",
        action="store_true",
        help="Print the full report: topics and columns used and ignored, names, timing, gaps and ranges",
    )
    imp.add_argument("--report", type=Path, metavar="PATH", help="Also save the report as JSON")
    imp.add_argument(
        "--strict",
        action="store_true",
        help="Exit 2 and write no recording if anything may make the pair wrong",
    )
    imp.add_argument(
        "--allow-warning",
        action="append",
        metavar="CODE",
        help="With --strict, accept this warning code (repeatable)",
    )


def run(args) -> int:
    """Execute the `policydiff import` CLI subcommand."""
    return import_recordings(
        args.inputs,
        args.output,
        adapter=args.adapter,
        mapping=args.mapping,
        episode=args.episode,
        dt=args.dt,
        yes=args.yes,
        task=args.task,
        names=args.names,
        source=args.source,
        actions=args.action,
        states=args.state,
        robot=args.robot,
        save_map=args.save_map,
        non_interactive=args.non_interactive,
        policies=args.policies,
        policy_info=args.policy_info,
        strict=args.strict,
        allow_warnings=args.allow_warning,
        report=args.report,
        details=args.details,
        outcomes=args.outcomes,
    )
