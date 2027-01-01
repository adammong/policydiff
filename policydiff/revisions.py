"""Track behavioral regressions, coverage, and threshold breaches across revisions."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from urllib.parse import quote

from .artifacts import check_pair, read_json, traces
from .diff import OBS, score_delta

STORE_FORMAT = 1
VALID_KINDS = ("commit", "checkpoint", "run")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _validate_revision_id(revision: str) -> str:
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("Revision ID must be a non-empty string")
    return revision.strip()


def _validate_kind(kind: str) -> str:
    if kind not in VALID_KINDS:
        raise ValueError(
            f"Invalid revision kind {kind!r}; expected one of {', '.join(VALID_KINDS)}"
        )
    return kind


def _parse_timestamp(value: str | None = None) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp must be a non-empty ISO 8601 string")
    raw = value.strip()
    if raw.endswith("Z") or raw.endswith("z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO 8601 timestamp {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="seconds")


def _timestamp_sort_key(value: str) -> tuple[int, str]:
    try:
        return (0, _parse_timestamp(value))
    except ValueError:
        return (1, str(value))


def _validate_threshold(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _validate_metadata(metadata: dict | None) -> dict:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object mapping")
    try:
        json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metadata must be strict JSON-serializable: {exc}") from exc
    return dict(metadata)


def _task_label(task: str | None) -> str:
    return task if isinstance(task, str) and task else "Hopper"


def _episode_label(task: str | None, seed: int) -> str:
    return f"{_task_label(task)} · seed {seed}"


def _key_sort_tuple(key: tuple[str | None, int]) -> tuple[str, int]:
    return (_task_label(key[0]), int(key[1]))


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("-", value.strip()).strip("-._")
    return cleaned or "revision"


def _fmt_num(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    if value == 0:
        return "0"
    if abs(value) >= 1000 or abs(value) < 0.001:
        return f"{value:.{digits}g}"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _fmt_signed(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "0"
    sign = "+" if value > 0 else ""
    return f"{sign}{_fmt_num(value, digits)}"


def _load_recording(path: str | Path) -> tuple[dict[tuple[str | None, int], dict], int]:
    """Read and validate a single-run or paired .json / .json.gz recording."""
    rec_path = Path(path)
    if not rec_path.is_file():
        raise ValueError(f"Recording file not found: {rec_path}")
    raw = read_json(rec_path)
    if isinstance(raw, dict):
        items = [raw]
    elif isinstance(raw, list) and raw:
        items = raw
    else:
        raise ValueError(f"Expected an episode object or non-empty list in {rec_path}")
    first = items[0]
    if not isinstance(first, dict) or not isinstance(first.get("runs"), list):
        raise ValueError(f"Invalid episode structure in {rec_path}")
    run_count = len(first["runs"])
    if run_count not in (1, 2):
        raise ValueError(
            f"Expected 1 or 2 runs per episode in {rec_path}, got {run_count}"
        )
    episodes = traces(rec_path, run_count)
    return episodes, run_count


def _extract_signals(ep: dict, run: dict) -> dict[str, list[float]]:
    """Extract canonical {group:name: values} signal vectors from an episode run."""
    frames = run["frames"]
    generic = "signals" in ep
    out: dict[str, list[float]] = {}
    if generic:
        state_names, action_names = ep["signals"]
        for i, name in enumerate(state_names):
            col = 1 + i
            out[f"state:{name}"] = [float(row[col]) for row in frames]
        act_start = 1 + len(state_names)
        for i, name in enumerate(action_names):
            col = act_start + i
            out[f"action:{name}"] = [float(row[col]) for row in frames]
    else:
        for i, name in enumerate(OBS):
            col = 1 + i
            if col >= 6:
                out[f"state:{name}"] = [
                    float(min(10, max(-10, row[col]))) for row in frames
                ]
            else:
                out[f"state:{name}"] = [float(row[col]) for row in frames]
        for i, name in enumerate(("hip", "knee", "ankle")):
            col = 12 + i
            out[f"action:{name}"] = [float(row[col]) for row in frames]
    return out


def _summarize_episode(ep: dict, run_count: int) -> dict:
    """Summarize one episode keyed by (task, seed), preserving unscored status."""
    run_index = 1 if run_count == 2 else 0
    run = ep["runs"][run_index]
    frames = run["frames"]
    dt = float(ep["dt"])
    steps = len(frames)
    has_rewards = ep.get("has_rewards", True) is not False and run.get("has_rewards", True) is not False
    return {
        "task": ep.get("task"),
        "task_label": _task_label(ep.get("task")),
        "seed": ep["seed"],
        "dt": dt,
        "steps": steps,
        "duration": round(steps * dt, 8),
        "scored": has_rewards,
        "return": float(run["score"]) if has_rewards else None,
        "run_name": run.get("name", ""),
        "outcome": run.get("outcome", ""),
        "signals": _extract_signals(ep, run),
    }


def _select_signal_keys(
    shared_keys: list[str], requested: list[str] | tuple[str, ...] | None
) -> list[str]:
    if not requested:
        return shared_keys
    selected = []
    seen = set()
    for item in requested:
        raw = item.strip()
        if not raw:
            continue
        if raw in shared_keys:
            if raw not in seen:
                selected.append(raw)
                seen.add(raw)
            continue
        matches = [k for k in shared_keys if k.split(":", 1)[1] == raw]
        for match in matches:
            if match not in seen:
                selected.append(match)
                seen.add(match)
    return selected


def _compute_signal_divergence(
    base_ep: dict,
    rev_ep: dict,
    requested_signals: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Compute max absolute signal divergence on shared frames against baseline."""
    base_sigs = base_ep["signals"]
    rev_sigs = rev_ep["signals"]
    shared_keys = [k for k in base_sigs if k in rev_sigs]
    keys = _select_signal_keys(shared_keys, requested_signals)
    if not keys:
        return {
            "max_abs": None,
            "peak_signal": None,
            "peak_step": None,
            "peak_seconds": None,
            "shared_steps": min(base_ep["steps"], rev_ep["steps"]),
            "compared_signals": 0,
        }
    shared_steps = min(base_ep["steps"], rev_ep["steps"])
    best_gap = -1.0
    best_sig = None
    best_step = None
    for key in keys:
        xs = base_sigs[key]
        ys = rev_sigs[key]
        for step in range(shared_steps):
            gap = abs(ys[step] - xs[step])
            if gap > best_gap:
                best_gap = gap
                best_sig = key
                best_step = step
    return {
        "max_abs": round(best_gap, 9) if best_gap >= 0 else None,
        "peak_signal": best_sig,
        "peak_step": best_step,
        "peak_seconds": round(best_step * rev_ep["dt"], 6)
        if best_step is not None
        else None,
        "shared_steps": shared_steps,
        "compared_signals": len(keys),
    }


def _build_replay_command(
    baseline_path: str,
    baseline_run_count: int,
    rev_path: str,
    rev_run_count: int,
) -> str:
    if rev_run_count == 2:
        return f"policydiff compare {shlex.quote(rev_path)}"
    if baseline_run_count == 1 and rev_run_count == 1:
        return f"policydiff compare {shlex.quote(baseline_path)} {shlex.quote(rev_path)}"
    return f"policydiff compare {shlex.quote(rev_path)}"


def _relative_href(from_html: Path, target: Path) -> str:
    rel = os.path.relpath(target.resolve(), start=from_html.resolve().parent)
    posix = Path(rel).as_posix()
    return quote(posix, safe="/-._~")


def _normalize_store_entry(entry: dict, idx: int) -> dict:
    if not isinstance(entry, dict):
        raise ValueError(f"Revision entry {idx} must be a mapping")
    revision = _validate_revision_id(entry.get("revision"))
    path = entry.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"Revision {revision!r} is missing a recording path")
    kind = _validate_kind(entry.get("kind", "run"))
    label = entry.get("label")
    if label is not None and not isinstance(label, str):
        raise ValueError(f"Revision {revision!r} label must be a string")
    timestamp = _parse_timestamp(entry.get("timestamp"))
    metadata = _validate_metadata(entry.get("metadata"))
    return {
        "revision": revision,
        "path": path,
        "label": label,
        "kind": kind,
        "timestamp": timestamp,
        "metadata": metadata,
    }


class RevisionTracker:
    """Persistent JSON history store associating recordings with revisions."""

    def __init__(self, store_path: str | Path):
        self.store_path = Path(store_path)

    def load(self) -> list[dict]:
        if not self.store_path.exists():
            return []
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read revision store {self.store_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Revision store {self.store_path} must be a JSON object")
        fmt = raw.get("format", STORE_FORMAT)
        if type(fmt) is not int or fmt != STORE_FORMAT:
            raise ValueError(
                f"Unsupported revision store format {fmt!r}; expected {STORE_FORMAT}"
            )
        revisions = raw.get("revisions")
        if not isinstance(revisions, list):
            raise ValueError(f"Revision store {self.store_path} must contain a revisions list")
        entries = [_normalize_store_entry(item, i) for i, item in enumerate(revisions)]
        seen = set()
        for entry in entries:
            if entry["revision"] in seen:
                raise ValueError(
                    f"Duplicate revision {entry['revision']!r} in {self.store_path}"
                )
            seen.add(entry["revision"])
        return entries

    def save(self, entries: list[dict]) -> Path:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": STORE_FORMAT, "revisions": entries}
        self.store_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return self.store_path

    def add(
        self,
        path: str | Path,
        revision: str,
        *,
        label: str | None = None,
        kind: str = "run",
        timestamp: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        rev_id = _validate_revision_id(revision)
        rev_kind = _validate_kind(kind)
        ts = _parse_timestamp(timestamp)
        meta = _validate_metadata(metadata)
        if label is not None and not isinstance(label, str):
            raise ValueError("label must be a string")
        resolved = Path(path).resolve()
        episodes, run_count = _load_recording(resolved)
        entries = self.load()
        if any(e["revision"] == rev_id for e in entries):
            raise ValueError(
                f"Revision {rev_id!r} already exists in {self.store_path}"
            )
        entry = {
            "revision": rev_id,
            "path": str(resolved),
            "label": label,
            "kind": rev_kind,
            "timestamp": ts,
            "metadata": {
                **meta,
                "episode_count": len(episodes),
                "run_count": run_count,
            },
        }
        # Keep caller metadata untouched if user supplied episode_count/run_count.
        for key in ("episode_count", "run_count"):
            if key in meta:
                entry["metadata"][key] = meta[key]
        entries.append(entry)
        self.save(entries)
        return entry

    def report(
        self,
        *,
        baseline: str | None = None,
        return_drop: float | None = None,
        duration_drop: float | None = None,
        signal_gap: float | None = None,
        signals: list[str] | tuple[str, ...] | None = None,
    ) -> dict:
        entries = self.load()
        return compare_revisions(
            entries,
            baseline=baseline,
            return_drop=return_drop,
            duration_drop=duration_drop,
            signal_gap=signal_gap,
            signals=signals,
        )


def compare_revisions(
    entries: list[dict],
    *,
    baseline: str | None = None,
    return_drop: float | None = None,
    duration_drop: float | None = None,
    signal_gap: float | None = None,
    signals: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Compare matched (task, seed) episodes chronologically across revisions."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("Provide at least one revision entry to compare")
    return_drop = _validate_threshold("return_drop", return_drop)
    duration_drop = _validate_threshold("duration_drop", duration_drop)
    signal_gap = _validate_threshold("signal_gap", signal_gap)

    normalized = [_normalize_store_entry(item, i) for i, item in enumerate(entries)]
    seen_ids = set()
    for item in normalized:
        if item["revision"] in seen_ids:
            raise ValueError(f"Duplicate revision {item['revision']!r}")
        seen_ids.add(item["revision"])

    ordered = [
        item
        for _, item in sorted(
            enumerate(normalized),
            key=lambda pair: (_timestamp_sort_key(pair[1]["timestamp"]), pair[0]),
        )
    ]

    if baseline is None:
        base_entry = ordered[0]
    else:
        base_id = _validate_revision_id(baseline)
        matches = [item for item in ordered if item["revision"] == base_id]
        if not matches:
            raise ValueError(f"Baseline revision {base_id!r} not found")
        base_entry = matches[0]

    loaded = []
    for item in ordered:
        raw_eps, run_count = _load_recording(item["path"])
        summaries = {key: _summarize_episode(ep, run_count) for key, ep in raw_eps.items()}
        loaded.append(
            {
                "entry": item,
                "run_count": run_count,
                "raw_episodes": raw_eps,
                "summaries": summaries,
            }
        )

    base_loaded = next(
        item for item in loaded if item["entry"]["revision"] == base_entry["revision"]
    )
    baseline_keys = sorted(base_loaded["summaries"].keys(), key=_key_sort_tuple)
    baseline_key_set = set(baseline_keys)

    all_keys_set = set(baseline_key_set)
    for item in loaded:
        all_keys_set.update(item["summaries"].keys())
    all_keys = sorted(all_keys_set, key=_key_sort_tuple)

    requested_signals = list(signals) if signals is not None else None
    if requested_signals is not None:
        available = set()
        for item in loaded:
            for ep in item["summaries"].values():
                for sig in ep["signals"]:
                    available.add(sig)
                    available.add(sig.split(":", 1)[1])
        missing_sigs = [s for s in requested_signals if s not in available]
        if missing_sigs:
            raise ValueError(f"Unknown signal(s): {', '.join(missing_sigs)}")

    first_breach_by_key: dict[tuple[str | None, int], dict] = {}
    revisions_out: list[dict] = []
    prev_summaries: dict[tuple[str | None, int], dict] | None = None
    prev_key_set: set[tuple[str | None, int]] = set()
    total_missing_events = 0
    unscored_cell_count = 0
    all_added_keys: set[tuple[str | None, int]] = set()

    for item in loaded:
        entry = item["entry"]
        rev_id = entry["revision"]
        run_count = item["run_count"]
        summaries = item["summaries"]
        is_base = rev_id == base_entry["revision"]
        rev_key_set = set(summaries.keys())

        missing_keys = sorted(baseline_key_set - rev_key_set, key=_key_sort_tuple)
        added_keys = sorted(rev_key_set - baseline_key_set, key=_key_sort_tuple)
        dropped_from_prev_keys = (
            sorted(prev_key_set - rev_key_set, key=_key_sort_tuple)
            if prev_summaries is not None
            else []
        )
        matched_count = len(baseline_key_set & rev_key_set)
        expected_count = len(baseline_key_set)
        coverage_ratio = (
            round(matched_count / expected_count, 6) if expected_count else 1.0
        )
        all_added_keys.update(added_keys)
        total_missing_events += len(missing_keys)

        replay_command = (
            None
            if is_base
            else _build_replay_command(
                base_entry["path"],
                base_loaded["run_count"],
                entry["path"],
                run_count,
            )
        )

        ep_cells: dict[str, dict] = {}
        rev_breaches = 0
        rev_first_breaches = 0
        rev_unscored = 0

        for key in all_keys:
            cell_id = _episode_label(key[0], key[1])
            base_ep = base_loaded["summaries"].get(key)
            rev_ep = summaries.get(key)
            prev_ep = prev_summaries.get(key) if prev_summaries is not None else None

            if rev_ep is None:
                if key in baseline_key_set:
                    ep_cells[cell_id] = {
                        "task": _task_label(key[0]),
                        "seed": key[1],
                        "status": "missing",
                        "present": False,
                        "scored": None,
                        "return": None,
                        "return_delta": None,
                        "return_drop": None,
                        "prev_return_delta": None,
                        "duration": None,
                        "duration_delta": None,
                        "duration_drop": None,
                        "prev_duration_delta": None,
                        "steps": None,
                        "prev_steps_delta": None,
                        "signal_gap": None,
                        "peak_signal": None,
                        "peak_step": None,
                        "peak_seconds": None,
                        "breaches": [],
                        "is_first_breach": False,
                        "replay_command": None,
                        "replay_path": None,
                    }
                continue

            scored = rev_ep["scored"]
            if not scored:
                rev_unscored += 1
                unscored_cell_count += 1

            prev_ret_delta = None
            prev_dur_delta = None
            prev_steps_delta = None
            if prev_ep is not None:
                if scored and prev_ep["scored"]:
                    prev_ret_delta = score_delta(prev_ep["return"], rev_ep["return"])
                prev_dur_delta = round(rev_ep["duration"] - prev_ep["duration"], 8)
                prev_steps_delta = rev_ep["steps"] - prev_ep["steps"]

            if base_ep is None:
                ep_cells[cell_id] = {
                    "task": rev_ep["task_label"],
                    "seed": key[1],
                    "status": "added" if scored else "unscored",
                    "present": True,
                    "added": True,
                    "scored": scored,
                    "return": rev_ep["return"],
                    "return_delta": None,
                    "return_drop": None,
                    "prev_return_delta": prev_ret_delta,
                    "duration": rev_ep["duration"],
                    "duration_delta": None,
                    "duration_drop": None,
                    "prev_duration_delta": prev_dur_delta,
                    "steps": rev_ep["steps"],
                    "prev_steps_delta": prev_steps_delta,
                    "signal_gap": None,
                    "peak_signal": None,
                    "peak_step": None,
                    "peak_seconds": None,
                    "breaches": [],
                    "is_first_breach": False,
                    "replay_command": None,
                    "replay_path": None,
                }
                continue

            both_scored = base_ep["scored"] and scored
            ret_delta = (
                score_delta(base_ep["return"], rev_ep["return"])
                if both_scored
                else None
            )
            ret_drop_val = (
                round(-ret_delta, 9) if ret_delta is not None else None
            )
            dur_delta = round(rev_ep["duration"] - base_ep["duration"], 8)
            dur_drop_val = round(-dur_delta, 8)

            if is_base:
                div = {
                    "max_abs": 0.0,
                    "peak_signal": None,
                    "peak_step": None,
                    "peak_seconds": None,
                    "shared_steps": rev_ep["steps"],
                    "compared_signals": len(rev_ep["signals"]),
                }
            else:
                div = _compute_signal_divergence(
                    base_ep, rev_ep, requested_signals
                )

            reasons = []
            if not is_base:
                if (
                    return_drop is not None
                    and both_scored
                    and ret_drop_val is not None
                    and ret_drop_val > return_drop
                ):
                    reasons.append(
                        {
                            "metric": "return_drop",
                            "value": ret_drop_val,
                            "threshold": return_drop,
                            "message": (
                                f"return dropped {_fmt_num(ret_drop_val)} "
                                f"(limit {_fmt_num(return_drop)})"
                            ),
                        }
                    )
                if duration_drop is not None and dur_drop_val > duration_drop:
                    reasons.append(
                        {
                            "metric": "duration_drop",
                            "value": dur_drop_val,
                            "threshold": duration_drop,
                            "message": (
                                f"duration dropped {_fmt_num(dur_drop_val)}s "
                                f"(limit {_fmt_num(duration_drop)}s)"
                            ),
                        }
                    )
                if (
                    signal_gap is not None
                    and div["max_abs"] is not None
                    and div["max_abs"] > signal_gap
                ):
                    sig_desc = (
                        f" on {div['peak_signal']} @ {_fmt_num(div['peak_seconds'], 3)}s"
                        if div["peak_signal"] is not None
                        else ""
                    )
                    reasons.append(
                        {
                            "metric": "signal_gap",
                            "value": div["max_abs"],
                            "threshold": signal_gap,
                            "signal": div["peak_signal"],
                            "step": div["peak_step"],
                            "seconds": div["peak_seconds"],
                            "message": (
                                f"signal gap {_fmt_num(div['max_abs'])} "
                                f"(limit {_fmt_num(signal_gap)}){sig_desc}"
                            ),
                        }
                    )

            is_first = False
            if reasons:
                rev_breaches += 1
                if key not in first_breach_by_key:
                    is_first = True
                    rev_first_breaches += 1
                    first_breach_by_key[key] = {
                        "task": rev_ep["task_label"],
                        "seed": key[1],
                        "episode": cell_id,
                        "revision": rev_id,
                        "timestamp": entry["timestamp"],
                        "label": entry["label"],
                        "kind": entry["kind"],
                        "reasons": reasons,
                        "baseline_revision": base_entry["revision"],
                        "baseline_path": base_entry["path"],
                        "revision_path": entry["path"],
                        "replay_command": replay_command,
                        "replay_path": None,
                        "peak_signal": div["peak_signal"],
                        "peak_step": div["peak_step"],
                        "peak_seconds": div["peak_seconds"],
                        "scored": scored,
                    }

            if is_base:
                status = "baseline" if scored else "unscored"
            elif reasons:
                status = "breach"
            elif not scored:
                status = "unscored"
            else:
                status = "ok"

            ep_cells[cell_id] = {
                "task": rev_ep["task_label"],
                "seed": key[1],
                "status": status,
                "present": True,
                "added": False,
                "scored": scored,
                "return": rev_ep["return"],
                "return_delta": ret_delta,
                "return_drop": ret_drop_val,
                "prev_return_delta": prev_ret_delta,
                "duration": rev_ep["duration"],
                "duration_delta": dur_delta,
                "duration_drop": dur_drop_val,
                "prev_duration_delta": prev_dur_delta,
                "steps": rev_ep["steps"],
                "prev_steps_delta": prev_steps_delta,
                "signal_gap": div["max_abs"],
                "peak_signal": div["peak_signal"],
                "peak_step": div["peak_step"],
                "peak_seconds": div["peak_seconds"],
                "breaches": reasons,
                "is_first_breach": is_first,
                "replay_command": replay_command if reasons else None,
                "replay_path": None,
            }

        if is_base:
            rev_status = "baseline"
        elif rev_breaches > 0:
            rev_status = "breach"
        elif missing_keys:
            rev_status = "missing"
        elif rev_unscored == len(summaries) and summaries:
            rev_status = "unscored"
        else:
            rev_status = "ok"

        revisions_out.append(
            {
                "revision": rev_id,
                "label": entry["label"],
                "kind": entry["kind"],
                "timestamp": entry["timestamp"],
                "path": entry["path"],
                "metadata": entry["metadata"],
                "run_count": run_count,
                "is_baseline": is_base,
                "status": rev_status,
                "expected_count": expected_count,
                "matched_count": matched_count,
                "coverage_ratio": coverage_ratio,
                "missing_seeds": [
                    {"task": _task_label(k[0]), "seed": k[1], "episode": _episode_label(k[0], k[1])}
                    for k in missing_keys
                ],
                "dropped_from_previous": [
                    {"task": _task_label(k[0]), "seed": k[1], "episode": _episode_label(k[0], k[1])}
                    for k in dropped_from_prev_keys
                ],
                "added_seeds": [
                    {"task": _task_label(k[0]), "seed": k[1], "episode": _episode_label(k[0], k[1])}
                    for k in added_keys
                ],
                "has_breach": rev_breaches > 0,
                "breach_count": rev_breaches,
                "first_breach_count": rev_first_breaches,
                "unscored_count": rev_unscored,
                "replay_command": replay_command,
                "replay_path": None,
                "episodes": ep_cells,
            }
        )
        prev_summaries = summaries
        prev_key_set = rev_key_set

    first_breaches = [
        first_breach_by_key[k] for k in sorted(first_breach_by_key, key=_key_sort_tuple)
    ]

    return {
        "format": STORE_FORMAT,
        "baseline_revision": base_entry["revision"],
        "baseline_path": base_entry["path"],
        "thresholds": {
            "return_drop": return_drop,
            "duration_drop": duration_drop,
            "signal_gap": signal_gap,
            "signals": requested_signals,
        },
        "episodes": [
            {
                "task": _task_label(k[0]),
                "seed": k[1],
                "episode": _episode_label(k[0], k[1]),
                "in_baseline": k in baseline_key_set,
                "baseline_scored": base_loaded["summaries"][k]["scored"]
                if k in baseline_key_set
                else None,
                "baseline_return": base_loaded["summaries"][k]["return"]
                if k in baseline_key_set
                else None,
                "baseline_duration": base_loaded["summaries"][k]["duration"]
                if k in baseline_key_set
                else None,
                "first_breach": first_breach_by_key.get(k),
            }
            for k in all_keys
        ],
        "revisions": revisions_out,
        "summary": {
            "revision_count": len(revisions_out),
            "baseline_revision": base_entry["revision"],
            "episode_count": len(baseline_keys),
            "total_tracked_episodes": len(all_keys),
            "breached_episodes": len(first_breaches),
            "breach_revision_count": sum(1 for r in revisions_out if r["has_breach"]),
            "missing_coverage_events": total_missing_events,
            "missing_coverage_revisions": sum(
                1 for r in revisions_out if r["missing_seeds"]
            ),
            "added_episode_keys": [
                {"task": _task_label(k[0]), "seed": k[1], "episode": _episode_label(k[0], k[1])}
                for k in sorted(all_added_keys, key=_key_sort_tuple)
            ],
            "unscored_episodes": unscored_cell_count,
            "has_breach": bool(first_breaches),
            "has_missing_coverage": total_missing_events > 0,
            "first_breaches": first_breaches,
        },
    }


def _unjudged(report: dict) -> list[str]:
    """Why a breach check can't pass: thresholds that had no value to judge."""
    names = [n for n in ("return_drop", "duration_drop", "signal_gap") if report["thresholds"][n] is not None]
    if not names:
        return ["no threshold was given. Add --return-drop, --duration-drop or --signal-gap"]
    later = [r for r in report["revisions"] if not r["is_baseline"]]
    if not later:
        return ["there is no revision to compare with the baseline"]
    problems = []
    for rev in later:
        for name in names:
            cells = rev["episodes"].values()
            if not any(c["present"] and not c["added"] and c[name] is not None for c in cells):
                why = " (returns need rewards on both sides)" if name == "return_drop" else ""
                problems.append(
                    f"--{name.replace('_', '-')} judged no episode of revision {rev['revision']}{why}"
                )
    return problems


def _compatible_shared_episodes(base_path: str | Path, rev_path: str | Path) -> tuple[list[dict], list[dict]]:
    base_eps, base_count = _load_recording(base_path)
    rev_eps, rev_count = _load_recording(rev_path)
    if base_count != 1 or rev_count != 1:
        return [], []
    shared_a = []
    shared_b = []
    for key in sorted(base_eps.keys() & rev_eps.keys(), key=_key_sort_tuple):
        ep_a = base_eps[key]
        ep_b = rev_eps[key]
        issues = check_pair(ep_a, ep_b)
        if any(i.severity == "error" for i in issues):
            continue
        shared_a.append(ep_a)
        shared_b.append(ep_b)
    return shared_a, shared_b


def generate_replays(
    report: dict,
    replay_dir: str | Path,
    *,
    html_path: str | Path | None = None,
) -> dict[str, Path]:
    """Generate standalone Compare HTML replay files for revisions and link them."""
    from .cli import render_comparison

    out_dir = Path(replay_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(report["baseline_path"])
    generated: dict[str, Path] = {}
    used_names: set[str] = set()

    for rev in report["revisions"]:
        if rev["is_baseline"]:
            continue
        rev_id = rev["revision"]
        rev_path = Path(rev["path"])
        stem = _slugify(rev_id)
        name = f"{stem}.html"
        counter = 2
        while name in used_names:
            name = f"{stem}-{counter}.html"
            counter += 1
        used_names.add(name)
        target = out_dir / name

        try:
            if rev["run_count"] == 2:
                replay_html = render_comparison([rev_path])
            elif not rev["missing_seeds"] and not rev["added_seeds"]:
                replay_html = render_comparison([base_path, rev_path])
            else:
                shared_a, shared_b = _compatible_shared_episodes(base_path, rev_path)
                if not shared_a:
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_a = Path(tmp) / "baseline.json"
                    tmp_b = Path(tmp) / "revision.json"
                    tmp_a.write_text(json.dumps(shared_a, allow_nan=False), encoding="utf8")
                    tmp_b.write_text(json.dumps(shared_b, allow_nan=False), encoding="utf8")
                    replay_html = render_comparison([tmp_a, tmp_b])
        except (ValueError, OSError):
            continue

        target.write_text(replay_html, encoding="utf8")
        generated[rev_id] = target
        link_val = (
            _relative_href(Path(html_path), target)
            if html_path is not None
            else str(target.resolve())
        )
        rev["replay_path"] = link_val
        rev["replay_file"] = str(target.resolve())
        for cell in rev["episodes"].values():
            if cell.get("breaches"):
                cell["replay_path"] = link_val
                cell["replay_file"] = str(target.resolve())

    for breach in report["summary"]["first_breaches"]:
        rev_id = breach["revision"]
        if rev_id in generated:
            target = generated[rev_id]
            link_val = (
                _relative_href(Path(html_path), target)
                if html_path is not None
                else str(target.resolve())
            )
            breach["replay_path"] = link_val
            breach["replay_file"] = str(target.resolve())

    for ep in report["episodes"]:
        fb = ep.get("first_breach")
        if fb and fb["revision"] in generated:
            target = generated[fb["revision"]]
            link_val = (
                _relative_href(Path(html_path), target)
                if html_path is not None
                else str(target.resolve())
            )
            fb["replay_path"] = link_val
            fb["replay_file"] = str(target.resolve())

    return generated


def format_revision_report(report: dict) -> str:
    """Render a concise terminal report of revision coverage and breaches."""
    s = report["summary"]
    th = report["thresholds"]
    active_th = []
    if th["return_drop"] is not None:
        active_th.append(f"return_drop>{_fmt_num(th['return_drop'])}")
    if th["duration_drop"] is not None:
        active_th.append(f"duration_drop>{_fmt_num(th['duration_drop'])}s")
    if th["signal_gap"] is not None:
        active_th.append(f"signal_gap>{_fmt_num(th['signal_gap'])}")
    th_text = ", ".join(active_th) if active_th else "none"

    lines = [
        "PolicyDiff Regression Timeline",
        (
            f"Baseline: {report['baseline_revision']} · "
            f"{s['revision_count']} revisions · "
            f"{s['episode_count']} expected episodes · "
            f"thresholds: {th_text}"
        ),
        (
            f"Breached episodes: {s['breached_episodes']} · "
            f"Missing coverage events: {s['missing_coverage_events']} · "
            f"Added episodes: {len(s['added_episode_keys'])} · "
            f"Unscored cells: {s['unscored_episodes']}"
        ),
        "",
        f"{'REVISION':16} {'KIND':10} {'TIMESTAMP':20} {'COV':9} {'STATUS':14} NOTES",
    ]
    for rev in report["revisions"]:
        cov = f"{rev['matched_count']}/{rev['expected_count']}"
        status = rev["status"].upper()
        if rev["status"] == "breach":
            status = f"BREACH ({rev['breach_count']})"
        notes = []
        if rev["missing_seeds"]:
            names = ", ".join(m["episode"] for m in rev["missing_seeds"])
            notes.append(f"missing: {names}")
        if rev["added_seeds"]:
            names = ", ".join(a["episode"] for a in rev["added_seeds"])
            notes.append(f"added: {names}")
        if rev["first_breach_count"]:
            notes.append(f"{rev['first_breach_count']} first breach(es)")
        if rev["label"]:
            notes.append(rev["label"])
        lines.append(
            f"{rev['revision']:16} {rev['kind']:10} {rev['timestamp'][:19]:20} "
            f"{cov:9} {status:14} {'; '.join(notes)}"
        )

    if s["first_breaches"]:
        lines.append("")
        lines.append("First observed threshold breaches:")
        for fb in s["first_breaches"]:
            reasons = "; ".join(r["message"] for r in fb["reasons"])
            lines.append(
                f"  - {fb['episode']} -> {fb['revision']} ({fb['timestamp'][:19]}): {reasons}"
            )
            lines.append(f"    replay: {fb['replay_command']}")
            if fb.get("replay_path"):
                lines.append(f"    html:   {fb['replay_path']}")

    missing_revs = [r for r in report["revisions"] if r["missing_seeds"]]
    if missing_revs:
        lines.append("")
        lines.append("Missing coverage:")
        for rev in missing_revs:
            names = ", ".join(m["episode"] for m in rev["missing_seeds"])
            lines.append(f"  - {rev['revision']} ({rev['matched_count']}/{rev['expected_count']}): {names}")

    if report["episodes"]:
        lines.append("")
        header = ["EPISODE".ljust(22)] + [
            r["revision"][:12].rjust(12) for r in report["revisions"]
        ]
        lines.append(" ".join(header))
        for ep in report["episodes"]:
            row = [ep["episode"][:22].ljust(22)]
            for rev in report["revisions"]:
                cell = rev["episodes"].get(ep["episode"])
                if cell is None:
                    tag = "—"
                elif cell["status"] == "baseline":
                    tag = "BASE" if cell["scored"] else "BASE/UNSC"
                elif cell["status"] == "missing":
                    tag = "MISS"
                elif cell["status"] == "added":
                    tag = "ADDED"
                elif cell["status"] == "breach":
                    tag = "BREACH*" if cell["is_first_breach"] else "BREACH"
                elif cell["status"] == "unscored":
                    tag = "UNSC"
                else:
                    tag = "OK"
                row.append(tag.rjust(12))
            lines.append(" ".join(row))
    return "\n".join(lines)


def _svg_sparkline(
    values: list[float | None],
    *,
    width: int = 120,
    height: int = 28,
    stroke: str = "#79c0ff",
) -> str:
    pts = [(i, v) for i, v in enumerate(values) if v is not None and math.isfinite(v)]
    if not pts:
        return '<span class="spark-empty">—</span>'
    vmin = min(v for _, v in pts)
    vmax = max(v for _, v in pts)
    span = vmax - vmin
    denom_x = max(1, len(values) - 1)
    pad = 4
    coords = []
    dots = []
    for i, v in pts:
        x = pad + (i / denom_x) * (width - 2 * pad)
        if span == 0:
            y = height / 2
        else:
            y = height - pad - ((v - vmin) / span) * (height - 2 * pad)
        coords.append(f"{x:.1f},{y:.1f}")
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="{stroke}"/>')
    poly = (
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.8" '
        f'stroke-linejoin="round" stroke-linecap="round" points="{" ".join(coords)}"/>'
        if len(coords) >= 2
        else ""
    )
    return (
        f'<svg class="spark" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" aria-hidden="true">'
        f"{poly}{''.join(dots)}</svg>"
    )


def _badge(status: str, *, is_first: bool = False) -> str:
    labels = {
        "baseline": "Baseline",
        "ok": "OK",
        "breach": "First Breach" if is_first else "Breach",
        "missing": "Missing",
        "added": "Added",
        "unscored": "Unscored",
    }
    label = labels.get(status, status.title())
    cls = f"badge {escape(status)}" + (" first" if is_first else "")
    return f'<span class="{cls}">{escape(label)}</span>'


def render_revision_html(report: dict) -> str:
    """Render a standalone dark-theme HTML regression timeline report."""
    s = report["summary"]
    th = report["thresholds"]
    revs = report["revisions"]
    eps = report["episodes"]

    threshold_pills = []
    if th["return_drop"] is not None:
        threshold_pills.append(
            f'<span class="pill">return drop &gt; {escape(_fmt_num(th["return_drop"]))}</span>'
        )
    if th["duration_drop"] is not None:
        threshold_pills.append(
            f'<span class="pill">duration drop &gt; {escape(_fmt_num(th["duration_drop"]))}s</span>'
        )
    if th["signal_gap"] is not None:
        threshold_pills.append(
            f'<span class="pill">signal gap &gt; {escape(_fmt_num(th["signal_gap"]))}</span>'
        )
    if th.get("signals"):
        threshold_pills.append(
            f'<span class="pill">signals: {escape(", ".join(th["signals"]))}</span>'
        )
    if not threshold_pills:
        threshold_pills.append('<span class="pill muted">No thresholds configured</span>')

    coverage_spark = _svg_sparkline(
        [r["coverage_ratio"] * 100.0 for r in revs],
        width=220,
        height=38,
        stroke="#7ee787",
    )

    timeline_cards = []
    for rev in revs:
        rev_id = escape(rev["revision"])
        label_html = (
            f'<div class="tl-label">{escape(rev["label"])}</div>'
            if rev["label"]
            else ""
        )
        cov_pct = f"{rev['coverage_ratio'] * 100:.0f}%"
        missing_note = (
            f'<div class="tl-warn">Missing {len(rev["missing_seeds"])}</div>'
            if rev["missing_seeds"]
            else ""
        )
        added_note = (
            f'<div class="tl-added">Added {len(rev["added_seeds"])}</div>'
            if rev["added_seeds"]
            else ""
        )
        replay_html = ""
        if rev.get("replay_path"):
            replay_html = (
                f'<a class="replay-link" href="{escape(rev["replay_path"], quote=True)}">'
                "Open Compare Replay →</a>"
            )
        elif rev.get("replay_command"):
            replay_html = f'<code class="cmd-inline">{escape(rev["replay_command"])}</code>'
        timeline_cards.append(
            f"""
            <div class="tl-card status-{escape(rev["status"])}">
              <div class="tl-top">
                <span class="tl-rev">{rev_id}</span>
                {_badge(rev["status"], is_first=rev["first_breach_count"] > 0)}
              </div>
              <div class="tl-meta">{escape(rev["kind"])} · {escape(rev["timestamp"][:19])} UTC</div>
              {label_html}
              <div class="tl-cov">Coverage: <strong>{rev["matched_count"]}/{rev["expected_count"]}</strong> ({cov_pct})</div>
              {missing_note}{added_note}
              <div class="tl-actions">{replay_html}</div>
            </div>
            """
        )

    breach_section = ""
    if s["first_breaches"]:
        cards = []
        for fb in s["first_breaches"]:
            reason_items = "".join(
                f"<li>{escape(r['message'])}</li>" for r in fb["reasons"]
            )
            action = (
                f'<a class="replay-btn" href="{escape(fb["replay_path"], quote=True)}">'
                f"Open First Breach Replay ({escape(fb['revision'])}) →</a>"
                if fb.get("replay_path")
                else f'<code class="cmd-block">{escape(fb["replay_command"])}</code>'
            )
            cards.append(
                f"""
                <div class="breach-card">
                  <div class="breach-head">
                    <div>
                      <span class="breach-ep">{escape(fb["episode"])}</span>
                      <span class="breach-arrow">→ first breached at</span>
                      <span class="breach-rev">{escape(fb["revision"])}</span>
                    </div>
                    <span class="breach-ts">{escape(fb["timestamp"][:19])} UTC</span>
                  </div>
                  <ul class="breach-reasons">{reason_items}</ul>
                  <div class="breach-foot">
                    {action}
                    <code class="cmd-subtle">{escape(fb["replay_command"])}</code>
                  </div>
                </div>
                """
            )
        breach_section = f"""
        <section class="panel">
          <h2>First Observed Threshold Breaches</h2>
          <div class="breach-list">{''.join(cards)}</div>
        </section>
        """

    missing_revs = [r for r in revs if r["missing_seeds"]]
    missing_section = ""
    if missing_revs:
        rows = []
        for rev in missing_revs:
            seeds = ", ".join(escape(m["episode"]) for m in rev["missing_seeds"])
            rows.append(
                f"<li><strong>{escape(rev['revision'])}</strong> "
                f"({rev['matched_count']}/{rev['expected_count']} matched): {seeds}</li>"
            )
        missing_section = f"""
        <section class="panel warn-panel">
          <h2>Missing Coverage Warnings</h2>
          <ul class="missing-list">{''.join(rows)}</ul>
        </section>
        """

    header_cells = [
        "<th>Episode</th>",
        "<th>Trend</th>",
        *[
            f"<th><div>{escape(r['revision'])}</div>"
            f"<div class='th-sub'>{r['matched_count']}/{r['expected_count']} · {escape(r['kind'])}</div></th>"
            for r in revs
        ],
    ]
    matrix_rows = []
    for ep in eps:
        ep_key = ep["episode"]
        ret_series = []
        dur_series = []
        for r in revs:
            c = r["episodes"].get(ep_key)
            if c and c["present"]:
                ret_series.append(c["return"] if c["scored"] else None)
                dur_series.append(c["duration"])
            else:
                ret_series.append(None)
                dur_series.append(None)
        use_return = any(v is not None for v in ret_series)
        spark = _svg_sparkline(
            ret_series if use_return else dur_series,
            stroke="#79c0ff" if use_return else "#d2a8ff",
        )
        cells = [
            f"<td class='ep-col'><div class='ep-name'>{escape(ep_key)}</div>"
            f"<div class='ep-sub'>{'return' if use_return else 'duration (unscored)'}"
            f"{' · added' if not ep['in_baseline'] else ''}</div></td>",
            f"<td class='spark-col'>{spark}</td>",
        ]
        for rev in revs:
            cell = rev["episodes"].get(ep_key)
            if cell is None:
                cells.append('<td class="cell empty">—</td>')
                continue
            if not cell["present"]:
                cells.append(
                    f'<td class="cell missing">{_badge("missing")}'
                    '<div class="cell-sub">not evaluated</div></td>'
                )
                continue
            metric_lines = []
            if cell["scored"]:
                ret_line = f"ret {_fmt_num(cell['return'], 2)}"
                if cell["return_delta"] is not None and not rev["is_baseline"]:
                    ret_line += f" ({_fmt_signed(cell['return_delta'], 2)})"
                metric_lines.append(ret_line)
            else:
                metric_lines.append("ret unscored")
            dur_line = f"dur {_fmt_num(cell['duration'], 2)}s"
            if cell["duration_delta"] is not None and not rev["is_baseline"]:
                dur_line += f" ({_fmt_signed(cell['duration_delta'], 2)}s)"
            metric_lines.append(dur_line)
            if cell["signal_gap"] is not None and not rev["is_baseline"]:
                metric_lines.append(f"gap {_fmt_num(cell['signal_gap'], 3)}")
            link_html = ""
            if cell.get("breaches") and cell.get("replay_path"):
                link_html = (
                    f'<a class="cell-link" href="{escape(cell["replay_path"], quote=True)}">'
                    "replay →</a>"
                )
            cells.append(
                f'<td class="cell {escape(cell["status"])}">'
                f'{_badge(cell["status"], is_first=cell["is_first_breach"])}'
                f'<div class="cell-metrics">{"<br>".join(escape(x) for x in metric_lines)}</div>'
                f"{link_html}</td>"
            )
        matrix_rows.append(f"<tr>{''.join(cells)}</tr>")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>PolicyDiff · Regression Timeline</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #0f141b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #79c0ff;
    --ok: #7ee787;
    --ok-bg: rgba(46, 160, 67, 0.16);
    --warn: #f2cc60;
    --warn-bg: rgba(210, 153, 34, 0.16);
    --err: #ff7b72;
    --err-bg: rgba(248, 81, 73, 0.18);
    --unsc: #c2b3ff;
    --unsc-bg: rgba(139, 114, 248, 0.18);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 32px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 14px; font-size: 16px; font-weight: 600; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .pill {{
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--accent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .pill.muted {{ color: var(--muted); }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .kpi-value {{ font-size: 22px; font-weight: 700; }}
  .kpi-value.err {{ color: var(--err); }}
  .kpi-value.warn {{ color: var(--warn); }}
  .kpi-value.ok {{ color: var(--ok); }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }}
  .warn-panel {{
    border-color: rgba(210, 153, 34, 0.55);
    background: rgba(210, 153, 34, 0.06);
  }}
  .tl-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }}
  .tl-head h2 {{ margin: 0; }}
  .cov-spark {{ display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }}
  .timeline {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px;
  }}
  .tl-card {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .tl-card.status-breach {{ border-color: rgba(248, 81, 73, 0.6); }}
  .tl-card.status-missing {{ border-color: rgba(210, 153, 34, 0.6); }}
  .tl-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .tl-rev {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; font-size: 14px; }}
  .tl-meta {{ font-size: 11.5px; color: var(--muted); }}
  .tl-label {{ font-size: 12.5px; color: var(--text); }}
  .tl-cov {{ font-size: 12.5px; color: var(--text); }}
  .tl-warn {{ font-size: 12px; color: var(--warn); font-weight: 600; }}
  .tl-added {{ font-size: 12px; color: var(--accent); }}
  .tl-actions {{ margin-top: auto; padding-top: 6px; }}
  .badge {{
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
    border: 1px solid transparent;
  }}
  .badge.baseline {{ color: var(--accent); background: rgba(121, 192, 255, 0.14); border-color: rgba(121, 192, 255, 0.35); }}
  .badge.ok {{ color: var(--ok); background: var(--ok-bg); border-color: rgba(46, 160, 67, 0.45); }}
  .badge.breach {{ color: var(--err); background: var(--err-bg); border-color: rgba(248, 81, 73, 0.48); }}
  .badge.breach.first {{ background: rgba(248, 81, 73, 0.28); border-color: var(--err); }}
  .badge.missing {{ color: var(--warn); background: var(--warn-bg); border-color: rgba(210, 153, 34, 0.45); }}
  .badge.added {{ color: var(--accent); background: rgba(121, 192, 255, 0.14); border-color: rgba(121, 192, 255, 0.35); }}
  .badge.unscored {{ color: var(--unsc); background: var(--unsc-bg); border-color: rgba(139, 114, 248, 0.45); }}
  .breach-list {{ display: flex; flex-direction: column; gap: 12px; }}
  .breach-card {{
    background: var(--surface-2);
    border: 1px solid rgba(248, 81, 73, 0.55);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .breach-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .breach-ep {{ font-weight: 700; font-size: 14px; }}
  .breach-arrow {{ color: var(--muted); font-size: 13px; margin: 0 6px; }}
  .breach-rev {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--err);
    font-weight: 700;
  }}
  .breach-ts {{ font-size: 12px; color: var(--muted); }}
  .breach-reasons {{ margin: 0 0 10px; padding-left: 18px; color: var(--text); font-size: 13px; }}
  .breach-foot {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }}
  .replay-btn {{
    display: inline-block;
    padding: 6px 12px;
    border-radius: 7px;
    background: #1f6feb;
    color: #ffffff;
    text-decoration: none;
    font-size: 12.5px;
    font-weight: 600;
  }}
  .replay-btn:hover {{ background: #388bfd; }}
  .replay-link {{
    color: var(--accent);
    text-decoration: none;
    font-size: 12px;
    font-weight: 600;
  }}
  .replay-link:hover {{ text-decoration: underline; }}
  .cmd-inline, .cmd-subtle, .cmd-block {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: var(--muted);
    word-break: break-all;
  }}
  .missing-list {{ margin: 0; padding-left: 18px; font-size: 13px; color: var(--text); }}
  .missing-list li {{ margin-bottom: 4px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{
    border-bottom: 1px solid var(--border);
    padding: 10px 12px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ color: var(--text); font-weight: 600; background: var(--surface-2); }}
  .th-sub {{ font-weight: 400; font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .ep-name {{ font-weight: 600; white-space: nowrap; }}
  .ep-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .spark-col {{ width: 136px; }}
  .spark-empty {{ color: var(--muted); }}
  .cell-metrics {{
    margin-top: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #c9d1d9;
    line-height: 1.45;
    white-space: nowrap;
  }}
  .cell-sub {{ margin-top: 5px; font-size: 11px; color: var(--warn); }}
  .cell-link {{
    display: inline-block;
    margin-top: 5px;
    font-size: 11px;
    font-weight: 600;
    color: var(--accent);
    text-decoration: none;
  }}
  .cell-link:hover {{ text-decoration: underline; }}
  .cell.missing {{ background: rgba(210, 153, 34, 0.06); }}
  .cell.breach {{ background: rgba(248, 81, 73, 0.07); }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>PolicyDiff · Regression Timeline</h1>
      <div class="subtitle">Baseline: <strong>{escape(report["baseline_revision"])}</strong> · Tracking matched tasks and seeds across {s["revision_count"]} revisions</div>
    </div>
    <div class="pills">{''.join(threshold_pills)}</div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Revisions</div><div class="kpi-value">{s["revision_count"]}</div></div>
    <div class="kpi"><div class="kpi-label">Baseline Episodes</div><div class="kpi-value">{s["episode_count"]}</div></div>
    <div class="kpi"><div class="kpi-label">First Breaches</div><div class="kpi-value {'err' if s['breached_episodes'] else 'ok'}">{s["breached_episodes"]}</div></div>
    <div class="kpi"><div class="kpi-label">Missing Coverage</div><div class="kpi-value {'warn' if s['missing_coverage_events'] else 'ok'}">{s["missing_coverage_events"]}</div></div>
    <div class="kpi"><div class="kpi-label">Added Episodes</div><div class="kpi-value">{len(s["added_episode_keys"])}</div></div>
  </section>

  <section class="panel">
    <div class="tl-head">
      <h2>Revision Timeline</h2>
      <div class="cov-spark">Coverage {coverage_spark}</div>
    </div>
    <div class="timeline">{''.join(timeline_cards)}</div>
  </section>

  {breach_section}
  {missing_section}

  <section class="panel">
    <h2>Coverage Matrix (task · seed × revision)</h2>
    <div class="table-wrap">
      <table>
        <thead><tr>{''.join(header_cells)}</tr></thead>
        <tbody>{''.join(matrix_rows)}</tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""


def register(cmd):
    """Register the `policydiff track` subcommand group."""
    track = cmd.add_parser(
        "track", help="Track behavioral regressions across commits and checkpoints"
    )
    sub = track.add_subparsers(dest="track_command", required=True)

    add = sub.add_parser("add", help="Record an evaluation against a revision ID")
    add.add_argument("path", type=Path, help="Single-run or paired recording (.json or .json.gz)")
    add.add_argument("--store", required=True, type=Path, help="JSON revision history store path")
    add.add_argument("--revision", required=True, help="Commit SHA, checkpoint ID, or run ID")
    add.add_argument("--label", help="Optional human-readable revision label")
    add.add_argument(
        "--kind",
        choices=VALID_KINDS,
        default="run",
        help="Revision kind (commit, checkpoint, or run)",
    )
    add.add_argument("--timestamp", help="Optional ISO 8601 timestamp (default: now UTC)")
    add.add_argument(
        "--meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Optional metadata entry (repeatable)",
    )

    rep = sub.add_parser(
        "report", help="Compare tracked revisions, coverage, and first threshold breaches"
    )
    rep.add_argument("--store", required=True, type=Path, help="JSON revision history store path")
    rep.add_argument("--baseline", help="Baseline revision ID (default: earliest revision)")
    rep.add_argument(
        "--return-drop",
        type=float,
        help="Flag breach when episode return drops more than this amount vs baseline",
    )
    rep.add_argument(
        "--duration-drop",
        type=float,
        help="Flag breach when episode duration drops more than this many seconds vs baseline",
    )
    rep.add_argument(
        "--signal-gap",
        type=float,
        help="Flag breach when max absolute signal divergence exceeds this threshold",
    )
    rep.add_argument(
        "--signals",
        nargs="+",
        metavar="SIGNAL",
        help="Optional signal names to include in divergence checks",
    )
    rep.add_argument("--json", action="store_true", help="Emit JSON report")
    rep.add_argument("--html", type=Path, help="Write standalone HTML timeline report")
    rep.add_argument(
        "--replay-dir",
        type=Path,
        help="Directory for generated Compare HTML replay files",
    )
    rep.add_argument(
        "--fail-on-breach",
        action="store_true",
        help="Exit 1 if any threshold breach is observed, 2 if a threshold had nothing to judge",
    )
    rep.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Exit 1 if any revision has missing episode coverage",
    )


def run(args) -> int:
    """Execute `policydiff track add` or `policydiff track report`."""
    from .cli import pairs

    tracker = RevisionTracker(args.store)
    if args.track_command == "add":
        meta = pairs(args.meta, "=", "--meta") if args.meta else None
        entry = tracker.add(
            args.path,
            args.revision,
            label=args.label,
            kind=args.kind,
            timestamp=args.timestamp,
            metadata=meta,
        )
        print(
            f"Recorded {entry['revision']} ({entry['kind']}) "
            f"[{entry['metadata']['episode_count']} episode(s)] in {args.store}"
        )
        return 0

    if args.html and args.html.suffix.lower() != ".html":
        raise ValueError("Use an .html output path for --html")

    result = tracker.report(
        baseline=args.baseline,
        return_drop=args.return_drop,
        duration_drop=args.duration_drop,
        signal_gap=args.signal_gap,
        signals=args.signals,
    )

    replay_dir = args.replay_dir
    if args.html and replay_dir is None:
        replay_dir = args.html.parent / f"{args.html.stem}_replays"
    if replay_dir is not None:
        generate_replays(result, replay_dir, html_path=args.html)

    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_revision_html(result), encoding="utf8")

    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(format_revision_report(result))
        if args.html:
            print(f"\nWrote HTML timeline report: {args.html}")

    s = result["summary"]
    failed = (args.fail_on_breach and s["has_breach"]) or (
        args.fail_on_missing and s["has_missing_coverage"]
    )
    if failed:
        return 1
    problems = _unjudged(result) if args.fail_on_breach else []
    for problem in problems:
        print(f"error: nothing was checked: {problem}", file=sys.stderr)
    return 2 if problems else 0

