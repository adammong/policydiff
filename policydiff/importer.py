"""Import recordings from any registered adapter into validated PolicyDiff JSON."""

from __future__ import annotations

import base64
import copy
import math
from pathlib import Path
from statistics import median
import sys
from typing import Any, TextIO

from .adapters import (
    EpisodeRef,
    FieldMapping,
    _apply_mapping_to_run,
    _expand_parquet_fields,
    _infer_tabular_schema,
    _lerobot_feature_names,
    _lerobot_layout,
    _read_native_payload,
    _read_tabular_headers_and_rows,
    _collect_dataset_rows,
    _read_shard_rows,
    _require_extra,
    _extract_joint_state_group,
    detect_adapter,
    get_adapter,
    load_mapping,
)
from .artifacts import Issue, check, check_pair, validate
from .recorder import FORMAT_VERSION, Run, _validate_dt, _write_json
from .tabular import resample_samples


def _is_close_dt(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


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
    has_reward = reward_col is not None
    for rec in ordered:
        s_dict = dict(zip(state_cols, rec[1]))
        a_dict = dict(zip(action_cols, rec[2]))
        if field_mapping is not None and (field_mapping.renames or field_mapping.units):
            s_dict, a_dict = field_mapping.apply(s_dict, a_dict)
        run.log(s_dict, a_dict, reward=rec[3] if has_reward else 0.0)
    return run, times


def _extract_raw_mcap(
    path: Path, ref: EpisodeRef, field_mapping: FieldMapping | None
) -> tuple[Run, list[float]]:
    mcap_decoder = _require_extra("mcap_ros2.decoder", "logs", "the 'ros2_mcap' adapter")
    mcap_reader = _require_extra("mcap.reader", "logs", "the 'ros2_mcap' adapter")
    topic = ref.meta.get("topic")
    if topic is None:
        topic = ref.id if isinstance(ref.id, str) and ref.id.startswith("/") else "/joint_states"
    run = Run(ref.name or str(ref.id), ref.source or "Hardware")
    times_ns: list[int] = []
    state_fields = field_mapping.state if field_mapping is not None else None
    action_fields = field_mapping.action if field_mapping is not None else None
    with path.open("rb") as fh:
        reader = mcap_reader.make_reader(fh, decoder_factories=[mcap_decoder.DecoderFactory()])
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
        indexed_rows = _collect_dataset_rows(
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
    has_reward = any("next.reward" in r and r["next.reward"] is not None for r in rows)
    run = Run(ref.name or f"episode_{ep_id}", ref.source or "Hardware")
    for row in rows:
        state = (
            {k: float(v) for k, v in zip(state_names, row["observation.state"], strict=True)}
            if use_default_state and state_names is not None
            else _expand_parquet_fields(row, field_mapping.state)  # type: ignore[arg-type]
        )
        action = (
            {k: float(v) for k, v in zip(action_names, row["action"], strict=True)}
            if use_default_action and action_names is not None
            else _expand_parquet_fields(row, field_mapping.action)  # type: ignore[arg-type]
        )
        if field_mapping is not None:
            state, action = field_mapping.apply(state, action)
        reward = float(row["next.reward"]) if has_reward and row.get("next.reward") is not None else 0.0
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
    outcome: str = "Recorded",
    timestamps: list[float] | None = None,
) -> dict[str, Any]:
    run_dict = run.data(outcome)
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
    updated["score"] = sum(new_rewards or [])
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
            combined = {**raw_state, **raw_action}
            if field_mapping.state is not None:
                missing = [k for k in field_mapping.state if k not in combined]
                if missing:
                    raise ValueError(f"Unknown native state field(s): {', '.join(missing)}")
                state = {k: combined[k] for k in field_mapping.state}
            else:
                state = raw_state
            if field_mapping.action is not None:
                missing = [k for k in field_mapping.action if k not in combined]
                if missing:
                    raise ValueError(f"Unknown native action field(s): {', '.join(missing)}")
                action = {k: combined[k] for k in field_mapping.action}
            else:
                action = raw_action
            state, action = field_mapping.apply(state, action)
            run.log(state, action, reward=reward, jpeg=jpeg)
        rebuilt = run.data(run_data["outcome"])
        for key in ("timestamps", "motion", "skeleton"):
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
    path: Path,
    adapter,
    *,
    mapping: FieldMapping | None,
    episode_arg: str | int | None,
    run_name: str | None,
    source: str | None,
    task_override: str | None,
    stream: TextIO,
) -> tuple[dict[str, Any], bool]:
    refs = adapter.episodes(path) if adapter.name != "native" else None
    if adapter.name == "native":
        raw_eps = _read_native_payload(path)
        if episode_arg is not None:
            raw_str = str(episode_arg).strip()
            if ":" in raw_str:
                ep_idx_s, run_idx_s = raw_str.split(":", 1)
                ep_idx = int(ep_idx_s)
                run_idx = int(run_idx_s)
            else:
                ep_idx = int(raw_str)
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

    assert refs is not None
    chosen_ref, _ = _select_episode_ref(refs, episode_arg, path)
    if len(refs) > 1 and episode_arg is None:
        avail = ", ".join(_episode_label(r) for r in refs[:8])
        more = f", ..." if len(refs) > 8 else ""
        print(
            f"  selected episode {_episode_label(chosen_ref)!r} "
            f"(available: {avail}{more}; use --episode N to choose another)",
            file=stream,
        )
    chosen_ref = copy.deepcopy(chosen_ref)
    if run_name is not None:
        chosen_ref.name = run_name
    elif chosen_ref.name is None:
        chosen_ref.name = path.stem or str(chosen_ref.id)
    if source is not None:
        chosen_ref.source = source
    elif chosen_ref.source is None:
        chosen_ref.source = "Hardware"
    ep_task = task_override if task_override is not None else chosen_ref.task
    try:
        loaded_run, loaded_dt = adapter.load(path, chosen_ref, mapping=mapping)
        return (
            _episode_from_run(loaded_run, loaded_dt, seed=chosen_ref.seed, task=ep_task),
            False,
        )
    except ValueError as exc:
        if "irregular timestamps" not in str(exc).lower():
            raise
        raw_run, raw_times = _extract_raw_irregular(adapter, path, chosen_ref, mapping)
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
        target = dt_override if dt_override is not None else float(dt_issues[0].fix["dt"])  # type: ignore[index]
        if not _is_close_dt(float(cur_a["dt"]), target):
            old_a = float(cur_a["dt"])
            cur_a = _resample_episode_dict(cur_a, target)
            applied.append(f"resampled A from dt={old_a:g}s to dt={target:g}s")
        if not _is_close_dt(float(cur_b["dt"]), target):
            old_b = float(cur_b["dt"])
            cur_b = _resample_episode_dict(cur_b, target)
            applied.append(f"resampled B from dt={old_b:g}s to dt={target:g}s")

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
    mapping: FieldMapping | dict[str, Any] | str | Path | None = None,
    episode: str | int | None = None,
    dt: float | None = None,
    yes: bool = False,
    task: str | None = None,
    names: list[str] | None = None,
    source: str | None = None,
    stream: TextIO | None = None,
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

    field_mapping = load_mapping(mapping)
    paths = [Path(p) for p in inputs]
    out_path = Path(output)

    resolved: list[tuple[Any, bool]] = []
    for idx, p in enumerate(paths):
        label = "A" if idx == 0 else "B"
        adp, auto = _resolve_adapter(p, adapter)
        mode = "Detected" if auto else "Using adapter for"
        print(f"{mode} {label}: {adp.name} ({p})", file=out)
        resolved.append((adp, auto))

    # --- Single input path (paired native file OR single-run recording) ---
    if len(paths) == 1:
        p = paths[0]
        adp, _ = resolved[0]
        if adp.name == "native":
            raw_eps = _read_native_payload(p)
            if episode is not None:
                raw_str = str(episode).strip()
                ep_idx = int(raw_str.split(":", 1)[0])
                if not 0 <= ep_idx < len(raw_eps):
                    raise ValueError(
                        f"Episode index {ep_idx} out of range for {p} (0..{len(raw_eps) - 1})"
                    )
                episodes = [copy.deepcopy(raw_eps[ep_idx])]
            else:
                episodes = [copy.deepcopy(e) for e in raw_eps]
            episodes = [_apply_mapping_to_native_episode(e, field_mapping) for e in episodes]
            if task is not None:
                for e in episodes:
                    e["task"] = task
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
                task_override=task,
                stream=out,
            )
            episodes = [ep]

        applied_fixes: list[str] = []
        if dt is not None:
            new_eps = []
            for idx, ep in enumerate(episodes):
                if not _is_close_dt(float(ep["dt"]), dt) or _has_irregular_issue(ep):
                    ep = _resample_episode_dict(ep, dt)
                    applied_fixes.append(f"resampled episode {idx} to dt={dt:g}s")
                new_eps.append(ep)
            episodes = new_eps

        issues = check(episodes)
        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]

        if errors and yes:
            episodes, auto_applied = _apply_safe_fixes_single(episodes, dt_override=dt)
            applied_fixes.extend(auto_applied)
            issues = check(episodes)
            errors = [i for i in issues if i.severity == "error"]
            warnings = [i for i in issues if i.severity == "warning"]

        for w in warnings:
            print(format_issue(w), file=err)

        if errors:
            for issue in errors:
                print(format_issue(issue), file=err)
            if not yes and any(i.fix and i.fix.get("op") in ("resample", "reorder") for i in errors):
                print("Re-run with --yes to apply safe automatic fixes.", file=err)
            return 2

        for msg in applied_fixes:
            print(f"Applied fix: {msg}", file=out)

        payload = [
            e if "format" in e else {"format": FORMAT_VERSION, **e} for e in episodes
        ]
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

    ep_a, native_a = _load_one_side(
        paths[0],
        adp_a,
        mapping=field_mapping,
        episode_arg=episode,
        run_name=name_a,
        source=source,
        task_override=task,
        stream=out,
    )
    ep_b, native_b = _load_one_side(
        paths[1],
        adp_b,
        mapping=field_mapping,
        episode_arg=episode,
        run_name=name_b,
        source=source,
        task_override=task,
        stream=out,
    )

    if names is None:
        ra = ep_a["runs"][0]
        rb = ep_b["runs"][0]
        if ra["name"] == rb["name"]:
            ra["name"] = f"A ({ra['name']})"
            rb["name"] = f"B ({rb['name']})"

    # For non-native inputs where task defaults to the filename stem, unify
    # task name cleanly unless the user supplied --task or both inputs are native.
    if task is None and not (native_a and native_b):
        shared_task = ep_a.get("task") if ep_a.get("task") == ep_b.get("task") else "Robot"
        ep_a["task"] = shared_task
        ep_b["task"] = shared_task

    applied_fixes = []
    if dt is not None:
        if not _is_close_dt(float(ep_a["dt"]), dt) or _has_irregular_issue(ep_a):
            old_a = float(ep_a["dt"])
            ep_a = _resample_episode_dict(ep_a, dt)
            applied_fixes.append(f"resampled A from dt={old_a:g}s to dt={dt:g}s")
        if not _is_close_dt(float(ep_b["dt"]), dt) or _has_irregular_issue(ep_b):
            old_b = float(ep_b["dt"])
            ep_b = _resample_episode_dict(ep_b, dt)
            applied_fixes.append(f"resampled B from dt={old_b:g}s to dt={dt:g}s")

    issues = check_pair(ep_a, ep_b)
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]

    if errors and yes:
        ep_a, ep_b, auto_applied = _apply_safe_fixes_pair(ep_a, ep_b, issues, dt_override=dt)
        applied_fixes.extend(auto_applied)
        issues = check_pair(ep_a, ep_b)
        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]

    for w in warnings:
        print(format_issue(w), file=err)

    if errors:
        for issue in errors:
            print(format_issue(issue), file=err)
        if not yes and any(i.fix and i.fix.get("op") in ("resample", "reorder") for i in errors):
            print("Re-run with --yes to apply safe automatic fixes.", file=err)
        return 2

    for msg in applied_fixes:
        print(f"Applied fix: {msg}", file=out)

    combined = _combine_pair(ep_a, ep_b)
    validate(combined)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, [combined])
    ra, rb = combined["runs"]
    print(
        f"Wrote {out_path} ({combined['task']} seed {combined['seed']}: "
        f"{ra['name']} [{len(ra['frames'])} steps] vs {rb['name']} [{len(rb['frames'])} steps], "
        f"dt={combined['dt']:g}s).",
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
        help="Episode index or ID to import (default: all for paired native, first otherwise)",
    )
    imp.add_argument(
        "--dt",
        type=float,
        help="Target sampling interval in seconds (resamples onto uniform grid)",
    )
    imp.add_argument(
        "--yes",
        action="store_true",
        help="Apply safe automatic fixes (resampling, signal reordering)",
    )
    imp.add_argument("--task", help="Task name stored in the output recording")
    imp.add_argument(
        "--names",
        nargs="+",
        metavar="NAME",
        help="Run name(s) (one for single input, two for paired inputs)",
    )
    imp.add_argument("--source", help="Run source label override (e.g. Hardware, Simulation)")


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
    )
