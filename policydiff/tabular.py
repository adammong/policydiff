"""Generic CSV and Parquet log adapter with column mapping and resampling."""

from collections.abc import Iterable, Mapping, Sequence
import csv
import fnmatch
import math
from pathlib import Path
from statistics import median
import warnings

from .recorder import FORMAT_VERSION, Run, episode as build_episode, save_episodes

_RESAMPLE_METHODS = {"linear", "zoh"}
TIME_UNIT_SCALES = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}
_TIME_UNIT_DIVISORS = {
    "s": 1.0,
    "ms": 1_000.0,
    "us": 1_000_000.0,
    "ns": 1_000_000_000.0,
}
NAN_POLICIES = ("error", "drop", "ffill")
DEFAULT_DT_TOL = 1e-5
DEFAULT_DT_ABS_TOL = 1e-9
_NON_FINITE = object()

_CLOCK_MODES = ("relative", "shared")


def _origins_differ(origin_a, origin_b):
    scale = max(1.0, abs(origin_a), abs(origin_b))
    return abs(origin_b - origin_a) > max(1e-9, 4.0 * math.ulp(scale))


def _format_offset(offset):
    if offset == 0:
        return "0"
    return f"{offset:+.7g}"


def format_clock_alignment(alignment):
    """Format a clock_alignment dict into a concise human-readable line."""
    mode = alignment["mode"]
    origin_a = alignment["origin_a"]
    origin_b = alignment["origin_b"]
    offset = alignment["offset_seconds"]
    line = (
        f"clock {mode}: start {origin_a:.7g} s vs {origin_b:.7g} s"
        f" (offset {_format_offset(offset)} s)"
    )
    if "overlap_start" in alignment and "overlap_end" in alignment:
        line += (
            f"  overlap [{alignment['overlap_start']:.7g}, {alignment['overlap_end']:.7g}] s"
        )
    elif offset != 0:
        line += "  [relative alignment; start times differ]"
    return line


def _resolve_time_unit(time_unit):
    if time_unit is None:
        return "s"
    if not isinstance(time_unit, str) or time_unit not in TIME_UNIT_SCALES:
        valid = ", ".join(TIME_UNIT_SCALES)
        raise ValueError(f"Unsupported time_unit {time_unit!r}; choose one of: {valid}")
    return time_unit


def _resolve_nan_policy(nan_policy=None, drop_nan=False, ffill_nan=False):
    if nan_policy is not None:
        if not isinstance(nan_policy, str) or nan_policy not in NAN_POLICIES:
            valid = ", ".join(NAN_POLICIES)
            raise ValueError(f"Unsupported nan_policy {nan_policy!r}; choose one of: {valid}")
    if drop_nan and ffill_nan:
        raise ValueError("Cannot combine --drop-nan and --ffill-nan")
    if drop_nan:
        if nan_policy is not None and nan_policy != "drop":
            raise ValueError(
                f"Conflicting NaN handling options: nan_policy={nan_policy!r} with drop_nan=True"
            )
        return "drop"
    if ffill_nan:
        if nan_policy is not None and nan_policy != "ffill":
            raise ValueError(
                f"Conflicting NaN handling options: nan_policy={nan_policy!r} with ffill_nan=True"
            )
        return "ffill"
    return "error" if nan_policy is None else nan_policy


def _validate_fps(fps):
    if fps is None:
        return None
    if (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(f"fps must be a positive finite number, got {fps!r}")
    return float(fps)


def _validate_dt_tol(dt_tol):
    if dt_tol is None:
        return None
    if (
        isinstance(dt_tol, bool)
        or not isinstance(dt_tol, (int, float))
        or not math.isfinite(dt_tol)
        or dt_tol < 0
    ):
        raise ValueError(f"dt_tol must be a non-negative finite number, got {dt_tol!r}")
    return float(dt_tol)


def _dt_close(dt_a, dt_b, dt_tol=None):
    if dt_tol is None:
        return math.isclose(dt_a, dt_b, rel_tol=DEFAULT_DT_TOL, abs_tol=DEFAULT_DT_ABS_TOL)
    tol = _validate_dt_tol(dt_tol)
    if tol == 0.0:
        return float(dt_a) == float(dt_b)
    return math.isclose(dt_a, dt_b, rel_tol=tol, abs_tol=min(DEFAULT_DT_ABS_TOL, tol))


def _snap_dt_to_fps(dt, fps, *, dt_tol=None):
    fps_val = _validate_fps(fps)
    if fps_val is None:
        return float(dt)
    nominal = 1.0 / fps_val
    return nominal if _dt_close(dt, nominal, dt_tol=dt_tol) else float(dt)


def _make_resampling_meta(
    *,
    method,
    action_method,
    target_dt,
    source_samples,
    output_samples,
    source_irregular,
):
    return {
        "method": str(method),
        "action_method": str(action_method),
        "target_dt": float(target_dt),
        "source_samples": int(source_samples),
        "output_samples": int(output_samples),
        "source_irregular": bool(source_irregular),
    }


def _emit_warning(entry, warnings_out=None):
    if warnings_out is not None:
        warnings_out.append(entry)
    warnings.warn(entry["message"], stacklevel=3)


def _scale_timestamps(raw_times, time_unit):
    unit = _resolve_time_unit(time_unit)
    if not raw_times:
        return []
    if unit == "s":
        return [float(t) for t in raw_times]
    t0 = raw_times[0]
    divisor = _TIME_UNIT_DIVISORS[unit]
    return [float((t - t0) / divisor) for t in raw_times]


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_float(value, *, column, row, allow_nonfinite=False, preserve_int=False):
    if value is None:
        if allow_nonfinite:
            return _NON_FINITE
        raise ValueError(f"Invalid numeric value in column {column!r} at row {row}: {value!r}")
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value in column {column!r} at row {row}: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if allow_nonfinite:
                return _NON_FINITE
            raise ValueError(f"Missing numeric value in column {column!r} at row {row}")
        if preserve_int:
            try:
                return int(text)
            except ValueError:
                pass
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric value in column {column!r} at row {row}: {value!r}"
            ) from exc
    elif isinstance(value, int):
        return value if preserve_int else float(value)
    elif isinstance(value, float):
        number = value
    else:
        raise ValueError(f"Invalid numeric value in column {column!r} at row {row}: {value!r}")
    if not math.isfinite(number):
        if allow_nonfinite:
            return _NON_FINITE
        raise ValueError(f"Non-finite value in column {column!r} at row {row}: {value!r}")
    return number


def _parse_seed(value, *, column, row):
    if value is None or isinstance(value, bool):
        raise ValueError(f"Expected integer seed in column {column!r} at row {row}, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise ValueError(f"Expected integer seed in column {column!r} at row {row}, got {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"Missing seed value in column {column!r} at row {row}")
        try:
            return int(text)
        except ValueError:
            try:
                num = float(text)
            except ValueError as exc:
                raise ValueError(
                    f"Expected integer seed in column {column!r} at row {row}, got {value!r}"
                ) from exc
            if math.isfinite(num) and num.is_integer():
                return int(num)
            raise ValueError(
                f"Expected integer seed in column {column!r} at row {row}, got {value!r}"
            )
    raise ValueError(f"Expected integer seed in column {column!r} at row {row}, got {value!r}")


def _check_dt_range(ep_dt):
    if not _is_finite_number(ep_dt) or not 0.00001 <= ep_dt <= 60:
        raise ValueError(
            f"Sampling interval dt={ep_dt} outside supported range [1e-5, 60] seconds"
        )
    return float(ep_dt)


def _parse_episode_id(value, *, column, row):
    if value is None:
        raise ValueError(f"Missing episode value in column {column!r} at row {row}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"Missing episode value in column {column!r} at row {row}")
        return text
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Invalid episode value in column {column!r} at row {row}: {value!r}")
        if value.is_integer():
            return str(int(value))
        return str(value)
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError(f"Missing episode value in column {column!r} at row {row}")
        return text
    text = str(value).strip()
    if not text:
        raise ValueError(f"Missing episode value in column {column!r} at row {row}")
    return text


def _split_patterns(spec, *, label):
    if isinstance(spec, str):
        raw = [spec]
    elif isinstance(spec, Iterable):
        raw = list(spec)
    else:
        raise TypeError(f"{label} specification must be a string or sequence of strings")
    if not raw:
        raise ValueError(f"Specify at least one {label} column")
    patterns = []
    for entry in raw:
        if not isinstance(entry, str):
            raise TypeError(f"{label} column pattern must be a string, got {entry!r}")
        parts = entry.split(",")
        for part in parts:
            token = part.strip()
            if not token:
                raise ValueError(f"Empty {label} column specification in {entry!r}")
            patterns.append(token)
    return patterns


def resolve_columns(headers, spec, *, label="column"):
    """Resolve comma-separated column names and fnmatch globs in deterministic order."""
    header_list = list(headers)
    if not header_list:
        raise ValueError("Input has no columns")
    patterns = _split_patterns(spec, label=label)
    selected = []
    seen = set()
    for pattern in patterns:
        matches = [col for col in header_list if fnmatch.fnmatchcase(col, pattern)]
        if not matches:
            available = ", ".join(header_list)
            kind = "Column pattern" if any(c in pattern for c in "*?[") else "Column"
            raise ValueError(
                f"{kind} {pattern!r} matched no {label} columns (available: {available})"
            )
        for col in matches:
            if col not in seen:
                seen.add(col)
                selected.append(col)
    return selected


def _require_column(headers, name, *, label):
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Expected a non-empty {label} column name")
    if name not in headers:
        available = ", ".join(headers)
        raise ValueError(f"{label.capitalize()} column {name!r} not found (available: {available})")
    return name


def _normalize_vectors(samples, *, label, expected_len):
    rows = list(samples)
    if len(rows) != expected_len:
        raise ValueError(f"Expected {expected_len} {label} samples, got {len(rows)}")
    if not rows:
        raise ValueError(f"Expected at least two {label} samples")
    first = rows[0]
    if isinstance(first, Mapping):
        keys = list(first.keys())
        if not keys:
            raise ValueError(f"{label.capitalize()} samples cannot be empty")
        matrix = []
        for idx, item in enumerate(rows):
            if not isinstance(item, Mapping) or list(item.keys()) != keys:
                raise ValueError(f"{label.capitalize()} keys changed at sample {idx}")
            vec = []
            for key in keys:
                val = item[key]
                if not _is_finite_number(val):
                    raise ValueError(f"Non-finite {label} value for {key!r} at sample {idx}")
                vec.append(float(val))
            matrix.append(vec)
        return matrix, keys
    if isinstance(first, (str, bytes)) or not isinstance(first, Sequence):
        raise TypeError(f"{label.capitalize()} samples must be sequences or mappings")
    width = len(first)
    if width == 0:
        raise ValueError(f"{label.capitalize()} samples cannot be empty")
    matrix = []
    for idx, item in enumerate(rows):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != width:
            raise ValueError(f"{label.capitalize()} sample {idx} expected width {width}")
        vec = []
        for val in item:
            if not _is_finite_number(val):
                raise ValueError(f"Non-finite {label} value at sample {idx}")
            vec.append(float(val))
        matrix.append(vec)
    return matrix, None


def resample_samples(
    times,
    states,
    actions,
    *,
    dt,
    rewards=None,
    method="linear",
    action_method="zoh",
):
    """Resample irregular samples onto a uniform grid with spacing ``dt``.

    Continuous state signals use ``method`` (default ``"linear"``), while action
    commands use ``action_method`` (default ``"zoh"``). Rewards are earned once, not
    sampled, so each one moves to its nearest grid frame and their sum is unchanged.

    Returns ``(grid_times, resampled_states, resampled_actions, resampled_rewards)``.
    ``resampled_rewards`` is ``None`` when ``rewards`` is ``None``.
    """
    if method not in _RESAMPLE_METHODS:
        raise ValueError(f"Unsupported interpolation method {method!r}; choose 'linear' or 'zoh'")
    if action_method not in _RESAMPLE_METHODS:
        raise ValueError(
            f"Unsupported action interpolation method {action_method!r}; choose 'linear' or 'zoh'"
        )
    if not _is_finite_number(dt) or dt <= 0:
        raise ValueError(f"Resampling dt must be positive and finite, got {dt!r}")
    dt = float(dt)

    time_list = []
    for idx, val in enumerate(times):
        if not _is_finite_number(val):
            raise ValueError(f"Non-finite timestamp at sample {idx}: {val!r}")
        time_list.append(float(val))
    n = len(time_list)
    if n < 2:
        raise ValueError("Need at least two samples to resample")
    for idx in range(n - 1):
        if time_list[idx + 1] <= time_list[idx]:
            raise ValueError("Timestamps must be strictly increasing")

    state_rows, state_keys = _normalize_vectors(states, label="state", expected_len=n)
    action_rows, action_keys = _normalize_vectors(actions, label="action", expected_len=n)

    reward_list = None
    if rewards is not None:
        raw_rewards = list(rewards)
        if len(raw_rewards) != n:
            raise ValueError(f"Expected {n} reward samples, got {len(raw_rewards)}")
        reward_list = []
        for idx, val in enumerate(raw_rewards):
            if not _is_finite_number(val):
                raise ValueError(f"Non-finite reward at sample {idx}: {val!r}")
            reward_list.append(float(val))

    t0 = time_list[0]
    t_end_full = time_list[-1]
    return _resample_grid(
        time_list,
        state_rows,
        action_rows,
        reward_list,
        state_keys=state_keys,
        action_keys=action_keys,
        dt=dt,
        method=method,
        action_method=action_method,
        t_start=t0,
        t_end=t_end_full,
    )


def _bin_rewards(rel_times, rewards, *, start_rel, end_rel, dt, steps, eps):
    """Add each reward inside the window to its nearest grid frame, preserving the sum."""
    out = [0.0] * (steps + 1)
    for t_rel, reward in zip(rel_times, rewards):
        if start_rel - eps <= t_rel <= end_rel + eps:
            index = math.floor((t_rel - start_rel) / dt + 0.5)
            out[min(max(index, 0), steps)] += reward
    return out


def _resample_grid(
    time_list,
    state_rows,
    action_rows,
    reward_list,
    *,
    state_keys=None,
    action_keys=None,
    dt,
    method="linear",
    action_method="zoh",
    t_start,
    t_end,
    steps=None,
):
    n = len(time_list)
    t0 = time_list[0]
    t_full_end = time_list[-1]
    rel_times = [t - t0 for t in time_list]
    full_span = rel_times[-1]
    span = t_end - t_start
    t_scale = max(abs(t0), abs(t_full_end), abs(t_start), abs(t_end), full_span)
    tol = 4.0 * math.ulp(t_scale) if t_scale > 0.0 else 0.0
    eps = min(0.25 * dt, max(1e-12 * dt, tol))
    if steps is None:
        step_eps = min(0.25, max(1e-9, tol / dt))
        steps = int(math.floor(span / dt + step_eps))
    if steps < 1:
        raise ValueError(
            "Resampling produced fewer than two samples; reduce dt or provide a longer recording"
        )

    start_rel = t_start - t0
    end_rel = t_end - t0
    grid_times = [t_start + i * dt for i in range(steps + 1)]

    out_states = []
    out_actions = []

    idx = 0
    state_dim = len(state_rows[0])
    action_dim = len(action_rows[0])

    for i in range(steps + 1):
        t_rel = start_rel + i * dt
        if t_rel < 0.0:
            t_rel = 0.0
        if t_rel > end_rel:
            t_rel = end_rel
        if t_rel > full_span:
            t_rel = full_span
        while idx + 1 < n and rel_times[idx + 1] <= t_rel + eps:
            idx += 1

        if idx >= n - 1:
            s_vec = list(state_rows[-1])
            a_vec = list(action_rows[-1])
        else:
            t_lo = rel_times[idx]
            t_hi = rel_times[idx + 1]
            denom = t_hi - t_lo
            if t_rel <= t_lo + eps or denom <= 0.0:
                alpha = 0.0
            else:
                alpha = (t_rel - t_lo) / denom
                if alpha >= 1.0:
                    alpha = 1.0

            if method == "linear":
                lo_s, hi_s = state_rows[idx], state_rows[idx + 1]
                s_vec = [lo_s[j] + alpha * (hi_s[j] - lo_s[j]) for j in range(state_dim)]
            else:
                s_vec = list(state_rows[idx])

            if action_method == "linear":
                lo_a, hi_a = action_rows[idx], action_rows[idx + 1]
                a_vec = [lo_a[j] + alpha * (hi_a[j] - lo_a[j]) for j in range(action_dim)]
            else:
                a_vec = list(action_rows[idx])

        out_states.append(dict(zip(state_keys, s_vec)) if state_keys is not None else s_vec)
        out_actions.append(dict(zip(action_keys, a_vec)) if action_keys is not None else a_vec)

    out_rewards = (
        None
        if reward_list is None
        else _bin_rewards(
            rel_times,
            reward_list,
            start_rel=start_rel,
            end_rel=end_rel,
            dt=dt,
            steps=steps,
            eps=eps,
        )
    )
    return grid_times, out_states, out_actions, out_rewards


def _detect_format(path, explicit):
    if explicit is not None:
        fmt = explicit.lower()
        if fmt not in ("csv", "parquet"):
            raise ValueError(f"Unsupported tabular format {explicit!r}; choose 'csv' or 'parquet'")
        return fmt
    suffix = Path(path).suffix.lower()
    if suffix in (".csv", ".tsv"):
        return "csv"
    if suffix in (".parquet", ".pq"):
        return "parquet"
    raise ValueError(
        f"Unsupported tabular file extension {suffix!r}; pass format='csv' or format='parquet'"
    )


def _read_csv_rows(
    path,
    *,
    delimiter,
    time,
    state,
    action,
    reward,
    episode,
    seed,
    allow_nonfinite=False,
    preserve_int_time=False,
):
    if delimiter is None:
        delimiter = "\t" if Path(path).suffix.lower() == ".tsv" else ","
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        headers = next(reader, None)
        if not headers:
            raise ValueError(f"Empty CSV file: {path}")
        if len(set(headers)) != len(headers):
            raise ValueError(f"Duplicate column names in CSV header: {headers}")

        time_col = _require_column(headers, time, label="time")
        state_cols = resolve_columns(headers, state, label="state")
        action_cols = resolve_columns(headers, action, label="action")
        reward_col = _require_column(headers, reward, label="reward") if reward is not None else None
        episode_col = _require_column(headers, episode, label="episode") if episode is not None else None
        seed_col = _require_column(headers, seed, label="seed") if seed is not None else None

        index = {col: i for i, col in enumerate(headers)}
        time_idx = index[time_col]
        state_idxs = [index[c] for c in state_cols]
        action_idxs = [index[c] for c in action_cols]
        reward_idx = index[reward_col] if reward_col is not None else None
        episode_idx = index[episode_col] if episode_col is not None else None
        seed_idx = index[seed_col] if seed_col is not None else None

        records = []
        width = len(headers)
        for row_num, raw in enumerate(reader, start=2):
            if not raw:
                continue
            if len(raw) != width:
                raise ValueError(
                    f"CSV row {row_num} has {len(raw)} column(s), expected {width}"
                )
            t_val = _parse_float(
                raw[time_idx],
                column=time_col,
                row=row_num,
                allow_nonfinite=allow_nonfinite,
                preserve_int=preserve_int_time,
            )
            s_vals = [
                _parse_float(
                    raw[i],
                    column=col,
                    row=row_num,
                    allow_nonfinite=allow_nonfinite,
                )
                for i, col in zip(state_idxs, state_cols)
            ]
            a_vals = [
                _parse_float(
                    raw[i],
                    column=col,
                    row=row_num,
                    allow_nonfinite=allow_nonfinite,
                )
                for i, col in zip(action_idxs, action_cols)
            ]
            r_val = (
                _parse_float(
                    raw[reward_idx],
                    column=reward_col,
                    row=row_num,
                    allow_nonfinite=allow_nonfinite,
                )
                if reward_idx is not None
                else 0.0
            )
            ep_val = (
                _parse_episode_id(raw[episode_idx], column=episode_col, row=row_num)
                if episode_idx is not None
                else None
            )
            seed_val = (
                _parse_seed(raw[seed_idx], column=seed_col, row=row_num)
                if seed_idx is not None
                else None
            )
            records.append((t_val, s_vals, a_vals, r_val, ep_val, seed_val))

    if not records:
        raise ValueError(f"No data rows found in CSV file: {path}")
    return state_cols, action_cols, records


def _read_parquet_rows(
    path,
    *,
    time,
    state,
    action,
    reward,
    episode,
    seed,
    allow_nonfinite=False,
    preserve_int_time=False,
):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Parquet support requires pyarrow. Install it with: pip install 'policydiff[logs]'"
        ) from exc

    schema = pq.read_schema(path)
    headers = list(schema.names)
    if not headers:
        raise ValueError(f"Empty Parquet schema: {path}")
    if len(set(headers)) != len(headers):
        raise ValueError(f"Duplicate column names in Parquet schema: {headers}")

    time_col = _require_column(headers, time, label="time")
    state_cols = resolve_columns(headers, state, label="state")
    action_cols = resolve_columns(headers, action, label="action")
    reward_col = _require_column(headers, reward, label="reward") if reward is not None else None
    episode_col = _require_column(headers, episode, label="episode") if episode is not None else None
    seed_col = _require_column(headers, seed, label="seed") if seed is not None else None

    needed = []
    for col in [time_col, *state_cols, *action_cols, reward_col, episode_col, seed_col]:
        if col is not None and col not in needed:
            needed.append(col)

    table = pq.read_table(path, columns=needed)
    if table.num_rows == 0:
        raise ValueError(f"No data rows found in Parquet file: {path}")

    cols = {col: table.column(col).to_pylist() for col in needed}
    records = []
    for row_idx in range(table.num_rows):
        row_num = row_idx + 1
        t_val = _parse_float(
            cols[time_col][row_idx],
            column=time_col,
            row=row_num,
            allow_nonfinite=allow_nonfinite,
            preserve_int=preserve_int_time,
        )
        s_vals = [
            _parse_float(
                cols[col][row_idx],
                column=col,
                row=row_num,
                allow_nonfinite=allow_nonfinite,
            )
            for col in state_cols
        ]
        a_vals = [
            _parse_float(
                cols[col][row_idx],
                column=col,
                row=row_num,
                allow_nonfinite=allow_nonfinite,
            )
            for col in action_cols
        ]
        r_val = (
            _parse_float(
                cols[reward_col][row_idx],
                column=reward_col,
                row=row_num,
                allow_nonfinite=allow_nonfinite,
            )
            if reward_col is not None
            else 0.0
        )
        ep_val = (
            _parse_episode_id(cols[episode_col][row_idx], column=episode_col, row=row_num)
            if episode_col is not None
            else None
        )
        seed_val = (
            _parse_seed(cols[seed_col][row_idx], column=seed_col, row=row_num)
            if seed_col is not None
            else None
        )
        records.append((t_val, s_vals, a_vals, r_val, ep_val, seed_val))

    return state_cols, action_cols, records


def _apply_nan_policy(
    records,
    *,
    state_cols,
    action_cols,
    has_reward,
    reward_col=None,
    time_col="time",
    nan_policy="error",
    source_label="input",
    episode_id=None,
    warnings_out=None,
):
    ep_suffix = f" (episode {episode_id!r})" if episode_id is not None else ""
    if nan_policy == "error":
        return sorted(records, key=lambda rec: rec[0])

    # Drop rows with non-finite timestamps first since timestamps cannot be safely ffilled.
    valid_time_rows = []
    dropped_time = 0
    for rec in records:
        if rec[0] is _NON_FINITE:
            dropped_time += 1
        else:
            valid_time_rows.append(rec)
    if dropped_time:
        entry = {
            "code": "nan_timestamp_dropped",
            "source": str(source_label),
            "policy": nan_policy,
            "count": dropped_time,
            "columns": [time_col],
            "message": (
                f"Dropped {dropped_time} row(s) with non-finite timestamp in column "
                f"{time_col!r} from {source_label}{ep_suffix}"
            ),
        }
        if episode_id is not None:
            entry["episode"] = episode_id
        _emit_warning(entry, warnings_out)

    ordered = sorted(valid_time_rows, key=lambda rec: rec[0])

    if nan_policy == "drop":
        kept = []
        dropped_rows = 0
        affected_cols = set()
        for t_val, s_vals, a_vals, r_val, ep_val, seed_val in ordered:
            bad = False
            for col, val in zip(state_cols, s_vals):
                if val is _NON_FINITE:
                    affected_cols.add(col)
                    bad = True
            for col, val in zip(action_cols, a_vals):
                if val is _NON_FINITE:
                    affected_cols.add(col)
                    bad = True
            if has_reward and r_val is _NON_FINITE:
                affected_cols.add(reward_col or "reward")
                bad = True
            if bad:
                dropped_rows += 1
            else:
                kept.append((t_val, s_vals, a_vals, r_val, ep_val, seed_val))
        if dropped_rows:
            cols_list = sorted(affected_cols)
            entry = {
                "code": "nan_dropped",
                "source": str(source_label),
                "policy": nan_policy,
                "count": dropped_rows,
                "columns": cols_list,
                "message": (
                    f"Dropped {dropped_rows} row(s) with non-finite value(s) in "
                    f"{', '.join(cols_list)} from {source_label}{ep_suffix}"
                ),
            }
            if episode_id is not None:
                entry["episode"] = episode_id
            _emit_warning(entry, warnings_out)
        return kept

    # nan_policy == "ffill"
    last_s = [None] * len(state_cols)
    last_a = [None] * len(action_cols)
    last_r = None
    filled_values = 0
    leading_dropped = 0
    filled_cols = set()
    leading_cols = set()
    kept = []

    for t_val, s_vals, a_vals, r_val, ep_val, seed_val in ordered:
        new_s = list(s_vals)
        new_a = list(a_vals)
        new_r = r_val
        missing_leading = False
        row_filled = []

        for i, (col, val) in enumerate(zip(state_cols, new_s)):
            if val is _NON_FINITE:
                if last_s[i] is None:
                    missing_leading = True
                    leading_cols.add(col)
                else:
                    new_s[i] = last_s[i]
                    row_filled.append(col)
        for i, (col, val) in enumerate(zip(action_cols, new_a)):
            if val is _NON_FINITE:
                if last_a[i] is None:
                    missing_leading = True
                    leading_cols.add(col)
                else:
                    new_a[i] = last_a[i]
                    row_filled.append(col)
        if has_reward and new_r is _NON_FINITE:
            if last_r is None:
                missing_leading = True
                leading_cols.add(reward_col or "reward")
            else:
                new_r = last_r
                row_filled.append(reward_col or "reward")

        if missing_leading:
            # Still seed last_* from finite entries on this leading row.
            for i, val in enumerate(s_vals):
                if val is not _NON_FINITE:
                    last_s[i] = val
            for i, val in enumerate(a_vals):
                if val is not _NON_FINITE:
                    last_a[i] = val
            if has_reward and r_val is not _NON_FINITE:
                last_r = r_val
            leading_dropped += 1
            continue

        filled_values += len(row_filled)
        filled_cols.update(row_filled)
        last_s = list(new_s)
        last_a = list(new_a)
        if has_reward:
            last_r = new_r
        kept.append((t_val, new_s, new_a, new_r, ep_val, seed_val))

    if leading_dropped:
        cols_list = sorted(leading_cols)
        entry = {
            "code": "leading_nan_dropped",
            "source": str(source_label),
            "policy": nan_policy,
            "count": leading_dropped,
            "columns": cols_list,
            "message": (
                f"Dropped {leading_dropped} leading row(s) with no prior finite value for "
                f"{', '.join(cols_list)} from {source_label}{ep_suffix}"
            ),
        }
        if episode_id is not None:
            entry["episode"] = episode_id
        _emit_warning(entry, warnings_out)
    if filled_values:
        cols_list = sorted(filled_cols)
        entry = {
            "code": "nan_filled",
            "source": str(source_label),
            "policy": nan_policy,
            "count": filled_values,
            "columns": cols_list,
            "message": (
                f"Forward-filled {filled_values} non-finite value(s) in "
                f"{', '.join(cols_list)} from {source_label}{ep_suffix}"
            ),
        }
        if episode_id is not None:
            entry["episode"] = episode_id
        _emit_warning(entry, warnings_out)
    return kept


def _prepare_run_data(
    records,
    *,
    state_cols,
    action_cols,
    has_reward,
    reward_col=None,
    time_col="time",
    time_unit="s",
    nan_policy="error",
    source_label="input",
    episode_id=None,
    warnings_out=None,
):
    ordered = _apply_nan_policy(
        records,
        state_cols=state_cols,
        action_cols=action_cols,
        has_reward=has_reward,
        reward_col=reward_col,
        time_col=time_col,
        nan_policy=nan_policy,
        source_label=source_label,
        episode_id=episode_id,
        warnings_out=warnings_out,
    )
    if len(ordered) < 2:
        suffix = f" for episode {episode_id!r}" if episode_id is not None else ""
        raise ValueError(f"Need at least two samples{suffix}")

    raw_times = [rec[0] for rec in ordered]
    times = _scale_timestamps(raw_times, time_unit)
    # Original first timestamp in seconds. Non-second units are rebased to 0 for
    # precision, so keep the absolute start separately for clock alignment.
    time_origin = float(raw_times[0] / _TIME_UNIT_DIVISORS[_resolve_time_unit(time_unit)])
    states = [rec[1] for rec in ordered]
    actions = [rec[2] for rec in ordered]
    rewards = [rec[3] for rec in ordered] if has_reward else None

    seeds = {rec[5] for rec in ordered if rec[5] is not None}
    if len(seeds) > 1:
        suffix = f" in episode {episode_id!r}" if episode_id is not None else ""
        raise ValueError(f"Conflicting seed values{suffix}: {sorted(seeds)}")
    seed_val = next(iter(seeds)) if seeds else None

    for i in range(len(times) - 1):
        if times[i + 1] <= times[i]:
            suffix = f" in episode {episode_id!r}" if episode_id is not None else ""
            raise ValueError(f"Timestamps must be strictly increasing{suffix}")

    return dict(
        times=times,
        states=states,
        actions=actions,
        rewards=rewards,
        seed_val=seed_val,
        time_origin=time_origin,
    )


def _finalize_run(
    prepared,
    *,
    state_cols,
    action_cols,
    name,
    source,
    dt,
    resample_irregular,
    fps=None,
    dt_tol=None,
    method="linear",
    action_method="zoh",
    episode_id=None,
    force_irregular=None,
):
    from .adapters import interval

    times = prepared["times"]
    states = prepared["states"]
    actions = prepared["actions"]
    rewards = prepared["rewards"]
    seed_val = prepared["seed_val"]
    source_samples = len(times)

    resampled = False
    resampling_meta = None
    if dt is not None:
        out_dt = _check_dt_range(dt)
        if force_irregular is None:
            try:
                interval(times)
                source_irregular = False
            except ValueError:
                source_irregular = True
        else:
            source_irregular = bool(force_irregular)
        _, states, actions, rewards = resample_samples(
            times,
            states,
            actions,
            dt=out_dt,
            rewards=rewards,
            method=method,
            action_method=action_method,
        )
        resampled = True
        resampling_meta = _make_resampling_meta(
            method=method,
            action_method=action_method,
            target_dt=out_dt,
            source_samples=source_samples,
            output_samples=len(states),
            source_irregular=source_irregular,
        )
    else:
        try:
            out_dt = interval(times, fps=fps, dt_tol=dt_tol)
        except ValueError:
            if not resample_irregular:
                raise
            deltas = [times[i + 1] - times[i] for i in range(len(times) - 1)]
            target_dt = float(median(deltas))
            if fps is not None:
                target_dt = _snap_dt_to_fps(target_dt, fps, dt_tol=dt_tol)
            target_dt = _check_dt_range(target_dt)
            _, states, actions, rewards = resample_samples(
                times,
                states,
                actions,
                dt=target_dt,
                rewards=rewards,
                method=method,
                action_method=action_method,
            )
            out_dt = target_dt
            resampled = True
            resampling_meta = _make_resampling_meta(
                method=method,
                action_method=action_method,
                target_dt=out_dt,
                source_samples=source_samples,
                output_samples=len(states),
                source_irregular=True,
            )

    run = Run(
        name,
        source,
        has_rewards=prepared["rewards"] is not None,
        time_origin=prepared.get("time_origin"),
    )
    if rewards is None:
        for s_vals, a_vals in zip(states, actions):
            run.log(dict(zip(state_cols, s_vals)), dict(zip(action_cols, a_vals)))
    else:
        for s_vals, a_vals, r_val in zip(states, actions, rewards):
            run.log(dict(zip(state_cols, s_vals)), dict(zip(action_cols, a_vals)), r_val)

    run.resampled = resampled
    if resampling_meta is not None:
        run.resampling = resampling_meta
    if episode_id is not None:
        run.episode = episode_id
    if seed_val is not None:
        run.seed = seed_val
    return run, out_dt


def _build_run(
    records,
    *,
    state_cols,
    action_cols,
    name,
    source,
    has_reward,
    dt,
    resample_irregular,
    episode_id=None,
    time_unit="s",
    nan_policy="error",
    reward_col=None,
    time_col="time",
    source_label="input",
    fps=None,
    dt_tol=None,
    method="linear",
    action_method="zoh",
    warnings_out=None,
):
    prepared = _prepare_run_data(
        records,
        state_cols=state_cols,
        action_cols=action_cols,
        has_reward=has_reward,
        reward_col=reward_col,
        time_col=time_col,
        time_unit=time_unit,
        nan_policy=nan_policy,
        source_label=source_label,
        episode_id=episode_id,
        warnings_out=warnings_out,
    )
    return _finalize_run(
        prepared,
        state_cols=state_cols,
        action_cols=action_cols,
        name=name,
        source=source,
        dt=dt,
        resample_irregular=resample_irregular,
        fps=fps,
        dt_tol=dt_tol,
        method=method,
        action_method=action_method,
        episode_id=episode_id,
    )


def _load_tabular_records(
    path,
    *,
    time,
    state,
    action,
    reward=None,
    episode=None,
    seed=None,
    format=None,
    delimiter=None,
    time_unit="s",
    nan_policy="error",
):
    path = Path(path)
    fmt = _detect_format(path, format)
    allow_nonfinite = nan_policy != "error"
    preserve_int_time = time_unit != "s"
    if fmt == "csv":
        return _read_csv_rows(
            path,
            delimiter=delimiter,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
            allow_nonfinite=allow_nonfinite,
            preserve_int_time=preserve_int_time,
        )
    return _read_parquet_rows(
        path,
        time=time,
        state=state,
        action=action,
        reward=reward,
        episode=episode,
        seed=seed,
        allow_nonfinite=allow_nonfinite,
        preserve_int_time=preserve_int_time,
    )


def _derive_shared_dt(times_a, times_b, *, fps=None, dt_tol=None):
    """Derive a shared target dt from two runs' timestamp sequences."""
    deltas = [times_a[i + 1] - times_a[i] for i in range(len(times_a) - 1)]
    deltas.extend(times_b[i + 1] - times_b[i] for i in range(len(times_b) - 1))
    med = float(median(deltas))
    if fps is not None:
        snapped = _snap_dt_to_fps(med, fps, dt_tol=dt_tol)
        if snapped != med:
            return _check_dt_range(snapped)
    rounded = round(med, 9)
    candidate = rounded if rounded > 0 else med
    return _check_dt_range(candidate)


def tabular(
    path,
    *,
    time,
    state,
    action,
    reward=None,
    episode=None,
    seed=None,
    name=None,
    source="Hardware",
    dt=None,
    resample_irregular=False,
    format=None,
    delimiter=None,
    time_unit="s",
    fps=None,
    dt_tol=None,
    nan_policy=None,
    drop_nan=False,
    ffill_nan=False,
    method="linear",
    action_method="zoh",
    warnings_out=None,
):
    """Read a CSV or Parquet log with explicit column mapping and optional resampling.

    ``state`` and ``action`` accept comma-separated column names or fnmatch globs
    (for example ``"q_*"`` or ``"q_0,q_1"``).

    When ``episode`` is ``None``, returns ``(Run, dt)``.
    When ``episode`` is set, groups rows by that column in first-seen order and
    returns ``list[(Run, dt)]`` with ``run.episode`` (and ``run.seed`` when
    ``seed`` is provided) attached to each ``Run``.
    """
    unit = _resolve_time_unit(time_unit)
    policy = _resolve_nan_policy(nan_policy, drop_nan, ffill_nan)
    fps = _validate_fps(fps)
    dt_tol = _validate_dt_tol(dt_tol)
    if dt is not None:
        dt = _check_dt_range(dt)
    path = Path(path)
    run_name = name if name is not None else (path.stem or "Run")

    state_cols, action_cols, records = _load_tabular_records(
        path,
        time=time,
        state=state,
        action=action,
        reward=reward,
        episode=episode,
        seed=seed,
        format=format,
        delimiter=delimiter,
        time_unit=unit,
        nan_policy=policy,
    )

    has_reward = reward is not None
    if episode is None:
        return _build_run(
            records,
            state_cols=state_cols,
            action_cols=action_cols,
            name=run_name,
            source=source,
            has_reward=has_reward,
            dt=dt,
            resample_irregular=resample_irregular,
            time_unit=unit,
            nan_policy=policy,
            reward_col=reward,
            time_col=time,
            source_label=str(path),
            fps=fps,
            dt_tol=dt_tol,
            method=method,
            action_method=action_method,
            warnings_out=warnings_out,
        )

    groups = {}
    for rec in records:
        groups.setdefault(rec[4], []).append(rec)

    return [
        _build_run(
            group_rows,
            state_cols=state_cols,
            action_cols=action_cols,
            name=run_name,
            source=source,
            has_reward=has_reward,
            dt=dt,
            resample_irregular=resample_irregular,
            episode_id=ep_id,
            time_unit=unit,
            nan_policy=policy,
            reward_col=reward,
            time_col=time,
            source_label=str(path),
            fps=fps,
            dt_tol=dt_tol,
            method=method,
            action_method=action_method,
            warnings_out=warnings_out,
        )
        for ep_id, group_rows in groups.items()
    ]


def csv_log(
    path,
    *,
    time,
    state,
    action,
    reward=None,
    episode=None,
    seed=None,
    name=None,
    source="Hardware",
    dt=None,
    resample_irregular=False,
    delimiter=None,
    time_unit="s",
    fps=None,
    dt_tol=None,
    nan_policy=None,
    drop_nan=False,
    ffill_nan=False,
    method="linear",
    action_method="zoh",
    warnings_out=None,
):
    """Read a CSV/TSV log using stdlib ``csv`` with column mapping and optional resampling."""
    return tabular(
        path,
        time=time,
        state=state,
        action=action,
        reward=reward,
        episode=episode,
        seed=seed,
        name=name,
        source=source,
        dt=dt,
        resample_irregular=resample_irregular,
        format="csv",
        delimiter=delimiter,
        time_unit=time_unit,
        fps=fps,
        dt_tol=dt_tol,
        nan_policy=nan_policy,
        drop_nan=drop_nan,
        ffill_nan=ffill_nan,
        method=method,
        action_method=action_method,
        warnings_out=warnings_out,
    )


def parquet_log(
    path,
    *,
    time,
    state,
    action,
    reward=None,
    episode=None,
    seed=None,
    name=None,
    source="Hardware",
    dt=None,
    resample_irregular=False,
    time_unit="s",
    fps=None,
    dt_tol=None,
    nan_policy=None,
    drop_nan=False,
    ffill_nan=False,
    method="linear",
    action_method="zoh",
    warnings_out=None,
):
    """Read a Parquet log using ``pyarrow`` (``policydiff[logs]``) with column mapping."""
    return tabular(
        path,
        time=time,
        state=state,
        action=action,
        reward=reward,
        episode=episode,
        seed=seed,
        name=name,
        source=source,
        dt=dt,
        resample_irregular=resample_irregular,
        format="parquet",
        time_unit=time_unit,
        fps=fps,
        dt_tol=dt_tol,
        nan_policy=nan_policy,
        drop_nan=drop_nan,
        ffill_nan=ffill_nan,
        method=method,
        action_method=action_method,
        warnings_out=warnings_out,
    )


def _assign_episode_seeds(items, *, has_episode, has_seed):
    if has_seed:
        seeds = [run.seed for run, _ in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed values across episodes; seeds must be unique per task")
        return seeds
    if not has_episode:
        return [0]
    parsed = []
    for run, _ in items:
        try:
            parsed.append(_parse_seed(run.episode, column="episode", row=1))
        except ValueError:
            parsed = None
            break
    if parsed is not None and len(set(parsed)) == len(parsed):
        return parsed
    return list(range(len(items)))


def _assign_prepared_seeds(items, *, has_episode, has_seed):
    if has_seed:
        seeds = [item["seed_val"] for item in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed values across episodes; seeds must be unique per task")
        return seeds
    if not has_episode:
        return [0]
    parsed = []
    for item in items:
        try:
            parsed.append(_parse_seed(item["episode_id"], column="episode", row=1))
        except ValueError:
            parsed = None
            break
    if parsed is not None and len(set(parsed)) == len(parsed):
        return parsed
    return list(range(len(items)))


def _relative_alignment(run_a, run_b):
    origin_a = getattr(run_a, "time_origin", None)
    origin_b = getattr(run_b, "time_origin", None)
    if origin_a is None or origin_b is None or not _origins_differ(origin_a, origin_b):
        return None
    return {
        "mode": "relative",
        "origin_a": origin_a,
        "origin_b": origin_b,
        "offset_seconds": origin_b - origin_a,
    }


def convert_tabular(
    inputs,
    output,
    *,
    time,
    state,
    action,
    reward=None,
    episode=None,
    seed=None,
    dt=None,
    resample_irregular=False,
    format=None,
    delimiter=None,
    task="Robot",
    names=None,
    source="Hardware",
    time_unit="s",
    fps=None,
    dt_tol=None,
    nan_policy=None,
    drop_nan=False,
    ffill_nan=False,
    method="linear",
    action_method="zoh",
    warnings_out=None,
    clock="relative",
):
    """Convert one or two tabular files into a PolicyDiff JSON trace.

    When pairing two inputs, ``clock="relative"`` (default) aligns runs from
    each log's first sample and records ``clock_alignment`` when start times
    differ. ``clock="shared"`` aligns both runs onto their overlapping absolute
    time window and raises ``ValueError`` if the windows do not overlap.
    """
    from .adapters import interval

    if clock not in _CLOCK_MODES:
        raise ValueError(f"Unsupported clock mode {clock!r}; choose 'relative' or 'shared'")

    sources = [Path(p) for p in inputs]
    if len(sources) not in (1, 2):
        raise ValueError("Expected 1 input file (single-run trace) or 2 input files (paired trace)")
    if names is not None and len(names) != len(sources):
        raise ValueError(f"Expected {len(sources)} run name(s), got {len(names)}")
    unit = _resolve_time_unit(time_unit)
    policy = _resolve_nan_policy(nan_policy, drop_nan, ffill_nan)
    fps = _validate_fps(fps)
    dt_tol = _validate_dt_tol(dt_tol)
    if dt is not None:
        dt = _check_dt_range(dt)

    if names is None:
        run_names = [p.stem or f"Run {i + 1}" for i, p in enumerate(sources)]
        if len(run_names) == 2 and run_names[0] == run_names[1]:
            run_names = [f"A ({run_names[0]})", f"B ({run_names[1]})"]
    else:
        run_names = list(names)

    if clock == "shared" and len(sources) == 2:
        episodes = _convert_tabular_shared(
            sources,
            run_names,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
            dt=dt,
            resample_irregular=resample_irregular,
            format=format,
            delimiter=delimiter,
            task=task,
            source=source,
            time_unit=unit,
            fps=fps,
            dt_tol=dt_tol,
            nan_policy=policy,
            method=method,
            action_method=action_method,
            warnings_out=warnings_out,
        )
        save_episodes(output, episodes)
        return episodes

    # When pairing two files with --resample-irregular and no explicit --dt,
    # derive a shared target dt from combined A+B timestamp deltas.
    if len(sources) == 2 and dt is None and resample_irregular:
        has_reward = reward is not None
        loaded_meta = []
        for src, run_name in zip(sources, run_names):
            state_cols, action_cols, records = _load_tabular_records(
                src,
                time=time,
                state=state,
                action=action,
                reward=reward,
                episode=episode,
                seed=seed,
                format=format,
                delimiter=delimiter,
                time_unit=unit,
                nan_policy=policy,
            )
            if episode is None:
                groups = [(None, records)]
            else:
                grouped = {}
                for rec in records:
                    grouped.setdefault(rec[4], []).append(rec)
                groups = list(grouped.items())
            items = []
            for ep_id, group_rows in groups:
                prep = _prepare_run_data(
                    group_rows,
                    state_cols=state_cols,
                    action_cols=action_cols,
                    has_reward=has_reward,
                    reward_col=reward,
                    time_col=time,
                    time_unit=unit,
                    nan_policy=policy,
                    source_label=str(src),
                    episode_id=ep_id,
                    warnings_out=warnings_out,
                )
                prep["episode_id"] = ep_id
                prep["state_cols"] = state_cols
                prep["action_cols"] = action_cols
                prep["name"] = run_name
                items.append(prep)
            loaded_meta.append(items)

        items_a, items_b = loaded_meta
        if seed is not None:
            seeds_a = _assign_prepared_seeds(items_a, has_episode=episode is not None, has_seed=True)
            seeds_b = _assign_prepared_seeds(items_b, has_episode=episode is not None, has_seed=True)
            map_a = dict(zip(seeds_a, items_a))
            map_b = dict(zip(seeds_b, items_b))
            if map_a.keys() != map_b.keys():
                raise ValueError(
                    f"Seed sets do not match between inputs: {sorted(map_a)} vs {sorted(map_b)}"
                )
            paired_prep = [(ep_seed, map_a[ep_seed], map_b[ep_seed]) for ep_seed in seeds_a]
        elif episode is not None:
            map_a = {item["episode_id"]: item for item in items_a}
            map_b = {item["episode_id"]: item for item in items_b}
            if map_a.keys() != map_b.keys():
                raise ValueError(
                    f"Episode sets do not match between inputs: {list(map_a)} vs {list(map_b)}"
                )
            seeds_a = _assign_prepared_seeds(items_a, has_episode=True, has_seed=False)
            paired_prep = [
                (ep_seed, item_a, map_b[item_a["episode_id"]])
                for ep_seed, item_a in zip(seeds_a, items_a)
            ]
        else:
            paired_prep = [(0, items_a[0], items_b[0])]

        episodes = []
        for ep_seed, prep_a, prep_b in paired_prep:
            schema_a = [prep_a["state_cols"], prep_a["action_cols"]]
            schema_b = [prep_b["state_cols"], prep_b["action_cols"]]
            if schema_a != schema_b:
                raise ValueError(
                    f"Signal schemas differ for seed {ep_seed}: {schema_a} vs {schema_b}"
                )
            try:
                dt_a = interval(prep_a["times"], fps=fps, dt_tol=dt_tol)
                irreg_a = False
            except ValueError:
                dt_a = None
                irreg_a = True
            try:
                dt_b = interval(prep_b["times"], fps=fps, dt_tol=dt_tol)
                irreg_b = False
            except ValueError:
                dt_b = None
                irreg_b = True

            if dt_a is not None and dt_b is not None and _dt_close(dt_a, dt_b, dt_tol=dt_tol):
                target_dt = _check_dt_range(dt_a)
                run_a, _ = _finalize_run(
                    prep_a,
                    state_cols=prep_a["state_cols"],
                    action_cols=prep_a["action_cols"],
                    name=prep_a["name"],
                    source=source,
                    dt=None,
                    resample_irregular=False,
                    fps=fps,
                    dt_tol=dt_tol,
                    method=method,
                    action_method=action_method,
                    episode_id=prep_a["episode_id"],
                )
                run_b, _ = _finalize_run(
                    prep_b,
                    state_cols=prep_b["state_cols"],
                    action_cols=prep_b["action_cols"],
                    name=prep_b["name"],
                    source=source,
                    dt=None,
                    resample_irregular=False,
                    fps=fps,
                    dt_tol=dt_tol,
                    method=method,
                    action_method=action_method,
                    episode_id=prep_b["episode_id"],
                )
            else:
                target_dt = _derive_shared_dt(
                    prep_a["times"], prep_b["times"], fps=fps, dt_tol=dt_tol
                )
                run_a, _ = _finalize_run(
                    prep_a,
                    state_cols=prep_a["state_cols"],
                    action_cols=prep_a["action_cols"],
                    name=prep_a["name"],
                    source=source,
                    dt=target_dt,
                    resample_irregular=True,
                    fps=fps,
                    dt_tol=dt_tol,
                    method=method,
                    action_method=action_method,
                    episode_id=prep_a["episode_id"],
                    force_irregular=irreg_a,
                )
                run_b, _ = _finalize_run(
                    prep_b,
                    state_cols=prep_b["state_cols"],
                    action_cols=prep_b["action_cols"],
                    name=prep_b["name"],
                    source=source,
                    dt=target_dt,
                    resample_irregular=True,
                    fps=fps,
                    dt_tol=dt_tol,
                    method=method,
                    action_method=action_method,
                    episode_id=prep_b["episode_id"],
                    force_irregular=irreg_b,
                )
            episodes.append(
                build_episode(
                    run_a,
                    run_b,
                    dt=target_dt,
                    seed=ep_seed,
                    task=task,
                    clock_alignment=_relative_alignment(run_a, run_b),
                )
            )

        save_episodes(output, episodes)
        return episodes

    loaded = []
    for src, run_name in zip(sources, run_names):
        res = tabular(
            src,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
            name=run_name,
            source=source,
            dt=dt,
            resample_irregular=resample_irregular,
            format=format,
            delimiter=delimiter,
            time_unit=unit,
            fps=fps,
            dt_tol=dt_tol,
            nan_policy=policy,
            method=method,
            action_method=action_method,
            warnings_out=warnings_out,
        )
        loaded.append(res if episode is not None else [res])

    if len(loaded) == 1:
        items = loaded[0]
        seeds = _assign_episode_seeds(items, has_episode=episode is not None, has_seed=seed is not None)
        episodes = []
        for (run, ep_dt), ep_seed in zip(items, seeds):
            _check_dt_range(ep_dt)
            episodes.append(
                dict(
                    format=FORMAT_VERSION,
                    task=task,
                    signals=run.schema,
                    seed=ep_seed,
                    dt=ep_dt,
                    runs=[run.data("Recorded")],
                )
            )
        save_episodes(output, episodes)
        return episodes

    items_a, items_b = loaded
    if seed is not None:
        seeds_a = _assign_episode_seeds(items_a, has_episode=episode is not None, has_seed=True)
        seeds_b = _assign_episode_seeds(items_b, has_episode=episode is not None, has_seed=True)
        map_a = dict(zip(seeds_a, items_a))
        map_b = dict(zip(seeds_b, items_b))
        if map_a.keys() != map_b.keys():
            raise ValueError(
                f"Seed sets do not match between inputs: {sorted(map_a)} vs {sorted(map_b)}"
            )
        paired_entries = [(ep_seed, map_a[ep_seed], map_b[ep_seed]) for ep_seed in seeds_a]
    elif episode is not None:
        map_a = {run.episode: (run, ep_dt) for run, ep_dt in items_a}
        map_b = {run.episode: (run, ep_dt) for run, ep_dt in items_b}
        if map_a.keys() != map_b.keys():
            raise ValueError(
                f"Episode sets do not match between inputs: {list(map_a)} vs {list(map_b)}"
            )
        seeds_a = _assign_episode_seeds(items_a, has_episode=True, has_seed=False)
        paired_entries = [
            (ep_seed, (run_a, dt_a), map_b[run_a.episode])
            for ep_seed, (run_a, dt_a) in zip(seeds_a, items_a)
        ]
    else:
        paired_entries = [(0, items_a[0], items_b[0])]

    episodes = []
    for ep_seed, (run_a, dt_a), (run_b, dt_b) in paired_entries:
        if run_a.schema != run_b.schema:
            raise ValueError(
                f"Signal schemas differ for seed {ep_seed}: {run_a.schema} vs {run_b.schema}"
            )
        if not _dt_close(dt_a, dt_b, dt_tol=dt_tol):
            raise ValueError(
                f"Sampling intervals differ for seed {ep_seed} ({dt_a} vs {dt_b}); "
                "pass --dt or --resample-irregular to resample both"
            )
        _check_dt_range(dt_a)
        episodes.append(
            build_episode(
                run_a,
                run_b,
                dt=dt_a,
                seed=ep_seed,
                task=task,
                clock_alignment=_relative_alignment(run_a, run_b),
            )
        )

    save_episodes(output, episodes)
    return episodes


def _convert_tabular_shared(
    sources,
    run_names,
    *,
    time,
    state,
    action,
    reward,
    episode,
    seed,
    dt,
    resample_irregular,
    format,
    delimiter,
    task,
    source,
    time_unit,
    fps,
    dt_tol,
    nan_policy,
    method,
    action_method,
    warnings_out,
):
    """Pair two logs on their overlapping absolute time window (clock='shared')."""
    from .adapters import interval

    has_reward = reward is not None
    sides = []
    for src, run_name in zip(sources, run_names):
        state_cols, action_cols, records = _load_tabular_records(
            src,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
            format=format,
            delimiter=delimiter,
            time_unit=time_unit,
            nan_policy=nan_policy,
        )
        if episode is None:
            groups = [(None, records)]
        else:
            grouped = {}
            for rec in records:
                grouped.setdefault(rec[4], []).append(rec)
            groups = list(grouped.items())
        items = []
        for ep_id, group_rows in groups:
            prep = _prepare_run_data(
                group_rows,
                state_cols=state_cols,
                action_cols=action_cols,
                has_reward=has_reward,
                reward_col=reward,
                time_col=time,
                time_unit=time_unit,
                nan_policy=nan_policy,
                source_label=str(src),
                episode_id=ep_id,
                warnings_out=warnings_out,
            )
            # Absolute seconds: non-second units were rebased to start at 0.
            shift = prep["time_origin"] - prep["times"][0]
            prep["abs_times"] = [t + shift for t in prep["times"]]
            prep["episode_id"] = ep_id
            prep["state_cols"] = state_cols
            prep["action_cols"] = action_cols
            prep["name"] = run_name
            items.append(prep)
        sides.append(items)

    items_a, items_b = sides
    if seed is not None:
        seeds_a = _assign_prepared_seeds(items_a, has_episode=episode is not None, has_seed=True)
        seeds_b = _assign_prepared_seeds(items_b, has_episode=episode is not None, has_seed=True)
        map_a = dict(zip(seeds_a, items_a))
        map_b = dict(zip(seeds_b, items_b))
        if map_a.keys() != map_b.keys():
            raise ValueError(
                f"Seed sets do not match between inputs: {sorted(map_a)} vs {sorted(map_b)}"
            )
        paired_prep = [(ep_seed, map_a[ep_seed], map_b[ep_seed]) for ep_seed in seeds_a]
    elif episode is not None:
        map_a = {item["episode_id"]: item for item in items_a}
        map_b = {item["episode_id"]: item for item in items_b}
        if map_a.keys() != map_b.keys():
            raise ValueError(
                f"Episode sets do not match between inputs: {list(map_a)} vs {list(map_b)}"
            )
        seeds_a = _assign_prepared_seeds(items_a, has_episode=True, has_seed=False)
        paired_prep = [
            (ep_seed, item_a, map_b[item_a["episode_id"]])
            for ep_seed, item_a in zip(seeds_a, items_a)
        ]
    else:
        paired_prep = [(0, items_a[0], items_b[0])]

    def series_dt(times):
        try:
            return interval(times, fps=fps, dt_tol=dt_tol), False
        except ValueError:
            if not resample_irregular:
                raise
            return None, True

    episodes = []
    for ep_seed, prep_a, prep_b in paired_prep:
        schema_a = [list(prep_a["state_cols"]), list(prep_a["action_cols"])]
        schema_b = [list(prep_b["state_cols"]), list(prep_b["action_cols"])]
        if schema_a != schema_b:
            raise ValueError(
                f"Signal schemas differ for seed {ep_seed}: {schema_a} vs {schema_b}"
            )
        dt_a, irreg_a = series_dt(prep_a["times"])
        dt_b, irreg_b = series_dt(prep_b["times"])
        if dt is not None:
            target_dt = dt
        elif dt_a is not None and dt_b is not None:
            if not _dt_close(dt_a, dt_b, dt_tol=dt_tol):
                raise ValueError(
                    f"Sampling intervals differ for seed {ep_seed} ({dt_a} vs {dt_b}); "
                    "pass --dt or --resample-irregular to resample both"
                )
            target_dt = dt_a
        else:
            target_dt = _derive_shared_dt(prep_a["times"], prep_b["times"], fps=fps, dt_tol=dt_tol)
        target_dt = _check_dt_range(target_dt)

        times_a, times_b = prep_a["abs_times"], prep_b["abs_times"]
        t0_a, t1_a = float(times_a[0]), float(times_a[-1])
        t0_b, t1_b = float(times_b[0]), float(times_b[-1])
        overlap_start = max(t0_a, t0_b)
        overlap_end = min(t1_a, t1_b)
        if overlap_end <= overlap_start:
            raise ValueError(
                f"Cannot align with clock='shared': time windows do not overlap for seed {ep_seed} "
                f"([{t0_a:g}, {t1_a:g}] s vs [{t0_b:g}, {t1_b:g}] s)"
            )
        span = overlap_end - overlap_start
        t_scale = max(abs(t0_a), abs(t1_a), abs(t0_b), abs(t1_b), span)
        tol = 4.0 * math.ulp(t_scale) if t_scale > 0.0 else 0.0
        step_eps = min(0.25, max(1e-9, tol / target_dt))
        steps = int(math.floor(span / target_dt + step_eps))
        if steps < 1:
            raise ValueError(
                f"Cannot align with clock='shared': overlap [{overlap_start:g}, {overlap_end:g}] s "
                f"leaves fewer than 2 shared samples at dt={target_dt:g} s for seed {ep_seed} "
                f"(original ranges: [{t0_a:g}, {t1_a:g}] s vs [{t0_b:g}, {t1_b:g}] s)"
            )

        runs = []
        for prep, abs_times, irregular in ((prep_a, times_a, irreg_a), (prep_b, times_b, irreg_b)):
            _, states, actions, rewards = _resample_grid(
                abs_times,
                prep["states"],
                prep["actions"],
                prep["rewards"],
                dt=target_dt,
                method=method,
                action_method=action_method,
                t_start=overlap_start,
                t_end=overlap_end,
                steps=steps,
            )
            run = Run(
                prep["name"],
                source,
                has_rewards=has_reward,
                time_origin=float(abs_times[0]),
            )
            if rewards is None:
                for s_vals, a_vals in zip(states, actions):
                    run.log(dict(zip(prep["state_cols"], s_vals)), dict(zip(prep["action_cols"], a_vals)))
            else:
                for s_vals, a_vals, r_val in zip(states, actions, rewards):
                    run.log(
                        dict(zip(prep["state_cols"], s_vals)),
                        dict(zip(prep["action_cols"], a_vals)),
                        r_val,
                    )
            run.resampled = True
            run.resampling = _make_resampling_meta(
                method=method,
                action_method=action_method,
                target_dt=target_dt,
                source_samples=len(abs_times),
                output_samples=len(states),
                source_irregular=irregular,
            )
            if prep["episode_id"] is not None:
                run.episode = prep["episode_id"]
            if prep["seed_val"] is not None:
                run.seed = prep["seed_val"]
            runs.append(run)

        run_a, run_b = runs
        alignment = {
            "mode": "shared",
            "origin_a": t0_a,
            "origin_b": t0_b,
            "offset_seconds": t0_b - t0_a,
            "overlap_start": overlap_start,
            "overlap_end": overlap_end,
        }
        episodes.append(
            build_episode(
                run_a,
                run_b,
                dt=target_dt,
                seed=ep_seed,
                task=task,
                clock_alignment=alignment,
            )
        )

    return episodes
