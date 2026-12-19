"""Generic CSV and Parquet log adapter with column mapping and resampling."""

from collections.abc import Iterable, Mapping, Sequence
import csv
import fnmatch
import math
from pathlib import Path
from statistics import median

from .recorder import FORMAT_VERSION, Run, episode as build_episode, save_episodes

_RESAMPLE_METHODS = {"linear", "zoh"}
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


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_float(value, *, column, row):
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid numeric value in column {column!r} at row {row}: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"Missing numeric value in column {column!r} at row {row}")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric value in column {column!r} at row {row}: {value!r}"
            ) from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f"Invalid numeric value in column {column!r} at row {row}: {value!r}")
    if not math.isfinite(number):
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

    Continuous state and reward signals use ``method`` (default ``"linear"``),
    while action commands use ``action_method`` (default ``"zoh"``).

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
    out_rewards = [] if reward_list is not None else None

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
            r_val = reward_list[-1] if reward_list is not None else None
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
                r_val = (
                    reward_list[idx] + alpha * (reward_list[idx + 1] - reward_list[idx])
                    if reward_list is not None
                    else None
                )
            else:
                s_vec = list(state_rows[idx])
                r_val = reward_list[idx] if reward_list is not None else None

            if action_method == "linear":
                lo_a, hi_a = action_rows[idx], action_rows[idx + 1]
                a_vec = [lo_a[j] + alpha * (hi_a[j] - lo_a[j]) for j in range(action_dim)]
            else:
                a_vec = list(action_rows[idx])

        out_states.append(dict(zip(state_keys, s_vec)) if state_keys is not None else s_vec)
        out_actions.append(dict(zip(action_keys, a_vec)) if action_keys is not None else a_vec)
        if out_rewards is not None:
            out_rewards.append(r_val)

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


def _read_csv_rows(path, *, delimiter, time, state, action, reward, episode, seed):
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
            t_val = _parse_float(raw[time_idx], column=time_col, row=row_num)
            s_vals = [
                _parse_float(raw[i], column=col, row=row_num)
                for i, col in zip(state_idxs, state_cols)
            ]
            a_vals = [
                _parse_float(raw[i], column=col, row=row_num)
                for i, col in zip(action_idxs, action_cols)
            ]
            r_val = (
                _parse_float(raw[reward_idx], column=reward_col, row=row_num)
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


def _read_parquet_rows(path, *, time, state, action, reward, episode, seed):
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
        t_val = _parse_float(cols[time_col][row_idx], column=time_col, row=row_num)
        s_vals = [
            _parse_float(cols[col][row_idx], column=col, row=row_num) for col in state_cols
        ]
        a_vals = [
            _parse_float(cols[col][row_idx], column=col, row=row_num) for col in action_cols
        ]
        r_val = (
            _parse_float(cols[reward_col][row_idx], column=reward_col, row=row_num)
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


def _prepare_series(records, *, has_reward, episode_id=None):
    if len(records) < 2:
        suffix = f" for episode {episode_id!r}" if episode_id is not None else ""
        raise ValueError(f"Need at least two samples{suffix}")

    ordered = sorted(records, key=lambda rec: rec[0])
    times = [rec[0] for rec in ordered]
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

    return times, states, actions, rewards, seed_val


def _populate_run(run, *, state_cols, action_cols, states, actions, rewards, resampled, episode_id, seed_val):
    if rewards is None:
        for s_vals, a_vals in zip(states, actions):
            run.log(dict(zip(state_cols, s_vals)), dict(zip(action_cols, a_vals)))
    else:
        for s_vals, a_vals, r_val in zip(states, actions, rewards):
            run.log(dict(zip(state_cols, s_vals)), dict(zip(action_cols, a_vals)), r_val)

    run.resampled = resampled
    if episode_id is not None:
        run.episode = episode_id
    if seed_val is not None:
        run.seed = seed_val
    return run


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
):
    from .adapters import interval

    times, states, actions, rewards, seed_val = _prepare_series(
        records, has_reward=has_reward, episode_id=episode_id
    )
    time_origin = float(times[0])

    resampled = False
    if dt is not None:
        out_dt = _check_dt_range(dt)
        _, states, actions, rewards = resample_samples(
            times, states, actions, dt=out_dt, rewards=rewards
        )
        resampled = True
    else:
        try:
            out_dt = interval(times)
        except ValueError:
            if not resample_irregular:
                raise
            deltas = [times[i + 1] - times[i] for i in range(len(times) - 1)]
            target_dt = _check_dt_range(float(median(deltas)))
            _, states, actions, rewards = resample_samples(
                times, states, actions, dt=target_dt, rewards=rewards
            )
            out_dt = target_dt
            resampled = True

    run = Run(name, source, has_rewards=has_reward, time_origin=time_origin)
    _populate_run(
        run,
        state_cols=state_cols,
        action_cols=action_cols,
        states=states,
        actions=actions,
        rewards=rewards,
        resampled=resampled,
        episode_id=episode_id,
        seed_val=seed_val,
    )
    return run, out_dt


def _resolve_series_dt(times, *, dt, resample_irregular):
    from .adapters import interval

    if dt is not None:
        return _check_dt_range(dt)
    try:
        return interval(times)
    except ValueError:
        if not resample_irregular:
            raise
        deltas = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        return _check_dt_range(float(median(deltas)))


def _read_tabular_raw(
    path,
    *,
    time,
    state,
    action,
    reward,
    episode,
    seed,
    format,
    delimiter,
):
    path = Path(path)
    fmt = _detect_format(path, format)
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
        )
    return _read_parquet_rows(
        path,
        time=time,
        state=state,
        action=action,
        reward=reward,
        episode=episode,
        seed=seed,
    )


def _group_records(records, episode):
    if episode is None:
        return [(None, records)]
    groups = {}
    for rec in records:
        groups.setdefault(rec[4], []).append(rec)
    return list(groups.items())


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
):
    """Read a CSV or Parquet log with explicit column mapping and optional resampling.

    ``state`` and ``action`` accept comma-separated column names or fnmatch globs
    (for example ``"q_*"`` or ``"q_0,q_1"``).

    When ``episode`` is ``None``, returns ``(Run, dt)``.
    When ``episode`` is set, groups rows by that column in first-seen order and
    returns ``list[(Run, dt)]`` with ``run.episode`` (and ``run.seed`` when
    ``seed`` is provided) attached to each ``Run``.
    """
    if dt is not None:
        dt = _check_dt_range(dt)
    path = Path(path)
    fmt = _detect_format(path, format)
    run_name = name if name is not None else (path.stem or "Run")

    if fmt == "csv":
        state_cols, action_cols, records = _read_csv_rows(
            path,
            delimiter=delimiter,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
        )
    else:
        state_cols, action_cols, records = _read_parquet_rows(
            path,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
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
    clock="relative",
):
    """Convert one or two tabular files into a PolicyDiff JSON trace.

    When pairing two inputs, ``clock="relative"`` (default) aligns runs from
    each log's first sample and records ``clock_alignment`` when start times
    differ. ``clock="shared"`` aligns both runs onto their overlapping absolute
    time window and raises ``ValueError`` if the windows do not overlap.
    """
    if clock not in _CLOCK_MODES:
        raise ValueError(f"Unsupported clock mode {clock!r}; choose 'relative' or 'shared'")
    sources = [Path(p) for p in inputs]
    if len(sources) not in (1, 2):
        raise ValueError("Expected 1 input file (single-run trace) or 2 input files (paired trace)")
    if names is not None and len(names) != len(sources):
        raise ValueError(f"Expected {len(sources)} run name(s), got {len(names)}")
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
        if not math.isclose(dt_a, dt_b, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                f"Sampling intervals differ for seed {ep_seed} ({dt_a} vs {dt_b}); pass --dt to resample both"
            )
        _check_dt_range(dt_a)
        alignment = None
        if (
            run_a.time_origin is not None
            and run_b.time_origin is not None
            and _origins_differ(run_a.time_origin, run_b.time_origin)
        ):
            alignment = {
                "mode": "relative",
                "origin_a": run_a.time_origin,
                "origin_b": run_b.time_origin,
                "offset_seconds": run_b.time_origin - run_a.time_origin,
            }
        episodes.append(
            build_episode(
                run_a,
                run_b,
                dt=dt_a,
                seed=ep_seed,
                task=task,
                clock_alignment=alignment,
            )
        )

    save_episodes(output, episodes)
    return episodes


def _assign_series_seeds(items, *, has_episode, has_seed):
    if has_seed:
        seeds = [entry["seed"] for entry in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed values across episodes; seeds must be unique per task")
        return seeds
    if not has_episode:
        return [0]
    parsed = []
    for entry in items:
        try:
            parsed.append(_parse_seed(entry["episode"], column="episode", row=1))
        except ValueError:
            parsed = None
            break
    if parsed is not None and len(set(parsed)) == len(parsed):
        return parsed
    return list(range(len(items)))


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
):
    has_reward = reward is not None
    raw_sides = []
    for src in sources:
        state_cols, action_cols, records = _read_tabular_raw(
            src,
            time=time,
            state=state,
            action=action,
            reward=reward,
            episode=episode,
            seed=seed,
            format=format,
            delimiter=delimiter,
        )
        groups = _group_records(records, episode)
        entries = []
        for ep_id, group_rows in groups:
            times, states, actions, rewards, seed_val = _prepare_series(
                group_rows, has_reward=has_reward, episode_id=ep_id
            )
            entries.append(
                {
                    "episode": ep_id,
                    "seed": seed_val,
                    "times": times,
                    "states": states,
                    "actions": actions,
                    "rewards": rewards,
                    "state_cols": state_cols,
                    "action_cols": action_cols,
                }
            )
        raw_sides.append(entries)

    items_a, items_b = raw_sides
    if seed is not None:
        seeds_a = _assign_series_seeds(items_a, has_episode=episode is not None, has_seed=True)
        seeds_b = _assign_series_seeds(items_b, has_episode=episode is not None, has_seed=True)
        map_a = dict(zip(seeds_a, items_a))
        map_b = dict(zip(seeds_b, items_b))
        if map_a.keys() != map_b.keys():
            raise ValueError(
                f"Seed sets do not match between inputs: {sorted(map_a)} vs {sorted(map_b)}"
            )
        paired_entries = [(ep_seed, map_a[ep_seed], map_b[ep_seed]) for ep_seed in seeds_a]
    elif episode is not None:
        map_a = {entry["episode"]: entry for entry in items_a}
        map_b = {entry["episode"]: entry for entry in items_b}
        if map_a.keys() != map_b.keys():
            raise ValueError(
                f"Episode sets do not match between inputs: {list(map_a)} vs {list(map_b)}"
            )
        seeds_a = _assign_series_seeds(items_a, has_episode=True, has_seed=False)
        paired_entries = [
            (ep_seed, entry_a, map_b[entry_a["episode"]])
            for ep_seed, entry_a in zip(seeds_a, items_a)
        ]
    else:
        paired_entries = [(0, items_a[0], items_b[0])]

    episodes = []
    for ep_seed, entry_a, entry_b in paired_entries:
        schema_a = [list(entry_a["state_cols"]), list(entry_a["action_cols"])]
        schema_b = [list(entry_b["state_cols"]), list(entry_b["action_cols"])]
        if schema_a != schema_b:
            raise ValueError(
                f"Signal schemas differ for seed {ep_seed}: {schema_a} vs {schema_b}"
            )
        dt_a = _resolve_series_dt(
            entry_a["times"], dt=dt, resample_irregular=resample_irregular
        )
        dt_b = _resolve_series_dt(
            entry_b["times"], dt=dt, resample_irregular=resample_irregular
        )
        if not math.isclose(dt_a, dt_b, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                f"Sampling intervals differ for seed {ep_seed} ({dt_a} vs {dt_b}); pass --dt to resample both"
            )
        target_dt = _check_dt_range(dt_a)

        t0_a, t1_a = float(entry_a["times"][0]), float(entry_a["times"][-1])
        t0_b, t1_b = float(entry_b["times"][0]), float(entry_b["times"][-1])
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

        _, states_a, actions_a, rewards_a = _resample_grid(
            entry_a["times"],
            entry_a["states"],
            entry_a["actions"],
            entry_a["rewards"],
            dt=target_dt,
            t_start=overlap_start,
            t_end=overlap_end,
            steps=steps,
        )
        _, states_b, actions_b, rewards_b = _resample_grid(
            entry_b["times"],
            entry_b["states"],
            entry_b["actions"],
            entry_b["rewards"],
            dt=target_dt,
            t_start=overlap_start,
            t_end=overlap_end,
            steps=steps,
        )

        run_a = Run(run_names[0], source, has_rewards=has_reward, time_origin=t0_a)
        _populate_run(
            run_a,
            state_cols=entry_a["state_cols"],
            action_cols=entry_a["action_cols"],
            states=states_a,
            actions=actions_a,
            rewards=rewards_a,
            resampled=True,
            episode_id=entry_a["episode"],
            seed_val=entry_a["seed"],
        )
        run_b = Run(run_names[1], source, has_rewards=has_reward, time_origin=t0_b)
        _populate_run(
            run_b,
            state_cols=entry_b["state_cols"],
            action_cols=entry_b["action_cols"],
            states=states_b,
            actions=actions_b,
            rewards=rewards_b,
            resampled=True,
            episode_id=entry_b["episode"],
            seed_val=entry_b["seed"],
        )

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
