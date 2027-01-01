"""Framework-independent, fixed-rate episode recorder for PolicyDiff."""

import base64
from copy import deepcopy
from collections.abc import Mapping
import gzip
import json
import math
import operator
from pathlib import Path
import zlib
from .geometry import model_fields

FORMAT_VERSION = 1
JSONL_SUFFIXES = (".pdrec.jsonl", ".pdrec.jsonl.gz", ".jsonl", ".jsonl.gz")


def is_jsonl_path(path):
    """Return True if path uses a streaming PolicyDiff JSONL extension."""
    return Path(path).name.lower().endswith(JSONL_SUFFIXES)


def _is_gzip_path(path):
    return Path(path).name.lower().endswith(".gz")


class _NonFiniteJSONError(ValueError):
    """Raised when strict JSON parsing encounters NaN, Infinity, or -Infinity."""


def _reject_json_constant(token):
    raise _NonFiniteJSONError(f"Non-finite JSON constant {token!r} is not allowed")


def _validate_outcome(outcome):
    if not isinstance(outcome, str):
        raise ValueError(f"Outcome must be a string, got {outcome!r}")
    return outcome


def _validate_finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return out


def _validate_frame_input(state, action, reward, jpeg, expected_schema):
    if not isinstance(state, Mapping) or not isinstance(action, Mapping):
        raise ValueError("State and action must be mappings")
    if not state or not action:
        raise ValueError("Include state and action signals")
    schema = [list(state), list(action)]
    if not all(isinstance(name, str) and name for group in schema for name in group):
        raise ValueError("Signal names must be non-empty strings")
    if len(set(schema[0])) != len(schema[0]) or len(set(schema[1])) != len(schema[1]):
        raise ValueError("Signal names must be unique within state and action")
    if expected_schema is not None and expected_schema != schema:
        raise ValueError("Signal order changed during the episode")
    if jpeg is not None and not isinstance(jpeg, (bytes, bytearray, memoryview)):
        raise ValueError(
            f"Expected JPEG bytes or None, got {type(jpeg).__name__}"
        )
    # Frames always carry a number; the run's has_rewards flag marks it as a placeholder.
    rew = 0.0 if reward is None else _validate_finite_number(reward, "Reward")
    state_vals = [_validate_finite_number(v, f"State[{k}]") for k, v in state.items()]
    action_vals = [_validate_finite_number(v, f"Action[{k}]") for k, v in action.items()]
    image = base64.b64encode(bytes(jpeg)).decode("ascii") if jpeg else None
    return schema, [rew, *state_vals, *action_vals, image]


def _validate_seed(seed):
    if isinstance(seed, bool):
        raise ValueError("Seeds must be integers")
    try:
        return operator.index(seed)
    except TypeError as exc:
        raise ValueError("Seeds must be integers") from exc


def _validate_dt(dt):
    if (
        isinstance(dt, bool)
        or not isinstance(dt, (int, float))
        or not math.isfinite(dt)
        or not 0.00001 <= dt <= 60
    ):
        raise ValueError("Expected a finite dt in [1e-5, 60] seconds")
    return dt


def _validate_time_origin(time_origin):
    if time_origin is None:
        return None
    if (
        isinstance(time_origin, bool)
        or not isinstance(time_origin, (int, float))
        or not math.isfinite(time_origin)
    ):
        raise ValueError(f"Expected a finite number for time_origin, got {time_origin!r}")
    return float(time_origin)


_CLOCK_ALIGNMENT_MODES = ("relative", "shared")
_CLOCK_ALIGNMENT_REQUIRED = ("mode", "origin_a", "origin_b", "offset_seconds")
_CLOCK_ALIGNMENT_ALLOWED = set(_CLOCK_ALIGNMENT_REQUIRED) | {"overlap_start", "overlap_end"}


def _validate_clock_alignment(clock_alignment):
    if clock_alignment is None:
        return None
    if not isinstance(clock_alignment, Mapping):
        raise ValueError("clock_alignment must be a mapping")
    extra = set(clock_alignment.keys()) - _CLOCK_ALIGNMENT_ALLOWED
    if extra:
        raise ValueError(f"Unexpected clock_alignment field(s): {sorted(extra)}")
    missing = [key for key in _CLOCK_ALIGNMENT_REQUIRED if key not in clock_alignment]
    if missing:
        raise ValueError(f"Missing required clock_alignment field(s): {missing}")
    mode = clock_alignment["mode"]
    if not isinstance(mode, str) or mode not in _CLOCK_ALIGNMENT_MODES:
        raise ValueError(
            f"Unsupported clock_alignment mode {mode!r}; choose 'relative' or 'shared'"
        )
    out = {"mode": mode}
    for key in ("origin_a", "origin_b", "offset_seconds"):
        val = clock_alignment[key]
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
        ):
            raise ValueError(f"Expected a finite number for clock_alignment.{key}, got {val!r}")
        out[key] = float(val)
    has_start = "overlap_start" in clock_alignment
    has_end = "overlap_end" in clock_alignment
    if has_start != has_end:
        raise ValueError("clock_alignment.overlap_start and overlap_end must be provided together")
    if has_start:
        for key in ("overlap_start", "overlap_end"):
            val = clock_alignment[key]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
            ):
                raise ValueError(
                    f"Expected a finite number for clock_alignment.{key}, got {val!r}"
                )
            out[key] = float(val)
        if out["overlap_end"] < out["overlap_start"]:
            raise ValueError("clock_alignment.overlap_end must be >= overlap_start")
    return out


def _validate_task(task):
    if not isinstance(task, str):
        raise ValueError(f"Task must be a string, got {task!r}")
    return task


def _validate_seeds(seeds):
    result = [_validate_seed(seed) for seed in seeds]
    if not result or len(set(result)) != len(result):
        raise ValueError("Supply at least one unique integer seed")
    return tuple(result)


def _validate_names(names, label):
    result = list(names)
    if (
        not result
        or len(set(result)) != len(result)
        or not all(isinstance(name, str) and name for name in result)
    ):
        raise ValueError(f"{label} names must be unique non-empty strings")
    return result


def _tolist(values):
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return values


def _flatten(value):
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_flatten(item))
        return out
    return [float(value)]


def _as_batch(values, num_envs, label):
    raw = _tolist(values)
    if isinstance(raw, (str, bytes, dict)):
        raise ValueError(f"Expected a batch of {num_envs} {label} entries")
    if not isinstance(raw, (list, tuple)):
        try:
            raw = list(raw)
        except TypeError as exc:
            raise ValueError(f"Expected a batch of {num_envs} {label} entries") from exc
    if len(raw) != num_envs:
        raise ValueError(f"Expected {num_envs} {label} entries, got {len(raw)}")
    return raw


def _as_scalars(values, num_envs, label):
    rows = _as_batch(values, num_envs, label)
    out = []
    for row in rows:
        item = _tolist(row)
        if isinstance(item, (list, tuple)):
            if len(item) != 1:
                raise ValueError(f"Expected scalar {label} per environment")
            item = item[0]
        out.append(float(item))
    return out


def _as_flags(values, num_envs, label):
    rows = _as_batch(values, num_envs, label)
    out = []
    for row in rows:
        item = _tolist(row)
        if isinstance(item, (list, tuple)):
            if len(item) != 1:
                raise ValueError(f"Expected scalar {label} flag per environment")
            item = item[0]
        out.append(bool(item))
    return out


def _batch_dict_rows(mapping, num_envs, label):
    if not mapping:
        raise ValueError(f"Include {label} signals")
    keys = sorted(mapping)
    columns = {key: _as_batch(mapping[key], num_envs, f"{label}[{key}]") for key in keys}
    rows = []
    for index in range(num_envs):
        row = {}
        for key in keys:
            part = _flatten(_tolist(columns[key][index]))
            for i, value in enumerate(part):
                row[f"{key} {i}"] = value
        rows.append(row)
    return rows


class Run:
    def __init__(self, name, source="Simulation", has_rewards=None, time_origin=None):
        if has_rewards is not None and not isinstance(has_rewards, bool):
            raise ValueError(f"has_rewards must be a boolean or None, got {has_rewards!r}")
        self.name, self.source = name, source
        self._has_rewards = has_rewards
        self._reward_logged = self._reward_omitted = False
        self.time_origin = _validate_time_origin(time_origin)
        self.frames = []
        self.schema = None

    @property
    def has_rewards(self):
        """Whether rewards were measured. Set explicitly, or inferred from log() calls.

        A run whose frames were all logged without a reward is unscored. Once any frame
        has a reward, frames without one count as zero (sparse rewards).
        """
        if self._has_rewards is not None:
            return self._has_rewards
        return self._reward_logged or not self._reward_omitted

    @has_rewards.setter
    def has_rewards(self, value):
        self._has_rewards = value

    def log(self, state, action, reward=None, jpeg=None):
        """Use {signal_name: scalar} mappings, including units in each label.

        Leave ``reward`` as None when it was not measured, so reward checks report the
        run as unscored instead of comparing zeros.
        """
        if not state or not action:
            raise ValueError("Include state and action signals")
        schema = [list(state), list(action)]
        if self.schema and self.schema != schema:
            raise ValueError("Signal order changed during the episode")
        self.schema = schema
        image = base64.b64encode(jpeg).decode() if jpeg else None
        self.frames.append(
            [
                0.0 if reward is None else float(reward),
                *map(float, state.values()),
                *map(float, action.values()),
                image,
            ]
        )
        if reward is None:
            self._reward_omitted = True
        else:
            self._reward_logged = True

    def data(self, outcome):
        origin = _validate_time_origin(getattr(self, "time_origin", None))
        return dict(
            name=self.name,
            source=self.source,
            outcome=outcome,
            score=sum(f[0] for f in self.frames),
            frames=self.frames,
            **({"has_rewards": False} if self.has_rewards is False else {}),
            **({"time_origin": origin} if origin is not None else {}),
            **({"policy": self.policy} if getattr(self, "policy", None) is not None else {}),
            **({"motion": self.motion} if hasattr(self, "motion") else {}),
            **({"skeleton": self.skeleton} if hasattr(self, "skeleton") else {}),
            **(
                {"resampling": self.resampling}
                if getattr(self, "resampling", None) is not None
                else {}
            ),
        )

    def open_stream(
        self,
        path,
        *,
        dt,
        seed=0,
        task="Robot",
        outcome="Recorded",
        flush=True,
        has_rewards=None,
        metadata=None,
    ):
        """Open an incremental .pdrec.jsonl[.gz] writer using this run's metadata."""
        if has_rewards is None:
            has_rewards = self._has_rewards
        stream = StreamingRun(
            path,
            self.name,
            dt=dt,
            seed=seed,
            task=task,
            source=self.source,
            outcome=outcome,
            flush=flush,
            has_rewards=has_rewards,
            metadata=metadata,
        )
        if self.schema is not None and self.frames:
            stream._reward_logged = self._reward_logged
            stream._reward_omitted = self._reward_omitted
            stream._write_existing(self.schema, self.frames)
        return stream


_RESERVED_HEADER_KEYS = frozenset(
    {"type", "format", "task", "seed", "dt", "signals", "run", "has_rewards"}
)


class StreamingRun:
    """Incremental line-delimited (.pdrec.jsonl[.gz]) episode writer.

    Locks the signal schema on the first logged frame, writes the header line
    immediately, flushes each frame as it arrives, and emits a trailing summary
    line on close() or normal context-manager exit.

    With ``has_rewards=None``, a first frame without a reward marks the header
    ``has_rewards: false``; if a later frame has one, the summary corrects it to true.
    """

    def __init__(
        self,
        path,
        name,
        *,
        dt,
        seed=0,
        task="Robot",
        source="Simulation",
        outcome="Recorded",
        flush=True,
        has_rewards=None,
        metadata=None,
    ):
        self.path = Path(path)
        if not is_jsonl_path(self.path):
            raise ValueError(
                f"Expected a streaming JSONL path ending in {', '.join(JSONL_SUFFIXES)}, "
                f"got {self.path.name!r}"
            )
        if not isinstance(name, str):
            raise ValueError(f"Run name must be a string, got {name!r}")
        if not isinstance(source, str):
            raise ValueError(f"Run source must be a string, got {source!r}")
        self.name = name
        self.source = source
        self.dt = _validate_dt(dt)
        self.seed = _validate_seed(seed)
        self.task = _validate_task(task)
        self.outcome = _validate_outcome(outcome)
        self.flush = bool(flush)
        if has_rewards is not None and not isinstance(has_rewards, bool):
            raise ValueError(f"has_rewards must be a bool or None, got {has_rewards!r}")
        self.has_rewards = has_rewards
        self._reward_logged = self._reward_omitted = False
        self._metadata = {}
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise ValueError("metadata must be a mapping")
            overlap = _RESERVED_HEADER_KEYS & set(metadata.keys())
            if overlap:
                raise ValueError(
                    f"metadata cannot override reserved header keys: {sorted(overlap)}"
                )
            json.dumps(dict(metadata), allow_nan=False)
            self._metadata = dict(metadata)

        self.schema = None
        self.frame_count = 0
        self.score = 0.0
        self.closed = False
        self._header_written = False
        self._header_unscored = False
        self._gzip = _is_gzip_path(self.path)
        self._raw_fh = self.path.open("wb")
        if self._gzip:
            try:
                self._gz_fh = gzip.GzipFile(
                    filename="", mode="wb", fileobj=self._raw_fh, mtime=0
                )
            except Exception:
                self._raw_fh.close()
                raise
        else:
            self._gz_fh = None

    def _write_record(self, obj):
        if self.closed:
            raise ValueError("StreamingRun is already closed")
        line = json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"
        encoded = line.encode("utf8")
        if self._gz_fh is not None:
            self._gz_fh.write(encoded)
            if self.flush:
                self._gz_fh.flush(zlib.Z_SYNC_FLUSH)
                self._raw_fh.flush()
        else:
            self._raw_fh.write(encoded)
            if self.flush:
                self._raw_fh.flush()

    def _write_header(self, schema):
        header = {
            "type": "header",
            "format": FORMAT_VERSION,
            "task": self.task,
            "seed": self.seed,
            "dt": self.dt,
            "signals": schema,
            "run": {
                "name": self.name,
                "source": self.source,
                "outcome": self.outcome,
            },
        }
        if self.has_rewards is not None:
            header["has_rewards"] = self.has_rewards
        elif self._reward_omitted and not self._reward_logged:
            header["has_rewards"] = False
            self._header_unscored = True
        if self._metadata:
            header.update(self._metadata)
        self._write_record(header)
        self.schema = schema
        self._header_written = True

    def _write_existing(self, schema, frames):
        self._write_header([list(schema[0]), list(schema[1])])
        for frame in frames:
            row = list(frame)
            self._write_record({"type": "frame", "frame": row})
            self.frame_count += 1
            self.score += float(row[0])

    def log(self, state, action, reward=None, jpeg=None, *, timestamp=None):
        """Validate and append one frame line. Leave ``reward`` as None if unmeasured."""
        if self.closed:
            raise ValueError("StreamingRun is already closed")
        schema, frame = _validate_frame_input(state, action, reward, jpeg, self.schema)
        ts = (
            _validate_finite_number(timestamp, "Timestamp")
            if timestamp is not None
            else None
        )
        if reward is None:
            self._reward_omitted = True
        else:
            self._reward_logged = True
        if not self._header_written:
            self._write_header(schema)
        record = {"type": "frame", "frame": frame}
        if ts is not None:
            record["timestamp"] = ts
        self._write_record(record)
        self.frame_count += 1
        self.score += frame[0]

    def close(self, outcome=None, *, write_summary=True):
        """Write the optional summary line and close the underlying file."""
        if self.closed:
            return
        if outcome is not None:
            self.outcome = _validate_outcome(outcome)
        try:
            if write_summary and self._header_written:
                summary = {
                    "type": "summary",
                    "outcome": self.outcome,
                    "score": self.score,
                    "frames": self.frame_count,
                }
                if self._header_unscored and self._reward_logged:
                    summary["has_rewards"] = True
                self._write_record(summary)
        finally:
            self.closed = True
            try:
                if self._gz_fh is not None:
                    self._gz_fh.close()
            finally:
                self._raw_fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(write_summary=exc_type is None)
        return False


class BatchedRecorder:
    """Record a batch of parallel environments into one Run per seed.

    Each environment index freezes upon its first done or truncated step so
    post-reset frames from vectorized autoreset do not contaminate that run.
    """

    def __init__(
        self,
        name,
        seeds,
        source="Simulation",
        state_names=None,
        action_names=None,
    ):
        self.name = name
        self.source = source
        self.seeds = _validate_seeds(seeds)
        self.num_envs = len(self.seeds)
        self.state_names = (
            _validate_names(state_names, "State") if state_names is not None else None
        )
        self.action_names = (
            _validate_names(action_names, "Action") if action_names is not None else None
        )
        # Explicit names label dict-batch values by position, so the dict key
        # layout is tracked separately to keep rejecting schema changes.
        self._explicit_names = {
            "State": state_names is not None,
            "Action": action_names is not None,
        }
        self._dict_keys = {"State": None, "Action": None}
        self.runs = {}
        self.outcomes = {}
        for seed in self.seeds:
            run = Run(name, source)
            run.outcome = "Recorded"
            self.runs[seed] = run
            self.outcomes[seed] = "Recorded"
        self._frozen = [False] * self.num_envs

    @property
    def done(self):
        return tuple(self._frozen)

    @property
    def all_done(self):
        return all(self._frozen)

    @property
    def active(self):
        return sum(not flag for flag in self._frozen)

    def _format_row(self, row, names, prefix):
        raw = _tolist(row)
        if isinstance(raw, dict):
            if not raw:
                raise ValueError(f"Include {prefix.lower()} signals")
            keys = list(raw)
            if names is None:
                names = _validate_names(keys, prefix)
            elif keys != names:
                raise ValueError(f"{prefix} signal names do not match schema")
            return {key: float(raw[key]) for key in keys}, names
        values = _flatten(raw)
        if not values:
            raise ValueError(f"Include {prefix.lower()} signals")
        if names is None:
            names = _validate_names(
                [f"{prefix} {i}" for i in range(len(values))], prefix
            )
        elif len(values) != len(names):
            raise ValueError(
                f"Expected {len(names)} {prefix.lower()} values, got {len(values)}"
            )
        return dict(zip(names, values)), names

    def _format_dict_batch_row(self, row, keys, names, prefix):
        row_keys = list(row)
        if keys is None:
            keys = row_keys
        elif row_keys != keys:
            raise ValueError(f"{prefix} signal names do not match schema")
        if self._explicit_names[prefix]:
            formatted, names = self._format_row(list(row.values()), names, prefix)
        else:
            formatted, names = self._format_row(row, names, prefix)
        return formatted, keys, names

    def _format_batch_row(self, rows, is_dict, index, keys, names, prefix):
        if is_dict:
            return self._format_dict_batch_row(rows[index], keys, names, prefix)
        formatted, names = self._format_row(rows[index], names, prefix)
        return formatted, keys, names

    def log(
        self,
        states,
        actions,
        rewards=None,
        dones=None,
        truncated=None,
        *,
        done=None,
        terminated=None,
        jpegs=None,
    ):
        """Log one batched step across all still-active environments."""
        masks = [m for m in (dones, done, terminated) if m is not None]
        if len(masks) > 1:
            raise ValueError("Pass at most one of dones, done, or terminated")
        term_mask = masks[0] if masks else None

        if isinstance(states, Mapping):
            state_rows = _batch_dict_rows(states, self.num_envs, "state")
        else:
            state_rows = _as_batch(states, self.num_envs, "state")

        if isinstance(actions, Mapping):
            action_rows = _batch_dict_rows(actions, self.num_envs, "action")
        else:
            action_rows = _as_batch(actions, self.num_envs, "action")

        reward_rows = (
            [None] * self.num_envs
            if rewards is None
            else _as_scalars(rewards, self.num_envs, "reward")
        )
        term_rows = (
            [False] * self.num_envs
            if term_mask is None
            else _as_flags(term_mask, self.num_envs, "done")
        )
        trunc_rows = (
            [False] * self.num_envs
            if truncated is None
            else _as_flags(truncated, self.num_envs, "truncated")
        )
        jpeg_rows = (
            [None] * self.num_envs
            if jpegs is None
            else _as_batch(jpegs, self.num_envs, "jpeg")
        )

        state_is_dict = isinstance(states, Mapping)
        action_is_dict = isinstance(actions, Mapping)
        state_names = self.state_names
        action_names = self.action_names
        state_keys = self._dict_keys["State"]
        action_keys = self._dict_keys["Action"]
        pending = []
        for index, seed in enumerate(self.seeds):
            if self._frozen[index]:
                continue
            state, state_keys, state_names = self._format_batch_row(
                state_rows, state_is_dict, index, state_keys, state_names, "State"
            )
            action, action_keys, action_names = self._format_batch_row(
                action_rows, action_is_dict, index, action_keys, action_names, "Action"
            )
            jpeg = jpeg_rows[index]
            if jpeg is not None and not isinstance(jpeg, (bytes, bytearray, memoryview)):
                raise ValueError(
                    f"Expected JPEG bytes or None per environment, got {type(jpeg).__name__}"
                )
            pending.append(
                (
                    index,
                    seed,
                    state,
                    action,
                    reward_rows[index],
                    jpeg,
                    term_rows[index],
                    trunc_rows[index],
                )
            )

        self.state_names = state_names
        self.action_names = action_names
        self._dict_keys["State"] = state_keys
        self._dict_keys["Action"] = action_keys
        for index, seed, state, action, reward, jpeg, terminated, truncated in pending:
            run = self.runs[seed]
            run.log(state, action, reward, jpeg=jpeg)
            if terminated:
                self._frozen[index] = True
                self.outcomes[seed] = "Terminated"
                run.outcome = "Terminated"
            elif truncated:
                self._frozen[index] = True
                self.outcomes[seed] = "Time limit"
                run.outcome = "Time limit"


def episode(
    a,
    b,
    *,
    dt,
    seed=0,
    task="Robot",
    outcomes=("Recorded", "Recorded"),
    clock_alignment=None,
):
    """Build one paired episode for save_episodes."""
    _validate_dt(dt)
    seed = _validate_seed(seed)
    _validate_task(task)
    alignment = _validate_clock_alignment(clock_alignment)
    if a.schema != b.schema or min(len(a.frames), len(b.frames)) < 2:
        raise ValueError(
            "Supply at least two samples per run with matching schemas and a positive dt"
        )
    return dict(
        format=FORMAT_VERSION,
        task=task,
        signals=a.schema,
        seed=seed,
        dt=dt,
        runs=[a.data(outcomes[0]), b.data(outcomes[1])],
        **({"clock_alignment": alignment} if alignment is not None else {}),
        **model_fields(a, b),
    )


def _coerce_runs(runs):
    if isinstance(runs, BatchedRecorder):
        return dict(runs.runs)
    items = runs.items() if isinstance(runs, Mapping) else runs
    result = {}
    for entry in items:
        if isinstance(entry, (str, bytes)):
            raise ValueError("Expected {seed: Run} mapping or (seed, Run) pairs")
        try:
            seed, run = entry
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Expected {seed: Run} mapping or (seed, Run) pairs"
            ) from exc
        seed = _validate_seed(seed)
        if seed in result:
            raise ValueError(f"Duplicate seed {seed}")
        if not isinstance(run, Run):
            raise ValueError(f"Expected Run for seed {seed}")
        result[seed] = run
    if not result:
        raise ValueError("Supply at least one run on each side")
    return result


def _resolve_outcomes(ordered_seeds, map_a, map_b, outcomes):
    if outcomes is None:
        return {
            seed: (
                getattr(map_a[seed], "outcome", "Recorded"),
                getattr(map_b[seed], "outcome", "Recorded"),
            )
            for seed in ordered_seeds
        }
    if isinstance(outcomes, Mapping):
        normalized = {_validate_seed(k): v for k, v in outcomes.items()}
        resolved = {}
        for seed in ordered_seeds:
            if seed not in normalized:
                raise ValueError(f"Missing outcomes for seed {seed}")
            pair = normalized[seed]
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or not all(isinstance(item, str) for item in pair)
            ):
                raise ValueError(f"Expected (outcome_a, outcome_b) strings for seed {seed}")
            resolved[seed] = (pair[0], pair[1])
        return resolved
    if isinstance(outcomes, (tuple, list)) and len(outcomes) == 2:
        left, right = outcomes
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            left_map = {_validate_seed(k): v for k, v in left.items()}
            right_map = {_validate_seed(k): v for k, v in right.items()}
            resolved = {}
            for seed in ordered_seeds:
                if seed not in left_map or seed not in right_map:
                    raise ValueError(f"Missing outcomes for seed {seed}")
                if not isinstance(left_map[seed], str) or not isinstance(
                    right_map[seed], str
                ):
                    raise ValueError(f"Expected string outcomes for seed {seed}")
                resolved[seed] = (left_map[seed], right_map[seed])
            return resolved
        if isinstance(left, str) and isinstance(right, str):
            return {seed: (left, right) for seed in ordered_seeds}
    raise ValueError(
        "outcomes must be None, (outcome_a, outcome_b), "
        "({seed: outcome}, {seed: outcome}), or {seed: (outcome_a, outcome_b)}"
    )


def pair_runs(runs_a, runs_b, *, dt, task="Robot", outcomes=None):
    """Pair two {seed: Run} dicts or (seed, Run) lists in sorted seed order."""
    map_a = _coerce_runs(runs_a)
    map_b = _coerce_runs(runs_b)
    if map_a.keys() != map_b.keys():
        only_a = sorted(map_a.keys() - map_b.keys())
        only_b = sorted(map_b.keys() - map_a.keys())
        raise ValueError(
            f"Mismatched seeds between runs (only in A: {only_a}, only in B: {only_b})"
        )
    ordered_seeds = sorted(map_a)
    resolved = _resolve_outcomes(ordered_seeds, map_a, map_b, outcomes)
    episodes = []
    expected_schema = None
    for seed in ordered_seeds:
        ep = episode(
            map_a[seed],
            map_b[seed],
            dt=dt,
            seed=seed,
            task=task,
            outcomes=resolved[seed],
        )
        if expected_schema is None:
            expected_schema = ep["signals"]
        elif ep["signals"] != expected_schema:
            raise ValueError(f"Signal schema differs at seed {seed}")
        episodes.append(ep)
    return episodes


def _write_json(path, payload):
    text = json.dumps(payload, allow_nan=False)
    p = Path(path)
    if p.name.lower().endswith(".json.gz"):
        p.write_bytes(gzip.compress(text.encode("utf8"), mtime=0))
    else:
        p.write_text(text, encoding="utf8")


def _iter_jsonl_lines(path):
    """Yield raw line bytes from a plain or gzip-compressed JSONL file."""
    p = Path(path)
    with p.open("rb") as probe:
        head = probe.read(2)
    is_gz = head.startswith(b"\x1f\x8b") or _is_gzip_path(p)
    if not is_gz:
        with p.open("rb") as fh:
            for raw in fh:
                yield raw
        return
    yielded_any = False
    with p.open("rb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="rb") as gz:
            while True:
                try:
                    raw = gz.readline()
                except (EOFError, zlib.error, OSError) as exc:
                    if not yielded_any:
                        raise ValueError(
                            f"{p} is a truncated or corrupt gzip file ({exc})"
                        ) from exc
                    return
                if not raw:
                    return
                yielded_any = True
                yield raw


def _validate_header_record(obj, label):
    if obj.get("type") != "header":
        raise ValueError(f"{label}: expected first record type 'header', got {obj.get('type')!r}")
    if "format" in obj:
        fmt = obj["format"]
        if type(fmt) is not int or fmt != FORMAT_VERSION:
            raise ValueError(
                f"{label}: unsupported recording format version {fmt!r}; expected {FORMAT_VERSION}"
            )
    if "task" not in obj or not isinstance(obj["task"], str):
        raise ValueError(f"{label}: header 'task' must be a string")
    if "seed" not in obj or type(obj["seed"]) is not int:
        raise ValueError(f"{label}: header 'seed' must be an integer")
    dt = obj.get("dt")
    if (
        isinstance(dt, bool)
        or not isinstance(dt, (int, float))
        or not math.isfinite(dt)
        or not 0.00001 <= dt <= 60
    ):
        raise ValueError(f"{label}: header 'dt' must be a finite number in [1e-5, 60]")
    signals = obj.get("signals")
    if (
        not isinstance(signals, list)
        or len(signals) != 2
        or any(not isinstance(g, list) or not g for g in signals)
    ):
        raise ValueError(f"{label}: header 'signals' must be [state_signals, action_signals]")
    for gi, group in enumerate(signals):
        seen = set()
        for name in group:
            if not isinstance(name, str) or not name:
                raise ValueError(f"{label}: signal names in signals[{gi}] must be non-empty strings")
            if name in seen:
                raise ValueError(f"{label}: duplicate signal name {name!r} in signals[{gi}]")
            seen.add(name)
    run_meta = obj.get("run")
    if not isinstance(run_meta, dict):
        raise ValueError(f"{label}: header 'run' must be an object")
    for key in ("name", "source"):
        if key not in run_meta or not isinstance(run_meta[key], str):
            raise ValueError(f"{label}: header run.{key!r} must be a string")
    if "outcome" in run_meta and not isinstance(run_meta["outcome"], str):
        raise ValueError(f"{label}: header run.outcome must be a string")
    if "has_rewards" in obj and not isinstance(obj["has_rewards"], bool):
        raise ValueError(f"{label}: header 'has_rewards' must be a boolean")
    return len(signals[0]) + len(signals[1]) + 2


def _validate_frame_record(obj, expected_width, label):
    row = obj.get("frame")
    if not isinstance(row, list) or len(row) != expected_width:
        got = len(row) if isinstance(row, list) else type(row).__name__
        raise ValueError(f"{label}: frame expected {expected_width} entries, got {got}")
    for ci, value in enumerate(row[:-1]):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{label}: non-finite or invalid value {value!r} at column {ci}")
    if row[-1] is not None and not isinstance(row[-1], str):
        raise ValueError(
            f"{label}: expected base64 image string or null at last column, got {type(row[-1]).__name__}"
        )
    has_ts = "timestamp" in obj and obj["timestamp"] is not None
    ts = None
    if has_ts:
        ts = obj["timestamp"]
        if type(ts) not in (int, float) or not math.isfinite(ts):
            raise ValueError(f"{label}: timestamp must be a finite number, got {ts!r}")
    return row, ts


def _validate_summary_record(obj, frame_count, label):
    if "outcome" in obj and not isinstance(obj["outcome"], str):
        raise ValueError(f"{label}: summary 'outcome' must be a string")
    if "score" in obj:
        score = obj["score"]
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError(f"{label}: summary 'score' must be a finite number")
    if "has_rewards" in obj and not isinstance(obj["has_rewards"], bool):
        raise ValueError(f"{label}: summary 'has_rewards' must be a boolean")
    if "frames" in obj:
        count = obj["frames"]
        if type(count) is not int:
            raise ValueError(f"{label}: summary 'frames' must be an integer")
        if count != frame_count:
            raise ValueError(
                f"{label}: summary frame count {count} does not match {frame_count} read frame(s)"
            )


def read_jsonl(path):
    """Read a streaming .pdrec.jsonl[.gz] recording into a standard episode list.

    If the final line is truncated or invalid JSON (including a truncated gzip
    tail after complete lines were read), that partial line is dropped cleanly
    provided at least two valid frames were parsed. Corrupt non-final lines and
    non-finite JSON constants (NaN, Infinity, -Infinity) are always rejected.
    """
    p = Path(path)
    header = None
    expected_width = None
    frames = []
    timestamps = None
    summary = None
    pending_error = None

    for lineno, raw in enumerate(_iter_jsonl_lines(p), start=1):
        if not raw.strip():
            continue
        if pending_error is not None:
            bad_line, bad_exc = pending_error
            raise ValueError(f"{p}:{bad_line}: invalid JSON ({bad_exc})") from bad_exc
        if summary is not None:
            raise ValueError(f"{p}:{lineno}: unexpected record after summary line")
        try:
            text = raw.decode("utf8")
            obj = json.loads(text, parse_constant=_reject_json_constant)
        except _NonFiniteJSONError as exc:
            raise ValueError(f"{p}:{lineno}: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if header is None:
                raise ValueError(f"{p}:{lineno}: invalid JSON in header ({exc})") from exc
            pending_error = (lineno, exc)
            continue

        label = f"{p}:{lineno}"
        if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
            raise ValueError(f"{label}: each line must be a JSON object with a string 'type'")
        rec_type = obj["type"]
        if header is None:
            expected_width = _validate_header_record(obj, label)
            header = obj
        elif rec_type == "frame":
            row, ts = _validate_frame_record(obj, expected_width, label)
            if not frames:
                timestamps = [ts] if ts is not None else None
            elif timestamps is not None:
                if ts is None:
                    raise ValueError(f"{label}: missing timestamp in frame record")
                timestamps.append(ts)
            elif ts is not None:
                raise ValueError(f"{label}: unexpected timestamp; earlier frames omitted it")
            frames.append(row)
        elif rec_type == "summary":
            _validate_summary_record(obj, len(frames), label)
            summary = obj
        elif rec_type == "header":
            raise ValueError(f"{label}: duplicate header line")
        else:
            raise ValueError(f"{label}: unknown record type {rec_type!r}")

    if header is None:
        raise ValueError(f"{p}: empty streaming JSONL recording (missing header)")
    if pending_error is not None and len(frames) < 2:
        bad_line, bad_exc = pending_error
        raise ValueError(
            f"{p}:{bad_line}: truncated or invalid JSON with fewer than 2 valid frames ({bad_exc})"
        ) from bad_exc
    if len(frames) < 2:
        raise ValueError(f"{p}: expected at least 2 frames, got {len(frames)}")

    run_meta = header["run"]
    outcome = (
        summary["outcome"]
        if summary is not None and "outcome" in summary
        else run_meta.get("outcome", "Recorded")
    )
    score = (
        summary["score"]
        if summary is not None and "score" in summary
        else sum(f[0] for f in frames)
    )
    run = {
        "name": run_meta["name"],
        "source": run_meta["source"],
        "outcome": outcome,
        "score": score,
        "frames": frames,
    }
    if timestamps is not None:
        run["timestamps"] = timestamps
    if {**header, **(summary or {})}.get("has_rewards") is False:
        run["has_rewards"] = False
    episode_dict = {
        "format": FORMAT_VERSION,
        "task": header["task"],
        "signals": header["signals"],
        "seed": header["seed"],
        "dt": header["dt"],
        "runs": [run],
    }
    return [episode_dict]


def convert_jsonl(inputs, output):
    """Convert one or two recordings (e.g. .pdrec.jsonl[.gz]) into .json or .json.gz."""
    from .artifacts import paired, read_json, validate

    if isinstance(inputs, (str, Path)):
        paths = [Path(inputs)]
    else:
        paths = [Path(item) for item in inputs]
    if len(paths) not in (1, 2):
        raise ValueError("Provide 1 or 2 input files to convert")
    out_path = Path(output)
    if not out_path.name.lower().endswith((".json", ".json.gz")):
        raise ValueError(
            f"Output path must end with .json or .json.gz, got {out_path.name!r}"
        )
    if len(paths) == 2:
        episodes = paired(paths)
    else:
        data = read_json(paths[0])
        episodes = [data] if isinstance(data, dict) else data
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("Expected an episode object or non-empty list of episodes")
        validate(episodes)
    _write_json(out_path, episodes)
    return episodes


def save(path, a, b, *, dt, seed=0, task="Robot", outcomes=("Recorded", "Recorded")):
    save_episodes(path, [episode(a, b, dt=dt, seed=seed, task=task, outcomes=outcomes)])


def save_episodes(path, episodes):
    """Write several paired episodes, for example one per seed, to one file."""
    items = list(episodes)
    if not items:
        raise ValueError("Supply at least one episode and unique task and seed pairs")
    keys = []
    for e in items:
        if not isinstance(e, Mapping):
            raise ValueError("Each episode must be a mapping")
        if "task" not in e or "seed" not in e or "dt" not in e:
            raise ValueError("Each episode must include task, seed and dt")
        _validate_task(e["task"])
        _validate_seed(e["seed"])
        _validate_dt(e["dt"])
        keys.append((e["task"], e["seed"]))
    if len(set(keys)) != len(keys):
        raise ValueError("Supply at least one episode and unique task and seed pairs")
    payload = [
        e if "format" in e else {"format": FORMAT_VERSION, **e} for e in items
    ]
    _write_json(path, payload)


def record_gym(
    env, predict, name, seed, steps=1000, *, attach_model=False, state_names=None, action_names=None
):
    """Gymnasium with flat Box observations and actions, PolicyRunner or predict(obs).

    Sets ``run.outcome`` to how the episode ended. ``attach_model=True`` adds the robot's
    geometry and pose for 3D replay, and needs a MuJoCo environment. ``state_names`` and
    ``action_names`` replace the default "Observation 0" and "Action 0" signal names.
    """
    from .runners import _rollout_gym

    names = dict(state_names=state_names, action_names=action_names)

    if not attach_model:
        run, outcome, _ = _rollout_gym(env, predict, name, seed, steps=steps, **names)
        run.outcome = outcome
        return run
    sim = env.unwrapped
    if not hasattr(getattr(sim, "data", None), "qpos"):
        raise ValueError("attach_model needs a Gymnasium environment built on MuJoCo")
    from . import geometry

    poses = []
    run, outcome, _ = _rollout_gym(
        env, predict, name, seed, steps=steps, before_step=lambda: poses.append(sim.data.qpos.copy()), **names
    )
    run.outcome = outcome
    return geometry.attach_model(run, sim.model, poses)


def record_vector_gym(
    env,
    predict,
    name,
    seeds,
    steps=1000,
    *,
    source="Simulation",
    state_names=None,
    action_names=None,
):
    """Record a Gymnasium VectorEnv, freezing each environment on first completion.

    Runs ``env.reset(seed=list(seeds))`` and calls batched ``predict(obs)`` on
    each step. Works with Gymnasium 1.x autoreset modes by ignoring post-reset
    frames once an environment index reports terminated or truncated. Returns
    ``{seed: Run}`` where each Run carries its ``outcome`` attribute
    (``"Terminated"``, ``"Time limit"``, or ``"Recorded"``).
    """
    validated_seeds = _validate_seeds(seeds)
    num_envs = getattr(env, "num_envs", None)
    if num_envs is not None and len(validated_seeds) != int(num_envs):
        raise ValueError(
            f"Expected {int(num_envs)} seeds for vector env, got {len(validated_seeds)}"
        )
    if steps < 0:
        raise ValueError("steps must be non-negative")

    obs, _ = env.reset(seed=list(validated_seeds))
    resolved_state_names = state_names
    if resolved_state_names is None and not isinstance(obs, Mapping):
        rows = _as_batch(obs, len(validated_seeds), "observation")
        first = _flatten(_tolist(rows[0]))
        resolved_state_names = [f"Observation {i}" for i in range(len(first))]

    recorder = BatchedRecorder(
        name,
        validated_seeds,
        source=source,
        state_names=resolved_state_names,
        action_names=action_names,
    )
    for _ in range(steps):
        if recorder.all_done:
            break
        # VectorEnv(copy=False) can overwrite the current observation during step.
        recorded_obs = deepcopy(obs)
        actions = predict(obs)
        recorded_actions = deepcopy(actions)
        nxt, rewards, terminated, truncated, _ = env.step(actions)
        recorder.log(
            recorded_obs,
            recorded_actions,
            rewards,
            terminated=terminated,
            truncated=truncated,
        )
        obs = nxt
    return recorder.runs


def save_run(path, run, *, dt, seed=0, task="Robot", outcome=None):
    """Write one side of a future two-file diff.

    The outcome defaults to the one the recorder set on the run.
    """
    if outcome is None:
        outcome = getattr(run, "outcome", None) or "Recorded"
    _validate_dt(dt)
    seed = _validate_seed(seed)
    _validate_task(task)
    if len(run.frames) < 2:
        raise ValueError("Expected at least two frames and a valid timestep")
    names = ["reward", *(f"state {n!r}" for n in run.schema[0]), *(f"action {n!r}" for n in run.schema[1])]
    for index, frame in enumerate(run.frames):
        for name, value in zip(names, frame):
            if not math.isfinite(value):
                raise ValueError(f"{run.name}: {name} is {value} at frame {index}. Check the policy's weights and inputs")
    episode = dict(
        format=FORMAT_VERSION,
        task=task,
        signals=run.schema,
        seed=seed,
        dt=dt,
        runs=[run.data(outcome)],
        **model_fields(run),
    )
    _write_json(path, [episode])
