"""Runner inference parity checks and ``policydiff parity`` CLI."""

from __future__ import annotations

import importlib
import json
import math
import os
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .artifacts import is_torchscript, read_json
from .onnx_runner import OnnxRunner
from .recorder import Run
from .runners import (
    CallableRunner,
    HopperActorRunner,
    PolicyRunner,
    SB3Runner,
    _call_reset,
    _snapshot_obs,
    as_runner,
    same_input_actions,
)

__all__ = [
    "check_runner_parity",
    "format_parity_report",
    "load_observations",
    "load_runner",
    "synthetic_observations",
]


def _validate_tolerance(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def _finite_or_max(value: float) -> float:
    if math.isfinite(value):
        return value
    return math.copysign(sys.float_info.max, value)


def _abs_diff_finite(cand: float, ref: float) -> tuple[float, bool]:
    """Return (abs_diff_for_stats, overflowed) for two finite floats."""
    diff = abs(cand - ref)
    if math.isfinite(diff):
        return diff, False
    scale = max(abs(cand), abs(ref))
    if not scale:
        return 0.0, False
    scaled = abs(cand / scale - ref / scale)
    return _finite_or_max(scale * scaled), True


def _normalize_dtype_str(dtype: Any) -> str:
    text = str(dtype)
    if text.startswith("torch."):
        text = text[len("torch.") :]
    return text


def _flatten_raw_numbers(value: Any) -> list[float]:
    """Flatten nested Python lists/tuples/scalars returned by .tolist()."""
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(_flatten_raw_numbers(item))
        return out
    if isinstance(value, bool):
        return [1.0 if value else 0.0]
    if isinstance(value, (int, float)):
        try:
            return [float(value)]
        except OverflowError:
            return [math.copysign(math.inf, value)]
    try:
        return [float(value)]
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Unsupported non-numeric action element of type {type(value).__name__}"
        ) from exc


def _inspect_python_sequence(value: Any) -> tuple[tuple[int, ...], list[float], str]:
    """Inspect a plain Python scalar or rectangular nested list/tuple."""
    if isinstance(value, bool):
        return (), [1.0 if value else 0.0], "bool"
    if isinstance(value, int):
        try:
            fval = float(value)
        except OverflowError:
            fval = math.copysign(math.inf, value)
        return (), [fval], "int"
    if isinstance(value, float):
        return (), [value], "float"
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,), [], "unknown"
        child_shape: tuple[int, ...] | None = None
        flat: list[float] = []
        dtypes: set[str] = set()
        for item in value:
            s, f, d = _inspect_python_sequence(item)
            if child_shape is None:
                child_shape = s
            elif s != child_shape:
                raise ValueError(
                    f"Ragged sequence output is not supported: shapes {child_shape} vs {s}"
                )
            flat.extend(f)
            if d != "unknown":
                dtypes.add(d)
        if not dtypes:
            inferred = "unknown"
        elif "float" in dtypes:
            inferred = "float"
        elif "int" in dtypes:
            inferred = "int"
        elif dtypes == {"bool"}:
            inferred = "bool"
        else:
            inferred = sorted(dtypes)[0]
        return (len(value), *child_shape), flat, inferred
    raise TypeError(f"Unsupported action output type: {type(value).__name__}")


def _extract_output(value: Any) -> tuple[tuple[int, ...], list[float], str]:
    """Return (shape, flat_floats, dtype_name) without requiring NumPy or PyTorch."""
    # PyTorch tensor or similar object with detach().cpu().tolist()
    if (
        hasattr(value, "detach")
        and hasattr(value, "cpu")
        and hasattr(value, "tolist")
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
    ):
        shape = tuple(int(d) for d in value.shape)
        dtype = _normalize_dtype_str(value.dtype)
        raw = value.detach().cpu().tolist()
        flat = _flatten_raw_numbers(raw)
        return shape, flat, dtype

    # NumPy ndarray / scalar, JAX Array, or similar typed array
    if hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "tolist"):
        shape = tuple(int(d) for d in value.shape)
        dtype = _normalize_dtype_str(value.dtype)
        raw = value.tolist()
        flat = _flatten_raw_numbers(raw)
        return shape, flat, dtype

    return _inspect_python_sequence(value)


def _runner_label(runner: Any, fallback: str) -> str:
    name = getattr(runner, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    path = getattr(runner, "path", None)
    if path is not None:
        return f"{type(runner).__name__}({Path(path).name})"
    if isinstance(runner, CallableRunner):
        fn_name = getattr(runner._predict, "__name__", None)
        if isinstance(fn_name, str) and fn_name and fn_name != "<lambda>":
            return fn_name
    return type(runner).__name__ or fallback


def _normalize_observations(observations: Any) -> list[Any]:
    if isinstance(observations, Run):
        if not observations.schema or not observations.frames:
            raise ValueError("Run has no recorded observations")
        width = len(observations.schema[0])
        return [list(frame[1 : 1 + width]) for frame in observations.frames]
    if isinstance(observations, (str, bytes, dict)):
        raise TypeError(
            "observations must be a PolicyDiff Run or a sequence/iterable of observations"
        )
    if hasattr(observations, "ndim") and observations.ndim == 0:
        raise ValueError("observations must be a sequence of steps, got a 0D scalar")
    if not isinstance(observations, Iterable):
        raise TypeError(
            "observations must be a PolicyDiff Run or a sequence/iterable of observations"
        )
    obs_list = list(observations)
    if not obs_list:
        raise ValueError("observations must contain at least one step")
    return obs_list


def _make_batch(obs_list: list[Any]) -> Any:
    """Stack per-step observations along axis 0 while preserving container type."""
    first = obs_list[0]
    # PyTorch tensor batch
    if (
        hasattr(first, "detach")
        and hasattr(first, "shape")
        and hasattr(first, "dtype")
        and type(first).__module__.startswith("torch")
    ):
        import torch

        return torch.stack(obs_list, dim=0)
    # NumPy ndarray / scalar batch
    if hasattr(first, "shape") and hasattr(first, "dtype") and type(first).__module__.startswith("numpy"):
        import numpy as np

        return np.stack(obs_list, axis=0)
    # Plain Python lists / tuples / scalars
    if isinstance(first, (list, tuple)):
        shapes = []
        for item in obs_list:
            shape, _, _ = _inspect_python_sequence(item)
            shapes.append(shape)
        if len(set(shapes)) > 1:
            raise ValueError(
                f"Cannot stack inhomogeneous observation shapes for batched check: {shapes}"
            )
        return [_snapshot_obs(item) for item in obs_list]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return list(obs_list)
    raise ValueError(
        f"Cannot construct batched observations from elements of type {type(first).__name__}"
    )


def _unstack_batch(batched: Any, expected_steps: int) -> list[Any]:
    """Slice a batched action output along axis 0 into per-step outputs."""
    if hasattr(batched, "shape"):
        shape = tuple(int(d) for d in batched.shape)
        if len(shape) == 0:
            raise ValueError(
                f"Batched output has rank 0 (shape ()), expected leading batch size {expected_steps}"
            )
        if shape[0] != expected_steps:
            raise ValueError(
                f"Batched output leading axis {shape[0]} (shape {list(shape)}) "
                f"does not match step count {expected_steps}"
            )
        return [batched[i] for i in range(expected_steps)]
    if isinstance(batched, (list, tuple)):
        if len(batched) != expected_steps:
            raise ValueError(
                f"Batched output length {len(batched)} does not match step count {expected_steps}"
            )
        return list(batched)
    raise TypeError(
        f"Unsupported batched action output type: {type(batched).__name__}"
    )


def _safe_mean_from_diffs(diffs: list[float]) -> float | None:
    if not diffs:
        return None
    total = math.fsum(diffs)
    if math.isfinite(total):
        return total / len(diffs)
    scale = max(diffs)
    if not scale:
        return 0.0
    return _finite_or_max(scale * (math.fsum(d / scale for d in diffs) / len(diffs)))


def _compare_sequences(
    ref_extracted: list[tuple[tuple[int, ...], list[float], str]],
    cand_extracted: list[tuple[tuple[int, ...], list[float], str]],
    *,
    atol: float,
    rtol: float,
    strict_dtype: bool,
) -> dict[str, Any]:
    steps = len(ref_extracted)
    shape_mismatches: list[dict[str, Any]] = []
    dtype_mismatches: list[dict[str, Any]] = []
    non_finite: list[dict[str, Any]] = []

    first_divergent_step: int | None = None
    first_divergence_reason: str | None = None
    divergent_steps = 0

    max_abs_diff: float | None = None
    max_abs_diff_step: int | None = None
    max_rel_diff: float | None = None
    all_finite_diffs: list[float] = []

    ref_shape_0: list[int] | None = None
    cand_shape_0: list[int] | None = None
    ref_dtype_0: str | None = None
    cand_dtype_0: str | None = None

    for step, ((r_shape, r_flat, r_dtype), (c_shape, c_flat, c_dtype)) in enumerate(
        zip(ref_extracted, cand_extracted)
    ):

        if step == 0:
            ref_shape_0 = list(r_shape)
            cand_shape_0 = list(c_shape)
            ref_dtype_0 = r_dtype
            cand_dtype_0 = c_dtype

        r_nf = sum(1 for x in r_flat if not math.isfinite(x))
        c_nf = sum(1 for x in c_flat if not math.isfinite(x))
        step_non_finite = r_nf > 0 or c_nf > 0
        if step_non_finite:
            non_finite.append(
                {
                    "step": step,
                    "ref_non_finite": r_nf,
                    "candidate_non_finite": c_nf,
                }
            )

        step_shape_mismatch = r_shape != c_shape
        if step_shape_mismatch:
            shape_mismatches.append(
                {
                    "step": step,
                    "ref_shape": list(r_shape),
                    "candidate_shape": list(c_shape),
                }
            )

        step_dtype_mismatch = r_dtype != c_dtype
        if step_dtype_mismatch:
            dtype_mismatches.append(
                {
                    "step": step,
                    "ref_dtype": r_dtype,
                    "candidate_dtype": c_dtype,
                }
            )

        step_tol_failed = False
        if not step_shape_mismatch:
            for r_x, c_x in zip(r_flat, c_flat):
                if not (math.isfinite(r_x) and math.isfinite(c_x)):
                    continue
                abs_diff, overflowed = _abs_diff_finite(c_x, r_x)
                all_finite_diffs.append(abs_diff)
                if max_abs_diff is None or abs_diff > max_abs_diff:
                    max_abs_diff = abs_diff
                    max_abs_diff_step = step
                if r_x != 0.0:
                    rel = abs_diff / abs(r_x)
                    if math.isfinite(rel):
                        if max_rel_diff is None or rel > max_rel_diff:
                            max_rel_diff = rel
                elif abs_diff == 0.0 and max_rel_diff is None:
                    max_rel_diff = 0.0

                if overflowed:
                    # Two huge finite opposite-sign floats; check against scaled tolerance.
                    tol = atol + rtol * abs(r_x)
                    if not math.isinf(tol):
                        step_tol_failed = True
                else:
                    tol = atol + rtol * abs(r_x)
                    if abs_diff > tol:
                        step_tol_failed = True

        step_reason: str | None = None
        if step_non_finite:
            step_reason = "non_finite"
        elif step_shape_mismatch:
            step_reason = "shape_mismatch"
        elif step_tol_failed:
            step_reason = "tolerance"
        elif strict_dtype and step_dtype_mismatch:
            step_reason = "dtype_mismatch"

        if step_reason is not None:
            divergent_steps += 1
            if first_divergent_step is None:
                first_divergent_step = step
                first_divergence_reason = step_reason

    mean_abs_diff = _safe_mean_from_diffs(all_finite_diffs)
    passed = divergent_steps == 0
    return {
        "passed": passed,
        "steps": steps,
        "first_divergent_step": first_divergent_step,
        "first_divergence_reason": first_divergence_reason,
        "divergent_steps": divergent_steps,
        "max_abs_diff": max_abs_diff,
        "max_abs_diff_step": max_abs_diff_step,
        "mean_abs_diff": mean_abs_diff,
        "max_rel_diff": max_rel_diff,
        "ref_shape": ref_shape_0,
        "candidate_shape": cand_shape_0,
        "ref_dtype": ref_dtype_0,
        "candidate_dtype": cand_dtype_0,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "non_finite": non_finite,
    }


def check_runner_parity(
    ref: Any,
    candidate: Any,
    observations: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    seed: int | None = None,
    strict_dtype: bool = False,
    check_batched: bool = False,
    check_same_input: bool = False,
) -> dict[str, Any]:
    """Compare a reference policy runner against a candidate runner over observations.

    Accepts any :class:`~policydiff.PolicyRunner` (such as :class:`OnnxRunner`,
    :class:`~policydiff.adapters.TorchScriptRunner`, :class:`SB3Runner`, or
    :class:`CallableRunner`) or a plain ``predict(obs)`` callable.

    Reports the first divergent step, max/mean absolute difference, relative
    difference, shape and dtype mismatches, non-finite outputs, and optional
    single-step vs batched (``check_batched=True``) and single-step vs
    :func:`same_input_actions` (``check_same_input=True``) consistency checks.
    """
    atol_f = _validate_tolerance(atol, "atol")
    rtol_f = _validate_tolerance(rtol, "rtol")

    ref_runner = as_runner(ref)
    cand_runner = as_runner(candidate)
    obs_list = _normalize_observations(observations)

    # Run reference then candidate sequentially, extracting each output
    # immediately so in-place buffer reuse cannot overwrite earlier steps.
    _call_reset(ref_runner.reset, seed=seed)
    ref_extracted = [_extract_output(ref_runner.predict(_snapshot_obs(obs))) for obs in obs_list]

    _call_reset(cand_runner.reset, seed=seed)
    cand_extracted = [_extract_output(cand_runner.predict(_snapshot_obs(obs))) for obs in obs_list]

    summary = _compare_sequences(
        ref_extracted,
        cand_extracted,
        atol=atol_f,
        rtol=rtol_f,
        strict_dtype=strict_dtype,
    )

    checks: dict[str, Any] = {}
    overall_passed = summary["passed"]

    if check_batched:
        try:
            batch_obs = _make_batch(obs_list)
            _call_reset(cand_runner.reset, seed=seed)
            batched_raw = cand_runner.predict(batch_obs)
            batched_steps = [
                _extract_output(item) for item in _unstack_batch(batched_raw, len(obs_list))
            ]
            batched_report = _compare_sequences(
                cand_extracted,
                batched_steps,
                atol=atol_f,
                rtol=rtol_f,
                strict_dtype=strict_dtype,
            )
            batched_report["error"] = None
        except Exception as exc:
            batched_report = {
                "passed": False,
                "steps": len(obs_list),
                "first_divergent_step": 0,
                "first_divergence_reason": "error",
                "divergent_steps": len(obs_list),
                "max_abs_diff": None,
                "max_abs_diff_step": None,
                "mean_abs_diff": None,
                "max_rel_diff": None,
                "ref_shape": summary["candidate_shape"],
                "candidate_shape": None,
                "ref_dtype": summary["candidate_dtype"],
                "candidate_dtype": None,
                "shape_mismatches": [],
                "dtype_mismatches": [],
                "non_finite": [],
                "error": str(exc),
            }
        checks["batched"] = batched_report
        overall_passed = overall_passed and batched_report["passed"]

    if check_same_input:
        try:
            same_rows = [
                _extract_output(row)
                for row in same_input_actions(
                    cand_runner, [_snapshot_obs(obs) for obs in obs_list], seed=seed
                )
            ]
            same_report = _compare_sequences(
                cand_extracted,
                same_rows,
                atol=atol_f,
                rtol=rtol_f,
                strict_dtype=False,
            )
            same_report["error"] = None
        except Exception as exc:
            same_report = {
                "passed": False,
                "steps": len(obs_list),
                "first_divergent_step": 0,
                "first_divergence_reason": "error",
                "divergent_steps": len(obs_list),
                "max_abs_diff": None,
                "max_abs_diff_step": None,
                "mean_abs_diff": None,
                "max_rel_diff": None,
                "ref_shape": summary["candidate_shape"],
                "candidate_shape": None,
                "ref_dtype": summary["candidate_dtype"],
                "candidate_dtype": None,
                "shape_mismatches": [],
                "dtype_mismatches": [],
                "non_finite": [],
                "error": str(exc),
            }
        checks["same_input"] = same_report
        overall_passed = overall_passed and same_report["passed"]

    return {
        "passed": overall_passed,
        "steps": summary["steps"],
        "atol": atol_f,
        "rtol": rtol_f,
        "strict_dtype": bool(strict_dtype),
        "ref": _runner_label(ref_runner, "ref"),
        "candidate": _runner_label(cand_runner, "candidate"),
        "first_divergent_step": summary["first_divergent_step"],
        "first_divergence_reason": summary["first_divergence_reason"],
        "divergent_steps": summary["divergent_steps"],
        "max_abs_diff": summary["max_abs_diff"],
        "max_abs_diff_step": summary["max_abs_diff_step"],
        "mean_abs_diff": summary["mean_abs_diff"],
        "max_rel_diff": summary["max_rel_diff"],
        "ref_shape": summary["ref_shape"],
        "candidate_shape": summary["candidate_shape"],
        "ref_dtype": summary["ref_dtype"],
        "candidate_dtype": summary["candidate_dtype"],
        "shape_mismatches": summary["shape_mismatches"],
        "dtype_mismatches": summary["dtype_mismatches"],
        "non_finite": summary["non_finite"],
        "checks": checks,
    }


def _fmt_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == 0.0:
        return "0"
    if abs(value) < 1e-3 or abs(value) >= 1e4:
        return f"{value:.3e}"
    return f"{value:.6g}"


def _format_section_lines(title: str, data: dict[str, Any], indent: str = "") -> list[str]:
    status = "PASS" if data["passed"] else "FAIL"
    lines = [f"{indent}{title}: {status} ({data['steps']} steps)"]
    if data.get("error"):
        lines.append(f"{indent}  error: {data['error']}")
        return lines
    lines.append(
        f"{indent}  max_abs_diff={_fmt_metric(data['max_abs_diff'])}"
        + (
            f" (step {data['max_abs_diff_step']})"
            if data["max_abs_diff_step"] is not None
            else ""
        )
        + f", mean_abs_diff={_fmt_metric(data['mean_abs_diff'])}"
        + f", max_rel_diff={_fmt_metric(data['max_rel_diff'])}"
    )
    if data["ref_shape"] is not None or data["candidate_shape"] is not None:
        lines.append(
            f"{indent}  shape: ref={data['ref_shape']} candidate={data['candidate_shape']}"
            f" | dtype: ref={data['ref_dtype']} candidate={data['candidate_dtype']}"
        )
    if data["first_divergent_step"] is not None:
        lines.append(
            f"{indent}  first_divergent_step={data['first_divergent_step']}"
            f" ({data['first_divergence_reason']}),"
            f" divergent_steps={data['divergent_steps']}/{data['steps']}"
        )
    if data["shape_mismatches"]:
        first = data["shape_mismatches"][0]
        lines.append(
            f"{indent}  shape_mismatches: {len(data['shape_mismatches'])} step(s)"
            f" (first at step {first['step']}: {first['ref_shape']} vs {first['candidate_shape']})"
        )
    if data["dtype_mismatches"]:
        first = data["dtype_mismatches"][0]
        lines.append(
            f"{indent}  dtype_mismatches: {len(data['dtype_mismatches'])} step(s)"
            f" (first at step {first['step']}: {first['ref_dtype']} vs {first['candidate_dtype']})"
        )
    if data["non_finite"]:
        first = data["non_finite"][0]
        lines.append(
            f"{indent}  non_finite: {len(data['non_finite'])} step(s)"
            f" (first at step {first['step']}: ref={first['ref_non_finite']},"
            f" candidate={first['candidate_non_finite']})"
        )
    return lines


def format_parity_report(report: dict[str, Any]) -> str:
    """Format a :func:`check_runner_parity` result dict as readable terminal text."""
    status = "PASS" if report["passed"] else "FAIL"
    header = (
        f"Runner parity: {status} — {report['ref']} vs {report['candidate']} "
        f"({report['steps']} steps, atol={_fmt_metric(report['atol'])}, "
        f"rtol={_fmt_metric(report['rtol'])}"
        + (", strict_dtype" if report.get("strict_dtype") else "")
        + ")"
    )
    lines = [header]
    lines.extend(_format_section_lines("Single-step", report, indent="  "))
    for key, label in (
        ("batched", "Single-step vs batched"),
        ("same_input", "Single-step vs same_input_actions"),
    ):
        sub = report.get("checks", {}).get(key)
        if sub is not None:
            lines.extend(_format_section_lines(label, sub, indent="  "))
    return "\n".join(lines)


def synthetic_observations(
    obs_dim: int,
    steps: int = 16,
    *,
    seed: int = 0,
    dtype: str | None = None,
) -> list[Any]:
    """Generate a deterministic synthetic observation sequence without external deps."""
    if isinstance(obs_dim, bool) or not isinstance(obs_dim, int) or obs_dim < 0:
        raise ValueError(f"obs_dim must be a non-negative integer, got {obs_dim!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    rng = random.Random(seed)
    if obs_dim == 0:
        rows: list[Any] = [rng.gauss(0.0, 1.0) for _ in range(steps)]
    else:
        rows = [[rng.gauss(0.0, 1.0) for _ in range(obs_dim)] for _ in range(steps)]
    if dtype is not None:
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                "Setting obs dtype requires numpy. Install with: pip install 'policydiff[analysis]'"
            ) from exc
        arr = np.asarray(rows, dtype=np.dtype(dtype))
        return list(arr)
    return rows


def _extract_episode_observations(ep: dict[str, Any], run_index: int) -> list[list[float]]:
    runs = ep.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Recording has no runs")
    if run_index < 0 or run_index >= len(runs):
        raise ValueError(
            f"run index {run_index} out of range for recording with {len(runs)} run(s)"
        )
    frames = runs[run_index].get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Selected run has no frames")
    if "signals" in ep:
        signals = ep["signals"]
        if not isinstance(signals, list) or not signals or not isinstance(signals[0], list):
            raise ValueError("Invalid signals schema in recording")
        width = len(signals[0])
        if width == 0:
            raise ValueError("Recording has no state/observation signals")
        return [[float(row[k]) for k in range(1, 1 + width)] for row in frames]
    # Hopper demo format: columns 1..11 (velocities at indices 6..11 clipped to +-10).
    out: list[list[float]] = []
    for row in frames:
        if len(row) < 12:
            raise ValueError("Recording frame has fewer than 11 observation columns")
        obs = [
            float(min(10.0, max(-10.0, row[k])) if k >= 6 else row[k])
            for k in range(1, 12)
        ]
        out.append(obs)
    return out


def load_observations(
    source: str | os.PathLike[str] | Run,
    *,
    steps: int | None = None,
    episode_index: int = 0,
    run_index: int = 0,
) -> list[Any]:
    """Load observations from a PolicyDiff Run, JSON/JSON.GZ recording, or .npy/.npz file."""
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 1):
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    if isinstance(source, Run):
        obs = _normalize_observations(source)
        return obs[:steps] if steps is not None else obs

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Missing observation file: {path}")

    suffix = path.suffix.lower()
    if suffix in (".npy", ".npz"):
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                f"Loading {suffix} observations requires numpy. "
                "Install with: pip install 'policydiff[analysis]'"
            ) from exc
        if suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
        else:
            with np.load(path, allow_pickle=False) as archive:
                keys = list(archive.files)
                if not keys:
                    raise ValueError(f"NPZ archive {path} contains no arrays")
                selected_key = next(
                    (k for k in ("observations", "obs") if k in archive),
                    keys[0] if len(keys) == 1 else None,
                )
                if selected_key is None:
                    raise ValueError(
                        f"NPZ archive {path} has multiple arrays ({', '.join(keys)}); "
                        "store observations under 'observations' or 'obs'"
                    )
                arr = archive[selected_key]
        if arr.ndim == 0 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty observation sequence in {path}, got shape {arr.shape}")
        obs = list(arr[:steps] if steps is not None else arr)
        return obs

    data = read_json(path)
    if isinstance(data, dict) and "runs" in data:
        if episode_index != 0:
            raise ValueError(f"episode index {episode_index} out of range for single-episode recording")
        obs = _extract_episode_observations(data, run_index)
    elif isinstance(data, list) and data and isinstance(data[0], dict) and "runs" in data[0]:
        if episode_index < 0 or episode_index >= len(data):
            raise ValueError(
                f"episode index {episode_index} out of range for {len(data)} episode(s)"
            )
        obs = _extract_episode_observations(data[episode_index], run_index)
    elif isinstance(data, list) and data:
        obs = data
    else:
        raise ValueError(
            f"Unsupported observation JSON structure in {path}; "
            "expected a PolicyDiff recording or non-empty JSON list of observations"
        )
    return obs[:steps] if steps is not None else obs


def _parse_extra_inputs(items: list[str] | None) -> dict[str, Any] | None:
    if not items:
        return None
    out: dict[str, Any] = {}
    for item in items:
        name, sep, raw_val = item.partition("=")
        if not sep or not name:
            raise ValueError(f"Expected NAME=JSON for extra input, got {item!r}")
        try:
            out[name] = json.loads(raw_val)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON value for extra input {name!r}: {exc}") from exc
    return out


def _is_python_spec(spec: str) -> bool:
    if spec.startswith("py:"):
        return True
    if ":" not in spec:
        return False
    # Exclude Windows drive paths like C:\foo.onnx
    prefix, _, _ = spec.partition(":")
    if len(prefix) == 1 and prefix.isalpha():
        return False
    return not Path(spec).exists()


def _load_python_runner(spec: str) -> PolicyRunner:
    body = spec[3:] if spec.startswith("py:") else spec
    module_name, sep, attr_path = body.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(
            f"Invalid Python runner spec {spec!r}; expected 'module.path:symbol'"
        )
    try:
        obj: Any = importlib.import_module(module_name)
    except ModuleNotFoundError:
        cwd = os.getcwd()
        if any(p in ("", cwd) for p in sys.path):
            raise ValueError(f"Cannot import Python module {module_name!r}") from None
        sys.path.insert(0, cwd)
        try:
            obj = importlib.import_module(module_name)
        except Exception as exc:
            raise ValueError(f"Cannot import Python module {module_name!r}: {exc}") from exc
        finally:
            if sys.path and sys.path[0] == cwd:
                sys.path.pop(0)
    except Exception as exc:
        raise ValueError(f"Cannot import Python module {module_name!r}: {exc}") from exc
    for part in attr_path.split("."):
        if not hasattr(obj, part):
            raise ValueError(f"Module {module_name!r} has no attribute {attr_path!r}")
        obj = getattr(obj, part)
    return as_runner(obj, name=spec)


def load_runner(
    spec: str | os.PathLike[str],
    *,
    allow_torchscript: bool = False,
    input_name: str | None = None,
    output_name: str | None = None,
    extra_inputs: dict[str, Any] | None = None,
    algo: str | None = None,
) -> PolicyRunner:
    """Resolve a CLI runner spec (ONNX, TorchScript, SB3, Hopper, or module:attr)."""
    text = str(spec)
    lower = text.lower()
    if lower in ("hopper:sac", "hopper:td3"):
        actor = lower.split(":", 1)[1]
        return HopperActorRunner(actor)

    if _is_python_spec(text):
        return _load_python_runner(text)

    path = Path(text)
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path}")

    ext = path.suffix.lower()
    if ext == ".onnx":
        return OnnxRunner(
            path,
            input_name=input_name,
            output_name=output_name,
            extra_inputs=extra_inputs,
        )

    if is_torchscript(path):
        from .adapters import TorchScriptRunner

        return TorchScriptRunner(path, allow_torchscript=allow_torchscript)

    if ext == ".zip":
        if not algo:
            raise ValueError(
                f"Specify --algo / --ref-algo / --candidate-algo ('ppo', 'sac', or 'td3') "
                f"to load SB3 checkpoint {path.name}"
            )
        return SB3Runner.load(path, algo)

    if ext in (".pt", ".pth"):
        raise ValueError(
            f"{path.name} is not a TorchScript archive. "
            "Export as TorchScript (with --allow-torchscript) or ONNX, "
            "or pass a Python runner as 'module:symbol'."
        )

    raise ValueError(
        f"Unsupported runner specification {text!r}. "
        "Pass an .onnx model, TorchScript archive, SB3 .zip checkpoint, "
        "'hopper:sac'/'hopper:td3', or 'module:symbol'."
    )


def _infer_obs_dim(runner: Any) -> int | None:
    if isinstance(runner, OnnxRunner):
        shape = runner.input_shape
        if shape is None:
            return None
        if len(shape) == 0:
            # OnnxRunner scalar inputs accept (1,) single-step and (batch, 1) batches.
            return 1
        last = shape[-1]
        if isinstance(last, int) and last > 0:
            return last
    if isinstance(runner, HopperActorRunner):
        return 11
    return None


def register(cmd: Any) -> None:
    p = cmd.add_parser(
        "parity",
        help="Check inference parity between a reference and candidate policy runner",
    )
    p.add_argument(
        "ref",
        help="Reference runner (.onnx, TorchScript .pt, SB3 .zip, hopper:sac|td3, or module:symbol)",
    )
    p.add_argument(
        "candidate",
        nargs="?",
        help="Candidate runner (omit with --check-batched or --check-same-input for a self-check)",
    )
    p.add_argument(
        "--obs",
        "--observations",
        dest="obs",
        type=Path,
        help="Recorded trace (.json, .json.gz, .npy, .npz) or JSON array of observations",
    )
    p.add_argument(
        "--episode",
        type=int,
        default=0,
        help="Episode index when --obs is a multi-episode recording (default: 0)",
    )
    p.add_argument(
        "--run",
        type=int,
        default=0,
        help="Run index when --obs is a paired recording (default: 0)",
    )
    p.add_argument(
        "--obs-dim",
        type=int,
        help="Synthetic observation dimension (auto-inferred from ONNX when omitted)",
    )
    p.add_argument(
        "--steps",
        type=int,
        help="Number of synthetic steps (default: 16), or max steps to read from --obs",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for synthetic observations and runner reset() (default: 0)",
    )
    p.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance (default: 1e-5)",
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance (default: 1e-4)",
    )
    p.add_argument(
        "--strict-dtype",
        action="store_true",
        help="Fail parity when output dtypes differ",
    )
    p.add_argument(
        "--check-batched",
        action="store_true",
        help="Also verify candidate single-step vs batched consistency",
    )
    p.add_argument(
        "--check-same-input",
        action="store_true",
        help="Also verify candidate single-step vs same_input_actions consistency",
    )
    p.add_argument(
        "--allow-torchscript",
        action="store_true",
        help="Load trusted TorchScript archives (executes archive code)",
    )
    p.add_argument("--input-name", help="ONNX primary input name (both runners)")
    p.add_argument("--output-name", help="ONNX primary output name (both runners)")
    p.add_argument("--ref-input-name", help="ONNX primary input name for ref")
    p.add_argument("--ref-output-name", help="ONNX primary output name for ref")
    p.add_argument("--candidate-input-name", help="ONNX primary input name for candidate")
    p.add_argument("--candidate-output-name", help="ONNX primary output name for candidate")
    p.add_argument(
        "--extra-input",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="Extra ONNX input for both runners (repeatable)",
    )
    p.add_argument(
        "--ref-extra-input",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="Extra ONNX input for ref (repeatable)",
    )
    p.add_argument(
        "--candidate-extra-input",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="Extra ONNX input for candidate (repeatable)",
    )
    p.add_argument("--algo", choices=["ppo", "sac", "td3"], help="SB3 algorithm (both runners)")
    p.add_argument("--ref-algo", choices=["ppo", "sac", "td3"], help="SB3 algorithm for ref")
    p.add_argument(
        "--candidate-algo", choices=["ppo", "sac", "td3"], help="SB3 algorithm for candidate"
    )
    p.add_argument("--json", action="store_true", help="Machine-readable JSON output")


def run(args: Any) -> int:
    if args.candidate is None and not (args.check_batched or args.check_same_input):
        raise ValueError(
            "Provide a candidate runner, or pass --check-batched / --check-same-input "
            "for a single-runner self-check"
        )

    shared_extra = _parse_extra_inputs(args.extra_input) or {}
    ref_extra = {**shared_extra, **(_parse_extra_inputs(args.ref_extra_input) or {})} or None
    cand_extra = (
        {**shared_extra, **(_parse_extra_inputs(args.candidate_extra_input) or {})} or None
    )

    ref_runner = load_runner(
        args.ref,
        allow_torchscript=args.allow_torchscript,
        input_name=args.ref_input_name or args.input_name,
        output_name=args.ref_output_name or args.output_name,
        extra_inputs=ref_extra,
        algo=args.ref_algo or args.algo,
    )
    if args.candidate is None:
        cand_runner = ref_runner
    else:
        cand_runner = load_runner(
            args.candidate,
            allow_torchscript=args.allow_torchscript,
            input_name=args.candidate_input_name or args.input_name,
            output_name=args.candidate_output_name or args.output_name,
            extra_inputs=cand_extra,
            algo=args.candidate_algo or args.algo,
        )

    if args.obs is not None:
        if args.obs_dim is not None:
            raise ValueError("Pass either --obs or --obs-dim, not both")
        observations = load_observations(
            args.obs,
            steps=args.steps,
            episode_index=args.episode,
            run_index=args.run,
        )
    else:
        obs_dim = args.obs_dim
        if obs_dim is None:
            obs_dim = _infer_obs_dim(ref_runner)
        if obs_dim is None:
            obs_dim = _infer_obs_dim(cand_runner)
        if obs_dim is None:
            raise ValueError(
                "Cannot infer observation dimension; pass --obs PATH or --obs-dim N"
            )
        steps = 16 if args.steps is None else args.steps
        observations = synthetic_observations(obs_dim, steps=steps, seed=args.seed)

    result = check_runner_parity(
        ref_runner,
        cand_runner,
        observations,
        atol=args.atol,
        rtol=args.rtol,
        seed=args.seed,
        strict_dtype=args.strict_dtype,
        check_batched=args.check_batched,
        check_same_input=args.check_same_input,
    )
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(format_parity_report(result))
    return 0 if result["passed"] else 1
