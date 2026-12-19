"""Load RLDS and Open X-Embodiment episodes from TFDS datasets, fixtures, or iterables.

Supports three input forms without adding base-install dependencies:

- **TFDS datasets**: a local builder directory containing ``dataset_info.json`` /
  ``features.json`` (including versioned subdirectories such as ``1.0.0/``) or a
  registered TFDS dataset name. Requires the optional ``rlds`` extra
  (``pip install 'policydiff[rlds]'``).
- **Local JSON / JSONL fixtures**: ``{"steps": [...]}``, ``{"episodes": [...]}``,
  a list of episode objects, a list of step dicts, or JSONL containing one episode
  or step per line.
- **Direct Python iterables**: pass RLDS step dicts to :func:`rlds_from_steps` or
  episode objects / step iterables to :func:`rlds`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import io
import json
import math
import operator
from pathlib import Path
import re
from typing import Any
import warnings

from .recorder import Run

DEFAULT_DT = 0.1
_DEFAULT_IMAGE_KEYS = (
    "image",
    "rgb",
    "wrist_image",
    "agentview_image",
    "front_image",
    "image_0",
    "primary",
)
_METADATA_SKIP_KEYS = frozenset({"language_instruction", "language_embedding", "instruction"})
_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _require_tfds():
    from .adapters import MissingExtraError

    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise MissingExtraError("rlds", "RLDS / TFDS dataset loading") from exc
    return tfds


def _try_numpy():
    try:
        import numpy as np
    except ImportError:
        return None
    return np


def _unwrap_value(value: Any) -> Any:
    """Convert TensorFlow / JAX / array-like wrappers to numpy or Python objects."""
    if hasattr(value, "numpy") and callable(value.numpy):
        try:
            value = value.numpy()
        except Exception:
            pass
    elif hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
        if hasattr(value, "cpu") and callable(value.cpu):
            value = value.cpu()
    return value


def _to_python_scalar(value: Any) -> Any:
    value = _unwrap_value(value)
    if hasattr(value, "item") and callable(value.item):
        shape = getattr(value, "shape", ())
        if shape == () or getattr(value, "size", None) == 1:
            return value.item()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _to_python_scalar(value[0])
    return value


def _to_bool(value: Any) -> bool:
    if value is None:
        return False
    raw = _to_python_scalar(value)
    return bool(raw)


def _validate_positive(value: Any, label: str) -> float:
    raw = _to_python_scalar(value)
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a positive finite number, got {raw!r}")
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number, got {raw!r}") from exc
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{label} must be a positive finite number, got {raw!r}")
    return num


def _validate_finite(value: Any, label: str, step_idx: int) -> float:
    raw = _to_python_scalar(value)
    if isinstance(raw, bool) or raw is None or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(
            f"Expected finite numeric value for {label} at step {step_idx}, got {raw!r}"
        )
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected finite numeric value for {label} at step {step_idx}, got {raw!r}"
        ) from exc
    if not math.isfinite(num):
        raise ValueError(
            f"Non-finite value {num!r} for {label} at step {step_idx}; "
            "remove or interpolate NaN/Inf before ingestion"
        )
    return num


def _dt_from_metadata(*sources: Mapping[str, Any] | None) -> float | None:
    for meta in sources:
        if not isinstance(meta, Mapping):
            continue
        containers: list[Mapping[str, Any]] = [meta]
        nested_meta = meta.get("metadata")
        if isinstance(nested_meta, Mapping):
            containers.append(nested_meta)
        ep_meta = meta.get("episode_metadata")
        if isinstance(ep_meta, Mapping):
            containers.append(ep_meta)
        for container in containers:
            if container.get("dt") is not None:
                return _validate_positive(container["dt"], "dt")
            if container.get("control_freq") is not None:
                return 1.0 / _validate_positive(container["control_freq"], "control_freq")
            if container.get("fps") is not None:
                return 1.0 / _validate_positive(container["fps"], "fps")
    return None


def _resolve_dt(
    dt: float | None,
    fps: float | None,
    *metadata_sources: Mapping[str, Any] | None,
) -> float:
    if dt is not None and fps is not None:
        raise ValueError("Pass either 'dt' or 'fps', not both")
    if dt is not None:
        return _validate_positive(dt, "dt")
    if fps is not None:
        return 1.0 / _validate_positive(fps, "fps")
    inferred = _dt_from_metadata(*metadata_sources)
    if inferred is not None:
        return inferred
    warnings.warn(
        f"RLDS metadata has no dt, control_freq or fps; assuming dt={DEFAULT_DT:g} s. "
        "Pass dt= or fps= with the dataset's real control rate.",
        stacklevel=3,
    )
    return DEFAULT_DT


def _validate_image_size(image_size: Any) -> int:
    if isinstance(image_size, bool):
        raise ValueError(f"image_size must be a non-negative integer, got {image_size!r}")
    try:
        size = operator.index(image_size)
    except TypeError as exc:
        raise ValueError(
            f"image_size must be a non-negative integer, got {image_size!r}"
        ) from exc
    if size < 0:
        raise ValueError(f"image_size must be non-negative, got {size}")
    return size


def _parse_episode_index(episode: Any) -> int:
    if isinstance(episode, bool):
        raise ValueError(f"Expected non-negative integer episode index, got {episode!r}")
    if isinstance(episode, str):
        stripped = episode.strip()
        if not stripped:
            raise ValueError(f"Invalid episode identifier: {episode!r}")
        if stripped.startswith("episode_"):
            stripped = stripped[len("episode_") :]
        try:
            idx = int(stripped)
        except ValueError as exc:
            raise ValueError(f"Invalid episode identifier: {episode!r}") from exc
    else:
        try:
            idx = operator.index(episode)
        except TypeError as exc:
            raise ValueError(
                f"Expected non-negative integer episode index, got {episode!r}"
            ) from exc
    if idx < 0:
        raise ValueError(f"Episode index must be non-negative, got {idx}")
    return idx


def _natural_key(path: Path):
    return tuple(
        (0, int(tok), "") if tok.isdigit() else (1, 0, tok)
        for tok in re.split(r"(\d+)", str(path))
    )


def _find_tfds_builder_dir(path: Path) -> Path | None:
    """Return the TFDS builder directory containing dataset_info.json/features.json, if any."""
    if not path.is_dir():
        return None
    if (path / "dataset_info.json").is_file() or (path / "features.json").is_file():
        return path
    candidates: list[Path] = []
    try:
        for child in path.iterdir():
            if child.is_dir() and (
                (child / "dataset_info.json").is_file()
                or (child / "features.json").is_file()
            ):
                candidates.append(child)
    except OSError:
        return None
    if candidates:
        return sorted(candidates, key=_natural_key)[-1]
    return None


def _is_string_or_bytes(value: Any) -> bool:
    return isinstance(value, (str, bytes, bytearray, memoryview))


def _array_shape(value: Any) -> tuple[int, ...] | None:
    """Determine array shape for numpy-like arrays or rectangular nested Python lists."""
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return tuple(int(d) for d in shape)
        except (TypeError, ValueError):
            pass
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        inner = _array_shape(value[0])
        if inner is None:
            return (len(value),)
        return (len(value), *inner)
    return None


def _is_image_like(value: Any, key_name: str | None = None) -> bool:
    """Return True if value looks like an image tensor or encoded image bytes."""
    raw = _unwrap_value(value)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        return data.startswith(_JPEG_MAGIC) or data.startswith(_PNG_MAGIC)
    if isinstance(raw, str) or raw is None:
        return False
    shape = _array_shape(raw)
    if shape is None:
        return False
    if len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] in (1, 3, 4):
        return True
    if len(shape) >= 3:
        return False
    if len(shape) == 2 and key_name:
        lower = key_name.lower()
        if any(tok in lower for tok in ("image", "rgb", "img", "depth")):
            return True
    return False


def _is_numeric_scalar_dtype(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        kind = getattr(dtype, "kind", None)
        if kind is not None:
            return kind in ("f", "i", "u")
        # TensorFlow DType objects expose is_floating / is_integer / is_bool
        if getattr(dtype, "is_floating", False) or getattr(dtype, "is_integer", False):
            return True
        if getattr(dtype, "is_bool", False):
            return False
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float))


def _flatten_numeric(
    value: Any,
    prefix: str,
    out: dict[str, float],
    step_idx: int,
    *,
    skip_metadata: bool = False,
) -> None:
    """Recursively flatten a numeric mapping, vector, or scalar into signal names."""
    raw = _unwrap_value(value)
    if raw is None or isinstance(raw, (str, bytes, bytearray, memoryview, bool)):
        return

    if isinstance(raw, Mapping):
        for key in sorted(raw.keys(), key=str):
            key_str = str(key)
            if skip_metadata and key_str in _METADATA_SKIP_KEYS:
                continue
            child = raw[key]
            child_prefix = f"{prefix}.{key_str}" if prefix else key_str
            _flatten_numeric(
                child, child_prefix, out, step_idx, skip_metadata=skip_metadata
            )
        return

    shape = _array_shape(raw)
    if shape is not None:
        # Skip 3D+ tensors (camera images, point clouds, video buffers).
        if len(shape) >= 3:
            return
        # Skip 2D tensors whose key clearly denotes image / depth frames.
        leaf = prefix.rsplit(".", 1)[-1].lower() if prefix else ""
        if len(shape) == 2 and any(tok in leaf for tok in ("image", "rgb", "img", "depth")):
            return
        if len(shape) == 0:
            if not _is_numeric_scalar_dtype(raw):
                return
            out[prefix] = _validate_finite(raw, prefix, step_idx)
            return

        # Convert array / nested list to flat Python sequence
        dtype = getattr(raw, "dtype", None)
        if dtype is not None:
            kind = getattr(dtype, "kind", None)
            if kind is not None and kind not in ("f", "i", "u"):
                return
            if kind is None and not (
                getattr(dtype, "is_floating", False)
                or getattr(dtype, "is_integer", False)
            ):
                return
        items = raw.tolist() if hasattr(raw, "tolist") else raw
        flat: list[Any] = []

        def _collect(seq: Any) -> bool:
            seq = _unwrap_value(seq)
            if isinstance(seq, (list, tuple)):
                for elem in seq:
                    if not _collect(elem):
                        return False
                return True
            if hasattr(seq, "item") and callable(seq.item) and (
                getattr(seq, "shape", ()) == () or getattr(seq, "size", None) == 1
            ):
                seq = seq.item()
            if seq is None or isinstance(seq, (str, bytes, bytearray, bool)):
                return False
            if isinstance(seq, (int, float)):
                flat.append(seq)
                return True
            return False

        if not _collect(items) or not flat:
            return
        for i, item in enumerate(flat):
            sig_name = f"{prefix}[{i}]"
            out[sig_name] = _validate_finite(item, sig_name, step_idx)
        return

    # Scalar leaf
    if not _is_numeric_scalar_dtype(raw):
        return
    out[prefix] = _validate_finite(raw, prefix, step_idx)


def _select_keys(
    flat: dict[str, float],
    keys: Sequence[str] | None,
    root_prefix: str,
    label: str,
) -> dict[str, float]:
    """Filter flattened signals using optional state_keys / action_keys selectors."""
    if keys is None:
        return flat
    if isinstance(keys, str):
        selector_list = [keys]
    else:
        selector_list = list(keys)
    if not selector_list or any(not isinstance(k, str) or not k.strip() for k in selector_list):
        raise ValueError(f"{label} must be a non-empty string or sequence of strings")

    selected: dict[str, float] = {}
    for raw_key in selector_list:
        key = raw_key.strip()
        candidates = [key]
        if root_prefix and not key.startswith(f"{root_prefix}."):
            candidates.append(f"{root_prefix}.{key}")

        matched: dict[str, float] = {}
        for cand in candidates:
            if cand in flat:
                matched[cand] = flat[cand]
                break
            prefix_dot = f"{cand}."
            prefix_bracket = f"{cand}["
            for sig_name, val in flat.items():
                if sig_name.startswith(prefix_dot) or sig_name.startswith(prefix_bracket):
                    matched[sig_name] = val
            if matched:
                break

        if not matched:
            available = ", ".join(list(flat.keys())[:10])
            raise ValueError(
                f"Unknown {label} selector {raw_key!r}; available signals: {available}"
            )
        for sig_name, val in matched.items():
            selected[sig_name] = val
    return selected


def _lookup_nested(mapping: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Look up a direct or dot-separated key inside a mapping."""
    if path in mapping:
        return True, mapping[path]
    if "." in path:
        parts = path.split(".")
        cur: Any = mapping
        for part in parts:
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return False, None
        return True, cur
    return False, None


def _find_image_in_observation(
    observation: Any,
    image_key: str | None,
) -> Any:
    """Locate a camera image inside step['observation']."""
    obs = _unwrap_value(observation)
    if not isinstance(obs, Mapping):
        return None

    if image_key is not None:
        key = image_key.strip()
        if not key:
            raise ValueError("image_key must be a non-empty string or None")
        if key.startswith("observation."):
            key = key[len("observation.") :]
        found, val = _lookup_nested(obs, key)
        if found:
            return val
        return None

    for candidate in _DEFAULT_IMAGE_KEYS:
        if candidate in obs and _is_image_like(obs[candidate], candidate):
            return obs[candidate]
    for k in sorted(obs.keys(), key=str):
        k_str = str(k)
        v = obs[k]
        if isinstance(v, Mapping):
            nested = _find_image_in_observation(v, None)
            if nested is not None:
                return nested
        elif _is_image_like(v, k_str) and any(
            tok in k_str.lower() for tok in ("image", "rgb", "img")
        ):
            return v
    return None


def _encode_image_jpeg(value: Any, image_size: int) -> bytes | None:
    """Convert an image tensor/array/bytes to downscaled JPEG bytes using lazy PIL."""
    if value is None or image_size == 0:
        return None
    raw = _unwrap_value(value)
    if raw is None:
        return None

    # Encoded image bytes (JPEG / PNG)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        if not data:
            return None
        try:
            from PIL import Image
        except ImportError:
            if data.startswith(_JPEG_MAGIC):
                return data
            raise ValueError(
                "Encoding RLDS camera images requires Pillow. "
                "Install with: pip install 'pillow' or pass image_size=0 to skip images"
            )
        with Image.open(io.BytesIO(data)) as img:
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            elif img.mode == "L":
                img = img.convert("RGB")
            if max(img.size) > image_size or not data.startswith(_JPEG_MAGIC):
                img.thumbnail((image_size, image_size))
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=80)
                return buf.getvalue()
            return data

    shape = _array_shape(raw)
    if shape is None or len(shape) not in (2, 3):
        return None
    if len(shape) == 3 and shape[2] not in (1, 3, 4):
        return None

    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError(
            "Encoding RLDS camera images requires Pillow. "
            "Install with: pip install 'pillow' or pass image_size=0 to skip images"
        ) from exc

    np = _try_numpy()
    if np is not None:
        arr = np.asarray(raw)
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                max_val = float(np.nanmax(arr)) if arr.size else 0.0
                if max_val <= 1.0:
                    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        img = Image.fromarray(arr)
    else:
        # Pure-Python fallback for nested uint8 lists when numpy isn't installed
        height = shape[0]
        width = shape[1]
        channels = shape[2] if len(shape) == 3 else 1
        flat_bytes = bytearray()
        if channels == 1:
            for row in raw:
                for px in row:
                    val = px[0] if isinstance(px, (list, tuple)) else px
                    if isinstance(val, float) and val <= 1.0:
                        val = int(round(val * 255.0))
                    flat_bytes.append(max(0, min(255, int(val))))
            img = Image.frombytes("L", (width, height), bytes(flat_bytes))
        else:
            for row in raw:
                for px in row:
                    for ch in range(channels):
                        val = px[ch]
                        if isinstance(val, float) and val <= 1.0:
                            val = int(round(val * 255.0))
                        flat_bytes.append(max(0, min(255, int(val))))
            mode = "RGB" if channels == 3 else "RGBA"
            img = Image.frombytes(mode, (width, height), bytes(flat_bytes))

    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((image_size, image_size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _extract_step_list(episode_obj: Any) -> tuple[Iterable[Mapping[str, Any]], dict[str, Any]]:
    """Extract (steps_iterable, episode_metadata) from a TFDS/JSON/Python episode."""
    if isinstance(episode_obj, Mapping):
        if "steps" not in episode_obj:
            raise ValueError("RLDS episode mapping must contain a 'steps' key")
        steps = episode_obj["steps"]
        meta = {
            k: v
            for k, v in episode_obj.items()
            if k != "steps"
        }
        return _as_step_iterable(steps), meta
    return _as_step_iterable(episode_obj), {}


def _as_step_iterable(steps: Any) -> Iterable[Mapping[str, Any]]:
    if hasattr(steps, "as_numpy_iterator") and callable(steps.as_numpy_iterator):
        return steps.as_numpy_iterator()
    return steps


def _as_episode_iterable(dataset: Any) -> Iterable[Any]:
    if hasattr(dataset, "as_numpy_iterator") and callable(dataset.as_numpy_iterator):
        return dataset.as_numpy_iterator()
    return dataset


def _looks_like_step_dict(obj: Any) -> bool:
    return isinstance(obj, Mapping) and ("observation" in obj or "action" in obj)


def _looks_like_episode_dict(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    steps = obj.get("steps")
    if not isinstance(steps, list):
        return False
    if not steps:
        return True
    return _looks_like_step_dict(steps[0])


def _looks_like_rlds_json(data: Any) -> bool:
    # Exclude PolicyDiff native episode format (contains seed, dt, runs).
    if isinstance(data, Mapping):
        if {"seed", "dt", "runs"}.issubset(data.keys()):
            return False
        if _looks_like_episode_dict(data):
            return True
        episodes = data.get("episodes")
        if isinstance(episodes, list) and episodes and all(
            _looks_like_episode_dict(ep) for ep in episodes
        ):
            return True
        return False
    if isinstance(data, list) and data:
        if all(_looks_like_episode_dict(ep) for ep in data):
            return True
        # Distinguish from native episodes
        if isinstance(data[0], Mapping) and {"seed", "dt", "runs"}.issubset(data[0].keys()):
            return False
        if all(_looks_like_step_dict(step) for step in data):
            return True
    return False


def _read_rlds_json_file(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read episodes and top-level metadata from a local JSON / JSONL RLDS fixture."""
    text = path.read_text(encoding="utf8")
    ext = path.suffix.lower()
    if ext == ".jsonl":
        records: list[Any] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{lineno}: {exc}") from exc
        if not records:
            raise ValueError(f"Empty RLDS JSONL file: {path}")
        if all(_looks_like_episode_dict(r) for r in records):
            return records, {}
        if all(_looks_like_step_dict(r) for r in records):
            return [{"steps": records}], {}
        raise ValueError(
            f"Unrecognized RLDS JSONL layout in {path}: expected episode or step objects"
        )

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if isinstance(data, Mapping):
        if _looks_like_episode_dict(data):
            return [dict(data)], {}
        if isinstance(data.get("episodes"), list):
            top_meta = {k: v for k, v in data.items() if k != "episodes"}
            episodes = data["episodes"]
            if not episodes:
                raise ValueError(f"RLDS fixture {path} contains no episodes")
            if not all(_looks_like_episode_dict(ep) for ep in episodes):
                raise ValueError(
                    f"Invalid RLDS episodes in {path}: each item must have a 'steps' list"
                )
            return list(episodes), top_meta
        raise ValueError(
            f"Unrecognized RLDS JSON layout in {path}: expected 'steps' or 'episodes'"
        )

    if isinstance(data, list):
        if not data:
            raise ValueError(f"RLDS fixture {path} contains no episodes")
        if all(_looks_like_episode_dict(ep) for ep in data):
            return list(data), {}
        if all(_looks_like_step_dict(step) for step in data):
            return [{"steps": data}], {}
        raise ValueError(
            f"Unrecognized RLDS JSON layout in {path}: expected episode or step objects"
        )

    raise ValueError(f"Unrecognized RLDS JSON layout in {path}")


def _read_tfds_info_metadata(builder_dir: Path) -> dict[str, Any]:
    info_path = builder_dir / "dataset_info.json"
    if not info_path.is_file():
        return {}
    try:
        data = json.loads(info_path.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _open_tfds_dataset(
    source: str | Path,
    *,
    split: str = "train",
    data_dir: str | Path | None = None,
    download: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Open a TFDS dataset from a local builder directory or registered dataset name."""
    tfds = _require_tfds()
    if isinstance(source, Path) or (
        isinstance(source, str) and Path(source).exists()
    ):
        p = Path(source)
        builder_dir = _find_tfds_builder_dir(p)
        if builder_dir is None:
            raise ValueError(
                f"Directory {p} does not look like a TFDS dataset "
                "(missing dataset_info.json / features.json)"
            )
        meta = _read_tfds_info_metadata(builder_dir)
        builder = tfds.builder_from_directory(builder_dir=str(builder_dir))
        ds = builder.as_dataset(split=split)
        return ds, meta

    name = str(source)
    load_kwargs: dict[str, Any] = {"split": split}
    if data_dir is not None:
        load_kwargs["data_dir"] = str(data_dir)
    # Open X-Embodiment datasets can be hundreds of GB; never download implicitly.
    load_kwargs["download"] = bool(download)
    try:
        ds = tfds.load(name, **load_kwargs)
    except Exception as exc:
        if download:
            raise
        raise ValueError(
            f"TFDS dataset {name!r} is not prepared locally"
            + (f" in {data_dir}" if data_dir is not None else "")
            + f" ({exc}). Pass data_dir= pointing at a prepared copy, or download=True "
            "to let TFDS download and prepare it."
        ) from exc
    return ds, {"name": name}


def _is_local_path(source: Any) -> bool:
    return isinstance(source, Path) or (isinstance(source, str) and Path(source).exists())


def _is_dataset_name(source: Any) -> bool:
    return isinstance(source, str) and not Path(source).exists()


def _load_source_episodes(
    source: Any,
    *,
    split: str = "train",
    data_dir: str | Path | None = None,
    download: bool = False,
) -> tuple[Iterable[Any], dict[str, Any], str]:
    """Normalize a source into (episodes_iterable, metadata, task_label)."""
    if _is_local_path(source):
        p = Path(source)
        if p.is_file():
            if p.suffix.lower() in (".json", ".jsonl"):
                episodes, meta = _read_rlds_json_file(p)
                return episodes, meta, p.stem
            raise ValueError(
                f"Unsupported RLDS file format {p.suffix!r} for {p}; "
                "expected .json, .jsonl, or a TFDS directory"
            )
        if p.is_dir():
            ds, meta = _open_tfds_dataset(p, split=split, data_dir=data_dir)
            return _as_episode_iterable(ds), meta, str(meta.get("name") or p.name)
        raise FileNotFoundError(f"Missing RLDS source: {p}")

    if _is_dataset_name(source):
        ds, meta = _open_tfds_dataset(
            source, split=split, data_dir=data_dir, download=download
        )
        return _as_episode_iterable(ds), meta, str(source)

    if isinstance(source, Mapping):
        if "episodes" in source and isinstance(source["episodes"], Iterable):
            meta = {k: v for k, v in source.items() if k != "episodes"}
            return source["episodes"], meta, str(meta.get("name") or "RLDS")
        if "steps" in source:
            return [source], {}, "RLDS"
        raise ValueError(
            "RLDS mapping source must contain 'steps' (single episode) or 'episodes'"
        )

    if isinstance(source, Iterable) and not isinstance(source, (bytes, bytearray)):
        return source, {}, "RLDS"

    raise TypeError(
        f"Expected RLDS dataset path, TFDS name, episode iterable, or dict; got {type(source).__name__}"
    )


def rlds_from_steps(
    steps: Iterable[Mapping[str, Any]],
    name: str,
    *,
    dt: float | None = None,
    fps: float | None = None,
    origin: str = "Dataset",
    state_keys: Sequence[str] | None = None,
    action_keys: Sequence[str] | None = None,
    image_key: str | None = None,
    image_size: int = 224,
    mapping: Any = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Run, float]:
    """Convert an iterable of RLDS step dicts into ``(Run, dt)``.

    Flattens nested ``step["observation"]`` and ``step["action"]`` mappings,
    vectors, and scalars deterministically. Non-numeric metadata fields (such as
    ``language_instruction``) and 3D image tensors are excluded from state
    signals. Optional camera frames are extracted and downscaled to JPEG bytes
    when ``image_size > 0``.
    """
    from .adapters import load_mapping

    resolved_size = _validate_image_size(image_size)
    resolved_dt = _resolve_dt(dt, fps, metadata)
    field_mapping = load_mapping(mapping)

    run = Run(name, origin)
    outcome = "Recorded"
    step_count = 0

    for step_idx, raw_step in enumerate(_as_step_iterable(steps)):
        if not isinstance(raw_step, Mapping):
            raise ValueError(
                f"Expected RLDS step mapping at index {step_idx}, got {type(raw_step).__name__}"
            )
        if "observation" not in raw_step:
            raise ValueError(f"RLDS step {step_idx} is missing 'observation'")
        if "action" not in raw_step:
            raise ValueError(f"RLDS step {step_idx} is missing 'action'")

        is_first = _to_bool(raw_step.get("is_first"))
        if is_first and step_count > 0:
            # Stop before bleeding into the next concatenated episode.
            break

        raw_obs = raw_step["observation"]
        raw_action = raw_step["action"]

        flat_state: dict[str, float] = {}
        _flatten_numeric(raw_obs, "observation", flat_state, step_idx, skip_metadata=True)
        flat_action: dict[str, float] = {}
        _flatten_numeric(raw_action, "action", flat_action, step_idx, skip_metadata=False)

        state = _select_keys(flat_state, state_keys, "observation", "state_keys")
        action = _select_keys(flat_action, action_keys, "action", "action_keys")

        if not state:
            raise ValueError(f"No numeric observation signals found at RLDS step {step_idx}")
        if not action:
            raise ValueError(f"No numeric action signals found at RLDS step {step_idx}")

        if field_mapping is not None:
            combined = {**flat_state, **flat_action}
            if field_mapping.state is not None:
                state = _select_keys(combined, field_mapping.state, "observation", "mapping.state")
            if field_mapping.action is not None:
                action = _select_keys(combined, field_mapping.action, "action", "mapping.action")
            state, action = field_mapping.apply(state, action)

        raw_reward = raw_step.get("reward", 0.0)
        if raw_reward is None:
            reward = 0.0
        else:
            reward = _validate_finite(raw_reward, "reward", step_idx)

        jpeg = None
        if resolved_size > 0:
            img_val = _find_image_in_observation(raw_obs, image_key)
            if img_val is not None:
                jpeg = _encode_image_jpeg(img_val, resolved_size)

        run.log(state, action, reward=reward, jpeg=jpeg)
        step_count += 1

        is_terminal = _to_bool(raw_step.get("is_terminal"))
        is_last = _to_bool(raw_step.get("is_last"))
        if is_terminal:
            outcome = "Terminated"
            break
        if is_last:
            break

    if step_count == 0:
        raise ValueError("RLDS episode contains no steps")

    run.outcome = outcome
    return run, resolved_dt


def rlds_episodes(
    source: Any,
    *,
    split: str = "train",
    data_dir: str | Path | None = None,
    download: bool = False,
) -> list[Any]:
    """List episodes available in a TFDS dataset, local RLDS fixture, or iterable."""
    from .adapters import EpisodeRef

    episodes_iter, top_meta, task = _load_source_episodes(
        source, split=split, data_dir=data_dir, download=download
    )
    refs: list[EpisodeRef] = []
    for idx, ep_obj in enumerate(episodes_iter):
        steps, ep_meta = _extract_step_list(ep_obj)
        meta: dict[str, Any] = {
            "episode_index": idx,
            "split": split,
        }
        inferred_dt = _dt_from_metadata(ep_meta, top_meta)
        if inferred_dt is not None:
            meta["dt"] = inferred_dt
        if isinstance(steps, Sequence):
            meta["frames"] = len(steps)
        if "episode_metadata" in ep_meta and isinstance(ep_meta["episode_metadata"], Mapping):
            ep_file = ep_meta["episode_metadata"].get("file_path")
            if ep_file is not None:
                meta["file_path"] = str(_to_python_scalar(ep_file))
        refs.append(
            EpisodeRef(
                id=idx,
                task=task,
                seed=idx,
                name=f"episode_{idx}",
                source="Dataset",
                meta=meta,
            )
        )
    return refs


def rlds(
    source: Any,
    episode: int | str = 0,
    name: str = "RLDS",
    *,
    split: str = "train",
    data_dir: str | Path | None = None,
    download: bool = False,
    dt: float | None = None,
    fps: float | None = None,
    origin: str = "Dataset",
    state_keys: Sequence[str] | None = None,
    action_keys: Sequence[str] | None = None,
    image_key: str | None = None,
    image_size: int = 224,
    mapping: Any = None,
) -> tuple[Run, float]:
    """Read one RLDS / Open X-Embodiment episode into ``(Run, dt)``.

    ``source`` may be a TFDS dataset directory, a TFDS dataset name, a local
    ``.json`` / ``.jsonl`` RLDS fixture, or an iterable of episode objects /
    step-list iterables. A TFDS name is only read from an already prepared
    copy unless ``download=True``.
    """
    ep_idx = _parse_episode_index(episode)
    episodes_iter, top_meta, _task = _load_source_episodes(
        source, split=split, data_dir=data_dir, download=download
    )

    selected = None
    count = 0
    for idx, ep_obj in enumerate(episodes_iter):
        count = idx + 1
        if idx == ep_idx:
            selected = ep_obj
            break

    if selected is None:
        raise ValueError(
            f"Episode index {ep_idx} out of range (available episodes: {count})"
        )

    steps, ep_meta = _extract_step_list(selected)
    combined_meta = {**top_meta, **ep_meta}
    return rlds_from_steps(
        steps,
        name,
        dt=dt,
        fps=fps,
        origin=origin,
        state_keys=state_keys,
        action_keys=action_keys,
        image_key=image_key,
        image_size=image_size,
        mapping=mapping,
        metadata=combined_meta,
    )


class RldsAdapter:
    """Adapter for RLDS / Open X-Embodiment TFDS datasets and JSON/JSONL fixtures."""

    name: str = "rlds"
    extra: str | None = "rlds"

    def detect(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        if p.is_dir():
            return _find_tfds_builder_dir(p) is not None
        if not p.is_file():
            return False
        ext = p.suffix.lower()
        if ext == ".jsonl":
            try:
                with p.open("r", encoding="utf8") as fh:
                    for line in fh:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        obj = json.loads(stripped)
                        return _looks_like_episode_dict(obj) or _looks_like_step_dict(obj)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return False
            return False
        if ext == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return False
            return _looks_like_rlds_json(data)
        return False

    def episodes(
        self,
        path: str | Path,
        *,
        split: str = "train",
        data_dir: str | Path | None = None,
    ) -> list[Any]:
        return rlds_episodes(path, split=split, data_dir=data_dir)

    def list_episodes(
        self,
        path: str | Path,
        *,
        split: str = "train",
        data_dir: str | Path | None = None,
    ) -> list[Any]:
        return self.episodes(path, split=split, data_dir=data_dir)

    def load(
        self,
        path: str | Path,
        ref: Any,
        mapping: Any = None,
        *,
        split: str | None = None,
        data_dir: str | Path | None = None,
        dt: float | None = None,
        fps: float | None = None,
        state_keys: Sequence[str] | None = None,
        action_keys: Sequence[str] | None = None,
        image_key: str | None = None,
        image_size: int = 224,
    ) -> tuple[Run, float]:
        resolved_split = (
            split
            if split is not None
            else (ref.meta.get("split", "train") if hasattr(ref, "meta") else "train")
        )
        ep_id = (
            ref.meta.get("episode_index", ref.id)
            if hasattr(ref, "meta")
            else ref.id
        )
        run_name = (getattr(ref, "name", None) or f"episode_{ep_id}")
        origin = getattr(ref, "source", None) or "Dataset"
        return rlds(
            path,
            ep_id,
            run_name,
            split=resolved_split,
            data_dir=data_dir,
            dt=dt,
            fps=fps,
            origin=origin,
            state_keys=state_keys,
            action_keys=action_keys,
            image_key=image_key,
            image_size=image_size,
            mapping=mapping,
        )
