"""Discover local artifacts and check their compatibility before comparing them."""

import io
import json
import pickle
import zipfile
from math import isfinite
from pathlib import Path

from .jax_checkpoints import is_orbax, is_pickle
from .recorder import FORMAT_VERSION

WEIGHTS = {".pt", ".pth", ".safetensors", ".npz", ".zip", ".onnx", ".msgpack"}
DEMO = Path(__file__).with_name("episodes.json")


def config(path):
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf8"))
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
    json.dumps(value, allow_nan=False)
    return value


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
        for item in sorted(path.iterdir()):
            if is_orbax(item):
                kind = "weights"
            elif not item.is_file():
                continue
            elif (ext := item.suffix.lower()) in WEIGHTS:
                kind = "weights"
            elif item.stem in ("config", "params", "args") and ext in (
                ".json",
                ".yaml",
                ".yml",
            ):
                kind = "config"
            elif item.name in ("episodes.json", "trace.json", "results.json"):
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
    if ext in WEIGHTS or is_pickle(path):
        kind = "weights"
    elif ext in (".yaml", ".yml"):
        kind = "config"
    elif ext == ".json":
        obj = json.loads(path.read_text(encoding="utf8"))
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


def validate(ep):
    from .geometry import check_geometry

    check_format(ep)
    dt = ep.get("dt")
    if type(ep.get("seed")) is not int or not _is_finite_number(dt) or not 0.00001 <= dt <= 60:
        raise ValueError("Expected integer seed and valid sampling interval")
    runs = ep.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Expected a nonempty runs list")
    check_geometry(ep)
    generic = "signals" in ep
    if generic:
        groups = ep["signals"]
        if (
            not isinstance(ep.get("task"), str)
            or not isinstance(groups, list)
            or len(groups) != 2
            or any(
                not isinstance(g, list)
                or not g
                or not all(isinstance(s, str) and s for s in g)
                or len(set(g)) != len(g)
                for g in groups
            )
        ):
            raise ValueError("Expected task and two groups of unique signal names")
        width = sum(map(len, groups)) + 2
        action_dim = len(groups[1])
    else:
        width = 35
        action_dim = 3
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("Expected run object")
        if not all(isinstance(run.get(key), str) for key in ("name", "source", "outcome")):
            raise ValueError("Run metadata must be text")
        frames = run.get("frames")
        if (
            not _is_finite_number(run.get("score"))
            or not isinstance(frames, list)
            or len(frames) < 2
        ):
            raise ValueError("Expected finite score and at least two frames")
        for i, row in enumerate(frames):
            if not isinstance(row, list) or len(row) != width:
                raise ValueError(f"Frame {i} expected {width} entries")
            if generic and row[-1] is not None and not isinstance(row[-1], str):
                raise ValueError("Expected base64 image or null")
            for j, v in enumerate(row[:-1] if generic else row):
                if not generic and 15 <= j < 18 and v is None:
                    continue
                if not _is_finite_number(v):
                    raise ValueError(
                        f"Non-finite or invalid value at frame {i}, column {j}"
                    )
        if "skeleton" in run and run["skeleton"] is not None:
            skel = run["skeleton"]
            if not isinstance(skel, dict):
                raise ValueError("Invalid skeleton")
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
                raise ValueError("Invalid skeleton")
        if "alt_actions" in run and run["alt_actions"] is not None:
            alt = run["alt_actions"]
            if not isinstance(alt, list) or len(alt) != len(frames):
                raise ValueError("Expected alt_actions with one entry per frame")
            for i, entry in enumerate(alt):
                if entry is None:
                    continue
                if (
                    not isinstance(entry, list)
                    or len(entry) != action_dim
                    or not all(_is_finite_number(v) for v in entry)
                ):
                    raise ValueError(f"Invalid alt_actions entry at frame {i}")


def traces(path, count):
    data = json.loads(path.read_text(encoding="utf8"))
    if isinstance(data, dict):
        data = [data]
    if not data:
        raise ValueError("Empty trace")
    result = {}
    for ep in data:
        if len(ep["runs"]) != count:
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
    if left.keys() != right.keys():
        raise ValueError("Task and seed sets must match")
    pairs = []
    for key, a in left.items():
        b = right[key]
        if a.get("model") != b.get("model"):
            raise ValueError(f"Model geometry differs at {key}")
        if a["dt"] != b["dt"] or a.get("signals") != b.get("signals"):
            raise ValueError(f"Sampling interval or signal order differs at {key}")
        if "signals" not in a:
            # Each file's alternate predictions may belong to an unrelated actor.
            for run in a["runs"] + b["runs"]:
                for row in run["frames"]:
                    row[15:18] = [None] * 3
        pairs.append(dict(a, runs=a["runs"] + b["runs"]))
    return pairs


def weights(path):
    from . import jax_checkpoints as jc

    path = Path(path)
    # Refuse pickles before anything else, even without optional extras.
    if is_pickle(path):
        jc.refuse_pickle(path)
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("Install the weights extra for checkpoints") from exc
    ext = path.suffix.lower()
    try:
        if path.is_dir():
            raw = jc.orbax_tensors(path)
        elif ext == ".msgpack":
            raw = jc.msgpack_tensors(path)
        elif ext == ".onnx":
            raw = onnx_tensors(path)
        elif ext == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                raw = dict(archive)
        elif ext == ".safetensors":
            from safetensors.numpy import load_file

            raw = load_file(str(path))
        else:
            import torch

            stream = path
            if ext == ".zip":
                with zipfile.ZipFile(path) as archive:
                    stream = io.BytesIO(archive.read("policy.pth"))
            raw = torch.load(stream, map_location="cpu", weights_only=True)
            for key in ("state_dict", "model_state_dict"):
                if isinstance(raw, dict) and key in raw:
                    raw = raw[key]
                    break
            if not isinstance(raw, dict):
                raise ValueError("Expected tensor state dictionary")
            raw = {
                k: v.detach().double().numpy()
                for k, v in raw.items()
                if torch.is_tensor(v) and not v.is_complex()
            }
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
    from onnx import numpy_helper

    graph = load_onnx(path).graph
    found = [(t.name, t) for t in graph.initializer]
    for node in graph.node:
        if node.op_type == "Constant" and node.output:
            found += [(node.output[0], a.t) for a in node.attribute if a.name == "value"]
    raw = {}
    for name, tensor in found:
        value = numpy_helper.to_array(tensor)
        # Shape scalars and empty placeholders are graph plumbing, not learned weights.
        if value.size and value.dtype.kind in "fiub":
            raw[name] = value
    return raw


def onnx_interface(path):
    """Inputs, outputs, opsets, producer and metadata as a config-diffable mapping."""
    from onnx import TensorProto

    model = load_onnx(path, tensors=False)
    weights = {t.name for t in model.graph.initializer}

    def describe(values):
        rows = {}
        for i, v in enumerate(x for x in values if x.name not in weights):
            kind = v.type.tensor_type
            rows[str(i)] = {
                "name": v.name,
                "dtype": TensorProto.DataType.Name(kind.elem_type),
                "shape": [d.dim_param or (d.dim_value if d.HasField("dim_value") else None)
                          for d in kind.shape.dim],
            }
        return rows

    metadata = {}
    for prop in model.metadata_props:
        try:
            value = json.loads(prop.value, parse_constant=str)
        except ValueError:
            value = prop.value
        metadata[prop.key] = value
    return {
        "inputs": describe(model.graph.input),
        "outputs": describe(model.graph.output),
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "metadata": metadata,
    }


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
            u, v = x.astype(float).ravel(), y.astype(float).ravel()
            na, nb = float(np.linalg.norm(u)), float(np.linalg.norm(v))
            delta = float(np.linalg.norm(v - u))
            row.update(
                status="changed" if delta else "equal",
                l2=delta,
                relative=delta / na if na else None,
                cosine=float(u @ v) / (na * nb) if na and nb else None,
            )
        result.append(row)
    return result


def config_diff(a, b, path=""):
    changes = []
    for key in sorted(a.keys() | b.keys()):
        label = path + "/" + key.replace("~", "~0").replace("/", "~1")
        x, y = a.get(key), b.get(key)
        if isinstance(x, dict) and isinstance(y, dict):
            changes.extend(config_diff(x, y, label))
        elif key not in a or key not in b or x != y or type(x) != type(y):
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
