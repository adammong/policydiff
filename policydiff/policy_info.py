"""Describe the model behind a policy: its size, inputs and structure.

PyTorch and safetensors files are read from their index, so a multi-gigabyte checkpoint
takes a moment and little memory. No model code is run and no pickled object is ever built: unknown classes
in a PyTorch file become inert placeholders.
"""

from __future__ import annotations

import io
import json
import math
import pickle
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MAX_INDEX = 256 * 1024 * 1024  # bytes of index or pickle to read before giving up
# Training counters that common libraries save next to the weights, and what each one counts.
STEP_KEYS = {
    "num_timesteps": "environment steps",
    "global_step": "steps",
    "iter": "iterations",
    "iteration": "iterations",
    "step": "steps",
    "epoch": "epochs",
}
# Stored beside the weights, but not learned by gradient descent.
BUFFER = re.compile(
    r"(^|[._])(running_(mean|var)(_std)?|num_batches_tracked|obs_rms|value_mean_std|inv_freq|position_ids|causal_mask"
    r"|(obs_|actor_obs_|critic_obs_)?normalizer)([._]|$)"
)
# A slow-moving copy of another network, kept only for training: target_encoder, critic_target, ema_model.
COPY = re.compile(r"(?:^|(?<=_))(target|ema|teacher|momentum)_|_(target|ema)$")
ACTIVATIONS = {
    n.lower(): n
    for n in ("ELU", "ReLU", "Tanh", "SiLU", "GELU", "LeakyReLU", "Sigmoid", "Softplus", "Mish", "Softmax", "CELU", "SELU")
}
FLOATS = {"float16", "bfloat16", "float32", "float64"}


@dataclass
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    shared: Any = None  # tensors with the same key are one tensor stored under two names

    @property
    def size(self) -> int:
        return math.prod(self.shape)


@dataclass
class Part:
    id: str
    layers: list[dict[str, Any]] = field(default_factory=list)
    inputs: list[str] | None = None  # None: the file doesn't say what feeds this part


# --- PyTorch files -----------------------------------------------------------------------


class _Inert:
    """Stands in for any class a pickle names. Building it does nothing."""

    path = ""

    def __new__(cls, *args, **kwargs):
        obj = object.__new__(cls)
        obj.state = {}
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.state = state if isinstance(state, dict) else {}

    def __call__(self, *args, **kwargs):
        return None

    # A pickle may treat a stand-in as a list or a dict.
    def append(self, _item):
        pass

    def extend(self, _items):
        pass

    def __setitem__(self, _key, _value):
        pass


class _Dict(dict):
    """An OrderedDict, which PyTorch saves with extra attributes that are ignored here."""

    def __setstate__(self, _state):
        pass


@dataclass
class _Storage:
    dtype: str
    key: str


@dataclass
class _TensorRef:
    dtype: str
    shape: tuple[int, ...]
    key: tuple


_STORAGE = {
    "Float": "float32", "Double": "float64", "Half": "float16", "BFloat16": "bfloat16", "Long": "int64",
    "Int": "int32", "Short": "int16", "Char": "int8", "Byte": "uint8", "Bool": "bool",
}


def _tensor_ref(storage, offset=0, size=(), *_rest):
    if not isinstance(storage, _Storage):
        raise ValueError("a tensor has no storage")
    shape = tuple(int(n) for n in size)
    if any(n < 0 for n in shape):
        raise ValueError("a tensor has a negative size")
    return _TensorRef(storage.dtype, shape, (storage.key, int(offset), shape))


class _ShapeUnpickler(pickle.Unpickler):
    """Reads a PyTorch pickle without importing or calling anything it names."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return _Dict
        if module == "torch._utils":
            if name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
                return _tensor_ref
            if name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
                return lambda data, *_rest: data
        if module.startswith("torch") and name.endswith("Storage"):
            return _Storage(_STORAGE.get(name[: -len("Storage")], name), "")
        return type("Inert", (_Inert,), {"path": f"{module}.{name}"})

    def persistent_load(self, pid):
        kind, key = pid[1], pid[2]
        return _Storage(kind.dtype if isinstance(kind, _Storage) else "unknown", str(key))


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    if archive.getinfo(name).file_size > MAX_INDEX:
        raise ValueError("its index is too large")
    return archive.read(name)


def _torch_payload(path: Path) -> tuple[Any, dict[str, str]]:
    """Return (the saved object with shapes in place of tensors, {source file: text})."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            index = next((n for n in names if n.endswith("data.pkl")), None)
            if index is None:
                inner = next((n for n in names if n.endswith(("policy.pth", ".pt"))), None)
                if inner is None:
                    raise ValueError("it isn't a PyTorch file")
                return _torch_bytes(_read_member(archive, inner))
            code = {n: _read_member(archive, n).decode("utf-8", "replace") for n in names if n.endswith(".py")}
            return _ShapeUnpickler(io.BytesIO(_read_member(archive, index))).load(), code
    with path.open("rb") as fh:
        return _torch_legacy(fh), {}


def _torch_bytes(data: bytes) -> tuple[Any, dict[str, str]]:
    stream = io.BytesIO(data)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            index = next(n for n in archive.namelist() if n.endswith("data.pkl"))
            return _ShapeUnpickler(io.BytesIO(_read_member(archive, index))).load(), {}
    stream.seek(0)
    return _torch_legacy(stream), {}


def _torch_legacy(fh) -> Any:
    """Files saved before PyTorch 1.6: a magic number, version and system info, then the object."""
    if _ShapeUnpickler(fh).load() != 0x1950A86A20F9469CFC6C:
        raise ValueError("it isn't a PyTorch file")
    _ShapeUnpickler(fh).load()
    _ShapeUnpickler(fh).load()
    return _ShapeUnpickler(fh).load()


def _without_optimizers(raw: Any, depth: int = 0) -> Any:
    """Drop optimizer state, whatever it is called. It can hold several numbers per weight."""
    if not isinstance(raw, dict) or depth > 20:
        return raw
    return {
        k: _without_optimizers(v, depth + 1) for k, v in raw.items()
        if not (isinstance(v, dict) and "state" in v and "param_groups" in v)
    }


def _state_tensors(raw: Any) -> list[Tensor]:
    from .artifacts import _unwrap_state_dict

    if isinstance(raw, _Inert):
        raw = raw.state
    raw = _without_optimizers(raw)
    found = _unwrap_state_dict(raw, is_tensor=lambda v: isinstance(v, _TensorRef))
    return [Tensor(k, v.dtype, v.shape, v.key) for k, v in found.items()]


def _training_steps(raw: Any) -> tuple[int, str] | None:
    if not isinstance(raw, dict):
        return None
    for key, unit in STEP_KEYS.items():
        value = raw.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value, unit
    return None


def _module_name(obj: _Inert) -> str:
    return obj.path.rsplit(".", 1)[-1]


def _script_parts(root: _Inert, code: dict[str, str]) -> tuple[list[Tensor], list[Part], str | None]:
    """Walk an exported module tree. Its own source gives each class's parameters and data flow."""
    tensors: list[Tensor] = []

    def source(obj: _Inert) -> str:
        parts = obj.path.split(".")
        file = "code/" + "/".join(parts[:-1]) + ".py"
        text = next((t for n, t in code.items() if n.endswith(file)), "")
        match = re.search(rf"^class {re.escape(parts[-1])}\(.*?(?=^class |^def |\Z)", text, re.M | re.S)
        return match.group() if match else ""

    def walk(obj: _Inert, prefix: str, depth: int) -> list[dict[str, Any]]:
        if depth > 50:
            raise ValueError("its modules are nested too deeply")
        listed = re.search(r"__parameters__ = \[(.*?)\]", source(obj), re.S)
        learned = set(re.findall(r'"([^"]+)"', listed.group(1))) if listed else None
        own, layers = [], []
        for key, value in obj.state.items():
            if isinstance(value, _TensorRef):
                name = f"{prefix}{key}"
                tensor = Tensor(name, value.dtype, value.shape, value.key)
                if learned is not None and key not in learned:
                    continue  # a buffer, such as a normalizer's mean
                tensors.append(tensor)
                own.append(tensor)
        if own:
            layers += _layers(own)
        activation = ACTIVATIONS.get(_module_name(obj).lower())
        if activation:
            layers.append({"op": activation})
        for key, value in obj.state.items():
            if isinstance(value, _Inert):
                layers += walk(value, f"{prefix}{key}.", depth + 1)
        return layers

    children = {k: v for k, v in root.state.items() if isinstance(v, _Inert)}
    parts = []
    for name, child in children.items():
        layers = walk(child, name + ".", 0)
        if layers:
            parts.append(Part(name, layers))
    direct = _Inert()
    direct.path = root.path
    direct.state = {k: v for k, v in root.state.items() if isinstance(v, _TensorRef)}
    loose = walk(direct, "", 0)
    if loose:
        parts.append(Part("network", loose))
    output = _script_flow(source(root), set(children), parts)
    return tensors, parts, output


def _script_flow(text: str, children: set[str], parts: list[Part]) -> str | None:
    """Fill in what feeds each part from straight-line code, and return the part that gives the output."""
    match = re.search(r"  def forward\(self[^)]*?\) -> [^:]+:\n(.*?)(?=\n  def |\Z)", text, re.S)
    if not match or re.search(r"^\s+(if|for|while|with)\b", match.group(1), re.M):
        return None
    args = re.findall(r"(\w+): (?!__torch__)", re.search(r"def forward\((.*?)\) ->", text, re.S).group(1))
    known = {p.id for p in parts}
    modules: dict[str, str] = {}
    flows: dict[str, set[str]] = {a: {"input" if len(args) == 1 else a} for a in args}
    feeds: dict[str, set[str]] = {}

    def sources(expr: str) -> set[str]:
        while True:  # innermost calls first, so nested parts resolve before the ones around them
            call = re.search(r"\(?(?:self\.)?(\w+)\)?\.forward\(([^()]*)\)", expr)
            if call is None:
                break
            inner = set().union(*(flows.get(w, set()) for w in re.findall(r"\w+", call.group(2))), set())
            child = modules.get(call.group(1), call.group(1))
            if child in known:
                feeds.setdefault(child, set()).update(inner)
                inner = {child}
            token = f"flow{len(flows)}"
            flows[token] = inner
            expr = expr[: call.start()] + token + expr[call.end():]
        # Brackets around plain arguments hide outer calls until they are flattened.
        flat = re.sub(r"(?<![\w)])\((\w+)\)", r"\1", expr)
        nested = re.sub(r"(?<!forward)\(([^()]*)\)", lambda m: " " + m.group(1) + " ", flat)
        if nested != expr and ".forward(" in nested:
            return sources(nested)
        return set().union(*(flows.get(w, set()) for w in re.findall(r"\w+", expr)), set())

    lines = re.sub(r"\n {6,}", " ", match.group(1)).splitlines()
    result: set[str] = set()
    for line in (x.strip() for x in lines):
        module = re.fullmatch(r'(\w+) = (?:self\.(\w+)|getattr\(self, "([^"]+)"\))', line)
        if module and (module.group(2) or module.group(3)) in children:
            modules[module.group(1)] = module.group(2) or module.group(3)
        elif line.startswith("return "):
            result = sources(line[7:])
        elif " = " in line:
            names, expr = line.split(" = ", 1)
            found = sources(expr)
            for name in re.findall(r"\w+", names):
                flows[name] = found
    if set(feeds) != known or any(not f for f in feeds.values()):
        return None
    for part in parts:
        part.inputs = sorted(feeds[part.id], key=lambda s: (s in known, s))
    return next(iter(result)) if len(result) == 1 and result <= known else None


# --- layers from tensor names --------------------------------------------------------------


def _layers(tensors: Iterable[Tensor], label: str = "") -> list[dict[str, Any]]:
    """Turn tensors that share a name prefix, such as x.weight and x.bias, into layers."""
    groups: dict[str, dict[str, Tensor]] = {}
    for t in tensors:
        owner, _, leaf = t.name.rpartition(".")
        groups.setdefault(owner, {})[leaf] = t
    layers = []
    for owner, own in groups.items():
        size = sum(t.size for t in own.values())
        weight, short = own.get("weight"), (owner or label).rsplit(".", 1)[-1].lower()
        recurrent = [t for leaf, t in own.items() if re.fullmatch(r"weight_ih_l\d+(_reverse)?", leaf)]
        if recurrent:
            hidden = own.get("weight_hh_l0", recurrent[0]).shape[-1]
            gates = recurrent[0].shape[0] // max(hidden, 1)
            layer = {"op": {4: "LSTM", 3: "GRU", 1: "RNN"}.get(gates, "Recurrent"), "in": recurrent[0].shape[-1], "out": hidden}
            if len(recurrent) > 1:
                layer["depth"] = len(recurrent)
            layers.append({**layer, "parameters": size})
            continue
        if weight is None:
            layers += [{"op": "Weights", "name": leaf or t.name, "shape": list(t.shape), "parameters": t.size} for leaf, t in own.items()]
            continue
        if len(weight.shape) == 2:
            op, (n_out, n_in) = "Linear", weight.shape
            if "bias" not in own and ("embed" in short or short in ("wte", "wpe")):
                op, n_out, n_in = "Embedding", weight.shape[1], weight.shape[0]
            layer = {"op": op, "in": n_in, "out": n_out}
        elif len(weight.shape) in (3, 4, 5):
            layer = {"op": f"Conv{len(weight.shape) - 2}d", "in": weight.shape[1], "out": weight.shape[0], "kernel": list(weight.shape[2:])}
        elif len(weight.shape) == 1:
            layer = {"op": "Norm", "out": weight.shape[0]}
        else:
            layer = {"op": "Weights", "shape": list(weight.shape)}
        layers.append({**layer, "parameters": size})
    return layers


def _natural(name: str) -> list[tuple[int, str]]:
    return [(int(s), "") if s.isdigit() else (-1, s) for s in name.split(".")]


def _without_copies(tensors: list[Tensor]) -> tuple[list[Tensor], int]:
    """Leave out training-only copies of another network in the same file, and count what was left out.

    A name such as target_encoder is only a hint: every tensor must have a twin of the same shape.
    """
    shapes = {t.name: t.shape for t in tensors}
    groups: dict[str, bool] = {}
    member: dict[str, str] = {}
    for t in tensors:
        pieces = t.name.split(".")
        for i, piece in enumerate(pieces[:-1]):
            twin = "student" + piece[7:] if piece.startswith("teacher") else COPY.sub("", piece)
            if twin and twin != piece:
                prefix = ".".join(pieces[: i + 1])
                same = shapes.get(".".join([*pieces[:i], twin, *pieces[i + 1 :]])) == t.shape
                groups[prefix] = groups.get(prefix, True) and same
                member[t.name] = prefix
                break
    copies = {name for name, prefix in member.items() if groups[prefix]}
    return [t for t in tensors if t.name not in copies], sum(t.size for t in tensors if t.name in copies)


def _split_names(names: Iterable[list[str]]) -> set[str]:
    """Top-level names that only hold separate networks, such as encoders.robot and encoders.human."""
    inside: dict[str, dict[str, set[str]]] = {}
    for n in names:
        if len(n) > 1:
            inside.setdefault(n[0], {}).setdefault(n[1] if len(n) > 2 else "", set()).add(".".join(n[2:-1]))
    return {
        top for top, kids in inside.items()
        if len(kids) > 1 and all(kid and not kid.isdigit() and len(owners) > 1 for kid, owners in kids.items())
    }


def _named_parts(tensors: list[Tensor]) -> list[Part]:
    """Group a plain list of tensors into parts by the first name that tells them apart."""
    rows = [([p for p in t.name.split(".")[:-1] if p != "module"] + [t.name.split(".")[-1]], t) for t in tensors]
    while len(rows) > 1 and all(len(n) > 1 for n, _ in rows) and any(len(n) > 2 for n, _ in rows) and len({n[0] for n, _ in rows}) == 1 and not any(n[1].isdigit() for n, _ in rows):
        rows = [(n[1:], t) for n, t in rows]
    if len(rows) > 1 and all(re.fullmatch(r"\d+", n[0]) for n, _ in rows):
        return [Part("network", _blocks(rows))]
    split = _split_names(n for n, _ in rows)
    rows = [([f"{n[0]}.{n[1]}", *n[2:]] if n[0] in split else n, t) for n, t in rows]
    parts: dict[str, list] = {}
    for names, t in rows:
        parts.setdefault(names[0] if len(names) > 1 else "other", []).append((names[1:] or names, t))
    if set(parts) <= {"weight", "bias", "other"}:
        return [Part("network", _blocks(rows))]
    return [Part(name, _blocks(own, name)) for name, own in parts.items()]


def _blocks(rows: list[tuple[list[str], Tensor]], label: str = "") -> list[dict[str, Any]]:
    """Layers in order, with runs of identical numbered blocks stored once and counted."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(rows):
        names = rows[i][0]
        at = next((k for k, n in enumerate(names[:-2]) if n.isdigit()), None)
        if at is None:
            j = i + 1
            while j < len(rows) and rows[j][0][:-1] == names[:-1]:
                j += 1
            out += _layers((Tensor(".".join(n), t.dtype, t.shape, t.shared) for n, t in rows[i:j]), label)
            i = j
            continue
        head, blocks = names[:at], []
        while i < len(rows) and rows[i][0][:at] == head and len(rows[i][0]) > at + 2 and rows[i][0][at].isdigit():
            number, own = rows[i][0][at], []
            while i < len(rows) and rows[i][0][: at + 1] == [*head, number]:
                own.append((rows[i][0][at + 1 :], rows[i][1]))
                i += 1
            blocks.append(_blocks(own))
        for layers in blocks:
            if out and out[-1].get("op") == "Block" and out[-1]["layers"] == layers:
                out[-1]["count"] += 1
                out[-1]["parameters"] += _count(layers)
            else:
                out.append({"op": "Block", "count": 1, "layers": layers, "parameters": _count(layers)})
    return [x for b in out for x in (b["layers"] if b.get("op") == "Block" and b["count"] == 1 else [b])]


def _count(layers: list[dict[str, Any]]) -> int:
    return sum(x.get("parameters", 0) for x in layers)


# --- safetensors -----------------------------------------------------------------------------

_SAFE_TYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64", "I32": "int32",
    "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
}


def _safetensors(path: Path) -> list[Tensor]:
    with path.open("rb") as fh:
        size = path.stat().st_size
        start = fh.read(8)
        length = struct.unpack("<Q", start)[0] if len(start) == 8 else 0
        if not 2 <= length <= min(size - 8, MAX_INDEX):
            raise ValueError("its index is missing or damaged")
        header = json.loads(fh.read(length))
    if not isinstance(header, dict):
        raise ValueError("its index is damaged")
    header.pop("__metadata__", None)
    found = []
    for name, info in header.items():
        shape = tuple(info["shape"])
        if not all(isinstance(n, int) and n >= 0 for n in shape):
            raise ValueError(f"tensor {name} has a bad shape")
        found.append(Tensor(name, _SAFE_TYPES.get(info["dtype"], info["dtype"].lower()), shape))
    return found


# --- ONNX --------------------------------------------------------------------------------------


def _onnx(path: Path) -> tuple[list[Tensor], list[Part], str | None, dict[str, int]]:
    """Layers, activations and connections from an ONNX graph, without its weights where they are stored apart."""
    from onnx import TensorProto

    from .artifacts import load_onnx

    graph = load_onnx(path, tensors=False).graph
    init = {t.name: Tensor(t.name, TensorProto.DataType.Name(t.data_type).lower().replace("float", "float32") if t.data_type == 1
                           else {"DOUBLE": "float64"}.get(TensorProto.DataType.Name(t.data_type), TensorProto.DataType.Name(t.data_type).lower()),
                           tuple(t.dims)) for t in graph.initializer}
    learned: dict[str, Tensor] = {}
    inputs = [v for v in graph.input if v.name not in init]
    alias = {v.name: "input" if len(inputs) == 1 else v.name for v in inputs}
    flows: dict[str, set[str]] = {v.name: {alias[v.name]} for v in inputs}
    parts: dict[str, Part] = {}
    feeds: dict[str, set[str]] = {}
    same = {}  # Identity and Transpose copies of a weight
    last: dict[str, dict[str, Any]] = {}  # tensor -> the linear layer that made it, waiting for its bias

    def pieces(name: str) -> list[str]:
        own = [p for p in name.split(".") if p and p != "module"]
        while len(own) > 2 and own[0] in ("model", "_orig_mod"):
            own = own[1:]
        return own

    split = _split_names(pieces(n) for n in init if "::" not in n)
    halves: dict[str, tuple[str, dict[str, Any]]] = {}  # sigmoid output -> (its input, its layer)

    def part_of(node, weights: list[str]) -> str:
        for name in weights:
            if "::" not in name and "." in name:
                own = pieces(name)
                if own[0] in split:
                    return f"{own[0]}.{own[1]}"
                return "network" if own[0].isdigit() else own[0]
        scope = [p for p in node.name.split("/") if p][:-1]
        return re.split(r"[.\[]", scope[0])[0] if scope else "network"

    def add(node, layer, names):
        name = part_of(node, names)
        part = parts.setdefault(name, Part(name))
        part.layers.append(layer)
        into = set().union(*(flows.get(i, set()) for i in node.input), set())
        feeds.setdefault(name, set()).update(into - {name})
        for out in node.output:
            flows[out] = {name}
        learned.update({n: init[n] for n in names})

    for node in graph.node:
        weights = [same.get(i, i) for i in node.input if same.get(i, i) in init]
        attrs = {a.name: a for a in node.attribute}
        shapes = [init[w].shape for w in weights]
        size = sum(init[w].size for w in weights)
        kind = node.op_type
        if kind in ("Identity", "Transpose", "Cast") and weights:
            same[node.output[0]] = weights[0]
        elif kind in ("MatMul", "Gemm") and shapes and len(shapes[0]) == 2:
            flip = kind == "Gemm" and "transB" in attrs and attrs["transB"].i
            n_in, n_out = shapes[0][::-1] if flip else shapes[0]
            layer = {"op": "Linear", "in": n_in, "out": n_out, "parameters": size}
            add(node, layer, weights)
            last[node.output[0]] = layer
        elif kind == "Add" and len(weights) == 1 and any(i in last for i in node.input) and init[weights[0]].size == last[next(i for i in node.input if i in last)]["out"]:
            made = next(i for i in node.input if i in last)
            last[made]["parameters"] += size
            learned[weights[0]] = init[weights[0]]
            flows[node.output[0]] = flows[made]
        elif kind in ("Conv", "ConvTranspose") and shapes:
            add(node, {"op": f"{kind}{len(shapes[0]) - 2}d", "in": shapes[0][1], "out": shapes[0][0], "kernel": list(shapes[0][2:]), "parameters": size}, weights)
        elif kind in ("LSTM", "GRU", "RNN") and shapes:
            recurrent = [w for w in weights if init[w].dtype in FLOATS and len(init[w].shape) == 3 or len(init[w].shape) == 2]
            wide = init[recurrent[0]].shape
            hidden = attrs["hidden_size"].i if "hidden_size" in attrs else wide[1]
            add(node, {"op": kind, "in": wide[2] if len(wide) == 3 else wide[1], "out": hidden,
                       "parameters": sum(init[w].size for w in recurrent)}, recurrent)
        elif kind in ("LayerNormalization", "BatchNormalization", "InstanceNormalization", "GroupNormalization") and weights:
            add(node, {"op": "Norm", "out": shapes[0][-1], "parameters": sum(init[w].size for w in weights[:2])}, weights[:2])
        else:
            into = set().union(*(flows.get(i, set()) for i in node.input), set())
            name = ACTIVATIONS.get(kind.lower())
            if name and len(into) == 1 and next(iter(into)) in parts:
                layer = {"op": name}
                parts[next(iter(into))].layers.append(layer)
                if kind == "Sigmoid":
                    halves[node.output[0]] = (node.input[0], layer)
            for x, y in (node.input, node.input[::-1]) if kind == "Mul" and len(node.input) == 2 else ():
                if x in halves and halves[x][0] == y:
                    halves[x][1]["op"] = "SiLU"  # exported as x * sigmoid(x)
            for out in node.output:
                flows[out] = into
    for part in parts.values():
        part.inputs = sorted(feeds[part.id], key=lambda s: (s in parts, s))
    made = set().union(*(flows.get(o.name, set()) for o in graph.output[:1]), set()) & set(parts)
    dims = {alias[v.name]: v.type.tensor_type.shape.dim[-1].dim_value for v in inputs if len(v.type.tensor_type.shape.dim)}
    return list(learned.values()), list(parts.values()), next(iter(made)) if len(made) == 1 else None, {k: n for k, n in dims.items() if n}


# --- describe --------------------------------------------------------------------------------------


def _files(path: Path) -> list[Path]:
    """A model saved as a folder: sharded safetensors, or one ONNX file per part."""
    for pattern in ("*.safetensors", "*.onnx"):
        found = sorted(p for p in path.glob(pattern) if "processor" not in p.name and not p.name.startswith("."))
        if found:
            return found
    return []


def describe(path: str | Path) -> dict[str, Any]:
    """Summarise one model file or folder as {file, format, facts, parts}. No weights are included."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"No such model file: {path}")
    try:
        return _describe(path)
    except ValueError as exc:
        raise ValueError(f"Can't read the model {path.name}: {exc}") from exc
    except (pickle.UnpicklingError, EOFError, KeyError, IndexError, TypeError, AttributeError, struct.error,
            zipfile.BadZipFile, UnicodeDecodeError, StopIteration, RecursionError, OverflowError) as exc:
        raise ValueError(f"Can't read the model {path.name}: it is damaged or not a supported format") from exc


def _describe(path: Path) -> dict[str, Any]:
    suffix, steps, output, dims, copies = path.suffix.lower(), None, None, {}, 0
    files = _files(path) if path.is_dir() else [path]
    if files and files[0].suffix.lower() == ".safetensors":
        kind = "safetensors"
        tensors = [t for f in files for t in _safetensors(f)]
        parts = None
    elif files and files[0].suffix.lower() == ".onnx":
        kind, tensors, parts = "onnx", [], []
        for f in files:
            found, own, output, dims = _onnx(f)
            tensors += [Tensor(f"{f.name}:{t.name}", t.dtype, t.shape) for t in found]
            if len(files) > 1:  # separate files don't say how they connect
                own = [Part(f"{f.stem} {p.id}" if len(own) > 1 else f.stem, p.layers) for p in own]
                output, dims = None, {}
            parts += own
    elif suffix in (".npz", ".msgpack") or path.is_dir():
        from .artifacts import weights

        kind = suffix[1:] or "orbax"
        tensors = [Tensor(k.replace("/", "."), str(v.dtype), tuple(v.shape)) for k, v in weights(path).items()]
        parts = None
    else:
        raw, code = _torch_payload(path)
        if code and isinstance(raw, _Inert):
            kind = "torchscript"
            tensors, parts, output = _script_parts(raw, code)
        else:
            kind, parts = "pytorch", None
            tensors, steps = _state_tensors(raw), _training_steps(raw)
    parts = _in_order(parts) if parts is not None else None
    unique = {t.shared if t.shared is not None else (t.name,): t for t in reversed(tensors)}
    tensors = [t for t in tensors if unique[t.shared if t.shared is not None else (t.name,)] is t]
    if parts is None:
        tensors = [t for t in tensors if t.dtype not in ("bool", "int64", "int32", "int16") and not BUFFER.search(t.name)]
        # Formats store tensors in different orders, and a sharded model cuts blocks in half. Order by name instead.
        tensors, copies = _without_copies(sorted(tensors, key=lambda t: _natural(t.name)))
        parts = _named_parts(tensors)
    if not tensors:
        raise ValueError("it holds no weights")
    types: dict[str, int] = {}
    for t in tensors:
        types[t.dtype] = types.get(t.dtype, 0) + t.size
    size = sum(f.stat().st_size for f in (files if path.is_dir() and files else [path] if path.is_file() else path.rglob("*")) if f.is_file())

    def fact(value, **extra):
        return {"value": value, **extra, "from": "file"}

    facts = {"parameters": fact(sum(types.values())), "precision": fact(types), "file_size": fact(size, unit="bytes")}
    if copies:
        facts["training_copies"] = fact(copies, unit="parameters, not counted above")
    first = {p.id: next((x["in"] for x in p.layers if "in" in x), None) for p in parts}
    taken = dims.get("input") or max((first[p.id] or 0 for p in parts if p.inputs == ["input"]), default=0)
    if taken:
        facts["inputs"] = fact(taken)
    by_id = {p.id: p for p in parts}
    given = next((x["out"] for x in reversed(by_id[output].layers) if "out" in x), None) if output else None
    if given:
        facts["outputs"] = fact(given)
    if steps:
        facts["training_steps"] = fact(steps[0], unit=steps[1])
    return {
        "file": path.resolve().name,
        "format": kind,
        "facts": facts,
        "parts": [{"id": p.id, **({"inputs": p.inputs} if p.inputs else {}), "layers": p.layers} for p in parts],
        **({"output": output} if output else {}),
    }


def _in_order(parts: list[Part]) -> list[Part]:
    """Parts in the order data reaches them, keeping the file's order otherwise."""
    done: list[Part] = []
    left = list(parts)
    while left:
        waiting = {p.id for p in left}
        ready = next((p for p in left if not (set(p.inputs or ()) - {p.id}) & waiting), left[0])
        left.remove(ready)
        done.append(ready)
    return done


# --- facts from people --------------------------------------------------------------------------------

LABELS = {
    "parameters": "Parameters",
    "training_copies": "Training-only copies",
    "precision": "Precision",
    "inputs": "Inputs",
    "outputs": "Outputs",
    "activations": "Activations",
    "file_size": "File size",
    "training_steps": "Training steps",
    "training_time": "Training time",
}


def with_info(policy: dict[str, Any], path: str | Path) -> dict[str, Any]:
    """Add facts from a YAML or JSON file, marked as typed in by a person."""
    from .artifacts import config

    facts = dict(policy["facts"])
    for key, value in config(Path(path)).items():
        given = value if isinstance(value, dict) else {"value": value}
        if key in ("parameters", "training_copies", "precision", "inputs", "outputs", "file_size"):
            raise ValueError(f"{Path(path).name}: {key!r} is read from the model file, so it can't be typed in")
        value = given.get("value")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)) or set(given) - {"value", "unit"}:
            raise ValueError(f"{Path(path).name}: give {key!r} a number or text, or a value and a unit")
        facts[str(key)] = {"value": value, **({"unit": str(given["unit"])} if "unit" in given else {}), "from": "you"}
    problem = policy_problem({**policy, "facts": facts})
    if problem:
        raise ValueError(f"{Path(path).name}: {problem}")
    return {**policy, "facts": facts}


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def policy_problem(policy: Any) -> str | None:
    """What is wrong with a recording's ``policy``, or None."""
    if not isinstance(policy, dict) or not isinstance(policy.get("facts"), dict) or not isinstance(policy.get("parts"), list):
        return "it needs facts and parts"
    if not all(isinstance(policy.get(k), str) for k in ("file", "format")):
        return "it needs the model's file and format names"
    for key, fact in policy["facts"].items():
        value = fact.get("value") if isinstance(fact, dict) else None
        if key == "precision":
            good = isinstance(value, dict) and value and all(_is_count(n) for n in value.values())
        elif key in ("parameters", "inputs", "outputs", "file_size"):
            good = _is_count(value)
        else:
            good = isinstance(value, str) or isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not good or fact.get("from") not in ("file", "you") or not isinstance(fact.get("unit", ""), str):
            return f"the fact {key!r} is not valid"
    ids = [p.get("id") if isinstance(p, dict) else None for p in policy["parts"]]
    if not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        return "each part needs its own name"

    def bad(layers: Any, depth: int = 0) -> bool:
        return depth > 20 or not isinstance(layers, list) or any(
            not isinstance(x, dict) or not isinstance(x.get("op"), str)
            or any(k in x and not _is_count(x[k]) for k in ("in", "out", "parameters", "count", "depth"))
            or ("layers" in x and bad(x["layers"], depth + 1))
            for x in layers
        )

    for part in policy["parts"]:
        inputs = part.get("inputs", [])
        if bad(part.get("layers")) or not isinstance(inputs, list) or not all(isinstance(i, str) for i in inputs):
            return f"the part {part['id']!r} is not valid"
    return None


# --- compare ------------------------------------------------------------------------------------------------
# mockup/app/model.js does the same for recordings opened in the page. Keep the two in step.


def _key(layer: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in layer.items() if k != "name"}, sort_keys=True)


def align(a: list[dict], b: list[dict]) -> tuple[list[tuple[dict | None, dict | None]], float]:
    """Line up two lists of layers in order, and say how alike they are from 0 to 1."""
    if len(a) * len(b) > 4_000_000:
        raise ValueError("These models have too many layers to line up")
    ka, kb = [_key(x) for x in a], [_key(x) for x in b]
    best = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]

    def score(i, j):
        return 3 if ka[i] == kb[j] else 1 if a[i]["op"] == b[j]["op"] else 0

    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            s = score(i, j)
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + s if s else 0)
    rows, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        if i < len(a) and j < len(b) and score(i, j) and best[i][j] == best[i + 1][j + 1] + score(i, j):
            rows.append((a[i], b[j]))
            i, j = i + 1, j + 1
        elif i < len(a) and (j == len(b) or best[i][j] == best[i + 1][j]):
            rows.append((a[i], None))
            i += 1
        else:
            rows.append((None, b[j]))
            j += 1
    return rows, best[0][0] / (3 * max(len(a), len(b), 1))


def _any_order(rows: list[tuple[dict | None, dict | None]]) -> list[tuple[dict | None, dict | None]]:
    """Also pair identical layers that sit in different places, for files that list layers by name only."""
    spare: dict[str, list[int]] = {}
    for n, (x, y) in enumerate(rows):
        if x is None:
            spare.setdefault(_key(y), []).append(n)
    gone, out = set(), []
    for x, y in rows:
        if y is None and spare.get(_key(x)):
            n = spare[_key(x)].pop(0)
            gone.add(n)
            y = rows[n][1]
        out.append((x, y))
    return [r for n, r in enumerate(out) if n not in gone]


def _status(x: Any, y: Any, same: bool) -> str:
    return "only in A" if y is None else "only in B" if x is None else "same" if same else "changed"


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Line up the facts and parts of two described models."""
    pa, pb = list(a["parts"]), list(b["parts"])
    pairs: list[tuple[dict, dict]] = []

    def take(x, y):
        pairs.append((x, y))
        pa.remove(x)
        pb.remove(y)

    for x in list(pa):  # the same name
        y = next((p for p in pb if p["id"] == x["id"]), None)
        if y:
            take(x, y)
    roles = [lambda m, p: p["id"] == m.get("output"), lambda m, p: p.get("inputs") == ["input"]]
    for role in roles:  # the same job, if the layers are at all alike
        x, y = next((p for p in pa if role(a, p)), None), next((p for p in pb if role(b, p)), None)
        if x and y and align(x["layers"], y["layers"])[1] >= 0.3:
            take(x, y)
    alike = sorted(
        ((align(x["layers"], y["layers"])[1], -i, -j, x, y) for i, x in enumerate(pa) for j, y in enumerate(pb)),
        key=lambda r: r[:3], reverse=True,
    )
    for s, _, _, x, y in alike:
        if s >= 0.5 and any(p is x for p in pa) and any(p is y for p in pb):
            take(x, y)
    rows = []
    in_b = {id(y): x for x, y in pairs}
    in_a = {id(x): y for x, y in pairs}
    order = [(x, in_a.get(id(x))) for x in a["parts"]]
    for n, y in enumerate(b["parts"]):  # slot B's own parts in after the part they follow
        if id(y) in in_b:
            continue
        before = b["parts"][n - 1] if n else None
        at = next((k + 1 for k, (_, q) in enumerate(order) if q is before and before is not None), 0)
        order.insert(at, (None, y))
    for x, y in order:
        lined = align(x["layers"] if x else [], y["layers"] if y else [])[0]
        if x and y and not (x.get("inputs") and y.get("inputs")):
            lined = _any_order(lined)
        layers = [{"a": p, "b": q, "status": _status(p, q, bool(p and q) and _key(p) == _key(q))} for p, q in lined]
        rows.append({
            "a": x and x["id"], "b": y and y["id"],
            "status": _status(x, y, all(r["status"] == "same" for r in layers)),
            "layers": layers,
        })
    fa, fb = _facts(a), _facts(b)
    keys = [k for k in LABELS if k in fa or k in fb or k == "training_steps"]
    keys += [k for k in [*fa, *fb] if k not in LABELS and k not in keys]
    facts = []
    for k in dict.fromkeys(keys):
        x, y = fa.get(k), fb.get(k)
        # Precision counts differ whenever the sizes do, so compare it as shown: types and shares.
        same = bool(x and y) and (
            show_fact(k, {**x, "from": ""}) == show_fact(k, {**y, "from": ""})
            if k == "precision"
            else (x["value"], x.get("unit")) == (y["value"], y.get("unit"))
        )
        facts.append({"key": k, "a": x, "b": y, "status": _status(x, y, same) if x or y else "not provided"})
    return {"facts": facts, "parts": rows}


def _facts(policy: dict[str, Any]) -> dict[str, Any]:
    names: list[str] = []

    def walk(layers):
        for x in layers:
            if x["op"] in ACTIVATIONS.values() and x["op"] not in names:
                names.append(x["op"])
            walk(x.get("layers", []))

    for part in policy["parts"]:
        walk(part["layers"])
    facts = dict(policy["facts"])
    if names:
        facts.setdefault("activations", {"value": ", ".join(names), "from": "file"})
    return facts


# --- text ---------------------------------------------------------------------------------------------------------


def show_fact(key: str, fact: dict[str, Any] | None) -> str:
    if not fact:
        return "Not provided"
    value, unit = fact["value"], fact.get("unit")
    if key == "precision":
        total = sum(value.values()) or 1
        text = ", ".join(t if len(value) == 1 else f"{t} {n / total:.0%}" for t, n in sorted(value.items(), key=lambda v: -v[1]))
    elif key == "file_size":
        text = next((f"{value / s:.1f} {u}" for s, u in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")) if value >= s), f"{value} bytes")
    else:
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        text = f"{value:,}" if isinstance(value, (int, float)) else value
        text += f" {unit}" if unit else ""
    return text + (" (typed in)" if fact.get("from") == "you" else "")


def show_layer(layer: dict[str, Any] | None) -> str:
    if not layer:
        return "-"
    text = layer["op"]
    if text == "Block":
        return f"{layer.get('count', 1)} blocks of {len(layer.get('layers', []))} layers"
    if "in" in layer:
        text += f" {layer['in']} > {layer.get('out', '?')}"
    elif "out" in layer:
        text += f" {layer['out']}"
    elif isinstance(layer.get("shape"), list):
        text += " " + (" x ".join(map(str, layer["shape"])) or "1")
    if isinstance(layer.get("kernel"), list):
        text += ", kernel " + "x".join(map(str, layer["kernel"]))
    return text + (f", {layer['depth']} deep" if "depth" in layer else "")


def _same_size(part: dict[str, Any]) -> bool:
    a, b = (_count([r[k] for r in part["layers"] if r[k]]) for k in "ab")
    return a == b > 0


def as_text(a: dict[str, Any], b: dict[str, Any]) -> str:
    result = compare(a, b)
    rows: list[tuple[str, ...] | None] = [("", a["file"], b["file"], "")]
    for f in result["facts"]:
        note = {"same": "same", "changed": "changed"}.get(f["status"], "")
        x, y = f["a"], f["b"]
        if f["key"] == "parameters" and x and y and x["value"] != y["value"] and x["value"]:
            times = y["value"] / x["value"]
            note = f"{times:.0f} times" if times >= 10 else f"{times:.2g} times" if times >= 2 else f"{times - 1:+.0%}"
        rows.append((LABELS.get(f["key"], f["key"].replace("_", " ").capitalize()), show_fact(f["key"], x), show_fact(f["key"], y), note))
    for part in result["parts"]:
        rows.append(None)
        name = part["a"] or part["b"]
        rows.append((name, part["a"] or "none", part["b"] or "none", part["status"] + (", same parameter count" if part["status"] == "changed" and _same_size(part) else "")))
        for layer in part["layers"]:
            rows.append(("", "  " + show_layer(layer["a"]), "  " + show_layer(layer["b"]), "" if layer["status"] == "same" else layer["status"]))
    widths = [min(44, max(len(r[i]) for r in rows if r)) for i in range(3)]
    return "\n".join("" if r is None else "  ".join([*(c.ljust(w) for c, w in zip(r, widths)), r[3]]).rstrip() for r in rows)


# --- commands ---------------------------------------------------------------------------------------------------------


def load_policies(models: list[Any], info: list[Any] | None) -> list[dict[str, Any] | None]:
    """Describe each model. ``-`` leaves that side out."""
    if info is not None and len(info) != len(models):
        raise ValueError(f"Give one info file per model, or - for none. Got {len(info)} for {len(models)} models")
    out = []
    for i, model in enumerate(models):
        policy = None if str(model) == "-" else describe(model)
        extra = info[i] if info else "-"
        if str(extra) != "-":
            if policy is None:
                raise ValueError(f"{Path(extra).name} describes a model that was left out")
            policy = with_info(policy, extra)
        out.append(policy)
    return out


def attach(episodes: list[dict[str, Any]], policies: list[dict[str, Any] | None]) -> None:
    """Store each summary on its run in every episode."""
    for ep in episodes:
        if "signals" not in ep:
            raise ValueError("This older recording format can't hold model info. Record it with signal names")
        if len(ep["runs"]) != len(policies):
            raise ValueError(f"The recording holds {len(ep['runs'])} run(s) per episode, but {len(policies)} model(s) were given")
        for run, policy in zip(ep["runs"], policies):
            if policy is not None:
                run["policy"] = policy


def register(subparsers) -> None:
    p = subparsers.add_parser("policies", help="Compare the size and structure of two model files")
    p.add_argument("models", nargs=2, metavar="MODEL", help="ONNX, TorchScript, PyTorch, safetensors, Orbax, msgpack or npz")
    p.add_argument("--info", nargs=2, metavar=("A", "B"), help="YAML or JSON files with training details (- for none)")
    p.add_argument("--json", action="store_true", help="Print the full comparison as JSON")
    p.add_argument("--add-to", type=Path, metavar="PAIR", help="Add both summaries to this paired recording")
    p.add_argument("-o", "--output", type=Path, help="Where to write the recording from --add-to")


def run(args) -> int:
    if bool(args.add_to) != bool(args.output):
        raise ValueError("Use --add-to PAIR and -o OUTPUT together")
    if not args.add_to and "-" in args.models:
        raise ValueError("Comparing needs two models. Use - only with --add-to")
    a, b = load_policies(args.models, args.info)
    if args.add_to:
        from .artifacts import read_json, validate
        from .recorder import _write_json

        episodes = read_json(args.add_to)
        episodes = episodes if isinstance(episodes, list) else [episodes]
        for ep in episodes:
            validate(ep)
        attach(episodes, [a, b])
        for ep in episodes:
            validate(ep)
        _write_json(args.output, episodes)
        print(f"Wrote {args.output} with model info for {'both policies' if a and b else 'one policy'}.")
    elif args.json:
        print(json.dumps({"a": a, "b": b, **compare(a, b)}, indent=2))
    else:
        print(as_text(a, b))
    return 0
