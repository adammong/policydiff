"""Describe the model behind a policy: its size, inputs and structure.

PyTorch and safetensors files are read from their index, so a multi-gigabyte checkpoint
takes a moment and little memory. No model code is run. PyTorch files are read by an
allow-list, and every class they name becomes an inert stand-in.
"""

from __future__ import annotations

import io
import json
import math
import pickle
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MAX_INDEX = 100_000_000  # bytes of index to read before giving up, the same limit safetensors uses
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
# A normalizer's statistics, such as actor_obs_normalization._mean or normalize_inputs.buffer_state.std.
STATISTIC = re.compile(r"(^|[._])(un)?normaliz\w*\..*?(?<=[._])_?(mean|var|std|count|min|max|q\d+)$|(^|\.)(un)?normalize_\w+\.buffer_")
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
    """Stands in for any class a pickle names. It only remembers the name and the saved fields."""

    path = ""

    def __new__(cls, *_args, **_kwargs):
        obj = object.__new__(cls)
        obj.state = {}
        return obj

    def __init__(self, *_args, **_kwargs):
        pass

    # A pickle may treat a stand-in as a list, a dict or a set.
    def append(self, _item):
        pass

    def extend(self, _items):
        pass


@dataclass(frozen=True)
class _Storage:
    dtype: str
    key: str


@dataclass(frozen=True)
class _TensorRef:
    dtype: str
    shape: tuple[int, ...]
    key: tuple


_STORAGE = {
    "Float": "float32", "Double": "float64", "Half": "float16", "BFloat16": "bfloat16", "Long": "int64",
    "Int": "int32", "Short": "int16", "Char": "int8", "Byte": "uint8", "Bool": "bool",
    "QInt8": "qint8", "QUInt8": "quint8", "QInt32": "qint32", "QUInt4x2": "quint4x2", "QUInt2x4": "quint2x4",
}


def _shape(size: Any) -> tuple[int, ...]:
    """Check a tensor's shape, so that a made-up one can't cause trouble later."""
    if not isinstance(size, (tuple, list)) or len(size) > 32:
        raise ValueError("a tensor has a bad shape")
    if not all(isinstance(n, int) and not isinstance(n, bool) and 0 <= n < 10**15 for n in size) or math.prod(size) > 10**15:
        raise ValueError("a tensor has a bad shape")
    return tuple(size)


def _tensor_ref(storage, offset=0, size=(), *_rest):
    if not isinstance(storage, _Storage) or not isinstance(offset, int):
        raise ValueError("a tensor has no storage")
    shape = _shape(size)
    return _TensorRef(storage.dtype, shape, (storage.key, offset, shape))


def _typed_tensor_ref(storage, offset, size, _stride, _grad, _hooks, dtype, *_rest):
    """Newer types, such as float8, are named beside the storage."""
    ref = _tensor_ref(storage, offset, size)
    name = dtype.path.rsplit(".", 1)[-1] if isinstance(dtype, type) and issubclass(dtype, _Inert) else ref.dtype
    return _TensorRef(name, ref.shape, ref.key)


def _parameter(data=None, *_rest):
    return data


def _is_key(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bytes))


def _dict(pairs=(), *_rest):
    """An OrderedDict. Nested tuples as keys can take forever to hash, so those entries are dropped."""
    pairs = pairs.items() if isinstance(pairs, dict) else pairs
    return {k: v for k, v in pairs if _is_key(k)}


_CALLS = {
    ("collections", "OrderedDict"): _dict,
    ("torch._utils", "_rebuild_tensor"): _tensor_ref,
    ("torch._utils", "_rebuild_tensor_v2"): _tensor_ref,
    ("torch._utils", "_rebuild_tensor_v3"): _typed_tensor_ref,
    ("torch._utils", "_rebuild_qtensor"): _tensor_ref,
    ("torch._utils", "_rebuild_parameter"): _parameter,
    ("torch._utils", "_rebuild_parameter_with_state"): _parameter,
}


class _Budget:
    """A file that refuses to give out more than a fixed number of bytes."""

    def __init__(self, fh, limit: int = MAX_INDEX):
        self.fh, self.left = fh, limit

    def _spend(self, data: bytes) -> bytes:
        self.left -= len(data)
        if self.left < 0:
            raise ValueError("its index is too large")
        return data

    def read(self, n: int = -1) -> bytes:
        return self._spend(self.fh.read(self.left + 1 if n < 0 else min(n, self.left + 1)))

    def readline(self) -> bytes:
        return self._spend(self.fh.readline(self.left + 1))


# The Python version of the unpickler, because parts of the C one can't be overridden.
class _ShapeUnpickler(pickle._Unpickler):
    """Reads a PyTorch pickle by an allow-list. It never imports, calls or changes what the file names.

    Only the functions in _CALLS run. Every other name becomes an _Inert stand-in.
    """

    def __init__(self, fh):
        super().__init__(fh if isinstance(fh, _Budget) else _Budget(fh))

    def find_class(self, module, name):
        if (module, name) in _CALLS:
            return _CALLS[module, name]
        if module == "torch._utils" and name.startswith("_rebuild"):
            raise ValueError(f"it stores weights in a way that isn't supported yet ({name})")
        if module.startswith("torch") and name.endswith("Storage"):
            return _Storage(_STORAGE.get(name[: -len("Storage")], name[: -len("Storage")].lower()), "")
        return type("Inert", (_Inert,), {"path": f"{module}.{name}"})

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) < 3 or not isinstance(pid[2], (str, int)):
            raise ValueError("a tensor has no storage")
        return _Storage(pid[1].dtype if isinstance(pid[1], _Storage) else "unknown", str(pid[2]))

    def get_extension(self, _code):
        raise ValueError("it uses pickle extensions")

    dispatch = dict(pickle._Unpickler.dispatch)

    def load_reduce(self):
        args, func = self.stack.pop(), self.stack[-1]
        if not isinstance(args, tuple):
            raise ValueError("it is damaged")
        if any(func is f for f in _CALLS.values()):
            self.stack[-1] = func(*args)
        elif isinstance(func, type) and issubclass(func, _Inert):
            self.stack[-1] = func()
        else:
            self.stack[-1] = None

    def _new(self, cls):
        return cls() if isinstance(cls, type) and issubclass(cls, _Inert) else None

    def load_newobj(self):
        self.stack.pop()
        self.stack[-1] = self._new(self.stack[-1])

    def load_newobj_ex(self):
        self.stack.pop()
        self.stack.pop()
        self.stack[-1] = self._new(self.stack[-1])

    def _instantiate(self, klass, _args):  # INST and OBJ
        self.append(self._new(klass))

    def load_build(self):
        state, obj = self.stack.pop(), self.stack[-1]
        if isinstance(obj, _Inert) and isinstance(state, dict):
            obj.state = state

    def _put(self, target, items):
        if isinstance(target, dict):
            for k, v in zip(items[::2], items[1::2]):
                if _is_key(k):
                    target[k] = v

    def load_setitem(self):
        value, key = self.stack.pop(), self.stack.pop()
        self._put(self.stack[-1], [key, value])

    def load_setitems(self):
        items = self.pop_mark()
        self._put(self.stack[-1], items)

    def load_dict(self):
        items, made = self.pop_mark(), {}
        self._put(made, items)
        self.append(made)

    def load_additems(self):
        items = self.pop_mark()
        if isinstance(self.stack[-1], set):
            self.stack[-1].update(i for i in items if _is_key(i))

    def load_frozenset(self):
        self.append(frozenset(i for i in self.pop_mark() if _is_key(i)))

    def load_bytearray8(self):
        raise ValueError("it is damaged")

    for _op, _load in (
        (pickle.REDUCE, load_reduce), (pickle.NEWOBJ, load_newobj), (pickle.NEWOBJ_EX, load_newobj_ex), (pickle.BUILD, load_build),
        (pickle.SETITEM, load_setitem), (pickle.SETITEMS, load_setitems), (pickle.DICT, load_dict), (pickle.ADDITEMS, load_additems),
        (pickle.FROZENSET, load_frozenset), (pickle.BYTEARRAY8, load_bytearray8),
    ):
        dispatch[_op[0]] = _load
    del _op, _load


def _torch_payload(source: Any, depth: int = 0) -> tuple[Any, dict[str, str]]:
    """Return (the saved object with shapes in place of tensors, {source file: text})."""
    if not zipfile.is_zipfile(source):
        if isinstance(source, Path):
            with source.open("rb") as fh:
                return _torch_legacy(fh), {}
        source.seek(0)
        return _torch_legacy(source), {}
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        index = next((n for n in names if n.endswith("data.pkl")), None)
        if index is None:  # Stable-Baselines3 keeps the PyTorch file inside another zip
            inner = next((n for n in names if n.endswith(("policy.pth", ".pt"))), None)
            if inner is None or depth:
                raise ValueError("it isn't a PyTorch file")
            with archive.open(inner) as fh:
                if archive.getinfo(inner).compress_type == zipfile.ZIP_STORED:
                    return _torch_payload(fh, 1)  # read in place, however large it is
                return _torch_payload(io.BytesIO(_Budget(fh).read()), 1)
        code, left = {}, 8_000_000
        for name in (n for n in names if n.endswith(".py")):
            with archive.open(name) as fh:
                data = _Budget(fh, left).read()
            left -= len(data)
            code[name] = data.decode("utf-8", "replace")
        with archive.open(index) as fh:
            return _ShapeUnpickler(fh).load(), code


def _torch_legacy(fh) -> Any:
    """Files saved before PyTorch 1.6: a magic number, version and system info, then the object."""
    fh = _Budget(fh)
    if _ShapeUnpickler(fh).load() != 0x1950A86A20F9469CFC6C:
        raise ValueError("it isn't a PyTorch file")
    _ShapeUnpickler(fh).load()
    _ShapeUnpickler(fh).load()
    return _ShapeUnpickler(fh).load()


def _plain_tree(raw: Any) -> Any:
    """Copy nested dicts, without optimizer state, whatever it is called.

    A tiny file can refer to one dict from many places, so the copy has a size limit.
    """
    left = 1_000_000

    def copy(value, depth):
        nonlocal left
        if not isinstance(value, dict):
            return value
        left -= len(value) + 1
        if left < 0 or depth > 50:
            raise ValueError("it is nested too deeply")
        return {str(k): copy(v, depth + 1) for k, v in value.items()
                if not (isinstance(v, dict) and "state" in v and "param_groups" in v)}

    return copy(raw, 0)


def _state_tensors(raw: Any) -> list[Tensor]:
    from .artifacts import _unwrap_state_dict

    if isinstance(raw, _Inert):
        raw = raw.state
    raw = _plain_tree(raw)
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
    classes: dict[str, str] = {}  # {class path: its source}
    for name, text in code.items():
        module = name.partition("code/")[2][:-3].replace("/", ".")
        starts = [m for m in re.finditer(r"^(?:class|def) (\w+)", text, re.M)]
        for m, after in zip(starts, [*(n.start() for n in starts[1:]), len(text)]):
            classes.setdefault(f"{module}.{m.group(1)}", text[m.start() : after])
    visits = 0

    def source(obj: _Inert) -> str:
        return classes.get(obj.path, "")

    def walk(obj: _Inert, prefix: str, depth: int) -> list[dict[str, Any]]:
        nonlocal visits
        visits += 1
        if depth > 50 or visits > 20_000:
            raise ValueError("it has too many modules")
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
            kind, first = _module_name(obj), layers[0]
            if len(layers) == 1 and kind.startswith("ConvTranspose") and "kernel" in first:
                first.update(op=kind, **{"in": first["out"], "out": first["in"]})
            elif len(layers) == 1 and kind == "Embedding" and first["op"] == "Linear":
                first.update(op=kind, **{"in": first["out"], "out": first["in"]})
            for side, word in (("in", "in_channels"), ("out", "out_channels")):  # weights alone hide grouped channels
                stated = re.search(rf"^  {word} : Final\[int\] = (\d+)$", source(obj), re.M)
                if stated and "kernel" in first:
                    first[side] = int(stated.group(1))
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
    output = _script_flow(source(root), set(children), parts)
    if loose:
        name = "network" if not parts else "other"
        while any(p.id == name for p in parts):
            name += "_"
        parts.append(Part(name, loose))
    return tensors, parts, output


def _script_flow(text: str, children: set[str], parts: list[Part]) -> str | None:
    """Fill in what feeds each part from straight-line code, and return the part that gives the output."""
    match = re.search(r"  def forward\([^)]*?\) -> [^:]+:\n(.*?)(?=\n  def |\Z)", text, re.S)
    if not match or len(match.group(1)) > 200_000 or re.search(r"^\s+(if|for|while|with)\b", match.group(1), re.M):
        return None
    args = re.findall(r"(\w+): (?!__torch__)", re.search(r"def forward\((.*?)\) ->", text, re.S).group(1))
    known = {p.id for p in parts}
    modules: dict[str, str] = {}
    flows: dict[str, set[str]] = {a: {"input" if len(args) == 1 else a} for a in args}
    feeds: dict[str, set[str]] = {}

    def sources(expr: str) -> set[str]:
        while True:  # innermost calls first, so nested parts resolve before the ones around them
            call = re.search(r"\(?(?<!\w)(?:self\.)?(\w+)\)?\.forward\(([^()]*)\)", expr)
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
        # LSTM names every layer and direction (weight_ih_l0_reverse); LSTMCell has only weight_ih.
        steps = [m for leaf in own if (m := re.fullmatch(r"weight_ih(?:_l(\d+)(_reverse)?)?", leaf))]
        if steps:
            first = own[steps[0].group()].shape
            back = own.get(steps[0].group().replace("_ih", "_hh"))
            projected = own.get(steps[0].group().replace("_ih", "_hr"))
            hidden = projected.shape[1] if projected else back.shape[-1] if back else 0
            op = {4: "LSTM", 3: "GRU", 1: "RNN"}.get(first[0] // max(hidden, 1), "Recurrent")
            layer = {"op": op, "in": first[-1], "out": projected.shape[0] if projected else hidden}
            deep = len({m.group(1) for m in steps})
            if deep > 1:
                layer["depth"] = deep
            if any(m.group(2) for m in steps):
                layer["directions"] = 2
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
    return [(int(s), "") if re.fullmatch(r"[0-9]{1,9}", s) else (-1, s) for s in name.split(".")]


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
        shape = _shape(info["shape"])
        found.append(Tensor(name, _SAFE_TYPES.get(info["dtype"], info["dtype"].lower()), shape))
    return found


# --- ONNX --------------------------------------------------------------------------------------


def _onnx(path: Path) -> tuple[list[Tensor], list[Part], str | None, dict[str, int | None]]:
    """Layers, activations and connections from an ONNX graph, without its weights where they are stored apart."""
    from onnx import TensorProto

    from .artifacts import load_onnx

    graph = load_onnx(path, tensors=False).graph

    def tensor(name, proto):
        kind = TensorProto.DataType.Name(proto.data_type).lower()
        return Tensor(name, {"float": "float32", "double": "float64"}.get(kind, kind), _shape(list(proto.dims)))

    init = {t.name: tensor(t.name, t) for t in graph.initializer}
    for node in graph.node:  # some exporters keep weights in Constant nodes
        for a in node.attribute if node.op_type == "Constant" and node.output else ():
            if a.name == "value" and len(a.t.dims) >= 2:
                init[node.output[0]] = tensor(node.output[0], a.t)
    learned: dict[str, Tensor] = {}
    inputs = [v for v in graph.input if v.name not in init]
    alias = {v.name: "input" if len(inputs) == 1 else v.name for v in inputs}
    flows: dict[str, set[str]] = {v.name: {alias[v.name]} for v in inputs}
    parts: dict[str, Part] = {}
    feeds: dict[str, set[str]] = {}
    same: dict[str, tuple[str, bool]] = {}  # a copy of a weight -> (its name, whether it is turned on its side)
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
        named = [(i, *same.get(i, (i, False))) for i in node.input]
        weights = [w for _, w, _ in named if w in init]
        attrs = {a.name: a for a in node.attribute}
        shapes = [init[w].shape for w in weights]
        size = sum(init[w].size for w in weights)
        kind = node.op_type
        if kind in ("Identity", "Transpose", "Cast", "DequantizeLinear") and named and named[0][1] in init:
            _, weight, turned = named[0]
            perm = list(attrs["perm"].ints) if "perm" in attrs else None
            swap = kind == "Transpose" and len(init[weight].shape) == 2 and perm in (None, [1, 0])
            same[node.output[0]] = (weight, turned != swap)
        elif kind in ("MatMul", "Gemm") and shapes and len(shapes[0]) == 2:
            at = next(k for k, (_, w, _) in enumerate(named) if w in init)
            turned = named[at][2]
            if kind == "Gemm":
                turned ^= bool("transB" in attrs and attrs["transB"].i) if at else not ("transA" in attrs and attrs["transA"].i)
            elif at == 0:  # weight @ x
                turned = not turned
            n_in, n_out = shapes[0][::-1] if turned else shapes[0]
            layer = {"op": "Linear", "in": n_in, "out": n_out, "parameters": size}
            add(node, layer, weights)
            if kind == "MatMul":
                last[node.output[0]] = layer
        elif kind == "Gather" and named[0][1] in init and len(shapes[0]) == 2 and init[weights[0]].dtype in FLOATS:
            rows, width = shapes[0]
            into = flows.get(node.input[1], set()) if len(node.input) > 1 else set()
            if into:  # looking up a constant is not an embedding
                add(node, {"op": "Embedding", "in": rows, "out": width, "parameters": init[weights[0]].size}, weights[:1])
        elif kind == "Add" and len(weights) == 1 and any(i in last for i in node.input) and init[weights[0]].size == last[next(i for i in node.input if i in last)]["out"]:
            made = next(i for i in node.input if i in last)
            last.pop(made)["parameters"] += size
            learned[weights[0]] = init[weights[0]]
            flows[node.output[0]] = flows[made]
        elif kind in ("Conv", "ConvTranspose") and shapes and len(shapes[0]) > 2:
            groups = attrs["group"].i if "group" in attrs else 1
            a, b = shapes[0][:2]
            n_in, n_out = (b * groups, a) if kind == "Conv" else (a, b * groups)
            add(node, {"op": f"{kind}{len(shapes[0]) - 2}d", "in": n_in, "out": n_out, "kernel": list(shapes[0][2:]), "parameters": size}, weights)
        elif kind in ("LSTM", "GRU", "RNN") and len(named) > 2 and named[1][1] in init and len(init[named[1][1]].shape) == 3:
            # Slots 1 to 3 hold the weights and slot 7 the peepholes. The rest are starting states.
            own = [named[k][1] for k in (1, 2, 3, 7) if k < len(named) and named[k][1] in init]
            directions, _, n_in = init[own[0]].shape
            hidden = attrs["hidden_size"].i if "hidden_size" in attrs else init[named[2][1]].shape[-1]
            add(node, {"op": kind, "in": n_in, "out": hidden, **({"directions": 2} if directions == 2 else {}),
                       "parameters": sum(init[w].size for w in own)}, own)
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

    def width(v) -> int | None:
        """The length of a plain feature vector. Images and token lists have no such number."""
        kind = v.type.tensor_type
        dims = [d.dim_value for d in kind.shape.dim]
        plain = kind.elem_type in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16, TensorProto.BFLOAT16)
        return dims[-1] if plain and dims and dims[-1] > 0 and len(dims) <= 3 and all(d in (0, 1) for d in dims[:-1]) else None

    sizes = {alias[v.name]: width(v) for v in inputs}
    if graph.output:
        sizes["output"] = width(graph.output[0])
    return list(learned.values()), list(parts.values()), next(iter(made)) if len(made) == 1 else None, sizes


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
    except UnicodeDecodeError as exc:
        raise ValueError(f"Can't read the model {path.name}: it is damaged or not a supported format") from exc
    except ValueError as exc:
        raise ValueError(f"Can't read the model {path.name}: {exc}") from exc
    except (pickle.UnpicklingError, EOFError, KeyError, IndexError, TypeError, AttributeError, struct.error,
            zipfile.BadZipFile, zlib.error, NotImplementedError, StopIteration, RecursionError, OverflowError) as exc:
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
        tensors = [t for t in tensors if t.dtype not in ("bool", "int64", "int32", "int16") and not BUFFER.search(t.name) and not STATISTIC.search(t.name)]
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
    if kind == "onnx":  # the graph states its own sizes
        taken, given = dims.get("input"), dims.get("output")
    else:
        by_id = {p.id: p for p in parts}
        plain = ("Linear", "LSTM", "GRU", "RNN")
        firsts = [next((x for x in p.layers if "in" in x), {}) for p in parts if p.inputs == ["input"]]
        taken = max((x["in"] for x in firsts if x.get("op") in plain), default=0)
        at, given = output, None
        for _ in parts:  # a last step such as tanh has no size of its own
            if at not in by_id:
                break
            given = next((x["out"] for x in reversed(by_id[at].layers) if "out" in x), None)
            before = by_id[at].inputs or []
            if given or len(before) != 1:
                break
            at = before[0]
    if taken:
        facts["inputs"] = fact(taken)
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
    if not isinstance(policy.get("output", ""), str):
        return "its output needs to be a part's name"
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
            or any(k in x and not _is_count(x[k]) for k in ("in", "out", "parameters", "count", "depth", "directions"))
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


def _worth(layer: dict[str, Any]) -> int:
    return 4 if layer.get("parameters") else 1


def align(a: list[dict], b: list[dict]) -> tuple[list[tuple[dict | None, dict | None]], float]:
    """Line up two lists of layers in order, and say how alike they are from 0 to 1."""
    if len(a) * len(b) > 4_000_000:
        raise ValueError("These models have too many layers to line up")
    ka, kb = [_key(x) for x in a], [_key(x) for x in b]
    best = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]

    def score(i, j):  # an activation has no size, so a match says little
        return _worth(a[i]) if ka[i] == kb[j] else 1 if a[i]["op"] == b[j]["op"] else 0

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
    return rows, best[0][0] / max(sum(map(_worth, a)), sum(map(_worth, b)), 1)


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
    roles = [(lambda m, p: p["id"] == m.get("output"), 0.3), (lambda m, p: p.get("inputs") == ["input"], 0.5)]
    for role, enough in roles:  # the same job, if the layers are alike too
        x, y = next((p for p in pa if role(a, p)), None), next((p for p in pb if role(b, p)), None)
        if x and y and align(x["layers"], y["layers"])[1] >= enough:
            take(x, y)
    big = sum(len(p["layers"]) for p in pa) * sum(len(p["layers"]) for p in pb) > 4_000_000
    alike = [] if big else sorted(
        ((align(x["layers"], y["layers"])[1], -i, -j, x, y) for i, x in enumerate(pa) for j, y in enumerate(pb)),
        key=lambda r: r[:3], reverse=True,
    )
    for s, _, _, x, y in alike:
        if s >= 0.5 and any(p is x for p in pa) and any(p is y for p in pb):
            take(x, y)
    rows = []
    in_b = {id(y): x for x, y in pairs}
    in_a = {id(x): y for x, y in pairs}
    names = {x["id"]: y["id"] for x, y in pairs}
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
        fed = bool(x and y and x.get("inputs") and y.get("inputs")) and {names.get(i, i) for i in x["inputs"]} != set(y["inputs"])
        rows.append({
            "a": x and x["id"], "b": y and y["id"],
            "status": _status(x, y, not fed and all(r["status"] == "same" for r in layers)),
            "inputs_differ": fed,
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
            else (x["value"], x.get("unit") or "") == (y["value"], y.get("unit") or "")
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


def _number(value: float) -> str:
    if value and abs(value) < 1e-3:
        digits, power = f"{value:.2e}".split("e")
        return f"{float(digits):g}e{int(power)}"
    text = f"{value:,.6f}"
    return text.rstrip("0").rstrip(".")


def show_fact(key: str, fact: dict[str, Any] | None) -> str:
    if not fact:
        return "Not provided"
    value, unit = fact["value"], fact.get("unit")
    if key == "precision":
        total = sum(value.values()) or 1
        text = ", ".join(t if len(value) == 1 else f"{t} {math.floor(n / total * 100 + 0.5)}%" for t, n in sorted(value.items(), key=lambda v: (-v[1], v[0])))
    elif key == "file_size":
        text = next((f"{value / s:.1f} {u}" for s, u in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")) if value >= s), f"{value} bytes")
    else:
        text = _number(value) if isinstance(value, (int, float)) else value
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
    text += f", {layer['depth']} deep" if "depth" in layer else ""
    return text + (", both directions" if layer.get("directions") == 2 else "")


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
            note = f"{times:.0f} times" if times >= 10 else f"{times:.2g} times" if times >= 2 else "under 1% apart" if abs(times - 1) < 0.005 else f"{times - 1:+.0%}"
        rows.append((LABELS.get(f["key"], f["key"].replace("_", " ").capitalize()), show_fact(f["key"], x), show_fact(f["key"], y), note))
    for part in result["parts"]:
        rows.append(None)
        name = part["a"] or part["b"]
        rows.append((name, part["a"] or "none", part["b"] or "none", part["status"] + (", different inputs" if part["inputs_differ"] else ", same parameter count" if part["status"] == "changed" and _same_size(part) else "")))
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
    if args.models == ["-", "-"]:
        raise ValueError("Give at least one model")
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
