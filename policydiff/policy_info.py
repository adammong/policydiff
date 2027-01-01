"""Describe the model behind a policy: its size, inputs and structure.

PyTorch and safetensors files are read from their index, so a multi-gigabyte checkpoint
takes a moment and little memory. No model code is run. PyTorch files are read by an
allow-list, and every class they name becomes an inert stand-in.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import pickle
import re
import shutil
import struct
import sys
import textwrap
import zipfile
import zlib
from collections import ChainMap, Counter
from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from . import normalization, policy_config, policy_roles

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
INCOMPLETE = "the file is incomplete; it may not have finished downloading"


@dataclass
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    shared: Any = None  # tensors with the same key are one tensor stored under two names
    count: int | None = None  # parameters, where a packed (quantized) shape doesn't say
    packed: str = ""  # "unsized": only the count is known. "unknown": not even that
    at: tuple | None = None  # (file, start, end) of its data in a safetensors file

    @property
    def size(self) -> int:
        return math.prod(self.shape) if self.count is None else self.count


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
    helpers: tuple = field(default=(), compare=False)  # storages of its quantization scales and zero points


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
    return _TensorRef(_named_type(dtype) or ref.dtype, ref.shape, ref.key)


def _quantized_ref(storage, offset, size, stride, quantizer, *_rest):
    ref = _tensor_ref(storage, offset, size)
    scales = quantizer if isinstance(quantizer, tuple) else ()
    return replace(ref, helpers=tuple(x.key[0] for x in scales if isinstance(x, _TensorRef)))


def _parameter(data=None, *_rest):
    return data


def _named_type(dtype: Any) -> str | None:
    """"float16" for the stand-in of torch.float16."""
    return dtype.path.rsplit(".", 1)[-1] if isinstance(dtype, type) and issubclass(dtype, _Inert) else None


def _device_ref(data, dtype=None, *_rest):
    """A tensor saved from a device such as XLA: a CPU tensor, and the type it had."""
    if not isinstance(data, _TensorRef):
        raise ValueError("it stores weights in a way that isn't supported yet (from a device)")
    return replace(data, dtype=_named_type(dtype) or data.dtype)


def _subclass_ref(func, _type, args, _state=None):
    """A tensor with Python attributes, such as FSDP leaves. Only the plain rebuild it names is run."""
    if not any(func is f for f in (_tensor_ref, _typed_tensor_ref, _quantized_ref, _parameter)) or not isinstance(args, tuple):
        raise ValueError("it stores weights in a way that isn't supported yet (a tensor subclass)")
    return func(*args)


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
    ("torch._utils", "_rebuild_qtensor"): _quantized_ref,
    ("torch._utils", "_rebuild_device_tensor_from_cpu_tensor"): _device_ref,
    ("torch._tensor", "_rebuild_from_type_v2"): _subclass_ref,
    ("collections", "defaultdict"): lambda *_: {},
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
        self.storages: dict[str, tuple[str, int]] = {}  # {key: (type, how many values)}

    def find_class(self, module, name):
        if (module, name) in _CALLS:
            return _CALLS[module, name]
        if (module == "torch" or module.startswith("torch.")) and name.startswith("_rebuild"):
            raise ValueError(f"it stores weights in a way that isn't supported yet ({name})")
        if module.startswith("torch") and name.endswith("Storage"):
            return _Storage(_STORAGE.get(name[: -len("Storage")], name[: -len("Storage")].lower()), "")
        return type("Inert", (_Inert,), {"path": f"{module}.{name}"})

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) < 3 or not isinstance(pid[2], (str, int)):
            raise ValueError("a tensor has no storage")
        dtype = pid[1].dtype if isinstance(pid[1], _Storage) else "unknown"
        self.storages[str(pid[2])] = (dtype, pid[4] if len(pid) > 4 and _is_count(pid[4]) else 0)
        return _Storage(dtype, str(pid[2]))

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
        elif isinstance(obj, _Inert) and obj.path == "torch.ScriptObject" and isinstance(state, tuple) and len(state) == 2:
            obj.state = {"packed": state[0], "class": state[1]}  # quantized weights, packed for the CPU
            _mark_repeated_biases(obj)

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


def _torch_payload(source: Any, depth: int = 0) -> tuple[Any, dict[str, str], dict[str, tuple[str, int]]]:
    """Return (the saved object with shapes in place of tensors, {source file: text}, its storages).

    A TorchScript file's frozen constants are among the storages, under keys no tensor has.
    """
    if not zipfile.is_zipfile(source):
        if isinstance(source, Path):
            with source.open("rb") as fh:
                return _torch_payload(fh, depth)
        source.seek(0)
        if source.read(4) == b"PK\x03\x04":  # a zip lists its contents at the end
            raise ValueError(INCOMPLETE)
        source.seek(0)
        saved, storages = _torch_legacy(source)
        return saved, {}, storages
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
            unpickler = _ShapeUnpickler(fh)
            saved = unpickler.load()
        storages = unpickler.storages
        constants = next((n for n in names if n.endswith("constants.pkl")), None) if code else None
        if constants:  # torch.jit.freeze moves the weights here
            with archive.open(constants) as fh:
                frozen = _ShapeUnpickler(fh)
                weights = [v for v in _refs(frozen.load()) if len(v.shape) > 1]
            storages |= {f"constant {v.key[0]}": (v.dtype, 0) for v in weights}
        return saved, code, storages


def _torch_legacy(fh) -> tuple[Any, dict[str, tuple[str, int]]]:
    """Files saved before PyTorch 1.6: a magic number, version and system info, then the object."""
    raw, budget = fh, _Budget(fh)
    if _ShapeUnpickler(budget).load() != 0x1950A86A20F9469CFC6C:
        raise ValueError("it isn't a PyTorch file")
    try:
        _ShapeUnpickler(budget).load()
        _ShapeUnpickler(budget).load()
        unpickler = _ShapeUnpickler(budget)
        saved = unpickler.load()
        keys = _ShapeUnpickler(budget).load()  # after it, each storage: its length, then its values
    except EOFError as exc:
        raise ValueError(INCOMPLETE) from exc
    sizes = [unpickler.storages.get(k, ("", 0)) for k in keys if isinstance(k, str)]
    needed = raw.tell() + sum(8 + n * _WIDTH.get(dtype, 0) for dtype, n in sizes)
    if raw.seek(0, 2) < needed:
        raise ValueError(INCOMPLETE)
    return saved, unpickler.storages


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
        return {name: copy(v, depth + 1) for k, v in value.items() if not _is_optimizer(v)
                for name, v in _unpacked(str(k), v)}

    return copy(raw, 0)


def _is_optimizer(value: Any) -> bool:
    return isinstance(value, dict) and "state" in value and "param_groups" in value


def _linear_pack(value: Any) -> tuple | None:
    """(weight, bias or None) of a packed linear layer."""
    if isinstance(value, _Inert) and str(value.state.get("class", "")).endswith(".LinearPackedParamsBase"):
        value = value.state.get("packed")
    good = isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], _TensorRef)
    return tuple(value) if good and (value[1] is None or isinstance(value[1], _TensorRef)) else None


def _cell_pack(value: Any) -> tuple | None:
    """(input weights, recurrent weights) of one layer of a quantized LSTM or GRU, each a packed linear layer.

    The bias list beside them repeats the packed biases, so it isn't counted.
    """
    if not isinstance(value, _Inert) or not str(value.state.get("class", "")).endswith(".CellParamsBase"):
        return None
    saved = value.state.get("packed")
    if not isinstance(saved, (tuple, list)) or not saved or saved[0] != "quantized_dynamic":
        return None
    packs = [_linear_pack(x) for x in saved[-1]] if len(saved) > 2 and isinstance(saved[1], list) and isinstance(saved[-1], list) else []
    return tuple(packs) if len(packs) == 2 and all(packs) else None


def _mark_repeated_biases(cell: _Inert) -> None:
    """A quantized LSTM or GRU layer lists its biases again beside its packed weights. Note them as repeats."""
    if packs := _cell_pack(cell):
        again = tuple(x.key[0] for x in cell.state["packed"][1] if isinstance(x, _TensorRef))
        weight, bias = packs[0]
        cell.state["packed"][-1][0].state["packed"] = (replace(weight, helpers=weight.helpers + again), bias)


def _unpacked(key: str, value: Any) -> Iterable[tuple[str, Any]]:
    """One saved entry, with the packed weights of quantize_dynamic under the names they had before."""
    owner, _, leaf = key.rpartition(".")
    packs: list[tuple[str, str, tuple]] = []  # (module, name suffix, (weight, bias))
    if leaf == "_packed_params" and owner.rsplit(".", 1)[-1] == "_packed_params" and (pack := _linear_pack(value)):
        packs = [(owner.rpartition(".")[0], "", pack)]
    elif leaf == "_packed_weight" and owner.rsplit(".", 1)[-1] == "_packed_params" and isinstance(value, _TensorRef):
        packs = [(owner.rpartition(".")[0], "", (value, None))]  # an embedding
    elif leaf in ("_packed_weight_ih", "_packed_weight_hh") and (pack := _linear_pack(value)):
        packs = [(owner, leaf[-3:], pack)]  # LSTMCell and its kin
    elif leaf == "param" and (cells := _cell_pack(value)):
        packs = [(owner, "_ih", cells[0]), (owner, "_hh", cells[1])]
    if not packs:
        yield key, value
        return
    for module, suffix, (weight, bias) in packs:
        prefix = module + "." if module else ""
        yield f"{prefix}weight{suffix}", weight
        if bias is not None:
            yield f"{prefix}bias{suffix}", bias


def _refs(value: Any) -> Iterable[_TensorRef]:
    for _, ref in _walk(value):
        if ref is not None:
            yield ref


def _walk(value: Any) -> Iterable[tuple[tuple[str, ...], _TensorRef | None]]:
    """Every tensor anywhere in a saved object, with the names on the way to it. Each container is visited once."""
    todo: list[tuple[tuple[str, ...], Any]] = [((), value)]
    seen: set[int] = set()
    steps = 0
    while todo:
        path, item = todo.pop()
        steps += 1
        if steps > 3_000_000 or len(path) > 100:
            raise ValueError("it is nested too deeply")
        if isinstance(item, _TensorRef):
            yield path, item
            continue
        if isinstance(item, _Inert):
            inside: Any = item.state
        else:
            inside = item
        if not isinstance(inside, (dict, list, tuple, set)) or id(inside) in seen:
            continue
        if _is_optimizer(inside):
            path = (*path, "optimizer")
        seen.add(id(inside))
        pairs = inside.items() if isinstance(inside, dict) else (("", x) for x in inside)
        for key, child in pairs:
            name = str(key)[:_LONGEST_KEY] if isinstance(key, (str, int)) else ""
            todo.append(((*path, name) if name not in ("", "_modules", "_parameters") else path, child))


_LONGEST_KEY = 300
# Saved beside the weights by training code. None of them is a network of the model.
_NOT_WEIGHTS = {
    "_buffers", "callbacks", "loops", "hyper_parameters", "datamodule_hyper_parameters", "metrics", "rng_state", "amp",
    "stats", "statistics", "norm_stats", "dataset_stats", "normalizer", "normalizers",
    "loss_weights", "class_weights", "cur_reward_sum", "cur_episode_length", "env_state", "env_state_dict",
}
_EMA = ("ema", "ema_model", "model_ema", "ema_state_dict")


def _unread(raw: Any, storages: dict[str, tuple[str, int]], tensors: list[Tensor], buffers: set[str]) -> str | None:
    """Where the file keeps weights that were not read, or None.

    Every stored float or quantized tensor must be one we read, or be known to be something else.
    """
    from .artifacts import _IGNORED_STATE_KEYS

    read = {t.shared[0] for t in tensors}
    missing = {k for k, (dtype, _) in storages.items() if dtype not in ("bool", "int64", "int32", "int16", "uint8")}
    missing -= read | buffers
    if not missing:
        return None
    # Read tensors without up to three wrappers, such as model.module, to match them with an averaged copy.
    twins = {(".".join(p[i:]), t.shape) for t in tensors if (p := t.name.split(".")) for i in range(min(len(p), 4))}
    where = {k: "" for k in missing}
    for path, ref in _walk(raw):
        missing.difference_update(ref.helpers)
        key = ref.key[0]
        if key not in missing:
            continue
        dotted = ".".join(path)
        names = dotted.split(".")
        copied = names[0] in _EMA and any((".".join(names[i:]), ref.shape) in twins for i in range(1, min(len(names), 6)))
        if (
            0 in ref.shape or copied or len(path) == 1 and not ref.shape  # a lone number, such as best_loss
            or any(p in _IGNORED_STATE_KEYS or p in _NOT_WEIGHTS for p in path)
            or BUFFER.search(dotted) or STATISTIC.search(dotted)
        ):
            missing.discard(key)
        else:
            where[key] = path[0] if path else ""
    if not missing:
        return None
    named = sorted({where.get(k, "")[:60] for k in missing} - {""})
    return f"under {', '.join(named[:3])}" if named else "inside objects"


_OBSERVER = re.compile(r"(^|\.)(activation_post_process(_\d+)?|(weight|activation)_(fake_quant|observer))\.")


def _without_quant_helpers(tensors: list[Tensor]) -> list[Tensor]:
    """Leave out what PyTorch's quantization keeps beside the weights: observers, and each scale and zero point."""
    by = {t.name: t for t in tensors}
    pairs = set()
    for t in tensors:
        owner, dot, leaf = t.name.rpartition(".")
        scale = by.get(f"{owner}{dot}scale")
        if leaf == "zero_point" and t.dtype.startswith("int") and t.size == 1 and scale is not None and scale.size == 1:
            pairs |= {t.name, scale.name}
    return [t for t in tensors if t.name not in pairs and not _OBSERVER.search(t.name)]


def _quantized_by_pytorch(raw: Any, tensors: list[Tensor]) -> str | None:
    """How PyTorch's own quantization stored the weights, from their types."""
    kinds = {t.dtype for t in tensors}
    found = [name for dtype, name in (("qint8", "8-bit"), ("quint8", "8-bit"), ("quint4x2", "4-bit"), ("quint2x4", "2-bit")) if dtype in kinds]
    keys = [".".join(path) for path, _ in _walk(raw)]
    packed = any("_packed_" in k or "_all_weight_values." in k for k in keys)
    if not found and not packed:
        return None
    text = f"PyTorch {', '.join(dict.fromkeys(found))}" if found else "PyTorch dynamic float16"
    # quantize_dynamic packs a bias of zeros into a layer that had none, and the file doesn't tell them apart.
    linear = any("_packed_params._packed_params" in k for k in keys)
    return text + ("; a linear layer made without a bias is stored, and counted, with one" if linear else "")


def _state_tensors(raw: Any) -> list[Tensor]:
    from .artifacts import _unwrap_state_dict

    whole = False  # saved with torch.save(model), not model.state_dict()
    if isinstance(raw, _Inert):
        whole = True
        raw = _parameters(raw) if "_modules" in raw.state else raw.state
    elif isinstance(raw, dict):
        modules = {k for k, v in raw.items() if isinstance(v, _Inert) and "_modules" in v.state}
        if modules:
            whole = True
            raw = {k: _parameters(v) if k in modules else v for k, v in raw.items()}
    raw = _plain_tree(raw)
    found = _unwrap_state_dict(raw, is_tensor=lambda v: isinstance(v, _TensorRef))
    if whole and not found:
        raise ValueError("it is a whole saved model and its weights can't be read; save model.state_dict() instead")
    # The simulator's own state, as GEAR-SONIC saves it, isn't the model's.
    return [Tensor(k, v.dtype, v.shape, v.key) for k, v in found.items() if not k.startswith(("env_state.", "env_state_dict."))]


def _parameters(module: _Inert) -> dict[str, _TensorRef]:
    """The parameters of a whole saved module, under the names its state_dict would use."""
    found: dict[str, _TensorRef] = {}
    left = 100_000

    def walk(obj: _Inert, prefix: str, depth: int) -> None:
        nonlocal left
        own, children = obj.state.get("_parameters"), obj.state.get("_modules")
        own = own if isinstance(own, dict) else {}
        children = children if isinstance(children, dict) else {}
        left -= len(own) + len(children) + 1
        if left < 0 or depth > 50:
            raise ValueError("it has too many modules")
        found.update({f"{prefix}{k}": v for k, v in own.items() if isinstance(v, _TensorRef)})
        for key, child in children.items():
            if isinstance(child, _Inert):
                walk(child, f"{prefix}{key}.", depth + 1)

    walk(module, "", 0)
    return found


def _dropped_copies(raw: Any, tensors: list[Tensor]) -> int:
    """Count an averaged (EMA) copy saved beside the model, which is left out when the model is read."""
    if not isinstance(raw, dict) or not any(isinstance(raw.get(k), dict) for k in ("state_dict", "model_state_dict", "model")):
        return 0
    shapes = {t.name: t.shape for t in tensors}
    for key in ("ema", "ema_model", "model_ema", "ema_state_dict"):
        copy = raw.get(key)
        refs = {str(k): v for k, v in copy.items() if isinstance(v, _TensorRef)} if isinstance(copy, dict) else {}
        if refs and all(shapes.get(k) == v.shape for k, v in refs.items()):
            own = [Tensor(k, v.dtype, v.shape, v.key) for k, v in refs.items() if not (BUFFER.search(k) or STATISTIC.search(k))]
            return sum(t.size for t in _once(own) if t.dtype not in ("bool", "int64", "int32", "int16"))
    return 0


def _once(tensors: list[Tensor]) -> list[Tensor]:
    """Each stored tensor once, however many names it has."""
    first: dict[Any, Tensor] = {}
    for t in tensors:
        first.setdefault(t.shared if t.shared is not None else (t.name,), t)
    return list(first.values())


def _without_repeats(tensors: list[Tensor]) -> list[Tensor]:
    """Leave out a module saved under a second name. A single tied weight stays, as it is a layer of its own."""
    first: dict[Any, str] = {}
    pair: dict[str, tuple] = {}  # {second name: (where it sits, where the first one sits)}
    for t in tensors:
        if t.shared is None or first.setdefault(t.shared, t.name) == t.name:
            continue
        a, b = t.name.split("."), first[t.shared].split(".")
        while a and b and a[-1] == b[-1]:
            a.pop()
            b.pop()
        pair[t.name] = (tuple(a), tuple(b))
    times = Counter(pair.values())
    return [t for t in tensors if times[pair.get(t.name)] < 2]


def _training_steps(raw: Any) -> tuple[int, str] | None:
    if not isinstance(raw, dict):
        return None
    for key, unit in STEP_KEYS.items():
        value = raw.get(key)
        if _is_count(value):
            return value, unit
    return None


def _module_name(obj: _Inert) -> str:
    return obj.path.rsplit(".", 1)[-1]


# An activation written as a plain function call, such as torch.relu(x).
_CALLED = re.compile(r"(?<![\w.])(?:torch|__torch__\.torch\.nn\.functional)\.(\w+?)_?\(")
# Steps after which a value's length may no longer be that of the layer that made it.
_RESIZING = re.compile(r"(?<![\w.])(?:torch|ops\.prim|__torch__[\w.]*)\.(matmul|mm|bmm|linear|einsum|_?convolution|cat|concat|stack|split|chunk|unbind"
                       r"|sum|mean|amax|amin|max|min|argmax|argmin|topk|gather|index_select|reshape|view|flatten|squeeze|permute|transpose)\w*\(")


def _called(line: str) -> list[tuple[str, str, str | None]]:
    """Each activation called on a line: its name, its argument and the module that argument comes from, if it says."""
    found = []
    for match in _CALLED.finditer(line) if len(line) <= 2000 else ():  # a real line is short
        name = ACTIVATIONS.get(match.group(1).replace("_", ""))
        if name is None:
            continue
        depth, end = 1, match.end()
        while depth and end < len(line):
            depth += {"(": 1, ")": -1}.get(line[end], 0)
            end += 1
        argument = line[match.end() : end - 1]
        inner = re.search(r"(?<!\w)(\w+)\)?\.forward\(", argument)
        found.append((name, argument, inner and inner.group(1)))
    return found[::-1] if len(found) > 1 and found[1][1] in found[0][1] else found  # nested: inner runs first


def _forward(text: str) -> tuple[str, list[str]] | None:
    """A module's forward, if it is straight-line code: what it returns and its lines."""
    match = re.search(r"  def forward\([^)]*?\) -> ([^:]+):\n(.*?)(?=\n  def |\Z)", text, re.S)
    if not match or len(match.group(2)) > 200_000 or re.search(r"^\s+(if|for|while|with)\b", match.group(2), re.M):
        return None
    return match.group(1), [x.strip() for x in re.sub(r"\n {6,}", " ", match.group(2)).splitlines()]


def _script_activations(text: str) -> dict[str | None, list[dict[str, Any]]]:
    """Activations a module calls itself, listed after the child that runs before each one."""
    found: dict[str | None, list[dict[str, Any]]] = {}
    modules: dict[str, str] = {}
    last = None
    for line in (_forward(text) or ("", []))[1]:
        module = re.fullmatch(r'(\w+) = (?:self\.(\w+)|getattr\(self, "([^"]+)"\))', line)
        if module:
            modules[module.group(1)] = module.group(2) or module.group(3)
            continue
        for name, _, inner in _called(line):
            after = found.setdefault(modules.get(inner, inner) if inner else last, [])
            if len(after) < 50:
                after.append({"op": name})
        calls = re.findall(r"(?<!\w)(\w+)\)?\.forward\(", line)
        if calls:
            last = modules.get(calls[0], calls[0])  # the outermost call runs last
    return found


def _script_parts(root: _Inert, code: dict[str, str], buffers: set[str]) -> tuple[list[Tensor], list[Part], str | None]:
    """Walk an exported module tree. Its own source gives each class's parameters and data flow."""
    tensors: list[Tensor] = []
    classes: dict[str, str] = {}  # {class path: its source}
    for name, text in code.items():
        module = name.partition("code/")[2][:-3].replace("/", ".")
        starts = [m for m in re.finditer(r"^(?:class|def) (\w+)", text, re.M)]
        for m, after in zip(starts, [*(n.start() for n in starts[1:]), len(text)]):
            classes.setdefault(f"{module}.{m.group(1)}", text[m.start() : after])
    visits = 0
    activations: dict[str, dict[str | None, list[dict[str, Any]]]] = {}  # {class path: its own calls}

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
                    fixed = re.search(r"__buffers__ = \[(.*?)\]", source(obj), re.S)
                    if fixed and f'"{key}"' in fixed.group(1):
                        buffers.add(value.key[0])  # a buffer, such as a normalizer's mean
                    continue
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
        if not (activation or depth < 0) and obj.path not in activations:
            activations[obj.path] = _script_activations(source(obj))
        called = {} if activation or depth < 0 else activations[obj.path]
        layers += [dict(x) for x in called.get(None, [])]
        for key, value in obj.state.items():
            if isinstance(value, _Inert):
                layers += walk(value, f"{prefix}{key}.", depth + 1)
                layers += [dict(x) for x in called.get(key, [])]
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
    loose = walk(direct, "", -1)
    output = _script_flow(source(root), set(children), parts)
    if loose:
        name = "network" if not parts else "other"
        while any(p.id == name for p in parts):
            name += "_"
        parts.append(Part(name, loose))
    return tensors, parts, output


def _script_flow(text: str, children: set[str], parts: list[Part]) -> str | None:
    """Fill in what feeds each part from straight-line code, and return the part that gives the output."""
    forward = _forward(text)
    if forward is None:
        return None
    returns, lines = forward
    args = re.findall(r"(\w+): (?!__torch__)", re.search(r"def forward\((.*?)\) ->", text, re.S).group(1))
    known = {p.id for p in parts}
    modules: dict[str, str] = {}
    flows: dict[str, set[str]] = {a: {"input" if len(args) == 1 else a} for a in args}
    feeds: dict[str, set[str]] = {}
    resized: set[str] = set()  # values that may not be as long as their part's output
    changed = False

    def sources(expr: str) -> set[str]:
        nonlocal changed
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
        words = re.findall(r"\w+", expr)
        found = set().union(*(flows.get(w, set()) for w in words), set())
        plain = re.sub(r"torch\.mean\((\w+), \[-1\], True\)", r"\1", expr)  # keeps one value per row
        changed = bool(_RESIZING.search(plain)) or any(w in resized for w in words) or (
            len(found & known) > 1 and bool(set(re.findall(r"torch\.(\w+)\(", plain)) - {"add", "sub"}))
        return found

    result: set[str] = set()
    after: list[tuple[str, str]] = []  # activations applied to one part's output
    for line in lines:
        module = re.fullmatch(r'(\w+) = (?:self\.(\w+)|getattr\(self, "([^"]+)"\))', line)
        if module and (module.group(2) or module.group(3)) in children:
            modules[module.group(1)] = module.group(2) or module.group(3)
        elif line.startswith("return ") or " = " in line:
            names, expr = ("", line[7:]) if line.startswith("return ") else line.split(" = ", 1)
            found = sources(expr)
            for activation, argument, inner in _called(expr):
                of = {modules.get(inner, inner)} if inner else set().union(*(flows.get(w, set()) for w in re.findall(r"\w+", argument)), set())
                if len(of) == 1 and of <= known:
                    after.append((next(iter(of)), activation))
            for name in re.findall(r"\w+", names):
                flows[name] = found
                if changed:
                    resized.add(name)
                else:
                    resized.discard(name)
            if line.startswith("return "):
                result = found
    for name, activation in after:
        next(p for p in parts if p.id == name).layers.append({"op": activation})
    if set(feeds) != known or any(not f for f in feeds.values()):
        return None
    for part in parts:
        part.inputs = sorted(feeds[part.id], key=lambda s: (s in known, s))
    if changed or not result or not result <= known:
        return None
    if len(result) == 1:
        return next(iter(result))
    # Branches that are only added and subtracted, such as a value and advantages: the widest gives the length.
    ends = {p.id: next((x for x in reversed(p.layers) if "out" in x), {}) for p in parts if p.id in result}
    widths = {x.get("out") for x in ends.values()} - {1}
    if returns.strip() != "Tensor" or len(widths) != 1 or any(x.get("op") != "Linear" for x in ends.values()):
        return None
    return sorted(k for k, x in ends.items() if x["out"] != 1)[0]


# --- layers from tensor names --------------------------------------------------------------


def _odd_conv3d(s: tuple[int, ...]) -> bool:
    """A cubic kernel that isn't last, as spconv stores it. PyTorch's Conv3d keeps the kernel last."""
    return not s[2] == s[3] == s[4] and any(s[i] == s[i + 1] == s[i + 2] <= 11 for i in (0, 1))


def _layers(tensors: Iterable[Tensor], label: str = "") -> list[dict[str, Any]]:
    """Turn tensors that share a name prefix, such as x.weight and x.bias, into layers."""
    groups: dict[str, dict[str, Tensor]] = {}
    for t in tensors:
        if not t.size:  # a placeholder such as _dummy_variable holds nothing
            continue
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
        if weight is not None and weight.packed:  # quantized, and its file doesn't say its sizes
            layers.append({"op": "Linear", **({} if weight.packed == "unknown" else {"parameters": size})})
            continue
        a, b = own.get("lora_A"), own.get("lora_B")
        if a and b and len(a.shape) >= 2 and len(b.shape) >= 2 and a.shape[0] == b.shape[1]:
            pair = {k: own.pop(k) for k in ("lora_A", "lora_B", "lora_magnitude_vector") if k in own}
            layer = {"op": "LoRA", "name": owner or label, "in": a.shape[1], "out": b.shape[0], "rank": a.shape[0]}
            if len(a.shape) > 2:
                layer["kernel"] = list(a.shape[2:])
            layers.append({**layer, "parameters": sum(t.size for t in pair.values())})
            if not own:
                continue
            size = sum(t.size for t in own.values())
        if weight is None:
            layers += [{"op": "Weights", "name": leaf or t.name, "shape": list(t.shape), "parameters": t.size} for leaf, t in own.items()]
            continue
        if len(weight.shape) == 2:
            op, (n_out, n_in) = "Linear", weight.shape
            if "bias" not in own and ("embed" in short or short in ("wte", "wpe")):
                op, n_out, n_in = "Embedding", weight.shape[1], weight.shape[0]
            layer = {"op": op, "in": n_in, "out": n_out}
        elif len(weight.shape) == 5 and _odd_conv3d(weight.shape):
            # Point-cloud libraries such as spconv put the kernel first. Names and shapes can't say which it is.
            layer = {"op": "Weights", "shape": list(weight.shape)}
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
    return [t for t in tensors if t.name not in copies], sum(t.size for t in _once([t for t in tensors if t.name in copies]))


def _split_names(names: Iterable[list[str]]) -> set[str]:
    """Top-level names that only hold separate networks, such as encoders.robot and encoders.human."""
    inside: dict[str, dict[str, set[str]]] = {}
    for n in names:
        # An adapter's lora_A and lora_B belong to one layer, so they don't make its module a part of its own.
        lora = next((i for i, piece in enumerate(n[:-1]) if piece == "base_layer" or piece.startswith("lora_")), None)
        n = n if lora is None else [*n[:lora], n[-1]]
        if len(n) > 1:
            inside.setdefault(n[0], {}).setdefault(n[1] if len(n) > 2 else "", set()).add(".".join(n[2:-1]))
    return {
        top for top, kids in inside.items()
        if len(kids) > 1 and all(kid and not kid.isdigit() and len(owners) > 1 for kid, owners in kids.items())
    }


def _named_parts(tensors: list[Tensor]) -> list[Part]:
    """Group a plain list of tensors into parts by the first name that tells them apart."""
    tensors = [t for t in tensors if t.size]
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
    """Layers in order, with repeats of numbered blocks, or of a pattern of them, stored once and counted."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(rows):
        names = rows[i][0]
        at = next((k for k, n in enumerate(names[:-2]) if n.isdigit()), None)
        if at is None:
            j = i + 1
            while j < len(rows) and rows[j][0][:-1] == names[:-1]:
                j += 1
            out += _layers((replace(t, name=".".join(n)) for n, t in rows[i:j]), label)
            i = j
            continue
        head, blocks = names[:at], []
        while i < len(rows) and rows[i][0][:at] == head and len(rows[i][0]) > at + 2 and rows[i][0][at].isdigit():
            number, own = rows[i][0][at], []
            while i < len(rows) and rows[i][0][: at + 1] == [*head, number]:
                own.append((rows[i][0][at + 1 :], rows[i][1]))
                i += 1
            blocks.append(_blocks(own))
        for layers in _patterns(blocks):
            if isinstance(layers, dict):
                out.append(layers)
            elif out and out[-1].get("op") == "Block" and out[-1]["layers"] == layers:
                out[-1]["count"] += 1
                out[-1]["parameters"] += _count(layers)
            else:
                out.append({"op": "Block", "count": 1, "layers": layers, "parameters": _count(layers)})
    return [x for b in out for x in (b["layers"] if b.get("op") == "Block" and b["count"] == 1 else [b])]


def _patterns(blocks: list[list[dict[str, Any]]]) -> Iterable[list[dict[str, Any]] | dict[str, Any]]:
    """Blocks one by one, except where two or more different ones repeat in turn, such as A B A B."""
    i = 0
    while i < len(blocks):
        best = (1, 1)  # pattern length, repeats
        if blocks[i + 1 : i + 2] != blocks[i : i + 1]:
            for p in range(2, 9):
                k = 1
                while blocks[i + k * p : i + (k + 1) * p] == blocks[i : i + p]:
                    k += 1
                if k > 1 and p * k > best[0] * best[1]:
                    best = (p, k)
        p, k = best
        if k == 1:
            yield blocks[i]
        else:
            layers = [x for block in blocks[i : i + p] for x in block]
            yield {"op": "Block", "count": k, "layers": layers, "parameters": k * _count(layers)}
        i += p * k


def _drop_partial_sums(layers: list[dict[str, Any]]) -> bool:
    """Say whether a layer's size is unknown, and take the sum off any block that holds one."""
    unknown = False
    for x in layers:
        if "layers" in x and _drop_partial_sums(x["layers"]):
            x.pop("parameters", None)
        unknown |= "parameters" not in x and x["op"] not in ACTIVATIONS.values()
    return unknown


def _drop_sizes(layers: list[dict[str, Any]]) -> None:
    for x in layers:
        x.pop("parameters", None)
        _drop_sizes(x.get("layers", []))


def _script_classes(root: _Inert) -> set[str]:
    """The class of every module in a TorchScript file."""
    found, todo, seen = set(), [root], set()
    while todo:
        obj = todo.pop()
        if id(obj) in seen or len(seen) > 100_000:
            continue
        seen.add(id(obj))
        found.add(obj.path)
        todo += [v for v in obj.state.values() if isinstance(v, _Inert)] if isinstance(obj.state, dict) else []
    return found


def _count(layers: list[dict[str, Any]]) -> int:
    return sum(x.get("parameters", 0) for x in layers)


# --- safetensors -----------------------------------------------------------------------------

_SAFE_TYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64", "I32": "int32",
    "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
}
_WIDTH = {
    "float64": 8, "int64": 8, "u64": 8, "c64": 8, "float32": 4, "int32": 4, "u32": 4, "float16": 2, "bfloat16": 2, "int16": 2,
    "u16": 2, "int8": 1, "uint8": 1, "bool": 1, "float8_e4m3fn": 1, "float8_e5m2": 1,
}


def _header(path: Path) -> tuple[dict[str, Any], int]:
    """The index of a safetensors file, and where its data starts."""
    with path.open("rb") as fh:
        size = path.stat().st_size
        start = fh.read(8)
        length = struct.unpack("<Q", start)[0] if len(start) == 8 else 0
        if size > 8 and size - 8 < length <= MAX_INDEX and fh.read(1) == b"{":
            raise ValueError(INCOMPLETE)
        if not 2 <= length <= min(size - 8, MAX_INDEX):
            raise ValueError("its index is missing or damaged")
        header = json.loads(fh.read(length))
    if not isinstance(header, dict):
        raise ValueError("its index is damaged")
    return header, 8 + length


def _safetensors(path: Path) -> list[Tensor]:
    header, start = _header(path)
    header.pop("__metadata__", None)
    found, spans = [], []
    for name, info in header.items():
        shape = _shape(info["shape"])
        dtype = _SAFE_TYPES.get(info["dtype"], info["dtype"].lower())
        a, b = info["data_offsets"]
        if not (_is_count(a) and _is_count(b) and a <= b) or (dtype in _WIDTH and b - a != math.prod(shape) * _WIDTH[dtype]):
            raise ValueError("its index is damaged: a tensor's size doesn't match its shape")
        spans.append((a, b))
        found.append(Tensor(name, dtype, shape, at=(path, start + a, start + b)))
    spans.sort()
    if any(before[1] > after[0] for before, after in zip(spans, spans[1:])):
        raise ValueError("its index is damaged: tensors overlap")
    end, size = start + max((b for _, b in spans), default=0), path.stat().st_size
    if end != size:
        raise ValueError(INCOMPLETE if end > size else "it is damaged: it is longer than its index says")
    return found


# --- quantized weights and adapters ----------------------------------------------------------------
# Quantized weights are stored packed, beside helpers such as scales. Only real parameters are counted.


def _json(text: Any) -> dict[str, Any]:
    try:
        got = json.loads(text) if isinstance(text, (str, bytes)) else {}
    except (ValueError, RecursionError):
        return {}
    return got if isinstance(got, dict) else {}


def _beside(folder: Path, name: str) -> dict[str, Any]:
    """A small JSON file next to the model, or {} if there is none that can be read."""
    path = folder / name
    try:
        if not path.is_file() or path.stat().st_size > 10_000_000:
            return {}
        return _json(path.read_bytes())
    except OSError:
        return {}


def _small(t: Tensor | None, limit: int) -> bytes | None:
    """The data of a tiny metadata tensor. Weights are never read."""
    if t is None or t.at is None or t.at[2] - t.at[1] > limit:
        return None
    path, start, end = t.at
    with path.open("rb") as fh:
        fh.seek(start)
        return fh.read(end - start)


def _settings(folder: Path, metadata: dict[str, Any]) -> tuple[str, int | None]:
    """(quantization method, bit width) as config.json, quantize_config.json or the file's metadata state them."""
    q = _beside(folder, "config.json").get("quantization_config")
    for other in (_beside(folder, "quantize_config.json"), _json(metadata.get("quantization_config")), metadata):
        q = q if isinstance(q, dict) and q else other
    method = q.get("quant_method")
    bits = next((q[k] for k in ("bits", "w_bit", "num_bits") if k in q), None)
    groups = q.get("config_groups")
    if isinstance(groups, dict):  # compressed-tensors
        found = {str(w.get("num_bits")) for g in groups.values() if isinstance(g, dict) and isinstance(w := g.get("weights"), dict)}
        bits = next(iter(found)) if len(found) == 1 else None
    if q.get("dynamic"):  # some layers have their own settings
        bits = None
    bits = int(bits) if str(bits) in ("1", "2", "3", "4", "5", "6", "7", "8") else None
    return method if isinstance(method, str) and len(method) < 40 else "", bits


_METHODS = {"gptq": "GPTQ", "awq": "AWQ", "compressed-tensors": "compressed-tensors", "fp8": "FP8"}


def _packed_linear(t: Tensor, scales: Tensor | None, index: Tensor | None, stated: int | None) -> tuple[str, tuple | None, int]:
    """(layout, (out, in), bits) of a GPTQ or AWQ weight, with shape None where the shapes allow more than one."""
    if len(t.shape) != 2:
        return "", None, 0
    q0, q1 = t.shape
    s = scales.shape if scales is not None and len(scales.shape) == 2 else None
    if index is not None:  # GPTQ keeps one group number per input
        n = index.size
        bits = 32 * q0 // n if n and 32 * q0 % n == 0 else 0
        return ("GPTQ", (q1, n), bits) if bits in range(2, 9) else ("GPTQ", None, 0)
    if s is None:
        return "", None, 0
    if q0 == s[0] and q1 != s[1]:  # AWQ, one row per output
        n = 32 * q1 // stated if stated and 32 * q1 % stated == 0 else 0
        return ("AWQ", (q0, n), stated) if n else ("AWQ", None, 0)
    if q1 == s[1]:  # GPTQ, one column per output
        n = 32 * q0 // stated if stated and 32 * q0 % stated == 0 and q0 != s[0] else 0
        return ("GPTQ", (q1, n), stated) if n else ("GPTQ", None, 0)
    if q1 < s[1] and 32 * q1 % s[1] == 0 and 32 * q1 // s[1] in range(2, 9):  # AWQ, one row per input
        return "AWQ", (s[1], q0), 32 * q1 // s[1]
    return "", None, 0


def _unquantize(tensors: list[Tensor], folder: Path, metadata: dict[str, Any]) -> tuple[list[Tensor], str | None]:
    """Put each quantized weight back in its true shape and type, drop the helpers, and name the method."""
    by = {t.name: t for t in tensors}
    inside: dict[str, list[str]] = {}  # {module: its tensors' own names}
    for name in by:
        owner, state, rest = name.partition(".quant_state.")
        if state:
            inside.setdefault(owner, []).append("quant_state." + rest)
        else:
            owner, _, leaf = name.rpartition(".")
            inside.setdefault(owner, []).append(leaf)
    method, stated = _settings(folder, metadata)
    swap: dict[str, Tensor] = {}
    drop: set[str] = set()
    found: set[tuple[str, str]] = set()  # (method, bit width, or "" if it can't be known)

    def sized(t: Tensor, name: str, shape: tuple | None, dtype: str) -> Tensor:
        if shape is None:
            return Tensor(name, dtype, (), t.shared, count=1, packed="unknown")
        return Tensor(name, dtype, _shape(shape), t.shared)

    for name, t in by.items():
        owner, _, leaf = name.rpartition(".")
        pre = owner + "." if owner else ""
        siblings, own, helpers = inside.get(owner, []), inside.get(name, []), []
        if leaf == "qweight":
            layout, shape, bits = _packed_linear(t, by.get(pre + "scales"), by.get(pre + "g_idx"), stated)
            swap[name] = sized(t, pre + "weight", shape, f"int{bits}" if shape else "packed")
            found.add((_METHODS.get(method, layout or "Packed"), f"{bits}-bit" if shape else ""))
            helpers = ["scales", "qzeros", "g_idx"]
        elif leaf == "weight" and t.dtype == "uint8" and len(t.shape) == 2 and t.shape[1] == 1 and any(
            x in ("absmax", "quant_map") or x.startswith("quant_state.") for x in own
        ):  # bitsandbytes packs two 4-bit values in each byte
            state = next((x for x in own if x.startswith("quant_state.")), "")
            kind = state.rsplit("__", 1)[-1] if state.endswith(("__nf4", "__fp4")) else ""
            dtype, n = kind or "int4", t.shape[0]
            stored = _json(_small(by.get(f"{name}.{state}"), 4096)).get("shape")
            shape = tuple(stored) if isinstance(stored, list) and len(stored) >= 2 and all(_is_count(x) for x in stored) else None
            if shape is None or math.prod(shape) not in (2 * n, 2 * n - 1):
                bias = by.get(pre + "bias")
                out = bias.size if bias is not None else 0
                shape = next(((out, total // out) for total in (2 * n, 2 * n - 1) if out > 1 and total % out == 0), None)
            swap[name] = sized(t, name, shape, dtype) if shape else Tensor(name, dtype, (), t.shared, count=2 * n, packed="unsized")
            found.add(("bitsandbytes", "4-bit" + (f" {kind.upper()}" if kind else "")))
            drop.update(f"{name}.{x}" for x in own)
        elif leaf == "weight" and t.dtype == "int8" and ("SCB" in siblings or "SCB" in own):
            found.add(("bitsandbytes", "8-bit"))
            drop.update((pre + "SCB", pre + "weight_format", name + ".SCB"))
        elif leaf == "weight" and (t.dtype == "int8" or t.dtype.startswith("float8")) and (
            "weight_scale" in siblings or "weight_scale_inv" in siblings
        ):
            bits = stated if stated and stated < 8 else 8
            if t.dtype == "int8" and bits < 8:
                swap[name] = replace(t, dtype=f"int{bits}")
            found.add(("FP8", "") if t.dtype.startswith("float8") else (_METHODS.get(method, "Quantized"), f"{bits}-bit"))
            helpers = ["weight_scale", "weight_scale_inv", "weight_zero_point", "input_scale", "input_zero_point", "output_scale", "output_zero_point"]
        elif leaf == "weight_packed":  # compressed-tensors packs values into int32 and notes the true shape
            data = _small(by.get(pre + "weight_shape"), 64)
            true = struct.unpack(f"<{len(data) // 8}q", data) if data and len(data) % 8 == 0 else ()
            shape, bits = None, 0
            if true and all(0 < x < 10**12 for x in true) and t.dtype == "int32" and true[:-1] == t.shape[:-1]:
                fits = [b for b in ([stated] if stated else range(1, 9)) if -(-true[-1] * b // 32) == t.shape[-1]]
                shape, bits = (true, fits[0]) if len(fits) == 1 else (None, 0)
            swap[name] = sized(t, pre + "weight", shape, f"int{bits}" if shape else "packed")
            found.add((_METHODS.get(method, "Packed"), f"{bits}-bit" if shape else ""))
            helpers = ["weight_shape", "weight_scale", "weight_global_scale", "weight_zero_point", "weight_codebook", "input_scale", "input_zero_point"]
        elif leaf in ("_weight_qdata", "_weight_packed_weights", "_weight_qdata_and_metadata"):  # torchao
            info = _json(metadata.get(pre + "weight"))
            cls, data = str(info.get("_type")), info.get("_data")
            true = data.get("shape") if isinstance(data, dict) else None
            bits = "FP8" if cls.startswith("Float8") else "4-bit" if cls.startswith(("Int4", "NF4")) else "8-bit" if cls.startswith("Int8") else ""
            shape = None
            if isinstance(true, list) and true:
                shape = tuple(true)
            elif cls in ("Int8Tensor", "Float8Tensor"):
                shape = t.shape
            elif cls == "Int4Tensor" and t.dtype == "uint8" and t.shape:
                shape = (*t.shape[:-1], t.shape[-1] * 2)
            shape = shape if bits else None
            dtype = {"4-bit": "int4", "8-bit": "int8", "FP8": "float8"}.get(bits, "packed")
            swap[name] = sized(t, pre + "weight", shape, dtype)
            found.add(("torchao", bits if shape else ""))
            drop.update(pre + x for x in siblings if x.startswith("_weight_") and x != leaf)
        drop.update(pre + x for x in helpers)
    if not found:
        return tensors, None
    unknown = sorted({label for label, bits in found if not bits and label != "FP8"})
    if unknown:
        text = f"{', '.join(unknown)}, bit width unknown, so parameters aren't counted (config.json beside the file may say)"
    else:
        text = ", ".join(sorted(f"{label} {bits}".strip() for label, bits in found))
    return [swap.get(t.name, t) for t in tensors if t.name not in drop], text


_LORA = re.compile(r"(.+)\.(lora_(?:A|B|embedding_A|embedding_B|magnitude_vector))(?:\.(?!weight$)([^.]+))?(?:\.weight)?")


def _adapter(tensors: list[Tensor], folder: Path) -> tuple[list[Tensor], str | None]:
    """Give each LoRA pair one owner, so that it makes one layer, and describe the adapter.

    A file that also holds the layers the LoRA is for is a whole model, not an adapter.
    """
    owners = {m.group(1) for t in tensors if (m := _LORA.fullmatch(t.name))}
    if not owners:
        return tensors, None
    names = {t.name for t in tensors}
    whole = 2 * sum(f"{o}.base_layer.weight" in names or f"{o}.weight" in names for o in owners) > len(owners)
    out, ranks = [], set()
    for t in tensors:
        name = t.name.removeprefix("base_model.model.")
        m = _LORA.fullmatch(name)
        if m:
            owner, leaf, adapter = m.groups()
            leaf = leaf.replace("embedding_", "")
            name = f"{owner}{'' if adapter in (None, 'default') else '@' + adapter}.{leaf}"
            if leaf == "lora_A" and t.shape:
                ranks.add(t.shape[0])
        elif whole and ".base_layer." in t.name:
            owner, leaf = t.name.rsplit(".base_layer.", 1)
            if owner in owners and f"{owner}.{leaf}" not in names:
                name = f"{owner}.{leaf}".removeprefix("base_model.model.")
        out.append(replace(t, name=name))
    if whole:
        return out, None
    text = "LoRA"
    if ranks:
        text += f", rank {min(ranks)}" if len(ranks) == 1 else f", ranks {min(ranks)} to {max(ranks)}"
    base = _beside(folder, "adapter_config.json").get("base_model_name_or_path")
    if isinstance(base, str) and base:
        text += f", for {base[:200]}"
    return out, text


# --- ONNX --------------------------------------------------------------------------------------


# Names exporters make up for constants. Weights they rewrote have them too.
_MADE_UP = re.compile(r"onnx::|/|val_\d|ortshared")
# Operators whose listed inputs are stored weights even when their numbers are whole.
_QUANTIZED = {"DequantizeLinear": (0,), "MatMulInteger": (0, 1), "ConvInteger": (1,), "QLinearConv": (3, 8),
              "QLinearMatMul": (3,), "DynamicQuantizeLSTM": (1, 2, 3)}
_BYTES = {"float": 4, "double": 8, "float16": 2, "bfloat16": 2, "int64": 8, "uint64": 8, "int32": 4, "uint32": 4,
          "int16": 2, "uint16": 2, "int8": 1, "uint8": 1, "bool": 1, "int4": 0.5, "uint4": 0.5}


def _onnx_nodes(model) -> tuple[list[tuple[Any, list[str], list[str], list[str]]], list[tuple[str, Any]]]:
    """Every node, with local functions and subgraphs opened up, and every constant tensor.

    Each node comes as (node, inputs, outputs, what its subgraphs give back), with names made unique.
    """
    functions = {(f.domain, f.name): f for f in model.functions}
    nodes: list = []
    constants: list = []
    seen: set[str] = set()
    visits = 0

    def define(name: str, names) -> str:
        new = name
        while new in seen:
            new = f"{new}#{len(seen)}"
        seen.add(new)
        names[name] = new
        return new

    def walk(body, names, depth):
        nonlocal visits
        if depth > 30:
            raise ValueError("it is nested too deeply")
        for node in body:
            inputs = [names.get(i, i) for i in node.input]
            visits += 1 + len(node.input) + len(node.output)
            if visits > 5_000_000:  # a few functions calling each other can ask for any number of steps
                raise ValueError("it has too many steps")
            function = functions.get((node.domain, node.op_type))
            if function is not None:
                local: dict[str, str] = {}
                for formal, actual in zip(function.input, inputs):
                    local[formal] = actual
                for x in function.node:
                    for out in x.output:
                        define(out, local)
                walk(function.node, local, depth + 1)
                for formal, out in zip(function.output, node.output):
                    nodes.append((None, [local.get(formal, formal)], [names.get(out, out)], []))
                continue
            gives: list[str] = []
            for a in node.attribute:
                for graph in [a.g] if a.HasField("g") else a.graphs:
                    local = ChainMap({}, names)
                    for t in graph.initializer:
                        constants.append((define(t.name, local), t))
                    for x in graph.node:
                        for out in x.output:
                            define(out, local)
                    walk(graph.node, local, depth + 1)
                    gives += [local.get(o.name, o.name) for o in graph.output]
            outputs = [names.get(o, o) for o in node.output]
            if node.op_type == "Constant" and outputs:
                constants.extend((outputs[0], a.t) for a in node.attribute if a.name == "value")
            nodes.append((node, inputs, outputs, gives))

    graph = model.graph
    for name in [t.name for t in graph.initializer] + [v.name for v in graph.input] + [o for n in graph.node for o in n.output]:
        seen.add(name)
    constants.extend((t.name, t) for t in graph.initializer)
    walk(graph.node, {}, 0)
    return nodes, constants


def _external_files(path: Path, constants: list[tuple[str, Any]]) -> set[Path]:
    """The files holding weights outside the model file. They must be beside it, and whole."""
    from onnx import TensorProto

    folder = path.parent.resolve()
    # The Hugging Face cache keeps every file of a model as a link into one folder.
    linked = path.resolve().parent
    found: dict[str, tuple[Path, int]] = {}
    for _, proto in constants:
        if proto.data_location != TensorProto.EXTERNAL:
            continue
        info = {e.key: e.value for e in proto.external_data}
        where = info.get("location", "")
        if where not in found:
            relative = Path(where)
            if not where or "\0" in where or relative.is_absolute() or ".." in relative.parts:
                raise ValueError("it keeps weights outside its own folder, which isn't allowed")
            try:
                real = (folder / relative).resolve()
                if not (real.is_relative_to(folder) or real.parent == linked):
                    raise ValueError(f"its weights file {where!r} links outside the model's folder, which isn't allowed")
                if not real.is_file():
                    raise ValueError(f"it is incomplete: the weights file {where!r} is missing")
                found[where] = real, real.stat().st_size
            except (OSError, RuntimeError) as exc:  # RuntimeError: links that go in a circle
                raise ValueError(f"it is incomplete: the weights file {where!r} can't be opened") from exc
        kind = TensorProto.DataType.Name(proto.data_type).lower()
        need = math.ceil(math.prod(_shape(list(proto.dims))) * _BYTES.get(kind, 0))
        try:
            start, length = int(info.get("offset") or 0), int(info.get("length") or need)
        except ValueError as exc:
            raise ValueError("it is damaged: a weight has a bad position in its file") from exc
        if start < 0 or length < need or start + length > found[where][1]:
            raise ValueError(f"it is incomplete: the weights file {where!r} is too short")
    return {real for real, _ in found.values()}


def _declared(model) -> tuple[set[str], set[str]]:
    """The names PyTorch's newer exporter says are parameters, and the ones it says are not learned."""
    learned, fixed = set(), set()
    for p in [*model.metadata_props, *model.graph.metadata_props]:
        if p.key.endswith("graph_signature"):
            for kind, name in re.findall(r"\b(PARAMETER|BUFFER|CONSTANT_TENSOR)\w* target='([^'\n]{1,500})'", p.value):
                (learned if kind == "PARAMETER" else fixed).add(name)
    for t in model.graph.initializer:
        for p in t.metadata_props:
            if p.key.endswith("InputSpec.kind"):
                (learned if p.value == "PARAMETER" else fixed).add(t.name)
    return learned, fixed


def _module_path(node) -> list[str]:
    """The modules a node sits in, outermost first, from whichever way the exporter says it."""
    for p in node.metadata_props:
        if p.key.endswith("name_scopes"):
            return [x for x in re.findall(r"'([^']*)'", p.value[:10_000])[:-1] if x]
    return [p for p in node.name.split("/") if p][:-1] if node.name.startswith("/") else []


def _onnx(path: Path) -> tuple[list[Tensor], list[Part], str | None, dict[str, int | None], set[Path], set[str]]:
    """Layers, activations and connections from an ONNX graph, without its weights where they are stored apart."""
    from onnx import TensorProto

    from .artifacts import load_onnx

    model = load_onnx(path, tensors=False)
    graph = model.graph
    nodes, constants = _onnx_nodes(model)
    external = _external_files(path, constants)

    def tensor(name, proto):
        kind = TensorProto.DataType.Name(proto.data_type).lower()
        return Tensor(name, {"float": "float32", "double": "float64"}.get(kind, kind), _shape(list(proto.dims)))

    init = {name: tensor(name, t) for name, t in constants}
    parameters, fixed = _declared(model)
    torch = model.producer_name == "pytorch"
    learned: dict[str, Tensor] = {}
    inputs = [v for v in graph.input if v.name not in init]
    alias, taken = {}, set()
    for n, v in enumerate(inputs, 1):  # exporters number the names they make up, differently in each export
        steady = f"input {n}" if re.fullmatch(r"input(\.\d+)?|onnx::.*", v.name) else re.sub(r"\.\d+$", "", v.name)
        alias[v.name] = "input" if len(inputs) == 1 else steady if steady not in taken else v.name
        taken.add(alias[v.name])
    flows: dict[str, set[str]] = {v.name: {alias[v.name]} for v in inputs}
    parts: dict[str, Part] = {}
    feeds: dict[str, set[str]] = {}
    same: dict[str, tuple[str, bool]] = {}  # a copy of a weight -> (its name, whether it is turned on its side)
    last: dict[str, dict[str, Any]] = {}  # tensor -> the linear layer that made it, waiting for its bias
    quantized: set[str] = set()
    grouped: dict[str, dict[str, Any] | None] = {}  # group norm in steps: tensor -> its layer, once it has a weight
    halfway: dict[str, str] = {}  # erf(x / c) and what is built on it -> x
    divided: dict[str, str] = {}  # x / c -> x
    stacked: dict[str, tuple[list[str], dict[str, Any]]] = {}  # recurrent output -> (its module, its layer)
    built: dict[str, list[str]] = {}  # a tensor cut or joined from weights -> those weights
    packed: set[str] = set()  # bit widths of weights that ONNX Runtime packed

    def pieces(name: str) -> list[str]:
        own = [p for p in name.split(".") if p and p != "module"]
        while len(own) > 2 and own[0] in ("model", "_orig_mod"):
            own = own[1:]
        return own

    def named(name: str) -> bool:
        """Whether the name is the model's own, not one the exporter made up."""
        if _MADE_UP.match(name):
            return False
        if parameters or fixed:
            return name in parameters or "." in name
        return torch or "." in name

    def stored(name: str) -> bool:
        """A constant that could be a learned weight, going by its name and type."""
        t = init[name]
        return (t.dtype in FLOATS or t.dtype.startswith("float") or name in quantized) and name not in fixed and not (
            BUFFER.search(name) or STATISTIC.search(name) or re.search(r"(^|[._])(attn_|attention_)?mask$", name))

    def is_weight(name: str, kind: str, k: int, index_flows: bool) -> bool:
        t = init[name]
        if not stored(name) or not t.size or (kind in ("DequantizeLinear", "QuantizeLinear") and k) or (kind == "BatchNormalization" and k > 2):
            return False
        if kind in ("Shape", "Size", "ConstantOfShape"):
            return False
        if named(name):  # what an input is shifted or divided by is a statistic
            return not (kind in ("Sub", "Div") and k == 1 and re.search(r"(mean|std|var)$", name))
        if name in quantized:
            return True
        wide = len(t.shape) >= 2
        if kind in ("LayerNormalization", "BatchNormalization", "GroupNormalization") or (kind == "InstanceNormalization" and not torch):
            return k in (1, 2)  # PyTorch exports write group norm with constants here, others keep weights
        if kind in ("MatMul", "Gemm", "Conv", "ConvTranspose"):
            return wide or (kind != "MatMul" and k == 2)
        if kind in ("LSTM", "GRU", "RNN"):
            return k in (1, 2, 3, 7)
        if kind == "PRelu":
            return k == 1
        if kind == "Gather":
            return k == 0 and len(t.shape) == 2 and index_flows
        # A table added to every step, such as position embeddings. A square one is more likely a mask.
        return kind == "Add" and len(t.shape) == 3 and t.shape[0] == 1 and min(t.shape[1:]) > 1 and t.shape[1] != t.shape[2]

    split = _split_names(pieces(n) for n in init if named(n) and "::" not in n)
    halves: dict[str, tuple[str, dict[str, Any]]] = {}  # sigmoid output -> (its input, its layer)

    def top_of(path_: list[str]) -> str:
        return re.split(r"[.\[]", path_[0])[0]

    # The legacy exporter leaves a container out of a node's scope when only its children are called.
    owners: dict[str, set[str]] = {}
    for node, ins, _, _ in nodes:
        path_ = _module_path(node) if node is not None else []
        for w in ins if path_ else ():
            if w in init and named(w) and top_of(path_) in w.split(".")[:-1]:
                owners.setdefault(top_of(path_), set()).add(pieces(w)[0])

    def part_of(node, weights: list[str], otherwise: str = "network") -> str:
        name = next((w for w in weights if named(w) and "." in w), None)
        path_ = _module_path(node)
        top = top_of(path_) if path_ else None
        # A name outside the node's own module is a reused (tied) weight: the node's module says where it runs.
        if name and (top is None or top in name.split(".")[:-1]):
            own = pieces(name)
            if own[0] in split:
                return f"{own[0]}.{own[1]}"
            return "network" if own[0].isdigit() else own[0]
        if top is None:
            return otherwise
        if top in split and len(path_) > 1:
            return f"{top}.{path_[1].rsplit('.', 1)[-1]}"
        if len(owners.get(top, ())) == 1:
            top = next(iter(owners[top]))
        return "network" if top.isdigit() else top

    def add(node, inputs, outputs, layer, names):
        name = part_of(node, names)
        part = parts.setdefault(name, Part(name))
        part.layers.append(layer)
        into = set().union(*(flows.get(i, set()) for i in inputs), set())
        feeds.setdefault(name, set()).update(into - {name})
        for out in outputs:
            flows[out] = {name}
        learned.update({n: init[n] for n in names})

    def carry(inputs, outputs, gives):
        into = set().union(*(flows.get(i, set()) for i in [*inputs, *gives]), set())
        for out in outputs:
            flows[out] = into
        return into

    def activation(into, name):
        if len(into) == 1 and next(iter(into)) in parts:
            layer = {"op": name}
            parts[next(iter(into))].layers.append(layer)
            return layer

    def loose(node, weights):  # weights no known layer holds still get a row each
        for w in weights:
            if w not in learned:
                name = part_of(node, [w], "other")
                leaf = {"name": w.rsplit(".", 1)[-1]} if named(w) else {}
                parts.setdefault(name, Part(name)).layers.append({"op": "Weights", **leaf, "shape": list(init[w].shape), "parameters": init[w].size})
                learned[w] = init[w]

    for node, ins, outs, gives in nodes:
        if node is None:  # a function handing a value back
            carry(ins, outs, gives)
            for table in (same, last, grouped, halfway, stacked):
                if ins[0] in table:
                    table[outs[0]] = table[ins[0]]
            continue
        kind = node.op_type
        inputs_ = [(i, *same.get(i, (i, False))) for i in ins]
        attrs = {a.name: a for a in node.attribute}
        first = inputs_[0][1] if inputs_ else ""
        if kind in ("Identity", "Transpose", "Cast", "DequantizeLinear") and first in init:
            turned = inputs_[0][2]
            perm = list(attrs["perm"].ints) if "perm" in attrs else None
            swap = kind == "Transpose" and len(init[first].shape) == 2 and perm in (None, [1, 0])
            same[outs[0]] = (first, turned != swap)
            if kind == "DequantizeLinear":
                quantized.add(first)
            continue
        if kind == "Constant":
            continue
        # The newer exporter cuts and joins large recurrent weights inside the graph.
        if kind in ("Slice", "Concat", "Unsqueeze", "Reshape", "Split") and ins:
            data = inputs_ if kind == "Concat" else inputs_[:1]
            if sum(len(built.get(w, "1")) for _, w, _ in data) <= 1000 and all(w in built or (w in init and named(w) and stored(w)) for _, w, _ in data):
                made_of = [x for _, w, _ in data for x in built.get(w, [w])]
                for out in outs:
                    built[out] = list(dict.fromkeys(made_of))
                carry(ins, outs, gives)
                continue
        if kind not in ("LSTM", "GRU", "RNN"):
            loose(node, [w for i in ins for w in built.get(i, [])])
        quantized.update(w for k, (_, w, _) in enumerate(inputs_) if w in init and k in _QUANTIZED.get(kind, ()))
        index_flows = len(ins) > 1 and bool(flows.get(ins[1]))
        places = [k for k, (_, w, _) in enumerate(inputs_) if w in init and is_weight(w, kind, k, index_flows)]
        weights = [inputs_[k][1] for k in places]
        shapes = [init[w].shape for w in weights]
        size = sum(init[w].size for w in weights)
        # A constant next to a value that was computed: a bias, or one step of a group norm.
        beside = next((w for _, w, _ in inputs_ if w in init and stored(w)), None) if kind in ("Add", "Mul") else None
        made = next((i for i in ins if i in last), None)
        norm = next((i for i in ins if i in grouped), None)
        vector = beside is not None and sum(n != 1 for n in init[beside].shape) == 1
        if kind in ("MatMul", "Gemm") and shapes and len(shapes[0]) == 2:
            at = places[0]
            turned = inputs_[at][2]
            if kind == "Gemm":
                turned ^= bool("transB" in attrs and attrs["transB"].i) if at else not ("transA" in attrs and attrs["transA"].i)
            elif at == 0:  # weight @ x
                turned = not turned
            n_in, n_out = shapes[0][::-1] if turned else shapes[0]
            layer = {"op": "Linear", "in": n_in, "out": n_out, "parameters": size}
            add(node, ins, outs, layer, weights)
            if kind == "MatMul":
                last[outs[0]] = layer
        elif kind == "MatMulNBits" and first not in init and len(inputs_) > 1 and inputs_[1][1] in init:
            # ONNX Runtime packs 2 to 8-bit weights into bytes, padded to whole blocks. K, N and bits give the true size.
            w, (n_in, n_out, bits) = inputs_[1][1], (attrs[k].i if k in attrs else 0 for k in ("K", "N", "bits"))
            bits = bits or 4
            if bits not in range(2, 9) or min(n_in, n_out) < 1 or n_in * n_out * bits > init[w].size * 8:
                raise ValueError("a quantized weight's size doesn't match its layer")
            if w not in learned:
                init[w] = Tensor(w, f"int{bits}", _shape((n_out, n_in)))
                packed.add(f"{bits}-bit")
            bias = [inputs_[5][1]] if len(inputs_) > 5 and inputs_[5][1] in init else []
            add(node, ins, outs, {"op": "Linear", "in": n_in, "out": n_out, "parameters": sum(init[x].size for x in [w, *bias])}, [w, *bias])
            continue  # its other inputs are scales and zero points
        elif kind == "Gather" and 0 in places and len(init[first].shape) == 2 and index_flows:
            rows, width = init[first].shape  # looking up a constant is not an embedding
            add(node, ins, outs, {"op": "Embedding", "in": rows, "out": width, "parameters": init[first].size}, [first])
        elif kind == "Add" and beside and made and norm is None and init[beside].size == last[made]["out"]:
            last.pop(made)["parameters"] += init[beside].size
            learned[beside] = init[beside]
            flows[outs[0]] = flows[made]
        elif kind == "Mul" and vector and norm is not None and grouped[norm] is None:
            layer = {"op": "Norm", "out": init[beside].size, "parameters": init[beside].size}
            add(node, ins, outs, layer, [beside])
            grouped[outs[0]] = layer
        elif kind == "Add" and vector and norm is not None and grouped[norm] is not None:
            grouped[norm]["parameters"] += init[beside].size
            learned[beside] = init[beside]
            carry(ins, outs, gives)
        elif kind in ("Conv", "ConvTranspose") and shapes and len(shapes[0]) > 2:
            groups = attrs["group"].i if "group" in attrs else 1
            a, b = shapes[0][:2]
            n_in, n_out = (b * groups, a) if kind == "Conv" else (a, b * groups)
            add(node, ins, outs, {"op": f"{kind}{len(shapes[0]) - 2}d", "in": n_in, "out": n_out, "kernel": list(shapes[0][2:]), "parameters": size}, weights)
        elif kind in ("LSTM", "GRU", "RNN") and len(inputs_) > 2 and (inputs_[1][1] in init or inputs_[1][1] in built):
            # Slots 1 to 3 hold the weights and slot 7 the peepholes. The rest are starting states.
            slots = [built.get(w, [w] if w in init else []) for _, w, _ in (inputs_[k] for k in (1, 2, 3, 7) if k < len(inputs_))]
            own = list(dict.fromkeys(w for slot in slots for w in slot))
            way = attrs["direction"].s if "direction" in attrs else b"forward"
            directions, n_in = 2 if way == b"bidirectional" else 1, init[own[0]].shape[-1]
            hidden = attrs["hidden_size"].i if "hidden_size" in attrs else init[slots[1][0]].shape[-1]
            count = sum(init[w].size for w in own)
            module = _module_path(node)
            before = stacked.get(ins[0])
            # One nn.LSTM with several layers: the same module, each fed by the one before, with its own weights.
            if (before and module and before[0] == module and before[1]["op"] == kind and before[1]["out"] == hidden
                    and before[1].get("directions", 1) == directions and n_in == hidden * directions and not any(w in learned for w in own)):
                layer = before[1]
                layer["depth"] = layer.get("depth", 1) + 1
                layer["parameters"] += count
                learned.update({w: init[w] for w in own})
                name = part_of(node, own)
                for out in outs:
                    flows[out] = {name}
            else:
                layer = {"op": kind, "in": n_in, "out": hidden, **({"directions": 2} if directions == 2 else {}), "parameters": count}
                add(node, ins, outs, layer, own)
            stacked[outs[0]] = module, layer
        elif kind in ("LayerNormalization", "BatchNormalization", "InstanceNormalization", "GroupNormalization") and weights:
            add(node, ins, outs, {"op": "Norm", "out": shapes[0][-1], "parameters": sum(init[w].size for w in weights[:2])}, weights[:2])
        else:
            into = carry(ins, outs, gives)
            name = ACTIVATIONS.get(kind.lower())
            if name:
                layer = activation(into, name)
                if layer and kind == "Sigmoid":
                    halves[outs[0]] = (ins[0], layer)
            for x, y in (ins, ins[::-1]) if kind == "Mul" and len(ins) == 2 else ():
                if x in halves and halves[x][0] == y:
                    halves[x][1]["op"] = "SiLU"  # exported as x * sigmoid(x)
                if halfway.get(y) == x:  # exported as x * (erf(x / sqrt 2) + 1) / 2
                    activation(into, "GELU")
                    halfway.pop(y)
            if kind == "Div":
                divided[outs[0]] = ins[0]
            elif kind == "Erf" and ins[0] in divided:
                halfway[outs[0]] = divided[ins[0]]
            elif kind in ("Add", "Mul"):
                for i in ins:
                    if i in halfway:
                        halfway[outs[0]] = halfway[i]
            if kind in ("Reshape", "Transpose", "Squeeze", "Unsqueeze") and ins:
                if ins[0] in stacked:
                    stacked[outs[0]] = stacked[ins[0]]
                if ins[0] in grouped:
                    grouped[outs[0]] = grouped[ins[0]]
            if kind == "InstanceNormalization" and not weights:
                grouped[outs[0]] = None
        loose(node, weights)
        for _, w, _ in inputs_ if node.domain not in ("", "ai.onnx") else ():
            # Another runtime's own packing: say that its size isn't known, instead of leaving it out of the count.
            if w in init and w not in learned and w not in quantized and init[w].dtype in ("int4", "uint4", "int8", "uint8") and len(init[w].shape) > 1 and init[w].size >= 1024:
                learned[w] = Tensor(w, "packed", (), count=1, packed="unknown")
                name = part_of(node, [w], "other")
                parts.setdefault(name, Part(name)).layers.append({"op": "Weights", "shape": list(init[w].shape)})
    if set(parts) == {"other"}:
        parts = {"network": Part("network", parts["other"].layers)}
    for part in parts.values():
        part.inputs = sorted(feeds[part.id], key=lambda s: (s in parts, s)) if part.id in feeds else None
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
    return list(learned.values()), list(parts.values()), next(iter(made)) if len(made) == 1 else None, sizes, external, packed


# --- describe --------------------------------------------------------------------------------------


# Saved beside a model by trainers, and not part of it.
TRAINING_FILE = re.compile(r"^(training_args|optimizer|optim|scheduler|scaler|rng_state)(?=[_.\-\d])")


def _listed(files: list[Path]) -> str:
    return ", ".join(p.name for p in files[:10]) + (f" and {len(files) - 10} more" if len(files) > 10 else "")


def _files(path: Path) -> list[Path]:
    """A model saved as a folder: its shards, a single checkpoint, or one ONNX file per part."""

    def seen(pattern: str) -> list[Path]:
        return sorted(p for p in path.glob(pattern) if "processor" not in p.name and not p.name.startswith("."))

    if found := seen("*.safetensors"):
        return _shards(path, found, ".safetensors")
    if found := seen("*.onnx"):
        stems = [re.fullmatch(r"(.*?)[_-]?\d+", p.stem) for p in found]
        if len(found) > 1 and all(stems) and len({m.group(1) for m in stems}) == 1:
            raise ValueError(f"the folder holds several checkpoints; give one of these files: {_listed(found)}")
        return found
    if found := [p for x in ("*.pt", "*.pth", "*.bin") for p in seen(x) if not TRAINING_FILE.search(p.name)]:
        return _shards(path, found, ".bin")
    return []


def _shards(path: Path, found: list[Path], suffix: str) -> list[Path]:
    """The files that make one model. Refuses to guess between several models."""
    by_name = {p.name: p for p in found}
    indexes = sorted(path.glob(f"*{suffix}.index.json"))
    usual = [p for p in indexes if p.name.split(".")[0] in ("model", "pytorch_model", "diffusion_pytorch_model")]
    indexes = usual if len(usual) == 1 else indexes
    if len(indexes) > 1:
        raise ValueError(f"the folder holds several models; give one of these files: {_listed(found)}")
    if indexes:
        weight_map = _beside(path, indexes[0].name).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(v, str) for v in weight_map.values()):
            raise ValueError(f"{indexes[0].name} is damaged")
        wanted = sorted(set(weight_map.values()))
        if missing := [name for name in wanted if name not in by_name]:
            raise ValueError(f"{INCOMPLETE}. Missing: {', '.join(missing[:10])}")
        return [by_name[name] for name in wanted]
    numbered = [re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.\w+", p.name) for p in found]
    if all(numbered) and len({(m.group(1), m.group(3)) for m in numbered}) == 1:
        total = int(numbered[0].group(3))
        if len(found) != total:
            raise ValueError(f"{INCOMPLETE}. It has {len(found)} of {total} shards")
    elif suffix == ".bin" and len(found) > 1:
        raise ValueError(f"the folder holds several checkpoints; give one of these files: {_listed(found)}")
    return found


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
    apart: set[Path] = set()  # weight files kept beside the model
    packed: set[str] = set()  # bit widths of packed ONNX weights
    unread = quantized = None  # weights a PyTorch file has but we can't read, and how PyTorch quantized it
    metadata: dict[str, Any] = {}
    if path.is_file() and suffix in (".h5", ".hdf5", ".keras", ".gguf", ".tflite"):
        raise ValueError(f"the {suffix} format isn't supported. Supported: ONNX, TorchScript, PyTorch, safetensors, Orbax, msgpack and npz")
    if path.is_dir() and (path / "model_index.json").is_file():  # Diffusers keeps each network in a folder of its own
        kids = sorted({p.parent for p in path.glob("*/*.safetensors")} | {p.parent for p in path.glob("*/*.bin")})
        raise ValueError(f"it is a pipeline of several models; give one of its folders or files{': ' + _listed(kids) if kids else ''}")
    files = _files(path) if path.is_dir() else [path]
    first = files[0].suffix.lower() if files else ""
    if first == ".safetensors":
        kind = "safetensors"
        tensors = [t for f in files for t in _safetensors(f)]
        for f in files:
            extra = _header(f)[0].get("__metadata__")
            metadata |= extra if isinstance(extra, dict) else {}
        parts = None
    elif first == ".onnx":
        if importlib.util.find_spec("onnx") is None:
            raise ValueError("ONNX models need the onnx package. Install it with: pip install onnx")
        kind, tensors, parts = "onnx", [], []
        for f in files:
            found, own, output, dims, beside, widths = _onnx(f)
            apart |= beside
            packed |= widths
            tensors += [replace(t, name=f"{f.name}:{t.name}") for t in found]
            if len(files) > 1:  # separate files don't say how they connect
                own = [Part(f"{f.stem} {p.id}" if len(own) > 1 else f.stem, p.layers) for p in own]
                output, dims = None, {}
            parts += own
    elif suffix in (".npz", ".msgpack") or (path.is_dir() and not files):
        from .artifacts import weights

        kind = suffix[1:] or "orbax"
        tensors = [Tensor(k.replace("/", "."), str(v.dtype), tuple(v.shape)) for k, v in weights(path).items()]
        parts = None
    else:
        tensors = []
        for i, f in enumerate(files):
            raw, code, storages = _torch_payload(f)
            if code and isinstance(raw, _Inert) and len(files) == 1:
                kind = "torchscript"
                buffers: set[str] = set()
                tensors, parts, output = _script_parts(raw, code, buffers)
                unread = unread or _unread(raw, storages, tensors, buffers)
                # Quantized modules keep their weights in forms of their own, so what was found isn't all.
                if any(".quantized." in x for x in _script_classes(raw)):
                    quantized = "PyTorch quantized TorchScript, which isn't supported yet, so parameters aren't counted"
            else:
                kind, parts = "pytorch", None
                own = _state_tensors(raw)
                unread = unread or _unread(raw, storages, own, set())
                quantized = quantized or _quantized_by_pytorch(raw, own)
                own = _without_quant_helpers(own)
                copies += _dropped_copies(raw, own)
                steps = steps or _training_steps(raw)
                # Storage numbers start again in each file.
                tensors += [replace(t, shared=(i, t.shared)) for t in own]
    parts = _in_order(parts) if parts is not None else None
    quantization, adapter = f"ONNX Runtime {', '.join(sorted(packed))}" if packed else None, None
    if parts is None:
        if len(files) > 1 and len({t.name for t in tensors}) < len(tensors):
            raise ValueError(f"these files are not parts of one model; give one of them: {_listed(files)}")
        tensors = _without_repeats(tensors)
        tensors, quantization = _unquantize(tensors, path if path.is_dir() else path.parent, metadata)
        tensors, adapter = _adapter(tensors, path if path.is_dir() else path.parent)
        tensors = [t for t in tensors if t.dtype not in ("bool", "int64", "int32", "int16") and not BUFFER.search(t.name) and not STATISTIC.search(t.name)]
        # Formats store tensors in different orders, and a sharded model cuts blocks in half. Order by name instead.
        tensors, dropped = _without_copies(sorted(tensors, key=lambda t: _natural(t.name)))
        copies += dropped
        parts = _named_parts(tensors)
    if not tensors:
        raise ValueError("its weights are saved in a way that isn't supported yet" if unread or quantized else "it holds no weights")
    unknown = any(t.packed == "unknown" for t in tensors)
    if unknown:
        quantization = quantization if kind != "onnx" else "Packed in a way that isn't supported yet, so parameters aren't counted"
        for part in parts:
            _drop_partial_sums(part.layers)
    quantization = quantized or quantization
    if unread or "aren't counted" in (quantized or ""):
        unknown = True
        for part in parts:  # a part's size would leave out what wasn't read
            _drop_sizes(part.layers)
    types: dict[str, int] = {}
    for t in _once(tensors):  # tied weights show in each layer that uses them, but count once
        types[t.dtype] = types.get(t.dtype, 0) + t.size
    size = sum(f.stat().st_size for f in (files if path.is_dir() and files else [path] if path.is_file() else path.rglob("*")) if f.is_file())
    size += sum(f.stat().st_size for f in apart - {f.resolve() for f in files})

    def fact(value, **extra):
        return {"value": value, **extra, "from": "file"}

    facts = {} if unknown else {"parameters": fact(sum(types.values())), "precision": fact(types)}
    facts["file_size"] = fact(size, unit="bytes")
    if quantization:
        facts["quantization"] = fact(quantization)
    if unread and "aren't counted" not in (quantized or ""):  # which already says why
        facts["not_counted"] = fact(f"some stored weights can't be read ({unread}), so parameters aren't counted")
    if adapter:
        facts["adapter"] = fact(adapter)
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
    if unread:  # the layers found may not be the first and last
        taken = given = None
    if taken:
        facts["inputs"] = fact(taken)
    if given:
        facts["outputs"] = fact(given)
    if steps:
        facts["training_steps"] = fact(steps[0], unit=steps[1])
    for key, stated in policy_config.read(path).items():
        facts.setdefault(key, stated)  # what the weights say is never replaced by a config
    # PyTorch pickles give shapes, not values, so only safetensors buffers can be read.
    stored = [t for f in files if f.suffix.lower() == ".safetensors" for t in _safetensors(f)]
    normalized = normalization.read(path, stored)
    described = {
        # Its own name, not that of a file it links to: the Hugging Face cache links to files named by hash.
        "file": path.name if path.name not in ("", "..") else path.resolve().name,
        "format": kind,
        "facts": facts,
        "parts": [{"id": p.id, **({"inputs": p.inputs} if p.inputs else {}), "layers": p.layers} for p in parts],
        **({"output": output} if output else {}),
        **({"normalization": normalized} if normalized else {}),
    }
    return policy_roles.add(described, tensors)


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
    "not_counted": "Not counted",
    "quantization": "Quantization",
    "adapter": "Adapter",
    "file_size": "File size",
    "policy_type": "Policy type",
    "cameras": "Image inputs",
    "state_size": "State size",
    "action_size": "Action size",
    "action_chunk": "Actions predicted at once",
    "action_steps": "Actions run per prediction",
    "observation_steps": "Observation steps used",
    "training_steps": "Training steps",
    "planned_training_steps": "Training steps planned",
    "batch_size": "Batch size",
    "dataset": "Dataset",
    "training_time": "Training time",
}


def with_info(policy: dict[str, Any], path: str | Path) -> dict[str, Any]:
    """Add facts from a YAML or JSON file, marked as typed in by a person."""
    from .artifacts import config

    policy, info = policy_roles.apply_labels(policy, config(Path(path)), Path(path).name)
    facts = dict(policy["facts"])
    for key, value in info.items():
        if key == "label":
            raise ValueError(f"{Path(path).name}: 'label' isn't known. Did you mean labels, such as  labels: {{model.head: action}}?")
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
        if not good or fact.get("from") not in ("file", "config", "you") or not isinstance(fact.get("unit", ""), str):
            return f"the fact {key!r} is not valid"
    if problem := policy_roles.roles_problem(policy):
        return problem
    if "normalization" in policy and (problem := normalization.problem(policy["normalization"])):
        return problem
    ids = [p.get("id") if isinstance(p, dict) else None for p in policy["parts"]]
    if not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        return "each part needs its own name"

    def bad(layers: Any, depth: int = 0) -> bool:
        return depth > 20 or not isinstance(layers, list) or any(
            not isinstance(x, dict) or not isinstance(x.get("op"), str)
            or any(k in x and not _is_count(x[k]) for k in ("in", "out", "parameters", "count", "depth", "directions", "rank"))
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


ACTS = set(ACTIVATIONS.values())
SILENT = {"pytorch", "safetensors", "npz", "msgpack", "orbax"}  # these hold names and sizes, not what runs between
OPPOSITES = [("in", "out"), ("input", "output"), ("down", "up"), ("encoder", "decoder")]


def _bare(layer: dict[str, Any], quiet: bool) -> dict[str, Any]:
    """What makes two layers alike. ``quiet``: one file can't record activations, so leave them out."""
    out = {k: v for k, v in layer.items() if k not in ("name", "layers") or k == "name" and layer["op"] == "LoRA"}
    if "layers" in layer:
        out["layers"] = [_bare(x, quiet) for x in layer["layers"] if not (quiet and x["op"] in ACTS)]
    return out


def _key(layer: dict[str, Any], quiet: bool = False) -> str:
    return json.dumps(_bare(layer, quiet), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _worth(layer: dict[str, Any], quiet: bool = False) -> int:
    if layer["op"] == "Block":
        return sum(_worth(x, quiet) for x in layer.get("layers", []))
    if layer["op"] in ACTS:  # an activation has no size, so a match says little
        return 0 if quiet else 1
    return 4 if layer.get("parameters") else 1


class _Unit(NamedTuple):
    """One layer, or one block of a run of blocks, so that a run can be split where the other model differs."""

    layer: dict[str, Any]
    blocks: int
    parameters: int
    key: str
    worth: int


def _units(layers: list[dict], quiet: bool) -> list[_Unit]:
    total = sum(x.get("count", 1) for x in layers if x["op"] == "Block")
    units = []
    for x in layers:
        size = x.get("parameters", 0)
        if x["op"] != "Block":
            units.append(_Unit(x, 1, size, _key(x, quiet), _worth(x, quiet)))
            continue
        count = x.get("count", 1)
        split = count if count and total <= 2000 else 1  # a recording can claim any count
        one = _Unit(x, count // split, size // split, _key({k: v for k, v in x.items() if k not in ("count", "parameters")}, quiet), _worth(x, quiet))
        units += [one._replace(parameters=one.parameters + size % split), *[one] * (split - 1)]
    return units


def _flat(layer: dict[str, Any], quiet: bool, out: list[tuple[str, str]]) -> None:
    """The layers a block stands for, written out, as (key, op). Stops growing after a few hundred."""
    if layer["op"] == "Block":
        for _ in range(min(layer.get("count", 1), 500)):
            had = len(out)
            for x in layer.get("layers", []):
                if len(out) > 500:
                    return
                _flat(x, quiet, out)
            if len(out) == had:  # empty blocks, nested with large counts, would take forever
                return
    elif not (quiet and layer["op"] in ACTS):
        out.append((_key(layer, quiet), layer["op"]))


def _fold(layers: list[dict], other: list[dict], quiet: bool) -> list[dict]:
    """Write layers as blocks where the other model has a block of the same layers, as with one camera against two."""
    blocks: dict[str, list] = {}
    for x in other:
        if x["op"] == "Block":
            want: list[tuple[str, str]] = []
            for kid in x.get("layers", []):
                _flat(kid, quiet, want)
            if 1 < len(want) <= 500:
                blocks.setdefault(json.dumps(sorted(want)), want)
    if len(layers) > 2000:
        return layers
    for want in list(blocks.values())[:50]:
        keys, ops = sorted(k for k, _ in want), sorted(op for _, op in want)

        def end(i: int) -> int | None:
            """Where one written-out copy of the block that starts at i ends."""
            got: list[tuple[str, str]] = []
            j = i
            while j < len(layers) and len(got) < len(want):
                _flat(layers[j], quiet, got)
                j += 1
            if len(got) != len(want) or (j - i == 1 and layers[i]["op"] == "Block"):
                return None
            left = list(keys)
            for k, _ in got:
                if k in left:
                    left.remove(k)
            # Nearly the same is enough for a long block: one size may differ between the two models.
            if left and (len(want) < 8 or len(left) * 4 > len(want) or sorted(op for _, op in got) != ops):
                return None
            while quiet and j < len(layers) and layers[j]["op"] in ACTS:
                j += 1
            return j

        out, i = [], 0
        while i < len(layers):
            first = j = end(i)
            runs = 0
            while j is not None:
                runs, last = runs + 1, j
                j = end(last)
                if j is not None and _key({"op": "", "layers": layers[last:j]}, quiet) != _key({"op": "", "layers": layers[i:first]}, quiet):
                    j = None
            # One copy of a few layers proves little, unless it is all there is.
            if runs and (runs > 1 or len(want) >= 8 or (i == 0 and last == len(layers))):
                out.append({"op": "Block", "count": runs, "layers": layers[i:first], "parameters": _count(layers[i:last])})
                i = last
            else:
                out.append(layers[i])
                i += 1
        layers = out
    return layers


def _table(a: list[_Unit], b: list[_Unit], quiet: bool, seen: dict) -> tuple[list[list[int]], Any]:
    if len(a) * len(b) > 4_000_000:
        raise ValueError("These models have too many layers to line up")
    best = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]

    def score(i, j):
        u, v = a[i], b[j]
        if u.key == v.key:
            return u.worth
        x, y = u.layer, v.layer
        if x["op"] == "Block" and y["op"] == "Block":
            if (u.key, v.key) not in seen:
                inner = _table(_units(x.get("layers", []), quiet), _units(y.get("layers", []), quiet), quiet, seen)[0][0][0]
                seen[u.key, v.key] = max(inner, 1)  # the more alike two blocks are inside, the more likely a pair
            return seen[u.key, v.key]
        if x["op"] == y["op"]:
            return 1
        return int("LoRA" in (x["op"], y["op"]) and (x.get("in"), x.get("out")) == (y.get("in"), y.get("out")))

    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            s = score(i, j)
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + s if s else 0)
    return best, score


def align(a: list[dict], b: list[dict], quiet: bool = False) -> tuple[list[tuple[dict | None, dict | None]], float]:
    """Line up two lists of layers in order, and say how alike they are from 0 to 1."""
    rows, alike, _ = _lined(a, b, quiet)
    return [(x and x.layer, y and y.layer) for x, y in rows], alike


def _lined(a: list[dict], b: list[dict], quiet: bool) -> tuple[list[tuple[_Unit | None, _Unit | None]], float, float]:
    """The same, block by block, plus how much of both lists matched, which tells near-ties apart."""
    ua, ub = _units(_fold(a, b, quiet), quiet), _units(_fold(b, a, quiet), quiet)
    swap = [u.key for u in ub] < [u.key for u in ua]  # work one way round, so that swapping A and B mirrors the result
    if swap:
        ua, ub = ub, ua
    best, score = _table(ua, ub, quiet, {})
    rows, i, j = [], 0, 0
    while i < len(ua) or j < len(ub):
        if i < len(ua) and j < len(ub) and score(i, j) and best[i][j] == best[i + 1][j + 1] + score(i, j):
            rows.append((ua[i], ub[j]))
            i, j = i + 1, j + 1
        elif i < len(ua) and (j == len(ub) or best[i][j] == best[i + 1][j]):
            rows.append((ua[i], None))
            i += 1
        else:
            rows.append((None, ub[j]))
            j += 1
    if swap:
        rows = [(y, x) for x, y in rows]
    ta, tb = sum(u.worth for u in ua), sum(u.worth for u in ub)
    return rows, best[0][0] / max(ta, tb, 1), 2 * best[0][0] / max(ta + tb, 1)


def _any_order(rows: list[tuple]) -> list[tuple]:
    """Pair identical layers that sit in different places first, for files that list layers by name only."""
    spare: tuple[dict, dict] = ({}, {})  # key -> rows with a layer on that side still looking for its twin
    moved: dict[int, list] = {}  # a row can be the earlier half of two pairs, one for each of its sides
    taken: set[tuple[int, int]] = set()  # (side, row)
    for n, row in enumerate(rows):
        if all(row) and row[0].key == row[1].key:
            continue
        for side in 0, 1:
            if not row[side]:
                continue
            waiting = spare[1 - side].get(row[side].key)
            if waiting:  # the pair goes where the first of the two was, whichever side that is
                m = waiting.pop(0)
                pair = (rows[m][0], row[1]) if side else (row[0], rows[m][1])
                moved.setdefault(m, []).append(((n, sorted(u.key for u in pair)), pair))
                taken |= {(side, n), (1 - side, m)}
            else:
                spare[side].setdefault(row[side].key, []).append(n)
    out = []
    for n, row in enumerate(rows):
        left = tuple(None if (side, n) in taken else row[side] for side in (0, 1))
        out += [pair for _, pair in sorted(moved.get(n, []), key=lambda entry: entry[0])]
        out += [left] if any(left) else []
    return out


def _alike_unsized(x: dict, y: dict) -> bool:
    """Whether two layers are the same but for a size that one file doesn't give."""
    if x["op"] == "Block" or ("parameters" in x) == ("parameters" in y):
        return False
    a, b = (_key({k: v for k, v in z.items() if k != "parameters"}) for z in (x, y))
    return a == b and any(k in x for k in ("in", "out", "shape"))


def _status(x: Any, y: Any, same: bool) -> str:
    return "only in A" if y is None else "only in B" if x is None else "same" if same else "changed"


def _runs(rows: list[tuple]) -> list[tuple[list[_Unit], list[_Unit]]]:
    """Put neighbouring blocks that line up the same way back together, extra copies included."""

    def kind(run):  # the inner layers too: blocks alike but for an activation stay apart, so that none is hidden
        return tuple((side[0].key, side[0].layer.get("layers")) if side else None for side in run)

    def extra(more, run):  # one-sided copies of the block that a two-sided run already holds
        one = [k for k in range(2) if more[k]]
        return len(one) == 1 and all(run) and all(u.layer["op"] == "Block" for side in (*more, *run) for u in side[:1]) and kind(more)[one[0]] == kind(run)[one[0]]

    out: list[tuple[list, list]] = []
    for x, y in rows:
        run = ([x] if x else [], [y] if y else [])
        if out and kind(out[-1]) == kind(run) and all(u.layer["op"] == "Block" for u in (x, y) if u):
            out[-1][0].extend(run[0])
            out[-1][1].extend(run[1])
        else:
            out.append(run)
    done: list[tuple[list, list]] = []
    for run in out:
        if done and extra(run, done[-1]):
            done[-1] = (done[-1][0] + run[0], done[-1][1] + run[1])
        elif done and extra(done[-1], run):
            done[-1] = (done[-1][0] + run[0], done[-1][1] + run[1])
        else:
            done.append(run)
    return done


def _side(units: list[_Unit]) -> dict[str, Any] | None:
    if not units:
        return None
    layer = units[0].layer
    if layer["op"] != "Block":
        return layer
    count, size = sum(u.blocks for u in units), sum(u.parameters for u in units)
    if count == layer.get("count", 1) and size == layer.get("parameters", 0):
        return layer
    return {**layer, "count": count, **({"parameters": size} if "parameters" in layer else {})}


def _added(x: dict, y: dict, adapter: int | None) -> bool:
    """Whether the adapter's side holds a LoRA for a layer the whole model holds."""
    if adapter is None:
        return False
    whole, lora = (x, y) if adapter else (y, x)
    return lora["op"] == "LoRA" != whole["op"] and (whole.get("in"), whole.get("out")) == (lora.get("in"), lora.get("out"))


def _only_adds(rows: list[dict], adapter: int | None) -> bool:
    """Whether all that differs is what an adapter adds, or leaves to the whole model."""
    if adapter is None:
        return False
    left_out = "only in A" if adapter else "only in B"
    found = {r["status"] for r in rows}
    return "added" in found and found <= {"same", "not recorded", "added", left_out}


def _rows(a: list[dict], b: list[dict], quiet: bool, ordered: bool, silent: tuple[bool, bool],
          adapter: int | None = None) -> list[dict[str, Any]]:
    lined = _lined(a, b, quiet)[0]
    if not ordered:
        lined = _any_order(lined)
    out = []
    for ua, ub in _runs(lined):
        x, y = _side(ua), _side(ub)
        extra: dict[str, Any] = {}
        if x is None or y is None:
            missing = silent[1] if y is None else silent[0]
            status = "not recorded" if missing and (x or y)["op"] in ACTS else _status(x, y, False)
        elif x["op"] == y["op"] == "Block":
            inner = _rows(x.get("layers", []), y.get("layers", []), quiet, ordered, silent, adapter) if ua[0].key != ub[0].key else []
            differ = any(r["status"] not in ("same", "not recorded") for r in inner)
            counts = x.get("count", 1), y.get("count", 1)
            if differ:
                extra["layers"] = inner
            if counts[0] != counts[1]:
                extra["note"] = f"{counts[0]} vs {counts[1]} blocks"
            status = "changed" if differ or counts[0] != counts[1] else "same"
            if differ and counts[0] == counts[1] and _only_adds(inner, adapter):
                status = "added"
        else:
            status = "added" if _added(x, y, adapter) else _status(x, y, ua[0].key == ub[0].key or _alike_unsized(x, y))
        out.append({"a": x, "b": y, "status": status, **extra})
    return out


def _name_alike(x: str, y: str) -> float:
    """How alike two part names are, from 0 to 1, or -1 for opposites such as mlp_in and mlp_out."""
    wx, wy = (set(re.split(r"[._ ]+", s.lower())) - {""} for s in (x, y))
    for one, two in OPPOSITES:
        for p, q in ((one, two), (two, one)):
            if p in wx - wy and q in wy - wx:
                return -1
    ex, ey = x.partition(".")[2], y.partition(".")[2]
    if ex and ex in (y, ey) or ey and ey == x:  # the same part under another prefix
        return 0.9
    return len(wx & wy) / max(len(wx | wy), 1)


def _widened(x: dict, y: dict) -> bool:
    """Whether two parts could be one that changed size: mostly the same types, taking or giving the same size."""
    a: list[tuple[str, str]] = []
    b: list[tuple[str, str]] = []
    for part, out in ((x, a), (y, b)):
        for layer in part["layers"]:
            _flat(layer, True, out)
    left = [op for _, op in b]
    for _, op in a:
        if op in left:
            left.remove(op)
    if 2 * (len(b) - len(left)) < max(len(a), len(b), 1):
        return False
    sizes = [[[z[k] for z in part["layers"] if k in z] for k in ("in", "out")] for part in (x, y)]
    (xi, xo), (yi, yo) = sizes
    return xi[:1] == yi[:1] != [] or xo[-1:] == yo[-1:] != []


def _shapes(layers: list[dict], lora: bool, times: int, out: Counter) -> Counter:
    """How often each (in, out) appears, blocks written out: of the LoRA layers, or of the others."""
    for x in layers:
        if x["op"] == "Block":
            _shapes(x.get("layers", []), lora, times * x.get("count", 1), out)
        elif "in" in x and "out" in x and (x["op"] == "LoRA") == lora:
            out[x["in"], x["out"]] += times
    return out


def _unread_weights(policy: dict[str, Any]) -> bool:
    """Whether the file holds weights that couldn't be read, so that its layers aren't all listed."""
    quantization = policy["facts"].get("quantization", {}).get("value")
    return "parameters" not in policy["facts"] and (
        "not_counted" in policy["facts"] or isinstance(quantization, str) and "aren't counted" in quantization)


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Line up the facts and parts of two described models."""
    pa, pb = list(a["parts"]), list(b["parts"])
    pairs: list[tuple[dict, dict]] = []
    silent = a.get("format") in SILENT, b.get("format") in SILENT
    quiet = any(silent)

    def take(x, y):
        pairs.append((x, y))
        pa.remove(x)
        pb.remove(y)

    for x in list(pa):  # the same name
        y = next((p for p in pb if p["id"] == x["id"]), None)
        if y:
            take(x, y)

    def best(enough_name: float, enough: float):
        """Take the most alike pairs first, judged by name and then by layers."""
        found = []
        for i, x in enumerate(pa):
            for j, y in enumerate(pb):
                name = _name_alike(x["id"], y["id"])
                if name < enough_name:
                    continue
                _, s, both = _lined(x["layers"], y["layers"], quiet)
                if s >= enough:
                    first = (name, both) if enough_name > 0 else (both, name)
                    found.append(((*first, -i - j, -abs(i - j)), sorted((x["id"], y["id"])), x, y))
        for *_, x, y in sorted(found, key=lambda r: r[:2], reverse=True):
            if any(p is x for p in pa) and any(p is y for p in pb):
                take(x, y)

    lora = "adapter" in a["facts"], "adapter" in b["facts"]
    adapter = None if lora[0] == lora[1] else int(lora[1])  # the side whose file is an adapter, if just one is
    if adapter is not None:  # its names are often cut short, so go by the one part its layers fit
        for x in list(pb if adapter else pa):
            need = _shapes(x["layers"], True, 1, Counter())
            fits = [y for y in (pa if adapter else pb) if need and _shapes(y["layers"], False, 1, Counter()) >= need]
            if len(fits) > 1:
                fits = [y for y in fits if y["id"].startswith(x["id"] + ".") or _name_alike(x["id"], y["id"]) > 0]
            if len(fits) == 1:
                take(*((fits[0], x) if adapter else (x, fits[0])))
    big = sum(len(p["layers"]) for p in pa) * sum(len(p["layers"]) for p in pb) > 4_000_000
    if not big:
        best(0.6, 0.25)  # names that nearly match
    roles = [(lambda m, p: p["id"] == m.get("output"), 0.3), (lambda m, p: p.get("inputs") == ["input"], 0.5)]
    for role, enough in roles:  # the same job, if the layers are alike too
        x, y = next((p for p in pa if role(a, p)), None), next((p for p in pb if role(b, p)), None)
        if x and y and _name_alike(x["id"], y["id"]) >= 0 and align(x["layers"], y["layers"], quiet)[1] >= enough:
            take(x, y)
    if not big:
        best(0, 0.5)
    if len(pa) == len(pb) == 1 and _name_alike(pa[0]["id"], pb[0]["id"]) >= 0 and _widened(pa[0], pb[0]):
        take(pa[0], pb[0])  # nothing else could match either of them
    rows = []
    notes: list[str] = []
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
        ordered = not (x and y) or bool(x.get("inputs") and y.get("inputs"))
        layers = _rows(x["layers"] if x else [], y["layers"] if y else [], quiet, ordered, silent, adapter)
        fed = bool(x and y and x.get("inputs") and y.get("inputs")) and {names.get(i, i) for i in x["inputs"]} != set(y["inputs"])
        status = _status(x, y, not fed and all(r["status"] in ("same", "not recorded") for r in layers))
        if status == "changed" and not fed and _only_adds(layers, adapter):
            status = "added"
        rows.append({
            "a": x and x["id"], "b": y and y["id"],
            "status": status,
            "inputs_differ": fed,
            "layers": layers,
        })
        for r in layers if x and y else []:  # a table the size of an output layer may be one weight saved twice
            z = r["a"] or r["b"]
            if r["status"].startswith("only") and z["op"] == "Embedding" and all(
                any(w["op"] == "Linear" and (w.get("in"), w.get("out")) == (z.get("out"), z.get("in")) for w in p["layers"]) for p in (x, y)
            ):
                notes.append(f"Only one file stores an Embedding of {z.get('in')} x {z.get('out')}, the size of an output layer in both. "
                             "Some files save one shared weight twice; names and sizes can't tell whether this is one.")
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
            else sorted(str(x["value"]).split(", ")) == sorted(str(y["value"]).split(", "))  # the same set
            if k == "activations"
            else (x["value"], x.get("unit") or "") == (y["value"], y.get("unit") or "")
        )
        status = _status(x, y, same) if x or y else "not provided"
        if k == "activations" and (x is None and silent[0] or y is None and silent[1]):
            status = "not recorded"
        note = None
        if k in ("parameters", "file_size") and status == "changed" and any(lora):
            note = "both are adapters" if all(lora) else "one is an adapter"
        facts.append({"key": k, "a": x, "b": y, "status": status, **({"note": note} if note else {})})
    if all(silent) and "activations" not in fa and "activations" not in fb:
        notes.append("Neither file records activations or the order layers run in, so differences in those can't be seen.")
    partial = _unread_weights(a) or _unread_weights(b)
    if partial:
        notes.append("Some weights can’t be read, so a layer shown in only one file may be in both.")
    regrouped = _regrouped(a, b, rows, quiet)
    if regrouped:
        notes.append("Both files hold the same layers, grouped or ordered differently, so the parts don’t line up one to one.")
    normalized = normalization.compare(a.get("normalization"), b.get("normalization"))
    return {"facts": facts, "parts": rows, "notes": list(dict.fromkeys(notes)), "regrouped": regrouped, "partial": partial,
            **({"normalization": normalized} if normalized else {})}


def _bag(layers: list[dict], quiet: bool, times: int, out: Counter) -> None:
    """Count each kind of layer, blocks written out."""
    for x in layers:
        if x["op"] == "Block":
            _bag(x.get("layers", []), quiet, times * x.get("count", 1), out)
        elif not (quiet and x["op"] in ACTS):
            out[_key(x, quiet)] += times


def _regrouped(a: dict, b: dict, rows: list[dict], quiet: bool) -> int:
    """How many layers both hold, if they are the very same but don't line up. 0 otherwise."""
    if not any(r["status"] not in ("same", "not recorded") for part in rows for r in part["layers"]):
        return 0
    bags: tuple[Counter, Counter] = (Counter(), Counter())
    for policy, bag in zip((a, b), bags):
        for part in policy["parts"]:
            _bag(part["layers"], quiet, 1, bag)
    sizes = [_value(p, "parameters") for p in (a, b)]
    if bags[0] != bags[1] or (None not in sizes and sizes[0] != sizes[1]):
        return 0
    # Parts of one name that each hold something the other doesn't have really differ: an actor and critic that swapped sizes.
    ids = [{p["id"]: p["layers"] for p in policy["parts"]} for policy in (a, b)]
    for name in ids[0].keys() & ids[1].keys():
        x, y = Counter(), Counter()
        _bag(ids[0][name], quiet, 1, x)
        _bag(ids[1][name], quiet, 1, y)
        if x != y and (ids[0].keys() == ids[1].keys() or x - y and y - x):
            return 0
    return sum(bags[0].values())


def _facts(policy: dict[str, Any]) -> dict[str, Any]:
    names: list[str] = []

    def walk(layers):
        for x in layers:
            if x["op"] in ACTS and x["op"] not in names:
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


def _share(count: int, total: int) -> str:
    percent = math.floor(count / total * 100 + 0.5)
    return "<1%" if count and not percent else ">99%" if percent == 100 and count < total else f"{percent}%"


def _apart(x: float, y: float, many: str = "many", fewer: str = "fewer") -> str:
    """How two sizes differ, in the same words as the review page."""
    r = y / x
    percent = math.floor(abs(r - 1) * 100 + 0.5)
    if abs(r - 1) < 0.005:
        return "under 1% apart"
    if r >= 2:
        return f"{_times(r)} times as {many}"
    return f"over 99% {fewer}" if r < 1 and percent == 100 and y else f"{'+' if r > 1 else '-'}{percent}%"


def show_fact(key: str, fact: dict[str, Any] | None) -> str:
    if not fact:
        return "Not provided"
    value, unit = fact["value"], fact.get("unit")
    if key == "precision":
        total = sum(value.values()) or 1
        text = ", ".join(t if len(value) == 1 else f"{t} {_share(n, total)}" for t, n in sorted(value.items(), key=lambda v: (-v[1], v[0])))
    elif key == "file_size":
        text = next((f"{_fixed(value / s, '.1'):.1f} {u}" for s, u in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")) if value >= s), f"{value} bytes")
    else:
        text = _number(value) if isinstance(value, (int, float)) else value
        text += f" {unit}" if unit else ""
    return text + {"you": " (typed in)", "config": " (config)"}.get(fact.get("from"), "")


# --- summary ------------------------------------------------------------------------------------------------
# mockup/app/model.js writes the same sentences. Keep the two in step.

JOBS = policy_roles.NAMES
_SETUP = ("policy_type", "cameras", "state_size", "action_size", "action_chunk")


def _fixed(value: float, spec: str) -> float:
    """Round half up, as JavaScript's toFixed and toPrecision do. ``spec`` is ".1" (decimals) or "3g" (digits)."""
    exact = Decimal(value)
    places = 1 if spec == ".1" else int(spec[0]) - 1 - exact.adjusted()
    return float(exact.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)) if value else 0.0


def _times(r: float) -> str:
    for size, word in ((1e9, " billion"), (1e6, " million")):
        if r >= size or size == 1e9 and r >= 999.5e6:
            r = max(r, size)
            return f"{_number(_fixed(r / size, '2g'))}{word}"
    return f"{math.floor(r + 0.5):,}" if r >= 10 else f"{_fixed(r, '.1'):g}"


def _brief(v: int) -> str:
    for size, letter in ((1e9, "B"), (1e6, "M")):
        if v >= size * 0.9995:  # 999,999,999 is 1B, not 1000M
            return f"{_fixed(max(v, size) / size, '3g'):.15g}{letter}"
    return f"{math.floor(v / 1e3 + 0.5)}K" if v >= 1e4 else _number(v)


def _briefs(x: int, y: int) -> tuple[str, str] | None:
    """Short texts for two counts, with a digit more if needed to tell them apart. None if they still look alike."""
    short = _brief(x), _brief(y)
    if x == y or short[0] != short[1]:
        return short
    letter = short[0][-1] if short[0][-1] in "BM" else "K"
    size = {"B": 1e9, "M": 1e6, "K": 1e3}[letter]

    def longer(v):
        d = Decimal(v / size)
        return f"{d.quantize(Decimal(1).scaleb(d.adjusted() - 3), ROUND_HALF_UP):f}{letter}"

    q = longer(x), longer(y)
    return q if q[0] != q[1] else None


def _value(policy: dict | None, key: str) -> Any:
    fact = policy["facts"].get(key) if policy else None
    return fact.get("value") if fact else None


def _roles(policy: dict | None) -> list[dict[str, Any]] | None:
    """Parameters per job, in the order of JOBS. None unless the entries add up to the parameter count."""
    total = _value(policy, "parameters")
    if not policy or not isinstance(policy.get("roles"), list) or not total or "adapter" in policy["facts"]:
        return None
    every, typed = Counter(), Counter()
    for r in policy["roles"]:
        if not (isinstance(r, dict) and r.get("role") in tuple(JOBS) and _is_count(r.get("parameters"))
                and r.get("from") in ("file", "config", "you")):
            return None
        every[r["role"]] += r["parameters"]
        typed[r["role"]] += r["parameters"] if r["from"] == "you" else 0
    if sum(every.values()) != total:
        return None
    return [{"role": k, "n": every[k], "typed": typed[k], "share": every[k] / total, "text": _share(every[k], total)}
            for k in JOBS if every[k]]


def _plural(n: int, word: str) -> str:
    return word if n == 1 else word + "s"


def _listed_words(words: list[str]) -> str:
    return "".join(words) if len(words) < 2 else ", ".join(words[:-1]) + " and " + words[-1]


def _job_words(roles: list[str], typed: dict[str, bool]) -> str:
    """``typed``: jobs with labels a person typed in, and whether all of it was."""
    return _listed_words([JOBS[r].lower() + ("" if r not in typed else " (typed in)" if typed[r] else " (partly typed in)") for r in roles])


def _labelled(roles: list[dict]) -> list[str]:
    return [r["role"] for r in roles if r["role"] != "unlabelled"]


def _size_line(policies: list[dict], names: list[str]) -> str:
    n = [_value(p, "parameters") for p in policies]
    adapter = ["adapter" in p["facts"] for p in policies]
    if len(policies) == 1:
        if adapter[0]:
            return f"{names[0]}’s file is an adapter, so it holds only part of a model."
        return f"{names[0]}’s size isn’t known." if n[0] is None else f"{names[0]} has {_brief(n[0])} {_plural(n[0], 'parameter')}."
    if all(adapter):
        return "Both files are adapters, which hold only part of a model, so sizes aren’t compared."
    if any(adapter):
        return f"{names[0 if adapter[0] else 1]}’s file is an adapter, which holds only part of a model, so sizes aren’t compared."
    if n == [None, None]:
        return "Neither size is known."
    if None in n:
        k = 1 if n[0] is None else 0
        return f"{names[k]} has {_brief(n[k])} {_plural(n[k], 'parameter')}; {names[1 - k]}’s size isn’t known."
    if n[0] == n[1]:
        return f"Both have {_brief(n[0])} {_plural(n[0], 'parameter')}."
    big = 0 if n[0] > n[1] else 1
    if not n[1 - big]:
        return f"{names[big]} has {_brief(n[big])} {_plural(n[big], 'parameter')} and {names[1 - big]} has 0."
    r = n[big] / n[1 - big]
    if r >= 2:
        return f"{names[big]} is {_times(r)} times as large."
    return "Their sizes are under 1% apart." if r - 1 < 0.005 else f"{names[big]} is {math.floor((r - 1) * 100 + 0.5)}% larger."


def _held_by_one(policies: list[dict], names: list[str]) -> list[str]:
    """Name the parts only the larger file holds, when everything else is the same size and they are most of the gap."""
    n = [_value(p, "parameters") for p in policies]
    if len(policies) != 2 or None in n or n[0] == n[1] or any("adapter" in p["facts"] for p in policies):
        return []
    try:
        rows = compare(*policies)["parts"]
    except ValueError:
        return []
    big = 0 if n[0] > n[1] else 1
    parts = [{p["id"]: p["layers"] for p in policy["parts"]} for policy in policies]

    def size(layers):
        known = all("parameters" in x or x["op"] in ACTS for x in layers)
        return sum(x.get("parameters", 0) for x in layers) if known else None

    extra: list[tuple[int, int, str]] = []
    shared = 0
    for i, row in enumerate(rows):
        ids = row["a"], row["b"]
        found = [None if name is None else size(parts[k][name]) for k, name in enumerate(ids)]
        if any(name is not None and v is None for name, v in zip(ids, found)):
            return []
        if None not in ids:
            if found[0] != found[1]:
                return []
            shared += found[0]
        elif ids[big] is None:
            if found[1 - big]:
                return []
        elif found[big]:
            # "other" is the weights outside any part, so name them instead.
            layers = parts[big][ids[big]]
            own = [str(x["name"]) for x in layers if "name" in x] if ids[big] == "other" else []
            extra.append((-found[big], i, _listed_words(own[:3]) if own else ids[big]))
    held, gap = -sum(e[0] for e in extra), n[big] - n[1 - big]
    if not shared or not gap / 2 <= held <= gap * 1.5:
        return []
    listed = [e[2] for e in sorted(extra)]
    if len(listed) > 3:
        listed = [*listed[:3], f"{len(listed) - 3} more"]
    return [f"Most of the difference is in parts only {names[big]} holds: {_listed_words(listed)}."]


def _job_lines(policies: list[dict], names: list[str]) -> list[str]:
    """ "Only" is said of labels, since a part that isn't labelled could do any job.

    A job under 1% of a model is left to the table: it is too small to call a part of it.
    """
    roles = [_roles(p) for p in policies]
    every = [None if r is None else _labelled(r) for r in roles]
    found = [None if r is None else [x["role"] for x in r if x["role"] != "unlabelled" and x["share"] >= 0.01] for r in roles]
    typed = [{x["role"]: x["typed"] == x["n"] for x in r or [] if x["typed"]} for r in roles]

    def have(k, jobs):
        return f"{names[k]} has {_job_words(jobs, typed[k])} parts."

    def none(k):
        return f"Nothing in {names[k]} is labelled by job."

    def marked(out):
        """Say so where a person's labels count but no job named above carries the mark."""
        said = any("typed" in line for line in out)
        who = [names[k] for k, t in enumerate(typed) if t]
        return out if said or not who or not out else [*out, f"Some labels in {_listed_words(who)} were typed in."]

    if len(policies) == 1 or roles[0] is None or roles[1] is None:
        k = 0 if roles[0] is not None else 1
        if k >= len(roles) or roles[k] is None:
            return []
        return marked([have(k, found[k])] if found[k] else [] if every[k] else [none(k)])
    if not every[0] or not every[1]:
        k = 0 if every[0] else 1
        if not every[k]:
            return marked(["Nothing in either file is labelled by job."])
        return marked([*([have(k, found[k])] if found[k] else []), none(1 - k)])
    grey = [next((r["share"] for r in side if r["role"] == "unlabelled"), 0) for side in roles]
    much = [g > 0.2 for g in grey]
    greyed = [next((r["text"] for r in side if r["role"] == "unlabelled"), "0%") for side in roles]
    both = [r for r in found[0] if r in found[1]]
    own = [(k, [r for r in found[k] if r not in every[1 - k]]) for k in (0, 1)]
    own = sorted((o for o in own if o[1]), key=lambda o: list(JOBS).index(o[1][0]))
    either = {r: typed[0].get(r, False) and typed[1].get(r, False) for r in [*typed[0], *typed[1]]}
    out = [f"Both have {_job_words(both, either)} parts."] if both else []
    told = set()  # models whose unlabelled share is already given
    for k, jobs in own:
        if much[1 - k]:
            told.add(1 - k)
            out.append(f"{names[k]} has parts labelled {_job_words(jobs, typed[k])}; {names[1 - k]} may have them too, "
                       f"as {greyed[1 - k]} of it isn’t labelled.")
        else:
            out.append(f"Only {names[k]} has parts labelled {_job_words(jobs, typed[k])}." if both else have(k, jobs))
    if all(much):
        return marked([*out, "Much of both isn’t labelled in the file, so shares aren’t compared."])
    if any(much):
        k = 0 if much[0] else 1
        return marked([*out, "So shares aren’t compared." if k in told else
                       f"{greyed[k]} of {names[k]} isn’t labelled in the file, so shares aren’t compared."])
    # A share is only called larger if the other model's unlabelled weights couldn't close the gap.
    best = None
    for role in both:
        v = [next(r for r in side if r["role"] == role) for side in roles]
        high = 0 if v[0]["share"] > v[1]["share"] else 1
        d = v[high]["share"] - v[1 - high]["share"]
        if d >= 0.05 and d > grey[1 - high] + 1e-9 and (best is None or d > best[0] + 1e-9):
            best = d, role, high, v
    if best:
        _, role, high, v = best
        note = ", counting typed-in labels" if typed[0] or typed[1] else ""
        out.append(f"{JOBS[role]} is a larger share of {names[high]} ({v[high]['text']} vs {v[1 - high]['text']}{note}).")
    return marked(out)


def _camera_count(value: Any) -> int | None:
    """How many cameras a list such as "top (3 x 96 x 96), wrist (3 x 96 x 96)" names, or None if it isn't one."""
    if not isinstance(value, str):
        return None
    items = re.split(r"(?<=\)), ", value)
    return len(items) if all(re.fullmatch(r"[^()]+ \([^()]*\)", c) for c in items) else None


def _given(fact: dict, text: Any = None) -> str:
    if text is None:
        value, unit = fact["value"], fact.get("unit")
        text = (_number(value) if isinstance(value, (int, float)) else value) + (f" {unit}" if unit else "")
    return f"{text}" + (" (typed in)" if fact.get("from") == "you" else "")


def _setup_lines(policies: list[dict]) -> list[str]:
    out = []
    for key in _SETUP:
        facts = [p["facts"].get(key) for p in policies]
        if not all(facts):
            continue
        label = LABELS[key]
        if key == "cameras":
            count = [_camera_count(f["value"]) for f in facts]
            if len(facts) == 1:
                out += [f"{label}: {_given(facts[0], count[0])}."] if count[0] else []
            elif facts[0]["value"] != facts[1]["value"]:
                if not all(count):
                    out.append("Image inputs differ.")
                elif count[0] == count[1]:
                    out.append(f"Image inputs differ, {count[0]} each.")
                else:
                    out.append(f"{label}: {_given(facts[0], count[0])} vs {_given(facts[1], count[1])}.")
            continue
        if len(facts) == 2 and _given({**facts[0], "from": ""}) == _given({**facts[1], "from": ""}):
            continue
        out.append(f"{label}: {' vs '.join(map(_given, facts))}.")
    steps = [p["facts"].get("training_steps") for p in policies]
    if len(steps) == 2 and all(steps) and steps[0].get("unit") and steps[0].get("unit") == steps[1].get("unit") \
            and steps[0]["value"] != steps[1]["value"]:
        out.append(f"{LABELS['training_steps']}: {' vs '.join(map(_given, steps))}.")
    return out


def _run_order(policy: dict) -> list[dict] | None:
    """All the parts in the order data goes through them, if the file records one single line from input to output."""
    parts = policy["parts"]
    if len(parts) == 1:
        return parts if parts[0].get("inputs") in (None, ["input"]) else None
    if policy.get("format") in SILENT:
        return None
    order, left, fed = [], list(parts), ["input"]
    while left:
        found = [p for p in left if p.get("inputs") == fed]
        if len(found) != 1:
            return None
        left.remove(found[0])
        order.append(found[0])
        fed = [found[0]["id"]]
    return order if policy.get("output") in (None, fed[0]) else None


def _chain(policy: dict) -> str | None:
    """The widths of a model that is one plain stack of linear layers, from its input to its output."""
    order = _run_order(policy)
    if not order:
        return None
    widths: list[int] = []
    for x in (x for part in order for x in part["layers"]):
        if x["op"] in ACTS:
            continue
        if (x["op"] != "Linear" or not x.get("in") or not x.get("out") or widths and widths[-1] != x["in"]
                or policy.get("format") in SILENT and x["in"] == x["out"]):
            return None
        widths = widths or [x["in"]]
        widths.append(x["out"])
    if not 1 < len(widths) < 9:
        return None
    ends = _value(policy, "inputs"), _value(policy, "outputs")
    if ends[0] not in (None, widths[0]) or ends[1] not in (None, widths[-1]):
        return None
    return " → ".join(map(_number, widths))


def _shape_lines(policies: list[dict], names: list[str]) -> list[str]:
    out = []
    for key, label, verb in (("inputs", "Inputs", "take"), ("outputs", "Outputs", "give")):
        v = [_value(p, key) for p in policies]
        if None in v:
            continue
        if len(v) == 1:
            out.append(f"{label}: {_number(v[0])}.")
        elif v[0] == v[1]:
            out.append(f"Both {verb} {_number(v[0])} {_plural(v[0], key[:-1])}.")
        else:
            out.append(f"{label}: {_number(v[0])} vs {_number(v[1])}.")
    chains = [_chain(p) for p in policies]
    if len(chains) == 2 and all(chains):
        same = chains[0] == chains[1]
        out.append(f"Layer widths in both: {chains[0]}." if same else f"Layer widths: {chains[0]} vs {chains[1]}.")
    else:
        out += [f"Layer widths in {names[k]}: {w}." for k, w in enumerate(chains) if w]
    return out


def summary(a: dict | None, b: dict | None, names: list[str]) -> list[str]:
    """Up to two lines: size and jobs, then what differs in the set-up. Either policy may be None."""
    has = [k for k, p in enumerate((a, b)) if p]
    policies, names = [(a, b)[k] for k in has], [names[k] for k in has]
    if not policies:
        return []
    plain = not any(_labelled(_roles(p) or []) for p in policies)
    lines = [" ".join([_size_line(policies, names), *_held_by_one(policies, names), *_job_lines(policies, names)]),
             " ".join(_setup_lines(policies) + (_shape_lines(policies, names) if plain else []))]
    return [line for line in lines if line]


def layer_counts(result: dict[str, Any], names: list[str]) -> str:
    """How many layers, or blocks, are the same, changed or in one model only."""
    rows = [r for part in result["parts"] for r in part["layers"]]
    if result.get("partial"):
        return "Layers can’t be counted side by side, because some weights can’t be read"
    n = Counter(r["status"] for r in rows)
    words = (("same", "same"), ("changed", "changed"), ("added", "with adapter layers added"),
             ("only in A", f"only in {names[0]}"), ("only in B", f"only in {names[1]}"))
    items = [f"{n[k]:,} {w}" for k, w in words if n[k]]
    if result.get("regrouped"):
        items = [f"the same {result['regrouped']:,} in both, grouped or ordered differently"]
    if n["not recorded"]:  # only activations are ever unrecorded
        items.append(f"{n['not recorded']:,} {_plural(n['not recorded'], 'activation')} not recorded")
    blocks = not result.get("regrouped") and any((r["a"] or r["b"])["op"] == "Block" for r in rows)
    head = "Layers and blocks: " if blocks else "Layers: "
    return head + " · ".join(items) if items else ""


def show_layer(layer: dict[str, Any] | None) -> str:
    if not layer:
        return "-"
    text = layer["op"]
    if text == "LoRA" and "name" in layer:
        text += f" {layer['name']},"
    if layer["op"] == "Block":
        count, size = layer.get("count", 1), len(layer.get("layers", []))
        return f"{count} block{'' if count == 1 else 's'} of {size} layer{'' if size == 1 else 's'}"
    if "in" in layer:
        text += f" {layer['in']} > {layer.get('out', '?')}"
    elif "out" in layer:
        text += f" {layer['out']}"
    elif isinstance(layer.get("shape"), list):
        text += " " + (" x ".join(map(str, layer["shape"])) or "1")
    if isinstance(layer.get("kernel"), list):
        text += ", kernel " + "x".join(map(str, layer["kernel"]))
    text += f", rank {layer['rank']}" if "rank" in layer else ""
    text += f", {layer['depth']} deep" if "depth" in layer else ""
    return text + (", both directions" if layer.get("directions") == 2 else "")


def _same_size(part: dict[str, Any]) -> bool:
    if any("parameters" not in r[k] and r[k]["op"] not in ACTS for r in part["layers"] for k in "ab" if r[k]):
        return False  # some sizes aren't known
    a, b = (_count([r[k] for r in part["layers"] if r[k]]) for k in "ab")
    return a == b > 0


def _titles(a: dict[str, Any], b: dict[str, Any], paths: list[Any]) -> list[str]:
    """What to call the two models: their files, or their folders where both files have the same name."""
    names = [a["file"], b["file"]]
    if names[0] == names[1] and len(paths) == 2:
        names = [Path(p).absolute().parent.name for p in paths]
    return names if names[0] != names[1] and all(names) else ["A", "B"]


def _printable(text: str) -> str:
    """Names come from untrusted files. Control characters in them could take over a terminal."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", "\ufffd", text)


def _folded(row: tuple[str, ...], wide: int) -> list[tuple[str, ...]]:
    """A row whose names and layers are too long for their columns, over several lines."""
    cells = []
    for cell, width in zip(row[:3], (max(wide, 28), wide, wide)):
        lead = cell[: len(cell) - len(cell.lstrip(" "))]
        cells.append([cell] if len(cell) <= width else textwrap.wrap(
            cell.strip(), max(width, len(lead) + 12), initial_indent=lead, subsequent_indent=lead + "  ", break_on_hyphens=False))
    return [(*line, "" if i else row[3]) for i, line in enumerate(zip_longest(*cells, fillvalue=""))]


def as_text(a: dict[str, Any], b: dict[str, Any], paths: list[Any] = [], columns: int = 120) -> str:
    result = compare(a, b)
    names = _titles(a, b, paths)
    wide = max(20, min(44, (columns - 50) // 2))  # of a column, beside the labels and the differences
    rows: list[tuple[str, ...] | None] = [("", *(names if names != ["A", "B"] else (f"{a['file']} (A)", f"{b['file']} (B)")), "")]
    for f in result["facts"]:
        note = {"same": "same", "changed": "changed"}.get(f["status"], "")
        x, y = f["a"], f["b"]
        if x and y and (x.get("unit") or "") != (y.get("unit") or ""):
            note = "different units"
        elif f["status"] == "changed" and f["key"] in ("parameters", "file_size") and x["value"]:
            note = _apart(x["value"], y["value"], *(("large", "smaller") if f["key"] == "file_size" else ()))
        values = [show_fact(f["key"], v) for v in (x, y)]
        if f["status"] == "not recorded":
            note, values = "", ["Not recorded" if v is None else text for v, text in zip((x, y), values)]
        # A long list, such as cameras, takes a line for each item.
        cells = [textwrap.wrap(v, wide, break_long_words=False, break_on_hyphens=False) if len(v) > wide else [v] for v in values]
        for i, (left, right) in enumerate(zip_longest(*cells, fillvalue="")):
            label = "" if i else LABELS.get(f["key"], f["key"].replace("_", " ").capitalize())
            rows.append((label, left, right, "" if i else f.get("note", note)))
    roles = [_roles(a), _roles(b)]
    if any(roles):
        rows += [None, ("Parameters by job", "", "", "")]
        for key, label in JOBS.items():
            found = [next((r for r in side or [] if r["role"] == key), None) for side in roles]
            if not any(found):
                continue
            cells = []
            for side, r in zip(roles, found):
                typed = "" if not r or not r["typed"] else " (typed in)" if r["typed"] == r["n"] else f" ({_brief(r['typed'])} typed in)"
                none = "all labelled" if key == "unlabelled" else "none labelled"
                cells.append(f"{r['text']}, {_brief(r['n'])}{typed}" if r else none if side else "-")
            rows.append(("  " + label, *cells, ""))
    counts = layer_counts(result, names)
    for part in result["parts"]:
        rows.append(None)
        name = part["a"] or part["b"]
        said = "added by the adapter" if part["status"] == "added" else part["status"]
        rows.append((name, part["a"] or "none", part["b"] or "none", said + (", different inputs" if part["inputs_differ"] else ", same parameter count" if part["status"] == "changed" and _same_size(part) else "")))
        def show(layers, indent):  # a changed block lists its own layers under it
            for row in layers:
                x, y, status = row["a"], row["b"], row["status"]
                cells = [indent + show_layer(v) for v in (x, y)]
                if status == "not recorded":
                    cells = [c if v else indent + "not recorded" for v, c in zip((x, y), cells)]
                said = "added by the adapter" if status == "added" else status
                note = "" if status in ("same", "not recorded") else said + (f": {row['note']}" if "note" in row else "")
                rows.append(("", *cells, note))
                show([r for r in row.get("layers", []) if r["status"] != "same"], indent + "  ")

        show(part["layers"], "  ")
    rows = [line for r in rows for line in ([None] if r is None else _folded(r, wide))]
    widths = [max(len(r[i]) for r in rows if r) for i in range(3)]
    table = "\n".join("" if r is None else "  ".join([*(c.ljust(w) for c, w in zip(r, widths)), r[3]]).rstrip() for r in rows)
    if counts:  # just above the first part
        head = table.split("\n\n")
        first = 1 + any(roles)
        table = "\n\n".join([*head[:first], counts, *head[first:]])
    said = [textwrap.fill(line, min(100, max(40, columns)), break_long_words=False, break_on_hyphens=False) for line in [*summary(a, b, names), *result["notes"]]]
    notes = len(result["notes"])
    # Above everything else: a model run with the wrong statistics fails, whatever the layers say.
    first = ["\n".join(found)] if (found := normalization.lines(result.get("normalization"), names)) else []
    return _printable("\n\n".join([*first, *said[: len(said) - notes], table, *said[len(said) - notes :]]))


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
            if Path(extra).suffix.lower() in (".yaml", ".yml") and importlib.util.find_spec("yaml") is None:
                raise ValueError("YAML files need the yaml package. Install it with: pip install pyyaml")
            own = policy["facts"].get("training_steps")
            tensors = getattr(policy, "tensors", None)
            read = policy_roles._count(tensors, {}) if tensors is not None else []
            try:
                policy = with_info(policy, extra)
            except ValueError as exc:
                if "no part or module named" not in str(exc):
                    raise
                raise ValueError(f"{exc} in {model}{_some_names(policy)}") from exc
            if replaced := _replaced(read, policy.get("roles", [])):
                print(f"Note: labels typed in {Path(extra).name} replace ones read from {model}, for: {_listed_words(replaced)}.",
                      file=sys.stderr)
            typed = policy["facts"].get("training_steps")
            if own and typed != own:
                print(f"Note: training steps for {model} come from {Path(extra).name}: {show_fact('training_steps', typed)}. "
                      f"The {'config' if own['from'] == 'config' else 'model file'} says {show_fact('training_steps', {**own, 'from': 'file'})}.", file=sys.stderr)
        out.append(policy)
    return out


def _some_names(policy: dict) -> str:
    """A few names that a label can use."""
    good = []
    for part in policy["parts"][:50]:
        try:
            policy_roles._count(policy.tensors, {part["id"]: "unlabelled"})
        except ValueError:
            continue
        good.append(part["id"])
        if len(good) == 6:
            break
    return f". Names it has include: {', '.join(good)}" if good else ""


def _replaced(read: list[dict], now: list[dict]) -> list[str]:
    """Jobs read from the file that now have less, because a person's label says otherwise."""
    def total(roles, job):
        return sum(r["parameters"] for r in roles if r["role"] == job)

    return [JOBS[j].lower() for j in JOBS if j != "unlabelled" and total(read, j) > total(now, j)]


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
    try:
        return _run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        print(_printable(f"policydiff policies: {exc}"), file=sys.stderr)  # without the usage text, which hides the reason
        return 2


def _run(args) -> int:
    if args.add_to and args.json:
        raise ValueError("--json prints a comparison and --add-to writes a recording. Use one at a time")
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
        for model, run_, policy in zip(args.models, episodes[0]["runs"], (a, b)):
            if policy is not None:
                print(f"  {model} -> run {run_.get('name', '?')!r}")
    elif args.json:
        print(json.dumps({"a": a, "b": b, **compare(a, b)}, indent=2))
    else:
        print(as_text(a, b, args.models, shutil.get_terminal_size((120, 24)).columns))
    return 0
