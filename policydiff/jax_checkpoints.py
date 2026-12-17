"""Read JAX parameter trees (Flax msgpack, Orbax) as flat NumPy tensor dictionaries.

Tensor names join PyTree keys with "/", so a Flax kernel reads
``params/Dense_0/kernel``. Brax PPO and SAC checkpoints store a tuple of
(normalizer, policy, value or Q) parameters. When the step folder holds a Brax
network config, those positions are named instead of numbered.
"""

from pathlib import Path

ORBAX_MARKERS = ("_CHECKPOINT_METADATA", "_METADATA", "manifest.ocdbt", "checkpoint")
BRAX_PARTS = {
    "ppo_network_config.json": ("normalizer", "policy", "value"),
    "sac_network_config.json": ("normalizer", "policy", "q"),
    "bc_network_config.json": ("normalizer", "policy"),
}
PICKLE_SUFFIXES = {".pkl", ".pickle"}


def is_orbax(path):
    path = Path(path)
    return path.is_dir() and any((path / m).is_file() for m in ORBAX_MARKERS[:3])


def is_pickle(path):
    """Brax save_params and many JAX scripts write raw pickles. Never load them."""
    path = Path(path)
    if path.suffix.lower() in PICKLE_SUFFIXES:
        return True
    if path.suffix or not path.is_file():
        return False
    with open(path, "rb") as handle:
        head = handle.read(2)
    return len(head) == 2 and head[0] == 0x80 and 2 <= head[1] <= 5


def refuse_pickle(path):
    raise ValueError(
        f"{Path(path).name} is a Python pickle, which can run arbitrary code when "
        "loaded. Re-save the parameters with flax.serialization.to_bytes "
        "(.msgpack) or Orbax, then compare those"
    )


def flatten(tree, prefix=""):
    """Flatten nested dicts, lists and tuples of arrays into {name: ndarray}."""
    import numpy as np

    out = {}
    if isinstance(tree, dict):
        items = tree.items()
    elif isinstance(tree, (list, tuple)):
        items = enumerate(tree)
    else:
        items = None
    if items is not None:
        for key, value in items:
            for name, array in flatten(value, f"{prefix}{key}/").items():
                if name in out:
                    raise ValueError(
                        f"Duplicate tensor name {name!r} after flattening; "
                        "a key containing '/' can collide with a nested key"
                    )
                out[name] = array
        return out
    if tree is None or isinstance(tree, (str, bytes, bool, int, float, complex)):
        return out  # Hyperparameters and Python scalars are not tensors.
    value = np.asarray(tree)
    if value.dtype.kind == "V" or value.dtype.name in ("bfloat16", "float8_e4m3fn"):
        value = value.astype(np.float32)
    out[prefix.rstrip("/")] = value
    return out


def msgpack_tensors(path):
    """Decode a Flax msgpack file (flax.serialization.to_bytes) without Flax."""
    try:
        import msgpack
        import numpy as np
    except ImportError as exc:
        raise ValueError("Install the jax extra for Flax msgpack checkpoints") from exc

    def dtype(name):
        name = name.decode() if isinstance(name, bytes) else name
        try:
            return np.dtype(name)
        except TypeError:
            pass
        try:
            import ml_dtypes
        except ImportError as exc:
            raise ValueError(f"Install ml_dtypes to read {name} tensors") from exc
        try:
            return np.dtype(getattr(ml_dtypes, name))
        except (AttributeError, TypeError) as exc:
            raise ValueError(f"Unknown tensor dtype {name!r}") from exc

    def ndarray(data):
        shape, name, buffer = msgpack.unpackb(data, raw=True)
        return np.frombuffer(buffer, dtype=dtype(name)).reshape(shape, order="C")

    def ext(code, data):
        if code == 1:
            return ndarray(data)
        if code == 2:
            real, imag = msgpack.unpackb(data)
            return complex(real, imag)
        if code == 3:
            return ndarray(data)[()]
        raise ValueError(f"Unknown msgpack extension {code}")

    try:
        tree = msgpack.unpackb(
            Path(path).read_bytes(), ext_hook=ext, raw=False, strict_map_key=False
        )
    except (ValueError, msgpack.ExtraData, msgpack.FormatError, msgpack.StackError) as exc:
        raise ValueError(f"Cannot read Flax msgpack checkpoint {path}: {exc}") from exc
    return flatten(_unchunk(tree))


def _unchunk(tree):
    import numpy as np

    if isinstance(tree, dict):
        if tree.get("__msgpack_chunked_array__"):
            shape = tuple(tree["shape"][str(i)] for i in range(len(tree["shape"])))
            chunks = [tree["chunks"][str(i)] for i in range(len(tree["chunks"]))]
            return np.concatenate(chunks).reshape(shape)
        return {k: _unchunk(v) for k, v in tree.items()}
    return tree


def orbax_tensors(path):
    """Restore an Orbax PyTree checkpoint folder on the CPU."""
    path = Path(path).resolve()
    if not is_orbax(path):
        steps = [p for p in sorted(path.iterdir()) if is_orbax(p)] if path.is_dir() else []
        if len(steps) == 1:
            path = steps[0].resolve()
        elif steps:
            raise ValueError(
                f"{path} holds several checkpoint steps "
                f"({', '.join(p.name for p in steps[-3:])}). Pass one step folder"
            )
        else:
            raise ValueError(f"{path} is not an Orbax checkpoint folder")
    try:
        import orbax.checkpoint as ocp
    except ImportError as exc:
        raise ValueError("Install the jax extra for Orbax checkpoints") from exc
    try:
        import jax
        import numpy as np

        checkpointer = ocp.PyTreeCheckpointer()
        metadata = checkpointer.metadata(str(path)).item_metadata
        # Restore as host NumPy arrays so no device sharding is needed.
        args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), metadata)
        tree = checkpointer.restore(str(path), ocp.args.PyTreeRestore(restore_args=args))
    except Exception as exc:  # Orbax raises many backend-specific errors
        raise ValueError(f"Cannot restore Orbax checkpoint {path}: {exc}") from exc
    for config, names in BRAX_PARTS.items():
        if (path / config).is_file() and isinstance(tree, (list, tuple, dict)):
            items = tree if isinstance(tree, (list, tuple)) else [
                tree[str(i)] for i in range(len(tree)) if str(i) in tree
            ]
            if len(items) == len(names):
                tree = dict(zip(names, items))
            break
    return flatten(tree)
