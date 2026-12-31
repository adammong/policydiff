"""Deterministic CPU inference for exported ONNX policies using ONNX Runtime."""

import importlib
from pathlib import Path

from .artifacts import load_onnx, onnx_interface
from .recorder import Run

_ONNX_DTYPE_TO_NUMPY = {
    "FLOAT": "float32",
    "DOUBLE": "float64",
    "FLOAT16": "float16",
    "INT8": "int8",
    "INT16": "int16",
    "INT32": "int32",
    "INT64": "int64",
    "UINT8": "uint8",
    "UINT16": "uint16",
    "UINT32": "uint32",
    "UINT64": "uint64",
    "BOOL": "bool",
}


def _require_onnxruntime():
    missing = []
    loaded = {}
    for name in ("numpy", "onnx", "onnxruntime"):
        try:
            loaded[name] = importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        names = ", ".join(missing)
        raise ImportError(
            f"Running ONNX policies requires {names}. "
            "Install the onnx extra with: pip install 'policydiff[onnx]'"
        )
    return loaded["numpy"], loaded["onnxruntime"]


def _select_io(specs_map, selected, kind):
    specs = list(specs_map.values())
    if not specs:
        raise ValueError(f"ONNX model has no {kind} tensors")
    if selected is None:
        if len(specs) > 1:
            # Initializer-backed outputs re-export stored weights; ignore them
            # when exactly one output is actually computed by the graph.
            computed = [s for s in specs if not s.get("initializer")]
            if len(computed) == 1:
                return computed[0]
        if len(specs) != 1:
            names = ", ".join(s["name"] for s in specs)
            param = "input_name" if kind == "input" else "output_name"
            raise ValueError(
                f"ONNX model has {len(specs)} {kind}s ({names}); "
                f"pass {param} explicitly"
            )
        return specs[0]
    for spec in specs:
        if spec["name"] == selected:
            return spec
    names = ", ".join(s["name"] for s in specs)
    raise ValueError(f"Unknown ONNX {kind} {selected!r}; available {kind}s: {names}")


def _numpy_dtype(np, onnx_dtype, tensor_name, *, allow_undefined=False):
    if onnx_dtype == "UNDEFINED" and allow_undefined:
        return None
    name = _ONNX_DTYPE_TO_NUMPY.get(onnx_dtype)
    if name is None:
        raise ValueError(
            f"Unsupported ONNX tensor dtype {onnx_dtype!r} for {tensor_name!r}"
        )
    return np.dtype(name)


def _static_dim(dim):
    return isinstance(dim, int) and dim > 0


def _unknown_rank_inputs(path):
    """Names of graph inputs whose type carries no shape at all (unknown rank).

    :func:`policydiff.artifacts.onnx_interface` reports both an unknown rank and
    a true rank-0 scalar as ``[]``; only the presence of the ``shape`` field on
    the tensor type tells them apart.
    """
    model = load_onnx(path, tensors=False)
    return {
        v.name for v in model.graph.input if not v.type.tensor_type.HasField("shape")
    }


def _validate_dims(arr, expected_shape, name, original_shape):
    if expected_shape is None:
        return
    if arr.ndim != len(expected_shape):
        raise ValueError(
            f"Expected input {name!r} with shape {expected_shape}, got {original_shape}"
        )
    for axis, (expected, actual) in enumerate(zip(expected_shape, arr.shape)):
        if _static_dim(expected) and actual != expected:
            raise ValueError(
                f"Expected input {name!r} axis {axis} to have size "
                f"{expected} (shape {expected_shape}), got {original_shape}"
            )


class OnnxRunner:
    """Deterministic single-threaded CPU runner for an exported ONNX policy.

    Inspects input and output names, dtypes, and shapes through
    :func:`policydiff.artifacts.onnx_interface`, casts observations to the
    model's expected NumPy dtype, and handles 1D ``(obs_dim,)`` <-> batched 2D
    ``(1, obs_dim)`` conversion automatically so instances can be passed
    directly to :func:`policydiff.record_gym`. Inputs declared without any
    shape information (unknown rank) accept observations of any shape, while
    rank-0 scalar inputs accept ``()`` or size-1 ``(1,)`` observations.

    ``state`` runs a policy with memory, such as an LSTM. It maps each memory
    input to the output that feeds it on the next step, for example
    ``{"h_in": "h_out", "c_in": "c_out"}``. Memory starts at zero, and
    :meth:`reset` clears it, so call that before each episode.
    """

    def __init__(
        self, path, *, input_name=None, output_name=None, extra_inputs=None, state=None
    ):
        np, ort = _require_onnxruntime()
        self.path = Path(path)
        self.interface = onnx_interface(self.path)
        self._state_map = dict(state or {})
        self.input_spec = _select_io(
            self._without_state("inputs", self._state_map), input_name, "input"
        )
        self.output_spec = _select_io(
            self._without_state("outputs", self._state_map.values()),
            output_name,
            "output",
        )
        self.input_name = self.input_spec["name"]
        self.output_name = self.output_spec["name"]
        unknown_rank = _unknown_rank_inputs(self.path)
        # ``None`` means unknown rank (any shape accepted); ``[]`` is a true scalar.
        self.input_shape = (
            None
            if self.input_name in unknown_rank
            else list(self.input_spec["shape"])
        )
        self.output_shape = list(self.output_spec["shape"])
        self.input_dtype = _numpy_dtype(np, self.input_spec["dtype"], self.input_name)
        self.output_dtype = _numpy_dtype(
            np, self.output_spec["dtype"], self.output_name, allow_undefined=True
        )

        input_specs = {s["name"]: s for s in self.interface["inputs"].values()}
        self._extra_feed = {}
        self._expand_batch = set()
        self._state_zeros = {}
        for name in self._state_map:
            if name in (extra_inputs or {}):
                raise ValueError(f"{name!r} is in both state and extra_inputs")
            if name in unknown_rank:
                raise ValueError(f"State input {name!r} has no shape in the model")
            shape = input_specs[name]["shape"]
            # Free layer or batch axes are 1 here. The last axis is the memory
            # size, which cannot be guessed.
            if shape and not _static_dim(shape[-1]):
                raise ValueError(
                    f"State input {name!r} has no fixed size in the model: {list(shape)}"
                )
            self._state_zeros[name] = np.zeros(
                [dim if _static_dim(dim) else 1 for dim in shape],
                dtype=_numpy_dtype(np, input_specs[name]["dtype"], name),
            )
        self._state = dict(self._state_zeros)
        primary_batch_dim = (
            self.input_shape[0]
            if self.input_shape is not None and len(self.input_shape) >= 2
            else None
        )
        for name, value in (extra_inputs or {}).items():
            if name == self.input_name:
                raise ValueError(
                    f"extra_inputs must not override primary input {self.input_name!r}"
                )
            if name not in input_specs:
                names = ", ".join(input_specs)
                raise ValueError(
                    f"Unknown ONNX input {name!r} in extra_inputs; available inputs: {names}"
                )
            spec = input_specs[name]
            shape = None if name in unknown_rank else list(spec["shape"])
            dtype = _numpy_dtype(np, spec["dtype"], name)
            arr = np.asarray(value, dtype=dtype)
            orig = arr.shape
            if shape is not None:
                if len(shape) == 2 and arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                elif not shape and arr.shape == (1,):
                    arr = arr.reshape(())
            _validate_dims(arr, shape, name, orig)
            self._extra_feed[name] = arr
            if (
                isinstance(primary_batch_dim, str)
                and primary_batch_dim
                and shape is not None
                and len(shape) >= 2
                and shape[0] == primary_batch_dim
            ):
                self._expand_batch.add(name)

        missing_inputs = [
            name
            for name in input_specs
            if name != self.input_name
            and name not in self._extra_feed
            and name not in self._state_map
        ]
        if missing_inputs:
            names = ", ".join(missing_inputs)
            raise ValueError(
                f"ONNX model requires additional input(s) ({names}); pass extra_inputs, "
                "or state if they are the policy's memory"
            )

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            self.session = ort.InferenceSession(
                str(self.path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ValueError(
                f"Cannot load ONNX Runtime session for {self.path}: {exc}"
            ) from exc
        self._np = np
        self._seed = None

    def _without_state(self, side, names):
        """The model's tensors on one side, leaving out the memory ones."""
        names = list(names)
        specs = self.interface[side]
        available = [spec["name"] for spec in specs.values()]
        for name in names:
            if name not in available:
                raise ValueError(
                    f"Unknown ONNX {side[:-1]} {name!r} in state; "
                    f"available {side}: {', '.join(available)}"
                )
        if len(set(names)) != len(names):
            raise ValueError("Each state output can feed only one input")
        return {key: spec for key, spec in specs.items() if spec["name"] not in names}

    def reset(self, seed=None):
        """Reset episode state, including a policy's memory, before a rollout."""
        self._seed = seed
        self._state = dict(self._state_zeros)

    def _run_array(self, arr):
        feed = {self.input_name: arr}
        batch = arr.shape[0] if arr.ndim >= 2 else 1
        if self._state_map and batch > 1:
            raise ValueError(
                "A policy with memory runs one observation at a time; got a batch of "
                f"{batch}. Use onnx_same_input for a recorded sequence"
            )
        for name, extra in self._extra_feed.items():
            if name in self._expand_batch and extra.shape[0] == 1 and batch > 1:
                feed[name] = self._np.repeat(extra, batch, axis=0)
            else:
                feed[name] = extra
        feed.update(self._state)
        out, *memory = self.session.run(
            [self.output_name, *self._state_map.values()], feed
        )
        for name, value in zip(self._state_map, memory):
            if value.shape != self._state_zeros[name].shape:
                raise ValueError(
                    f"State output {self._state_map[name]!r} has shape {value.shape}, "
                    f"but {name!r} needs {self._state_zeros[name].shape}"
                )
        self._state = dict(zip(self._state_map, memory))
        return self._np.asarray(out)

    def _run_rows(self, rows):
        if self._state_map and len(rows) > 1:
            raise ValueError("A policy with memory runs one observation at a time")
        outs = []
        for row in rows:
            out = self._run_array(self._np.asarray(row))
            if out.ndim >= 2 and out.shape[0] == 1:
                out = out[0]
            outs.append(out.reshape(1) if out.ndim == 0 else out)
        return self._np.stack(outs, axis=0)

    def predict(self, obs):
        """Run deterministic CPU inference for a single observation or a batch.

        A 1D observation ``(obs_dim,)`` returns the model's per-step action,
        compatible with :func:`policydiff.record_gym`: a 1D ``(action_dim,)``
        array (scalar outputs become ``(1,)``), including when the ONNX graph
        expects a leading batch dimension ``(1, obs_dim)``, or the full
        multi-row action when ``extra_inputs`` make the output span several
        rows. A 2D batched observation ``(batch, obs_dim)`` returns a batched
        action array ``(batch, action_dim)``. Rank-0 scalar inputs accept
        ``()`` or ``(1,)`` observations (as produced by Gymnasium
        ``Box(shape=(1,))`` spaces) and ``(batch, 1)`` batches.
        """
        np = self._np
        arr = np.asarray(obs, dtype=self.input_dtype)
        original_shape = arr.shape

        if self.input_shape is None:
            return self._postprocess(arr, self._run_array(arr))
        expected_rank = len(self.input_shape)

        if expected_rank == 0:
            if arr.shape == (1,):
                arr = arr.reshape(())
            elif arr.ndim == 2 and arr.shape[1] == 1:
                return self._run_rows(arr[:, 0])
            if arr.ndim != 0:
                raise ValueError(
                    f"Expected input {self.input_name!r} with shape [] (scalar, "
                    f"(1,), or (batch, 1)), got {original_shape}"
                )
            return self._postprocess(arr, self._run_array(arr))

        if expected_rank == 2 and arr.ndim == 1:
            batched = arr[np.newaxis, :]
            _validate_dims(batched, self.input_shape, self.input_name, original_shape)
            out = self._run_array(batched)
            if out.ndim >= 2 and out.shape[0] == 1:
                out = out[0]
            return out.reshape(1) if out.ndim == 0 else out

        if expected_rank == 1 and arr.ndim == 2:
            if _static_dim(self.input_shape[0]) and arr.shape[1] != self.input_shape[0]:
                raise ValueError(
                    f"Expected input {self.input_name!r} with shape {self.input_shape}, "
                    f"got {original_shape}"
                )
            return self._run_rows(arr)

        _validate_dims(arr, self.input_shape, self.input_name, original_shape)
        return self._postprocess(arr, self._run_array(arr))

    def _postprocess(self, arr, out):
        np = self._np
        if out.ndim == 0:
            return out.reshape(1)
        if arr.ndim == 1:
            if out.ndim >= 2 and out.shape[0] == 1:
                out = out[0]
            return out
        if (
            arr.ndim == 2
            and out.ndim == 1
            and (
                out.shape[0] == arr.shape[0]
                or not self.output_shape
                or (
                    len(self.output_shape) == 1
                    and not _static_dim(self.output_shape[0])
                )
            )
        ):
            return out[:, np.newaxis]
        return out

    def __call__(self, obs):
        return self.predict(obs)


def onnx_runner(
    path, *, input_name=None, output_name=None, extra_inputs=None, state=None
):
    """Create a deterministic CPU :class:`OnnxRunner` for an ONNX policy."""
    return OnnxRunner(
        path,
        input_name=input_name,
        output_name=output_name,
        extra_inputs=extra_inputs,
        state=state,
    )


def onnx_same_input(
    path,
    observations,
    *,
    input_name=None,
    output_name=None,
    extra_inputs=None,
    state=None,
    seed=None,
):
    """Evaluate an ONNX policy on a sequence of recorded observations.

    ``path`` may be a path to an ``.onnx`` file or an existing
    :class:`OnnxRunner`. ``observations`` may be a 2D array ``(steps, obs_dim)``,
    an iterable of 1D observation vectors, or a :class:`policydiff.Run`.
    Returns a NumPy array of shape ``(steps, action_dim)`` (or
    ``(steps, *action_shape)`` for multi-row actions) computed step by step for
    bit-exact parity with :meth:`OnnxRunner.predict`. A policy with memory
    (``state``) starts from zero and remembers the observations before each one.
    """
    np, _ = _require_onnxruntime()
    if isinstance(path, OnnxRunner):
        runner = path
        if input_name is not None and input_name != runner.input_name:
            raise ValueError(
                f"input_name {input_name!r} does not match runner input {runner.input_name!r}"
            )
        if output_name is not None and output_name != runner.output_name:
            raise ValueError(
                f"output_name {output_name!r} does not match runner output {runner.output_name!r}"
            )
        if extra_inputs is not None:
            raise ValueError("Pass extra_inputs when constructing OnnxRunner")
        if state is not None:
            raise ValueError("Pass state when constructing OnnxRunner")
    else:
        runner = OnnxRunner(
            path,
            input_name=input_name,
            output_name=output_name,
            extra_inputs=extra_inputs,
            state=state,
        )

    if isinstance(observations, Run):
        if not observations.schema or not observations.frames:
            raise ValueError("Run has no recorded observations")
        width = len(observations.schema[0])
        seq = [frame[1 : 1 + width] for frame in observations.frames]
    elif isinstance(observations, np.ndarray):
        if observations.ndim != 2:
            raise ValueError(
                f"Expected observations with shape (steps, obs_dim), got {observations.shape}"
            )
        seq = list(observations)
    else:
        seq = list(observations)

    if not seq:
        raise ValueError("Expected at least one observation")

    runner.reset(seed=seed)
    predictions = []
    for i, obs in enumerate(seq):
        vec = np.asarray(obs)
        if vec.ndim != 1:
            raise ValueError(
                f"Observation {i} must be 1D (obs_dim,), got shape {vec.shape}"
            )
        action = np.asarray(runner.predict(vec))
        if action.ndim == 0:
            action = action.reshape(1)
        predictions.append(action)
    return np.stack(predictions, axis=0)


__all__ = ["OnnxRunner", "onnx_runner", "onnx_same_input"]
