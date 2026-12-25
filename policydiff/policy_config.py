"""Facts that the config files beside a model state.

The files are untrusted. Only known fields are read, each is checked, and a bad file gives no facts.
Paths, user names, run ids and dataset names are never kept: recordings get shared, and nothing says
whether a dataset is private.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

MAX_CONFIG = 5_000_000  # bytes; OpenVLA's config, one of the largest, is well under this
# The usual names for the one model a folder's config.json describes. Other files may be something else.
MAIN_FILE = re.compile(r"(model|pytorch_model|adapter_model|diffusion_pytorch_model)(\.fp16)?(-\d{5}-of-\d{5})?\.(safetensors|bin|pt|onnx)")

# The camera names that base models are published with. A fine-tune can keep them in its config next to the
# cameras it really used, and then nothing in the files says which ones those are.
BASE_CAMERAS = ({"camera1", "camera2", "camera3"}, {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"})


def read(path: Path) -> dict[str, dict[str, Any]]:
    """Facts about the model at ``path``, from its own folder."""
    try:
        if path.is_file() and path.suffix.lower() == ".zip":
            return _sb3(path)
        folder = path if path.is_dir() else path.parent
        if path.is_file() and re.fullmatch(r"model_\d+\.pt", path.name):
            return _rsl_rl(folder)
        if not path.is_dir() and not MAIN_FILE.fullmatch(path.name):
            return {}
        config = _load(folder / "config.json")
        lerobot = any(isinstance(config.get(k), dict) for k in ("input_features", "input_shapes"))
        return _lerobot(config, folder) if lerobot else _hub(config)
    except Exception:  # a config must never stop the model from being read
        print("Note: a config file beside the model couldn't be read, so its details are left out.", file=sys.stderr)
        return {}


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        if path.stat().st_size > MAX_CONFIG:
            raise ValueError
        got = json.loads(path.read_bytes())
        if not isinstance(got, dict):
            raise ValueError
        return got
    except (OSError, ValueError, RecursionError):
        print(f"Note: {path.parent.name}/{path.name} is damaged or too large, so its details are left out.", file=sys.stderr)
        return {}


def _fact(value: Any, unit: str = "", source: str = "config") -> dict[str, Any]:
    return {"value": value, **({"unit": unit} if unit else {}), "from": source}


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 < value <= 10**12 else None


def _name(value: Any) -> str | None:
    """A short name such as a policy type or camera, never a path or an access token."""
    ok = isinstance(value, str) and re.fullmatch(r"[\w.-]+( [\w.-]+)*", value[:61], re.ASCII) and len(value) <= 60
    ok = ok and not re.search(r"(hf_|sk-|gh[a-z]_|github_pat_)[\w-]{16}", value)
    return value if ok else None


def _shape(spec: Any) -> list[int] | None:
    """A feature's shape, written as {"shape": [...]} now and as a plain list before."""
    shape = spec.get("shape") if isinstance(spec, dict) else spec
    good = isinstance(shape, list) and 0 < len(shape) <= 4 and all(_count(n) for n in shape)
    return shape if good else None


def _put(facts: dict, key: str, value: Any, unit: str = "", source: str = "config") -> None:
    if value is not None:
        facts[key] = _fact(value, unit, source)


def _lerobot(config: dict, folder: Path) -> dict[str, dict[str, Any]]:
    facts: dict[str, dict[str, Any]] = {}
    new = isinstance(config.get("input_features"), dict)
    inputs = config.get("input_features" if new else "input_shapes")
    outputs = config.get("output_features" if new else "output_shapes")
    outputs = outputs if isinstance(outputs, dict) else {}
    _put(facts, "policy_type", _name(config.get("type")))
    cameras, names, known = [], set(), True
    for key, spec in inputs.items():
        visual = spec.get("type") == "VISUAL" if isinstance(spec, dict) else key.startswith("observation.image")
        name = re.sub(r"^observation\.(images?\.)?", "", key)
        if not visual or name.startswith("empty_camera"):  # a blank slot that LeRobot pads with, not a camera
            continue
        shape = _shape(spec)
        known = known and bool(shape and _name(name))
        if known:
            cameras.append(f"{name} ({' x '.join(map(str, shape))})")
            names.add(name)
    known = known and not any(base < names for base in BASE_CAMERAS)
    if cameras and known and len(cameras) <= 32:  # all of them or none, so the number of cameras is never wrong
        facts["cameras"] = _fact(", ".join(sorted(cameras)))
    acts = "classifier" not in str(facts.get("policy_type", {}).get("value"))  # one that scores success gives no action
    # With discrete actions as well, such as a gripper that opens or closes, this is only part of the action.
    whole = acts and not config.get("num_discrete_actions")
    for key, spec, widest in (("state_size", inputs.get("observation.state"), "max_state_dim"),
                              ("action_size", outputs.get("action") if whole else None, "max_action_dim")):
        shape = _shape(spec)
        # A base model such as pi0 gives its padded width here, which is no robot's size.
        _put(facts, key, shape[0] if shape and len(shape) == 1 and shape[0] != config.get(widest) else None)
    _put(facts, "action_chunk", _count(config.get("chunk_size")) or _count(config.get("horizon")), "actions")
    _put(facts, "action_steps", _count(config.get("n_action_steps")), "actions")
    _put(facts, "observation_steps", _count(config.get("n_obs_steps")))

    train = _load(folder / "train_config.json")
    # "steps" is the total that was asked for, which a checkpoint may not have reached.
    _put(facts, "planned_training_steps", _count(train.get("steps")), "steps")
    _put(facts, "batch_size", _count(train.get("batch_size")))
    # LeRobot saves checkpoints/<step>/pretrained_model beside training_state, which has the step reached.
    if folder.resolve().name == "pretrained_model":
        reached = _load(folder.resolve().parent / "training_state" / "training_step.json")
        _put(facts, "training_steps", _count(reached.get("step")), "steps")
    return facts


def _hub(config: dict) -> dict[str, dict[str, Any]]:
    """A Hugging Face config. ``model_type`` names the model; other fields are read only for known robot policies."""
    facts: dict[str, dict[str, Any]] = {}
    kind = _name(config.get("model_type"))
    _put(facts, "policy_type", kind)
    if not kind:
        return facts
    # max_action_dim, and GR00T's horizon since N1.6, are padded widths rather than what a robot uses.
    chunk = {"gr00t_n1_5": "action_horizon", "octo": "action_horizon", "dexbotic": "chunk_size"}
    key = next((v for k, v in chunk.items() if kind.lower().startswith(k)), None)
    _put(facts, "action_chunk", _count(config.get(key)) if key else None, "actions")
    stats = config.get("norm_stats")
    if kind == "openvla" and isinstance(stats, dict):  # one entry per dataset it was trained on
        sizes = set()
        for entry in stats.values():
            action = entry.get("action") if isinstance(entry, dict) else None
            mean = action.get("mean") if isinstance(action, dict) else None
            sizes.add(len(mean) if isinstance(mean, list) else 0)
        _put(facts, "action_size", _count(sizes.pop()) if len(sizes) == 1 else None)
    return facts


def _sb3(path: Path) -> dict[str, dict[str, Any]]:
    """Stable-Baselines3 saves its settings as JSON inside the model's own zip. Nothing is unpickled."""
    with zipfile.ZipFile(path) as archive:
        if not {"data", "policy.pth"} <= set(archive.namelist()) or archive.getinfo("data").file_size > MAX_CONFIG:
            return {}
        with archive.open("data") as fh:
            data = json.loads(fh.read(MAX_CONFIG))
    facts: dict[str, dict[str, Any]] = {}
    for key, space in (("state_size", "observation_space"), ("action_size", "action_space")):
        saved = data.get(space)
        shape = saved.get("_shape") if isinstance(saved, dict) else None
        # A choice between a few actions has an empty shape, so it has no action size.
        _put(facts, key, _shape(shape)[0] if _shape(shape) and len(shape) == 1 else None, source="file")
    _put(facts, "training_steps", _count(data.get("num_timesteps")), "environment steps", "file")
    _put(facts, "batch_size", _count(data.get("batch_size")), source="file")
    return facts


def _rsl_rl(folder: Path) -> dict[str, dict[str, Any]]:
    """rsl_rl and Isaac Lab keep a run's settings in params/agent.yaml beside its model_<iteration>.pt files."""
    path = folder / "params" / "agent.yaml"
    if not path.is_file() or path.stat().st_size > 100_000 or importlib.util.find_spec("yaml") is None:
        return {}
    import yaml

    text = path.read_text("utf-8")
    if any(isinstance(token, yaml.AliasToken) for token in yaml.scan(text, yaml.SafeLoader)):
        return {}  # aliases can make a tiny file expand without end
    config = yaml.safe_load(text)
    algorithm = config.get("algorithm") if isinstance(config, dict) else None
    if not isinstance(algorithm, dict):
        return {}
    facts: dict[str, dict[str, Any]] = {}
    _put(facts, "policy_type", _name(algorithm.get("class_name")))
    _put(facts, "planned_training_steps", _count(config.get("max_iterations")), "iterations")
    return facts
