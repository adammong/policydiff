"""Run two LeRobot policies, VLAs included, on identical simulated episodes.

Both policies see the same task, seed and initial state, one after the other, so the
recordings pair step for step until one episode ends. Policies are loaded and driven
through LeRobot's own evaluation rollout, so preprocessing matches `lerobot-eval`.

Install `lerobot` with the extras for the policy and the simulator, for example
`pip install 'lerobot[smolvla,libero]'`. On macOS LIBERO also needs `pip install hf-libero`
because LeRobot only installs it on Linux, and offscreen rendering needs MUJOCO_GL=cgl.
"""

import io
import json
import os
import sys
from pathlib import Path

from .recorder import FORMAT_VERSION, Run

ACTION = "action"
STATE = "observation.state"
MIN_PYTHON = (3, 12)


def _missing_lerobot_message(exc=None):
    version = ".".join(str(part) for part in sys.version_info[:3])
    if tuple(sys.version_info[:2]) < MIN_PYTHON:
        return (
            f"policydiff vla requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ "
            f"for the vla extra (lerobot), but found Python {version}. "
            "Switch to Python 3.12+ and install it with: "
            "pip install 'policydiff[vla]' (or pip install '.[vla]' from a source checkout)."
        )
    detail = f" ({exc})" if exc and str(exc) else ""
    return (
        f"policydiff vla requires lerobot{detail}. "
        "Install the vla extra on Python 3.12+ with: "
        "pip install 'policydiff[vla]' (or pip install '.[vla]' from a source checkout)."
    )


class _Tap:
    """Wrap a processor pipeline and keep batch item 0 of one output key per call."""

    def __init__(self, inner, key, sink):
        self.inner, self.key, self.sink = inner, key, sink

    def __call__(self, data):
        out = self.inner(data)
        if self.key not in out:
            raise ValueError(f"The environment did not produce {self.key}")
        value = out[self.key][0]
        value = value.detach().float().cpu().numpy() if hasattr(value, "detach") else value
        self.sink.append([float(x) for x in value.reshape(-1)])
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _device(requested):
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _jpeg(image, size):
    from PIL import Image

    picture = Image.fromarray(image)
    picture.thumbnail((size, size))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


def _names(descriptor, feature, prefix, count):
    """Component names the simulator declares for a feature, else numbered."""
    specs = [] if descriptor is None else [descriptor.action_feature, *descriptor.features]
    names = next((list(f.names) for f in specs if f.name == feature), [])
    return names if len(names) == count else [f"{prefix} {i}" for i in range(count)]


def _auto_rename(descriptor, policy_cfg, env_pre):
    """Map simulator cameras to a checkpoint's camera names when every name differs.

    Cameras pair in sorted name order, which matches LeRobot's LIBERO checkpoints
    (image → camera1, image2 → camera2). Pass an explicit map when that order is wrong.
    """
    from lerobot.configs.types import FeatureType, PipelineFeatureType
    from lerobot.envs.utils import _observation_features

    observed = _observation_features(descriptor)
    observed = env_pre.transform_features(
        {PipelineFeatureType.OBSERVATION: observed, PipelineFeatureType.ACTION: {}}
    )[PipelineFeatureType.OBSERVATION]
    wanted = {k: v for k, v in (policy_cfg.input_features or {}).items()
              if v.type is FeatureType.VISUAL and "empty_camera" not in k}
    have = {k for k, v in observed.items() if v.type is FeatureType.VISUAL}
    if not wanted or set(wanted) & have or len(wanted) != len(have):
        return {}
    return dict(zip(sorted(have), sorted(wanted)))


def _load(path, env_cfg, envs, device, rename_map):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.factory import descriptor_features, make_env_pre_post_processors
    from lerobot.envs.utils import validate_checkpoint
    from lerobot.policies import make_policy, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = Path(path)
    cfg.device = device
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    first = next(env for tasks in envs.values() for env in tasks.values())
    descriptor = getattr(first, "descriptor", None)
    if descriptor is not None:
        env_cfg.features = descriptor_features(descriptor)
        if rename_map is None:
            rename_map = _auto_rename(descriptor, cfg, env_pre)
            if rename_map:
                print(f"{path}: renaming {rename_map}", flush=True)
        validate_checkpoint(descriptor, cfg, rename_map, env_preprocessor=env_pre,
                            env_postprocessor=env_post)
    rename_map = rename_map or {}
    policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=cfg.pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    return policy, env_pre, env_post, pre, post


def _pin(env, index):
    """Start every sub-env on initial state `index`; LIBERO otherwise advances it every reset.

    Returns False when the simulator has no numbered initial states.
    """
    try:
        env.get_attr("init_state_id")
    except AttributeError:
        pass
    else:
        env.set_attr("init_state_id", [index] * env.num_envs)
        return True
    # LeRobot 0.7.1's vector env exposes only a few attributes and builds its simulators on first use.
    try:
        env.call("_max_episode_steps")
    except AttributeError:
        pass
    inner = [getattr(e, "unwrapped", e) for e in getattr(env, "_envs", [])]
    if not inner or not all(hasattr(e, "init_state_id") for e in inner):
        return False
    for e in inner:
        e.init_state_id = index
    return True


def _start(run):
    """The state and camera frame recorded before the first action acts."""
    row, states = run.frames[0], len(run.schema[0])
    return row[1 : 1 + states], row[-1]


def _rollouts(path, name, env_cfg, envs, plan, *, device, rename_map, image_size, max_steps):
    import torch
    from lerobot.scripts.lerobot_eval import rollout

    policy, env_pre, env_post, pre, post = _load(path, env_cfg, envs, device, rename_map)
    runs = []
    for suite, task_id, index, seed in plan:
        env = envs[suite][task_id]
        if not _pin(env, index) and getattr(env_cfg, "init_states", False):
            raise ValueError(
                f"Cannot set the initial state of {suite} task {task_id} with this LeRobot version, "
                "so the two policies would start from different states"
            )
        states, actions, frames = [], [], []
        capture = (lambda e: frames.append(_jpeg(e.call("render")[0], image_size))
                   ) if image_size else None
        with torch.no_grad():
            result = rollout(env, policy, _Tap(env_pre, STATE, states),
                             _Tap(env_post, ACTION, actions), pre, post, seeds=[seed],
                             render_callback=capture, max_episode_steps=max_steps)
        rewards = result["reward"][0].tolist()
        success = result["success"][0].tolist()
        steps = len(actions)
        if steps < 2 or len(states) != steps:
            raise ValueError(f"{name} produced {steps} steps on {suite} task {task_id}")
        descriptor = getattr(env, "descriptor", None)
        state_names = _names(descriptor, STATE, "State", len(states[0]))
        action_names = _names(descriptor, ACTION, "Action", len(actions[0]))
        run = Run(name, "Simulation")
        for i in range(steps):
            run.log(dict(zip(state_names, states[i])), dict(zip(action_names, actions[i])),
                    rewards[i], frames[i] if frames else None)
        first = next((i for i, s in enumerate(success) if s), None)
        outcome = f"Success at step {first + 1}" if first is not None else f"No success in {steps} steps"
        task = env.call("task_description")[0] if hasattr(env, "call") else ""
        runs.append((run, outcome, first is not None, task))
        print(f"{name} · {suite} task {task_id} · episode {index} · {outcome}", flush=True)
    del policy
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return runs


def compare(policy_a, policy_b, output, *, env="libero", task="libero_spatial", task_ids=(0,),
            episodes=1, seed=0, device="auto", rename_map=None, image_size=224,
            max_steps=None, names=None):
    """Record both policies on every (task, episode) and write one PolicyDiff file."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if os.uname().sysname == "Darwin":
        os.environ.setdefault("MUJOCO_GL", "cgl")
    try:
        from lerobot.envs.configs import EnvConfig
        from lerobot.envs.factory import make_env
        from lerobot.envs.utils import close_envs
    except ImportError as exc:
        raise ImportError(_missing_lerobot_message(exc)) from exc
    if episodes < 1 or image_size < 0:
        raise ValueError("Use at least one episode and a nonnegative image size")
    options = {"task": task}
    if task_ids:
        options["task_ids"] = list(task_ids)
    device = _device(device)
    names = names or (policy_a.rstrip("/").split("/")[-1], policy_b.rstrip("/").split("/")[-1])
    if names[0] == names[1]:
        names = (names[0] + " (A)", names[1] + " (B)")
    sides = []
    for path, name in zip((policy_a, policy_b), names):
        # Each policy gets new simulators: LIBERO places fixtures such as stoves and cabinets by
        # how often it has been reset, so reusing them would move the furniture for policy B.
        env_cfg = EnvConfig.get_choice_class(env)(**options)
        envs = make_env(env_cfg, n_envs=1)
        try:
            plan = [(suite, t, k, seed + k) for suite, tasks in envs.items() for t in tasks
                    for k in range(episodes)]
            sides.append(_rollouts(path, name, env_cfg, envs, plan, device=device,
                                   rename_map=rename_map, image_size=image_size, max_steps=max_steps))
        finally:
            close_envs(envs)
    data = []
    for (suite, task_id, index, ep_seed), (a, out_a, _, text), (b, out_b, _, _) in zip(plan, *sides):
        run_a, run_b = a.data(out_a), b.data(out_b)
        if _start(a) != _start(b):
            print(f"warning: {suite} task {task_id} episode {index} looks different at the start of "
                  "the two runs, so they may not be comparable", file=sys.stderr)
        data.append(dict(format=FORMAT_VERSION, task=f"{suite} {task_id}: {text}".strip().rstrip(":"), signals=a.schema,
                         seed=ep_seed, dt=1 / env_cfg.fps, runs=[run_a, run_b]))
    Path(output).write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    return [
        dict(task=f"{suite} {task_id}", seed=s, a=ok_a, b=ok_b)
        for (suite, task_id, _, s), (_, _, ok_a, _), (_, _, ok_b, _) in zip(plan, *sides)
    ]
