"""Record one policy on LIBERO episodes, keeping the full simulator state at every step.

python record.py KEY --suite libero_10 --tasks 0 1 --episodes 1 [--max-steps N]
Every policy starts from the same fixed initial state. One .npz per episode; finished ones are skipped.
"""
import argparse
import json
import os
import sys
import tempfile
import time
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent

# env: LiberoEnvConfig options. cfg: policy config overrides. Based on each model's card and the LeRobot docs.
# Every model gets the suite's default limit of 520 steps, although LeRobot's X-VLA docs use 800.
POLICIES = {
    "smolvla": dict(name="SmolVLA", repo="lerobot/smolvla_libero"),
    "xvla": dict(name="X-VLA", repo="lerobot/xvla-libero", env=dict(control_mode="absolute")),
    "groot": dict(name="GR00T N1.7", repo="nvidia/gr00t17-lerobot-libero_10-640",
                  rename={"observation.images.image2": "observation.images.wrist_image"},
                  env=dict(observation_height=256, observation_width=256)),
    "cosmos3": dict(name="Cosmos3 Edge", repo="lerobot/Cosmos3-Edge-Policy-LIBERO", cfg=dict(dtype="bfloat16"),
                    env=dict(observation_height=256, observation_width=256)),
    "molmoact2": dict(name="MolmoAct2", repo="allenai/MolmoAct2-LIBERO-LeRobot",
                      rename={"observation.images.image2": "observation.images.wrist_image"}),
}


def update_molmoact2(source):
    """Link the checkpoint into a new folder, with config.json in the field names LeRobot 0.7.1 reads."""
    folder = Path(tempfile.mkdtemp(prefix="molmoact2-"))
    for file in Path(source).iterdir():
        if file.name != "config.json":
            (folder / file.name).symlink_to(file.resolve())
    config = json.loads((Path(source) / "config.json").read_text())
    for key in ("enable_lora_vlm", "enable_lora_action_expert", "train_action_expert_only"):
        config.pop(key, None)
    config.update(dtype=config.pop("model_dtype"), inference_action_mode="continuous",
                  gradient_checkpointing=False, train_mode_vlm="fft")  # the weights hold no LoRA layers
    (folder / "config.json").write_text(json.dumps(config))
    return str(folder)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=POLICIES)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--tasks", type=int, nargs="+", default=[0])
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", default=str(HERE / "rec"))
    a = p.parse_args()
    spec = POLICIES[a.key]
    out = Path(a.out); out.mkdir(exist_ok=True)
    todo = [(t, k) for k in range(a.episodes) for t in a.tasks
            if not (out / f"{a.suite}-{t}-{k}-{a.key}.npz").exists()]
    if not todo:
        return print("nothing to do")

    import torch, mujoco
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import EnvConfig
    from lerobot.envs.factory import make_env
    from lerobot.scripts.lerobot_eval import rollout
    from policydiff import vla

    if a.key == "cosmos3":  # its saved postprocessor names cuda, and vla._load only moves the preprocessor
        import lerobot.policies as lp
        make = lp.make_pre_post_processors
        lp.make_pre_post_processors = lambda **kw: make(
            **kw, postprocessor_overrides={"device_processor": {"device": "cpu"}})  # it needs float64, which MPS lacks

    original = PreTrainedConfig.from_pretrained.__func__

    def patched(cls, *args, **kw):
        cfg = original(cls, *args, **kw)
        for k, v in spec.get("cfg", {}).items():
            setattr(cfg, k, getattr(torch, v) if k == "dtype" else v)
        for f in (cfg.input_features or {}).values():  # GR00T's config lists images as H, W, C
            if len(f.shape) == 3 and f.shape[-1] == 3:
                f.shape = (3, *f.shape[:2])
        return cfg
    PreTrainedConfig.from_pretrained = classmethod(patched)

    env_cfg = EnvConfig.get_choice_class("libero")(task=a.suite, task_ids=sorted({t for t, _ in todo}), **spec.get("env", {}))
    envs = make_env(env_cfg, n_envs=1)
    if a.key == "groot":
        # The checkpoint names a base model path on NVIDIA's training machine. Any N1.7 checkpoint gives the same
        # architecture, and the fine-tuned weights then replace every tensor.
        spec["cfg"] = dict(base_model_path=snapshot_download(
            "nvidia/GR00T-N1.7-LIBERO", allow_patterns=["libero_10/*.json", "libero_10/*.safetensors"]) + "/libero_10")
        # nvidia/Cosmos-Reason2-2B is gated. It is a Qwen3-VL-2B fine-tune, so use the open Qwen tokenizer and
        # image processor. The weights still come from the GR00T checkpoint.
        from lerobot.policies.groot import processor_groot as pg
        build = pg._build_n1_7_processor
        pg._build_n1_7_processor = lambda name=None, **kw: build("Qwen/Qwen3-VL-2B-Instruct", **kw)
    path = snapshot_download(spec["repo"])
    if a.key == "molmoact2":
        path = update_molmoact2(path)
    t0 = time.time()
    policy, env_pre, env_post, pre, post = vla._load(path, env_cfg, envs, vla._device("auto"), spec.get("rename"))
    print(f"{spec['name']} loaded in {time.time()-t0:.0f}s, mujoco {mujoco.__version__}, "
          f"on {policy.config.device}", flush=True)
    resets = dict.fromkeys((t for t, _ in todo), 0)
    for t, k in todo:
        env = envs[a.suite][t]
        while resets[t] < k:  # LIBERO places fixtures by how often it was reset, so count skipped episodes too
            env.reset(seed=[k])
            resets[t] += 1
        resets[t] += 1
        if not vla._pin(env, k):
            sys.exit("Cannot set the initial state with this LeRobot version")
        qpos, eef, actions, tick = [], [], [], []

        def capture(e):
            inner = e._envs[0].unwrapped
            sim = inner._env.env.sim
            qpos.append(np.array(sim.data.qpos, dtype=np.float64))
            raw = inner._env.env._get_observations()
            eef.append(np.concatenate([raw["robot0_eef_pos"], raw["robot0_eef_quat"], raw["robot0_gripper_qpos"]]))
            tick.append(time.time())
            if len(tick) % 40 == 0:
                print(f"  step {len(tick)}  {(tick[-1]-tick[0])/(len(tick)-1):.2f}s/step", flush=True)

        torch.manual_seed(k)
        np.random.seed(k)
        with torch.no_grad():
            res = rollout(env, policy, env_pre, vla._Tap(env_post, "action", actions), pre, post,
                          seeds=[k], render_callback=capture, max_episode_steps=a.max_steps)
        success = np.array(res["success"][0].tolist())
        inner = env._envs[0].unwrapped
        partial = out / f"partial-{a.key}.npz"  # an interrupted save must not look finished
        model_file = out / f"{a.suite}-{t}.mjb"
        if not model_file.exists():
            m = inner._env.env.sim.model._model
            mujoco.mj_saveModel(m, str(partial.with_suffix(".mjb")), None)
            os.replace(partial.with_suffix(".mjb"), model_file)
        np.savez_compressed(partial, qpos=np.array(qpos), eef=np.array(eef),
                            actions=np.array(actions), reward=np.array(res["reward"][0].tolist()), success=success,
                            wall=tick[-1] - tick[0], name=spec["name"], repo=spec["repo"], task=inner.task_description,
                            max_steps=a.max_steps or inner._max_episode_steps, mujoco=mujoco.__version__)
        os.replace(partial, out / f"{a.suite}-{t}-{k}-{a.key}.npz")
        done = int(np.argmax(success)) + 1 if success.any() else None
        print(f"RESULT {spec['name']} · {a.suite} {t} ep {k} · {'success at ' + str(done) if done else 'no success'} "
              f"· {len(actions)} steps · {(tick[-1]-tick[0])/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
