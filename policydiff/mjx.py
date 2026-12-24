"""Record MuJoCo MJX and MuJoCo Playground rollouts for PolicyDiff.

Rollouts run batched over seeds with jax.vmap and jax.lax.scan, then split
into one Run per seed. Each Run logs named joint positions, the policy action
and the reward at every control step, and carries the full qpos so the 3D
viewer can replay it with the environment's MjModel.

Both policies in a comparison reset from the same PRNG key per seed, so they
start from the same initial state and draw the same policy noise.
"""

from .geometry import attach_model
from .recorder import Run, episode, save_episodes


def _mjx():
    """Import MJX, which must match the installed MuJoCo release exactly."""
    try:
        from mujoco import mjx
    except AttributeError as exc:
        import importlib.metadata as md

        raise ValueError(
            f"mujoco-mjx {md.version('mujoco-mjx')} does not match mujoco "
            f"{md.version('mujoco')}. Install the same version of both"
        ) from exc
    return mjx


def joint_columns(model):
    """Name every qpos entry. Scalar joints use their exact joint name."""
    import mujoco as mj

    names = [""] * model.nq
    for j in range(model.njnt):
        name = model.joint(j).name or f"joint {j}"
        adr = int(model.jnt_qposadr[j])
        kind = int(model.jnt_type[j])
        if kind == int(mj.mjtJoint.mjJNT_FREE):
            parts = [f"{name} {a} (m)" for a in "xyz"] + [f"{name} q{a}" for a in "wxyz"]
        elif kind == int(mj.mjtJoint.mjJNT_BALL):
            parts = [f"{name} q{a}" for a in "wxyz"]
        else:
            parts = [name]
        names[adr : adr + len(parts)] = parts
    if len(set(names)) != len(names):
        raise ValueError("Joint names must be unique to label qpos columns")
    return names


def action_columns(model, size):
    names = [model.actuator(i).name for i in range(model.nu)] if model.nu == size else []
    if not all(names) or len(set(names)) != len(names):
        return [f"Action {i}" for i in range(size)]
    return [f"{name} action" for name in names]


def _observation_columns(obs):
    import numpy as np

    if isinstance(obs, dict):
        cols = []
        for key in sorted(obs):
            cols += [f"{key} {i}" for i in range(int(np.prod(np.shape(obs[key])[1:])))]
        return cols
    return [f"Observation {i}" for i in range(int(np.prod(np.shape(obs)[1:])))]


def _flat_obs(obs, t, b):
    import numpy as np

    if isinstance(obs, dict):
        return np.concatenate([np.ravel(obs[k][t, b]) for k in sorted(obs)])
    return np.ravel(obs[t, b])


def _act(policy, obs, key):
    out = policy(obs, key)
    return out[0] if isinstance(out, tuple) else out


def _unbatched(policy):
    import jax

    return jax.vmap(lambda o, k: _act(policy, o, k))


def rollout_playground(env, policy, seeds, *, steps=None):
    """Run ``policy(obs, key) -> action`` (or (action, extras)) from each seed.

    Returns stacked NumPy arrays with time first and seed second: qpos, obs,
    action, reward and done. The policy receives one unbatched observation.
    """
    import jax
    import jax.numpy as jp
    import numpy as np

    steps = steps or _episode_length(env)
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, dtype=jp.uint32))
    reset_keys, policy_keys = jax.vmap(lambda k: jax.random.split(k))(keys).swapaxes(0, 1)
    act = _unbatched(policy)

    def step(carry, _):
        state, key = carry
        key, sub = jax.vmap(jax.random.split, out_axes=1)(key)
        action = act(state.obs, sub)
        nxt = jax.vmap(env.step)(state, action)
        out = (state.data.qpos, state.obs, action, nxt.reward, nxt.done)
        return (nxt, key), out

    @jax.jit
    def run(reset_keys, policy_keys):
        state = jax.vmap(env.reset)(reset_keys)
        _, out = jax.lax.scan(step, (state, policy_keys), None, length=steps)
        return out

    qpos, obs, action, reward, done = jax.device_get(run(reset_keys, policy_keys))
    obs = {k: np.asarray(v) for k, v in obs.items()} if isinstance(obs, dict) else np.asarray(obs)
    return dict(
        qpos=np.asarray(qpos),
        obs=obs,
        action=np.asarray(action),
        reward=np.asarray(reward),
        done=np.asarray(done),
    )


def _episode_length(env):
    config = getattr(env, "_config", None)
    try:
        return int(config.episode_length)
    except (AttributeError, TypeError, ValueError):
        return 1000


def runs_from_rollout(model, rollout, name, *, source="MuJoCo Playground",
                      observations=False, attach=True):
    """Split a batched rollout into one Run per seed, ending after the first done."""
    import numpy as np

    qpos, action, reward, done = (rollout[k] for k in ("qpos", "action", "reward", "done"))
    if reward is None:
        reward = np.full(done.shape, None)
    states = joint_columns(model)
    actions = action_columns(model, action.shape[-1])
    extra = _observation_columns(rollout["obs"]) if observations else []
    runs = []
    for b in range(qpos.shape[1]):
        ended = np.flatnonzero(done[:, b] > 0)
        length = int(ended[0]) + 1 if ended.size else qpos.shape[0]
        run = Run(name, source)
        for t in range(length):
            state = dict(zip(states, map(float, qpos[t, b])))
            if extra:
                state.update(zip(extra, map(float, _flat_obs(rollout["obs"], t, b))))
            run.log(state, dict(zip(actions, map(float, action[t, b]))), reward[t, b])
        run.outcome = "Terminated" if ended.size else "Time limit"
        if attach:
            attach_model(run, model, qpos[:length, b])
        runs.append(run)
    return runs


def playground(env, policy, name, seeds=(0,), *, steps=None, observations=False,
               attach=True, source="MuJoCo Playground"):
    """Record a MuJoCo Playground (or any MjxEnv-like) policy, one Run per seed.

    ``env`` needs reset(key), step(state, action), mj_model and dt. Brax
    inference functions such as ``ppo_checkpoint.load_policy(path)`` work as
    ``policy`` directly. Use ``env.dt`` as the save interval.
    """
    data = rollout_playground(env, policy, list(seeds), steps=steps)
    return runs_from_rollout(env.mj_model, data, name, source=source,
                             observations=observations, attach=attach)


def compare_playground(env, policy_a, policy_b, path, seeds=(0,), *, steps=None,
                       names=("A", "B"), task="Playground", observations=False,
                       attach=True):
    """Run two policies from identical initial states and write a paired file."""
    seeds = list(seeds)
    a = playground(env, policy_a, names[0], seeds, steps=steps,
                   observations=observations, attach=attach)
    b = playground(env, policy_b, names[1], seeds, steps=steps,
                   observations=observations, attach=attach)
    episodes = [
        episode(x, y, dt=float(env.dt), seed=int(s), task=task,
                outcomes=(x.outcome, y.outcome))
        for s, x, y in zip(seeds, a, b)
    ]
    save_episodes(path, episodes)
    return episodes


def mjx_rollout(model, policy, name, seeds=(0,), *, steps, substeps=1,
                attach=True, source="MuJoCo MJX"):
    """Roll out a plain MJX model with ``policy(data, key) -> ctrl``.

    ``model`` is an mujoco.MjModel. Each seed starts from keyframe 0 when the
    model has one, else qpos0, and the policy sees the full mjx.Data. One
    control step advances ``substeps`` physics steps, so the save interval is
    ``model.opt.timestep * substeps``. Reward is recorded as 0.
    """
    import jax
    import jax.numpy as jp
    import mujoco as mj
    import numpy as np

    mjx = _mjx()
    host = mj.MjData(model)
    if model.nkey:
        mj.mj_resetDataKeyframe(model, host, 0)
    mj.mj_forward(model, host)
    m = mjx.put_model(model)
    d0 = mjx.put_data(model, host)
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(list(seeds), dtype=jp.uint32))

    def control(data, key):
        key, sub = jax.random.split(key)
        ctrl = jp.asarray(_act(policy, data, sub)).reshape(model.nu)
        data = data.replace(ctrl=ctrl)
        data = jax.lax.fori_loop(0, substeps, lambda _, x: mjx.step(m, x), data)
        return data, key, ctrl

    def step(carry, _):
        data, key = carry
        nxt, key, ctrl = jax.vmap(control)(data, key)
        return (nxt, key), (data.qpos, ctrl)

    @jax.jit
    def run(keys):
        data = jax.vmap(lambda _: d0)(keys)
        _, out = jax.lax.scan(step, (data, keys), None, length=steps)
        return out

    qpos, ctrl = (np.asarray(x) for x in jax.device_get(run(keys)))
    rollout = dict(
        qpos=qpos,
        obs=None,
        action=ctrl,
        reward=None,
        done=np.zeros(qpos.shape[:2]),
    )
    return runs_from_rollout(model, rollout, name, source=source, attach=attach)


def load_brax_policy(path, algo="ppo", deterministic=True):
    """Load a Brax/Playground checkpoint step folder as ``policy(obs, key)``.

    This runs Brax's own loader, which reads the Orbax parameters and the
    *_network_config.json written next to them.
    """
    import importlib
    from pathlib import Path

    try:
        module = importlib.import_module(f"brax.training.agents.{algo}.checkpoint")
        from brax.training import networks
    except ImportError as exc:
        raise ValueError(f"Install brax with {algo} support to load {path}") from exc
    path = Path(path).resolve()
    if not (path / f"{algo}_network_config.json").is_file():
        raise ValueError(f"{path} is not a Brax {algo} checkpoint step folder")
    # Brax saves unset kernel initializers as null but its loader looks null up
    # by name. Map null back to "use the default" while loading.
    original = networks.KERNEL_INITIALIZER
    networks.KERNEL_INITIALIZER = {**original, None: None}
    try:
        return module.load_policy(str(path), deterministic=deterministic)
    finally:
        networks.KERNEL_INITIALIZER = original
