[PolicyDiff](../README.md) / [Guides](../README.md#guides)

# Simulators, datasets and hardware

Run the installation commands from the repository root. For custom policies, see the [policy runner interface](recording.md#common-policy-runner-interface).

## Compare VLAs and other LeRobot policies in simulation

Requires **Python 3.12+**: the `vla` extra installs `lerobot` only on Python 3.12 or later (on Python 3.10 and 3.11, `pip install '.[vla]'` skips `lerobot` and `policydiff vla` exits with an error).

```bash
python -m pip install '.[vla]'          # Python 3.12+
python -m pip install hf-libero          # macOS only; LeRobot installs it on Linux
policydiff vla lerobot/smolvla_libero lerobot/pi05_libero_finetuned_v044 pair.json \
    --task libero_spatial --task-ids 0 1 2 --episodes 2
policydiff serve pair.json
```

`policydiff vla` loads two policies from the Hugging Face Hub or local checkpoint folders and runs each on the same simulated episodes. Both see the same task, language instruction, seed and LIBERO initial state, so the two recordings pair step by step. Policies run through LeRobot's own evaluation rollout and processors, so results should match `lerobot-eval` for the same seed. Each step records the end-effector state, the executed action, the reward and a downscaled agent-view frame. The viewer then plays both camera feeds side by side with the state and action traces. Every other command works on the output, for example `policydiff diff pair.json --actions` or `policydiff check pair.json`. In LIBERO the return is 1 for a success and 0 otherwise, so a return delta of -1 marks an episode B failed and A solved.

- **Env and tasks**. `--env` takes any LeRobot env type, for example `libero` or `metaworld`. `--task` names its suite or task and `--task-ids` picks tasks within a suite. Episode k of every task uses seed `--seed + k` and LIBERO initial state k.
- **Cameras**. Checkpoints name their cameras differently from the simulator. When no camera name matches, the cameras pair in sorted order and the mapping is printed. Use `--rename image=observation.images.camera1` to set it yourself.
- **Hardware**. `--device auto` picks CUDA, then Apple MPS, then CPU. The two policies load one at a time. SmolVLA (450M parameters) runs on an Apple Silicon laptop. pi0 and pi0.5 (about 3B) need roughly 8 GB of free memory and run several times slower there.
- **Size**. Frames are JPEGs embedded in the JSON, about 10 KB each at the default `--image-size 224`. Use `--image-size 0` to skip them or `--max-steps` to cut episodes short.
- **Scope**. These are arm-and-gripper manipulation policies with camera and language input. They cannot drive a different robot than the one they were trained on. Treat a handful of episodes as a demo, not a benchmark: success rates need many episodes per task.

## Optional integrations

Install extras from the checkout as needed.

```bash
python -m pip install '.[sim]'
policydiff evaluate results.json --seeds 42 7
policydiff serve results.json
python examples/example_3d.py
policydiff serve skeleton.json
```

- **MuJoCo**. Drag either 3D view in the skeleton example to orbit both. `policydiff.adapters.skeleton(run, model_path, qpos)` takes MJCF or MuJoCo-compatible URDF and one full qpos vector per frame in the compiled model order. It draws body origins and parent links, centered on the first body. Fixed links may be fused by MuJoCo. This view omits meshes. The original Hopper overlay and same-input mode use the specialized demo format.
- **MuJoCo Playground and MJX**. See [MuJoCo Playground and MJX](#mujoco-playground-and-mjx) below.
- **Gymnasium and Stable-Baselines3**. Install `python -m pip install '.[sb3]'`. Use `from policydiff.adapters import sb3` then `a = sb3('baseline.zip', 'ppo', env, 'Baseline', seed=42)`, or wrap checkpoints with `policydiff.SB3Runner(path, 'ppo')` for `record_gym` and `evaluate_runners`. Repeat for B and call save with the environment control interval. Only load trusted checkpoints. Supports PPO, SAC and TD3 for flat Box observations and actions with deterministic predictions. Supply the same preprocessing and wrappers used during training. For other actors use `policydiff.record_gym(env, predict, name, seed)` or `policydiff.record_vector_gym(vec_env, predict, name, seeds)` for vector environments.
- **LeRobot and ROS 2**. Install `python -m pip install '.[logs]'`. Use `from policydiff.adapters import lerobot, lerobot_episodes, ros2_mcap, ros2_mcap_topics`. Pass either a single parquet shard (`a, dt = lerobot('part.parquet', 0, 'A')`) or a LeRobot v2/v3 dataset root directory containing `meta/info.json` and `data/chunk-*/*.parquet` (`a, dt = lerobot('dataset_dir', 0, 'A')`). Dataset directories support v2 per-episode shards (`episode_XXXXXX.parquet`, `meta/episodes.jsonl`), v3 multi-episode shards (`file-XXX.parquet`, `meta/episodes/**/*.parquet` or `meta/episodes.jsonl`), episodes spanning multiple shards, signal names from `meta/info.json`, and `fps` interval fallback when timestamps are absent. Call `lerobot_episodes(path)` to list sorted episode indices. Or call `a, dt = ros2_mcap('a.mcap', 'A')` for CDR JointState data on `/joint_states` with position and effort arrays (effort is a measured signal displayed in Actions, not a command), or pass `state` and `action` topic mappings for multi-topic MCAP logs — see [ROS 2 MCAP topics](#ros-2-mcap-topics) below. Neither adapter decodes videos. Use two matching runs and verify intervals and time origins before saving.
- **ROS 1 `.bag` and ROS 2 `.db3` bags**. Install `python -m pip install '.[ros]'` (no ROS installation required). Use `from policydiff.adapters import rosbag` (or the `ros1_bag` and `ros2_db3` aliases). Call `a, dt = rosbag('run.bag', 'A')` on a ROS 1 `.bag` file, a ROS 2 sqlite3 bag directory, or a `.db3` file to read `sensor_msgs/msg/JointState` messages on `/joint_states` (or another `topic`). Positions map to state signals and efforts map to `<joint> effort` action signals, matching `ros2_mcap`; pass `action='velocity'` or `action='auto'` when effort is absent. Verify matching signal schemas, intervals, and time origins before saving; irregular logs need external resampling.
- **HDF5 datasets (robomimic, ALOHA, LIBERO)**. Install `python -m pip install '.[hdf5]'`. Use `from policydiff.adapters import hdf5, hdf5_episodes`. `hdf5_episodes('demos.hdf5')` lists available episodes (`demo_0`, `demo_1`, ... for robomimic/LIBERO; `/` for single-episode ALOHA files). Call `a, dt = hdf5('demos.hdf5', 'A', demo='demo_0')` to auto-detect robomimic/LIBERO (`data/demo_<N>/obs/*`, `actions`, optional `rewards`, inferring `dt` from `data.attrs["env_args"]` `control_freq`) or ALOHA (`/observations/qpos`, optional `qvel`/`effort`, `/action`, optional `/rewards`, using `dt` or file `dt`/`fps` attributes). Camera/uint8 image tensors are skipped automatically; only numeric 1D/2D low-dim vectors are loaded. Pass `obs_keys`, `action_key`, or `dt` to filter signals or override defaults, then save matching runs with `policydiff.save`.
- **Isaac Lab**. Call `policydiff.adapters.isaac_sample(run, env, actions, index=0)` for one environment or `policydiff.adapters.isaac_batch_sample(recorder, env, actions, rewards=..., dones=..., robot='robot')` with a `BatchedRecorder` before stepping a batched scene with a robot articulation. Pass `indices=...` to record a subset of environments. These hooks expect `joint_names` and `joint_pos` and have not been verified on an Isaac installation. For exported policies, see [TorchScript policies](comparison.md#torchscript-policies).
- **PyBullet and Genesis**. See [PyBullet and Genesis](#pybullet-and-genesis) below.
- **Sim-to-real**. See [Sim-to-real replay](#sim-to-real-replay) below to replay a hardware recording's commands in MuJoCo and measure the gap. `policydiff diff pair.json --lag` estimates B's delay behind A on every state signal. In Python, `policydiff.adapters.tracking(a, b, 'Joint 1 (rad)', dt, max_shift=20)` does the same for one signal on `Run` objects, or on runs loaded from a saved file with `signals=episode['signals']`. These estimates search whole-sample shifts on a fixed interior window. Periodic signals can have ambiguous matches. The estimate alone does not identify the cause of a delay.

### Sim-to-real replay

```bash
python -m pip install '.[sim]'
policydiff replay real.json --model so101/scene.xml --units lerobot --flip "Shoulder pan" -o simreal.json
policydiff diff simreal.json --lag
policydiff compare simreal.json
```

`replay` drives a MuJoCo model with each recorded command, held for one recording interval, starting from the run's first recorded state. It writes a pair with the simulation as A and the hardware run as B. Both sides carry the same commands, so state differences come from the model and the robot, not the policy. It prints the lag table at the end.

- **Recording layout**. State signals are joint positions and action signals are their position commands, one per joint in the same order. State signals match model joints by name, ignoring case and punctuation (`Shoulder pan` matches `shoulder_pan`), otherwise the first joint actuators in model order. Use `--joints` to list model joints explicitly. The model needs position actuators.
- **Units**. `--units rad` (default), `deg`, or `lerobot` for LeRobot's normalized units: -100 to 100 over each joint's range, or 0 to 100 for joints named grip, claw or finger. `lerobot` takes the range from the model, so it assumes the robot was calibrated to the same limits. Use `--flip` for joints whose direction is reversed between the recording and the model. Check the result against camera footage.
- **Images**. `--images` renders a frame per step from a named `--camera` or a free camera `--view AZ,EL,DIST[,X,Y,Z]`. Headless Linux needs `MUJOCO_GL=egl` or `osmesa`.
- **Limits**. Replay is open loop, and objects in the real scene are absent unless the model includes them: a gripper that closes on an object on the robot will close fully in simulation. Actuator gains come from the model, so a measured lag is relative to that model. Replay stops with an error if the simulation becomes unstable.

### ROS 2 MCAP topics

Use `ros2_mcap_topics` (or pass `state` and `action` kwargs to `ros2_mcap`) to combine multiple ROS 2 topics from an MCAP recording onto a synchronized clock:

```python
from policydiff import save
from policydiff.adapters import ros2_mcap_topics

a, dt = ros2_mcap_topics(
    "run_a.mcap",
    "Baseline",
    state=[
        "/joint_states:position",
        "/odom:pose.position",
        "/tf:ee_link.translation",
        "/wrench:force",
    ],
    action=[
        "/joint_trajectory:positions",
        {"topic": "/cmd", "field": "data", "prefix": "cmd"},
    ],
    rate_hz=50,
)
```

Supported ROS 2 message types:

| Message type | Extractable fields (`topic:field`) | Default signal naming |
| --- | --- | --- |
| `sensor_msgs/msg/JointState` | `position`, `velocity`, `effort` (omit field for all populated) | `<joint>`, `<joint> velocity`, `<joint> effort` |
| `trajectory_msgs/msg/JointTrajectory` | `positions`, `velocities`, `effort`/`efforts`, `accelerations`, or `points[k].<field>` | `<joint>`, `<joint> velocity`, `<joint> effort` |
| `std_msgs/msg/Float64MultiArray`, `std_msgs/msg/Float32MultiArray` | `data`, `data[i]`, `data[start:stop]` | `<topic>[i]` (or custom `prefix` / `names`) |
| `nav_msgs/msg/Odometry` | `pose`, `twist`, `pose.position`, `pose.orientation`, `twist.linear`, `twist.angular`, full `pose.pose.*`/`twist.twist.*`, or single axis | `<topic>.pose.position.{x,y,z}`, `<topic>.pose.orientation.{x,y,z,w}`, `<topic>.twist.linear.{x,y,z}`, `<topic>.twist.angular.{x,y,z}` |
| `tf2_msgs/msg/TFMessage` | `translation`, `rotation`, `<child_frame_id>`, `<child_frame_id>.translation`, `<child_frame_id>.rotation`, or single axis | `<child_frame_id>.translation.{x,y,z}`, `<child_frame_id>.rotation.{x,y,z,w}` |
| `geometry_msgs/msg/WrenchStamped`, `geometry_msgs/msg/Wrench` | `force`, `torque`, or single axis (`force.z`, `torque.x`, ...) | `<topic>.force.{x,y,z}`, `<topic>.torque.{x,y,z}` |

- **Field specs and mappings**. Pass a string (`"/odom:pose.position"`), a list of strings/dicts, a topic-keyed dict (`{"/joint_states": ["position", "velocity"], "/odom": "pose.position"}`), a prefix-keyed dict (`{"ft": "/wrench:force"}`), or a structured dict with `topic` plus optional `field`, `prefix`, `names` (for multi-arrays), `joints` (for `JointState`/`JointTrajectory`), `frames` (for `TFMessage`), and `point_index` (for `JointTrajectory`).
- **Clock synchronization**. With `rate_hz=None`, frames sample on `clock_topic` (default: the first `state` topic) using latest-value hold for all other topics, starting once every mapped topic has published; the reference clock must be regular. Pass `rate_hz` (for example `rate_hz=50`) to resample irregular or multi-rate streams onto a fixed `1 / rate_hz` grid with latest-value hold.

## MuJoCo Playground and MJX

Compare two Brax checkpoints in any [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) environment. Playground needs MuJoCo 3.6 or later, so install it in a separate environment from the `sim` extra, which pins MuJoCo 3.3.7 for the bundled Hopper demo.

```bash
python -m pip install '.[playground,jax]'
policydiff playground Go1JoystickFlatTerrain \
    walk_v1/checkpoints/000100000000 walk_v2/checkpoints/000100000000 pair.json \
    --seeds 0 1 2 --steps 500
policydiff serve pair.json
policydiff diff walk_v1/checkpoints/000100000000 walk_v2/checkpoints/000100000000
```

- **Pairing**. Each seed gives both policies the same reset key, so they start from the same initial state and draw the same policy noise. Rollouts for all seeds run in one batch with `jax.vmap` and `jax.lax.scan`, then split into one episode per seed.
- **Signals**. State columns are the qpos entries, named after their joints. Hinge and slide joints use the exact joint name, so the 3D joint heatmap and click-to-inspect work. Free joints add `name x (m)`, `y`, `z` and a quaternion `qw..qz`, and ball joints add the quaternion. Actions are named `<actuator> action` and hold the raw policy output, which Playground envs usually scale before applying. `--observations` also records the observation vector (each key of a dict observation, sorted).
- **Episodes** end after the first step that reports `done`, marked *Terminated*, or after `--steps` (default: the env's `episode_length`), marked *Time limit*. The save interval is `env.dt`.
- **3D**. The env's `mj_model` geometry is attached, including meshes. Use `--no-model` to skip it, for example when the scene has geometry the viewer does not draw.
- **Checkpoints** are step folders written by Brax training, with Orbax parameters and `ppo_network_config.json` (`--algo sac` for SAC). They load through Brax's own `load_policy`, with a workaround for Brax 0.14 failing on its default null kernel initializers. Only load checkpoints you trust.

In Python, any `policy(obs, key)` that returns an action, or an (action, extras) tuple, works:

```python
from mujoco_playground import registry
from policydiff.mjx import compare_playground, load_brax_policy, playground

env = registry.load("CartpoleSwingup")
a = load_brax_policy("run_a/checkpoints/000005000000")
b = lambda obs, key: jax.numpy.zeros(env.action_size)
compare_playground(env, a, b, "pair.json", seeds=[0, 1], names=("PPO", "Zero"))
runs = playground(env, a, "PPO", seeds=range(8))   # one Run per seed
```

MJX must be the same release as MuJoCo, so with the `sim` extra install `'.[sim,mjx]' mujoco-mjx==3.3.7`. For a plain MJX model without Playground, `policydiff.mjx.mjx_rollout(mj_model, policy, name, seeds, steps=..., substeps=...)` calls `policy(mjx_data, key)` for the control vector, starts from keyframe 0 (or qpos0), records reward as zero and uses `mj_model.opt.timestep * substeps` as the interval. `compare_playground` accepts any object with `reset(key)`, `step(state, action)`, `mj_model` and `dt`, and a state with `data`, `obs`, `reward` and `done`.

## PyBullet and Genesis

Both PyBullet and Genesis load URDF and MJCF robot descriptions directly, so PolicyDiff can record joint trajectories and attach compiled 3D geometry for side-by-side WebGL replay via `policydiff.geometry.attach_model` (lazy-importing `mujoco` and optional mesh tools). All helpers live in `policydiff.simulators` and are re-exported from `policydiff.adapters`.

```bash
python -m pip install '.[pybullet]'   # PyBullet + NumPy
python -m pip install '.[genesis]'    # Genesis + NumPy
python -m pip install '.[sim,urdf]'   # optional: compile URDF/MJCF for 3D replay
```

### PyBullet

- `pybullet_sample(run, client, body_id, action, reward=0.0, *, joint_indices=None, include_velocities=True, include_base=False, image=None, image_size=224)` inspects `getNumJoints` / `getJointInfo`, filters out `JOINT_FIXED` joints (decoding `bytes` names as UTF-8), reads `getJointStates` (and optional `getBasePositionAndOrientation`), logs `action_0, ...`, and optionally downscales RGB/RGBA `getCameraImage` frames to JPEG (set `image_size=0` to disable).
- `record_pybullet(client, body_id, step_fn, predict, name, seed=0, *, steps=200, model_path=None, joint_indices=None, include_velocities=True, include_base=False, camera=None, image_size=224, attach_model=False, dt=None, source="PyBullet")` reads `dt` from `client.getPhysicsEngineParameters()["fixedTimeStep"]` (override with `dt=...`), calls `step_fn(action)` returning `(obs, reward, done[, info])` or `(obs, reward, terminated, truncated, info)`, optionally captures camera images per step, and sets `run.dt` and `run.outcome`.
- `pybullet_attach_model(run, model_path, qpos_rows, *, action_unit=None)` attaches URDF or MJCF 3D geometry and forward kinematics. Pass `attach_model=True, model_path="robot.urdf"` to `record_pybullet` to attach automatically. When `include_base=True`, PyBullet's `(x, y, z, w)` base quaternion is converted to MuJoCo's `(w, x, y, z)` free-joint order.

```python
from policydiff import save
from policydiff.adapters import record_pybullet

run_a = record_pybullet(
    p, robot_id, step_env, policy_a, "Baseline", seed=0,
    steps=100, model_path="arm.urdf", attach_model=True,
    camera={"width": 320, "height": 240, "viewMatrix": view, "projectionMatrix": proj},
)
run_b = record_pybullet(
    p, robot_id, step_env, policy_b, "Candidate", seed=0,
    steps=100, model_path="arm.urdf", attach_model=True,
)
save("pybullet_pair.json.gz", run_a, run_b, dt=run_a.dt, seed=0, task="ArmReach")
```

### Genesis

- `genesis_sample(run, entity, action, reward=0.0, *, env_index=None, include_velocities=True, image=None, image_size=224)` reads `entity.get_dofs_position()` and optional `entity.get_dofs_velocity()` for Python lists, NumPy arrays, or PyTorch-like tensors (`.detach().cpu().tolist()`). It maps DOFs to non-fixed joint names from `entity.joints` and supports both unbatched 1D `(n_dofs,)` and batched 2D `(n_envs, n_dofs)` tensors via `env_index`.
- `record_genesis(scene, entity, predict, name, seed=0, *, steps=200, model_path=None, obs_fn=None, reward_fn=None, done_fn=None, env_index=None, include_velocities=True, attach_model=False, control_mode="position", step_fn=None, dt=None, source="Genesis")` reads `dt = scene.sim_options.dt`, calls `entity.control_dofs_position` or `entity.control_dofs_force` (or a custom `step_fn(action)`), steps `scene.step()`, and optionally attaches URDF/MJCF 3D geometry.
- `record_genesis_batch(scene, entity, predict, names, seeds, *, steps=200, obs_fn=None, reward_fn=None, done_fn=None, include_velocities=True, model_path=None, attach_model=False, control_mode="position", step_fn=None, dt=None, source="Genesis")` records parallel Genesis environments via `BatchedRecorder`, freezing each environment on first `done`/`truncated` so autoreset frames do not contaminate finished runs. Pass a policy name string or one name per seed for `names`. `done_fn` may return a 1D `dones` sequence or a `(terminated, truncated)` tuple.
- `genesis_attach_model(run, model_path, qpos_rows, *, action_unit=None)` attaches URDF or MJCF 3D geometry and forward kinematics.

```python
from policydiff import pair_runs, save_episodes
from policydiff.adapters import record_genesis, record_genesis_batch

runs_a = record_genesis_batch(
    scene, robot, policy_a, "Baseline", seeds=[0, 1, 2],
    steps=100, reward_fn=reward_fn, done_fn=done_fn,
    model_path="arm.urdf", attach_model=True,
)
runs_b = record_genesis_batch(
    scene, robot, policy_b, "Candidate", seeds=[0, 1, 2],
    steps=100, reward_fn=reward_fn, done_fn=done_fn,
    model_path="arm.urdf", attach_model=True,
)
dt = scene.sim_options.dt
save_episodes("genesis_pair.json.gz", pair_runs(runs_a, runs_b, dt=dt, task="ArmReach"))
```
