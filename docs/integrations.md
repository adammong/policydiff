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

To run a whole benchmark, use the resumable sweep in [benchmarks/](../benchmarks/README.md). It writes one paired file per task, and `policydiff scan` then finds the episodes only one policy solves.

## Import recordings with the CLI

Convert one recording (paired or single-run) or pair two recordings directly from the command line without writing Python. `policydiff import` auto-detects each input's format through the adapter registry, prints what it detected, checks compatibility with `check()` / `check_pair()`, and guarantees the output passes `validate()`.

```bash
policydiff import run_a.mcap run_b.mcap -o pair.json.gz
policydiff import run_a.mcap run_b.mcap -o pair.json.gz --robot arm.urdf --save-map policydiff-map.yaml
policydiff import run_a.mcap run_b.mcap -o pair.json.gz --map policydiff-map.yaml
policydiff import run_a.mcap run_b.mcap -o pair.json.gz --dt 0.05 --yes
policydiff import lerobot_dir -o ep0.json.gz --episode 0
policydiff import run.mcap lerobot_dir -o pair.json.gz --episode 3 --yes
policydiff import run_a.mcap run_b.mcap -o pair.json.gz --action /arm_controller/commands --yes
policydiff import run_a.csv run_b.parquet -o pair.json.gz --names Baseline Candidate --yes
```

- **Formats**. Auto-detects `native` (`.json`, `.json.gz`), `lerobot` (parquet shards and v2/v3 dataset directories), `ros2_mcap` (`.mcap`), `rosbag` (`.bag`, `.db3`, ROS 2 bag dirs), `hdf5` (`.h5`, `.hdf5`), and `tabular` (`.csv`, `.tsv`, non-LeRobot `.parquet`). Override with `--adapter NAME` when needed.
- **Commands in ROS bags**. A `JointState` message holds what the robot measured, so the importer looks elsewhere for what the policy asked for: `JointTrajectory` topics first, then `JointState` topics with a name such as `command` or `leader`, then number arrays. Within the first two kinds, a topic covering more joints wins over one covering fewer. It prints the topics it used. Choose the topics yourself with `--action TOPIC[:FIELD]`, repeated for each topic; without a field, a trajectory or joint state topic gives its positions. When a bag has no command topic, the actions are the measured motor effort and the importer says so.
- **Sample times**. Commands and joint states are read at their own rates and put on one grid: each command is held from the moment it was sent, and joint positions are interpolated. The interval is the usual joint state interval. When commands come faster than that, it is the command interval, but no finer than 2 ms, and no finer than gives a run 200,000 samples. Both bags of a pair use the same interval. `--dt` sets it. A command shorter than one interval can be missed, which the import warns about.
- **Where a recording starts**. At the first command of the arm, meaning the topics that command the most signals, or half as many or more. Idle time before it is left out. A joint that is not commanded yet holds its measured position. A signal without a measurement, such as a gripper number array that starts later, takes its first command until then, and the import warns about it.
- **Trajectories**. A `JointTrajectory` with several points is followed the way a controller does: positions are interpolated by `time_from_start`, counted from the header stamp when it is within a few seconds of the recording time and from arrival otherwise, and a newer message replaces the rest of the one before. So for a policy that publishes overlapping chunks, the action at a time is what the newest chunk asks for then. Later points that are replaced before they are due are never part of the comparison, and the import warns about them. A single point is the command from the moment it is sent, unless its `time_from_start` is 0.5 s or more, which is followed as a move. An empty trajectory stops the arm where it is. Interpolation is linear, also where a controller would fit a spline. `--action TOPIC:points[N].positions` reads that point of each message and nothing else.
- **Measured joints in ROS bags**. A bag with several `JointState` topics uses `/joint_states`, or else the first topic whose name doesn't suggest a command. Pick another with `--episode /topic/name`. To compare joints that are spread over several topics, such as two arms, name each with `--state /left/joint_states --state /right/joint_states`; they are merged by joint name, and a joint reported by two of them stops the import. Publishers that share one topic, each with its own joints, are merged without being asked. A `--map` file that sets only `state` still reads the commands, unless it selects a `JointState` field such as `velocity`, which leaves the actions as measured effort or velocity.
- **Different formats**. The two inputs can be in different formats, for example a ROS bag and a LeRobot dataset. `--yes` matches columns such as `state.elbow` and `action.elbow` with a bag's `elbow`, and an interactive session asks first. It does not match names that are only numbers (`state_0`), or two prefixes that may mean different things, such as `q_` and `pos_`. ALOHA HDF5 files and number arrays don't name their joints, so list the names under `renames` in a `--map` file. When only one input holds several episodes, `--episode` picks from that one, and the other takes its seed. A bag counts as one run however many topics it has. `--action` applies to the bag side only. If one side was recorded at a much lower rate, pass its interval with `--dt` so the comparison doesn't fill in samples that were never recorded. An HDF5 file that stores no interval needs `--dt` to say what it was recorded at.
- **Model info**. Add `--policies MODEL_A MODEL_B` to store the size and structure of the models behind the two runs, and `--policy-info A.yaml B.yaml` for details a file can't hold, such as `training_time`, `hardware` or `dataset`. Use `-` to leave one out. See [Compare the models](#compare-the-models).
- **Files with several episodes**. Two native, LeRobot, HDF5 or tabular inputs are paired on every seed (and task, when both name the same tasks). If a seed is missing from either file or appears twice, the import exits `2` and writes nothing. Pass `--episode N` for one pair. A ROS bag is one run, so pairing it with a dataset still uses one episode. Interactive fixes work on one pair: use `--episode N --save-map PATH`, then `--map PATH` for the rest.
- **Interactive fixes**. When stdin is a TTY (and neither `--yes`, `--non-interactive`, nor a fully-resolving `--map` skips prompts), `policydiff import` walks through each issue using stdlib prompts: resampling rate mismatches and irregular timestamps to a shared `dt`, confirming or overriding `(task, seed)` pairing, converting mismatched units, fuzzy-renaming mismatched signals with `difflib.get_close_matches()`, reordering B's signals to match A, prompting for missing units, and estimating clock lag with `tracking()`. It offers to trim a leading offset only when more than half of the moving signals show the same lag and shifting brings each of them together, and the answer defaults to no. Pass `--robot PATH` (URDF, or MJCF/xacro/SDF with `.[sim]`) to check state signal names against movable robot joints during the walkthrough.
- **Saved mapping files**. At the end of an interactive session (or whenever `--save-map PATH` is supplied), choices are saved to `policydiff-map.yaml` (when PyYAML is installed) or `policydiff-map.json` (dependency-free fallback). Re-run with `--map PATH` to replay `state`/`action` selection, `renames`, `units`, `dt`, `reorder`, `lag_trim`, `task`, and `seed` deterministically with no prompts.
- **Safety checks and CI**. Non-TTY stdin (and `--non-interactive`) never prompts. If unresolved issues remain (such as `dt_mismatch`, `irregular_timestamps`, `signal_order_mismatch`, `signal_name_mismatch`, or `unmatched_episode_key`), `policydiff import` prints each issue with its code, location, message, and fix suggestion and exits with code `2` without writing output. Pass `--yes` to apply safe automatic fixes only (resampling, which keeps each episode's return, unambiguous signal reordering and dropping `state.`/`action.` style prefixes, which `--save-map` records along with a resampling `dt`); ambiguous name mismatches, pairing mismatches, and unfixable errors still exit `2`.

### What the import did, and `--strict`

Every import prints one summary line, plus a warning for anything that may make the pair wrong. Each warning has a code, what was seen in numbers, and what to do next.

```bash
policydiff import a.mcap b.mcap -o pair.json.gz --details              # full report in the terminal
policydiff import a.mcap b.mcap -o pair.json.gz --report import.json   # full report as JSON
policydiff import a.mcap b.mcap -o pair.json.gz --yes --strict         # for CI
policydiff import a.mcap b.mcap -o pair.json.gz --yes --strict --allow-warning gaps_filled
```

The report lists each file and its format, the topics or columns used for state and action, other topics or columns that could be commands or states and were ignored, joint names, renames and reordering, sample rates, durations, start offsets, gaps and how they were filled, frames added or dropped, and the range of each signal. It says what is unavailable, such as joint names in HDF5, gaps in files without timestamps, or source topics in a native file.

`--strict` exits `2` and writes no recording (and no `--save-map` file) when there is a warning that `--allow-warning CODE` does not accept. It still writes `--report`. Without `--strict`, warnings change neither the exit code nor the recording. An input that cannot be read at all stops the import with its own error and no report.

| Code | Meaning | How to settle it |
| --- | --- | --- |
| `several_command_sources` | Another topic or column could be the commands | `--action TOPIC`, or `action:` in a `--map` file for columns |
| `several_state_sources` | Another topic could be the measured joints | `--episode /topic`, or `--state` once for each topic to merge |
| `episode_not_chosen` | Only the first of several episodes was read | `--episode N` |
| `measured_actions` | No command topic, so the actions are measured effort or velocity | `--action TOPIC` |
| `trajectory_points_ignored` | Some trajectory points are never reached before a newer message, or have no usable `time_from_start` | `--action TOPIC:points[N].positions` to compare one predicted point |
| `command_samples_dropped` | Some commands fall between two samples | A smaller `--dt` |
| `unnamed_command_array` | A number array is matched to joints by position | Name each element under `renames:` in a `--map` file |
| `columns_look_swapped` | Unnamed signals look reordered between the runs | Put both logs in the same joint order |
| `gaps_filled` | A stretch without data was interpolated or held, or a signal's first command stands in for the time before it | Record again |
| `duration_mismatch` | One run is more than 20% (and 0.5 s) shorter, and was not ended by success or the simulator | Check neither was cut short |
| `start_mismatch` | The runs start from different values, or motion begins over 1 s apart | Start alike, or `lag_trim:` in a `--map` file |
| `unit_mismatch` | Signals differ by about 57.3, as degrees and radians do | Convert the file, or label `(deg)` and set `units:` |
| `implausible_dt` | Samples are over 1 s or under 0.2 ms apart | Check the time unit |
| `truncated_file` | A file ends mid-row, without its end marker, or with fewer rows than its metadata says | Copy or record it again |
| `report_incomplete` | A file could not be checked | Check it by hand |

These checks are heuristics. Passing them does not prove the pair is right: for example, two columns swapped between joints that move alike cannot be told apart.

### Say which runs succeeded

Real robot recordings often don't say whether a trial worked, so those runs are unknown to `scan`, `rank` and `check`. Write the results in a CSV file, by hand or in a spreadsheet, and pass it at import:

```text
run,episode,outcome,time,note
A,0,success,12.4,
A,1,failure,,dropped the cube
B,0,success,,
B,1,success,9.8,second grasp
```

```bash
policydiff import baseline_data candidate_data -o pair.json.gz --outcomes trials.csv
policydiff check pair.json.gz --max-success-drop 0.1
```

- `run` is `A` or `B`, the first or second input, or the run's name.
- `episode` is the episode's number in the dataset, which the output stores as `seed`. If several tasks use the same number, add a `task` column.
- `outcome` is `success` or `failure`.
- `time` is optional: seconds from the start of the recording to the success. It becomes `Success at step N`.
- `note` is optional and for your own use. It is not copied into the recording.

A label replaces the outcome the recording had, and the import says when the two disagree. Runs without a row keep their outcome. A row that matches no run, a run listed twice or a value that can't be read stops the import, and nothing is written. With a single LeRobot folder, HDF5 file or table, import takes one episode at a time, so the CSV may only list that one. [Gate a release on success rate](comparison.md#gate-a-release-on-success-rate) explains the check.

## Compare the models

```bash
policydiff policies baseline.pt candidate.onnx
policydiff policies baseline.pt candidate.onnx --info baseline.yaml candidate.yaml --add-to pair.json.gz -o pair-with-models.json.gz
```

This prints both models' parameters, precision, inputs, outputs and training steps, then lines up their layers and marks what is the same, changed or only in one. `--json` prints everything. `--add-to` stores both summaries in a recording, which the new review page in `mockup/` then shows in its Model tab. The viewer that `policydiff compare` opens doesn't show it yet.

To open the review page, run these from a checkout of the repository, then drop `pair-with-models.json.gz` on either box:

```bash
python3 mockup/app/build.py          # writes mockup/site/index.html
open mockup/site/index.html          # or open that file in any modern browser
```

The terminal and the page use the same words for differences: "Same", "Changed", "Different units", "+27%", "3 times as many" and "Under 1% apart" (the terminal writes them in lower case). A share too small to round to 1% shows as "<1%".

- **Formats**. TorchScript, PyTorch checkpoints, safetensors, ONNX (`onnx` extra), and Orbax, msgpack and npz (`weights` or `jax` extra). A folder can hold sharded safetensors, or one ONNX file per part of a policy.
- **Safety**. Model code is never run. PyTorch files are read by an allow-list: the classes they name are never imported, and very large or endlessly nested files are refused. PyTorch and safetensors files are read from their index, so size doesn't matter much. An ONNX file is loaded whole, unless its weights are stored in a separate file.
- **Config files**. Keep a model's config files in its folder and the policy type, image inputs, state and action sizes, actions per prediction and batch size are read from them, marked as `config`. These are what the config states, so they can differ from `Inputs` and `Outputs`, which come from the weights: many models pad a 7-value action to 32. A size that only repeats the padded width is left out. So are the image inputs when a fine-tune's config still lists its base model's cameras beside its own, and the action size when some actions are discrete.
  - LeRobot: `config.json` and `train_config.json`. The `steps` in `train_config.json` is the number that was asked for, so it shows as "Training steps planned". In a training run's `checkpoints/<step>/pretrained_model` folder, the step reached is read too.
  - Hugging Face `config.json`: `model_type`, and for GR00T N1.5, Octo and Dexbotic the actions per prediction, and for OpenVLA the action size.
  - Stable-Baselines3 zips hold their settings inside. For rsl_rl and Isaac Lab, keep `params/agent.yaml` beside `model_<n>.pt` (needs `pyyaml`).
  - A config is read only from the model's own folder. If you name a single file, it needs a usual name such as `model.safetensors`, so that one model isn't given another's config.
  - Folder paths, run ids, wandb settings and dataset names are never stored, because recordings get shared and a config can't show whether a dataset is private. Add `dataset` to an `--info` file if you want it shown. Camera names are stored.
- **Connections**. ONNX and most TorchScript files say how their parts connect. Checkpoints and safetensors hold names and sizes only.
- **Training steps** appear when a checkpoint saves them (for example `iter` or `global_step`), with their unit. Iterations, environment steps and epochs aren't comparable. An `--info` file can add them:

```yaml
training_steps: {value: 200000000, unit: environment steps}
training_time: 6 hours
hardware: one RTX 4090
```

**The summary** comes first: one or two sentences, and each model's parameters by job (vision, language, world prediction, action). A job is given only when the file shows it, by a clear name such as `vision_tower` or a first convolution over 3 colour channels. The rest reads "Not labelled in the file", which is common: much of ACT and Diffusion Policy has no telling name. An `action_head` that also holds a video model, an image compressor or a part that predicts images isn't labelled as a whole. Small control policies and adapters get no such split. You can label the rest yourself in an `--info` file, by the part or module name. It then shows as typed in:

```yaml
labels:
  model.encoder: action
  model.decoder: action
```

Files that hold only names list their layers by name, and two files can name or merge the same layers differently. When a part is marked changed but has the same parameter count, it may be the same design saved another way.

Layers are lined up block by block. A changed block lists the layers that changed inside it, and a different number of blocks reads as such ("30 vs 40 blocks"), as with one camera against two. Parts are paired by name before shape, so a `_in` layer is never paired with an `_out` one. Activations that a checkpoint, safetensors, npz, Orbax or msgpack file can't record show as "not recorded", not as a difference. Comparing a LoRA adapter with a whole model gives no parameter percentage, because an adapter only holds the changes to its base model. A file that holds LoRA layers beside the layers they change is a whole model, and is compared as one.

**Quantized models** (GPTQ, AWQ, bitsandbytes, FP8, PyTorch's `quantize_dynamic`, and ONNX Runtime's packed weights) are counted at their true size, and a `Quantization` row names the method. Keep `config.json` beside the weights: without it some files don't say how many bits they use, and then no parameter count is shown. A folder can hold one checkpoint or all the shards of one. If it holds several checkpoints, or a Diffusers pipeline of several models, you are asked to pick one.

If a file holds weights that can't be read, no parameter count is shown and a `Not counted` row says why. Layers aren't counted side by side then either, because one that seems to be missing may only be unread. Optimizer state is never counted. A training-only copy of a network, such as `target_encoder` beside `encoder`, is listed apart from the parameters.

**Normalisation statistics** are compared too, for states and actions, because a policy run with the wrong ones gives wrong actions though its weights match. A difference is reported first, with each mode and the dimensions that differ; `--json` lists every dimension, under `normalization`. Keep the files beside the weights: LeRobot's `policy_preprocessor*` and `policy_postprocessor*` files, or MolmoAct2's `norm_stats.json`. Older LeRobot checkpoints keep them inside the weights, which is read from safetensors files only. Actions use the postprocessor's statistics and states the preprocessor's. A statistic the mode doesn't read, such as `q99` under mean and standard deviation, is mentioned but doesn't count as a difference. Image statistics, and the normalizers of other libraries' checkpoints, aren't compared.

Counts are for the file you give. An export often leaves out parts used only in training, such as the critic. "Same" means the same shape, not the same weights; use `policydiff diff --weights` for those.

The Python adapter APIs below remain available for custom pipelines.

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
- **LeRobot and ROS 2**. Install `python -m pip install '.[logs]'` for parquet shards and ROS 2 MCAP logs. For Hugging Face Hub datasets and video decoding, install `'.[hub]'`, `'.[video]'`, or the combined `'.[lerobot]'` extra (`pyarrow`, `huggingface-hub`, `av`, `pillow`). Use `from policydiff.adapters import lerobot, lerobot_episodes, pair_lerobot, ros2_mcap, ros2_mcap_topics`. Pass a single parquet shard (`a, dt = lerobot('part.parquet', 0, 'A')`), a LeRobot v2/v3 dataset root directory containing `meta/info.json` and `data/chunk-*/*.parquet` (`a, dt = lerobot('dataset_dir', 0, 'A')`), or a Hugging Face dataset repo ID (`a, dt = lerobot('lerobot/aloha_sim_insertion_human', 0, 'A', revision=None, cache_dir=None)`). For Hub repos, only `meta/info.json`, episode index metadata, the single matching parquet shard (plus continuation shards if an episode spans files), and — only when `decode_video=True` — the matching camera MP4 are downloaded via `huggingface_hub`. Dataset directories and Hub repos support v2 per-episode shards (`episode_XXXXXX.parquet`, `meta/episodes.jsonl`), v3 multi-episode shards (`file-XXX.parquet`, `meta/episodes/**/*.parquet` or `meta/episodes.jsonl`), episodes spanning multiple shards, signal names from `meta/info.json`, and `fps` interval fallback when timestamps are absent. Video decoding is off by default (`decode_video=False`); pass `decode_video=True, camera=None, image_size=224` (use `image_size=0` to skip) to decode `observation.images.*` frames via PyAV (falling back to `torchvision.io.read_video`), slice v3 multi-episode videos using `from_timestamp`/`to_timestamp`, and embed aspect-preserving downscaled JPEGs per frame. `episode_index` is preserved as `run.seed` so two datasets pair episode by episode; call `pair_lerobot(ds_a, ds_b, episode_index, names=('A', 'B'))` to build a validated paired episode dict with `seed=int(episode_index)`. Call `lerobot_episodes(path)` to list sorted episode indices. Or call `a, dt = ros2_mcap('a.mcap', 'A')` for CDR JointState data on `/joint_states` with position and effort arrays (effort is a measured signal displayed in Actions, not a command), or pass `state` and `action` topic mappings for multi-topic MCAP logs — see [ROS 2 MCAP topics](#ros-2-mcap-topics) below. `ros2_mcap` does not decode videos. Use two matching runs and verify intervals and time origins before saving.
- **ROS 1 `.bag` and ROS 2 `.db3` bags**. Install `python -m pip install '.[ros]'` (no ROS installation required). Use `from policydiff.adapters import rosbag` (or the `ros1_bag` and `ros2_db3` aliases). Call `a, dt = rosbag('run.bag', 'A')` on a ROS 1 `.bag` file, a ROS 2 sqlite3 bag directory, or a `.db3` file to read `sensor_msgs/msg/JointState` messages on `/joint_states` (or another `topic`). Positions map to state signals and efforts map to `<joint> effort` action signals, matching `ros2_mcap`; pass `action='velocity'` or `action='auto'` when effort is absent. Verify matching signal schemas, intervals, and time origins before saving; irregular logs need external resampling.
- **HDF5 datasets (robomimic, ALOHA, LIBERO)**. Install `python -m pip install '.[hdf5]'`. Use `from policydiff.adapters import hdf5, hdf5_episodes`. `hdf5_episodes('demos.hdf5')` lists available episodes (`demo_0`, `demo_1`, ... for robomimic/LIBERO; `/` for single-episode ALOHA files). Call `a, dt = hdf5('demos.hdf5', 'A', demo='demo_0')` to auto-detect robomimic/LIBERO (`data/demo_<N>/obs/*`, `actions`, optional `rewards`, inferring `dt` from `data.attrs["env_args"]` `control_freq`) or ALOHA (`/observations/qpos`, optional `qvel`/`effort`, `/action`, optional `/rewards`, using `dt` or file `dt`/`fps` attributes). Camera/uint8 image tensors are skipped automatically; only numeric 1D/2D low-dim vectors are loaded. Pass `obs_keys`, `action_key`, or `dt` to filter signals or override defaults, then save matching runs with `policydiff.save`.
- **robosuite**. Install `python -m pip install '.[robosuite]'` (add `pillow` for camera capture and `mujoco` for 3D geometry). Use `from policydiff.adapters import record_robosuite, robosuite_sample, robosuite_attach_model` to record policies outside LeRobot directly from any robosuite-style environment. Call `a, dt = record_robosuite(env, policy_a, 'Baseline', seed=0, steps=200)` and `b, _ = record_robosuite(env, policy_b, 'Candidate', seed=0, steps=200)`, then save with `policydiff.save('pair.json.gz', a, b, dt=dt, outcomes=(a.outcome, b.outcome))`. Prefixes `robot0_`, `robot1_`, ... are auto-detected for single-arm and multi-arm setups (pass `robots=[...]` to restrict or order them). Recorded signals include joint positions (`robot0_joint_0`, falling back to `joint_pos_cos`/`sin` only when `joint_pos` is absent), optional joint velocities (`robot0_joint_vel_0`), end-effector position/quaternion (`robot0_eef_x..z`, `robot0_eef_qx..qw`), gripper state/velocity (`robot0_gripper_0`, `robot0_gripper_vel_0`), and actions (`action_0`, ...). Pass `camera='agentview'` (or an explicit key like `'robot0_eye_in_hand_image'`) to embed vertically flipped (`flip_image=True` for OpenGL convention), aspect-ratio-preserving JPEG frames downscaled to `image_size`. Pass `attach_model=True` (or call `robosuite_attach_model(run, env, qpos_rows)`) to extract MJCF XML from `env.sim.model.get_xml()` and attach compiled 3D robot geometry and per-frame forward kinematics for interactive 3D replay. `dt` is derived from `1.0 / env.control_freq` (defaulting to 20 Hz when absent), and `run.outcome` records `'Success'` (from `info['success']` or `env._check_success()`), `'Terminated'`, or `'Time limit'`.
- **RLDS / Open X-Embodiment datasets (TFDS)**. Install `python -m pip install '.[rlds]'` (and `pillow` if encoding camera frames). Use `from policydiff.adapters import rlds, rlds_episodes, rlds_from_steps`. Pass a TFDS dataset directory (containing `dataset_info.json` / `features.json`, or a versioned subdirectory), a registered TFDS dataset name (with optional `split='train'` and `data_dir=...`), a local `.json` / `.jsonl` RLDS fixture, or Python episode / step-dict iterables directly without TensorFlow. Nested `observation` and `action` dicts, vectors, and scalars are flattened deterministically (e.g. `observation.state[0]`, `action.world_vector[0]`), skipping non-numeric metadata fields such as `language_instruction` and 3D image tensors. Camera images are auto-discovered (`image`, `rgb`, `wrist_image`, `agentview_image`, `front_image`, `image_0`, `primary`) or chosen via `image_key=...` and downscaled to JPEG bytes (`image_size=224`; pass `image_size=0` to disable images). Rewards validate finite values, `is_first` / `is_last` / `is_terminal` flags define episode boundaries and `outcome` (`"Terminated"` vs `"Recorded"`), and `dt` / `fps` override metadata `control_freq` / `fps` / `dt` (falling back to `0.1` s with a warning, so pass `dt` or `fps` for Open X-Embodiment datasets, which usually carry no rate). Registered TFDS names are read only from an already prepared copy (`data_dir=...`); pass `download=True` to let TFDS download and prepare the dataset. Pass `state_keys`, `action_keys`, or a `FieldMapping` to select, rename, or convert units.
- **Isaac Lab and USD robot descriptions**. Install `python -m pip install '.[usd]'` for full OpenUSD support (via `usd-core` / `pxr`), including binary `.usd`/`.usdc` stages, composition arcs, and `UsdPhysics` articulations. Standard ASCII `.usda` files also work without `usd-core` via a built-in fallback parser. Pass `.usd`, `.usda`, or `.usdc` files directly to `policydiff.load_model()`, `policydiff.attach_model()`, `policydiff.geometry.bind_recordings()`, or `--model robot.usd` on `policydiff serve`, `export`, and `export-site`. Supported schemas include `ArticulationRootAPI`, `RigidBodyAPI`, `PhysicsRevoluteJoint` (converting degree limits to radians), `PhysicsPrismaticJoint`, `PhysicsFixedJoint`, `PhysicsSphericalJoint`, `Mesh` (triangulated into OBJ), `Cube`, `Sphere`, `Cylinder`, `Capsule`, `xformOp` transforms, and `primvars:displayColor`. For runtime recording hooks, call `policydiff.adapters.isaac_sample(run, env, actions, index=0)` for one environment or `policydiff.adapters.isaac_batch_sample(recorder, env, actions, rewards=..., dones=..., robot='robot')` with a `BatchedRecorder` before stepping a batched scene with a robot articulation. Pass `indices=...` to record a subset of environments. These hooks expect `joint_names` and `joint_pos` and have not been verified on an Isaac installation. For exported policies, see [TorchScript policies](comparison.md#torchscript-policies).
- **ManiSkill (SAPIEN)**. See [ManiSkill (SAPIEN)](#maniskill-sapien) below for single-environment and batched rollout recording, TCP pose capture, and URDF geometry attachment.
- **PyBullet and Genesis**. See [PyBullet and Genesis](#pybullet-and-genesis) below.
- **Sim-to-real**. See [Sim-to-real replay](#sim-to-real-replay) below to replay a hardware recording's commands in MuJoCo and measure the gap. `policydiff diff pair.json --lag` estimates B's delay behind A on every state signal. In Python, `policydiff.adapters.tracking(a, b, 'Joint 1 (rad)', dt, max_shift=20)` does the same for one signal on `Run` objects, or on runs loaded from a saved file with `signals=episode['signals']`. These estimates search whole-sample shifts on a fixed interior window. No reliable lag is reported when the best shift is the largest one searched (`--max-shift`), when shifting lowers the RMSE by less than 3%, or when every shift matches about as well. The table then shows `none`, and in JSON and Python the row has `reliable: false` and a `reason` of `limit`, `weak` or `flat`; don't use its `lag_seconds`. `import` suggests a trim only from a reliable lag. The threshold can't rule out a chance match between two unrelated trajectories. Periodic signals can have ambiguous matches. The estimate alone does not identify the cause of a delay.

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

### ROS 2 live recorder node (`policydiff_ros`)

Record live ROS 2 topics directly to the streaming [`.pdrec.jsonl` / `.pdrec.jsonl.gz`](format.md#11-streaming-line-delimited-format-pdrecjsonl--pdrecjsonlgz) format without writing glue code. The package lives under `sdk/ros2/policydiff_ros/` as an `ament_python` package and keeps the base `policydiff` install dependency-free.

```bash
# Build in your ROS 2 workspace (tested on Jazzy)
mkdir -p ~/ros2_ws/src
ln -s /path/to/policydiff/sdk/ros2/policydiff_ros ~/ros2_ws/src/policydiff_ros
cd ~/ros2_ws && colcon build --packages-select policydiff_ros
source install/setup.bash

# Record immediately with autostart (default)
ros2 run policydiff_ros record \
    --state /joint_states:position \
    --action /cmd:data \
    --rate 50 \
    --task "Pick" --name "Hardware-A" \
    -o run.pdrec.jsonl

# Gzip-compressed streaming output (flushed with Z_SYNC_FLUSH)
ros2 run policydiff_ros record \
    --state /joint_states:position \
    --state /odom:pose.position \
    --action /cmd:data \
    --reward /reward:data \
    --rate 50 \
    -o run.pdrec.jsonl.gz
```

- **Field-spec syntax**. `--state` and `--action` are repeatable and reuse the same `topic` / `topic:field` syntax as [`ros2_mcap_topics`](#ros-2-mcap-topics) (for example `/joint_states:position`, `/odom:pose.position`, `/tf:ee_link.translation`, `/wrench:force`, `/cmd:data[0:2]`). Optional `--reward` records a scalar reward topic (such as `std_msgs/msg/Float64` or `Float32`, or a single-element `topic:field` spec).
- **Topic discovery and clock**. Message types are discovered automatically from the ROS graph (or supplied upfront via repeatable `--topic-type /topic=pkg/msg/Type`). Incoming messages are merged onto a fixed `1 / --rate` timer using latest-value hold; recording starts emitting frames once every state and action topic has published at least one valid message.
- **QoS**. Subscriptions default to `--qos-reliability best_effort`, which receives from both reliable and best-effort publishers (many camera and IMU drivers publish best-effort). Pass `--qos-reliability reliable` to require reliable delivery, and `--qos-depth N` to change the queue depth.
- **Start/stop services**. Pass `--no-autostart` (or `--wait-for-service`) to idle until triggered over `std_srvs/srv/Trigger`:

```bash
ros2 run policydiff_ros record \
    --state /joint_states:position \
    --action /cmd:data \
    --rate 50 --no-autostart -o run.pdrec.jsonl

# In another terminal:
ros2 service call /policydiff_recorder/start std_srvs/srv/Trigger "{}"
ros2 service call /policydiff_recorder/stop std_srvs/srv/Trigger "{}"
```

`~/stop` (or `Ctrl-C` / `--max-frames N`) flushes any pending frames, writes the trailing `summary` line, and closes the file so it is immediately ready for `policydiff convert`, `policydiff diff`, and `policydiff compare`.

- **Standalone Python core**. `policydiff_ros.recorder_core.TopicRecorder` has zero `rclpy` dependency, so it can be embedded in simulators or unit tests directly. When `policydiff` is installed in the same Python environment, it reuses `policydiff.ros_topics` and `policydiff.recorder.StreamingRun` directly.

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

MJX must be the same release as MuJoCo, so with the `sim` extra install `'.[sim,mjx]' mujoco-mjx==3.3.7`. For a plain MJX model without Playground, `policydiff.mjx.mjx_rollout(mj_model, policy, name, seeds, steps=..., substeps=...)` calls `policy(mjx_data, key)` for the control vector, starts from keyframe 0 (or qpos0), records no reward (so reward checks report the run as unscored) and uses `mj_model.opt.timestep * substeps` as the interval. `compare_playground` accepts any object with `reset(key)`, `step(state, action)`, `mj_model` and `dt`, and a state with `data`, `obs`, `reward` and `done`.

## ManiSkill (SAPIEN)

Record single or vectorized [ManiSkill](https://github.com/haosulab/ManiSkill) manipulation rollouts, including active joint positions and velocities, end-effector TCP pose, actions, rewards, optional RGB camera frames, and compiled URDF robot geometry for 3D replay.

```bash
python -m pip install '.[maniskill]'
# Add '.[urdf,sim]' (or mujoco) to compile and attach agent.urdf_path for 3D replay.
```

All ManiSkill, SAPIEN, PyTorch, NumPy, MuJoCo, and Pillow imports are lazy so the base `policydiff` install stays dependency-free.

### Single-environment and manual sampling

```python
from policydiff import save
from policydiff.adapters import (
    maniskill_attach_model,
    maniskill_sample,
    record_maniskill,
)

# Record a full rollout (derives dt = 1 / control_freq automatically):
run_a, dt = record_maniskill(
    env,
    baseline_policy,
    "Baseline",
    seed=42,
    steps=200,
    include_velocities=True,
    include_tcp=True,
    render_images=False,
    attach_model=True,
)
run_b, _ = record_maniskill(
    env,
    candidate_policy,
    "Candidate",
    seed=42,
    steps=200,
    attach_model=True,
)
save(
    "maniskill_pair.json.gz",
    run_a,
    run_b,
    dt=dt,
    seed=42,
    task="PickCube-v1",
    outcomes=(run_a.outcome, run_b.outcome),
)
```

For custom loops, call `maniskill_sample(run, env, action, reward=None, env_index=0, include_velocities=True, include_tcp=True, image=None, image_size=224)` to log one step directly, and `maniskill_attach_model(run, env, qpos_rows)` afterwards to attach `env.unwrapped.agent.urdf_path` and per-frame forward kinematics via `policydiff.geometry.attach_model`.

- **Signals**. State records active joint positions under each joint's name (`[j.name for j in robot.get_active_joints()]`), optional joint velocities (`<joint>_vel`), and optional TCP pose (`tcp_x`, `tcp_y`, `tcp_z`, `tcp_qw`, `tcp_qx`, `tcp_qy`, `tcp_qz`) from `agent.tcp.pose` for both batched `(N, 3)`/`(N, 4)` and unbatched `(3,)`/`(4,)` poses. Actions are recorded as `action_0`, `action_1`, ...
- **Timing and outcomes**. `dt` is derived from `1 / control_freq` by checking `env.unwrapped.control_freq`, `sim_config.control_freq`, and `agent.control_freq`. Episode outcome is `"Success"` when `info.get("success")` is truthy, else `"Terminated"` or `"Time limit"`.
- **Camera frames**. Pass `render_images=True` (with `image_size=224`, or `0` to disable) to embed downscaled RGB JPEG frames from `env.render()`.
- **URDF geometry**. `attach_model=True` resolves `env.unwrapped.agent.urdf_path` (string or `Path`), compiles it through MuJoCo, and attaches meshes and per-frame `motion` for the interactive 3D viewer.

### Batched / vectorized environments

```python
from policydiff import pair_runs, save_episodes
from policydiff.adapters import record_maniskill_batch

runs_a, dt = record_maniskill_batch(
    vec_env,
    baseline_policy,
    "Baseline",
    seeds=[10, 11, 12],
    steps=200,
    include_velocities=True,
    include_tcp=True,
    attach_model=True,
)
runs_b, _ = record_maniskill_batch(
    vec_env,
    candidate_policy,
    "Candidate",
    seeds=[10, 11, 12],
    steps=200,
    attach_model=True,
)
episodes = pair_runs(runs_a, runs_b, dt=dt, task="PickCube-v1")
save_episodes("maniskill_batch.json.gz", episodes)
```

`record_maniskill_batch` wraps `BatchedRecorder` so each environment freezes on its first completion (`"Success"`, `"Terminated"`, or `"Time limit"`), preventing post-reset frames from vectorized autoreset from contaminating earlier runs. Pass either a single name string or a list of per-env names matching `seeds`.

## PyBullet and Genesis

Both PyBullet and Genesis load URDF and MJCF robot descriptions directly, so PolicyDiff can record joint trajectories and attach compiled 3D geometry for side-by-side WebGL replay via `policydiff.geometry.attach_model` (lazy-importing `mujoco` and optional mesh tools). All helpers live in `policydiff.simulators` and are re-exported from `policydiff.adapters`.

```bash
python -m pip install '.[pybullet]'   # PyBullet + NumPy
python -m pip install '.[genesis]'    # Genesis + NumPy
python -m pip install '.[sim,urdf]'   # optional: compile URDF/MJCF for 3D replay
```

### PyBullet

- `pybullet_sample(run, client, body_id, action, reward=None, *, joint_indices=None, include_velocities=True, include_base=False, image=None, image_size=224)` inspects `getNumJoints` / `getJointInfo`, filters out `JOINT_FIXED` joints (decoding `bytes` names as UTF-8), reads `getJointStates` (and optional `getBasePositionAndOrientation`), logs `action_0, ...`, and optionally downscales RGB/RGBA `getCameraImage` frames to JPEG (set `image_size=0` to disable).
- `record_pybullet(client, body_id, step_fn, predict, name, seed=0, *, steps=200, obs_fn=None, model_path=None, joint_indices=None, include_velocities=True, include_base=False, camera=None, image_size=224, attach_model=False, dt=None, source="PyBullet")` reads `dt` from `client.getPhysicsEngineParameters()["fixedTimeStep"]` (override with `dt=...`), calls `step_fn(action)` returning `(obs, reward, done[, info])` or `(obs, reward, terminated, truncated, info)`, optionally captures camera images per step, and sets `run.dt` and `run.outcome`. On every step `predict` receives `obs_fn(client, body_id)` when given, otherwise the recorded joint state values; the observation returned by `step_fn` is ignored.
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

- `genesis_sample(run, entity, action, reward=None, *, env_index=None, include_velocities=True, image=None, image_size=224)` reads `entity.get_dofs_position()` and optional `entity.get_dofs_velocity()` for Python lists, NumPy arrays, or PyTorch-like tensors (`.detach().cpu().tolist()`). It maps DOFs to non-fixed joint names from `entity.joints` and supports both unbatched 1D `(n_dofs,)` and batched 2D `(n_envs, n_dofs)` tensors via `env_index`.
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
