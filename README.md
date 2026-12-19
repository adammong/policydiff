# PolicyDiff

Compare paired robot recordings locally. The default demo includes six seeded SAC vs TD3 simulations. The viewer and recorder need Python 3.10+ and no external runtime dependencies.

## Demo

### π0.5 vs SmolVLA on a real SO-101 arm

Both policies pick up the purple cube and place it in the wire basket. Watch the wrist cameras side by side, compare gripper movements with `policydiff diff --milestones`, and see the viewer align the first close at 5.57 s for π0.5 and 8.33 s for SmolVLA.

[![Watch π0.5 and SmolVLA move a purple cube with an SO-101 arm, with wrist cameras and gripper traces](walkthrough/so101/preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/so101/pi05-vs-smolvla.mp4)

[Watch the 66-second walkthrough (MP4)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/so101/pi05-vs-smolvla.mp4) · [Footage and data sources](walkthrough/so101/SOURCES.md)

These are two independently recorded trials with different starting positions. The timing comparison applies to these trials only.

### SAC vs TD3 in MuJoCo Hopper

Watch SAC and TD3 hop side by side on seed 42. **Peak Δ** jumps to the largest gap in torso height. **Overlay** shows where the robots diverge, and **Same input** compares the actions both policies predict from SAC’s observations.

[![PolicyDiff replay comparing SAC and TD3 in MuJoCo Hopper](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.gif)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4)

[Watch the full 17-second demo (MP4)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4)

## Interactive comparison

Run `policydiff` or `policydiff compare` after installation for the dark 3D Hopper replay. Drag to orbit, scroll to zoom, and scrub the signal chart to move both recordings. **Peak gap** jumps to the largest absolute difference in the selected signal over the shared frames. **Inspect** shows frame values.

```bash
policydiff compare
policydiff compare pair.json
policydiff compare baseline.json candidate.json
policydiff compare pair.json --html review.html
```

Use **Add signal** to stack independently scaled charts. Scrub any chart to move all cursors. Switching the primary signal keeps the current frame. Selecting a stacked signal swaps it with the primary one. Changing episodes clears the stack.

**First divergence** finds the earliest stretch where the primary signal’s absolute gap exceeds the threshold continuously for the chosen duration. The default is 0.1 in the signal’s units for 100 ms. Each shared sample counts for one recording interval. Set duration to zero to include isolated spikes. On Hopper seed 42, the default settings jump to 1.464 s, before the height gap peaks at 2.416 s.

On recordings with detected gripper events, the viewer starts at the first close in the baseline, or the candidate if only it closes. Choose **Gripper events** to jump to a threshold crossing. A close indicates a signal drop, not confirmed contact. Other recordings start at the peak gap in the first signal.

The first run is the baseline. Episodes are ordered by candidate return minus baseline return, lowest first. Two input files must each contain single-run recordings with matching task and seed. The viewer replays saved data locally and does not execute policies. Generic recordings show camera frames or signal values. Recordings with robot models or skeletons open in the existing viewer, which also remains available via `policydiff serve`.

The Python package includes the compiled frontend. To rebuild after editing the React source, run `npm ci` and `npm run build` in `frontend/`, then rebuild the wheel. Include the generated JS, CSS and license notices with source changes.

## Install and launch

Once published on PyPI, run it directly or install it as an isolated CLI tool:

```bash
uvx policydiff
pipx install policydiff
```

From a source checkout, run these commands in a virtual environment.

```bash
python -m pip install .
policydiff
```

Alternatively install a built wheel with `python -m pip install policydiff-*.whl`. Run `python -m policydiff` if the scripts folder is outside PATH. The viewer opens http://127.0.0.1:8765/. Use **Classic viewer** from the default demo for file import, evaluation summaries and the UR5e demo. Use Ctrl+C to quit.

```bash
policydiff serve pair.json --no-browser --port 8765
policydiff export comparison.html --file pair.json
policydiff export comparison.html --file pair.json --no-demos
policydiff export-site site_dir pair.json
policydiff check pair.json --tolerance 5
```

Exports embed both the demos and the requested data by default; pass `--no-demos` to omit the bundled demos, or use `export-site` to write split static assets with lazy-loaded `arm.json.gz`. Keep exports private when recordings are sensitive. The check command prints paired B minus A returns and duration differences. It exits 1 if any B return drops more than the tolerance in absolute reward units, 0 on pass and 2 for an input error. The demo has one lower return at seed 7. This is a screening threshold, not a significance test. Logs without rewards default to zero and cannot establish a reward regression.

## 3D playback and joint heatmaps

[![UR5e arm replay with per-joint differences and aligned heatmap strips](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4)

[Watch the arm walkthrough](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4) or run `policydiff serve --arm`. Switch between Hopper and UR5e in the viewer. Both demos run offline in the base install. The UR5e example compares a nominal controller with a scripted 180 ms delay in MuJoCo. Hopper uses the trained SAC and TD3 checkpoints.

1. Drag either view to orbit both cameras, scroll to zoom, and double-click to reset. **Overlay** shows A solid and B translucent in world coordinates. Disable **Joint heatmap** for original material colors in split view.
2. Click a link to inspect its joint in the chart when its name matches a signal. Drag across a heat strip to scrub or use the peak button to seek the earliest maximum. For example, the arm's elbow peaks at 3.280 seconds.
3. Choose joint position or executed action. Hopper also offers same-input predictions. Motion always shows the original runs. Heat is the absolute A/B difference at each matching sample, using raw joint coordinates without angle wrapping. Blue is zero and red is the maximum over all displayed joints **of that unit** across the shared interval. Colors are relative within an episode. Values outside the overlap are unavailable. Fixed descendants inherit the nearest mapped joint's color. On multi-joint bodies, color represents the largest normalized difference.
4. Use `policydiff export arm.html --arm` to share a standalone viewer. Rendering needs WebGL 2. Without it, signal strips remain available alongside the fallback view.

### Attach your own robot

Install `python -m pip install '.[sim]'` in the checkout. For a generic recording whose state columns match the model's scalar joint names, use:

```bash
policydiff serve pair.json --model robot.urdf
policydiff export replay.html --file pair.json --model robot.xml --action-unit rad
```

Provide radians for hinges and meters for slides. Only specify an action unit for commands in one common unit with exact joint names. For free joints, ball joints, or custom state ordering, attach poses in Python before saving.

```python
from policydiff import attach_model, save

# a and b are populated Run objects. Each qpos array has shape (frames, model.nq).
attach_model(a, "robot.xml", qpos_a)
attach_model(b, "robot.xml", qpos_b)
save("pair.json", a, b, dt=0.02, task="Reach")
```

The exporter accepts local URDF, xacro, Gazebo SDF (`.sdf`), MJCF or a compiled MjModel. It embeds triangle geometry, primitive shapes, colors and body transforms. Visual-only geometry is preferred per body. Pass `groups=[2]` for models that use group 2 for visuals. Free and ball joints animate but have no scalar heat strip. World scenery, textures, deformable objects and physics simulation in the browser are outside this viewer. Exports include robot geometry, so check permissions before sharing.

#### ROS and Gazebo descriptions: xacro, SDF, package://, model:// and Collada meshes

Install `python -m pip install '.[sim,urdf]'` to load robot descriptions straight from a ROS package or Gazebo model folder, without a ROS or Gazebo install.

```bash
policydiff serve pair.json --model ur_description/urdf/ur.urdf.xacro \
    --xacro-arg ur_type:=ur5e --xacro-arg name:=ur
policydiff serve pair.json --model robot.urdf --package my_robot=~/ws/src/my_robot
policydiff serve pair.json --model my_robot/model.sdf --package my_robot=~/models/my_robot
```

- **xacro**. Files ending in `.xacro` are expanded first. Pass arguments with repeated `--xacro-arg name:=value`, or `xacro_args={"ur_type": "ur5e"}` in Python. `$(find pkg)` uses the same package lookup as mesh URIs.
- **Gazebo SDF**. Standalone `.sdf` `<model>` files are converted to URDF (links, poses including `relative_to`, inertials, box/cylinder/capsule/sphere/mesh visuals, diffuse colors, and `revolute`, `continuous`, `prismatic`, `fixed`, `ball`, and `universal` joints) and then flow through the mesh pipeline. `<world>` files are rejected and `<plugin>` tags are ignored.
- **Mesh URIs**. `package://pkg/...` resolves from `--package pkg=DIR` (`packages={"pkg": DIR}` in Python), then a `package.xml` named `pkg` in a folder above the description or next to one of those folders, then `ROS_PACKAGE_PATH`, then `AMENT_PREFIX_PATH/share/pkg`. `model://name/...` resolves from `--package name=DIR`, then a local `model.config` in a folder above the description or next to one of those folders, then `GZ_SIM_RESOURCE_PATH`, `IGN_GAZEBO_RESOURCE_PATH`, and `GAZEBO_MODEL_PATH`. `file://` URIs and absolute paths load as given. Remote URLs are rejected.
- **Collada and other formats**. MuJoCo reads STL, OBJ and MSH directly. Other meshes, including `.dae`, are converted to OBJ with trimesh while loading. Collada files are scaled by their `<unit meter>` and rotated from their `<up_axis>` (Y up by default) to Z up, matching RViz. A Collada visual with several materials becomes one part per color, so a UR arm keeps its blue caps. An explicit URDF `<material>` wins over embedded colors when the mesh has a single color. Textures are not carried over.
- **Inertia**. Only kinematics are used. Links without `<inertial>` get a tiny placeholder mass so visual-only descriptions compile. Set `boundmass` or `boundinertia` in a `<mujoco><compiler>` block to override.

Use `policydiff.load_model(path, packages=..., xacro_args=...)` to get the MjModel once and pass it to `attach_model` for every run.

## Compare policies

Try the bundled recordings without installing a simulator.

```bash
policydiff diff --stat
policydiff diff --failures-only --actions
policydiff diff --same-input --observations --visual
policydiff diff --actions --same-input --observations --html report.html
policydiff diff --html report.html --no-demos
policydiff doctor
```

Reports embed the built-in demos by default; pass `--no-demos` to keep HTML diff reports small. Every trace-taking command accepts `.json.gz` as well as `.json`.

Open **Comparison report** and choose seed 42. In the observations table, click **Jump to 2.416 s** on the height row. The recorded torso heights differ by 0.624 m there. Switch to **Same input** to compare predictions on SAC's observations. The scenes always show the original rollouts.

- **Actions** compares commands on each run's own trajectory. **Observations** compares recorded states. In Hopper this uses the 11 policy inputs, excluding horizontal position and clipping velocities to ±10. Both comparisons stop at the shorter run. Returns and step counts use full episodes.
- **Same input** uses saved alternate predictions on A's frames. This requires the paired Hopper format. The tool refuses to infer these predictions from separate recordings.
- **Peak** is the earliest largest absolute difference. MAE and RMSE use the original signal units. Correlation is undefined for constant inputs. Use `--frequency` with the analysis extra for the dominant non-DC FFT bin in Hz after mean removal and Hann windowing. Treat short, irregular and nonstationary signals with care.
- **Failures only** filters for lower B returns. On seed 7 B scores 4.09 points less even though both policies reach the time limit. This flag measures reward regression, not task failure. Use `--json` for scripts. The diff command exits 0 on a successful comparison even when differences exist.

### Files and training directories

```bash
policydiff diff pair.json
policydiff diff examples/baseline examples/candidate --config
policydiff diff run_a run_b --json
policydiff doctor run_a --deployment deployment.json --robot robot.urdf
python -m pip install '.[weights,yaml,analysis]'
policydiff diff baseline.pt candidate.pt --weights
```

Supply one paired recording or two single-run recordings. To save one side, call `policydiff.save_run("run_a/trace.json", a, dt=0.02, seed=42, task="Reach")` after creating the folder. Supply the same task, seed, time origin, units, signal order and sample interval on both sides. Lists of episodes pair by task and seed. Duplicate or unmatched keys are rejected.

Directory discovery looks at the top level for one recording (trace.json, episodes.json or results.json), one configuration (config, params or args with JSON or YAML extension) and one checkpoint. Specify a section or explicit files to resolve ambiguity. Config paths use JSON Pointer syntax. Lists are compared as whole values. Reports may include private settings, so review them before sharing.

Weight comparisons support NumPy NPZ, Safetensors, PyTorch tensor dictionaries (.pt or .pth), TorchScript archives with `--allow-torchscript` (see [TorchScript policies](#torchscript-policies) below), SB3 ZIP archives containing policy.pth, ONNX models, Flax msgpack files and Orbax checkpoint folders (see JAX checkpoints below). Only compare trusted files. PyTorch uses weights_only mode by default. L2 distance, baseline-relative distance and cosine similarity apply to identically named and shaped tensors. A zero denominator gives null. Matching names alone cannot establish shared training lineage.

Doctor validates trace structure and finite values, checks supplied top-level control_hz, action_dim, observation_dim, joint_names and units where available, and scans checkpoint tensors. The URDF check assumes one command per movable non-mimic joint in document order. Omit this check for custom mappings. A pass covers the supplied metadata only. It cannot establish hardware readiness or infer preprocessing from weights.

### ONNX policies

```bash
python -m pip install '.[onnx]'
policydiff diff walking/policy.onnx sitstand/policy.onnx
policydiff diff a.onnx b.onnx --interface
policydiff doctor policy_dir --deployment deployment.json
```

Two ONNX models get an **Interface** section in addition to weights. It compares input and output tensor names, dtypes and shapes by position, opset versions, the producer, and every metadata property. Metadata values that hold JSON are compared key by key, so a changed `contract/rate_hz` shows up on its own line. Use `--interface` to skip tensor statistics. Weights cover graph initializers and Constant node values, which include gains baked into wrapper policies. Scalars and empty tensors are kept when numeric. Doctor lists the model's inputs and outputs and reports when `observation_dim` or `action_dim` disagrees with the last axis of a single input or output. `diff` and `doctor` parse the graph without executing it.

Matching shapes do not guarantee matching meaning. Two policies with the same 61-wide input can still read a slot differently, which only shows up if the exporter wrote that into metadata.

To execute exported ONNX policies in Python with deterministic single-threaded CPU inference (ONNX Runtime `CPUExecutionProvider`, `ORT_SEQUENTIAL`, one intra/inter-op thread), use `OnnxRunner` (or `onnx_runner`) and `onnx_same_input`:

```python
from policydiff import OnnxRunner, onnx_same_input, record_gym, save

runner_a = OnnxRunner("a.onnx")
runner_b = OnnxRunner("b.onnx", input_name="obs", output_name="actions")

a = record_gym(env, runner_a, "Policy A", seed=42)
b = record_gym(env, runner_b, "Policy B", seed=42)
save("pair.json", a, b, dt=0.02, task="Walk")

# Evaluate policy B on policy A's recorded observations for same-input comparison.
b_on_a = onnx_same_input("b.onnx", a)
```

`OnnxRunner` reads explicit input and output names, dtypes, and shapes via `onnx_interface` (requiring `input_name`/`output_name` when a graph exposes multiple inputs or outputs), casts observations to the model's expected dtype (`FLOAT` to `float32`, `DOUBLE` to `float64`, etc.), and converts 1D `(obs_dim,)` observations to batched `(1, obs_dim)` inputs automatically while returning 1D action arrays compatible with `record_gym`. Only run trusted ONNX models.

### TorchScript policies

PyTorch 2.16 removed the TorchScript loader. Use the dedicated extra for a compatible PyTorch version.

```bash
python -m pip install '.[torchscript]'
policydiff diff baseline/policy.pt candidate/policy.pt --weights --allow-torchscript
policydiff doctor candidate/policy.pt --allow-torchscript
```

Isaac Lab, `legged_gym` and RSL-RL export `policy.pt` as a TorchScript archive. Because `torch.jit.load` loads executable code, PolicyDiff detects TorchScript archives without executing them and refuses them by default. Pass `--allow-torchscript` on the CLI (or `allow_torchscript=True` in Python) only for exports you trust. Parameters and buffers are read from `state_dict()` on CPU and compared alongside other checkpoint formats.

To run a trusted TorchScript export directly as a policy on CPU under `torch.no_grad()`, use `torchscript_runner` (or `TorchScriptRunner`) from `policydiff.adapters`. Call `reset()` before each episode for recurrent modules that export `reset()` or `reset_memory()`:

```python
from policydiff import record_gym, save
from policydiff.adapters import torchscript_runner

a = torchscript_runner("baseline/policy.pt", allow_torchscript=True)
b = torchscript_runner("candidate/policy.pt", allow_torchscript=True)
a.reset()
run_a = record_gym(env, a, "Baseline", seed=42)
b.reset()
run_b = record_gym(env, b, "Candidate", seed=42)
save("pair.json", run_a, run_b, dt=0.02)
```

### JAX checkpoints

```bash
python -m pip install '.[jax]'
policydiff diff params_a.msgpack params_b.msgpack
policydiff diff run_a/checkpoints/000000500000 run_b/checkpoints/000000500000
```

- **Flax msgpack** files from `flax.serialization.to_bytes` are decoded without Flax or JAX. Chunked large arrays and bfloat16 tensors are supported. bfloat16 values compare as float32.
- **Orbax** checkpoint folders are restored on the CPU as NumPy arrays. Pass one step folder, or a run folder that holds exactly one step.
- **Brax and MuJoCo Playground** checkpoints store (normalizer, policy, value) parameters. When the folder has `ppo_network_config.json` (or the SAC and BC equivalents), tensors are named `normalizer/...`, `policy/params/hidden_0/kernel` and so on, and the network config is diffed as the configuration. Otherwise tuple positions are numbered.
- Tensor names join PyTree keys with `/`. Python scalars such as step counters are skipped.
- **Pickles are refused**. Brax `save_params` and many training scripts write raw pickles, which can run code when loaded. Files ending in `.pkl` or `.pickle`, and extensionless files that start with a pickle header, fail with a message. Re-save them as msgpack or Orbax first.

### Behavioral tests

```bash
policydiff test examples/suite.json
policydiff test examples/suite.json pair.json --json
```

The sample suite intentionally fails five of 18 checks on the bundled data. The example 0.5 m height threshold is exceeded on five seeds. Define a JSON or YAML tests list with inclusive min and/or max bounds. Episode metrics include B's return, duration in seconds and return_delta (B minus A). Signal metrics combine actions, observations or same_input with mae, rmse or peak using a dot, plus a signal name. Use the exact names shown by diff. Exit codes are 0 for pass, 1 for failed checks and 2 for invalid suites or inputs.

## Investigate a failure

1. Start on seed 42. Press **Peak Δ** on Torso height. At step 302 (2.416 s) SAC is at 0.709 m and TD3 at 1.333 m. SAC terminates on the next transition. Step times are pre-action, so the last recorded pose precedes the terminal state by 8 ms.
2. Select **Overlay** to lock both robots to world coordinates. The two panels in split mode track each torso independently. Paths trace torso centers. The drawings use measured capsule endpoints with decorative shading and a perspective grid.
3. Compare **Actions** with **Same input**. Actions shows executed controls on each independent rollout. Same input shows deterministic predictions of both actors on A’s observation at each step. The scenes always show the original rollouts. Select Hip action and press **Peak Δ** again. Large differences identify moments to investigate and do not establish causality.
4. Click a graph to seek, or use Space and the arrow keys. The gold marker denotes maximum absolute difference for the current signal on matching samples. The timeline includes the longer run. Ended runs hold their final pose and have no further signal values. Choose **Evaluations** to compare seed 7 where both survive 1,000 steps.

## Bring your own data

Use the Python SDK for synchronized, fixed-rate logs. For example, inside a loop over two existing recordings, create a Run for each recording, then call log once per timestamp.

```python
from policydiff import Run, save

def capture(name, source, samples):
    run = Run(name, source)
    for s in samples:
        run.log({'Joint 1 (rad)':float(s['q'][0])},
                {'Motor 1 (Nm)':float(s['torque'][0])},
                reward=s.get('reward', 0), jpeg=s.get('jpeg_bytes'))
    return run

a = capture('Baseline', 'Simulation', sim_samples)
b = capture('Candidate', 'Hardware', robot_samples)
save('pair.json', a, b, dt=0.02, task='Arm reach')
```

In the classic viewer (`policydiff serve`), choose **Import**, drop a `.json` or `.json.gz` file onto the viewer, or open `?url=https://...` for a CORS-enabled recording URL (such as Hugging Face `resolve/` or GitHub raw). Files are processed in your browser and never uploaded. Supply at least two frames per run. Use identical signal names, ordering, units, frames of reference, time origin and sampling intervals. Align different clocks and sample rates before recording. JPEG bytes are optional. Without images, each panel displays the selected signal. When runs were recorded independently, as with real-robot evaluations, pick **Sync: motion start** to line up the moment each run first leaves its starting pose and skip the later run's leading idle, **Sync: milestones** to line up task events such as grasp and release, or **Sync: phase (DTW)** to match corresponding phases with dynamic time warping when one run is faster. The chart and frame inspector then compare matched samples, the clock shows each run's own time, and Peak Δ reflects the alignment. Phase sync can match genuinely different motions to each other, so treat it as a viewing aid rather than evidence. Sync is available for imported recordings without a 3D model.

### Milestones

When policies behave differently, compare task milestones instead of poses. The **Milestones** panel under the playback bar detects switches in a two-level signal, by default the first signal whose name contains grip, claw or finger. Events are named by direction: for gripper signals a drop is **Close** and a rise is **Open**, assuming lower values are more closed as on SO-100/101 arms; other signals use Fall and Rise. Runs may start with the gripper open or closed. Thresholds use hysteresis around the midpoint of both runs' 5th to 95th percentile range, and a switch must last 0.3 s, so brief chatter is ignored. Pick any other state or action signal from the panel's menu.

Each run's events appear on its own lane, positioned when that run reached them; click one to jump there. Events pair in order by direction, skipping an unmatched leading event such as one run opening a closed gripper before the other's first close. Extra events, such as re-grasps, and events one run never reaches are listed rather than forced into a match. The table gives each run's time per segment from motion start to the first milestone, between milestones and to the end. **Sync: milestones** plays both runs in real time between matched events, and the run that arrives first waits, shown as "Waiting at Close 1" on its panel.

```bash
policydiff diff pair.json --milestones
policydiff diff pair.json --milestone-signal action:gripper --json
```

The CLI reports the same events and segment timings. Milestones describe when a signal switched, not whether the grasp succeeded: a gripper that closes on nothing still counts. A gripper that holds an object part-way closed can sit near the threshold, so check the lanes against the camera when timings look off. Start with short clips since images are embedded in JSON.

Writing recordings from another language or custom logger? See the [recording format specification](docs/format.md) and its [JSON Schema](docs/format.schema.json) (with conformance fixtures under `tests/fixtures/format/`).

### Common policy runner interface

To roll out and compare policies from any framework (SB3, ONNX, TorchScript, JAX, LeRobot, or custom code) through one interface, implement `PolicyRunner` (`reset(seed=None)` and `predict(obs) -> action`) or pass a plain `predict(obs)` callable:

```python
from policydiff import CallableRunner, SB3Runner, evaluate_runners, same_input_actions

runner_a = SB3Runner.load("baseline.zip", "ppo")
runner_b = CallableRunner(my_predict, reset_fn=my_reset, name="Candidate")

episodes = evaluate_runners(
    env,
    runner_a,
    runner_b,
    seeds=[0, 1, 2],
    steps=500,
    task="Reach",
    same_input=True,
    output="pair.json",
)
alt_actions = same_input_actions(runner_b, recorded_observations, seed=0)
```

`record_gym(env, policy, name, seed)` accepts either a `PolicyRunner` (calling `reset` at episode start) or a plain callable. With `same_input=True`, `evaluate_runners` also records B's counterfactual predictions on A's observations so `policydiff diff pair.json --same-input` works on generic recordings. `HopperActorRunner("sac")` wraps the bundled Hopper actors behind the same protocol.

### CSV and Parquet logs

Convert generic CSV/TSV logs with zero extra dependencies, or Parquet logs with `python -m pip install '.[logs]'`. Map columns by exact name, comma-separated list, or `fnmatch` glob (`q_*`, `cmd_*`):

```bash
policydiff tabular run_a.csv run_b.csv pair.json \
    --time t --state 'q_*' --action 'cmd_*' --reward reward \
    --episode episode --seed seed --dt 0.02
policydiff tabular run_a.parquet run_a.json \
    --time t --state q_hip,q_knee --action 'cmd_*' --resample-irregular
```

- **Grouping and pairing**. Pass one input plus an output JSON (or `-o/--output`) to write a single-run trace for `policydiff diff run_a.json run_b.json`, or pass two inputs plus an output JSON to write a paired file directly. End the output path in `.json.gz` to gzip it automatically. `--episode` groups rows into separate episodes and `--seed` attaches each episode's integer seed.
- **Irregular timestamps**. Without `--dt` or `--resample-irregular`, timestamps must be regular (checked by `interval()`). Passing `--dt` resamples onto that exact uniform step; `--resample-irregular` resamples irregular logs onto their median step. Continuous state and reward signals use linear interpolation while action commands use zero-order hold.
- **Python API**. Import `tabular`, `csv_log`, `parquet_log`, and `resample_samples` from `policydiff.adapters`:

```python
from policydiff.adapters import csv_log, parquet_log, tabular

run, dt = csv_log("run.csv", time="t", state="q_*", action="cmd_*", dt=0.02)
episodes = parquet_log(
    "rollouts.parquet",
    time="t",
    state="q_*",
    action="cmd_*",
    reward="reward",
    episode="episode",
    seed="seed",
)
```

### Batched and vectorized environments

Record parallel rollouts with `BatchedRecorder` or `record_vector_gym`, then pair both policies by seed with `pair_runs` and write them with `save_episodes`. Each environment index freezes on its first `done` or `truncated` step so post-reset frames from autoreset do not contaminate that episode.

```python
import gymnasium as gym
from policydiff import pair_runs, record_vector_gym, save_episodes

seeds = [0, 1, 2, 3]
env = gym.vector.SyncVectorEnv([lambda: gym.make("Pendulum-v1") for _ in seeds])
runs_a = record_vector_gym(env, predict_a, "Baseline", seeds, steps=200)
runs_b = record_vector_gym(env, predict_b, "Candidate", seeds, steps=200)
env.close()

episodes = pair_runs(runs_a, runs_b, dt=0.05, task="Pendulum")
save_episodes("pair.json", episodes)
```

For custom batched simulators (Isaac Lab, ManiSkill, or your own tensor loop), drive `BatchedRecorder` directly:

```python
from policydiff import BatchedRecorder, pair_runs, save_episodes

rec = BatchedRecorder(
    "Baseline",
    seeds=[0, 1, 2, 3],
    state_names=["Joint 1 (rad)", "Joint 2 (rad)"],
    action_names=["Torque 1 (Nm)", "Torque 2 (Nm)"],
)
for _ in range(steps):
    if rec.all_done:
        break
    rec.log(states, actions, rewards, dones=terminated, truncated=time_outs)
# rec.runs is {seed: Run}; rec.outcomes is {seed: "Terminated" | "Time limit" | "Recorded"}.
```

`record_vector_gym` returns `{seed: Run}` with each run's `outcome` set (`Terminated`, `Time limit`, or `Recorded`) and handles Gymnasium 1.x autoreset (`NextStep` and `SameStep`) cleanly. `pair_runs` pairs two `{seed: Run}` dicts (or lists of `(seed, Run)` pairs) in sorted seed order, validates matching seeds and schemas, and carries over per-run outcomes by default (or accepts explicit `outcomes`).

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
- **Isaac Lab**. Call `policydiff.adapters.isaac_sample(run, env, actions, index=0)` for one environment or `policydiff.adapters.isaac_batch_sample(recorder, env, actions, rewards=..., dones=..., robot='robot')` with a `BatchedRecorder` before stepping a batched scene with a robot articulation. Pass `indices=...` to record a subset of environments. These hooks expect `joint_names` and `joint_pos` and have not been verified on an Isaac installation. For exported policies, see [TorchScript policies](#torchscript-policies).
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

## Development

Run `python -m unittest discover -s tests -v` from the repository root. Tests for optional integrations skip when their dependencies are absent.

Browser tests require Playwright and Chromium. Run these after installing the package.

```bash
python tests/browser/test_compare_browser.py
python tests/browser/test_report_browser.py
python tests/browser/test_sync_browser.py
```

With the default demo running on port 8765, run `python tests/browser/test_browser.py` and `python tests/browser/test_mesh_browser.py`.

Build a wheel with `python -m pip wheel . --no-deps -w dist`.

The bundled data was generated with Gymnasium 1.2.2, NumPy 2.5.5 and MuJoCo 3.3.7. The evaluate command downloads the two public archives in [SOURCES.md](docs/SOURCES.md) unless sac.zip and td3.zip exist locally. It verifies their hashes and reads specific raw actor tensors into NumPy. Each actor uses two ReLU layers and a tanh output. SAC uses the deterministic mean. No pickle is executed by this command.

- Public Hopper-v3 policies were evaluated in Gymnasium Hopper-v4 with default reset noise, dt 0.008 s and 1,000-step horizon. The six seeds are illustrative. These results are specific to the simulator version and inference implementation. Floating-point differences can change trajectories.
- Each Hopper frame contains 6 qpos, 6 qvel, 3 executed actions, 3 alternate predictions on this observation, 16 coordinates (two x,z endpoints each for torso, thigh, shin and foot), and transition reward. A null alternate prediction disables same-input mode on A. Episode score is the undiscounted sum of rewards.
