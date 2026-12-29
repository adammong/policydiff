[PolicyDiff](../README.md) / [Guides](../README.md#guides)

# Compare policies and test for regressions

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
- **Same input** uses saved alternate predictions on A's frames. The Hopper demo includes these predictions. For generic recordings, save them in `same_input` or `runs[0].alt_actions` as described in the [recording format](format.md). Separate trajectory logs alone cannot supply them.
- **Peak** is the earliest largest absolute difference. MAE and RMSE use the original signal units. Correlation is undefined for constant inputs. Use `--frequency` with the analysis extra for the dominant non-DC FFT bin in Hz after mean removal and Hann windowing. Treat short, irregular and nonstationary signals with care.
- **Failures only** filters for lower B returns. On seed 7 B scores 4.09 points less even though both policies reach the time limit. This flag measures reward regression, not task failure. Use `--json` for scripts. The diff command exits 0 on a successful comparison even when differences exist.

## Files and training directories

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

## ONNX policies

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

A policy with memory, such as an LSTM, passes its memory in and out on every step. Name each memory input and the output that feeds it:

```python
runner = OnnxRunner("walk.onnx", state={"h_in": "h_out", "c_in": "c_out"})
b_on_a = onnx_same_input(runner, a)
```

Memory starts at zero, and `reset()` clears it. `record_gym` and `onnx_same_input` do that for you.

## TorchScript policies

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

## JAX checkpoints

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

## Find success flips across a benchmark

`policydiff scan` reads many paired files or directories and classifies each episode by which policy succeeded. It prints success rates per suite, task or directory, then lists every **flip**: an episode only one policy solved. For each flip it reports when the winner succeeded, the first state signal where the runs diverge, and the first gripper switch in each run.

```bash
policydiff scan runs/ --group task
policydiff scan runs/ --extract flips.json --csv episodes.csv
policydiff compare flips.json
```

Success comes from the run outcome (`Success at step N` and `No success in N steps`, as written by `policydiff vla`). `Time limit` and `Terminated` only say how an episode ended, so those runs are unknown and left out of the rates. Pass `--success-score` to count them as successful when their total reward reaches that value. A divergence is a gap of more than `--fraction` (default 0.1) of the signal's range that lasts `--hold` seconds (default 0.2). `--extract` writes only the flip episodes, as one paired file for the viewer. See [benchmarks/](../benchmarks/README.md) for a LIBERO sweep that produces these files.

## Find commands a policy ignores

`policydiff response` plots what each policy does for each command it is given. Record paired episodes that each hold a different constant command, with the command and the matching measurement as state signals in the same unit.

```bash
policydiff response turning.json.gz --command "command turn (rad/s)" --measured "turn rate (rad/s)"
policydiff response runs/ --command "command vx (m/s)" --measured "vx (m/s)" --html response.html
```

Each run gives one point: the average measurement after its last command has been held for `--settle` seconds (default 1). A run responds when it reaches `--responds` of the command (default 0.25) in the right direction. A policy responds from the smallest command that at least half its runs respond to. Runs with a failed outcome, such as `Failed: fell at step 90`, are counted but left out of the averages. The [Microduck example](../examples/microduck/README.md) records a full sweep.

## Behavioral tests

```bash
policydiff test examples/suite.json --demo
policydiff test examples/suite.json pair.json --json
```

Pass a recording, or `--demo` for the bundled data. `test` and `check` exit 2 without one, so an unset path in CI cannot pass. The sample suite intentionally fails five of 18 checks on the demo. The example 0.5 m height threshold is exceeded on five seeds. Define a JSON or YAML tests list with inclusive min and/or max bounds. Episode metrics include B's return, duration in seconds and return_delta (B minus A). Signal metrics combine actions, observations or same_input with mae, rmse or peak using a dot, plus a signal name. Use the exact names shown by diff. Exit codes are 0 for pass, 1 for failed checks and 2 for invalid suites or inputs. Return and return_delta checks on episodes recorded without rewards are reported as UNSCORED rather than passing, and exit 2 when nothing else failed.

## Track regressions across revisions

Record single-run or paired evaluations (`.json` or `.json.gz`) against a commit SHA, checkpoint ID, or run label in a persistent JSON history store:

```bash
policydiff track add eval_000.json --store history.json --revision ckpt-000 --kind checkpoint --label "Initial policy"
policydiff track add eval_010.json --store history.json --revision ckpt-010 --kind checkpoint --meta step=10000
policydiff track report --store history.json --return-drop 5 --duration-drop 0.5 --signal-gap 0.25
policydiff track report --store history.json --baseline ckpt-000 --return-drop 5 --html timeline.html --replay-dir replays/
policydiff track report --store history.json --return-drop 5 --json --fail-on-breach --fail-on-missing
```

- **Matched coverage**: Episodes are matched by `(task, seed)` chronologically against the earliest revision (or `--baseline ID`). Dropped baseline episodes are flagged as `missing_seeds` with per-revision coverage ratios, and new episodes introduced later are listed under `added_seeds`.
- **First observed breach**: Threshold checks (`--return-drop`, `--duration-drop`, `--signal-gap`, optionally narrowed with `--signals`) report the *first* revision that breaches each `(task, seed)` episode rather than only the latest. Recordings marked with `has_rewards: false` are shown as unscored and never trigger fake zero-return breaches.
- **Replays**: Each breach includes a runnable `policydiff compare ...` command. When `--html` is set, standalone Compare HTML replays are generated in `--replay-dir` (or `<report_stem>_replays/`) and linked directly from `timeline.html`.
- **Exit codes**: `0` on success, `1` when `--fail-on-breach` sees a breach or `--fail-on-missing` sees missing coverage, and `2` on invalid inputs or duplicate revision IDs.

In Python, use `RevisionTracker` and `compare_revisions`:

```python
from policydiff import RevisionTracker, compare_revisions

tracker = RevisionTracker("history.json")
tracker.add("eval_000.json", "ckpt-000", kind="checkpoint", label="Baseline")
tracker.add("eval_010.json", "ckpt-010", kind="checkpoint", metadata={"step": 10000})

report = tracker.report(return_drop=5.0, duration_drop=0.5, signal_gap=0.25)
# Or compare an explicit list of revision records directly:
report = compare_revisions(tracker.load(), baseline="ckpt-000", return_drop=5.0)
```
