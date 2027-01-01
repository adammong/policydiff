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

## Pick the best of many policies

`policydiff rank` ranks any number of policies and shows which ones could still be the best. Run each policy once on the same scenes (the same tasks and seeds), and save each policy's recordings in its own folder:

```python
from pathlib import Path

from policydiff import record_gym, save_run

for name, policy in policies.items():
    Path("runs", name).mkdir(parents=True, exist_ok=True)
    for seed in range(50):
        run = record_gym(env, policy, name, seed=seed, attach_model=True)  # 3D replay, MuJoCo only
        save_run(f"runs/{name}/seed-{seed}.json", run, dt=0.02, seed=seed, task="Walk")
```

```bash
policydiff rank runs/
```

One recording file per policy works too, and so does listing paths: `policydiff rank a.json b.json c/`. Files that hold two policies, such as those from `benchmarks/sweep.py`, are split by the run name inside them. A baseline that appears in several of those files counts as one policy.

- **Score.** Policies are ranked by success rate when the recordings say whether they succeeded, using the same outcome rules as [`scan`](#find-success-flips-across-a-benchmark), and by average total reward otherwise. `save_run(..., outcome="Success at step 84")` records a success.
- **Defining success.** When some runs are marked `Success at step 84`, runs that only say `Time limit` or `Terminated` count as failures, and a note says how many. The `N` in `Success at step 84` counts frames from 1, so that success is 83 timesteps after the start. `--success-score 2000` counts a run as successful at that total reward. `--success-outcome "Time limit"` counts only runs with that outcome, which is what a walking robot needs: finishing means it never fell. Pass both for a walker, because a robot that stands still also finishes. With `--success-score` alone, a robot that scores enough and then falls still counts as a success, and a note says how many did.
- **The line.** Policies below `clearly worse than` lost to the leader by more than luck explains, judged scene by scene. If scenes are a fair sample, the truly best policy stays above the line at least 95% of the time, however many policies you compare. Everything above the line is still in the running, so spend further episodes there.
- **95% range** covers one policy's score on its own. Two ranges can overlap even when one policy clearly beats the other on the same scenes, so go by the line.
- **Crashes and gaps.** Only scenes with a result from every policy count. If a policy crashed on the hard scenes, that hides its failures, so a note says which policies lack results. Pass `--missing fail` to count those scenes as failures, or `--min-scenes` to drop unfinished policies.
- **In scripts.** `--strict` exits with code 1 when any note appears. `--json` lists the notes, and each policy's `missing` and `unclear` counts.
- **How many more scenes?** The output gives a rough lower guess of how many scenes would separate the top two, assuming the gap seen so far is real.
- **Tasks.** `--task pick` ranks on matching tasks only. Up to six suites get a column each, or use `--group task` for a column per task.
- **Output.** `--csv` writes one row per policy and scene. `--json` adds every result and range. The last line of the normal output is a command that opens the top two policies where they differ most.

### Rank LeRobot recordings

Save each evaluation episode as one file per policy and scene. Dataset folders and Hugging Face repo IDs both work, and a `next.success` column becomes the outcome.

```python
from policydiff import save_run
from policydiff.adapters import lerobot

run, dt = lerobot("user/eval_act", episode=3, name="act", dt=0.1)  # 10 Hz is enough to rank and watch
save_run("runs/act/3.json.gz", run, dt=dt, seed=3, task="Tea bag")
```

`seed` must name the same starting scene for every policy, so use the dataset's own scene ID when episodes were run in a different order. If success is stored somewhere else, such as an `eval/success` column in the episode metadata, pass it as `save_run(..., outcome="Success")` or `outcome="Failure"`. Add `decode_video=True` for camera frames. To rank on other columns, such as joint positions, pass `mapping=FieldMapping(state=["joint_state"], action=["joint_action"])`.

### Watch the front-runners

```bash
policydiff rank runs/ --open
policydiff rank runs/ --html ranking.html
```

`--open` shows the ranking in a browser. Tick up to four policies to replay them on the same scene, overlaid or side by side. Next to the replay is a list of the scenes where the ticked policies differ most: one fails where others succeed, one falls, or one is slower. Click a scene to play it, or list only the scenes where one policy fails. With several tasks, a table shows how each ticked policy does on each task, and clicking a task narrows the list to it.

- **What you see** depends on the recordings. A 3D robot needs a recorded model and poses (`attach_model=True` above, or the same option in the [simulator recorders](integrations.md)). Otherwise the page shows camera frames side by side, or only the signals.
- **`--html`** saves the page as one offline file to share. It holds the whole ranking, and the runs of up to six front-runners on eight scenes where they differ most, taken from as many tasks as possible.
- With two policies ticked, **Compare these two in detail** opens the full two-policy viewer (`--open` only).

### Tie-breakers

Success rate alone can hide a lot, so the ranking adds columns that the recordings support, when policies differ on them:

| Column | Meaning |
| --- | --- |
| Time to success | Average over scenes that every policy above the line solved, so a policy that only solves the quick scenes doesn't look fast. Needs outcomes such as `Success at step 84` |
| Reward | Average total reward |
| Ended early | Runs with the outcome `Terminated`, such as falls |
| Length, Distance | Average run length, and how far the robot's base moved |
| Action change | How fast the commands change. Lower is smoother |
| Action size | How large the commands are. With torque control this is effort |

The two action columns are relative to the leader, so 2× is twice the leader's. Every action channel counts equally, whatever its unit. Add your own from any recorded signal with `--column`, for example `--column "Lowest torso=min:Observation 0"`. It takes `min`, `max`, `mean`, `final` or `travel` (total movement). These columns don't change the order or the line. On the page, a bold value beats every other policy above the line by more than luck.

When several policies are still in the running, the leader's score is partly luck. Check it on new seeds before you rely on the number.

## Find success flips across a benchmark

`policydiff scan` reads many paired files or directories and classifies each episode by which policy succeeded. It prints success rates per suite, task or directory, then lists every **flip**: an episode only one policy solved. For each flip it reports when the winner succeeded, the first state signal where the runs diverge, and the first gripper switch in each run.

```bash
policydiff scan runs/ --group task
policydiff scan runs/ --extract flips.json --csv episodes.csv
policydiff compare flips.json
```

Success comes from the run outcome (`Success at step N` and `No success in N steps`, as written by `policydiff vla`). `Time limit` and `Terminated` only say how an episode ended. As in `rank` and `check`, once any run in the scan is marked a success those runs count as failures, and a note says how many. `--success-outcome` and `--success-score` work as they do there. Runs that still have no clear result are left out of the rates, and a rate that doesn't cover every episode says how many it does, such as `100.0% of 4`. A divergence is a gap of more than `--fraction` (default 0.1) of the signal's range that lasts `--hold` seconds (default 0.2). `--extract` writes only the flip episodes, as one paired file for the viewer. See [benchmarks/](../benchmarks/README.md) for a LIBERO sweep that produces these files.

## Find commands a policy ignores

`policydiff response` plots what each policy does for each command it is given. Record paired episodes that each hold a different constant command, with the command and the matching measurement as state signals in the same unit.

```bash
policydiff response turning.json.gz --command "command turn (rad/s)" --measured "turn rate (rad/s)"
policydiff response runs/ --command "command vx (m/s)" --measured "vx (m/s)" --html response.html
```

Each run gives one point: the average measurement after its last command has been held for `--settle` seconds (default 1). A run responds when it reaches `--responds` of the command (default 0.25) in the right direction. A policy responds from the smallest command that at least half its runs respond to. Runs with a failed outcome, such as `Failed: fell at step 90`, are counted but left out of the averages. The [Microduck example](../examples/microduck/README.md) records a full sweep.

## Gate a release on success rate

By default `policydiff check` compares each episode's total reward. `--max-success-drop` asks a different question: does the candidate succeed less often than the baseline, by more than you can accept?

```bash
policydiff check pair.json --max-success-drop 0.1    # or 10%
```

The drop is in success rate, so `0.1` accepts a candidate that succeeds 10 points less often. Rewards aren't needed, only outcomes. For real robot trials, [label the runs at import](integrations.md#say-which-runs-succeeded).

| Exit | Result | Meaning |
| --- | --- | --- |
| 0 | acceptable | The whole 95% range of the change is above the allowed drop |
| 1 | worse | The whole range is below it |
| 2 | not enough evidence | The range crosses it, or some runs don't say whether they succeeded |

Standard output is JSON with `exit_code`, `success` (both rates with their ranges, the change, the episodes won and lost, and the verdict) and `returns`. The same result in words goes to standard error.

- **Pairing.** Episode *i* of both policies must be the same trial: the same object, starting pose and conditions. The gate judges them pair by pair.
- **Method.** The range of the change is Tango's score interval for paired success or failure. It stays honest when no episode differs. Counted over every possible result, a candidate that is worse by exactly the allowed drop passes about 2.5% of the time, and at most 5.4% (5 to 50 episodes, drops of 0.05 to 0.3).
- **How many episodes.** Few episodes can't show that a policy is no worse. Even if the two never differ, a 10 point limit needs 35 pairs, and a 20 point limit 16. A large drop shows up much sooner. When the result is undecided, the output estimates how many more episodes would settle it if they looked like the ones so far. Treat that as a lower guess.
- **Checking again.** Adding episodes until the gate passes raises the chance of a wrong pass. Choose the number of episodes before you look.
- **Unknown outcomes.** A run with no label, such as `Recorded`, never counts as a success or a failure, and any such run rules out a pass. The result is still `worse` if it would be with every unknown run going the candidate's way. Rates and the range cover the episodes where both runs are known.
- **Defining success.** The rules are those of [`rank`](#pick-the-best-of-many-policies), including `--success-score` and `--success-outcome`: once some runs are marked as successes, runs that only say `Time limit` or `Terminated` are failures.
- **With `--tolerance`.** The success gate replaces the reward check, which at its default of 0 fails almost any equally good policy whose rewards vary. Pass `--tolerance` to run both: exit 1 if either fails, else 2 if the success result is undecided or an episode has no rewards, else 0.

## Require episodes, and catch early stops

A gate only judges the episodes it is given. Say what it should have been given, and `check` exits 2 and names what is missing:

```bash
policydiff check pair.json --expect-seeds 0-9 --min-episodes 30
```

- `--expect-seeds` takes seeds and ranges, such as `0-9` or `1,4,7`. Every task in the recording needs all of them. A task that is absent altogether is only caught by `--min-episodes`.
- `--min-episodes` counts different task and seed pairs, so a repeated one counts once.
- A failed check still exits 1 when episodes are missing too.

A candidate that stops early can pass: with cost rewards, fewer steps means a higher return, and signal metrics only compare the steps both runs have. `check` and `test` warn on standard error when a candidate run that did not succeed is less than half as long as the baseline's. The warning changes no exit code. To fail, set a limit in seconds:

```bash
policydiff check pair.json --duration-drop 1
```

Exit 1 when such a run is more than 1 s shorter than the baseline's. A run whose outcome says it succeeded, such as `Success at step 84`, ended because it was done and is never counted. With `--success-outcome`, only those outcomes count as success here too. This differs from `track report --duration-drop`, which compares every run.

In a test suite, the same three settings are top-level keys next to `tests`:

```json
{"tests": [{"metric": "return_delta", "min": -5}], "expect_seeds": "0-9", "min_episodes": 30, "duration_drop": 1}
```

`expect_seeds` can also be a list of integers. When episodes are missing, `test` stops with an error that names them and exits 2, without running the checks.

## Behavioral tests

```bash
policydiff test examples/suite.json --demo
policydiff test examples/suite.json pair.json --json
```

Pass a recording, or `--demo` for the bundled data. `test` and `check` exit 2 without one, so an unset path in CI cannot pass. The sample suite intentionally fails five of 18 checks on the demo. The example 0.5 m height threshold is exceeded on five seeds. Define a JSON or YAML tests list with inclusive min and/or max bounds. Unknown top-level keys are rejected. Episode metrics include B's return, duration in seconds and return_delta (B minus A). Signal metrics combine actions, observations or same_input with mae, rmse or peak using a dot, plus a signal name. Use the exact names shown by diff. Exit codes are 0 for pass, 1 for failed checks and 2 for invalid suites or inputs. Return and return_delta checks on episodes recorded without rewards are reported as UNSCORED rather than passing, and exit 2 when nothing else failed.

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
- **Exit codes**: `0` on success, `1` when `--fail-on-breach` sees a breach or `--fail-on-missing` sees missing coverage, and `2` on invalid inputs or duplicate revision IDs. `--fail-on-breach` also exits `2` when nothing was checked: no threshold was given, there is no revision besides the baseline, or a threshold had no episode to judge in some revision. `--return-drop` needs rewards on both sides. `--duration-drop` and `--signal-gap` don't, so they still judge unscored runs.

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
