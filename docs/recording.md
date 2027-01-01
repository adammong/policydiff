[PolicyDiff](../README.md) / [Guides](../README.md#guides)

# Record and import robot data

## Bring your own data

Use the Python SDK for synchronized, fixed-rate logs. For example, inside a loop over two existing recordings, create a Run for each recording, then call log once per timestamp.

```python
from policydiff import Run, save

def capture(name, source, samples):
    run = Run(name, source)
    for s in samples:
        run.log({'Joint 1 (rad)':float(s['q'][0])},
                {'Motor 1 (Nm)':float(s['torque'][0])},
                reward=s.get('reward'), jpeg=s.get('jpeg_bytes'))
    return run

a = capture('Baseline', 'Simulation', sim_samples)
b = capture('Candidate', 'Hardware', robot_samples)
save('pair.json', a, b, dt=0.02, task='Arm reach')
```

Pass `reward=None` (the default) when you have no reward. A run with no rewards at all is saved with `has_rewards: false`, so `check` and `test` report it as unscored instead of comparing zeros. If you log rewards only on some steps, the other steps count as zero.

In the classic viewer (`policydiff serve`), choose **Import**, drop a `.json` or `.json.gz` file onto the viewer, or open `?url=https://...` for a CORS-enabled recording URL (such as Hugging Face `resolve/` or GitHub raw). Files are processed in your browser and never uploaded. Supply at least two frames per run. Use identical signal names, ordering, units, frames of reference, time origin and sampling intervals. Align different clocks and sample rates before recording. JPEG bytes are optional. Without images, each panel displays the selected signal. When runs were recorded independently, as with real-robot evaluations, pick **Sync: motion start** to line up the moment each run first leaves its starting pose and skip the later run's leading idle, **Sync: milestones** to line up task events such as grasp and release, or **Sync: phase (DTW)** to match corresponding phases with dynamic time warping when one run is faster. The chart and frame inspector then compare matched samples, the clock shows each run's own time, and Peak Δ reflects the alignment. Phase sync can match genuinely different motions to each other, so treat it as a viewing aid rather than evidence. Sync is available for imported recordings without a 3D model.

## Milestones

When policies behave differently, compare task milestones instead of poses. The **Milestones** panel under the playback bar detects switches in a two-level signal, by default the first signal whose name contains grip, claw or finger. Events are named by direction: for gripper signals a drop is **Close** and a rise is **Open**, assuming lower values are more closed as on SO-100/101 arms; other signals use Fall and Rise. Runs may start with the gripper open or closed. Thresholds use hysteresis around the midpoint of both runs' 5th to 95th percentile range, and a switch must last 0.3 s, so brief chatter is ignored. Gripper signals also switch when they move a quarter of that range from their most open or closed value, so a grasp on a wide object counts even if the gripper stays over half open. Pick any other state or action signal from the panel's menu.

Each run's events appear on its own lane, positioned when that run reached them; click one to jump there. Events pair in order by direction, skipping an unmatched leading event such as one run opening a closed gripper before the other's first close. Extra events, such as re-grasps, and events one run never reaches are listed rather than forced into a match. The table gives each run's time per segment from motion start to the first milestone, between milestones and to the end. **Sync: milestones** plays both runs in real time between matched events, and the run that arrives first waits, shown as "Waiting at Close 1" on its panel.

```bash
policydiff diff pair.json --milestones
policydiff diff pair.json --milestone-signal action:gripper --json
```

The CLI reports the same events and segment timings. Milestones describe when a signal switched, not whether the grasp succeeded: a gripper that closes on nothing still counts. Contact that pushes a finger in by a quarter of the range counts too, and a grip on something wider than about three quarters of the opening can be missed, so check the lanes against the camera when timings look off. Start with short clips since images are embedded in JSON.

Writing recordings from another language or custom logger? See the [recording format specification](format.md) and its [JSON Schema](format.schema.json) (with conformance fixtures under `tests/fixtures/format/`).

## C++17 single-header SDK

For real-time C++ controllers, drop [`sdk/cpp/policydiff.hpp`](../sdk/cpp/policydiff.hpp) into your project. It has zero required dependencies, writes the streaming [`.pdrec.jsonl`](format.md#11-streaming-line-delimited-format-pdrecjsonl--pdrecjsonlgz) format with buffered flushes, validates finite numbers and fixed signal order, performs zero heap allocations on the hot path after warm-up, and never throws from `log()`.

```cpp
#include "policydiff.hpp"

policydiff::Options opts;
opts.task = "UR5e Reach";
opts.seed = 42;
opts.dt = 0.02;
opts.name = "MPC";
opts.source = "Hardware";
opts.flush_interval = 10;   // flush every 10 frames (1 = every frame)
opts.max_jpeg_bytes = 0;    // set worst-case JPEG size for zero-alloc images

policydiff::StreamingRun run("rollout.pdrec.jsonl", opts);
// Pre-lock the schema and emit the header during warm-up (before the control loop).
run.set_schema({"Joint 1 (rad)", "Joint 2 (rad)"},
               {"Motor 1 (Nm)", "Motor 2 (Nm)"});

run.log({{"Joint 1 (rad)", 0.1}, {"Joint 2 (rad)", -0.2}},
        {{"Motor 1 (Nm)", 0.5}, {"Motor 2 (Nm)", -0.1}},
        /*reward=*/0.8);
run.close("Time limit");
```

Compile directly without external libraries, or enable optional gzip output (`.pdrec.jsonl.gz` with `Z_SYNC_FLUSH`) via `POLICYDIFF_USE_ZLIB`:

```bash
# Zero dependencies (.pdrec.jsonl)
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isdk/cpp sdk/cpp/example.cpp -o example
./example baseline.pdrec.jsonl baseline

# Optional gzip support (.pdrec.jsonl.gz)
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DPOLICYDIFF_USE_ZLIB -Isdk/cpp sdk/cpp/example.cpp -lz -o example
./example candidate.pdrec.jsonl.gz candidate --with-jpeg

# CMake build (auto-detects zlib; pass -DPOLICYDIFF_ENABLE_ZLIB=OFF to disable)
cmake -S sdk/cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Convert and compare with the Python CLI
policydiff convert baseline.pdrec.jsonl candidate.pdrec.jsonl.gz pair.json.gz
policydiff diff pair.json.gz --stat
policydiff compare pair.json.gz --html compare.html
```

See [`sdk/cpp/example.cpp`](../sdk/cpp/example.cpp) for a runnable rollout example that overrides global `operator new` to assert zero heap allocations in the hot loop.

## Common policy runner interface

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

`record_gym(env, policy, name, seed)` accepts either a `PolicyRunner` (calling `reset` at episode start) or a plain callable. Pass `state_names` and `action_names`, one per value, to name the signals instead of `Observation 0` and `Action 0`, as `record_vector_gym` allows. With `same_input=True`, `evaluate_runners` also records B's counterfactual predictions on A's observations so `policydiff diff pair.json --same-input` works on generic recordings. `HopperActorRunner("sac")` wraps the bundled Hopper actors behind the same protocol.

## CSV and Parquet logs

Use `policydiff import` to auto-detect and validate CSV/TSV/Parquet logs alongside other formats (see [Import recordings with the CLI](integrations.md#import-recordings-with-the-cli)), or use `policydiff tabular` when you need explicit CLI column flags:

Convert generic CSV/TSV logs with zero extra dependencies, or Parquet logs with `python -m pip install '.[logs]'`. Map columns by exact name, comma-separated list, or `fnmatch` glob (`q_*`, `cmd_*`):

```bash
policydiff tabular run_a.csv run_b.csv pair.json \
    --time t --state 'q_*' --action 'cmd_*' --reward reward \
    --episode episode --seed seed --dt 0.02
policydiff tabular run_a.parquet run_a.json \
    --time t --state q_hip,q_knee --action 'cmd_*' --resample-irregular
policydiff tabular run_a.csv run_b.csv pair.json \
    --time t_ms --time-unit ms --state 'q_*' --action 'cmd_*' \
    --resample-irregular --nan-policy ffill
policydiff tabular run_a.csv run_b.csv pair.json \
    --time t --state 'q_*' --action 'cmd_*' --fps 30 --dt-tol 1e-5 --drop-nan
```

- **Grouping and pairing**. Pass one input plus an output JSON (or `-o/--output`) to write a single-run trace for `policydiff diff run_a.json run_b.json`, or pass two inputs plus an output JSON to write a paired file directly. End the output path in `.json.gz` to gzip it automatically. `--episode` groups rows into separate episodes and `--seed` attaches each episode's integer seed.
- **Timestamp units (`--time-unit s|ms|us|ns`)**. Convert millisecond, microsecond, or nanosecond hardware logs directly to seconds without preprocessing. Integer epoch timestamps are offset-subtracted before scaling so nanosecond precision is preserved.
- **Irregular timestamps and shared A+B grid**. Without `--dt` or `--resample-irregular`, timestamps must be regular (checked by `interval()`, default relative jitter tolerance `0.1`). Passing `--dt` resamples onto that exact uniform step. Passing `--resample-irregular` resamples a single irregular log onto its median step; when pairing two logs without `--dt`, it derives a shared target `dt` from the combined A+B timestamp deltas (rounded cleanly) so baseline and candidate land on the exact same `dt`. Continuous state signals use linear interpolation while action commands use zero-order hold. Each reward moves to its nearest output frame, so resampling does not change an episode's return. (`--clock shared` keeps only rewards inside the overlap.) Each resampled run records structured `resampling` metadata (`method`, `action_method`, `target_dt`, `source_samples`, `output_samples`, `source_irregular`).
- **Rate snapping (`--fps`, `--dt-tol`)**. Pass `--fps` (e.g. `--fps 30`) to snap regular `dt` values close to `1/fps`—such as float32 LeRobot or ROS timestamps differing by ~`1e-9` s—onto the exact nominal interval. `--dt-tol` sets the relative tolerance for `1/fps` snapping and paired `dt` matching (default `1e-5`, with `abs_tol=min(1e-9, dt_tol)`). Pass `--dt-tol 0` to require exact equality.
- **Non-finite values and ingestion warnings (`--nan-policy`, `--drop-nan`, `--ffill-nan`)**. By default (`--nan-policy error`), non-finite values (`NaN`, `±Inf`) or empty numeric cells raise an error. Use `--drop-nan` (shorthand for `--nan-policy drop`) to drop affected rows, or `--ffill-nan` (shorthand for `--nan-policy ffill`) to forward-fill state, action, and reward columns chronologically within each episode (dropping leading rows with no prior finite value, and dropping rows whose timestamp itself is non-finite). Conflicting flag combinations (such as `--drop-nan --ffill-nan` or `--nan-policy error --drop-nan`) are rejected. Dropped rows, filled values, and excluded late-joining TF frames are reported as structured warnings on `stderr` (and via Python `warnings` / optional `warnings_out=[]`).
- **Time origin and clock alignment (`--clock relative|shared`)**. Every tabular run records its original first timestamp in seconds as `time_origin` (even on uniform grids). When pairing two logs:
  - `--clock relative` (default) pairs samples relative to each run's start time. When start times differ, `clock_alignment` (`mode: "relative"`, `origin_a`, `origin_b`, `offset_seconds`) is stored on the episode, a warning is printed to `stderr`, and `policydiff diff` surfaces the offset even when signal error is zero.
  - `--clock shared` aligns both runs onto their overlapping absolute time window `[max(t0_a, t0_b), min(t1_a, t1_b)]` on a shared uniform grid (`dt` or the common interval), storing `overlap_start` and `overlap_end` in `clock_alignment`. Non-overlapping windows (or overlaps leaving fewer than 2 shared samples) fail with a `ValueError` reporting both original time ranges.
- **Python API**. Import `resample` and `align_pair` from `policydiff` (or `policydiff.adapters`), and `tabular`, `csv_log`, `parquet_log`, `resample_samples`, `interval`, `lerobot`, and `ros2_mcap` from `policydiff.adapters`:

```python
from policydiff import align_pair, resample, save_episodes
from policydiff.adapters import csv_log, parquet_log, tabular

# Resample an already-loaded Run with explicit timestamps
resampled = resample(raw_run, timestamps, dt=0.02, method="linear", action_method="zoh")
print(resampled.resampling)

# Align two Runs recorded at different rates onto a shared dt (defaults to min(dt_a, dt_b))
ep = align_pair(run_a, 0.02, run_b, 0.05, task="Reach", seed=0)
save_episodes("pair.json", [ep])

warnings_list = []
run, dt = csv_log(
    "run_ms.csv",
    time="t_ms",
    time_unit="ms",
    state="q_*",
    action="cmd_*",
    resample_irregular=True,
    nan_policy="ffill",
    warnings_out=warnings_list,
)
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

## Batched and vectorized environments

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
