# Benchmark sweeps

Run two policies across a whole benchmark, then find the episodes where one succeeds and the other fails. Those **success flips** are the scenarios worth watching in the viewer.

The included config compares SmolVLA (`lerobot/smolvla_libero`) with π0.5 (`lerobot/pi05_libero_finetuned_v044`) on all four LIBERO suites: 4 suites × 10 tasks × 10 episodes, so 400 paired episodes. `libero_10` runs first. It has long-horizon tasks, so the two policies are most likely to disagree there.

## 1. Set up the environment

The `vla` extra needs Python 3.12+. The setup script creates `.venv-bench` with [uv](https://docs.astral.sh/uv/) and installs `policydiff[vla]`. On macOS it also installs `hf-libero`. The script runs no inference.

```bash
benchmarks/setup.sh              # install
benchmarks/setup.sh --download   # also prefetch both checkpoints (~1 GB SmolVLA, several GB π0.5)
benchmarks/setup.sh --check      # report what is installed and which device torch sees
source .venv-bench/bin/activate
```

π0.5 loads the PaliGemma tokenizer from Hugging Face. If the first run fails with a 401 or 403, accept the license for `google/paligemma-3b-pt-224` and run `hf auth login`.

## 2. Plan, smoke-test, then sweep

```bash
python benchmarks/sweep.py benchmarks/libero.json --dry-run     # print every policydiff vla command
python benchmarks/sweep.py benchmarks/libero-smoke.json         # 1 task × 2 episodes
python benchmarks/sweep.py benchmarks/libero.json               # full sweep, resumable
```

- **One file per job.** Each job is one task, written to `benchmarks/runs/<config>/<suite>/task-NN.json`. Output goes to a `.partial.json` file first and is renamed only on success. Rerunning the sweep skips finished jobs. `--force` reruns them.
- **Several GPUs.** Run one shard per GPU, for example `CUDA_VISIBLE_DEVICES=0 python benchmarks/sweep.py benchmarks/libero.json --shard 0/2` and the same command with `1` and `--shard 1/2`.
- **Subsets.** Use `--only libero_10` to run only matching jobs, and `--keep-going` to continue past a failed job.
- **Config keys.** `episodes`, `seed`, `device`, `image_size`, `max_steps` and `tasks_per_job` can be set at the top level or per suite. `names` and `rename` are passed through to `policydiff vla`.

Use a CUDA machine for the full sweep. Each job loads both policies again. π0.5 needs about 8 GB of free memory and runs several times slower on Apple Silicon, so on a Mac keep to the smoke config.

## 3. Find the flips

```bash
policydiff scan benchmarks/runs/libero --extract benchmarks/runs/libero-flips.json --csv benchmarks/runs/libero.csv
policydiff compare benchmarks/runs/libero-flips.json
```

`scan` prints per-suite success rates and how many episodes only A or only B solved. For each flip it lists the winner's success time, the first state signal where the runs diverge for at least 0.2 s, and the first gripper switch in each run. `--group task` summarizes per task and `--group dir` per output directory. `--extract` writes only the flip episodes to one file for the viewer, and `--csv` writes one row per episode for further analysis.

To compare more than two policies, sweep each new policy against the same baseline with the same suites and seeds, give each its own entry in `names`, then run `policydiff rank` on the folder that holds all the output. See [Pick the best of many policies](../docs/comparison.md#pick-the-best-of-many-policies).

Before calling a flip a real policy difference, rerun it. Both checkpoints sample actions, so a single flip can be noise. A task with flips at many seeds, or flips all in one direction, points to something systematic. Check the first divergence on those episodes to see where the losing policy goes wrong.

## Next benchmarks

- **Other LeRobot envs.** Any env that `policydiff vla --env` accepts works here. Copy `libero.json` and change `env`, the suites and the checkpoints, for example to Meta-World.
- **Perturbations.** LIBERO-Plus and LIBERO-PRO perturb camera, lighting, layout and instructions. They are not wired into `policydiff vla` yet. Once they are, give each perturbation its own `label` in the config. Each label gets its own directory, so `--group dir` groups flips by perturbation.
- **SimplerEnv.** SimplerEnv would go through the ManiSkill adapter (`record_maniskill_batch`) instead of `policydiff vla`.
