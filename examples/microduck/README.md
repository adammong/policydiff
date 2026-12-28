[PolicyDiff](../../README.md)

# Microduck release check

Is a new walking policy for [Microduck](https://github.com/pollen-robotics/microduck) safe to ship over the old one? Give the check two policies. It runs both in simulation and compares them on falls, getting up, following commands and smoothness.

```bash
uv run examples/microduck/microduck.py --out microduck-check            # the example below
uv run examples/microduck/microduck.py OWNER/REPO@REVISION:walk.onnx new.onnx --names old new
```

You need [uv](https://docs.astral.sh/uv/), git, and macOS or Linux. The first run downloads Pollen Robotics' simulator and the policies to `~/.cache/policydiff`. A full check is about 1,600 episodes and took just over a minute on an Apple Silicon laptop. For a quicker look, add `--seeds 6`.

The output folder holds `report.html`, `check.json`, the sweep recordings and `replays.json.gz`, which has the worst case of each failed check in 3D. Open it with `policydiff compare`, or add `--video` for overlay videos. The command exits 1 if a check fails and 2 if a policy can't be used.

## Example: a policy that was rolled back

Pollen Robotics released version 8 of its `velstand` walking policy as "smooth reliable get-up, yaw commands tracked". It then [went back to version 7](https://huggingface.co/pollen-robotics/microduck-policies/commits/main), because v8 "was worse on the robot".

| Check | v7 | v8 | Result |
|---|---|---|---|
| Falls | 10 of 600 | 5 of 600 | Pass |
| Failed get-ups | 2 of 192 | 0 of 192 | Pass |
| Time to get up | 0.833 s | 1.122 s | **Fail**, 35% slower |
| Walking speed error | 0.180 m/s | 0.178 m/s | Pass |
| Turning error | 0.714 rad/s | 0.161 rad/s | Pass, 77% better |
| Jerkiness while walking | 0.074 rad | 0.075 rad | Pass |
| Movement while standing | 0.007 rad/s | 0.008 rad/s | Pass |

- **Turning improved.** Standing still and told to turn at 1 rad/s, v7 doesn't move and v8 turns at 1.01 rad/s.
- **Both ignore slow walking commands from a standstill.** Forward, v7 starts at 0.25 m/s and v8 at 0.2 m/s. Backward, both start at 0.4 m/s. Once walking, they follow slower commands.
- **This does not explain the rollback.** v8 gets up more slowly, but the commit doesn't say what was worse on the robot. A slower get-up may also be the smoother one Pollen wanted.

## How it works

- Both policies get the same seeds, starting poses, pushes and motor delays, on Pollen's MuJoCo model with its BAM motor simulation.
- Pushes and get-ups also run with a low battery, a slippery floor and slow motors.
- Averages fail when the candidate is worse by more than a set limit. Falls and failed get-ups fail when the candidate has significantly more of them (one-sided sign test, p < 0.05), so a small increase can pass.
- The limits are judgement calls, picked after seeing this example. Set your own in `AVERAGES` before you rely on the result.
- Only policies with 61 observations, 14 actions and no memory work. Newer policies that also drive the beak, or that use an LSTM, are rejected.
- Pollen's 3D model files are [CC BY-NC-SA 4.0](https://github.com/pollen-robotics/microduck_rl/blob/main/LICENSE-MODELS.md). They are not in this repository, but `replays.json.gz` and the videos contain simplified copies, so that licence applies if you share them.
