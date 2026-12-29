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
| Falls | 21 of 600 | 22 of 600 | Pass |
| Failed get-ups | 0 of 192 | 0 of 192 | Pass |
| Time to get up | 0.842 s | 1.254 s | **Fail**, 49% slower |
| Walking speed error | 0.190 m/s | 0.192 m/s | Pass |
| Turning error | 0.733 rad/s | 0.226 rad/s | Pass, 69% better |
| Jerkiness while walking | 0.049 rad | 0.050 rad | Pass |
| Movement while standing | 0.007 rad/s | 0.008 rad/s | Pass |

- **Turning improved.** Standing still and told to turn at 1 rad/s, v7 doesn't move and v8 turns at 0.87 rad/s.
- **Both ignore slow walking commands from a standstill.** Of the speeds tested, both start at 0.25 m/s forward and 0.4 m/s backward. Once walking, they follow slower commands, at about half the speed asked.
- **This does not explain the rollback.** v8 gets up more slowly, but the commit doesn't say what was worse on the robot. A slower get-up may also be the smoother one Pollen wanted.

## Example: Pollen's walk against a community one

[`cagataydev/microduck-walk`](https://huggingface.co/cagataydev/microduck-walk) v7 also takes the beak as a joint and remembers its heading. Pollen's walk here is `velstand` from set v12, which is the same file as v7 above.

```bash
uv run examples/microduck/microduck.py pollen-robotics/microduck-policies@v12:velstand.onnx cagataydev/microduck-walk@v7 --names pollen community
```

| Check | Pollen | Community | Result |
|---|---|---|---|
| Falls | 21 of 600 | 18 of 600 | Pass |
| Failed get-ups | 0 of 192 | 0 of 192 | Pass |
| Time to get up | 0.842 s | 0.814 s | Pass |
| Walking speed error | 0.190 m/s | 0.026 m/s | Pass, 86% better |
| Turning error | 0.733 rad/s | 0.011 rad/s | Pass, 99% better |
| Jerkiness while walking | 0.049 rad | 0.072 rad | **Fail**, 49% worse |
| Movement while standing | 0.007 rad/s | 0.006 rad/s | Pass |

- **The community walk does what it is told.** It responds to every speed and turn tested, down to 0.1 m/s and 0.5 rad/s.
- **It fails on jerkiness because it walks faster.** Told to walk at 0.3 m/s, it reaches 0.27 m/s and Pollen's reaches 0.14 m/s. When both really move at about 0.14 m/s, both measure about 0.05 rad.
- **This is simulation only.** Its author reports that v7 has not walked on a real duck yet.

## How it works

- Both policies get the same seeds, starting poses, pushes and motor delays, on Pollen's MuJoCo model with its BAM motor simulation.
- Commands reach the motors as they do on the robot in walking mode: scaled by 0.9, adjusted for battery voltage, and smoothed. These are the defaults of Pollen's [robot software](https://github.com/pollen-robotics/microduck/blob/40f02ee9a4d21d5dd97a4194ff83a688341cf137/robotd/src/control.rs), so a robot with changed settings may behave differently.
- Pushes and get-ups also run with a low battery, a slippery floor and slow motors.
- Averages fail when the candidate is worse by more than a set limit. Falls and failed get-ups fail when the candidate has significantly more of them (one-sided sign test, p < 0.05), so a small increase can pass.
- The limits are judgement calls, picked after seeing this example. Set your own in `AVERAGES` before you rely on the result.
- Policies with 61 inputs and 14 outputs work, and so do those with 65 and 15, which include the beak. Either can have LSTM memory. The beak stays closed unless the policy says it moves it.
- Every policy is tested as a walk. A policy trained for a trick, such as a headspin, runs but fails.
- Pollen's 3D model files are [CC BY-NC-SA 4.0](https://github.com/pollen-robotics/microduck_rl/blob/main/LICENSE-MODELS.md). They are not in this repository, but `replays.json.gz` and the videos contain simplified copies, so that licence applies if you share them.
