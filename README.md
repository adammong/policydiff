# PolicyDiff

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adammong/policydiff/blob/main/examples/quickstart.ipynb)

See where two robot policies behave differently on the same task. PolicyDiff compares recordings, in simulation or from real robots, and works without the model weights.

[![Five robot models overlaid on the same moka pot task: two have finished and three are still working](walkthrough/libero-10/preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/five-policies.mp4)

**[Try it in your browser](https://adammong.github.io/policydiff/)** · [Watch five models on one task (15 s)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/five-policies.mp4)

## What it does

- **Replay** two runs side by side, with 3D robots or camera video. 3D robots can also be overlaid.
- **Find the split**: the first moment the runs diverge, and where the gap is largest.
- **Scan a benchmark** for episodes that only one policy solves.
- **Find dead zones**: which commands a policy ignores, and how closely it follows the rest.
- **Pick the best of many**: rank policies on the same scenes, and see which are too close to call.
- **Catch regressions** in CI when a new checkpoint scores lower.
- **Compare the models**: size, structure, settings and weights.

It reads LeRobot datasets, ROS bags, MCAP, HDF5, CSV, Parquet and its own [JSON format](docs/format.md).

## Quickstart

You need Python 3.10+, but no simulator or model weights. Use a virtual environment.

```bash
git clone https://github.com/adammong/policydiff.git
cd policydiff
python -m pip install .
policydiff
```

This opens a bundled demo of SAC and TD3 on Hopper. Choose seed 42 and torso height. Open **First divergence** to jump to 1.464 s, where the runs split. **Peak gap** jumps to 2.416 s, just before SAC falls.

## Examples

| Example | What it shows |
|---|---|
| [**Five models on LIBERO-10**](walkthrough/libero-10/README.md) (simulation) | Over 30 episodes each, Cosmos3 Edge solved 30, GR00T N1.7 and X-VLA 28, MolmoAct2 25 and SmolVLA 20. That is too few to rank the top four. A [script](walkthrough/libero-10/overlay.py) drew the five-model video; the viewer compares two runs. |
| [**π0.5 vs SmolVLA**](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/so101/pi05-vs-smolvla.mp4) (real SO-101 arm) | Both put the cube in the basket. π0.5 first closed its gripper at 5.57 s and SmolVLA at 8.33 s, in [separate trials](walkthrough/so101/SOURCES.md) with different starting conditions. |
| [**UR5e with delayed commands**](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4) (simulation) | A joint heatmap shows which joints a 180 ms delay affects most. |
| [**Microduck release check**](examples/microduck/README.md) (simulation) | Pollen Robotics rolled back a walking policy. The check shows what it gained (turning) and lost (time to get up). |
| [**SAC vs TD3 on Hopper**](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4) (simulation) | Where one policy starts to fall and the other keeps going. |

The [browser demo](https://adammong.github.io/policydiff/) also has Unitree G1 and Go2 robots and a two-arm ALOHA assembly.

## Common commands

Try these on a recording of GR00T N1.7 and Cosmos3 Edge. It has motion and action data, but no 3D model or video.

```bash
PAIR=walkthrough/libero-10/groot-vs-cosmos3.json.gz
policydiff compare $PAIR                    # open the viewer
policydiff scan $PAIR                       # who succeeded, and where they split
policydiff diff $PAIR --html report.html    # save a report to share
```

`scan` also takes a folder of recordings. Part of its output here:

```text
1 success flip(s):
  [B only] libero_10 8: put both moka pots on the stove · seed 2
      Cosmos3 Edge succeeds at 17.95 s · diverges on Hand z (m) at 4.20 s
```

With your own files, the first run is the baseline. Record both on the same task and seed.

```bash
policydiff import run_a.mcap run_b.mcap -o pair.json.gz   # pair two logs
policydiff check scored.json.gz --tolerance 5             # exit 1 if a return drops by more than 5
policydiff check pair.json.gz --max-success-drop 0.1      # exit 1 if success rate drops by more than 10 points
policydiff video robot3d.json.gz -o both.mp4              # both robots in one scene
policydiff rank runs/ --open                              # rank many policies, one folder of recordings each
policydiff policies model_a model_b                       # compare the models, without running them
```

- `import` stops if the logs don't match. Add `--yes` to fix sampling rates and signal order.
- `check` needs rewards, and exits 2 if they are missing. With `--max-success-drop` it needs outcomes instead: [label real robot trials](docs/integrations.md#say-which-runs-succeeded) with `import --outcomes`.
- `check` only judges the episodes it is given. [Say how many to expect](docs/comparison.md#require-episodes-and-catch-early-stops) with `--expect-seeds` and `--min-episodes`.
- `rank` needs every policy run on the same seeds. `--open` replays up to four of them together. See [how it decides](docs/comparison.md#pick-the-best-of-many-policies).
- `video` needs a recording with a 3D model, and `python -m pip install '.[overlay]'`.
- LeRobot, ROS, MCAP, HDF5 and Parquet need [extra packages](docs/integrations.md).

## Guides

- [Viewer, 3D replay and video export](docs/viewer.md)
- [Metrics, checkpoint comparisons and regression tests](docs/comparison.md)
- [Recording from Python or C++, CSV and Parquet](docs/recording.md)
- [LeRobot, ROS, HDF5, simulators and comparing models](docs/integrations.md)
- [Benchmark sweeps](benchmarks/README.md)
- [Development and releasing](docs/development.md) · [Model sources](docs/SOURCES.md)
