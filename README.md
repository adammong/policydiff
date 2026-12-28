# PolicyDiff

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adammong/policydiff/blob/main/examples/quickstart.ipynb)

See where two robot policies behave differently on the same task. PolicyDiff compares recordings, in simulation or from real robots, and works without the model weights.

[![Five robot models overlaid on the same moka pot task: two have finished and three are still working](walkthrough/libero-10/preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/five-policies.mp4)

**[Try it in your browser](https://adammong.github.io/policydiff/)** · [Watch five models on one task (15 s)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/five-policies.mp4)

## What it does

- **Replay** two runs side by side or overlaid, with 3D robots or camera video.
- **Find the split**: the first moment the runs diverge, and where the gap is largest.
- **Scan a benchmark** for episodes that only one policy solves.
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

This opens a bundled demo of SAC and TD3 on Hopper. Choose seed 42 and torso height: the runs split at 1.464 s, and the gap peaks at 2.416 s, just before SAC falls.

## Examples

| Example | What it shows |
|---|---|
| [**Five models on LIBERO-10**](walkthrough/libero-10/README.md) (simulation) | Over 30 episodes each, Cosmos3 Edge solved 30, GR00T N1.7 and X-VLA 28, MolmoAct2 25 and SmolVLA 20. That is too few to rank the top four. |
| [**π0.5 vs SmolVLA**](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/so101/pi05-vs-smolvla.mp4) (real SO-101 arm) | Both put the cube in the basket. π0.5 first closed its gripper at 5.57 s and SmolVLA at 8.33 s, in [separate trials](walkthrough/so101/SOURCES.md) with different starting conditions. |
| [**UR5e with delayed commands**](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4) (simulation) | A joint heatmap shows which joints a 180 ms delay affects most. |
| [**SAC vs TD3 on Hopper**](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4) (simulation) | Where one policy starts to fall and the other keeps going. |

The [browser demo](https://adammong.github.io/policydiff/) also has Unitree G1 and Go2 robots and a two-arm ALOHA assembly.

## Common commands

Try these on a bundled recording of GR00T N1.7 and Cosmos3 Edge:

```bash
PAIR=walkthrough/libero-10/groot-vs-cosmos3.json.gz
policydiff compare $PAIR                    # open the viewer
policydiff scan $PAIR                       # who succeeded, and where they split
policydiff diff $PAIR --html report.html    # save a report to share
```

`scan` also takes a folder of recordings. For this one it prints:

```text
1 success flip(s):
  [B only] libero_10 8: put both moka pots on the stove · seed 2
      Cosmos3 Edge succeeds at 17.95 s · diverges on Hand z (m) at 4.20 s · first grasp A 24.00 s / B 14.15 s
```

With your own files, the first run is the baseline. Record both on the same task and seed.

```bash
policydiff import run_a.mcap run_b.mcap -o pair.json.gz   # pair two logs
policydiff check pair.json.gz --tolerance 5               # exit 1 if a return drops by more than 5
policydiff video pair.json.gz -o both.mp4                 # both robots in one scene
policydiff policies model_a model_b                       # compare the models, without running them
```

`check` needs recordings with rewards. `video` needs a recording with a 3D model and `pip install '.[overlay]'`. ROS, MCAP, HDF5 and Parquet need [extra packages](docs/integrations.md).

## Guides

- [Viewer, 3D replay and video export](docs/viewer.md)
- [Metrics, checkpoint comparisons and regression tests](docs/comparison.md)
- [Recording from Python or C++, CSV and Parquet](docs/recording.md)
- [LeRobot, ROS, HDF5, simulators and comparing models](docs/integrations.md)
- [Benchmark sweeps](benchmarks/README.md)
- [Development and releasing](docs/development.md) · [Model sources](docs/SOURCES.md)
