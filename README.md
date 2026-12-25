# PolicyDiff

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adammong/policydiff/blob/main/examples/quickstart.ipynb)

Compare two robot policies on the same task. Replay recordings side by side, find where their actions diverge, and flag regressions in CI.

**[Try it in your browser →](https://adammong.github.io/policydiff/)** Compare SAC and TD3 on Hopper, two pretrained Unitree G1 RL policies in a crowded plaza, two pretrained Unitree Go2 RL policies on an obstacle course, a cluttered two-stage ALOHA bimanual assembly task, and a UR5e arm with delayed commands.

## Quickstart

Run the bundled demo with Python 3.10+ in a virtual environment. You won’t need a simulator or model weights.

```bash
git clone https://github.com/adammong/policydiff.git
cd policydiff
python -m pip install .
policydiff
```

Choose Hopper seed 42 and select torso height. **First divergence** finds the sustained height gap at 1.464 s. **Peak gap** jumps to 2.416 s, just before SAC falls.

## Demo

[![π0.5 and SmolVLA moving a purple cube with an SO-101 arm, with wrist cameras and gripper traces](walkthrough/so101/preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/so101/pi05-vs-smolvla.mp4)

[π0.5 vs SmolVLA on a real arm (66 s)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/so101/pi05-vs-smolvla.mp4) · [Hopper (17 s)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4) · [UR5e replay](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4)

Both policies placed the cube in the basket. In these [independent trials](walkthrough/so101/SOURCES.md), the first gripper close occurred at 5.57 s for π0.5 and 8.33 s for SmolVLA.

## Compare your recordings

Use two single-run files with matching tasks and seeds, or one [paired recording](docs/format.md). The first run is the baseline.

```bash
policydiff import run_a.mcap run_b.mcap -o pair.json.gz --yes
policydiff compare baseline.json candidate.json
policydiff diff pair.json --actions --observations --html report.html
policydiff check pair.json --tolerance 5
policydiff video pair.json.gz -o both.mp4   # both robots in one MuJoCo scene
```

`policydiff import` auto-detects native JSON/JSON.gz, LeRobot parquet/dataset directories, ROS 2 MCAP, ROS 1/2 bags, HDF5, and CSV/TSV/Parquet logs. It validates pairing with `check_pair()` and exits with code 2 if issues are found unless you pass `--yes` to apply safe automatic fixes (resampling, signal reordering and matching prefixed names). For ROS bags it finds the topics holding the policy's commands, or takes them from `--action`. The Python adapter API remains available in the [integrations guide](docs/integrations.md).

To see how the models themselves differ, run `policydiff policies baseline.pt candidate.onnx`. It compares their size, inputs and layers [without running them](docs/integrations.md#compare-the-models).

The check exits with code 1 if any candidate return drops by more than five reward units. Use it only when both recordings include rewards.

## Guides

- [Viewer controls, 3D replay and exports](docs/viewer.md)
- [Metrics, checkpoint comparisons and regression tests](docs/comparison.md)
- [Python recording API, CSV, Parquet and gripper milestones](docs/recording.md)
- [VLAs, LeRobot, ROS, HDF5 and MuJoCo](docs/integrations.md)
- [Development and testing](docs/development.md) · [Model sources](docs/SOURCES.md)
