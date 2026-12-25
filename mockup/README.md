# Review app mockup

A design draft of a new PolicyDiff front end: one offline HTML page with a home screen for your own recordings and a menu of examples.

```bash
python3 mockup/app/build.py   # writes mockup/site/index.html
mockup/start.command          # serves it at http://localhost:8791
```

The built page also opens straight from disk: double-click `mockup/site/index.html`. Drop a recording on either box. One that holds model info (from `policydiff policies --add-to`, see [Compare the models](../docs/integrations.md#compare-the-models)) shows a Model tab.

The Model tab starts with one or two sentences and, when a file names its parts, a bar per model showing its parameters by job. `policydiff policies` prints the same sentences, so `model.js` and `policydiff/policy_info.py` change together. They only state what the data shows: a share is called larger only if the unlabelled weights couldn't explain the gap, and more than 20% unlabelled stops the comparison of shares. The job colours avoid the two policy colours and are checked for colour blindness, and a table under the bars gives every number without colour. Lists of more than 40 layers start with "Changed only" on.

`app/` holds the page: `body.html`, `style.css`, and the scripts joined in the order `shell`, `data`, `draw`, `world`, `app`. Recordings go in `app/data/`. The build skips any that are missing. Add `--public` to leave out `getup` and `groot`, whose recordings can't be republished.

The Examples menu uses pictures from `app/data/thumbs.json`. To redraw them, build with `--no-thumbs`, run `tests/thumbs.mjs` with `drive.mjs`, then build again. Without the file, the menu draws them live.

Browser tests need Google Chrome and Node. After building, run them from `app/`:

```bash
node tests/drive.mjs ../site/index.html tests/run1 tests/t13.mjs   # t19 and t20 check the Model tab
python3 tests/model_cases.py cases.json   # run from the repository root, with policydiff installed
CASES=cases.json node tests/drive.mjs ../site/index.html tests/run1 tests/t18.mjs   # page and command must agree
```

## Examples

| Recording | What it is | How it was made |
|---|---|---|
| `simreal` | A real SO-101 beside a MuJoCo replay of the same commands | `so101/export.py`. The desk, basket and cube were measured from the video. Joint offsets and motor settings were fitted to the recording. Fingertip friction was chosen by hand. The real cube's path between pick and drop is an estimate. |
| `humanoid` | Unitree RL Lab and NVIDIA SONIC walking a G1 through the same shoves | `g1/src/export.py` |
| `getup` | A G1 copying a recorded get-up after 5 and 30 minutes of training. Six falls cut from one recording. | `g1/src/export.py getup`. `getup_curve.py` gives the success rate at each checkpoint. |
| `shelf` | GR00T N1.7 and π0.5 putting eye drops on a shelf with a real SO-101, 30 trials each | `ros/armnet.py`, from [ArmnetBench](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101) (Apache-2.0). The replay shows measured joints, not a simulation. |
| `groot` | Real ROS 2 bags of GR00T N1.7 on a ROBOTIS AI Worker beside a MuJoCo replay of its commands | `ros/export.py`, from [these bags](https://huggingface.co/datasets/RobotisSW/refilling_bottles_inference_20261113_180354_MCAP) and [ROBOTIS's models](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie) (Apache-2.0). |
| Others | The demos already in this repository, and the SO-101 pick and place | Copied, with smaller camera images |

No policy was trained here, and no policy runs live in the SO-101 scene.

## Reading other formats

`ros/formats.py` copies one bag to a ROS 2 `.db3` bag, a ROS 1 bag, CSV, ALOHA HDF5 and a LeRobot dataset, to check that `policydiff import` reads the same run from each. `tests/demo.mjs` and `tests/demo_encode.py` record the walkthrough video.

## Sources and licences

- SO-101 footage and telemetry: see [`walkthrough/so101/SOURCES.md`](../walkthrough/so101/SOURCES.md), Apache-2.0. Robot model: The Robot Studio, Apache-2.0.
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab), Apache-2.0. G1 model from MuJoCo Menagerie, BSD-3-Clause.
- [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC), [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), which claims no rights over outputs such as the `humanoid` recording. The weights are not included.
- [ImitationLab-G1](https://huggingface.co/GeorgiaTech/ImitationLab-G1), CC BY-NC 4.0, following a LAFAN1 clip whose terms have not been checked. `getup.json.gz` is ignored by git for this reason.
- The ROBOTIS bags state no licence, so `groot.json.gz` is ignored by git too.

Model weights are not stored here. Re-recording means downloading them into `g1/weights/`, the third-party code into `g1/code/`, and the SO-101 model into `sim/`. Set `G1_ASSETS` to use a folder elsewhere that holds `weights/` and `code/`.
