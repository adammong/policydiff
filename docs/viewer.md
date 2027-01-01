[PolicyDiff](../README.md) / [Guides](../README.md#guides)

# Replay and inspect recordings

## Install and launch

From a source checkout, run these commands in a virtual environment.

```bash
python -m pip install .
policydiff
```

Alternatively install a built wheel with `python -m pip install policydiff-*.whl`. Run `python -m policydiff` if the scripts folder is outside PATH. The viewer opens http://127.0.0.1:8765/. Use **Classic viewer** from the default demo for file import, evaluation summaries and the UR5e demo. Use Ctrl+C to quit.

```bash
policydiff serve pair.json --no-browser --port 8765
policydiff export comparison.html --file pair.json
policydiff export comparison.html --file pair.json --no-demos
policydiff export-site site_dir pair.json
policydiff check pair.json --tolerance 5
```

With no input recording, `policydiff export-site site_dir` opens Compare with a demo picker above the replay. Choose **Classic viewer** for joint heatmaps, file imports and evaluation summaries. Links with `?url=` and sites exported with a custom recording still open Classic directly.

Exports embed both the demos and the requested data by default; pass `--no-demos` to omit the bundled demos, or use `export-site` to write split static assets. A site lazily loads `arm.json.gz` and the humanoid, quadruped and bimanual demos (`humanoid.json.gz`, `quadruped.json.gz`, `bimanual.json.gz`), which only ship with `export-site`. Keep exports private when recordings are sensitive. The check command prints paired B minus A returns and duration differences. It exits 1 if any B return drops more than the tolerance in absolute reward units, 0 on pass and 2 for an input error. The demo has one lower return at seed 7. This is a screening threshold, not a significance test. Logs without rewards default to zero and cannot establish a reward regression.

## Notebooks (JupyterLab, Classic Notebook, VS Code, Colab)

Render the viewer inline in a sandboxed `<iframe srcdoc="...">` with no localhost server required:

```python
import policydiff

# Bundled Hopper demo (omits the large UR5e demo by default)
policydiff.show()

# From a .json or .json.gz recording path
policydiff.show("pair.json", height=640)

# From an episode dict, a list of episode dicts, or a (run_a, run_b, dt) tuple
policydiff.show((run_a, run_b, 0.02))
```

`demos=False` is the default so saved notebook outputs stay small; pass `demos=True` to include both bundled demos inside the iframe. `IPython` is imported lazily, so the base install remains dependency-free. When called inside an active IPython shell, `show()` calls `IPython.display.display(HTML(...))` and returns `None` to avoid duplicate output; outside a shell, it returns a wrapper implementing `_repr_html_()`. Use `policydiff.show_html(...)` when you want the escaped iframe HTML string directly.

## Interactive comparison

Run `policydiff` or `policydiff compare` after installation for the dark 3D Hopper replay. Drag to orbit, scroll to zoom, and scrub the signal chart to move both recordings. **Peak gap** jumps to the largest absolute difference in the selected signal over the shared frames. **Analyze** shows the frame values and candidate minus baseline differences. Select **Measured** or **Commands** to narrow the table and click a row to plot it. **Compare** returns to the full replay.

**Recordings** lists the loaded episodes. For a single recording, it also shows shortcuts to detected baseline events. On narrow screens, select the PolicyDiff logo to open the list. Use **Loop settings** beside the speed selector to set an interval in frames.

```bash
policydiff compare
policydiff compare pair.json
policydiff compare baseline.json candidate.json
policydiff compare pair.json --html review.html
```

Use **Add signal** to stack independently scaled charts. Scrub any chart to move all cursors. Switching the primary signal keeps the current frame. Selecting a stacked signal swaps it with the primary one. Changing episodes clears the stack.

**First divergence** finds the earliest stretch where the primary signal’s absolute gap exceeds the threshold continuously for the chosen duration. The default is 0.1 in the signal’s units for 100 ms. Each shared sample counts for one recording interval. Set duration to zero to include isolated spikes. On Hopper seed 42, the default settings jump to 1.464 s, before the height gap peaks at 2.416 s.

**All diverging signals** answers the same question for every state and action signal at once, so you don't have to guess which one to look at. It lists the signals whose gap exceeds 10% of their own range for 0.2 s, earliest first, with the largest gap during that first stretch in the signal's units and as a share of the range. Click an entry to select the signal and jump to that time. The list follows the alignment menu and says so. In **Raw time** it matches [`policydiff diff --divergence`](comparison.md#find-which-signal-diverged-first). The threshold and duration of **First divergence** do not change it.

Read it as a place to start looking. Healthy runs drift apart too, and the earliest signal is not necessarily the cause.

On recordings with detected gripper events, the viewer starts at the first close in the baseline, or the candidate if only it closes. Choose **Gripper events** to jump to a threshold crossing. A close indicates a signal drop and cannot confirm contact. Other recordings start at the peak gap in the first signal.

When both recordings have camera frames, switch from **Split** to **Wipe** and drag the divider. A missing frame or the end of a run temporarily restores the split view. The timeline still spans the longer recording.

Select a paired gripper event below the chart to compare the original times. **Align this event** shifts the two runs by a constant offset and plays their shared interval at the same speed. **Restore original timing** returns to the baseline event. To align a sequence of events instead, choose **Milestones** in the alignment menu.

Each view shows its run's outcome. The failure navigator flags a run, baseline or candidate, that ended before the other one or whose outcome reports a failure: words such as fell, terminated, collision or no success. Falls and collisions are not ranked against each other. A run that ended early says when its recording ended. Otherwise a failure has a time only if the outcome states one, such as "Failed: fell at step 90", counting steps from 1. Without one the viewer says the time is not recorded and the flag opens the episode at the start. It does not guess falls from signals.

**Gap > 40%** flags the signal whose gap, averaged over the shared samples, is the largest share of that signal's own range across both runs. Change the percentage in **Avg gap %**. A signal that barely moves can be flagged for a small steady offset, because the offset is large next to its range. The reward is left out.

The chart labels the top, middle and bottom of the selected signal's range. Left and Right step one frame, including after you click a button or a chart. Space plays and pauses, unless a button, link or heading has focus, where it activates that control. Text fields, menus and other sliders keep their own keys.

**Motion start** trims the idle time before each run leaves its starting pose. Both runs are held to the same distance threshold, so runs that start the same way are not shifted apart.

The first run is the baseline. The failure navigator prioritizes suspicious episodes by default: a candidate-only failure comes before one both runs share, then baseline-only ones, and large gaps and lower returns add to the order. Choose **Return change** to sort by candidate return minus baseline return, lowest first. Two input files must each contain single-run recordings with matching task and seed. The viewer replays saved data locally and does not execute policies. Generic recordings show camera frames or signal values. Recordings with robot models or skeletons open in the existing viewer, which also remains available via `policydiff serve`.

### SAC vs TD3 in MuJoCo Hopper

Watch SAC and TD3 hop side by side on seed 42. **Peak Δ** jumps to the largest gap in torso height. **Overlay** shows where the robots diverge, and **Same input** compares the actions both policies predict from SAC’s observations.

[![PolicyDiff replay comparing SAC and TD3 in MuJoCo Hopper](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.gif)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4)

[Watch the full 17-second demo (MP4)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/demo.mp4)

## Investigate a failure in the classic viewer

Run `policydiff serve` to follow these steps.

1. Start on seed 42. Press **Peak Δ** on Torso height. At step 302 (2.416 s) SAC is at 0.709 m and TD3 at 1.333 m. SAC terminates on the next transition. Step times are pre-action, so the last recorded pose precedes the terminal state by 8 ms.
2. Select **Overlay** to lock both robots to world coordinates. The two panels in split mode track each torso independently. Paths trace torso centers. The drawings use measured capsule endpoints with decorative shading and a perspective grid.
3. Compare **Actions** with **Same input**. Actions shows executed controls on each independent rollout. Same input shows deterministic predictions of both actors on A’s observation at each step. The scenes always show the original rollouts. Select Hip action and press **Peak Δ** again. Large differences identify moments to investigate and do not establish causality.
4. Click a graph to seek, or use Space and the arrow keys. The gold marker denotes maximum absolute difference for the current signal on matching samples. The timeline includes the longer run. Ended runs hold their final pose and have no further signal values. Choose **Evaluations** to compare seed 7 where both survive 1,000 steps.

## Video with both robots in one scene

```bash
python -m pip install '.[overlay]'
policydiff video pair.json.gz -o both.mp4
policydiff video pair.json.gz -o both.mp4 --seed 2 --speed 0.5 --azimuth 120 --elevation -20 --zoom 1.5
```

MuJoCo draws both robots in one scene and saves an MP4. The first is blue and solid, the second orange and see-through. Where they are in the same place, only the first shows. The camera follows both.

It needs a paired recording with a 3D model, such as the bundled `policydiff/arm.json.gz`, but not the robot's own model file. It replays the recorded motion. No physics or policy is run, so the robots pass through each other. Between two samples, positions are interpolated. A run that ends first stays where it stopped, and its label says when. Scenery that is in the same place in both runs is drawn once. If it differs, such as a cube only one robot moved, the second one is see-through too.

In Python, use `policydiff.video.save_video(episode, 'both.mp4', size=(1920, 1080))`. On a machine without a screen, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

## 3D playback and joint heatmaps

[![UR5e arm replay with per-joint differences and aligned heatmap strips](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4)

[Watch the arm walkthrough](https://raw.githubusercontent.com/adammong/policydiff/main/demos/arm-demo.mp4) or run `policydiff serve --arm`. Pick a demo from the menu above the 3D views. Hopper and UR5e run offline in the base install. The UR5e example compares a nominal controller with a scripted 180 ms delay in MuJoCo. Hopper uses the trained SAC and TD3 checkpoints. Sites written by `export-site`, including the [hosted demo](https://adammong.github.io/policydiff/), add three longer-horizon environments:

- **Unitree G1 · Crowded plaza**: two real pretrained RL locomotion policies (`unitree_rl_lab` 29-DoF 5-frame history MLP vs `unitree_rl_gym` 12-DoF recurrent LSTM with a 0.8 s gait phase clock) share a closed-loop crowd-avoidance navigator across an 18 s plaza with pillars, planters, curbs and seven moving pedestrians (two seeds).
- **Unitree Go2 · Obstacle course**: two real pretrained RL quadruped policies from `fan-ziqi/rl_sar` (HIMLoco with 6-frame observation history and latent velocity estimator vs RobotLab single-frame normalized MLP) traverse an 18 s course with slalom crates, rubble sleepers, stepped decks and moving utility carts (two seeds).
- **ALOHA · Cluttered assembly**: two arms sort an orange bar and a cyan block over a central partition barrier and around a canister obstacle into two target bins over 17.6 s. Policy A uses obstacle-clearing arcs and closed-loop right-gripper grasp checks; Policy B uses direct low-clearance IK waypoints and releases Stage 2 0.7 s early.

Regenerate them with `examples/example_arm.py`, `examples/example_humanoid.py`, `examples/example_quadruped.py` and `examples/example_bimanual.py` (see [model sources](SOURCES.md)).

1. Drag either view to orbit both cameras, scroll to zoom, and double-click to reset. **Overlay** shows A solid and B translucent in world coordinates. Disable **Joint heatmap** for original material colors in split view.
2. Click a link to inspect its joint in the chart when its name matches a signal. Drag across a heat strip to scrub or use the peak button to seek the earliest maximum. For example, the arm's elbow peaks at 3.280 seconds.
3. Choose joint position or executed action. Hopper also offers same-input predictions. Motion always shows the original runs. Heat is the absolute A/B difference at each matching sample, using raw joint coordinates without angle wrapping. Blue is zero and red is the maximum over all displayed joints **of that unit** across the shared interval. Colors are relative within an episode. Values outside the overlap are unavailable. Fixed descendants inherit the nearest mapped joint's color. On multi-joint bodies, color represents the largest normalized difference.
4. Use `policydiff export arm.html --arm` to share a standalone viewer. Rendering needs WebGL 2. Without it, signal strips remain available alongside the fallback view.

### Attach your own robot

Install `python -m pip install '.[sim]'` in the checkout. For a generic recording whose state columns match the model's scalar joint names, use:

```bash
policydiff serve pair.json --model robot.urdf
policydiff export replay.html --file pair.json --model robot.xml --action-unit rad
```

Provide radians for hinges and meters for slides. Only specify an action unit for commands in one common unit with exact joint names. For free joints, ball joints, or custom state ordering, attach poses in Python before saving.

```python
from policydiff import attach_model, save

# a and b are populated Run objects. Each qpos array has shape (frames, model.nq).
attach_model(a, "robot.xml", qpos_a)
attach_model(b, "robot.xml", qpos_b)
save("pair.json", a, b, dt=0.02, task="Reach")
```

The exporter accepts local URDF, xacro, Gazebo SDF (`.sdf`), MJCF or a compiled MjModel. It embeds triangle geometry, primitive shapes, colors and body transforms. Visual-only geometry is preferred per body. Pass `groups=[2]` for models that use group 2 for visuals. Free and ball joints animate but have no scalar heat strip. World scenery, textures, deformable objects and physics simulation in the browser are outside this viewer. Exports include robot geometry, so check permissions before sharing.

#### ROS and Gazebo descriptions: xacro, SDF, package://, model:// and Collada meshes

Install `python -m pip install '.[sim,urdf]'` to load robot descriptions straight from a ROS package or Gazebo model folder, without a ROS or Gazebo install.

```bash
policydiff serve pair.json --model ur_description/urdf/ur.urdf.xacro \
    --xacro-arg ur_type:=ur5e --xacro-arg name:=ur
policydiff serve pair.json --model robot.urdf --package my_robot=~/ws/src/my_robot
policydiff serve pair.json --model my_robot/model.sdf --package my_robot=~/models/my_robot
```

- **xacro**. Files ending in `.xacro` are expanded first. Pass arguments with repeated `--xacro-arg name:=value`, or `xacro_args={"ur_type": "ur5e"}` in Python. `$(find pkg)` uses the same package lookup as mesh URIs.
- **Gazebo SDF**. Standalone `.sdf` `<model>` files are converted to URDF (links, poses including `relative_to`, inertials, box/cylinder/capsule/sphere/mesh visuals, diffuse colors, and `revolute`, `continuous`, `prismatic`, `fixed`, `ball`, and `universal` joints) and then flow through the mesh pipeline. `<world>` files are rejected and `<plugin>` tags are ignored.
- **Mesh URIs**. `package://pkg/...` resolves from `--package pkg=DIR` (`packages={"pkg": DIR}` in Python), then a `package.xml` named `pkg` in a folder above the description or next to one of those folders, then `ROS_PACKAGE_PATH`, then `AMENT_PREFIX_PATH/share/pkg`. `model://name/...` resolves from `--package name=DIR`, then a local `model.config` in a folder above the description or next to one of those folders, then `GZ_SIM_RESOURCE_PATH`, `IGN_GAZEBO_RESOURCE_PATH`, and `GAZEBO_MODEL_PATH`. `file://` URIs and absolute paths load as given. Remote URLs are rejected.
- **Collada and other formats**. MuJoCo reads STL, OBJ and MSH directly. Other meshes, including `.dae`, are converted to OBJ with trimesh while loading. Collada files are scaled by their `<unit meter>` and rotated from their `<up_axis>` (Y up by default) to Z up, matching RViz. A Collada visual with several materials becomes one part per color, so a UR arm keeps its blue caps. An explicit URDF `<material>` wins over embedded colors when the mesh has a single color. Textures are not carried over.
- **Inertia**. Only kinematics are used. Links without `<inertial>` get a tiny placeholder mass so visual-only descriptions compile. Set `boundmass` or `boundinertia` in a `<mujoco><compiler>` block to override.

Use `policydiff.load_model(path, packages=..., xacro_args=...)` to get the MjModel once and pass it to `attach_model` for every run.
