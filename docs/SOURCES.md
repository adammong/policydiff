# Model sources

- [SAC Hopper-v3](https://huggingface.co/sb3/sac-Hopper-v3) — SB3 zip metadata: SAC MLP policy, 11 observation inputs, 3 bounded actions, 2×256 hidden layers (ReLU); 1,000,000 timesteps. Zip metadata records `use_sde: false`, learning rate 3e-4, batch size 256, γ=0.99, τ=0.005, automatic entropy coefficient.
  - `sac.zip` SHA-256: `79157a5e47acb2a89d272891d3573040ab2638f592f440989365638084a3fd54`
- [TD3 Hopper-v3](https://huggingface.co/sb3/td3-Hopper-v3) — SB3 zip metadata: TD3 MLP policy, 11 observation inputs, 3 bounded actions, hidden layers of width 400 and 300 (ReLU); 1,000,000 timesteps. Zip metadata records batch size 256, γ=0.99, τ=0.005, target policy noise 0.2, noise clip 0.5, policy delay 2.
  - `td3.zip` SHA-256: `485b7c8f76dac287a19338604d0f40913a74928cee5ffa42775993ae45ac241e`

Layer widths were verified from actor tensor sizes and hyperparameters from archive metadata; model weight and optimizer pickle files were not loaded or executed. Both archives report Stable-Baselines3 1.5.1a8.

## UR5e demonstration and rendering

The [MuJoCo Menagerie UR5e model](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/universal_robots_ur5e) supplies the visual OBJ meshes and actuator settings. Copyright 2018 ROS Industrial Consortium, distributed under the [BSD 3-Clause terms](../policydiff/UR5e-LICENSE.txt). The packaged arm recording includes compiled mesh coordinates, faces, material colors, the license and simulated poses. To regenerate, install the sim extra and run `python examples/example_arm.py /path/to/mujoco_menagerie/universal_robots_ur5e` from the checkout. Both controllers follow the same scripted joint targets. Run B receives targets 180 ms later. The reward is the negative Euclidean norm of the joint tracking error against the undelayed target at each sample.

## Humanoid, quadruped and bimanual demonstrations

The [MuJoCo Menagerie Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/unitree_g1), [Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/unitree_go2) and [ALOHA](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/aloha) models (commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`) supply the robot meshes and inertial properties under the BSD 3-Clause terms of [Unitree G1](../policydiff/G1-LICENSE.txt), [Unitree Go2](../policydiff/GO2-LICENSE.txt) and [Trossen Robotics](../policydiff/ALOHA-LICENSE.txt). Meshes are decimated with `fast-simplification` and coordinates are rounded so each hosted demo stays compact.

- **Humanoid (`Unitree G1 · Crowded plaza`)**: compares two real pretrained RL locomotion policies sharing a closed-loop crowd-avoidance velocity navigator across an 18 s plaza course (pillars, planters, curbs and seven moving pedestrians, 2 seeds at `dt = 0.06 s`):
  - **RL Lab 29-DoF (MLP)**: `deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx` from [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3) (commit `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3`, [Apache-2.0](../policydiff/UNITREE-RL-LAB-LICENSE.txt)).
  - **RL Gym 12-DoF (LSTM)**: `deploy/pre_train/g1/motion.pt` from [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) (commit `276801e46c5d433564f24658bac64f254b7d2d4b`, [BSD-3-Clause](../policydiff/UNITREE-RL-GYM-LICENSE.txt)), with the upper 17 joints held at a neutral pose via PD.
  - Regenerate with `pip install '.[sim]' fast-simplification onnxruntime 'torch<2.11' pyyaml` and `python examples/example_humanoid.py /path/to/mujoco_menagerie/unitree_g1 --assets /path/to/pd-assets`.
- **Quadruped (`Unitree Go2 · Obstacle course`)**: compares two real pretrained RL locomotion policies from [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39) (commit `376d42c9b128f963ab08579762d5a216a976ce39`, [Apache-2.0](../policydiff/RL-SAR-LICENSE.txt)) sharing a closed-loop obstacle-avoidance navigator across an 18 s course (slalom crates, rubble sleepers, stepped platform decks and moving utility carts, 2 seeds at `dt = 0.04 s`):
  - **HIMLoco (history + est.)**: `policy/go2/himloco/himloco.pt` (6-frame observation history with latent velocity estimator).
  - **RobotLab (MLP)**: `policy/go2/robot_lab/policy.pt` (single-frame normalized MLP).
  - Regenerate with `python examples/example_quadruped.py /path/to/mujoco_menagerie/unitree_go2 --assets /path/to/pd-assets`.
- **Bimanual (`ALOHA · Cluttered assembly`)**: adds a matte workbench deck, central partition barrier, left-side canister obstacle, two rimmed sorting bins and two manipulable bars (`bar`, `block`) over a 17.6 s horizon (`dt = 0.04 s`). Arm links use gravity compensation in place of servo holding torque. Policy A uses obstacle-clearing elevated arcs and closed-loop right-gripper grasp checks; Policy B uses direct low-clearance IK waypoints and releases Stage 2 0.7 s early. Regenerate with `python examples/example_bimanual.py /path/to/mujoco_menagerie/aloha`.

[Three.js 0.160.1](https://www.npmjs.com/package/three/v/0.160.1) is bundled as build/three.min.js for offline WebGL rendering under the [MIT license](../policydiff/three-LICENSE.txt).
