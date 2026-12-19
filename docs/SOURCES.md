# Model sources

- [SAC Hopper-v3](https://huggingface.co/sb3/sac-Hopper-v3) — SB3 zip metadata: SAC MLP policy, 11 observation inputs, 3 bounded actions, 2×256 hidden layers (ReLU); 1,000,000 timesteps. Zip metadata records `use_sde: false`, learning rate 3e-4, batch size 256, γ=0.99, τ=0.005, automatic entropy coefficient.
  - `sac.zip` SHA-256: `79157a5e47acb2a89d272891d3573040ab2638f592f440989365638084a3fd54`
- [TD3 Hopper-v3](https://huggingface.co/sb3/td3-Hopper-v3) — SB3 zip metadata: TD3 MLP policy, 11 observation inputs, 3 bounded actions, hidden layers of width 400 and 300 (ReLU); 1,000,000 timesteps. Zip metadata records batch size 256, γ=0.99, τ=0.005, target policy noise 0.2, noise clip 0.5, policy delay 2.
  - `td3.zip` SHA-256: `485b7c8f76dac287a19338604d0f40913a74928cee5ffa42775993ae45ac241e`

Layer widths were verified from actor tensor sizes and hyperparameters from archive metadata; model weight and optimizer pickle files were not loaded or executed. Both archives report Stable-Baselines3 1.5.1a8.

## UR5e demonstration and rendering

The [MuJoCo Menagerie UR5e model](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/universal_robots_ur5e) supplies the visual OBJ meshes and actuator settings. Copyright 2018 ROS Industrial Consortium, distributed under the [BSD 3-Clause terms](../policydiff/UR5e-LICENSE.txt). The packaged arm recording includes compiled mesh coordinates, faces, material colors, the license and simulated poses. To regenerate, install the sim extra and run `python examples/example_arm.py /path/to/mujoco_menagerie/universal_robots_ur5e` from the checkout. Both controllers follow the same scripted joint targets. Run B receives targets 180 ms later. The reward is the negative Euclidean norm of the joint tracking error against the undelayed target at each sample.

## Humanoid and bimanual demonstrations

The [MuJoCo Menagerie Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/unitree_g1) and [ALOHA](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/aloha) models supply the meshes and actuator settings, under the BSD 3-Clause terms of [Unitree Robotics](../policydiff/G1-LICENSE.txt) and [Trossen Robotics](../policydiff/ALOHA-LICENSE.txt). Meshes are decimated to at most 1,500 triangles each and coordinates are rounded to 10 µm to keep each recording under 1 MB. Regenerate with `pip install fast-simplification` and the sim extra, then run `python examples/example_humanoid.py /path/to/mujoco_menagerie/unitree_g1` or `python examples/example_bimanual.py /path/to/mujoco_menagerie/aloha` from the checkout.

- **Humanoid**: both position controllers command the same squat from the `stand` keyframe. Run B scales its hip-pitch targets to 30%. The reward is an alive bonus (pelvis above 0.45 m) minus the joint tracking error against the nominal squat.
- **Bimanual**: a 26 cm bar is added to the scene, and the arm links use gravity compensation in place of the real servos' holding torque. Joint targets come from damped least-squares IK through scripted gripper waypoints. Run B opens the left gripper 0.7 s early. The reward is the negative distance from the bar to where run A places it.

[Three.js 0.160.1](https://www.npmjs.com/package/three/v/0.160.1) is bundled as build/three.min.js for offline WebGL rendering under the [MIT license](../policydiff/three-LICENSE.txt).
