# SO-101 pick and place

Camera footage and telemetry by hjkso1406 on Hugging Face, [Apache License 2.0](LICENSE-APACHE.txt).

- [π0.5](https://huggingface.co/datasets/hjkso1406/eval_pi05-so101-4tasks-aug_pick-place_40/tree/a20f37138f082989fb920da63db7a6eb036f845a)
- [SmolVLA](https://huggingface.co/datasets/hjkso1406/eval_smolvla-so101-4tasks-aug_pick-place_25/tree/fb4c31629061d1f97e993fee3b49b03226fcc09a)

The video compares episode 0 from each published evaluation. These are independent physical trials with the same instruction and different initial conditions. Model names follow the dataset labels. No checkpoints were run locally. The episode number serves as a pairing identifier in PolicyDiff. The recordings have no reward channel, so zero returns are placeholders.

The video combines the original 30 Hz base and wrist cameras with plots of measured gripper position. The slow-motion inset sequence aligns the first detected closing events. CLI scenes replay captured command output. The interactive report embeds resized base-camera frames and the six measured and six commanded joint channels. Gripper milestones are threshold crossings, not independently measured contact times.
