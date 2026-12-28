# Five robot models on LIBERO-10

GR00T N1.7, Cosmos3 Edge, MolmoAct2, X-VLA and SmolVLA on the same simulated tasks, drawn in one scene. LIBERO-10 has ten long tasks, most with two steps. Each model ran each task from the same three starting states, so 30 episodes per model. Every episode stops after 520 steps (26 s).

[![Five robot arms overlaid at 20 s, with two finished and three still reaching for the second moka pot](preview.jpg)](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/five-policies.mp4)

Both moka pots, start 2. Cosmos3 Edge finishes at 18.0 s and X-VLA at 18.8 s. The other three place the first pot and run out of time on the second. [Watch it](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/five-policies.mp4), or [the soup and sauce task](https://raw.githubusercontent.com/adammong/policydiff/main/walkthrough/libero-10/soup-and-sauce.mp4), start 0, where only SmolVLA fails. Both play at 2× speed.

## Results

| Model | Solved | 95% Wilson interval | Median time when solved | Compute per step |
|---|---|---|---|---|
| Cosmos3 Edge | 30 of 30 | 89–100% | 11.8 s | 0.49 s |
| GR00T N1.7 | 28 of 30 | 79–98% | 11.7 s | 0.11 s |
| X-VLA | 28 of 30 | 79–98% | 12.0 s | 0.05 s |
| MolmoAct2 | 25 of 30 | 66–93% | 12.1 s | 0.15 s |
| SmolVLA | 20 of 30 | 49–81% | 12.0 s | 0.03 s |

Thirty episodes are too few to rank the top four. Only the gap between Cosmos3 Edge and SmolVLA holds up after correcting for the ten pairs compared (exact McNemar test, p = 0.002). Compute per step is the median across episodes, in wall time on an Apple M5 with 24 GB, including the simulator.

Solved out of three starts:

| Task | GR00T N1.7 | Cosmos3 Edge | MolmoAct2 | X-VLA | SmolVLA |
|---|---|---|---|---|---|
| Alphabet soup and tomato sauce in the basket | 3 | 3 | 3 | 3 | 1 |
| Cream cheese and butter in the basket | 3 | 3 | 3 | 3 | 2 |
| Turn on the stove, moka pot on it | 3 | 3 | 3 | 3 | 3 |
| Black bowl in the bottom drawer, close it | 3 | 3 | 1 | 1 | 3 |
| Two mugs on two plates | 3 | 3 | 3 | 3 | 1 |
| Book in the back of the caddy | 3 | 3 | 3 | 3 | 2 |
| Mug on the plate, pudding beside it | 3 | 3 | 3 | 3 | 2 |
| Alphabet soup and cream cheese in the basket | 3 | 3 | 3 | 3 | 1 |
| Both moka pots on the stove | 1 | 3 | 1 | 3 | 2 |
| Mug in the microwave, close it | 3 | 3 | 2 | 3 | 3 |

[results.csv](results.csv) has every episode, with the time each model's hand or gripper first splits from GR00T N1.7.

## Open one in PolicyDiff

The viewer compares two runs at a time. It counts time from the first step at 0 s, so Cosmos3 Edge finishes at 17.95 s there. This opens GR00T N1.7 and Cosmos3 Edge on the moka pots, start 2. The file holds hand position, gripper and actions, with no 3D model or video:

```bash
policydiff compare walkthrough/libero-10/groot-vs-cosmos3.json.gz
```

## Checkpoints

- [GR00T N1.7](https://huggingface.co/nvidia/gr00t17-lerobot-libero_10-640/tree/5ee08ab09fac5c5ef2388a14c882ea825ac861db), fine-tuned on LIBERO-10 only
- [Cosmos3 Edge](https://huggingface.co/lerobot/Cosmos3-Edge-Policy-LIBERO/tree/9d4de4350e416c12babc9a42db01ab0c5df9f82f)
- [MolmoAct2](https://huggingface.co/allenai/MolmoAct2-LIBERO-LeRobot/tree/f0c5a9567c2b72faadec901e16e055c8b098c2f5)
- [X-VLA](https://huggingface.co/lerobot/xvla-libero/tree/8e6aeef01f634f5d3b5be4340328f19cc2c25a65)
- [SmolVLA](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d)

## What to know before quoting these

- **Not comparable with published scores.** These runs use MuJoCo 3.3.7. The Cosmos3 card used 2.3.7 and warns that 3.x changes results on tasks with a lot of contact.
- **One run per start.** The models sample their actions, so a rerun can flip an episode.
- **GR00T's tokenizer comes from Qwen3-VL-2B.** The checkpoint names `nvidia/Cosmos-Reason2-2B`, which needs a Hugging Face login and is built on Qwen3-VL-2B. The two were not compared.
- **Different control for X-VLA.** It sends absolute hand poses and the others send relative ones, so compare its motion, not its action values.
- **The overlay replays recordings.** Each arm ran alone. The arms and the objects they moved are tinted by model.

## Run it again

Needs Python 3.12 and about 50 GB of disk space. Run from the repository root:

```bash
python -m pip install . "lerobot[smolvla,groot,cosmos3,molmoact2,xvla,libero]==0.7.1" hf-libero mujoco==3.3.7 av pillow
for model in smolvla xvla groot cosmos3 molmoact2; do
  python walkthrough/libero-10/record.py $model --tasks 0 1 2 3 4 5 6 7 8 9 --episodes 3
done
python walkthrough/libero-10/results.py            # scores, results.csv and PolicyDiff pairs
python walkthrough/libero-10/overlay.py 8 2 walkthrough/libero-10/rec/out.mp4  # task 8, start 2
```

The scripts download the latest version of each checkpoint. They have only been run on macOS. The scenes come from [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (code under the MIT License).
