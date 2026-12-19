"""Regenerate the Unitree G1 humanoid demo from a local MuJoCo Menagerie checkout.

    python examples/example_humanoid.py /path/to/mujoco_menagerie/unitree_g1

Both whole-body controllers command the same squat: the G1 lowers into a deep
squat with its arms reaching forward, then stands back up. The candidate
scales its hip-pitch commands to 30%, the kind of slip a retargeting or
action-normalisation change can introduce. Without enough hip flexion its
centre of mass drifts behind the feet, and it falls about two seconds in,
partway down the squat. These are scripted controllers, not learned policies.
"""

import gzip
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from policydiff import Run, attach_model, save

sys.path.insert(0, str(Path(__file__).parent))
from demo_meshes import shrink  # noqa: E402

DT, SECONDS, HIP_SCALE = 0.02, 6.0, 0.3

root = Path(sys.argv[1])
model = mj.MjModel.from_xml_path(str(root / "scene.xml"))
names = [model.actuator(i).name for i in range(model.nu)]
col = {name: i for i, name in enumerate(names)}
stand = model.key_ctrl[0].copy()
substeps = round(DT / model.opt.timestep)
assert abs(model.opt.timestep * substeps - DT) < 1e-9


def squat(t):
    """0 → 1 → 0 over four seconds, starting after half a second of standing."""
    return 0.5 - 0.5 * math.cos(2 * math.pi * min(max(t - 0.5, 0), 4) / 4)


def target(t, hip_scale=1.0):
    q = stand.copy()
    s = squat(t)
    depth = 0.6 * s
    for side in ("left", "right"):
        q[col[f"{side}_hip_pitch_joint"]] -= hip_scale * depth
        q[col[f"{side}_knee_joint"]] += 2 * depth
        q[col[f"{side}_ankle_pitch_joint"]] -= depth
        q[col[f"{side}_shoulder_pitch_joint"]] -= 1.2 * s
    return q


runs, outcomes = [], []
for label, hip_scale in (("Nominal", 1.0), ("Hip pitch ×0.3", HIP_SCALE)):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    run = Run(label)
    poses, fell = [], False
    for step in range(int(SECONDS / DT) + 1):
        t = step * DT
        ctrl = target(t, hip_scale)
        joints = data.qpos[7:]
        height = float(data.qpos[2])
        fell |= height < 0.45
        state = {"pelvis height": height, **dict(zip(names, joints))}
        # Alive bonus while the pelvis is up, minus tracking error to the nominal squat.
        reward = float(height > 0.45) - float(np.linalg.norm(joints - target(t)))
        run.log(state, dict(zip(names, ctrl)), reward)
        poses.append(data.qpos.copy())
        data.ctrl[:] = ctrl
        mj.mj_step(model, data, nstep=substeps)
    runs.append(
        shrink(
            attach_model(
                run,
                model,
                poses,
                action_unit="rad",
                attribution=(root / "LICENSE").read_text(),
            )
        )
    )
    outcomes.append("Fell" if fell else "Completed")

path = Path("humanoid.json")
save(path, *runs, dt=DT, task="Unitree G1 · Squat", outcomes=tuple(outcomes))
out = Path(__file__).resolve().parents[1] / "policydiff" / "humanoid.json.gz"
out.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
path.unlink()
print(f"{out} {out.stat().st_size / 1e6:.2f} MB · outcomes {outcomes}")
