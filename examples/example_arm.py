"""Regenerate the UR5e example from a local MuJoCo Menagerie checkout."""

import gzip
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from policydiff import Run, attach_model, save

root = Path(sys.argv[1])
model = mj.MjModel.from_xml_path(str(root / "ur5e.xml"))
names = [model.joint(i).name for i in range(model.njnt)]
runs = []
for delay in (0, 0.18):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    run = Run("Nominal" if not delay else "180 ms delay")
    poses = []
    for step in range(201):
        t = step * 0.02

        def target(t):
            phase = math.pi * max(0, t) / 2
            return model.key_qpos[0] + np.array(
                [
                    0.85 * math.sin(phase),
                    0.38 * math.sin(phase),
                    -0.73 * math.sin(phase * 2),
                    0.35 * math.sin(phase * 2),
                    0.46 * math.sin(phase),
                    0.1 * math.sin(phase * 3),
                ]
            )

        data.ctrl[:] = target(t - delay)
        poses.append(data.qpos.copy())
        run.log(
            dict(zip(names, data.qpos)),
            dict(zip(names, data.ctrl)),
            -np.linalg.norm(data.qpos - target(t)),
        )
        mj.mj_step(model, data, nstep=10)
    runs.append(
        attach_model(
            run,
            model,
            poses,
            groups=[2],
            action_unit="rad",
            attribution=(root / "LICENSE").read_text(),
        )
    )
assert abs(model.opt.timestep * 10 - 0.02) < 1e-8
path = Path("arm.json")
save(path, *runs, dt=0.02, task="UR5e · Tracking")
Path("policydiff/arm.json.gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))
