"""Regenerate the ALOHA bimanual handover demo from a local MuJoCo Menagerie checkout.

    python examples/example_bimanual.py /path/to/mujoco_menagerie/aloha

The left arm picks a bar off the table from above and lifts it to the middle.
The right arm grasps the free end from the side, the left gripper lets go, and
the right arm sets the bar down. The candidate opens the left gripper 0.7 s
early, before the right gripper has closed, so the bar drops mid-handover.
Joint targets come from damped least-squares IK through scripted waypoints.
Arm links use gravity compensation, standing in for the real servos' holding
torque. These are scripted controllers, not learned policies.
"""

import gzip
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from policydiff import Run, attach_model, save

sys.path.insert(0, str(Path(__file__).parent))
from demo_meshes import shrink  # noqa: E402

DT, SECONDS = 0.02, 7.6
ARM = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
OPEN, CLOSE = 0.037, 0.002
BAR_START = [-0.15, 0, 0.014, 1, 0, 0, 0]
GOAL = np.array([0.02, 0, 0.014])
LIFT, GRASP_Z = 0.20, 0.012
EARLY_RELEASE = 3.7


def build(root):
    spec = mj.MjSpec.from_file(str(root / "scene.xml"))
    for body in spec.bodies:
        if body.name.startswith(("left/", "right/")):
            body.gravcomp = 1
    bar = spec.worldbody.add_body(name="bar", pos=BAR_START[:3])
    bar.add_freejoint(name="bar")
    bar.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.13, 0.014, 0.014],
        rgba=[0.92, 0.42, 0.18, 1],
        mass=0.04,
        friction=[2, 0.05, 0.001],
        condim=4,
    )
    return spec.compile()


def start_qpos(model):
    q = model.key_qpos[0].copy()
    adr = model.joint("bar").qposadr[0]
    q[adr : adr + 7] = BAR_START
    return q


def gripper_frame(side):
    if side == "right":  # horizontal approach along -x, fingers closing along y
        x, y = np.array([-1.0, 0, 0]), np.array([0, -1.0, 0])
    else:  # top-down approach
        x, y = np.array([0, 0, -1.0]), np.array([0, 1.0, 0])
    return np.column_stack([x, y, np.cross(x, y)])


def ik(model, data, side, pos, q0):
    qa = [model.joint(f"{side}/{j}").qposadr[0] for j in ARM]
    va = [model.joint(f"{side}/{j}").dofadr[0] for j in ARM]
    goal, site = gripper_frame(side), model.site(f"{side}/gripper").id
    data.qpos[:] = q0
    for _ in range(400):
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        rot = data.site_xmat[site].reshape(3, 3)
        err = np.r_[
            pos - data.site_xpos[site],
            0.5 * sum(np.cross(rot[:, i], goal[:, i]) for i in range(3)),
        ]
        if np.linalg.norm(err) < 1e-6:
            break
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mj.mj_jacSite(model, data, jp, jr, site)
        jac = np.r_[jp[:, va], jr[:, va]]
        data.qpos[qa] += jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
    if np.linalg.norm(err) > 1e-3:
        raise RuntimeError(f"IK did not converge for {side} at {pos}")
    return data.qpos[qa].copy()


def waypoints(early_release):
    """(time, gripper-site target or 'home', gripper command) per arm."""
    hold = (-0.13, 0, LIFT)
    left = [
        (0, "home", OPEN),
        (1.0, (-0.22, 0, 0.12), OPEN),
        (1.6, (-0.22, 0, GRASP_Z), OPEN),
        (2.0, (-0.22, 0, GRASP_Z), CLOSE),
        (3.0, hold, CLOSE),
        (4.4, hold, CLOSE),
        (4.8, hold, OPEN),
        (5.4, (-0.16, 0, LIFT + 0.1), OPEN),
        (7.0, "home", OPEN),
    ]
    if early_release is not None:
        left = [k for k in left if k[0] < early_release] + [
            (early_release, hold, CLOSE),
            (early_release + 0.4, hold, OPEN),
            (5.4, (-0.16, 0, LIFT + 0.1), OPEN),
            (7.0, "home", OPEN),
        ]
    right = [
        (0, "home", OPEN),
        (2.4, "home", OPEN),
        (3.4, (0.16, 0, LIFT), OPEN),
        (4.0, (0.045, 0, LIFT), OPEN),
        (4.4, (0.045, 0, LIFT), CLOSE),
        (4.8, (0.045, 0, LIFT), CLOSE),
        (5.8, (0.12, 0, 0.07), CLOSE),
        (6.2, (0.12, 0, 0.07), OPEN),
        (6.6, (0.22, 0, 0.12), OPEN),
        (7.0, "home", OPEN),
    ]
    return left, right


def joint_track(model, keys, side):
    data, prev = mj.MjData(model), start_qpos(model)
    qa = [model.joint(f"{side}/{j}").qposadr[0] for j in ARM]
    home = prev[qa].copy()
    track = []
    for t, pos, grip in keys:
        q = home if pos == "home" else ik(model, data, side, np.array(pos), prev)
        prev = prev.copy()
        prev[qa] = q
        track.append((t, q, grip))
    return track


def sample(track, t):
    """Minimum-jerk interpolation between joint-space waypoints."""
    for (t0, q0, g0), (t1, q1, g1) in zip(track, track[1:]):
        if t <= t1:
            s = min(max((t - t0) / (t1 - t0), 0), 1)
            s = s**3 * (10 - 15 * s + 6 * s * s)
            return np.r_[q0 + (q1 - q0) * s, g0 + (g1 - g0) * s]
    return np.r_[track[-1][1], track[-1][2]]


root = Path(sys.argv[1])
model = build(root)
substeps = round(DT / model.opt.timestep)
assert abs(model.opt.timestep * substeps - DT) < 1e-9
actuators = [model.actuator(i).name for i in range(model.nu)]
# Action heatmaps need one command per exported joint: each finger follows its gripper.
joint_names = [
    model.joint(j).name
    for j in range(model.njnt)
    if model.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
]
joint_cols = [model.jnt_qposadr[model.joint(n).id] for n in joint_names]
actuator_for = {
    n: actuators.index(n) if n in actuators else actuators.index(n.split("/")[0] + "/gripper")
    for n in joint_names
}

runs, outcomes = [], []
for label, early in (("Nominal", None), ("Early release", EARLY_RELEASE)):
    left, right = waypoints(early)
    tl, tr = joint_track(model, left, "left"), joint_track(model, right, "right")
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:] = start_qpos(model)
    run = Run(label)
    poses = []
    for step in range(int(SECONDS / DT) + 1):
        t = step * DT
        ctrl = np.r_[sample(tl, t), sample(tr, t)]
        bar = data.body("bar").xpos.copy()
        state = {
            "bar height": float(bar[2]),
            **{n: float(data.qpos[c]) for n, c in zip(joint_names, joint_cols)},
        }
        action = {n: float(ctrl[actuator_for[n]]) for n in joint_names}
        run.log(state, action, -float(np.linalg.norm(bar - GOAL)))
        poses.append(data.qpos.copy())
        data.ctrl[:] = ctrl
        mj.mj_step(model, data, nstep=substeps)
    placed = np.linalg.norm(data.body("bar").xpos - GOAL) < 0.03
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
    outcomes.append("Placed" if placed else "Dropped")

path = Path("bimanual.json")
save(path, *runs, dt=DT, task="ALOHA · Bar handover", outcomes=tuple(outcomes))
out = Path(__file__).resolve().parents[1] / "policydiff" / "bimanual.json.gz"
out.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
path.unlink()
print(f"{out} {out.stat().st_size / 1e6:.2f} MB · outcomes {outcomes}")
