"""Regenerate the ALOHA cluttered bimanual assembly demo.

    python examples/example_bimanual.py /path/to/mujoco_menagerie/aloha

Two objects start on the left intake bay behind a central partition barrier
and a left-side canister obstacle:

- Stage 1 (orange bar): lift over the center partition, hand over to the right
  arm, and place into the teal sorting tray (Bin 1).
- Stage 2 (cyan block): route around the canister, lift over the partition,
  hand over to the right arm, and place into the amber sorting tray (Bin 2).

Compares two control strategies over a 17.6 s multi-stage horizon:

- Model A (Collision-aware + closed-loop): plans elevated arcs over the
  partition and around the canister, and verifies right-gripper closure before
  releasing the left gripper during both handovers.
- Model B (Direct IK + open-loop): interpolates straight between task poses
  without obstacle via-points and uses open-loop release timing.

Arm links use gravity compensation in place of real servo holding torque.
Requires ``pip install '.[sim]' fast-simplification``.
"""

import argparse
import gzip
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from policydiff import Run, attach_model, save

sys.path.insert(0, str(Path(__file__).parent))
from demo_meshes import shrink  # noqa: E402

DT = 0.04
SECONDS = 17.6
ARM = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
OPEN, CLOSE = 0.037, 0.002

BAR_START = [-0.205, 0.125, 0.016, 1, 0, 0, 0]
BLOCK_START = [-0.205, -0.125, 0.017, 1, 0, 0, 0]
BIN1_GOAL = np.array([0.17, 0.12, 0.020])
BIN2_GOAL = np.array([0.17, -0.12, 0.020])
CANISTER_POS = np.array([-0.19, 0.0, 0.0])
CANISTER_R = 0.025
CANISTER_H = 0.115
PARTITION_H = 0.11
HANDOVER_Z = 0.22
GRASP_Z = 0.015


def add_box(body, name, pos, size, rgba, collide=True):
    g = body.add_geom(
        name=name,
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=rgba,
    )
    g.contype = 1 if collide else 0
    g.conaffinity = 1 if collide else 0
    return g


def build(root):
    spec = mj.MjSpec.from_file(str(root / "scene.xml"))
    for body in spec.bodies:
        if body.name.startswith(("left/", "right/")):
            body.gravcomp = 1

    # Workbench environment as worldbody child bodies so attach_model exports them.
    table = spec.worldbody.add_body(name="workbench", pos=[0, 0, 0])
    add_box(table, "table_deck", [0, 0, -0.015], [0.62, 0.36, 0.015], [0.28, 0.31, 0.35, 1.0])
    add_box(table, "intake_mat", [-0.22, -0.02, 0.001], [0.16, 0.23, 0.001], [0.22, 0.25, 0.29, 1.0], collide=True)

    partition = spec.worldbody.add_body(name="partition_wall", pos=[0, 0, 0])
    add_box(partition, "partition_body", [0.0, 0.0, PARTITION_H * 0.5], [0.014, 0.26, PARTITION_H * 0.5], [0.46, 0.49, 0.54, 1.0])
    add_box(partition, "partition_cap", [0.0, 0.0, PARTITION_H + 0.005], [0.018, 0.26, 0.006], [0.92, 0.62, 0.16, 1.0])

    canister = spec.worldbody.add_body(name="canister_obs", pos=CANISTER_POS.tolist())
    c_main = canister.add_geom(
        name="canister_body",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, CANISTER_H * 0.5],
        size=[CANISTER_R, CANISTER_H * 0.5, 0],
        rgba=[0.46, 0.50, 0.56, 1.0],
    )
    c_main.contype = 1
    c_main.conaffinity = 1
    c_band = canister.add_geom(
        name="canister_band",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, CANISTER_H * 0.72],
        size=[CANISTER_R + 0.002, 0.012, 0],
        rgba=[0.84, 0.28, 0.26, 1.0],
    )
    c_band.contype = 1
    c_band.conaffinity = 1

    # Two rimmed sorting trays on the right side
    for nm, center, color in (
        ("bin_1", BIN1_GOAL[:2], [0.20, 0.70, 0.66, 1.0]),
        ("bin_2", BIN2_GOAL[:2], [0.90, 0.62, 0.20, 1.0]),
    ):
        b = spec.worldbody.add_body(name=nm, pos=[center[0], center[1], 0])
        add_box(b, f"{nm}_floor", [0, 0, 0.003], [0.115, 0.075, 0.003], [color[0] * 0.45, color[1] * 0.45, color[2] * 0.45, 1.0])
        add_box(b, f"{nm}_rim_n", [0, 0.073, 0.018], [0.118, 0.005, 0.016], color)
        add_box(b, f"{nm}_rim_s", [0, -0.073, 0.018], [0.118, 0.005, 0.016], color)
        add_box(b, f"{nm}_rim_e", [0.113, 0, 0.018], [0.005, 0.078, 0.016], color)
        add_box(b, f"{nm}_rim_w", [-0.113, 0, 0.018], [0.005, 0.078, 0.016], color)

    # Manipulable objects (freejoints, so model.joints stays strictly the 16 arm+finger joints)
    bar = spec.worldbody.add_body(name="bar", pos=BAR_START[:3])
    bar.add_freejoint(name="bar")
    bar.add_geom(
        name="bar_geom",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.125, 0.014, 0.014],
        rgba=[0.94, 0.44, 0.18, 1.0],
        mass=0.025,
        friction=[3.0, 0.2, 0.1],
        condim=6,
    )

    block = spec.worldbody.add_body(name="block", pos=BLOCK_START[:3])
    block.add_freejoint(name="block")
    block.add_geom(
        name="block_geom",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.125, 0.015, 0.015],
        rgba=[0.22, 0.72, 0.88, 1.0],
        mass=0.025,
        friction=[3.0, 0.2, 0.1],
        condim=6,
    )

    return spec.compile()


def start_qpos(model):
    q = model.key_qpos[0].copy()
    for nm, val in (("bar", BAR_START), ("block", BLOCK_START)):
        adr = model.joint(nm).qposadr[0]
        q[adr : adr + 7] = val
    return q


def gripper_frame(side):
    if side == "right":
        x, y = np.array([-1.0, 0, 0]), np.array([0, -1.0, 0])
    else:
        x, y = np.array([0, 0, -1.0]), np.array([0, 1.0, 0])
    return np.column_stack([x, y, np.cross(x, y)])


def ik(model, data, side, pos, q0):
    jids = [model.joint(f"{side}/{j}").id for j in ARM]
    qa = [model.joint(f"{side}/{j}").qposadr[0] for j in ARM]
    va = [model.joint(f"{side}/{j}").dofadr[0] for j in ARM]
    lo = np.array([model.jnt_range[j, 0] + 1e-3 for j in jids])
    hi = np.array([model.jnt_range[j, 1] - 1e-3 for j in jids])
    goal, site = gripper_frame(side), model.site(f"{side}/gripper").id
    seeds = [q0.copy(), start_qpos(model)]
    best_err = float("inf")
    best_q = None
    for seed in seeds:
        data.qpos[:] = seed
        data.qpos[qa] = np.clip(data.qpos[qa], lo, hi)
        for _ in range(500):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            rot = data.site_xmat[site].reshape(3, 3)
            err = np.r_[
                pos - data.site_xpos[site],
                0.5 * sum(np.cross(rot[:, i], goal[:, i]) for i in range(3)),
            ]
            en = float(np.linalg.norm(err))
            if en < 1e-6:
                return data.qpos[qa].copy()
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mj.mj_jacSite(model, data, jp, jr, site)
            jac = np.r_[jp[:, va], jr[:, va]]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), err)
            data.qpos[qa] = np.clip(data.qpos[qa] + np.clip(dq, -0.25, 0.25), lo, hi)
        if en < best_err:
            best_err = en
            best_q = data.qpos[qa].copy()
        if best_err <= 8e-3:
            return best_q
    raise RuntimeError(f"IK did not converge for {side} at {pos} (err={best_err:.4f})")


def waypoints(collision_aware):
    """Two-object bimanual handover schedule across the center partition."""
    hold1 = (-0.105, 0.125, HANDOVER_Z)
    r_grasp1 = (0.020, 0.125, HANDOVER_Z)
    hold2 = (-0.105, -0.125, HANDOVER_Z)
    r_grasp2 = (0.020, -0.125, HANDOVER_Z)

    if collision_aware:
        left = [
            (0.0, "home", OPEN),
            (1.1, (-0.235, 0.125, 0.14), OPEN),
            (1.7, (-0.235, 0.125, GRASP_Z), OPEN),
            (2.1, (-0.235, 0.125, GRASP_Z), CLOSE),
            (3.0, (-0.235, 0.125, 0.25), CLOSE),
            (3.8, hold1, CLOSE),
            (5.1, hold1, CLOSE),
            (5.5, hold1, OPEN),
            (6.4, (-0.25, 0.125, 0.27), OPEN),
            # Stage 2: route high above the canister at (-0.19, 0.0)
            (7.6, (-0.27, -0.125, 0.25), OPEN),
            (8.5, (-0.235, -0.125, GRASP_Z), OPEN),
            (8.9, (-0.235, -0.125, GRASP_Z), CLOSE),
            (9.8, (-0.235, -0.125, 0.25), CLOSE),
            (10.8, hold2, CLOSE),
            (12.2, hold2, CLOSE),
            (12.6, hold2, OPEN),
            (13.5, (-0.24, -0.125, 0.28), OPEN),
            (15.2, "home", OPEN),
            (17.6, "home", OPEN),
        ]
        right = [
            (0.0, "home", OPEN),
            (2.8, "home", OPEN),
            (3.6, (0.14, 0.125, 0.22), OPEN),
            (4.0, (0.09, 0.125, 0.22), OPEN),
            (4.5, r_grasp1, OPEN),
            (4.9, r_grasp1, CLOSE),
            (5.5, r_grasp1, CLOSE),
            (6.0, (0.11, 0.122, 0.22), CLOSE),
            (6.6, (0.19, 0.12, 0.22), CLOSE),
            (7.5, (0.26, 0.12, 0.06), CLOSE),
            (7.9, (0.26, 0.12, 0.06), OPEN),
            (8.7, (0.26, 0.0, 0.22), OPEN),
            (10.2, (0.14, -0.125, 0.22), OPEN),
            (10.8, (0.09, -0.125, 0.22), OPEN),
            (11.6, r_grasp2, OPEN),
            (12.0, r_grasp2, CLOSE),
            (12.6, r_grasp2, CLOSE),
            (13.1, (0.11, -0.122, 0.22), CLOSE),
            (13.7, (0.19, -0.12, 0.22), CLOSE),
            (14.6, (0.26, -0.12, 0.06), CLOSE),
            (15.0, (0.26, -0.12, 0.06), OPEN),
            (16.0, (0.26, -0.05, 0.20), OPEN),
            (17.6, "home", OPEN),
        ]
    else:
        # Direct IK + open-loop: completes Stage 1, then sweeps low past the
        # canister between Stage 1 and Stage 2 and releases Stage 2 0.7 s early.
        left = [
            (0.0, "home", OPEN),
            (1.1, (-0.235, 0.125, 0.14), OPEN),
            (1.7, (-0.235, 0.125, GRASP_Z), OPEN),
            (2.1, (-0.235, 0.125, GRASP_Z), CLOSE),
            (3.0, (-0.235, 0.125, 0.25), CLOSE),
            (3.8, hold1, CLOSE),
            (5.1, hold1, CLOSE),
            (5.5, hold1, OPEN),
            # Low direct transit straight through canister zone (-0.19, 0.0)
            (7.0, (-0.20, 0.0, 0.07), OPEN),
            (8.3, (-0.235, -0.125, GRASP_Z), OPEN),
            (8.7, (-0.235, -0.125, GRASP_Z), CLOSE),
            (10.5, hold2, CLOSE),
            # Early open-loop release before right gripper closes at 12.0 s
            (11.1, hold2, CLOSE),
            (11.5, hold2, OPEN),
            (13.2, (-0.22, -0.125, 0.26), OPEN),
            (15.0, "home", OPEN),
            (17.6, "home", OPEN),
        ]
        right = [
            (0.0, "home", OPEN),
            (2.8, "home", OPEN),
            (3.6, (0.14, 0.125, 0.22), OPEN),
            (4.0, (0.09, 0.125, 0.22), OPEN),
            (4.5, r_grasp1, OPEN),
            (4.9, r_grasp1, CLOSE),
            (5.5, r_grasp1, CLOSE),
            (6.0, (0.11, 0.122, 0.22), CLOSE),
            (6.6, (0.19, 0.12, 0.22), CLOSE),
            (7.5, (0.26, 0.12, 0.06), CLOSE),
            (7.9, (0.26, 0.12, 0.06), OPEN),
            (8.7, (0.26, 0.0, 0.22), OPEN),
            (10.2, (0.14, -0.125, 0.22), OPEN),
            (10.8, (0.09, -0.125, 0.22), OPEN),
            (11.6, r_grasp2, OPEN),
            (12.0, r_grasp2, CLOSE),
            (12.6, r_grasp2, CLOSE),
            (13.1, (0.11, -0.122, 0.22), CLOSE),
            (13.7, (0.19, -0.12, 0.22), CLOSE),
            (14.6, (0.26, -0.12, 0.06), CLOSE),
            (15.0, (0.26, -0.12, 0.06), OPEN),
            (16.0, (0.26, -0.05, 0.20), OPEN),
            (17.6, "home", OPEN),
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
    for (t0, q0, g0), (t1, q1, g1) in zip(track, track[1:]):
        if t <= t1:
            s = min(max((t - t0) / (t1 - t0), 0), 1)
            s = s**3 * (10 - 15 * s + 6 * s * s)
            return np.r_[q0 + (q1 - q0) * s, g0 + (g1 - g0) * s]
    return np.r_[track[-1][1], track[-1][2]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("aloha_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "policydiff" / "bimanual.json.gz")
    args = parser.parse_args()

    model = build(args.aloha_dir)
    substeps = round(DT / model.opt.timestep)
    assert abs(model.opt.timestep * substeps - DT) < 1e-9
    actuators = [model.actuator(i).name for i in range(model.nu)]
    joint_names = [
        model.joint(j).name
        for j in range(model.njnt)
        if int(model.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
    ]
    joint_cols = [model.jnt_qposadr[model.joint(n).id] for n in joint_names]
    actuator_for = {
        n: actuators.index(n) if n in actuators else actuators.index(n.split("/")[0] + "/gripper")
        for n in joint_names
    }
    obs_geom_ids = {
        model.geom("partition_body").id,
        model.geom("partition_cap").id,
        model.geom("canister_body").id,
        model.geom("canister_band").id,
    }
    arm_geom_ids = {
        i
        for i in range(model.ngeom)
        if model.body(model.geom_bodyid[i]).name.startswith(("left/", "right/"))
    }
    rf_id = model.joint("right/left_finger").qposadr[0]
    lf_id = model.joint("left/left_finger").qposadr[0]

    runs, outcomes = [], []
    configs = (
        ("Collision-aware + closed-loop", True),
        ("Direct IK + open-loop", False),
    )
    for label, collision_aware in configs:
        left, right = waypoints(collision_aware)
        tl, tr = joint_track(model, left, "left"), joint_track(model, right, "right")
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, 0)
        data.qpos[:] = start_qpos(model)
        mj.mj_forward(model, data)

        run = Run(label)
        poses = []
        collided = False
        col_steps = 0
        steps = int(round(SECONDS / DT))
        for step in range(steps + 1):
            t = step * DT
            ctrl = np.r_[sample(tl, t), sample(tr, t)]
            # Closed-loop grasp check for Policy A: refuse to open left gripper during handover
            # unless right gripper has actually closed on the object.
            if collision_aware and (4.7 <= t <= 5.8 or 11.9 <= t <= 13.0):
                if data.qpos[rf_id] > 0.022:
                    ctrl[actuators.index("left/gripper")] = CLOSE

            bar = data.body("bar").xpos.copy()
            block = data.body("block").xpos.copy()
            d1 = float(np.linalg.norm(bar[:2] - BIN1_GOAL[:2]))
            d2 = float(np.linalg.norm(block[:2] - BIN2_GOAL[:2]))
            done_count = int(d1 < 0.105 and bar[2] < 0.05) + int(d2 < 0.105 and block[2] < 0.05)

            step_col = any(
                (data.contact[ci].geom1 in arm_geom_ids and data.contact[ci].geom2 in obs_geom_ids)
                or (data.contact[ci].geom2 in arm_geom_ids and data.contact[ci].geom1 in obs_geom_ids)
                for ci in range(data.ncon)
            )
            if step_col:
                collided = True
                col_steps += 1

            # Minimum horizontal clearance of left wrist/gripper to canister center
            lsite = data.site("left/gripper").xpos
            can_clear = float(np.linalg.norm(lsite[:2] - CANISTER_POS[:2]) - CANISTER_R)

            state = {
                "tasks completed": float(done_count),
                "bar height": float(bar[2]),
                "block height": float(block[2]),
                "left/gripper": float(data.qpos[lf_id]),
                "right/gripper": float(data.qpos[rf_id]),
                "obstacle clearance": can_clear,
                **{n: float(data.qpos[c]) for n, c in zip(joint_names, joint_cols)},
            }
            action = {n: float(ctrl[actuator_for[n]]) for n in joint_names}
            reward = float(done_count) - 0.5 * (d1 + d2) - (0.5 if step_col else 0.0)
            run.log(state, action, reward)
            poses.append(data.qpos.copy())
            if step == steps:
                break
            data.ctrl[:] = ctrl
            mj.mj_step(model, data, nstep=substeps)

        bar = data.body("bar").xpos.copy()
        block = data.body("block").xpos.copy()
        in1 = np.linalg.norm(bar[:2] - BIN1_GOAL[:2]) < 0.105 and bar[2] < 0.05
        in2 = np.linalg.norm(block[:2] - BIN2_GOAL[:2]) < 0.105 and block[2] < 0.05
        done = int(in1) + int(in2)
        if done == 2 and not collided:
            outcome = "Placed (2/2)"
        elif collided:
            outcome = f"Collision ({done}/2)"
        else:
            outcome = f"Dropped ({done}/2)"
        print(
            f"  {label}: {outcome} · bar={np.round(bar,3).tolist()} in1={in1} · block={np.round(block,3).tolist()} in2={in2} · col_steps={col_steps}"
        )
        runs.append(
            shrink(
                attach_model(
                    run,
                    model,
                    poses,
                    action_unit="rad",
                    attribution=(args.aloha_dir / "LICENSE").read_text(),
                ),
                max_faces=1200,
                digits=4,
            )
        )
        outcomes.append(outcome)

    path = Path("/tmp/bimanual.json")
    save(path, *runs, dt=DT, task="ALOHA · Cluttered assembly", outcomes=tuple(outcomes))
    args.out.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
    path.unlink()
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB) · outcomes {outcomes}")


if __name__ == "__main__":
    main()
