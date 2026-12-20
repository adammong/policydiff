"""Regenerate the Unitree Go2 rough-terrain obstacle-course demo.

    python examples/example_quadruped.py \
        /path/to/mujoco_menagerie/unitree_go2 \
        --assets /path/to/pd-assets

Compares two real pretrained Unitree Go2 RL locomotion policies from
fan-ziqi/rl_sar sharing the same closed-loop obstacle-avoidance navigator
across an 18 s course with rubble sleepers, stepped ramps, slalom crates,
and moving crossing utility carts:

- Model A: HIMLoco (6-frame obs history + latent velocity estimator)
- Model B: RobotLab (single-frame normalized MLP)

Requires ``pip install '.[sim]' fast-simplification 'torch<2.11' pyyaml``.
"""

import argparse
from collections import deque
import gzip
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import torch
import yaml

from policydiff import Run, attach_model, episode, save_episodes

sys.path.insert(0, str(Path(__file__).parent))
from demo_meshes import shrink  # noqa: E402

SIM_DT = 0.005
CTRL_DT = 0.02
LOG_DT = 0.04
SECONDS = 18.0
SUBSTEPS = round(CTRL_DT / SIM_DT)
LOG_EVERY = round(LOG_DT / CTRL_DT)
GOAL_RADIUS = 0.55
FALL_HEIGHT = 0.14
ROBOT_RADIUS = 0.24


def scenarios():
    return [
        {
            "seed": 0,
            "name": "Rubble and slalom",
            "goal": np.array([10.5, 0.0]),
            "waypoints": [(2.2, 0.35), (4.6, -0.35), (7.2, 0.25), (10.5, 0.0)],
            "boxes": [
                # (name, x, y, hx, hy, h, rgba)
                ("crate_1", 2.5, -0.78, 0.28, 0.28, 0.36, [0.58, 0.44, 0.30, 1.0]),
                ("crate_2", 4.8, 0.85, 0.32, 0.26, 0.38, [0.58, 0.44, 0.30, 1.0]),
                ("crate_3", 7.1, -0.82, 0.28, 0.28, 0.40, [0.52, 0.40, 0.28, 1.0]),
                ("gate_n", 8.8, 1.28, 0.18, 0.18, 0.72, [0.54, 0.57, 0.62, 1.0]),
                ("gate_s", 8.8, -1.28, 0.18, 0.18, 0.72, [0.54, 0.57, 0.62, 1.0]),
            ],
            "sleepers": [
                # Low rough-terrain slats that test foot clearance & recovery
                (1.5, 0.0, 0.07, 1.85, 0.032),
                (3.3, 0.15, 0.08, 1.55, 0.042),
                (3.7, -0.15, 0.07, 1.55, 0.036),
                (5.6, 0.0, 0.09, 1.95, 0.048),
                (8.0, 0.0, 0.08, 1.75, 0.040),
                (9.4, 0.0, 0.08, 1.75, 0.034),
            ],
            "ramps": [],
            # (x0, y0, vy, ymin, ymax)
            "carts": [
                (6.35, -1.55, 0.42, -1.55, 1.55),
            ],
        },
        {
            "seed": 1,
            "name": "Stepped ramp and crossing carts",
            "goal": np.array([10.5, 0.0]),
            "waypoints": [(2.4, 0.0), (5.2, 0.0), (7.9, -0.35), (10.5, 0.0)],
            "boxes": [
                ("crate_a", 7.4, 0.85, 0.30, 0.28, 0.38, [0.56, 0.42, 0.30, 1.0]),
                ("crate_b", 8.7, -1.15, 0.28, 0.28, 0.38, [0.56, 0.42, 0.30, 1.0]),
            ],
            "sleepers": [
                (1.6, 0.0, 0.07, 1.75, 0.035),
                (9.3, 0.0, 0.08, 1.65, 0.042),
            ],
            "ramps": [
                # Stepped flat platform deck (x, y, hx, hy, height)
                (3.4, 0.0, 0.90, 1.05, 0.032),
                (3.4, 0.0, 0.50, 1.05, 0.062),
                (5.7, 0.0, 0.65, 0.95, 0.035),
            ],
            "carts": [
                (4.65, 1.55, -0.46, -1.55, 1.55),
                (8.15, -1.50, 0.40, -1.50, 1.50),
            ],
        },
    ]


def cart_state(spec, t):
    x0, y0, vy, ymin, ymax = spec
    span = ymax - ymin
    offset = y0 - ymin
    dist = offset + vy * t
    cycle = 2.0 * span
    m = dist % cycle
    if m <= span:
        y, dy = ymin + m, abs(vy)
    else:
        y, dy = ymax - (m - span), -abs(vy)
    return x0, y, dy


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


def build_scene(go2_dir, scenario):
    spec = mj.MjSpec.from_file(str(go2_dir / "scene.xml"))

    # Add course fixtures AFTER Go2 bodies so body 1 remains base.
    rails = spec.worldbody.add_body(name="course_rails", pos=[0, 0, 0])
    for side, y in (("n", 2.38), ("s", -2.38)):
        add_box(rails, f"curb_{side}", [5.4, y, 0.07], [6.8, 0.12, 0.07], [0.36, 0.39, 0.43, 1.0])
        add_box(rails, f"rail_{side}", [5.4, y, 0.24], [6.8, 0.04, 0.03], [0.85, 0.56, 0.18, 1.0])

    start_pad = spec.worldbody.add_body(name="start_pad", pos=[0, 0, 0.004])
    add_box(start_pad, "start_pad_g", [0, 0, 0], [0.48, 0.58, 0.004], [0.32, 0.56, 0.88, 0.42], collide=False)

    gx, gy = scenario["goal"]
    goal_pad = spec.worldbody.add_body(name="goal_zone", pos=[gx, gy, 0.004])
    add_box(goal_pad, "goal_pad_g", [0, 0, 0], [0.60, 0.90, 0.004], [0.18, 0.78, 0.52, 0.46], collide=False)

    goal_posts = spec.worldbody.add_body(name="goal_posts", pos=[gx, gy, 0])
    for sgn, nm in ((1, "l"), (-1, "r")):
        p = goal_posts.add_geom(
            name=f"goal_post_{nm}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, sgn * 1.0, 0.45],
            size=[0.04, 0.45, 0],
            rgba=[0.20, 0.82, 0.54, 1.0],
        )
        p.contype = 1
        p.conaffinity = 1

    obstacle_geom_names = []
    for name, x, y, hx, hy, h, rgba in scenario["boxes"]:
        b = spec.worldbody.add_body(name=name, pos=[x, y, 0.0])
        g = add_box(b, f"{name}_main", [0, 0, h * 0.5], [hx, hy, h * 0.5], rgba)
        add_box(b, f"{name}_stripe", [0, 0, min(0.28, h * 0.72)], [hx + 0.008, hy + 0.008, 0.035], [0.92, 0.62, 0.16, 1.0])
        obstacle_geom_names.append(g.name)

    if scenario["sleepers"]:
        rubble = spec.worldbody.add_body(name="rubble_sleepers", pos=[0, 0, 0])
        for i, (x, y, hx, hy, h) in enumerate(scenario["sleepers"]):
            add_box(
                rubble,
                f"sleeper_{i}",
                [x, y, h * 0.5],
                [hx, hy, h * 0.5],
                [0.48, 0.46, 0.44, 1.0] if i % 2 == 0 else [0.56, 0.50, 0.42, 1.0],
            )

    if scenario["ramps"]:
        ramps = spec.worldbody.add_body(name="stepped_ramps", pos=[0, 0, 0])
        for i, (x, y, hx, hy, h) in enumerate(scenario["ramps"]):
            add_box(
                ramps,
                f"ramp_{i}",
                [x, y, h * 0.5],
                [hx, hy, h * 0.5],
                [0.42, 0.46, 0.52, 1.0] if i % 2 == 0 else [0.50, 0.54, 0.58, 1.0],
            )

    cart_names = []
    cart_geom_names = set()
    for i, cspec in enumerate(scenario["carts"]):
        cx, cy, _ = cart_state(cspec, 0.0)
        b = spec.worldbody.add_body(name=f"cart_{i}", pos=[cx, cy, 0.0], gravcomp=1)
        b.add_freejoint(name=f"cart_{i}")
        deck = add_box(b, f"cart_{i}_deck", [0, 0, 0.14], [0.24, 0.34, 0.07], [0.86, 0.48, 0.18, 1.0])
        deck.mass = 28.0
        cart_geom_names.add(deck.name)
        top = add_box(b, f"cart_{i}_load", [0, 0, 0.29], [0.20, 0.26, 0.08], [0.34, 0.39, 0.46, 1.0])
        top.mass = 12.0
        cart_geom_names.add(top.name)
        for sx in (-0.18, 0.18):
            for sy in (-0.24, 0.24):
                w = b.add_geom(
                    name=f"cart_{i}_w_{sx}_{sy}",
                    type=mj.mjtGeom.mjGEOM_CYLINDER,
                    pos=[sx, sy, 0.06],
                    quat=[0.7071, 0, 0.7071, 0],
                    size=[0.06, 0.025, 0],
                    rgba=[0.16, 0.18, 0.21, 1.0],
                    mass=1.0,
                )
                w.contype = 1
                w.conaffinity = 1
                cart_geom_names.add(w.name)
        cart_names.append(f"cart_{i}")

    model = spec.compile()
    model.opt.timestep = SIM_DT
    assert model.body(1).name == "base", f"Expected body 1 to be base, got {model.body(1).name}"
    return model, cart_names, cart_geom_names, obstacle_geom_names


def proj_gravity(quat):
    qw, qx, qy, qz = quat
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def yaw_from_quat(quat):
    qw, qx, qy, qz = quat
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def navigate(pos, yaw, scenario, t):
    px, py = float(pos[0]), float(pos[1])
    gx, gy = scenario["goal"]

    target = np.array([gx, gy], dtype=float)
    for wx, wy in scenario["waypoints"]:
        if wx > px + 0.35 or math.hypot(wx - px, wy - py) > 0.7:
            if wx >= px - 0.15:
                target = np.array([wx, wy], dtype=float)
                break

    to_t = target - np.array([px, py])
    dist_t = np.linalg.norm(to_t)
    v_des = (to_t / max(dist_t, 1e-6)) * min(0.82, max(0.36, dist_t * 0.9))

    f_rep = np.zeros(2, dtype=float)
    for _, ox, oy, hx, hy, _, _ in scenario["boxes"]:
        dx, dy = px - ox, py - oy
        clx = max(-hx, min(hx, dx))
        cly = max(-hy, min(hy, dy))
        vx, vy = dx - clx, dy - cly
        d = math.hypot(vx, vy)
        if d < 1e-6:
            vx, vy, d = 0.0, 1.0 if dy >= 0 else -1.0, 1e-3
        clear = d - ROBOT_RADIUS
        if clear < 0.85:
            strength = 0.95 * ((0.85 - max(clear, 0.02)) / 0.85) ** 2
            f_rep += np.array([vx / d, vy / d]) * strength

    for y_wall, sign in ((2.25, -1.0), (-2.25, 1.0)):
        dist_w = abs(y_wall - py) - ROBOT_RADIUS
        if dist_w < 0.70:
            f_rep[1] += sign * 0.9 * ((0.70 - max(dist_w, 0.02)) / 0.70) ** 2

    for cspec in scenario["carts"]:
        cx, cy, cvy = cart_state(cspec, t)
        rx, ry = px - cx, py - cy
        rvx, rvy = float(v_des[0]), float(v_des[1]) - cvy
        v2 = rvx * rvx + rvy * rvy
        t_star = max(0.0, min(1.2, -(rx * rvx + ry * rvy) / v2)) if v2 > 1e-4 else 0.0
        dx, dy = rx + rvx * t_star, ry + rvy * t_star
        d_pred = math.hypot(dx, dy)
        safe = ROBOT_RADIUS + 0.36 + 0.48
        if d_pred < safe:
            ux, uy = dx / max(d_pred, 1e-4), dy / max(d_pred, 1e-4)
            w = 1.25 * ((safe - d_pred) / safe) ** 1.3
            f_rep += np.array([0.8 * ux, 1.0 * uy]) * w

    v_world = v_des + f_rep
    spd = np.linalg.norm(v_world)
    if spd > 0.85:
        v_world *= 0.85 / spd

    cy, sy = math.cos(yaw), math.sin(yaw)
    vx_b = cy * v_world[0] + sy * v_world[1]
    vy_b = -sy * v_world[0] + cy * v_world[1]
    heading_target = math.atan2(v_world[1], max(v_world[0], 0.15))
    wz = 0.85 * wrap_angle(heading_target - yaw)

    return np.array(
        [
            float(np.clip(vx_b, -0.30, 0.82)),
            float(np.clip(vy_b, -0.35, 0.35)),
            float(np.clip(wz, -0.55, 0.55)),
        ],
        dtype=np.float32,
    )


def min_obstacle_clearance(pos, scenario, t):
    px, py = float(pos[0]), float(pos[1])
    best = 9.9
    for _, ox, oy, hx, hy, _, _ in scenario["boxes"]:
        dx = max(0.0, abs(px - ox) - hx)
        dy = max(0.0, abs(py - oy) - hy)
        best = min(best, math.hypot(dx, dy) - ROBOT_RADIUS)
    for cspec in scenario["carts"]:
        cx, cy, _ = cart_state(cspec, t)
        dx = max(0.0, abs(px - cx) - 0.24)
        dy = max(0.0, abs(py - cy) - 0.34)
        best = min(best, math.hypot(dx, dy) - ROBOT_RADIUS)
    return float(max(-0.5, best))


class Go2Policy:
    def __init__(self, assets_dir, model, kind):
        self.kind = kind
        base_names = yaml.safe_load((assets_dir / "rl_sar/go2_base.yaml").read_text())["go2"]["joint_names"]
        xml_names = [model.joint(i).name for i in range(1, 13)]
        if kind == "himloco":
            self.name = "HIMLoco (history + est.)"
            cfg = yaml.safe_load((assets_dir / "rl_sar/go2_himloco.yaml").read_text())["go2/himloco"]
            self.pol_path = str(assets_dir / "rl_sar/go2_himloco.pt")
        else:
            self.name = "RobotLab (MLP)"
            cfg = yaml.safe_load((assets_dir / "rl_sar/go2_robot_lab.yaml").read_text())["go2/robot_lab"]
            self.pol_path = str(assets_dir / "rl_sar/go2_robot_lab.pt")
        self.cfg = cfg
        self.p2x = np.array([xml_names.index(base_names[i]) for i in cfg["joint_mapping"]], dtype=int)
        kp_pol = np.array(cfg["rl_kp"], dtype=np.float32)
        kd_pol = np.array(cfg["rl_kd"], dtype=np.float32)
        self.kp = np.zeros(12, dtype=np.float32)
        self.kd = np.zeros(12, dtype=np.float32)
        self.kp[self.p2x] = kp_pol
        self.kd[self.p2x] = kd_pol
        self.def_pol = np.array(cfg["default_dof_pos"], dtype=np.float32)
        self.def_xml = np.zeros(12, dtype=np.float32)
        self.def_xml[self.p2x] = self.def_pol
        self.ascale = np.array(cfg["action_scale"], dtype=np.float32)
        self.cscale = np.array(cfg["commands_scale"], dtype=np.float32)
        self.tlim = np.array(cfg["torque_limits"], dtype=np.float32)
        self.pol = None
        self.last_act = np.zeros(12, dtype=np.float32)
        self.target_xml = self.def_xml.copy()
        self.hist = deque(maxlen=6)

    def _obs(self, data, cmd):
        c = self.cfg
        if self.kind == "himloco":
            return np.concatenate(
                [
                    cmd * self.cscale,
                    data.qvel[3:6] * c["ang_vel_scale"],
                    proj_gravity(data.qpos[3:7]),
                    (data.qpos[7:19][self.p2x] - self.def_pol) * c["dof_pos_scale"],
                    data.qvel[6:18][self.p2x] * c["dof_vel_scale"],
                    self.last_act,
                ]
            ).astype(np.float32)
        return np.concatenate(
            [
                data.qvel[3:6] * c["ang_vel_scale"],
                proj_gravity(data.qpos[3:7]),
                cmd * self.cscale,
                (data.qpos[7:19][self.p2x] - self.def_pol) * c["dof_pos_scale"],
                data.qvel[6:18][self.p2x] * c["dof_vel_scale"],
                self.last_act,
            ]
        ).astype(np.float32)

    def reset(self, data, cmd):
        self.pol = torch.jit.load(self.pol_path, map_location="cpu")
        self.last_act.fill(0.0)
        self.target_xml = self.def_xml.copy()
        o0 = self._obs(data, cmd)
        self.hist.clear()
        for _ in range(6):
            self.hist.appendleft(o0)

    def step(self, data, cmd):
        o = self._obs(data, cmd)
        self.hist.appendleft(o)
        inp = np.concatenate(list(self.hist)) if self.kind == "himloco" else o
        with torch.no_grad():
            act = self.pol(torch.from_numpy(inp)[None]).numpy().squeeze(0)
        self.last_act = act
        self.target_xml[self.p2x] = act * self.ascale + self.def_pol
        return self.target_xml.copy()


def set_carts(model, data, cart_qadr, cart_dadr, scenario, t):
    for cspec, qa, da in zip(scenario["carts"], cart_qadr, cart_dadr):
        cx, cy, cvy = cart_state(cspec, t)
        data.qpos[qa : qa + 3] = [cx, cy, 0.0]
        data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[da : da + 6] = [0.0, cvy, 0.0, 0.0, 0.0, 0.0]


def pitch_from_quat(quat):
    qw, qx, qy, qz = quat
    return math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))


def rollout(model, cart_names, cart_geom_names, obstacle_geom_names, scenario, policy, attribution):
    data = mj.MjData(model)
    joint_names = [model.joint(i).name for i in range(1, 13)]
    cart_qadr = [model.joint(n).qposadr[0] for n in cart_names]
    cart_dadr = [model.joint(n).dofadr[0] for n in cart_names]
    env_geom_ids = {model.geom(n).id for n in obstacle_geom_names} | {
        model.geom(n).id for n in cart_geom_names
    }
    robot_geom_ids = {i for i in range(model.ngeom) if 1 <= model.geom_bodyid[i] <= 13}

    data.qpos[:3] = [0.0, 0.0, 0.34]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:19] = policy.def_xml
    set_carts(model, data, cart_qadr, cart_dadr, scenario, 0.0)
    mj.mj_forward(model, data)

    cmd = np.zeros(3, dtype=np.float32)
    policy.reset(data, cmd)
    target = policy.def_xml.copy()

    run = Run(policy.name)
    poses = []
    goal = scenario["goal"]
    prev_dist = float(np.linalg.norm(data.qpos[:2] - goal))
    reached = False
    fell = False
    collided = False
    collision_count = 0
    goal_time = None

    total_ctrl_steps = int(round(SECONDS / CTRL_DT))
    for step in range(total_ctrl_steps + 1):
        t = step * CTRL_DT
        pos = data.qpos[:3].copy()
        yaw = yaw_from_quat(data.qpos[3:7])
        dist = float(np.linalg.norm(pos[:2] - goal))
        if not reached and dist < GOAL_RADIUS:
            reached = True
            goal_time = t
        if not fell and (float(pos[2]) < FALL_HEIGHT or proj_gravity(data.qpos[3:7])[2] > -0.35):
            fell = True

        raw_cmd = np.zeros(3, dtype=np.float32) if reached else navigate(pos, yaw, scenario, t)
        cmd = 0.55 * cmd + 0.45 * raw_cmd

        if step % LOG_EVERY == 0:
            clearance = min_obstacle_clearance(pos, scenario, t)
            step_col = any(
                (data.contact[ci].geom1 in robot_geom_ids and data.contact[ci].geom2 in env_geom_ids)
                or (data.contact[ci].geom2 in robot_geom_ids and data.contact[ci].geom1 in env_geom_ids)
                for ci in range(data.ncon)
            )
            if step_col:
                collided = True
                collision_count += 1
            progress = prev_dist - dist
            prev_dist = dist
            reward = (
                (0.2 if not fell else -0.5)
                + 8.0 * progress
                - (0.8 if step_col else 0.0)
                + (5.0 if reached and goal_time is not None and abs(t - goal_time) < LOG_DT else 0.0)
            )
            state = {
                "goal distance": dist,
                "obstacle clearance": clearance,
                "body height": float(pos[2]),
                "body pitch": pitch_from_quat(data.qpos[3:7]),
                "forward speed": float(data.qvel[0]),
                "lateral offset": float(pos[1]),
                **{n: float(data.qpos[7 + i]) for i, n in enumerate(joint_names)},
            }
            action = {n: float(target[i]) for i, n in enumerate(joint_names)}
            run.log(state, action, float(reward))
            poses.append(data.qpos.copy())

        if step == total_ctrl_steps:
            break

        target = policy.step(data, cmd)
        for sub in range(SUBSTEPS):
            set_carts(model, data, cart_qadr, cart_dadr, scenario, t + sub * SIM_DT)
            tau = (target - data.qpos[7:19]) * policy.kp - data.qvel[6:18] * policy.kd
            data.ctrl[:] = np.clip(tau, -policy.tlim, policy.tlim)
            mj.mj_step(model, data)

    if fell:
        outcome = "Fell"
    elif reached and not collided:
        outcome = "Reached goal"
    elif reached and collided:
        outcome = "Reached (collision)"
    elif collided:
        outcome = "Collision"
    else:
        outcome = "Time limit"

    summary = dict(
        policy=policy.name,
        outcome=outcome,
        final_pos=np.round(data.qpos[:3], 2).tolist(),
        final_dist=round(float(np.linalg.norm(data.qpos[:2] - goal)), 2),
        min_z=round(float(min(p[2] for p in poses)), 2),
        collisions=collision_count,
        goal_time=None if goal_time is None else round(goal_time, 2),
    )
    run = shrink(
        attach_model(run, model, poses, action_unit="rad", attribution=attribution),
        max_faces=900,
        digits=4,
    )
    return run, outcome, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("go2_dir", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("/tmp/pd-assets"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "policydiff" / "quadruped.json.gz")
    args = parser.parse_args()

    attribution = (args.go2_dir / "LICENSE").read_text() + "\n---\n" + (args.assets / "rl_sar/LICENSE").read_text()[:600]
    episodes = []
    for scenario in scenarios():
        model, cart_names, cart_geom_names, obstacle_geom_names = build_scene(args.go2_dir, scenario)
        run_a, out_a, sum_a = rollout(model, cart_names, cart_geom_names, obstacle_geom_names, scenario, Go2Policy(args.assets, model, "himloco"), attribution)
        run_b, out_b, sum_b = rollout(model, cart_names, cart_geom_names, obstacle_geom_names, scenario, Go2Policy(args.assets, model, "robot_lab"), attribution)
        print(f"Seed {scenario['seed']} ({scenario['name']}):")
        print(f"  A: {sum_a}")
        print(f"  B: {sum_b}")
        episodes.append(
            episode(
                run_a,
                run_b,
                dt=LOG_DT,
                seed=scenario["seed"],
                task="Unitree Go2 · Obstacle course",
                outcomes=(out_a, out_b),
            )
        )
    raw = Path("/tmp/quadruped.json")
    save_episodes(raw, episodes)
    args.out.write_bytes(gzip.compress(raw.read_bytes(), compresslevel=9, mtime=0))
    raw.unlink()
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
