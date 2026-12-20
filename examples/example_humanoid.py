"""Regenerate the Unitree G1 crowded-plaza locomotion demo.

    python examples/example_humanoid.py \
        /path/to/mujoco_menagerie/unitree_g1 \
        --assets /path/to/pd-assets

Compares two real pretrained Unitree G1 RL locomotion policies sharing the
same closed-loop crowd-avoidance velocity navigator over a 20 s plaza course
with staggered pillars, planters, curbs, and seven moving pedestrians:

- Model A: unitree_rl_lab 29-DoF velocity policy (5-frame obs history MLP, ONNX)
- Model B: unitree_rl_gym 12-DoF velocity policy (recurrent LSTM + phase clock)

Both seeds use deterministic pedestrian schedules and identical navigation
gains. Requires ``pip install '.[sim]' fast-simplification onnxruntime
'torch<2.11' pyyaml``.
"""

import argparse
from collections import deque
import gzip
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import onnxruntime as ort
import torch
import yaml

from policydiff import Run, attach_model, save_episodes

sys.path.insert(0, str(Path(__file__).parent))
from demo_meshes import shrink  # noqa: E402

SIM_DT = 0.002
CTRL_DT = 0.02
LOG_DT = 0.06
SECONDS = 18.0
SUBSTEPS = round(CTRL_DT / SIM_DT)
LOG_EVERY = round(LOG_DT / CTRL_DT)
assert abs(LOG_EVERY * CTRL_DT - LOG_DT) < 1e-9
GOAL_RADIUS = 0.55
FALL_HEIGHT = 0.48
ROBOT_RADIUS = 0.25
PED_RADIUS = 0.20

PED_COLORS = [
    [0.24, 0.36, 0.54, 1.0],  # navy
    [0.58, 0.25, 0.28, 1.0],  # burgundy
    [0.32, 0.44, 0.33, 1.0],  # olive
    [0.22, 0.48, 0.50, 1.0],  # teal
    [0.36, 0.35, 0.39, 1.0],  # charcoal
    [0.64, 0.48, 0.22, 1.0],  # ochre
    [0.44, 0.30, 0.49, 1.0],  # plum
]


def scenarios():
    return [
        {
            "seed": 0,
            "name": "Crowded plaza crossing",
            "goal": np.array([8.8, 0.0]),
            "waypoints": [(2.2, 0.35), (4.6, -0.35), (6.8, 0.35), (8.8, 0.0)],
            "pillars": [
                # (name, x, y, half_x, half_y, height, kind)
                ("pillar_1", 2.7, -1.02, 0.24, 0.24, 1.75, "pillar"),
                ("kiosk_1", 4.9, 1.18, 0.44, 0.30, 1.05, "planter"),
                ("pillar_2", 6.8, -1.08, 0.24, 0.24, 1.75, "pillar"),
                ("gate_n", 8.0, 1.55, 0.22, 0.22, 1.9, "pillar"),
                ("gate_s", 8.0, -1.55, 0.22, 0.22, 1.9, "pillar"),
            ],
            # (x0, y0, vx, vy, ymin, ymax, xmin, xmax, mode)
            "pedestrians": [
                (1.8, 1.85, 0.0, -0.38, -1.85, 1.85, 1.8, 1.8, "pingpong_y"),
                (3.7, -1.8, 0.0, 0.42, -1.8, 1.8, 3.7, 3.7, "pingpong_y"),
                (5.8, 1.65, 0.0, -0.44, -1.75, 1.65, 5.8, 5.8, "pingpong_y"),
                (8.6, 0.52, -0.30, 0.0, 0.52, 0.52, 1.4, 9.2, "pingpong_x"),
                (7.6, -0.78, -0.26, 0.0, -0.78, -0.78, 2.0, 8.8, "pingpong_x"),
                (4.2, 1.4, 0.0, -0.34, -1.6, 1.8, 4.2, 4.2, "pingpong_y"),
                (7.4, -1.65, 0.0, 0.40, -1.65, 1.65, 7.4, 7.4, "pingpong_y"),
            ],
        },
        {
            "seed": 1,
            "name": "Narrow chicane and oncoming rush",
            "goal": np.array([8.8, 0.0]),
            "waypoints": [(2.2, -0.45), (4.5, 0.50), (6.8, -0.45), (8.8, 0.0)],
            "pillars": [
                ("pillar_1", 2.6, 0.88, 0.25, 0.25, 1.8, "pillar"),
                ("kiosk_1", 4.6, -1.02, 0.50, 0.32, 1.0, "planter"),
                ("pillar_2", 6.5, 0.96, 0.26, 0.26, 1.8, "pillar"),
                ("kiosk_2", 7.9, -1.08, 0.42, 0.28, 1.05, "planter"),
            ],
            "pedestrians": [
                (1.6, -1.85, 0.0, 0.44, -1.85, 1.85, 1.6, 1.6, "pingpong_y"),
                (3.6, 1.8, 0.0, -0.46, -1.8, 1.8, 3.6, 3.6, "pingpong_y"),
                (5.6, -1.7, 0.0, 0.44, -1.7, 1.7, 5.6, 5.6, "pingpong_y"),
                (8.6, 0.08, -0.34, 0.0, 0.08, 0.08, 1.6, 9.0, "pingpong_x"),
                (7.5, 0.55, -0.30, 0.0, 0.55, 0.55, 1.8, 8.8, "pingpong_x"),
                (6.5, -0.45, -0.24, 0.0, -0.45, -0.45, 2.2, 8.8, "pingpong_x"),
                (8.2, 1.75, 0.0, -0.40, -1.75, 1.75, 8.2, 8.2, "pingpong_y"),
            ],
        },
    ]


def ped_state(spec, t):
    x0, y0, vx, vy, ymin, ymax, xmin, xmax, mode = spec
    if mode == "pingpong_y":
        span = ymax - ymin
        if span <= 1e-6:
            return x0, y0, 0.0, 0.0, -math.pi / 2
        offset = y0 - ymin
        dist = offset + vy * t
        cycle = 2.0 * span
        m = dist % cycle
        if m <= span:
            y, dy = ymin + m, abs(vy)
        else:
            y, dy = ymax - (m - span), -abs(vy)
        yaw = math.pi / 2 if dy >= 0 else -math.pi / 2
        return x0, y, 0.0, dy, yaw
    span = xmax - xmin
    if span <= 1e-6:
        return x0, y0, 0.0, 0.0, math.pi
    offset = x0 - xmin
    dist = offset + vx * t
    cycle = 2.0 * span
    m = dist % cycle
    if m <= span:
        x, dx = xmin + m, abs(vx)
    else:
        x, dx = xmax - (m - span), -abs(vx)
    yaw = 0.0 if dx >= 0 else math.pi
    return x, y0, dx, 0.0, yaw


def add_box(body, name, pos, size, rgba, collide=True):
    g = body.add_geom(
        name=name,
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=rgba,
    )
    if collide:
        g.contype = 1
        g.conaffinity = 1
    else:
        g.contype = 0
        g.conaffinity = 0
    return g


def build_scene(g1_dir, scenario):
    spec = mj.MjSpec.from_file(str(g1_dir / "scene.xml"))

    # Convert G1 position actuators to pure torque motors preserving torque limits.
    act_defs = [(a.name, a.target, tuple(a.forcerange)) for a in list(spec.actuators)]
    for a in list(spec.actuators):
        spec.delete(a)
    for name, target, fr in act_defs:
        a = spec.add_actuator(name=name, target=target, trntype=mj.mjtTrn.mjTRN_JOINT)
        a.ctrlrange = fr
        a.ctrllimited = True
        a.gainprm = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        a.biasprm = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    # Add static plaza curbs, planters, pillars, start/goal markers after robot bodies
    # so body 1 remains pelvis.
    curbs = spec.worldbody.add_body(name="plaza_curbs", pos=[0, 0, 0])
    # Subtle plaza length matching goal at x = 8.8
    for side, y in (("n", 2.55), ("s", -2.55)):
        add_box(curbs, f"curb_{side}", [4.6, y, 0.09], [6.2, 0.14, 0.09], [0.36, 0.39, 0.43, 1.0])
        add_box(curbs, f"rail_{side}", [4.6, y, 0.21], [6.2, 0.06, 0.03], [0.58, 0.62, 0.67, 1.0])

    # Subtle flush start & goal pads (visual only on their own bodies)
    start_pad = spec.worldbody.add_body(name="start_pad", pos=[0.0, 0.0, 0.004])
    add_box(start_pad, "start_pad_geom", [0, 0, 0], [0.55, 0.70, 0.004], [0.32, 0.56, 0.88, 0.42], collide=False)

    gx, gy = scenario["goal"]
    goal_pad = spec.worldbody.add_body(name="goal_zone", pos=[gx, gy, 0.004])
    add_box(goal_pad, "goal_pad_geom", [0, 0, 0], [0.65, 1.05, 0.004], [0.18, 0.78, 0.52, 0.46], collide=False)

    goal_posts = spec.worldbody.add_body(name="goal_posts", pos=[gx, gy, 0.0])
    for sgn, label in ((1, "l"), (-1, "r")):
        post = goal_posts.add_geom(
            name=f"goal_post_{label}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, sgn * 1.15, 0.65],
            size=[0.045, 0.65, 0.0],
            rgba=[0.20, 0.82, 0.54, 1.0],
        )
        post.contype = 1
        post.conaffinity = 1

    obstacle_geom_names = []
    # Keep pillars readable without blocking the chase camera corridor.
    for name, x, y, hx, hy, h, kind in scenario["pillars"]:
        b = spec.worldbody.add_body(name=name, pos=[x, y, 0.0])
        if kind == "pillar":
            hp = min(h, 1.15)
            g = add_box(b, f"{name}_col", [0, 0, hp * 0.5], [hx, hy, hp * 0.5], [0.54, 0.57, 0.62, 1.0])
            add_box(b, f"{name}_band", [0, 0, 0.78], [hx + 0.008, hy + 0.008, 0.06], [0.92, 0.62, 0.16, 1.0])
            add_box(b, f"{name}_cap", [0, 0, hp + 0.03], [hx + 0.02, hy + 0.02, 0.03], [0.40, 0.43, 0.48, 1.0])
            obstacle_geom_names.append(g.name)
        else:
            g = add_box(b, f"{name}_box", [0, 0, 0.28], [hx, hy, 0.28], [0.43, 0.39, 0.37, 1.0])
            add_box(b, f"{name}_soil", [0, 0, 0.58], [hx * 0.9, hy * 0.9, 0.04], [0.24, 0.21, 0.18, 1.0])
            add_box(b, f"{name}_hedge", [0, 0, 0.78], [hx * 0.82, hy * 0.78, 0.18], [0.28, 0.52, 0.35, 1.0])
            obstacle_geom_names.append(g.name)

    ped_names = []
    ped_geom_names = set()
    for i, pspec in enumerate(scenario["pedestrians"]):
        px, py, _, _, yaw = ped_state(pspec, 0.0)
        b = spec.worldbody.add_body(
            name=f"ped_{i}",
            pos=[px, py, 0.0],
            quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
            gravcomp=1,
        )
        b.add_freejoint(name=f"ped_{i}")
        coat = PED_COLORS[i % len(PED_COLORS)]
        pants = [0.19, 0.21, 0.25, 1.0]
        skin = [0.82, 0.67, 0.56, 1.0]
        # Give high inertia so colliding robots deflect realistically rather than launching pedestrians.
        b.mass = 70.0
        b.inertia = [12.0, 12.0, 5.0]
        for sgn, nm in ((0.095, "l"), (-0.095, "r")):
            leg = b.add_geom(
                name=f"ped_{i}_leg_{nm}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.0, sgn, 0.09, 0.0, sgn, 0.82],
                size=[0.072, 0, 0],
                rgba=pants,
                mass=15.0,
            )
            leg.contype = 1
            leg.conaffinity = 1
            ped_geom_names.add(leg.name)
        torso = b.add_geom(
            name=f"ped_{i}_torso",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.88, 0.0, 0.0, 1.36],
            size=[0.165, 0, 0],
            rgba=coat,
            mass=32.0,
        )
        torso.contype = 1
        torso.conaffinity = 1
        ped_geom_names.add(torso.name)
        for sgn, nm in ((0.20, "l"), (-0.20, "r")):
            arm = b.add_geom(
                name=f"ped_{i}_arm_{nm}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.0, sgn, 1.34, 0.02, sgn * 1.04, 0.88],
                size=[0.052, 0, 0],
                rgba=coat,
                mass=2.0,
            )
            arm.contype = 1
            arm.conaffinity = 1
            ped_geom_names.add(arm.name)
        head = b.add_geom(
            name=f"ped_{i}_head",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, 1.60],
            size=[0.115, 0, 0],
            rgba=skin,
            mass=4.0,
        )
        head.contype = 1
        head.conaffinity = 1
        ped_geom_names.add(head.name)
        ped_names.append(f"ped_{i}")

    model = spec.compile()
    model.opt.timestep = SIM_DT
    assert model.body(1).name == "pelvis", f"Expected body 1 to be pelvis, got {model.body(1).name}"
    return model, ped_names, ped_geom_names, obstacle_geom_names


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
    """Shared closed-loop crowd-avoidance velocity navigator."""
    px, py = float(pos[0]), float(pos[1])
    gx, gy = scenario["goal"]

    # Pick first waypoint ahead of robot; fallback to goal.
    target = np.array([gx, gy], dtype=float)
    for wx, wy in scenario["waypoints"]:
        if wx > px + 0.35 or math.hypot(wx - px, wy - py) > 0.75:
            if wx >= px - 0.15:
                target = np.array([wx, wy], dtype=float)
                break

    to_t = target - np.array([px, py])
    dist_t = np.linalg.norm(to_t)
    v_des = (to_t / max(dist_t, 1e-6)) * min(0.70, max(0.32, dist_t * 0.8))

    # Repulsion from static plaza pillars/planters and side curbs.
    f_rep = np.zeros(2, dtype=float)
    for _, ox, oy, hx, hy, _, _ in scenario["pillars"]:
        dx = px - ox
        dy = py - oy
        clx = max(-hx, min(hx, dx))
        cly = max(-hy, min(hy, dy))
        vx, vy = dx - clx, dy - cly
        d = math.hypot(vx, vy)
        if d < 1e-6:
            vx, vy, d = 0.0, 1.0 if dy >= 0 else -1.0, 1e-3
        clear = d - ROBOT_RADIUS
        if clear < 0.85:
            strength = 0.75 * ((0.85 - max(clear, 0.02)) / 0.85) ** 2
            f_rep += np.array([vx / d, vy / d]) * strength

    # Curb repulsion at y = ±2.40
    for y_wall, sign in ((2.40, -1.0), (-2.40, 1.0)):
        dist_w = abs(y_wall - py) - ROBOT_RADIUS
        if dist_w < 0.75:
            f_rep[1] += sign * 0.8 * ((0.75 - max(dist_w, 0.02)) / 0.75) ** 2

    # Predictive repulsion from moving pedestrians (t_look ∈ [0, 1.2 s]).
    for pspec in scenario["pedestrians"]:
        ppx, ppy, pvx, pvy, _ = ped_state(pspec, t)
        rx, ry = px - ppx, py - ppy
        rvx, rvy = float(v_des[0]) - pvx, float(v_des[1]) - pvy
        v2 = rvx * rvx + rvy * rvy
        t_star = max(0.0, min(1.2, -(rx * rvx + ry * rvy) / v2)) if v2 > 1e-4 else 0.0
        cx, cy = rx + rvx * t_star, ry + rvy * t_star
        d_now = math.hypot(rx, ry)
        d_pred = math.hypot(cx, cy)
        safe = ROBOT_RADIUS + PED_RADIUS + 0.48
        if d_pred < safe or d_now < safe + 0.15:
            ux, uy = (cx, cy) if d_pred > 1e-4 else (rx, ry)
            un = math.hypot(ux, uy)
            ux, uy = (ux / un, uy / un) if un > 1e-4 else (0.0, 1.0)
            # Bias tangential side-step to pass smoothly around oncoming pedestrians.
            w = 1.05 * ((safe - min(d_pred, safe)) / safe) ** 1.3
            if d_now < safe + 0.15:
                w = max(w, 0.9 * ((safe + 0.15 - d_now) / (safe + 0.15)) ** 1.2)
            # Prefer lateral sidestep rather than reversing straight into the crowd behind.
            f_rep += np.array([0.45 * ux, 1.25 * uy]) * w

    v_world = v_des + f_rep
    spd = np.linalg.norm(v_world)
    if spd > 0.72:
        v_world = v_world * (0.72 / spd)

    # Rotate world velocity into robot body frame.
    cy, sy = math.cos(yaw), math.sin(yaw)
    vx_b = cy * v_world[0] + sy * v_world[1]
    vy_b = -sy * v_world[0] + cy * v_world[1]
    heading_target = math.atan2(v_world[1], max(v_world[0], 0.15))
    wz = 0.65 * wrap_angle(heading_target - yaw)

    return np.array(
        [
            float(np.clip(vx_b, -0.25, 0.70)),
            float(np.clip(vy_b, -0.28, 0.28)),
            float(np.clip(wz, -0.20, 0.20)),
        ],
        dtype=np.float32,
    )


def min_crowd_clearance(pos, scenario, t):
    px, py = float(pos[0]), float(pos[1])
    best = 9.9
    for _, ox, oy, hx, hy, _, _ in scenario["pillars"]:
        dx = max(0.0, abs(px - ox) - hx)
        dy = max(0.0, abs(py - oy) - hy)
        best = min(best, math.hypot(dx, dy) - ROBOT_RADIUS)
    for pspec in scenario["pedestrians"]:
        ppx, ppy, _, _, _ = ped_state(pspec, t)
        best = min(best, math.hypot(px - ppx, py - ppy) - ROBOT_RADIUS - PED_RADIUS)
    return float(max(-0.5, best))


class RLLabPolicy:
    name = "RL Lab 29-DoF (MLP)"

    def __init__(self, assets_dir):
        cfg = yaml.safe_load((assets_dir / "unitree_rl_lab/deploy.yaml").read_text())
        self.p2x = np.array(cfg["joint_ids_map"], dtype=int)
        self.kp = np.array(cfg["stiffness"], dtype=np.float32)
        self.kd = np.array(cfg["damping"], dtype=np.float32)
        self.def_pol = np.array(cfg["default_joint_pos"], dtype=np.float32)
        self.def_xml = np.zeros(29, dtype=np.float32)
        self.def_xml[self.p2x] = self.def_pol
        self.scale_pol = np.array(cfg["actions"]["JointPositionAction"]["scale"], dtype=np.float32)
        self.offset_pol = np.array(cfg["actions"]["JointPositionAction"]["offset"], dtype=np.float32)
        self.sess = ort.InferenceSession(str(assets_dir / "unitree_rl_lab/policy.onnx"))
        self.in_name = self.sess.get_inputs()[0].name
        self.terms = [
            "base_ang_vel",
            "projected_gravity",
            "velocity_commands",
            "joint_pos_rel",
            "joint_vel_rel",
            "last_action",
        ]
        self.hist = {k: deque(maxlen=5) for k in self.terms}
        self.last_act = np.zeros(29, dtype=np.float32)
        self.target_xml = self.def_xml.copy()

    def _terms(self, data, cmd):
        return {
            "base_ang_vel": data.qvel[3:6].astype(np.float32) * 0.2,
            "projected_gravity": proj_gravity(data.qpos[3:7]),
            "velocity_commands": cmd.astype(np.float32),
            "joint_pos_rel": (data.qpos[7:36][self.p2x] - self.def_pol).astype(np.float32),
            "joint_vel_rel": data.qvel[6:35][self.p2x].astype(np.float32) * 0.05,
            "last_action": self.last_act.copy(),
        }

    def reset(self, data, cmd):
        self.last_act.fill(0.0)
        self.target_xml = self.def_xml.copy()
        t0 = self._terms(data, cmd)
        for k in self.terms:
            self.hist[k].clear()
            for _ in range(5):
                self.hist[k].append(t0[k])

    def step(self, data, cmd, t):
        tv = self._terms(data, cmd)
        for k in self.terms:
            self.hist[k].append(tv[k])
        obs = np.concatenate([np.concatenate(list(self.hist[k])) for k in self.terms])[None, :]
        act = self.sess.run(None, {self.in_name: obs.astype(np.float32)})[0].squeeze(0)
        self.last_act = act
        self.target_xml[self.p2x] = act * self.scale_pol + self.offset_pol
        return self.target_xml.copy()


class RLGymLSTMPolicy:
    name = "RL Gym 12-DoF (LSTM)"

    def __init__(self, assets_dir):
        cfg = yaml.safe_load((assets_dir / "unitree_rl_gym/g1.yaml").read_text())
        self.kp = np.r_[np.array(cfg["kps"], dtype=np.float32), [200, 200, 200] + [40] * 14]
        self.kd = np.r_[np.array(cfg["kds"], dtype=np.float32), [5, 5, 5] + [4] * 14]
        self.def12 = np.array(cfg["default_angles"], dtype=np.float32)
        def_upper = np.array(
            [0, 0, 0, 0.2, 0.2, 0, 0.97, 0, 0, 0, 0.2, -0.2, 0, 0.97, 0, 0, 0],
            dtype=np.float32,
        )
        self.def_xml = np.r_[self.def12, def_upper]
        self.model_path = str(assets_dir / "unitree_rl_gym/motion.pt")
        self.pol = None
        self.act12 = np.zeros(12, dtype=np.float32)
        self.target_xml = self.def_xml.copy()

    def reset(self, data, cmd):
        self.pol = torch.jit.load(self.model_path, map_location="cpu")
        self.act12.fill(0.0)
        self.target_xml = self.def_xml.copy()

    def step(self, data, cmd, t):
        phase = (t % 0.8) / 0.8
        obs = np.concatenate(
            [
                data.qvel[3:6] * 0.25,
                proj_gravity(data.qpos[3:7]),
                cmd * np.array([2.0, 2.0, 0.25], dtype=np.float32),
                data.qpos[7:19] - self.def12,
                data.qvel[6:18] * 0.05,
                self.act12,
                [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)],
            ]
        ).astype(np.float32)
        with torch.no_grad():
            self.act12 = self.pol(torch.from_numpy(obs)[None]).numpy().squeeze(0)
        self.target_xml[:12] = self.act12 * 0.25 + self.def12
        return self.target_xml.copy()


class RLSarLSTMPolicy:
    name = "RL-SAR 29-DoF (LSTM)"

    def __init__(self, assets_dir):
        cfg = yaml.safe_load((assets_dir / "rl_sar/g1_config.yaml").read_text())[
            "g1/robomimic/locomotion"
        ]
        self.p2x = np.array(cfg["joint_mapping"], dtype=int)
        kp_pol = np.array(cfg["rl_kp"], dtype=np.float32)
        kd_pol = np.array(cfg["rl_kd"], dtype=np.float32)
        self.kp = np.zeros(29, dtype=np.float32)
        self.kd = np.zeros(29, dtype=np.float32)
        self.kp[self.p2x] = kp_pol
        self.kd[self.p2x] = kd_pol
        self.def_pol = np.array(cfg["default_dof_pos"], dtype=np.float32)
        self.def_xml = np.zeros(29, dtype=np.float32)
        self.def_xml[self.p2x] = self.def_pol
        self.model_path = str(assets_dir / "rl_sar/g1_policy_29dof.pt")
        self.pol = None
        self.last_act = np.zeros(29, dtype=np.float32)
        self.target_xml = self.def_xml.copy()

    def reset(self, data, cmd):
        self.pol = torch.jit.load(self.model_path, map_location="cpu")
        self.last_act.fill(0.0)
        self.target_xml = self.def_xml.copy()

    def step(self, data, cmd, t):
        obs = np.concatenate(
            [
                data.qvel[3:6],
                proj_gravity(data.qpos[3:7]),
                cmd,
                data.qpos[7:36][self.p2x] - self.def_pol,
                data.qvel[6:35][self.p2x],
                self.last_act,
            ]
        ).astype(np.float32)
        with torch.no_grad():
            act = self.pol(torch.from_numpy(obs)[None]).numpy().squeeze(0)
        self.last_act = act
        self.target_xml[self.p2x] = act * 0.25 + self.def_pol
        return self.target_xml.copy()


def set_pedestrians(model, data, ped_qadr, ped_dadr, scenario, t):
    for pspec, qa, da in zip(scenario["pedestrians"], ped_qadr, ped_dadr):
        px, py, vx, vy, yaw = ped_state(pspec, t)
        data.qpos[qa : qa + 3] = [px, py, 0.0]
        data.qpos[qa + 3 : qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        data.qvel[da : da + 6] = [vx, vy, 0.0, 0.0, 0.0, 0.0]


def rollout(model, ped_names, ped_geom_names, obstacle_geom_names, scenario, policy, attribution):
    data = mj.MjData(model)
    joint_names = [model.actuator(i).name for i in range(model.nu)]
    ped_qadr = [model.joint(n).qposadr[0] for n in ped_names]
    ped_dadr = [model.joint(n).dofadr[0] for n in ped_names]
    env_geom_ids = {model.geom(n).id for n in obstacle_geom_names} | {
        model.geom(n).id for n in ped_geom_names
    }
    robot_geom_ids = {
        i for i in range(model.ngeom) if 1 <= model.geom_bodyid[i] <= 30
    }

    data.qpos[:3] = [0.0, 0.0, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:36] = policy.def_xml
    set_pedestrians(model, data, ped_qadr, ped_dadr, scenario, 0.0)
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
        if not fell and float(pos[2]) < FALL_HEIGHT:
            fell = True

        if reached:
            cmd = np.zeros(3, dtype=np.float32)
        else:
            raw_cmd = navigate(pos, yaw, scenario, t)
            cmd = 0.55 * cmd + 0.45 * raw_cmd

        if step % LOG_EVERY == 0:
            clearance = min_crowd_clearance(pos, scenario, t)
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
                "crowd clearance": clearance,
                "pelvis height": float(pos[2]),
                "forward speed": float(data.qvel[0]),
                "lateral offset": float(pos[1]),
                "cmd vx": float(cmd[0]),
                "cmd vy": float(cmd[1]),
                "cmd wz": float(cmd[2]),
                **{n: float(data.qpos[7 + i]) for i, n in enumerate(joint_names)},
            }
            action = {n: float(target[i]) for i, n in enumerate(joint_names)}
            run.log(state, action, float(reward))
            poses.append(data.qpos.copy())

        if step == total_ctrl_steps:
            break

        target = policy.step(data, cmd, t)
        for sub in range(SUBSTEPS):
            set_pedestrians(model, data, ped_qadr, ped_dadr, scenario, t + sub * SIM_DT)
            tau = (target - data.qpos[7:36]) * policy.kp - data.qvel[6:35] * policy.kd
            data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mj.mj_step(model, data)

    if fell:
        outcome = "Fell"
    elif reached and not collided:
        outcome = "Reached goal"
    elif reached and collided:
        outcome = f"Reached (collision)"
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
        attach_model(
            run,
            model,
            poses,
            action_unit="rad",
            attribution=attribution,
        ),
        max_faces=700,
        digits=3,
    )
    return run, outcome, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("g1_dir", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("/tmp/pd-assets"))
    parser.add_argument("--pair", choices=("lab-gym", "lab-sar", "sar-gym"), default="lab-gym")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "policydiff" / "humanoid.json.gz")
    args = parser.parse_args()

    attribution = (
        (args.g1_dir / "LICENSE").read_text()
        + "\n---\n"
        + (args.assets / "unitree_rl_lab/LICENCE").read_text()[:600]
        + "\n---\n"
        + (args.assets / "unitree_rl_gym/LICENSE").read_text()
    )
    pair_map = {
        "lab-gym": (RLLabPolicy, RLGymLSTMPolicy),
        "lab-sar": (RLLabPolicy, RLSarLSTMPolicy),
        "sar-gym": (RLSarLSTMPolicy, RLGymLSTMPolicy),
    }
    cls_a, cls_b = pair_map[args.pair]
    episodes = []
    for scenario in scenarios():
        model, ped_names, ped_geom_names, obstacle_geom_names = build_scene(args.g1_dir, scenario)
        run_a, out_a, sum_a = rollout(model, ped_names, ped_geom_names, obstacle_geom_names, scenario, cls_a(args.assets), attribution)
        run_b, out_b, sum_b = rollout(model, ped_names, ped_geom_names, obstacle_geom_names, scenario, cls_b(args.assets), attribution)
        print(f"Seed {scenario['seed']} ({scenario['name']}):")
        print(f"  A: {sum_a}")
        print(f"  B: {sum_b}")
        from policydiff import episode
        episodes.append(
            episode(
                run_a,
                run_b,
                dt=LOG_DT,
                seed=scenario["seed"],
                task="Unitree G1 · Crowded plaza",
                outcomes=(out_a, out_b),
            )
        )
    raw = Path("/tmp/humanoid.json")
    save_episodes(raw, episodes)
    args.out.write_bytes(gzip.compress(raw.read_bytes(), compresslevel=9, mtime=0))
    raw.unlink()
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
