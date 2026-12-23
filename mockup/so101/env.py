"""The SO-101 desk as a MuJoCo scene: table, basket and cube at the positions measured from the footage."""
import json
import numpy as np, mujoco

PURPLE = [.33, .27, .74, 1]
T = mujoco.mjtGeom
TABLE = [(-.027, .364), (.1, .4), (.231, .427), (.37, .444), (.504, .452), (.538, .154), (.561, -.363), (.42, -.41), (.255, -.432), (.12, -.44), (.001, -.443), (-.025, -.101)]


def slabs(verts, axis, cuts):
    """Slice a finger into thin convex pieces, so the space between the jaws stays open."""
    for a, b in zip(cuts, cuts[1:]):
        s = verts[(verts[:, axis] >= a - 1e-4) & (verts[:, axis] <= b + 1e-4)]
        if len(s) > 8 and np.linalg.matrix_rank(s - s.mean(0), tol=1e-3) == 3: yield s


def build(root, basket, cube, cube_xy=None, friction=1.0):
    spec = mujoco.MjSpec.from_file(root + '/so101_new_calib.xml')
    plain = mujoco.MjModel.from_xml_path(root + '/so101_new_calib.xml')
    for g in spec.geoms: g.contype = g.conaffinity = 0
    for x in spec.materials:
        if x.rgba[0] > .8: x.rgba = PURPLE
    # Finger contact pieces, taken from the printed parts' own meshes.
    for body, mesh, axis, cuts in (('gripper', 'wrist_roll_follower_so101_v1', 2, np.arange(-.105, -.02, .008)), ('moving_jaw_so101_v1', 'moving_jaw_so101_v1', 1, np.arange(-.086, .001, .008))):
        b = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_BODY, body); mid = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_MESH, mesh)
        g = [i for i in range(plain.ngeom) if plain.geom_bodyid[i] == b and plain.geom_dataid[i] == mid][0]
        v = plain.mesh_vert[plain.mesh_vertadr[mid]:plain.mesh_vertadr[mid] + plain.mesh_vertnum[mid]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, plain.geom_quat[g]); v = v @ R.reshape(3, 3).T + plain.geom_pos[g]
        for n, s in enumerate(slabs(v, axis, cuts)):
            name = f'{body}_{n}'; spec.add_mesh(name=name, uservert=s.ravel())
            spec.body(body).add_geom(name=name, type=T.mjGEOM_MESH, meshname=name, contype=1, conaffinity=2, group=4, friction=[friction, .02, .001], condim=4, density=0, solref=[.006, 1])
    w = spec.worldbody
    ring = np.array([[x, y, z] for z in (0, -.025) for x, y in TABLE]); spec.add_mesh(name='tabletop', uservert=ring.ravel())
    t = w.add_body(name='table'); wood = [.6, .51, .39, 1]; steel = [.32, .33, .36, 1]
    t.add_geom(name='tabletop', type=T.mjGEOM_MESH, meshname='tabletop', rgba=wood, contype=0, conaffinity=0, group=2)
    t.add_geom(name='tablecontact', type=T.mjGEOM_BOX, size=[.32, .47, .02], pos=[.27, 0, -.02], contype=2, conaffinity=1, group=4)
    for x, y in ((.03, .32), (.47, .4), (.5, -.33), (.04, -.4)): t.add_geom(type=T.mjGEOM_BOX, size=[.014, .014, .36], pos=[x, y, -.385], rgba=steel, contype=0, conaffinity=0, group=2)
    x, y, yaw, W, L, H = basket
    k = w.add_body(name='basket', pos=[x, y, 0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]); hit = dict(contype=2, conaffinity=1, group=2)
    k.add_geom(type=T.mjGEOM_BOX, size=[W / 2, L / 2, .001], pos=[0, 0, .001], rgba=[.72, .87, .93, 1], **hit)
    mesh = [.55, .68, .72, .5]; rim = [.16, .22, .23, 1]
    for sx, sy, px, py in ((W / 2, .001, 0, L / 2), (W / 2, .001, 0, -L / 2), (.001, L / 2, W / 2, 0), (.001, L / 2, -W / 2, 0)):
        k.add_geom(type=T.mjGEOM_BOX, size=[sx, sy, H / 2], pos=[px, py, H / 2], rgba=mesh, **hit)
        for z in (.0015, H): k.add_geom(type=T.mjGEOM_BOX, size=[max(sx, .0018), max(sy, .0018), .0015], pos=[px, py, z], rgba=rim, contype=0, conaffinity=0, group=2)
    cx, cy, cyaw, s = cube; cx, cy = cube_xy if cube_xy is not None else (cx, cy)
    c = w.add_body(name='cube', pos=[cx, cy, s / 2], quat=[np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]); c.add_freejoint(name='cube')
    c.add_geom(name='cube', type=T.mjGEOM_BOX, size=[s / 2] * 3, rgba=[.42, .3, .55, 1], mass=.008, contype=3, conaffinity=3, group=2, friction=[friction, .02, .001], condim=4, solref=[.006, 1])
    spec.option.timestep = .002; spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; spec.option.impratio = 10; spec.option.noslip_iterations = 5
    return spec


def load(D):
    s = json.load(open(D + '/scene.json')); p = np.array(json.load(open(D + '/calib.json'))['p']); return s, p


class Joints:
    def __init__(self, m, off): self.lo, self.hi, self.off = m.jnt_range[:6, 0].copy(), m.jnt_range[:6, 1].copy(), np.append(off, 0)
    def rad(self, v): v = np.asarray(v, float); return self.lo + np.append((v[:5] + 100) / 200, v[5] / 100) * (self.hi - self.lo) + self.off
    def norm(self, q): u = (np.asarray(q) - self.off - self.lo) / (self.hi - self.lo); return np.append(u[:5] * 200 - 100, u[5] * 100)
