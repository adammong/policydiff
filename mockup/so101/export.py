"""Write the rebuilt SO-101 desk as a PolicyDiff example: the real arm beside a MuJoCo replay of its commands."""
import base64, gzip, io, itertools, json, sys
import numpy as np, mujoco
from PIL import Image

O, D, REPO, OUT = sys.argv[1:5]; sys.path[:0] = [D, REPO]
import env, pick
from build_simplify import simplify
from policydiff import Run
from policydiff.geometry import attach_model

ep, S, p, X = pick.ep, pick.S, pick.p, pick.X
names = ep['signals'][0]; acts = [n.replace(' command', '') for n in ep['signals'][1]]; dt = ep['dt']
GRAB, CLOSE, END_YAW, FRICTION = [176, 258], [164, 240], [.55, .05], 1.5
END = [[.152, -.254], [.126, -.264]]
quat = lambda R: (lambda q: (mujoco.mju_mat2Quat(q, np.asarray(R).ravel()), q)[1])(np.zeros(4))
mat = lambda q: (lambda R: (mujoco.mju_quat2Mat(R, q), R.reshape(3, 3))[1])(np.zeros(9))
yaw = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
SYM = [np.array([[s[i] * (perm[i] == j) for j in range(3)] for i in range(3)], float) for perm in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
SYM = [s for s in SYM if np.linalg.det(s) > 0]
near = lambda R, ref: max((R @ s for s in SYM), key=lambda q: np.trace(ref.T @ q))  # a cube looks the same 24 ways round


def blend(a, b, t):
    qa, qb = quat(a[1]), quat(b[1]); qb = qb if qa @ qb > 0 else -qb; q = qa * (1 - t) + qb * t
    return a[0] * (1 - t) + b[0] * t, mat(q / np.linalg.norm(q))


def carried(k, m, sim):
    """Where a held cube sits in the gripper, taken from the simulated grasp."""
    d = mujoco.MjData(m); b = m.body('gripper').id; out = []
    for q in sim[GRAB[k] + 30:GRAB[k] + 150:10]: d.qpos[:] = q; mujoco.mj_kinematics(m, d); out.append(d.xmat[b].reshape(3, 3).T @ (q[6:9] - d.xpos[b]))
    return np.median(out, 0) * [1, 0, 1]  # centred between the fingertips


def real_cube(k, m, Q, at):
    """Estimate the real cube: seen at rest at both ends, and carried by the gripper in between."""
    d = mujoco.MjData(m); s = S['cube'][k][3]; b = m.body('gripper').id
    def grip(t): d.qpos[:6] = Q[t]; mujoco.mj_kinematics(m, d); R = d.xmat[b].reshape(3, 3).copy(); return d.xpos[b] + R @ at, R
    x, y, a, _ = S['cube'][k]; start = (np.array([x, y, s / 2]), yaw(a)); G = grip(GRAB[k]); rel = G[1].T @ near(G[1], start[1])
    grasp = np.array([f[6] for f in ep['runs'][k]['frames']]); off = next(t for t in range(GRAB[k] + 30, len(Q)) if grasp[t] > 15.5)
    drop = (lambda g: (g[0], g[1] @ rel))(grip(off)); rest = (np.array([*END[k], s / 2 + .002]), near(yaw(END_YAW[k]), drop[1])); out = []
    fall = max(4, round(np.sqrt(2 * max(.01, drop[0][2] - rest[0][2]) / 9.81) / dt) + 2)
    for t in range(len(Q)):
        g = grip(t); h = (g[0], g[1] @ rel)
        if t <= CLOSE[k]: c = start
        elif t < GRAB[k]: c = blend(start, h, (t - CLOSE[k]) / (GRAB[k] - CLOSE[k]))
        elif t <= off: c = h
        elif t < off + fall: u = (t - off) / fall; c = blend(drop, rest, u); c[0][2] = drop[0][2] + (rest[0][2] - drop[0][2]) * u * u
        else: c = rest
        # Keep every corner of the cube above the table, or above the basket floor inside it.
        bx, by, _, bw, bl, _ = S['basket'][k]; floor = .002 if abs(c[0][0] - bx) < bw / 2 and abs(c[0][1] - by) < bl / 2 else 0
        p3 = c[0].copy(); p3[2] = max(p3[2], floor + np.abs(c[1][2]).sum() * s / 2)
        out.append(np.concatenate([p3, quat(c[1])]))
    return np.array(out)


def stock(k):
    m = pick.model(k, None, FRICTION); plain = mujoco.MjModel.from_xml_path(O + '/work/so101/so101_new_calib.xml')
    m.actuator_gainprm[:] = plain.actuator_gainprm; m.actuator_biasprm[:] = plain.actuator_biasprm; m.dof_damping[:6] = plain.dof_damping; m.dof_frictionloss[:6] = plain.dof_frictionloss
    return m


def filming(k):
    """The same scene with a floor and sky, seen from the camera position fitted to the footage."""
    s = env.build(O + '/work/so101', S['basket'][k], S['cube'][k]); y, x, r = p[3:6]
    cy, sy, cx, sx, cr, sr = np.cos(y), np.sin(y), np.cos(x), np.sin(x), np.cos(r), np.sin(r); f = np.array([cx * cy, cx * sy, sx]); rt = np.array([sy, -cy, 0]); up = np.cross(rt, f)
    s.worldbody.add_camera(name='real', pos=p[:3], quat=quat(np.stack([rt * cr + up * sr, up * cr - rt * sr, -f], 1)), fovy=p[6])
    s.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.3, .45, .6], rgb2=[.11, .17, .23], width=256, height=256)
    t = s.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[.2, .31, .42], rgb2=[.13, .21, .3], width=300, height=300)
    g = s.add_material(name='grid', texrepeat=[4, 4], texuniform=True); g.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, .1], pos=[0, 0, -.745], material='grid', contype=0, conaffinity=0, group=2)
    s.worldbody.add_light(pos=[.2, -.2, 2.5], dir=[.05, .1, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.55, .55, .55])
    m = s.compile(); m.vis.headlight.ambient[:] = .35; m.vis.headlight.diffuse[:] = .35; return m


def shrink(im):
    o = io.BytesIO(); im.convert('RGB').save(o, 'JPEG', quality=58, optimize=True); return base64.b64encode(o.getvalue()).decode()


def tips(m, Q):
    d = mujoco.MjData(m); b = m.body('gripper').id; out = []
    for q in Q: d.qpos[:6] = q[:6]; mujoco.mj_kinematics(m, d); out.append(d.xpos[b] + d.xmat[b].reshape(3, 3) @ [.0035, 0, -.088])
    return np.array(out)


f = np.array([np.cos(p[4]) * np.cos(p[3]), np.cos(p[4]) * np.sin(p[3]), np.sin(p[4])]); far = -p[2] / f[2]; at = p[:3] + far * f
SHOT = dict(yaw=float(np.arctan2(-f[0], f[1])), tilt=float(-p[4]), roll=float(p[5]), fov=float(p[6]), d=float(far), at=[float(at[0]), 0, float(-at[1])])
eps, model, seat = [], None, {}
for n, (k, label, tuned) in enumerate(((0, 'π0.5 commands', True), (1, 'SmolVLA commands', True))):
    m = pick.model(k, None, FRICTION) if tuned else stock(k); J = env.Joints(m, p[7:12])
    lag = pick.X[15]; pick.X[15] = lag if tuned else 0; sim = pick.play(k, m); pick.X[15] = lag
    F = np.array([f[1:13] for f in ep['runs'][k]['frames']], float); Q = np.array([J.rad(f[:6]) for f in F]); at = carried(k, m, sim) if tuned else seat[k]; seat[k] = at; print('held at', np.round(at, 4)); real = np.hstack([Q, real_cube(k, m, Q, at)])
    a, b = tips(m, real), tips(m, sim); err = np.linalg.norm(a - b, axis=1) * 1000; ok = pick.inside(k, sim[-1, 6:9]); held = int((sim[:, 8] > .05).sum())
    runs = []
    for name, source, rows, tip in (('Real arm', 'Hardware', real, a), ('MuJoCo', 'Simulation', sim, b)):
        rows = rows[::2]; run = Run(name, source); frames = []
        for t, q in enumerate(rows):
            state = F[2 * t, :6] if source == 'Hardware' else J.norm(q[:6]); z = float(tip[2 * t, 2])
            run.log({**dict(zip(names, map(float, state))), 'Fingertip height': z}, dict(zip(acts, map(float, F[2 * t, 6:]))))
            pic = None  # the viewer draws the simulated side live
            if source == 'Hardware': pic = Image.open(io.BytesIO(base64.b64decode(ep['runs'][k]['frames'][2 * t][-1])))
            frames.append([0, *[round(float(v), 3) for v in state], round(z, 4), *[round(float(v), 3) for v in F[2 * t, 6:]], pic and shrink(pic)])
        attach_model(run, m, rows, groups=[2]); done = ok or source == 'Hardware'
        runs.append(dict(name=name, source=source, outcome='Cube in basket' if done else 'Cube not in basket', score=0, has_rewards=False, frames=frames, motion=dict(poses=[[[round(v, 4) for v in x] for x in q] for q in run.motion['poses']], qpos=np.round(rows, 4).tolist())))
    if model is None:
        model = run.model
        for key in model['meshes']:
            if len(model['meshes'][key]['faces']) > 3000: model['meshes'][key] = simplify(model['meshes'][key])
        model['floor'] = -.745; model['attribution'] = 'SO-101 model by The Robot Studio, Apache-2.0'
        print('bodies', model['bodies'], 'geoms', len(model['geoms']), {g['kind'] for g in model['geoms']}, 'triangles', sum(len(x['faces']) for x in model['meshes'].values()) // 3)
    how = 'in the basket' if ok else 'dropped' if held > 15 else 'not picked up'
    print(label, 'sim cube:', how, 'end', np.round(sim[-1, 6:9], 3), 'lifted frames', held, 'fingertip mm mean', round(err.mean(), 1), 'max', round(err.max(), 1), 'at grasp', round(err[GRAB[k]], 1))
    eps.append(dict(format=1, task='SO-101, sim vs real', seed=n, dt=dt * 2, label=label, shot=SHOT, view=dict(yaw=-.2, tilt=.62, zoom=1.12, pan=[.03, -.08, .1]),
                    info=[f'Simulated cube: {how}', f'Fingertips {err.mean():.0f} mm apart on average'], signals=[names + ['Fingertip height'], acts], model=model, runs=runs))
z = gzip.compress(json.dumps(eps, separators=(',', ':'), ensure_ascii=False).encode(), 9, mtime=0); open(OUT, 'wb').write(z); print('MB', round(len(z) / 1e6, 2))
