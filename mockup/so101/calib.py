"""Camera pose plus small joint offsets, from the arm's outline and the two grasp points."""
import base64, io, json, sys
import numpy as np, mujoco
from PIL import Image, ImageFilter

O, OUT = sys.argv[1:3]
ep = json.load(open(O + '/work/real.json'))[0]
spec = mujoco.MjSpec.from_file(O + '/work/so101/scene.xml')
spec.worldbody.add_camera(name='real', pos=[0, 0, 1], fovy=40)
m = spec.compile(); d = mujoco.MjData(m)
W, H = 200, 150
lo, hi = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
grip = {body('gripper'), body('moving_jaw_so101_v1')}
site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')
dark = np.array([m.geom_matid[g] >= 0 and m.mat_rgba[m.geom_matid[g]][0] < .3 for g in range(m.ngeom)])
kind = np.zeros(m.ngeom + 1, np.uint8)  # 0 background, 1 printed link, 2 anything else on the arm
for g in range(m.ngeom):
    if m.geom_bodyid[g] > 0: kind[g] = 2 if dark[g] or m.geom_bodyid[g] in grip else 1


def rad(v, off):
    v = np.array(v, float); u = np.append((v[:5] + 100) / 200, v[5] / 100)
    q = lo + u * (hi - lo); q[:5] += off; return q


def purple(k, t):
    a = np.asarray(Image.open(io.BytesIO(base64.b64decode(ep['runs'][k]['frames'][t][-1]))).convert('RGB').resize((W, H), Image.LANCZOS)).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    s = ((b - g > 25) & (b - r > 10)).astype(np.uint8); s[75:] *= (np.abs(np.arange(W) - 60) < 60)
    return s


pick = [(k, t) for k in (0, 1) for t in range(8, len(ep['runs'][k]['frames']), 42)]
S = [np.array(ep['runs'][k]['frames'][t][1:7], float) for k, t in pick]
soft = lambda a, r: np.asarray(Image.fromarray(a.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(r)), float) / 255
real = [purple(*p) for p in pick]
ren = mujoco.Renderer(m, H, W); ren.enable_segmentation_rendering(); ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
opt = mujoco.MjvOption()
# Cube centre in frame 0 (400x300 pixels), and when each run has just closed on it.
cube_px = [np.array([211.5, 68.5]), np.array([215.5, 69.5])]; grab = [176, 258]


def setcam(p):
    y, x, r = p[3:6]; cy, sy, cx, sx, cr, sr = np.cos(y), np.sin(y), np.cos(x), np.sin(x), np.cos(r), np.sin(r)
    f = np.array([cx * cy, cx * sy, sx]); right = np.array([sy, -cy, 0.]); up = np.cross(right, f)
    R = np.stack([right * cr + up * sr, up * cr - right * sr, -f], 1)
    m.cam_pos[0] = p[:3]; mujoco.mju_mat2Quat(m.cam_quat[0], R.ravel()); m.cam_fovy[0] = p[6]
    return R


def project(X, p, R):
    c = R.T @ (np.asarray(X) - p[:3]); f = 150 / np.tan(np.radians(p[6]) / 2)
    return np.array([200 + f * c[0] / -c[2], 150 - f * c[1] / -c[2]])


def classes(p):
    setcam(p); out = []
    for s in S:
        d.qpos[:6] = rad(s, p[7:12]); mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); ren.update_scene(d, 0, opt)
        g = ren.render()[..., 0]; out.append(kind[g])
    return out


def loss(p, r, parts=False):
    if not (20 < p[6] < 100 and .2 < p[2] < 1.6): return 99
    R = setcam(p); a = b = 0
    for c, q, qs in zip(classes(p), real, blur[r]):
        link, arm = soft(c == 1, r), soft(c > 0, r)
        a += (link * (1 - np.minimum(1, qs * 1.6))).sum() / (link.sum() + 1)
        b += np.minimum(1, qs * np.clip(1 - 1.6 * arm, 0, 1)).sum() / (qs.sum() + 1)
    n = len(S); e = a / n + .7 * b / n; con = 0
    for k in (0, 1):
        d.qpos[:6] = rad(ep['runs'][k]['frames'][grab[k]][1:7], p[7:12]); mujoco.mj_kinematics(m, d); x = d.site_xpos[site]
        con += np.minimum(3, np.linalg.norm(project([x[0], x[1], .012], p, R) - cube_px[k]) / 8) * .05 + min(3, abs(x[2] - .008) / .01) * .05
    reg = .02 * ((p[7:12] / .1) ** 2).sum()
    return (a / n, b / n, con, reg) if parts else e + con + reg


blur = {r: [soft(q, r) for q in real] for r in (8, 4, 1.5)}
az, el, dist, lx, ly, lz, fov = json.load(open(OUT + '/cam.json'))['1']['cam']
a, e = np.radians(az), np.radians(el)
f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
x0 = np.concatenate([np.array([lx, ly, lz]) - dist * f, [a, e, 0, fov], np.zeros(5)])
sd = np.array([.12, .12, .1, .12, .12, .05, 9, .04, .06, .06, .08, .06])


def cma(x, sg, r, iters, seed):
    rng = np.random.default_rng(seed); n = len(x); lam = 18; mu = 9; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w ** 2).sum()
    cs = (me + 2) / (n + me + 5); ds = 1 + cs; cc = 4 / (n + 4); c1 = 2 / ((n + 1.3) ** 2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me)); chi = np.sqrt(n) * (1 - 1 / (4 * n))
    C = np.eye(n); ps = pc = np.zeros(n); z = np.zeros(n); best = (9e9, x)
    for _ in range(iters):
        D, B = np.linalg.eigh(C); D = np.sqrt(np.maximum(D, 1e-12)); Y = (rng.normal(size=(lam, n)) * D) @ B.T
        X = [x + (z + sg * y) * sd for y in Y]; F = np.array([loss(q, r) for q in X]); o = np.argsort(F)
        if F[o[0]] < best[0]: best = (F[o[0]], X[o[0]])
        yw = w @ Y[o[:mu]]; z = z + sg * yw; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / D)); pc = (1 - cc) * pc + np.sqrt(cc * (2 - cc) * me) * yw
        C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (Y[o[:mu]].T * w) @ Y[o[:mu]]; sg *= np.exp(cs / ds * (np.linalg.norm(ps) / chi - 1))
    return best


best = min((cma(x0, .8, 8, 45, s) for s in range(4)), key=lambda b: b[0]); print('coarse', round(best[0], 4), flush=True)
best = cma(best[1], .35, 4, 70, 9); print('mid', round(best[0], 4), flush=True)
best = cma(best[1], .15, 1.5, 90, 10); p = best[1]; print('fine', round(best[0], 4), 'link outside, arm missed, contact, reg', np.round(loss(p, 1.5, True), 3))
print('cam', np.round(p[:7], 4), 'offsets deg', np.round(np.degrees(p[7:12]), 2))
R = setcam(p)
for k in (0, 1):
    d.qpos[:6] = rad(ep['runs'][k]['frames'][grab[k]][1:7], p[7:12]); mujoco.mj_kinematics(m, d); x = d.site_xpos[site]
    print('grasp', k, np.round(x, 4), 'pixel', np.round(project([x[0], x[1], .012], p, R), 1), 'cube seen at', cube_px[k])
json.dump(dict(p=p.tolist()), open(OUT + '/calib.json', 'w'))
sheet = Image.new('RGB', (W * 8, H * 4))
for i, (c, (k, t)) in enumerate(zip(classes(p), pick)):
    im = np.asarray(Image.open(io.BytesIO(base64.b64decode(ep['runs'][k]['frames'][t][-1]))).convert('RGB').resize((W, H))).copy()
    e = (c > 0); edge = e ^ np.asarray(Image.fromarray(e.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3)), bool); im[edge] = [0, 255, 0]
    if i < 32: sheet.paste(Image.fromarray(im), (i % 8 * W, i // 8 * H))
sheet.save(OUT + '/calib.png')
