"""Draw every recorded policy in one scene. python overlay.py TASK EP OUT(.mp4|.png) [--at T] [--keys ...]"""
import argparse
from pathlib import Path
import numpy as np, mujoco, av
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).parent
ORDER = ["groot", "cosmos3", "molmoact2", "xvla", "smolvla"]
COL = {"groot": "#76B900", "cosmos3": "#2F9BFF", "molmoact2": "#F0529C", "xvla": "#FFB000", "smolvla": "#B07CFF"}
rgb = lambda h: tuple(int(h[i:i+2], 16) for i in (1, 3, 5))
W, H, TILE = 1280, 720, 180
FPS = 20

def font(n, bold=False):
    for f in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf"] if bold else []) + ["/System/Library/Fonts/Supplemental/Arial.ttf"]:
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default(n)

class Scene:
    def __init__(self, task, ep, keys=ORDER, suite="libero_10", cam=None):
        self.m = mujoco.MjModel.from_binary_path(str(HERE / f"rec/{suite}-{task}.mjb"))
        m = self.m
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        self.keys = [k for k in keys if (HERE / f"rec/{suite}-{task}-{ep}-{k}.npz").exists()]
        self.rec = {k: dict(np.load(HERE / f"rec/{suite}-{task}-{ep}-{k}.npz", allow_pickle=False)) for k in self.keys}
        self.text = str(self.rec[self.keys[0]]["task"])
        self.n = max(len(r["qpos"]) for r in self.rec.values())
        self.done = {k: (int(np.argmax(r["success"])) + 1 if r["success"].any() else None) for k, r in self.rec.items()}
        self.r = mujoco.Renderer(m, H, W, max_geom=6000)
        self.small = mujoco.Renderer(m, TILE, W // len(self.keys), max_geom=2000)
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = 0; self.opt.geomgroup[1] = 1
        self.opt.sitegroup[:] = 0
        self.d = mujoco.MjData(m)
        self.robot = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            root = mujoco.mj_id2name(m, 1, m.body_rootid[b]) or ""
            self.robot[b] = root.startswith("robot0")
        self.hand = np.array([any(s in (mujoco.mj_id2name(m, 1, b) or "") for s in ("gripper", "finger", "hand")) for b in range(m.nbody)])
        # a jointed object: any non-robot body with a joint on its chain
        self.moving = np.zeros(m.nbody, bool)
        for b in range(1, m.nbody):
            self.moving[b] = not self.robot[b] and (m.body_dofnum[b] > 0 or self.moving[m.body_parentid[b]])
        self.set(self.keys[0], 0); self.x0 = self.d.xpos.copy(); self.q0 = self.d.xquat.copy()
        eef = np.concatenate([r["eef"][:, :3] for r in self.rec.values()])
        self.shift = None
        self.cam = mujoco.MjvCamera()
        lo, hi = eef.min(0), eef.max(0)
        # recorded eef is world frame
        self.cam.lookat[:] = [(lo[0] + hi[0]) / 2 - .05, (lo[1] + hi[1]) / 2, lo[2] + .16]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.55, 145, -28
        if cam: self.cam.distance, self.cam.azimuth, self.cam.elevation = cam
    def set(self, k, i):
        q = self.rec[k]["qpos"]; self.d.qpos[:] = q[min(i, len(q) - 1)]; mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d); mujoco.mj_camlight(self.m, self.d)
    def moved(self):
        far = np.linalg.norm(self.d.xpos - self.x0, axis=1) > .015
        turn = 2 * np.arccos(np.clip(np.abs((self.d.xquat * self.q0).sum(1)), 0, 1)) > .12
        return self.moving & (far | turn)
    def frame(self, i):
        m, s = self.m, self.r.scene
        moved = []
        for k in self.keys:
            self.set(k, i); moved.append(self.moved())
        for n, k in enumerate(self.keys):
            self.set(k, i)
            if n == 0:
                mujoco.mjv_updateScene(m, self.d, self.opt, mujoco.MjvPerturb(), self.cam, mujoco.mjtCatBit.mjCAT_ALL, s); a = 0
            else:
                a = s.ngeom
                mujoco.mjv_addGeoms(m, self.d, self.opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_ALL, s)
            c = np.array(rgb(COL[k])) / 255
            for j in range(a, s.ngeom):
                g = s.geoms[j]
                if g.objtype != mujoco.mjtObj.mjOBJ_GEOM: continue
                b = m.geom_bodyid[g.objid]
                if self.robot[b]:
                    if self.m.body_parentid[b] == 0 and n: g.rgba[3] = 0; continue
                    g.matid = -1; g.rgba[:3] = c * .85 + np.array(g.rgba[:3]) * .15
                    g.rgba[3] = 1.0 if self.hand[b] else .42
                elif self.moving[b]:
                    if moved[n][b]:
                        g.rgba[:3] = np.array(g.rgba[:3]) * .45 + c * .55; g.rgba[3] = .92; g.emission = .15
                    elif any(not mv[b] for mv in moved[:n]): g.rgba[3] = 0
                elif n: g.rgba[3] = 0
            e = self.rec[k]["eef"][: i + 1, :3]
            e = e[::3] if len(e) > 3 else e
            for p, q in zip(e[:-1], e[1:]):
                if s.ngeom >= s.maxgeom or np.linalg.norm(q - p) < 1e-4: continue
                g = s.geoms[s.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.append(c, 1).astype(np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, .0032, p, q); g.emission = .7; s.ngeom += 1
        return Image.fromarray(self.r.render())
    def tile(self, k, i):
        self.set(k, i); self.small.update_scene(self.d, self.cam, self.opt)
        return Image.fromarray(self.small.render())
    def compose(self, i, tiles=True):
        im = Image.new("RGB", (W, H + (TILE + 34 if tiles else 0)), "#12161C"); im.paste(self.frame(i), (0, 0))
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle((0, 0, W, 44), fill=(12, 16, 22, 215))
        dr.text((16, 11), self.text[0].upper() + self.text[1:], font=font(20, True), fill="white")
        t = f"{i / FPS:.1f} s"; dr.text((W - 16 - dr.textlength(t, font=font(20)), 11), t, font=font(20), fill="#C9D3DE")
        w = W // len(self.keys)
        for n, k in enumerate(self.keys):
            x = n * w; done = self.done[k]; last = len(self.rec[k]["qpos"]) - 1
            st = f"done {done / FPS:.1f} s" if done and i >= done else ("ran out of time" if not done and i >= last else "running")
            if tiles:
                im.paste(self.tile(k, i), (x, H + 34)); dr.rectangle((x, H, x + w - 2, H + 33), fill=(28, 34, 43, 255))
                dr.rectangle((x, H, x + 7, H + 33), fill=rgb(COL[k]))
                dr.text((x + 16, H + 8), str(self.rec[k]["name"]), font=font(16, True), fill="white")
                col = "#7BE495" if st[0] == "d" else "#FF8A80" if st[1] == "a" else "#9AA7B5"
                dr.text((x + w - 10 - dr.textlength(st, font=font(14)), H + 9), st, font=font(14), fill=col)
        return im
    def video(self, path, speed=2, hold=2.0):
        c = av.open(str(path), "w"); size = self.compose(0).size
        v = c.add_stream("libx264", rate=30); v.width, v.height = size[0] // 2 * 2, size[1] // 2 * 2; v.pix_fmt = "yuv420p"; v.options = {"crf": "21"}
        N = int(self.n / FPS / speed * 30); 
        for f in range(N + int(hold * 30)):
            if f <= N: im = self.compose(min(int(f / 30 * speed * FPS), self.n - 1)).crop((0, 0, v.width, v.height))
            for p in v.encode(av.VideoFrame.from_image(im)): c.mux(p)
        for p in v.encode(): c.mux(p)
        c.close()

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("task", type=int); a.add_argument("ep", type=int); a.add_argument("out")
    a.add_argument("--at", type=float); a.add_argument("--speed", type=float, default=2); a.add_argument("--keys", nargs="+", default=ORDER)
    a.add_argument("--cam", type=float, nargs=3); a = a.parse_args()
    s = Scene(a.task, a.ep, a.keys, cam=a.cam); print(s.text, s.done, s.n)
    if a.at is not None: s.compose(int(a.at * FPS)).save(a.out)
    else: s.video(a.out, a.speed)
