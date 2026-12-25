"""Draw both robots of a paired recording in one MuJoCo scene, and save it as a video.

This replays what was recorded: every body goes where the recording says it was. No physics or policy is
run, so the two robots pass through each other. A is solid and B is see-through. Each picture is drawn
twice, without B and with it, and the two are mixed. That makes B evenly see-through, with none of its
inner parts showing.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
import math

COLOURS = (0.361, 0.706, 1.0), (1.0, 0.627, 0.290)  # A and B, as in the viewer
GHOST = 0.62  # how much of B shows
TINT = 0.62, 0.85  # how far each robot's own colours turn to that. B's show less, so they turn further.
BEHIND = 1.002  # B is drawn this much further from the camera, so that A shows where the two are in one place
FOV = 32
BACKDROP = (0.114, 0.173, 0.231)
_KINDS = {"box": 3, "sphere": 1, "capsule": 2, "cylinder": 2, "ellipsoid": 3, "mesh": 0}  # sizes each one needs
_SHARED, _ONLY_A, _ONLY_B = 0, 1, 2  # geom groups
_FONTS = ("Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf", "arial.ttf")


def _imports():
    try:
        import av
        import mujoco
        import numpy
        import PIL.Image  # noqa: F401
    except ImportError as exc:
        raise ImportError(f"The video needs {exc.name}. Install it with: python -m pip install '.[overlay]'") from exc
    return av, mujoco, numpy


def robot_bodies(model: dict[str, Any]) -> set[int]:
    """Bodies that belong to the robot: any with a joint, what holds them, and what hangs off them."""
    n, parents, joints = model["bodies"], model.get("parents") or [], model.get("joints") or []
    if len(parents) != n or not joints:
        return set(range(1, n))
    robot: set[int] = set()
    for joint in joints:
        body = joint["body"]
        while body > 0 and body not in robot:
            robot.add(body)
            body = parents[body]
    for body in range(1, n):  # a parent always comes before its children
        if parents[body] in robot:
            robot.add(body)
    return robot


class Overlay:
    """One paired episode as a MuJoCo scene. ``frame(t)`` draws the moment ``t`` seconds in."""

    def __init__(self, ep: dict[str, Any], *, size: tuple[int, int] = (1280, 720), azimuth: float | None = None,
                 elevation: float | None = None, zoom: float = 1.0, labels: bool = True) -> None:
        _, self.mj, self.np = _imports()
        np = self.np
        runs = ep.get("runs") or []
        if len(runs) != 2:
            raise ValueError("The video needs a paired recording, with two runs")
        if not ep.get("model") or any(not r.get("motion") for r in runs):
            raise ValueError("This recording has no 3D model. Add one in Python with policydiff.attach_model or policydiff.geometry.bind_recordings")
        if any(v < 64 or v > 4096 or v % 2 for v in size):
            raise ValueError("Give an even width and height from 64 to 4096")
        if not zoom > 0:
            raise ValueError("Zoom must be more than 0")
        self.ep, self.model, self.size, self.labels = ep, ep["model"], size, labels
        self.dt = float(ep["dt"])
        self.poses = [np.asarray(r["motion"]["poses"], dtype=float) for r in runs]
        self.ends = [(len(p) - 1) * self.dt for p in self.poses]
        self.duration = max(self.ends)
        self.robot = robot_bodies(self.model)
        self._group_scenery()
        self._measure()
        view = ep.get("view") or {}
        self.zoom = zoom / float(view.get("zoom") or 1)
        self.azimuth = 90 + math.degrees(view.get("yaw", -0.42)) if azimuth is None else azimuth
        self.elevation = -math.degrees(view.get("tilt", 0.42 if self.roams else 0.3)) if elevation is None else elevation
        self._path()
        self._build()

    # --- what is in the scene ---------------------------------------------------------------------------

    def _group_scenery(self) -> None:
        """Scenery in the same place in both runs is drawn once. The rest belongs to its own run."""
        a, b = self.poses
        n = min(len(a), len(b))
        apart = abs(a[:n, :, :3] - b[:n, :, :3]).max(axis=(0, 2))
        turned = 1 - abs((a[:n, :, 3:] * b[:n, :, 3:]).sum(axis=2)).min(axis=0)
        longer = a if len(a) > n else b
        later = abs(longer[n - 1 :, :, :3] - longer[n - 1, :, :3]).max(axis=(0, 2))  # it moves on after one run ends
        same = (apart < 1e-3) & (turned < 1e-5) & (later < 1e-3)
        self.shared = {i for i in range(1, self.model["bodies"]) if i not in self.robot and same[i]}

    def _measure(self) -> None:
        """How far the robot reaches around its first body, over the whole recording."""
        np = self.np
        first = sorted(self.robot)[0]
        self.base = [p[:, first, :3] for p in self.poses]
        self.roams = max(float(np.hypot(*(b - b[0])[:, :2].T).max()) for b in self.base) > 0.8
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for poses, base in zip(self.poses, self.base):
            for row in np.linspace(0, len(poses) - 1, 10).round().astype(int):
                about = base[row] * [1, 1, 0] if self.roams else np.zeros(3)
                for g in self.model["geoms"]:
                    if g["body"] in self.robot or not self.roams and g["body"] not in self.shared:
                        at = poses[row, g["body"]]
                        centre = at[:3] + _turned(np, at[3:], np.asarray(g["pos"], dtype=float)) - about
                        reach = min(0.16, max(g["size"]))
                        low, high = np.minimum(low, centre - reach), np.maximum(high, centre + reach)
        self.low, self.high = low, high

    def _path(self) -> None:
        """Where the camera looks and how far back it stands, over time, without jitter."""
        np = self.np
        step = 1 / 30
        self.times = np.arange(0, self.duration + step, step)
        a, b = (np.stack([np.interp(self.times, np.arange(len(x)) * self.dt, x[:, k]) for k in range(2)], axis=1) for x in self.base)
        if not self.roams:
            a, b = a * 0, b * 0
        gap = np.hypot(*(a - b).T)
        middle = (self.low + self.high) / 2
        tall = self.high[2] - min(0.0, self.low[2])
        wide = float(np.hypot(*(self.high - self.low)[:2]))
        tilt = math.sin(math.radians(abs(self.elevation)))
        aspect = self.size[0] / self.size[1]
        near = np.maximum(tall * 1.35 + gap * (0.35 + 0.75 * tilt), (wide + gap) * (1.12 if self.roams else 0.86) / aspect)
        self.distance = _smooth(np, near / 0.573 + wide * (0.25 if self.roams else 0.12), 12) / self.zoom
        x, up, back = (self.ep.get("view") or {}).get("pan") or (0, 0, 0)  # a viewer has y up
        self.look = np.column_stack([_smooth(np, (a + b)[:, 0] / 2, 12) + middle[0] + x, _smooth(np, (a + b)[:, 1] / 2, 12) + middle[1] - back,
                                     np.full(len(a), tall * 0.48 + up)])
        self.reach = max(2.0, wide + float(gap.max()))

    def _build(self) -> None:
        mj, np = self.mj, self.np
        spec = mj.MjSpec()
        spec.stat.extent = self.reach
        spec.stat.center = [0, 0, 0]
        glob, head = spec.visual.global_, spec.visual.headlight
        glob.offwidth, glob.offheight = self.size
        glob.fovy = FOV
        spec.visual.map.znear, spec.visual.map.zfar = 0.005, 60
        spec.visual.quality.shadowsize = 4096
        spec.visual.rgba.haze = [*BACKDROP, 1]
        head.ambient, head.diffuse, head.specular = [0.38] * 3, [0.42] * 3, [0.05] * 3
        gradient = mj.mjtBuiltin.mjBUILTIN_GRADIENT
        spec.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=gradient, rgb1=[0.36, 0.58, 0.79], rgb2=BACKDROP, width=256, height=1536)
        spec.add_texture(name="floor", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER, mark=mj.mjtMark.mjMARK_EDGE,
                         rgb1=[0.2, 0.31, 0.42], rgb2=[0.13, 0.22, 0.3], markrgb=[0.55, 0.63, 0.7], width=300, height=300)
        cell = 2.0 if self.roams else 0.5
        floor = spec.add_material(name="floor", texuniform=True, texrepeat=[1 / cell, 1 / cell], reflectance=0.08)
        floor.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "floor"
        level = self.model.get("floor")
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, level if isinstance(level, (int, float)) else -0.002],
                                material="floor", contype=0, conaffinity=0, group=_SHARED)
        self.lamp = spec.worldbody.add_body(name="lamp", mocap=True)
        self.lamp.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[-0.35, 0.45, -1], diffuse=[0.62, 0.6, 0.57], specular=[0.2] * 3, castshadow=True)
        meshes = {}
        for key, mesh in self.model["meshes"].items():
            if len(mesh["vertices"]) >= 12 and len(mesh["faces"]) >= 3:
                meshes[key] = f"mesh {key}"
                # A shell also takes meshes that are flat or not closed.
                spec.add_mesh(name=meshes[key], uservert=mesh["vertices"], userface=mesh["faces"], inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        self.moved: list[tuple[int, int, str]] = []  # (run, body, name in the scene)
        for run in range(2):
            for body in range(1, self.model["bodies"]):
                shared = body in self.shared
                geoms = [g for g in self.model["geoms"] if g["body"] == body]
                if not geoms or shared and run:
                    continue
                name = f"{run} {body}"
                made = spec.worldbody.add_body(name=name, mocap=True)
                self.moved.append((run, body, name))
                for g in geoms:
                    need = _KINDS[g["kind"]]
                    if any(v <= 0 for v in g["size"][:need]) or g["kind"] == "mesh" and g["mesh"] not in meshes:
                        continue
                    colour = [min(1.0, max(0.0, c)) for c in g["color"]]
                    if body in self.robot:
                        colour[:3] = [c + (t - c) * TINT[run] for c, t in zip(colour, COLOURS[run])]
                    made.add_geom(
                        type=getattr(mj.mjtGeom, "mjGEOM_" + g["kind"].upper()), pos=g["pos"], quat=g["quat"], rgba=colour,
                        contype=0, conaffinity=0, group=_SHARED if shared else (_ONLY_A, _ONLY_B)[run],
                        **({"meshname": meshes[g["mesh"]]} if g["kind"] == "mesh" else {"size": g["size"]}))
        try:
            self.m = spec.compile()
        except ValueError as exc:
            raise ValueError(f"MuJoCo can't draw this recording's 3D model: {str(exc).splitlines()[0]}") from exc
        self.d = mj.MjData(self.m)
        self.slots = [(run, body, int(self.m.body(name).mocapid[0])) for run, body, name in self.moved]
        self.lamp_slot = int(self.m.body("lamp").mocapid[0])
        try:
            self.renderer = mj.Renderer(self.m, height=self.size[1], width=self.size[0], max_geom=len(self.model["geoms"]) * 2 + 200)
        except Exception as exc:  # each kind of display fails in a way of its own
            raise ValueError(f"MuJoCo has nothing to draw with ({str(exc).splitlines()[0] if str(exc) else type(exc).__name__}). "
                             "On a machine without a screen, set MUJOCO_GL=egl or MUJOCO_GL=osmesa") from exc
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth, self.camera.elevation = self.azimuth, self.elevation
        self.options = []
        for shown in ((_SHARED, _ONLY_A), (_SHARED, _ONLY_A, _ONLY_B)):
            option = mj.MjvOption()
            option.geomgroup[:] = 0
            option.geomgroup[list(shown)] = 1
            self.options.append(option)
        self.fonts = _fonts(self.size[1])

    # --- drawing ----------------------------------------------------------------------------------------

    def _pose(self, run: int, t: float) -> Any:
        """Every body's place at a time, between two recorded samples if need be. A finished run stays put."""
        np, poses = self.np, self.poses[run]
        at = min(max(t / self.dt, 0), len(poses) - 1)
        low = min(int(at), len(poses) - 2)
        part = at - low
        x, y = poses[low], poses[low + 1]
        turn = np.where((x[:, 3:] * y[:, 3:]).sum(axis=1, keepdims=True) < 0, -y[:, 3:], y[:, 3:])  # the short way round
        quat = x[:, 3:] * (1 - part) + turn * part
        return np.column_stack([x[:, :3] * (1 - part) + y[:, :3] * part, quat / np.linalg.norm(quat, axis=1, keepdims=True)])

    def frame(self, t: float) -> Any:
        """The picture at ``t`` seconds, as height x width x 3 bytes."""
        np = self.np
        poses = [self._pose(k, t) for k in (0, 1)]
        look = np.array([np.interp(t, self.times, self.look[:, k]) for k in range(3)])
        self.camera.lookat[:] = look
        self.camera.distance = float(np.interp(t, self.times, self.distance))
        around, up = math.radians(self.azimuth), math.radians(self.elevation)
        eye = look - self.camera.distance * np.array([math.cos(up) * math.cos(around), math.cos(up) * math.sin(around), math.sin(up)])
        for run, body, slot in self.slots:
            at = poses[run][body, :3]
            self.d.mocap_pos[slot] = eye + (at - eye) * BEHIND if run else at
            self.d.mocap_quat[slot] = poses[run][body, 3:]
        self.d.mocap_pos[self.lamp_slot] = [look[0] + 0.35 * self.reach * 2, look[1] - 0.45 * self.reach * 2, self.reach * 2]
        self.mj.mj_forward(self.m, self.d)
        drawn = []
        for option in self.options:
            self.renderer.update_scene(self.d, self.camera, option)
            drawn.append(self.renderer.render().astype(np.float32))
        picture = (drawn[0] * (1 - GHOST) + drawn[1] * GHOST + 0.5).astype(np.uint8)
        return self._labelled(picture, t) if self.labels else picture

    def _labelled(self, picture: Any, t: float) -> Any:
        from PIL import Image, ImageDraw

        image = Image.fromarray(picture)
        draw = ImageDraw.Draw(image, "RGBA")
        big, small = self.fonts
        unit = self.size[1] / 720
        x, y = 28 * unit, 24 * unit
        for k, run in enumerate(self.ep["runs"]):
            colour = tuple(round(c * 255) for c in COLOURS[k])
            over = t > self.ends[k] + 1e-6
            note = ("solid", "see-through")[k] + (f" · ended at {self.ends[k]:.1f} s" if over else "")
            if k:  # an outline for the see-through one
                draw.ellipse((x, y + 5 * unit, x + 18 * unit, y + 23 * unit), fill=(*colour, 120), outline=(*colour, 255), width=max(1, round(2 * unit)))
            else:
                draw.ellipse((x, y + 5 * unit, x + 18 * unit, y + 23 * unit), fill=(*colour, 255))
            name = _shortened(str(run["name"]), 48)
            _write(draw, (x + 30 * unit, y), name, big, unit)
            _write(draw, (x + 30 * unit + draw.textlength(name, font=big) + 12 * unit, y + 5 * unit), note, small, unit, (214, 222, 230))
            y += 36 * unit
        clock = f"{min(t, self.duration):.1f} s"
        _write(draw, (self.size[0] - 28 * unit - draw.textlength(clock, font=big), 24 * unit), clock, big, unit)
        return self.np.asarray(image)

    def frames(self, fps: float, speed: float = 1.0) -> Iterator[Any]:
        for i in range(self.count(fps, speed)):
            yield self.frame(i * speed / fps)

    def count(self, fps: float, speed: float = 1.0) -> int:
        return int(self.duration * fps / speed + 1e-6) + 1

    def close(self) -> None:
        self.renderer.close()


def _turned(np: Any, quat: Any, v: Any) -> Any:
    w, u = quat[0], quat[1:]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def _smooth(np: Any, values: Any, width: int) -> Any:
    """A moving average with soft edges, so that the camera doesn't shake with each step."""
    kernel = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    return np.convolve(np.pad(values, 3 * width, mode="edge"), kernel / kernel.sum(), mode="valid")


def _shortened(text: str, most: int) -> str:
    text = "".join(c for c in text if c.isprintable())
    return text if len(text) <= most else text[: most - 1] + "…"


def _write(draw: Any, at: tuple[float, float], text: str, font: Any, unit: float, colour: tuple[int, ...] = (255, 255, 255)) -> None:
    draw.text(at, text, font=font, fill=(*colour, 255), stroke_width=max(1, round(2 * unit)), stroke_fill=(18, 17, 23, 170))


def _fonts(height: int) -> tuple[Any, Any]:
    """A system font where there is one, since Pillow's own has no π."""
    from PIL import ImageFont

    sizes = max(8, round(height / 720 * 26)), max(7, round(height / 720 * 20))
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, sizes[0]), ImageFont.truetype(name, sizes[1])
        except OSError:
            continue
    return ImageFont.load_default(sizes[0]), ImageFont.load_default(sizes[1])


def _encode(path: Path, pictures: Iterable[Any], size: tuple[int, int], fps: int) -> None:
    av, _, _ = _imports()
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps, options={"crf": "19", "preset": "medium", "movflags": "+faststart"})
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = *size, "yuv420p"
        for picture in pictures:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        out.mux(stream.encode())


def save_video(ep: dict[str, Any], path: Any, *, fps: int = 30, speed: float = 1.0, **view: Any) -> int:
    """Write one paired episode as an MP4 with both robots in one scene, and return the number of pictures.

    ``view`` takes ``size``, ``azimuth``, ``elevation``, ``zoom`` and ``labels``.
    """
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError("Name the video something.mp4")
    if not 1 <= fps <= 120:
        raise ValueError("Give from 1 to 120 frames per second")
    if not 0.01 <= speed <= 100:
        raise ValueError("Give a speed from 0.01 to 100")
    scene = Overlay(ep, **view)
    try:
        count = scene.count(fps, speed)
        if count > 200_000:
            raise ValueError("The video would be too long. Raise --speed or lower --fps")
        _encode(path, scene.frames(fps, speed), scene.size, fps)
    finally:
        scene.close()
    return count


def register(subparsers: Any) -> None:
    p = subparsers.add_parser("video", help="Save a video with both robots in one MuJoCo scene")
    p.add_argument("path", metavar="PAIR", help="Paired recording with a 3D model (.json or .json.gz)")
    p.add_argument("-o", "--output", type=Path, required=True, metavar="OUT.mp4")
    p.add_argument("--seed", type=int, help="Which seed, if the recording holds several (default: the first)")
    p.add_argument("--size", default="1280x720", help="Width x height (default: 1280x720)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0, help="0.5 is half speed")
    p.add_argument("--azimuth", type=float, help="Camera angle around the robots, in degrees")
    p.add_argument("--elevation", type=float, help="Camera angle in degrees; -90 looks straight down")
    p.add_argument("--zoom", type=float, default=1.0, help="2 is twice as close")
    p.add_argument("--no-labels", action="store_true", help="Leave out the names and the clock")


def run(args: Any) -> int:
    from .cli import read

    episodes = read(args.path)
    if args.seed is not None:
        episodes = [ep for ep in episodes if ep.get("seed") == args.seed]
        if not episodes:
            raise ValueError(f"No episode has seed {args.seed}")
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        raise ValueError("Give --size as width x height, such as 1280x720") from None
    ep = episodes[0]
    count = save_video(ep, args.output, fps=args.fps, speed=args.speed, size=(width, height), azimuth=args.azimuth,
                       elevation=args.elevation, zoom=args.zoom, labels=not args.no_labels)
    a, b = (r["name"] for r in ep["runs"])
    print(f"Wrote {args.output} ({count / args.fps:.1f} s). {a} is solid and {b} is see-through.")
    if len(episodes) > 1:
        print(f"The recording holds {len(episodes)} episodes; this is seed {ep.get('seed')}. Choose another with --seed.")
    return 0
