# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "policydiff[onnx,overlay]",
#   "mujoco==3.10.0",
#   "fast-simplification",
#   "better-actuator-models @ git+https://github.com/Rhoban/bam.git@7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec",
# ]
# [tool.uv.sources]
# policydiff = { path = "../..", editable = true }
# ///
"""Release check for Microduck walking policies: is the candidate safe to ship over the baseline?

    uv run examples/microduck/microduck.py                      # velstand v7 vs v8
    uv run examples/microduck/microduck.py BASELINE CANDIDATE   # two of your own

A policy is a local .onnx file or OWNER/REPO[@REVISION][:FILE] on Hugging Face. Both run on
Pollen Robotics' MuJoCo model and motor simulation, with matching seeds, pushes and delays, and
with the scaling and smoothing the real robot applies.
Writes a report, the recordings behind it and 3D replays. Exits 1 if a check fails.
"""

import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from html import escape
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

import mujoco as mj
import numpy as np

from policydiff import OnnxRunner, Run, attach_model, episode, onnx_same_input, save_episodes
from policydiff.artifacts import onnx_interface
from policydiff.response import chart, page, response

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "policydiff" / "microduck"
SIM_REPO = "https://github.com/pollen-robotics/microduck_rl"
SIM_COMMIT = "5cb94acc14fdaeca0e0e2b20e076b18761db0aaf"
OFFICIAL = "pollen-robotics/microduck-policies"
V7 = f"{OFFICIAL}@6677ec007142bbaf05123a468f6ae58d13808786:velstand.onnx"
V8 = f"{OFFICIAL}@665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448:velstand.onnx"

DT, SUBSTEPS = 0.02, 4
# What the robot does around a walking policy: robotd's defaults in walking mode, from
# github.com/pollen-robotics/microduck at 40f02ee. Every policy in its walk slot gets the same.
SCALE, NOMINAL_VOLTS, VOLTS_RANGE = 0.9, 7.4, (6.0, 9.5)
COMMAND_BLEND, HEAD_BLEND, LEG_BLEND = 0.2, 0.5, 0.7  # share of the new value each step
HEAD, BEAK = slice(5, 9), 9  # places among the 15 joints
BEAK_INPUTS = [6 + BEAK, 21 + BEAK, 36 + BEAK, 64]  # its position, velocity, last action, command
COMMAND_X, COMMAND_YAW = "command forward (m/s)", "command turn (rad/s)"
SPEED, TURN = "forward speed (m/s)", "turn rate (rad/s)"
SPEEDS = (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.25, 0.3, 0.4)  # trained on -0.4 to 0.4
TURNS = (-1.5, -1.0, -0.5, 0.5, 0.75, 1.0, 1.5)
CONDITIONS = {
    "normal": {},
    "low battery": {"volts": 6.5},
    "slippery floor": {"friction": 0.4},
    "slow motors": {"delay": (8, 10)},  # 40-50 ms instead of 15-30 ms
}

# task -> (seconds, starting pose, forward command, turn command, pushed)
TASKS = {
    "Stand still": (6, "stand", 0, 0, False),
    **{f"Walk at {v:g} m/s": (8, "stand", v, 0, False) for v in SPEEDS},
    **{f"Turn at {w:g} rad/s": (8, "stand", 0, w, False) for w in TURNS},
    "Pushed while standing": (6, "stand", 0, 0, True),
    "Pushed while walking": (8, "stand", 0.3, 0, True),
    "Get up from front": (6, "front", 0, 0, False),
    "Get up from back": (6, "back", 0, 0, False),
}
GET_UP = [t for t in TASKS if t.startswith("Get up")]
PUSHED = [t for t in TASKS if t.startswith("Pushed")]

# name, metric, unit, tasks, allowed worsening as a fraction, and the smallest change that counts.
# The limits are judgement calls. Lower is better for every metric.
AVERAGES = [
    ("Time to get up", "up_seconds", "s", GET_UP, 0.25, 0.1),
    ("Walking speed error", "speed_error", "m/s", [f"Walk at {v:g} m/s" for v in SPEEDS], 0.10, 0.01),
    ("Turning error", "turn_error", "rad/s", [f"Turn at {w:g} rad/s" for w in TURNS], 0.10, 0.05),
    ("Jerkiness while walking", "jerk", "rad", ["Walk at 0.3 m/s"], 0.15, 0.005),
    ("Movement while standing", "joint_speed", "rad/s", ["Stand still"], 0.25, 0.02),
]
FAILURES = [
    ("Falls", [t for t in TASKS if t not in GET_UP]),
    ("Failed get-ups", GET_UP),
]


def simulator():
    """Pollen's model and inference code, at one pinned commit."""
    target = CACHE / f"microduck_rl-{SIM_COMMIT[:12]}"
    if not target.exists():
        print(f"Downloading {SIM_REPO} at {SIM_COMMIT[:12]}")
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = Path(tempfile.mkdtemp(dir=CACHE))
        try:
            for args in (["init", "-q"], ["fetch", "-q", "--depth", "1", SIM_REPO, SIM_COMMIT],
                         ["checkout", "-q", "FETCH_HEAD"]):
                subprocess.run(["git", *args], cwd=partial, check=True)
            partial.rename(target)
        finally:
            shutil.rmtree(partial, ignore_errors=True)
    return target


def fetch(ref):
    """Resolve a local file or OWNER/REPO[@REVISION][:FILE] to a local .onnx path."""
    if Path(ref).is_file():
        return Path(ref).resolve()
    repo, _, file = ref.partition(":")
    repo, _, revision = repo.partition("@")
    if repo.count("/") != 1:
        raise ValueError(f"{ref} is neither a file nor OWNER/REPO[@REVISION][:FILE]")
    file, revision = file or "policy.onnx", revision or "main"
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
    # A branch such as main can move, so only full commit ids are reused.
    target = CACHE / "policies" / repo / revision / file
    if not (target.exists() and len(revision) == 40):
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url) as reply:
                data = reply.read()
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Could not download {url}: {exc}") from exc
        target.write_bytes(data)
    return target


@lru_cache(maxsize=1)
def inference():
    root = simulator()
    sys.path[:0] = [str(root / "scripts"), str(root / "src")]
    import infer_policy

    return infer_policy


class Policy:
    """A walking policy in one of the robot's two layouts, with or without LSTM memory.

    Both layouts are read from the full 15-joint robot. Older policies leave out the beak: they
    have 61 inputs instead of 65, and 14 outputs instead of 15.
    """

    def __init__(self, path):
        try:
            memory = {"h_in": "h_out", "c_in": "c_out"}
            names = {i["name"] for i in onnx_interface(path)["inputs"].values()}
            self.runner = OnnxRunner(path, state=memory if names & set(memory) else None)
        except ValueError as exc:
            raise ValueError(f"{path} can't be used: {exc}") from exc
        meta = self.runner.session.get_modelmeta().custom_metadata_map
        shape = [(self.runner.input_shape or [None])[-1], (self.runner.output_shape or [None])[-1]]
        if shape not in ([61, 14], [65, 15]):
            raise ValueError(f"{path} has {shape[0]} inputs and {shape[1]} outputs. "
                             "A Microduck walking policy has 61 and 14, or 65 and 15 with the beak")
        self.beak = shape[0] == 65
        self.owner = meta.get("mouth") or "robot"
        if self.owner not in ("robot", "policy") or (self.owner == "policy" and not self.beak):
            raise ValueError(f"{path} says {self.owner!r} moves the beak, which the robot refuses")
        if self.beak and (meta.get("layout") or "mouth-v1") != "mouth-v1":
            raise ValueError(f"{path} uses the observation layout {meta['layout']!r}, not 'mouth-v1'")

    def inputs(self, observation):
        return observation if self.beak else np.delete(observation, BEAK_INPUTS, axis=-1)

    def outputs(self, action, beak, scale):
        """All 15 joints. When the robot moves the beak, its place gets the matching action."""
        action = np.array(action, dtype=float) if self.beak else np.insert(action, BEAK, 0.0, axis=-1)
        if self.owner == "robot":
            action[..., BEAK] = beak / scale
        return action


@lru_cache(maxsize=4)
def load(path):
    return Policy(path)


def smooth(target, previous):
    """The robot's smoothing of its head and leg targets. The beak is not smoothed."""
    if previous is None:
        return target
    blend = np.full(target.shape[-1], LEG_BLEND)
    blend[HEAD], blend[BEAK] = HEAD_BLEND, 1.0
    return blend * target + (1 - blend) * previous


def rollout(path, name, task, seed, condition="normal", replay=False):
    """One recorded episode. Returns the run, its outcome, its metrics and what the policy saw."""
    ip = inference()
    policy = load(path)
    policy.runner.reset()
    seconds, start, forward, turn, pushed = TASKS[task]
    options = CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    noise, angle = np.insert(rng.normal(0, 0.02, 14), BEAK, 0.0), rng.uniform(0, 2 * math.pi)
    volts = options.get("volts", NOMINAL_VOLTS)
    scale = SCALE * NOMINAL_VOLTS / np.clip(volts, *VOLTS_RANGE)  # A flat battery gets larger commands.
    scene = simulator() / "src/mjlab_microduck/robot/microduck/scene_allcollisions.xml"
    with contextlib.redirect_stdout(io.StringIO()):
        motors = ip.load_bam_model(ip.BAM_KP_FW, volts, None)
        m, d, control, _ = ip.load_mujoco_with_bam(str(scene), motors, DT / SUBSTEPS, 0.1, ip.BAM_VIN_MIN)
    if "friction" in options:
        # MuJoCo uses the larger friction of the two touching surfaces.
        for g in range(m.ngeom):
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE or m.geom(g).name.endswith("foot_collision"):
                m.geom_friction[g, 0] = options["friction"]
    root, trunk = m.joint("trunk_base_freejoint"), m.body("trunk_base").id
    q, v = int(root.qposadr[0]), int(root.dofadr[0])
    joints = [m.joint(m.actuator_trnid[i, 0]) for i in range(m.nu)]
    names, positions, velocities = ([j.name for j in joints], [int(j.qposadr[0]) for j in joints],
                                    [int(j.dofadr[0]) for j in joints])
    home = np.array([ip.DEFAULT_POSE_BY_NAME[n] for n in names])
    beak = ip.MOUTH_CLOSED
    pitch = {"stand": 0, "front": math.pi / 2, "back": -math.pi / 2}[start]
    d.qpos[q:q + 7] = 0, 0, 0.125, math.cos(pitch / 2), 0, math.sin(pitch / 2), 0
    d.qpos[positions] = home + noise
    control.reset(d.qpos)
    delay = ip.BamCommandDelay(*options.get("delay", (ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG)), seed=seed)
    rest = home.copy()
    rest[BEAK] += beak
    delay.reset(rest)
    mj.mj_forward(m, d)

    def advance():
        for _ in range(SUBSTEPS):
            delay.apply(control)
            control.update()
            mj.mj_step(m, d)

    if start != "stand":
        for _ in range(100):  # Lie on the floor for 2 s before the policy takes over.
            advance()

    run, poses = Run(name, source="MuJoCo with BAM motor model"), []
    seen = {"observations": [], "previous": [], "home": home, "beak": beak, "scale": scale}
    asked, last_action, previous = np.zeros(3), np.zeros(m.nu), None
    for k in range(round(seconds / DT)):
        if pushed and k == round(3 / DT):
            d.qvel[v:v + 2] = 0.5 * math.cos(angle), 0.5 * math.sin(angle)
        command = np.array([forward, 0, turn]) * (k * DT >= 1)
        asked += COMMAND_BLEND * (command - asked)
        up = d.xmat[trunk].reshape(3, 3)
        observation = np.concatenate([
            d.sensor("imu_ang_vel").data, -up[2], d.qpos[positions] - home, d.qvel[velocities],
            last_action, asked, np.zeros(10), [beak],  # The zeros ask for a level head and body.
        ]).astype(np.float32)
        last_action = policy.outputs(policy.runner(policy.inputs(observation)), beak, scale)
        seen["observations"].append(observation)
        seen["previous"].append(previous)
        previous = smooth(home + scale * last_action, previous)
        delay.command = previous
        heading = math.atan2(up[1, 0], up[0, 0])
        run.log(
            {
                SPEED: math.cos(heading) * d.qvel[v] + math.sin(heading) * d.qvel[v + 1],
                TURN: d.qvel[v + 5],
                "tilt (deg)": math.degrees(math.acos(np.clip(up[2, 2], -1, 1))),
                "trunk height (m)": d.qpos[q + 2],
                "joint speed (rad/s)": float(np.sqrt(np.mean(np.delete(d.qvel[velocities], BEAK) ** 2))),
                COMMAND_X: command[0],
                COMMAND_YAW: command[2],
            },
            dict(zip(names, previous.tolist())),
        )
        poses.append(d.qpos.copy())
        advance()
    if replay:
        attach_model(run, m, poses, action_unit="rad",
                     attribution="Microduck model by Pollen Robotics, CC BY-NC-SA 4.0, simplified")
    return run, *measure(run, task), seen


def same_input(path, seen):
    """What this policy would have sent to the motors, given everything another one saw."""
    policy = load(path)
    actions = onnx_same_input(policy.runner, policy.inputs(np.array(seen["observations"])))
    targets = seen["home"] + seen["scale"] * policy.outputs(actions, seen["beak"], seen["scale"])
    return [smooth(target, previous).tolist() for target, previous in zip(targets, seen["previous"])]


def measure(run, task):
    frames = np.array([f[1:-1] for f in run.frames], dtype=float)
    speed, turn, tilt, height, joints, ask_x, ask_yaw = frames[:, :7].T
    late = slice(round(2 / DT), None)
    metrics = {
        "speed_error": abs(speed[late].mean() - ask_x[-1]),
        "turn_error": abs(turn[late].mean() - ask_yaw[-1]),
        "jerk": float(np.sqrt(np.mean(np.diff(np.delete(frames[late, 7:], BEAK, axis=1), n=2, axis=0) ** 2))),
        "joint_speed": joints[late].mean(),
    }
    if task in GET_UP:
        down = np.flatnonzero((tilt > 20) | (height < 0.09))
        first = int(down[-1]) + 1 if len(down) else 0
        if first > len(tilt) - round(0.5 / DT):  # It must stay up for the last half second.
            return f"No success in {len(tilt)} steps", {"failed": True}
        return f"Success at step {first + 1}", {"failed": False, "up_seconds": first * DT, **metrics}
    fallen = np.flatnonzero(tilt > 60)
    if len(fallen):
        return f"Failed: fell at step {fallen[0] + 1}", {"failed": True}
    return "Success", {"failed": False, **metrics}


def _job(job):
    path, name, task, condition, seed = job
    run, outcome, metrics, _ = rollout(path, name, task, seed, condition)
    keep = condition == "normal" and task not in GET_UP + PUSHED
    run.frames = [[round(x, 5) if x is not None else None for x in frame] for frame in run.frames]
    return (run if keep else None), outcome, {k: float(v) if k != "failed" else v for k, v in metrics.items()}


def sign_test(worse, better):
    """Chance of at least this many `worse` among the pairs that differ, if neither side is better."""
    n = worse + better
    return sum(math.comb(n, k) for k in range(worse, n + 1)) / 2**n


def judge(results):
    """Compare matching episodes. `results` maps (side, task, condition, seed) to metrics."""
    rows = []
    episodes = [key[1:] for key in results if key[0] == 0]
    for name, tasks in FAILURES:
        pairs = [(e, results[0, *e]["failed"], results[1, *e]["failed"]) for e in episodes if e[0] in tasks]
        worse = [e for e, a, b in pairs if b and not a]
        better = sum(a and not b for _, a, b in pairs)
        p = sign_test(len(worse), better)
        rows.append({"check": name, "unit": f"of {len(pairs)}", "a": sum(a for _, a, _ in pairs),
                     "b": sum(b for _, _, b in pairs), "passed": p >= 0.05, "better": sign_test(better, len(worse)) < 0.05, "worst": worse[0] if worse else None,
                     "limit": "not significantly more"})
    for name, metric, unit, tasks, fraction, smallest in AVERAGES:
        pairs = [(e, results[0, *e][metric], results[1, *e][metric]) for e in episodes
                 if e[0] in tasks and not results[0, *e]["failed"] and not results[1, *e]["failed"]]
        if not pairs:
            rows.append({"check": name, "unit": unit, "a": None, "b": None, "passed": False, "better": False, "worst": None,
                         "limit": "no pair where both stayed up"})
            continue
        a, b = (sum(pair[i] for pair in pairs) / len(pairs) for i in (1, 2))
        rows.append({"check": name, "unit": unit, "a": a, "b": b, "passed": b - a <= max(fraction * a, smallest),
                     "better": a - b > max(fraction * a, smallest),
                     "worst": max(pairs, key=lambda pair: pair[2] - pair[1])[0],
                     "limit": f"up to {fraction:.0%} or {smallest:g} {unit} worse"})
    return rows


def _value(row, side):
    value = row[side]
    return "–" if value is None else f"{value} {row['unit']}" if isinstance(value, int) else f"{value:.3f} {row['unit']}"


def _change(row):
    a, b = row["a"], row["b"]
    if a is None or isinstance(a, int):
        return "" if a is None else f"{b - a:+d}"
    # A percentage of almost nothing is meaningless.
    return f"{(b - a) / a:+.0%}" if a >= 0.01 else f"{b - a:+.3f}"


CSS = """<style>
.check{border-collapse:collapse;width:100%;margin:12px 0 28px;font-variant-numeric:tabular-nums}
.check td,.check th{padding:7px 10px 7px 0;text-align:left;border-bottom:1px solid #8884}
.check b{white-space:nowrap}.check .no{color:#d03b3b}.check small{opacity:.7}
h1{font-size:22px;margin:0}code{font-size:13px}.scroll{overflow-x:auto}</style>"""


def report(names, rows, maps, seeds, replay):
    failed = [r["check"].lower() for r in rows if not r["passed"]]
    better = [r["check"].lower() for r in rows if r["better"]]
    verdict = f"✕ {names[1]} fails {len(failed)} of {len(rows)} checks" if failed else f"✓ {names[1]} passes every check"
    detail = "".join(f"{word} than {names[0]} on {', '.join(found)}. "
                     for word, found in (("Worse", failed), ("Better", better)) if found)
    table = "".join(
        f"<tr><td>{r['check']}<br><small>{r['limit']}</small></td><td>{_value(r, 'a')}</td><td>{_value(r, 'b')}</td>"
        f"<td>{_change(r)}</td><td><b class='{'ok' if r['passed'] else 'no'}'>{'✓ Pass' if r['passed'] else '✕ Fail'}</b></td></tr>"
        for r in rows)
    return page(
        f"{CSS}<h1>{escape(verdict)}</h1><p>{escape(detail)}Simulation only, {seeds} matching seeds per test. "
        "Lower is better in every row.</p>"
        f"<div class='scroll'><table class='check'><tr><th>Check</th><th>{escape(names[0])}</th>"
        f"<th>{escape(names[1])}</th><th>Change</th><th>Result</th></tr>{table}</table></div>"
        + "".join(maps)
        + f"<p>Watch the worst cases: <code>policydiff compare {escape(replay)}</code></p>",
        f"{names[0]} vs {names[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="*", metavar="POLICY", help="Baseline and candidate (default: velstand v7 and v8)")
    parser.add_argument("--names", nargs=2, metavar=("A", "B"), help="Short names for the report")
    parser.add_argument("--seeds", type=int, default=24, help="Matching episodes per test (default 24)")
    parser.add_argument("--out", type=Path, default=Path("microduck-check"), help="Folder to write to")
    parser.add_argument("--video", action="store_true", help="Also draw each replay as an overlay video")
    args = parser.parse_args()
    if len(args.policies) not in (0, 2):
        parser.error("Give a baseline and a candidate, or neither")
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    refs = args.policies or [V7, V8]
    names = args.names or (refs if args.policies else ["velstand v7", "velstand v8"])
    if names[0] == names[1]:
        parser.error("Use --names to tell the two policies apart")
    try:
        paths = [fetch(ref) for ref in refs]
        for path in paths:
            load(path)
        simulator()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))

    keys = [(side, task, condition, seed)
            for task in TASKS
            for condition in (CONDITIONS if task in GET_UP + PUSHED else ["normal"])
            for seed in range(args.seeds) for side in (0, 1)]
    print(f"Running {len(keys)} episodes")
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
        done = dict(zip(keys, pool.map(_job, [(paths[k[0]], names[k[0]], *k[1:]) for k in keys], chunksize=4)))

    rows = judge({key: value[2] for key, value in done.items()})
    args.out.mkdir(parents=True, exist_ok=True)
    maps = []
    for file, kind, command, measured, title in (
        ("walking.json.gz", "Walk at", COMMAND_X, SPEED, "Walking from a standstill: speed reached for each speed asked"),
        ("turning.json.gz", "Turn at", COMMAND_YAW, TURN, "Turning from a standstill: rate reached for each rate asked"),
    ):
        episodes = []
        for task in TASKS:
            if task == "Stand still" or task.startswith(kind):
                for seed in range(args.seeds):
                    a, b = (done[side, task, "normal", seed] for side in (0, 1))
                    episodes.append(episode(a[0], b[0], dt=DT, seed=seed, task=task, outcomes=(a[1], b[1])))
        save_episodes(args.out / file, episodes)
        maps.append(chart(response(episodes, command, measured), title))

    # Replay the worst episode of each failed check, or of every check if none failed.
    sys.path.insert(0, str(HERE.parent))
    from demo_meshes import shrink

    replays = []
    chosen = {r["worst"]: r["check"] for r in reversed(rows)
              if r["worst"] and (not r["passed"] or all(x["passed"] for x in rows))}
    for (task, condition, seed), check in chosen.items():
        a, b = (rollout(paths[i], names[i], task, seed, condition, replay=True) for i in (0, 1))
        for run in (a[0], b[0]):
            shrink(run, max_faces=900, digits=4)
        title = task if condition == "normal" else f"{task}, {condition}"
        ep = episode(a[0], b[0], dt=DT, seed=seed, task=title, outcomes=(a[1], b[1]))
        ep["same_input"] = same_input(paths[1], a[3])
        replays.append(ep)
        if args.video:
            from policydiff.video import save_video

            save_video(ep, args.out / f"{check.lower().replace(' ', '-')}.mp4", zoom=1.4)
    replay = args.out / "replays.json.gz"
    if replays:
        save_episodes(replay, replays)
    (args.out / "report.html").write_text(report(names, rows, maps, args.seeds, str(replay)), encoding="utf8")
    (args.out / "check.json").write_text(json.dumps({"names": list(names), "policies": refs, "seeds": args.seeds,
                                                     "simulator": SIM_COMMIT, "checks": rows}, indent=2), encoding="utf8")

    width = max(len(n) for n in (*names, "0.000 rad/s"))
    label = max(len(r["check"]) for r in rows)
    print(f"\n{'':{label + 5}}  {names[0]:>{width}}  {names[1]:>{width}}")
    for r in rows:
        print(f"{'pass' if r['passed'] else 'FAIL'} {r['check']:<{label}}  {_value(r, 'a'):>{width}}  {_value(r, 'b'):>{width}}  {_change(r)}"
              .rstrip())
    print(f"\nReport: {args.out / 'report.html'}\nReplays: policydiff compare {replay}")
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
