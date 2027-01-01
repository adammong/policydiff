"""Sim-to-real helpers: lag estimation and replaying recorded commands in MuJoCo.

`lag` and `tracking` work on in-memory `Run` objects and on runs loaded from saved
recordings. `replay` drives a MuJoCo model with a recording's commands and returns a
simulated run that pairs with the original, so both sides share one command sequence.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

GRIP = re.compile(r"grip|claw|finger", re.I)
UNITS = ("rad", "deg", "lerobot")
# A shift has to lower the RMSE by this share to count as a lag. In simulated Hopper runs with no
# delay it fell by up to 2.7%, and with a 16 ms action delay from 3.0 s by 3.7%.
MIN_IMPROVEMENT = 0.03


# Lag estimation ---------------------------------------------------------------------------


def estimate_lag(x, y, dt, max_shift=20):
    """Estimate how far y trails x by minimizing RMSE over a fixed central window.

    Returns lag_seconds (positive when y is late), rmse at zero shift, aligned_rmse at
    the best shift, and the number of compared samples. ``reliable`` is False when
    lag_seconds shouldn't be taken as a lag, and ``reason`` then says why: "limit" (the
    best shift is the largest one searched, so the search range chose it), "weak"
    (shifting barely improves the match) or "flat" (every shift matches about as well).
    """
    if not (isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0):
        raise ValueError("dt must be a positive finite number of seconds")
    if not isinstance(max_shift, int) or isinstance(max_shift, bool) or max_shift < 0:
        raise ValueError("max_shift must be a non-negative whole number of samples")
    length = min(len(x), len(y)) - 2 * max_shift
    if length < 3:
        raise ValueError(
            f"Need at least {2 * max_shift + 3} samples on both sides for max_shift="
            f"{max_shift}. Reduce max_shift or supply more samples"
        )

    def rmse(shift):
        total = sum(
            (x[i] - y[i + shift]) ** 2 for i in range(max_shift, max_shift + length)
        )
        return math.sqrt(total / length)

    errors = {s: rmse(s) for s in range(-max_shift, max_shift + 1)}
    best = min(errors, key=lambda s: (errors[s], abs(s)))
    if best and abs(best) == max_shift:
        reason = "limit"
    elif best:
        reason = "weak" if errors[best] > (1 - MIN_IMPROVEMENT) * errors[0] else None
    else:  # no delay, if some other shift would have been clearly worse
        reason = None if errors[0] < (1 - MIN_IMPROVEMENT) * max(errors.values()) else "flat"
    return dict(
        lag_seconds=best * dt, rmse=errors[0], aligned_rmse=errors[best], samples=length,
        reliable=reason is None, reason=reason,
    )


def _schema(run, signals):
    schema = getattr(run, "schema", None)
    if schema is not None:
        return schema
    if signals is not None:
        return signals
    if isinstance(run, Mapping) and "frames" in run:
        raise ValueError(
            "This run was loaded from a saved recording, which stores signal names on "
            "the episode. Pass signals=episode['signals'], or use lag(episode, signal)"
        )
    raise TypeError("Expected a policydiff.Run or a run dict with 'frames'")


def _frames(run):
    frames = run.get("frames") if isinstance(run, Mapping) else getattr(run, "frames", None)
    if frames is None:
        raise TypeError("Expected a policydiff.Run or a run dict with 'frames'")
    return frames


def _column(schema, signal):
    """Frame column for a state or action name, also accepting 'state:NAME'/'action:NAME'."""
    states, actions = schema
    group, _, name = signal.rpartition(":")
    if group not in ("", "state", "action"):
        group, name = "", signal
    if group in ("", "state") and name in states:
        return 1 + states.index(name)
    if group in ("", "action") and name in actions:
        return 1 + len(states) + actions.index(name)
    available = ", ".join(list(states) + list(actions))
    raise ValueError(f"Unknown signal {signal!r}. Available: {available}")


def tracking(a, b, signal, dt, max_shift=20, *, signals=None):
    """Estimate B's lag behind A on one signal.

    A and B may be `Run` objects or run dicts from a saved recording (then pass
    ``signals=episode['signals']``). The signal may be a state or action name.
    """
    sa, sb = _schema(a, signals), _schema(b, signals)
    if [list(s) for s in sa] != [list(s) for s in sb]:
        raise ValueError("Runs A and B have different signal names or order")
    col = _column(sa, signal)
    x = [f[col] for f in _frames(a)]
    y = [f[col] for f in _frames(b)]
    return estimate_lag(x, y, dt, max_shift)


def lag(episode, signal=None, max_shift=20):
    """Lag of run B behind run A for one signal, or every state signal, in an episode."""
    a, b = episode["runs"]
    names = [signal] if signal else list(episode["signals"][0])
    rows = []
    for name in names:
        row = tracking(a, b, name, episode["dt"], max_shift, signals=episode["signals"])
        rows.append({"signal": name, **row})
    return rows


_UNRELIABLE = {
    "limit": "best shift is at the search limit",
    "weak": "shifting barely helps",
    "flat": "every shift matches about as well",
}


def format_lag(rows):
    lines = [f"  {'lag (B behind A)':20} {'Lag(s)':>8} {'RMSE':>9} {'Aligned RMSE':>13}"]
    for r in rows:
        if r.get("reliable", True):
            lines.append(
                f"  {r['signal']:20} {r['lag_seconds']:>8.3f} {r['rmse']:>9.4g} {r['aligned_rmse']:>13.4g}"
            )
        else:
            lines.append(
                f"  {r['signal']:20} {'none':>8} {r['rmse']:>9.4g} {'-':>13}  {_UNRELIABLE[r['reason']]}"
            )
    if not all(r.get("reliable", True) for r in rows):
        lines.append("  none: no reliable lag was found, so no value is given")
    return lines


# Unit conversion --------------------------------------------------------------------------


class JointMap:
    """Convert between a recording's joint units and MuJoCo radians (or metres).

    units:
      rad      values are already in model units
      deg      degrees
      lerobot  LeRobot normalized units: -100..100 over the joint range, or 0..100 for
               gripper-like joints (names matching grip, claw or finger). The joint range
               comes from the model, so this assumes the robot was calibrated to the same
               limits.
    flip: names whose direction is reversed between the recording and the model.
    """

    def __init__(self, names, ranges, units="rad", flip=(), unit_range=None):
        if units not in UNITS:
            raise ValueError(f"units must be one of {', '.join(UNITS)}")
        unknown = set(flip) - set(names)
        if unknown:
            raise ValueError(f"Cannot flip unknown joint(s): {', '.join(sorted(unknown))}")
        self.names, self.units = list(names), units
        self.ranges = [tuple(map(float, r)) for r in ranges]
        self.signs = [-1.0 if n in flip else 1.0 for n in self.names]
        unit_range = dict(unit_range or {})
        self.unit_ranges = [
            unit_range.get(n, (0.0, 100.0) if GRIP.search(n) else (-100.0, 100.0))
            for n in self.names
        ]
        if units == "lerobot":
            for n, (lo, hi) in zip(self.names, self.ranges):
                if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                    raise ValueError(
                        f"Joint {n!r} has no finite range in the model, which lerobot units need"
                    )

    def to_model(self, values):
        out = []
        for v, sign, (lo, hi), (ulo, uhi) in zip(
            values, self.signs, self.ranges, self.unit_ranges
        ):
            v = sign * v
            if self.units == "deg":
                v = math.radians(v)
            elif self.units == "lerobot":
                v = lo + (v - ulo) / (uhi - ulo) * (hi - lo)
            out.append(v)
        return out

    def from_model(self, values):
        out = []
        for q, sign, (lo, hi), (ulo, uhi) in zip(
            values, self.signs, self.ranges, self.unit_ranges
        ):
            if self.units == "deg":
                q = math.degrees(q)
            elif self.units == "lerobot":
                q = ulo + (q - lo) / (hi - lo) * (uhi - ulo)
            out.append(sign * q)
        return out


# Replay -----------------------------------------------------------------------------------


def _key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _match_actuators(model, mujoco, names, joint_names=None):
    """Return actuator ids for state signals, matched by joint name or in actuator order."""
    acts = []
    for i in range(model.nu):
        if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        jid = int(model.actuator_trnid[i, 0])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        acts.append((i, jid, jname))
    if joint_names:
        if len(joint_names) != len(names):
            raise ValueError(
                f"--joints lists {len(joint_names)} joints for {len(names)} state signals"
            )
        by_name = {j: (i, jid) for i, jid, j in acts}
        missing = [j for j in joint_names if j not in by_name]
        if missing:
            raise ValueError(
                f"No joint actuator for {', '.join(missing)}. Model joints with actuators: "
                + ", ".join(j for _, _, j in acts)
            )
        return [by_name[j] for j in joint_names]
    by_key = {_key(j): (i, jid) for i, jid, j in acts}
    matched = [by_key.get(_key(n)) for n in names]
    if all(matched):
        return matched
    if len(acts) < len(names):
        raise ValueError(
            f"The model has {len(acts)} joint actuators for {len(names)} state signals. "
            "Pass joints=[...] to choose them"
        )
    return [(i, jid) for i, jid, _ in acts[: len(names)]]


def replay(
    episode,
    model_path,
    *,
    run=0,
    units="rad",
    flip=(),
    joints=None,
    unit_range=None,
    images=False,
    camera=None,
    view=None,
    image_size=(400, 300),
    name="MuJoCo replay",
):
    """Replay one run's commands in a MuJoCo model and return (sim_run, real_run).

    The state signals must be the joint positions and the action signals their position
    commands, in the same order. Each recorded command is held for one recording
    interval. The simulation starts at the run's first recorded state. Both returned runs
    carry the same command values, so state differences come from the model, not the
    policy.
    """
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError(
            "Replay needs MuJoCo: python -m pip install 'policydiff[sim]'"
        ) from exc
    from .recorder import Run

    states, actions = episode["signals"]
    if len(states) != len(actions):
        raise ValueError(
            f"Replay needs one command per joint: {len(states)} state signals, "
            f"{len(actions)} action signals"
        )
    real = episode["runs"][run]
    dt = float(episode["dt"])
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    pairs = _match_actuators(model, mujoco, states, joints)
    act_ids = [a for a, _ in pairs]
    qadr = [int(model.jnt_qposadr[j]) for _, j in pairs]
    ranges = [tuple(model.jnt_range[j]) if model.jnt_limited[j] else (math.nan, math.nan)
              for _, j in pairs]
    jmap = JointMap(states, ranges, units, flip, unit_range)
    # Hold each command for one recording interval. When dt is not a whole number of
    # model timesteps, the step count alternates so the simulated clock tracks t = i * dt.
    timestep = float(model.opt.timestep)

    S = len(states)
    frames = real["frames"]
    for k, q in zip(qadr, jmap.to_model(frames[0][1 : 1 + S])):
        data.qpos[k] = q
    mujoco.mj_forward(model, data)

    renderer = cam = None
    if images:
        width, height = image_size
        renderer = mujoco.Renderer(model, height, width)
        if camera is not None:
            cam = camera
        else:
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            if view:
                cam.azimuth, cam.elevation, cam.distance = view[:3]
                if len(view) == 6:
                    cam.lookat[:] = view[3:]

    def jpeg():
        import io

        from PIL import Image

        renderer.update_scene(data, cam)
        buf = io.BytesIO()
        Image.fromarray(renderer.render()).save(buf, "JPEG", quality=80)
        return buf.getvalue()

    sim = Run(name, "Simulation")
    real_run = Run(real["name"], real.get("source", "Hardware"),
                   has_rewards=real.get("has_rewards"))
    data.time = 0.0
    for index, f in enumerate(frames):
        state = jmap.from_model([float(data.qpos[k]) for k in qadr])
        command = f[1 + S : 1 + 2 * S]
        sim.log(dict(zip(states, state)), dict(zip(actions, command)),
                jpeg=jpeg() if renderer else None)
        real_run.log(dict(zip(states, f[1 : 1 + S])), dict(zip(actions, command)),
                     reward=f[0], jpeg=_b64(f[-1]))
        for a, q in zip(act_ids, jmap.to_model(command)):
            data.ctrl[a] = q
        target = (index + 1) * dt
        while data.time + timestep / 2 < target:
            mujoco.mj_step(model, data)
        if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            raise ValueError(
                f"The simulation became unstable at {data.time:.3f} s (step {index}). "
                "Check the units, --flip and joint mapping, or the model's actuator gains"
            )
    if renderer is not None:
        renderer.close()
    return sim, real_run


def _b64(image):
    if not image:
        return None
    import base64

    return base64.b64decode(image)


def parse_view(text):
    """Parse 'AZ,EL,DIST' or 'AZ,EL,DIST,X,Y,Z' for a free camera."""
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) not in (3, 6) or not all(map(math.isfinite, values)):
        raise ValueError("--view takes AZ,EL,DIST or AZ,EL,DIST,X,Y,Z")
    return values
