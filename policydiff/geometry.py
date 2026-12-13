"""Offline model export. Mesh vertices stay in MuJoCo's compiled local frame."""

from pathlib import Path
import xml.etree.ElementTree as ET


def _load(path):
    import mujoco as mj

    path = Path(path).resolve()
    if path.suffix.lower() != ".urdf":
        return mj.MjModel.from_xml_path(str(path))
    # The URDF importer otherwise drops visual geometry and fuses fixed links.
    robot = ET.parse(path).getroot()
    options = robot.find("mujoco")
    if options is None:
        options = ET.SubElement(robot, "mujoco")
    compiler = options.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(options, "compiler")
    compiler.attrib.update(
        discardvisual="false",
        fusestatic="false",
        strippath="false",
        meshdir=str(path.parent / compiler.get("meshdir", ".")),
    )
    return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))


def _mesh(model, mesh):
    import numpy as np

    a, b = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
    vertices = model.mesh_vert[a : a + model.mesh_vertnum[mesh]]
    faces = model.mesh_face[b : b + model.mesh_facenum[mesh]]
    # OBJ files often repeat each vertex once per face.
    verts, indices = np.unique(vertices, axis=0, return_inverse=True)
    return dict(
        vertices=verts.astype(float).round(8).ravel().tolist(),
        faces=indices.reshape(-1)[faces].ravel().tolist(),
    )


def attach_model(
    run, model_path, qpos, *, groups=None, attribution=None, action_unit=None
):
    """Attach geometry and FK for one recording. Supply one full qpos per sample.

    Pass a compiled MjModel or a local MJCF/URDF file. By default, prefer
    visual-only geoms per body. An explicit group list overrides this filter.
    """
    import mujoco as mj
    import numpy as np

    m = model_path if isinstance(model_path, mj.MjModel) else _load(model_path)
    rows = np.asarray(qpos, dtype=float)
    if rows.shape != (len(run.frames), m.nq) or not np.isfinite(rows).all():
        raise ValueError(
            f"Expected {len(run.frames)} finite poses with {m.nq} entries each"
        )
    geoms = []
    meshes = {}
    visuals = {
        int(m.geom_bodyid[i])
        for i in range(m.ngeom)
        if not (m.geom_contype[i] or m.geom_conaffinity[i]) and m.geom_rgba[i, 3] > 0
    }
    for i in range(m.ngeom):
        body = int(m.geom_bodyid[i])
        if not body:
            continue
        if groups is not None:
            if m.geom_group[i] not in groups:
                continue
        elif body in visuals and (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        kind = mj.mjtGeom(int(m.geom_type[i])).name.removeprefix("mjGEOM_").lower()
        if kind not in {"box", "sphere", "capsule", "cylinder", "ellipsoid", "mesh"}:
            raise ValueError(f"Unsupported robot geometry {kind}")
        mat = m.geom_matid[i]
        rgba = (
            m.mat_rgba[mat]
            if mat >= 0 and np.allclose(m.geom_rgba[i], [0.5, 0.5, 0.5, 1])
            else m.geom_rgba[i]
        )
        if not rgba[3]:
            continue
        g = dict(
            body=body,
            kind=kind,
            size=m.geom_size[i].tolist(),
            pos=m.geom_pos[i].tolist(),
            quat=m.geom_quat[i].tolist(),
            color=rgba.tolist(),
        )
        if kind == "mesh":
            key = str(m.geom_dataid[i])
            if key not in meshes:
                meshes[key] = _mesh(m, int(key))
            g["mesh"] = key
        geoms.append(g)
    if not geoms:
        raise ValueError("No supported body geometry found")
    joints = []
    for j in range(m.njnt):
        kind = m.jnt_type[j]
        if kind not in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
            continue
        joints.append(
            dict(
                name=m.joint(j).name or f"Joint {j}",
                body=int(m.jnt_bodyid[j]),
                unit="rad" if kind == mj.mjtJoint.mjJNT_HINGE else "m",
                column=int(m.jnt_qposadr[j]),
            )
        )
    data = mj.MjData(m)
    poses = []
    for row in rows:
        data.qpos[:] = row
        mj.mj_forward(m, data)
        poses.append(np.column_stack((data.xpos, data.xquat)).round(8).tolist())
    if action_unit is not None and (
        not isinstance(action_unit, str)
        or not action_unit
        or any(j["name"] not in run.schema[1] for j in joints)
    ):
        raise ValueError(
            "Action heatmaps require a unit and matching joint names in actions"
        )
    run.model = dict(
        actionUnit=action_unit,
        geoms=geoms,
        meshes=meshes,
        joints=joints,
        bodies=m.nbody,
        parents=m.body_parentid.tolist(),
        attribution=attribution,
    )
    run.motion = dict(poses=poses, qpos=rows.tolist())
    return run


def model_fields(*runs):
    model = getattr(runs[0], "model", None)
    if any(getattr(r, "model", None) != model for r in runs):
        raise ValueError("Both recordings must use the same model and geometry groups")
    if model and any(len(r.motion["poses"]) != len(r.frames) for r in runs):
        raise ValueError("Attach the model after recording the final frame")
    return {"model": model} if model else {}


def bind_recordings(episodes, path, *, action_unit=None):
    """Bind generic trace columns by name for models with scalar joints only."""
    import mujoco as mj
    from types import SimpleNamespace

    model = _load(path)
    if not model.njnt or any(
        k not in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
        for k in model.jnt_type
    ):
        raise ValueError("Use attach_model with full qpos for free or ball joints")
    names = [model.joint(i).name for i in range(model.njnt)]
    for ep in episodes:
        if "signals" not in ep:
            raise ValueError("Expected a generic PolicyDiff recording")
        state = ep["signals"][0]
        missing = [name for name in names if not name or state.count(name) != 1]
        if missing:
            raise ValueError(
                f"Expected exactly one state column per joint. Check {missing}"
            )
        cols = [state.index(name) + 1 for name in names]
        for r in ep["runs"]:
            run = SimpleNamespace(frames=r["frames"], schema=ep["signals"])
            poses = [[row[j] for j in cols] for row in run.frames]
            attach_model(run, model, poses, action_unit=action_unit)
            ep["model"] = run.model
            r["motion"] = run.motion
    return episodes


def check_geometry(ep):
    """Reject inconsistent kinematics before export or comparison."""
    from math import isfinite

    m = ep.get("model")
    if m is None:
        return
    n = m["bodies"]
    if not isinstance(n, int) or n < 2 or len(m["parents"]) != n or not m["geoms"]:
        raise ValueError("Invalid model layout")
    for i, b in enumerate(m["parents"]):
        if type(b) != int or not 0 <= b < max(i, 1):
            raise ValueError("Invalid body hierarchy")
    for part in m["geoms"] + m["joints"]:
        if type(part["body"]) != int or not 0 < part["body"] < n:
            raise ValueError("Invalid body index")
    for joint in m["joints"]:
        if (
            joint["unit"] not in ("rad", "m")
            or type(joint["column"]) != int
            or joint["column"] < 0
        ):
            raise ValueError("Invalid joint descriptor")
    for r in ep["runs"]:
        motion = r["motion"]
        if len(motion["poses"]) != len(r["frames"]) or len(motion["qpos"]) != len(
            r["frames"]
        ):
            raise ValueError("Number of poses differs from frame count")
        for pose, q in zip(motion["poses"], motion["qpos"]):
            if len(pose) != n or any(
                len(p) != 7 or not all(map(isfinite, p)) for p in pose
            ):
                raise ValueError("Invalid body pose")
            if not all(map(isfinite, q)) or any(
                j["column"] >= len(q) for j in m["joints"]
            ):
                raise ValueError("Invalid joint position vector")
