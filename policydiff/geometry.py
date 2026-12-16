"""Offline model export. Mesh vertices stay in MuJoCo's compiled local frame."""


def _load(path, packages=None, xacro_args=None):
    from .description import load_model

    return load_model(path, packages=packages, xacro_args=xacro_args)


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
    run,
    model_path,
    qpos,
    *,
    groups=None,
    attribution=None,
    action_unit=None,
    packages=None,
    xacro_args=None,
):
    """Attach geometry and FK for one recording. Supply one full qpos per sample.

    Pass a compiled MjModel or a local MJCF, URDF, xacro or Gazebo SDF file.
    ``packages`` maps ROS package or Gazebo model names to directories for
    package:// and model:// mesh URIs and ``xacro_args`` sets xacro arguments.
    By default, prefer visual-only geoms per body. An explicit group list
    overrides this filter.
    """
    import mujoco as mj
    import numpy as np

    m = (
        model_path
        if isinstance(model_path, mj.MjModel)
        else _load(model_path, packages, xacro_args)
    )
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
        # Compare ints: newer MuJoCo enums do not match NumPy integers in tuples.
        kind = int(m.jnt_type[j])
        if kind not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            continue
        joints.append(
            dict(
                name=m.joint(j).name or f"Joint {j}",
                body=int(m.jnt_bodyid[j]),
                unit="rad" if kind == int(mj.mjtJoint.mjJNT_HINGE) else "m",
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


def bind_recordings(episodes, path, *, action_unit=None, packages=None, xacro_args=None):
    """Bind generic trace columns by name for models with scalar joints only."""
    import mujoco as mj
    from types import SimpleNamespace

    model = (
        path if isinstance(path, mj.MjModel) else _load(path, packages, xacro_args)
    )
    if not model.njnt or any(
        int(k) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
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
    if not isinstance(m, dict):
        raise ValueError("Invalid model layout")
    n = m.get("bodies")
    parents = m.get("parents")
    geoms = m.get("geoms")
    joints = m.get("joints")
    if (
        type(n) is not int
        or n < 2
        or not isinstance(parents, list)
        or len(parents) != n
        or not isinstance(geoms, list)
        or not geoms
        or not isinstance(joints, list)
    ):
        raise ValueError("Invalid model layout")
    for i, b in enumerate(parents):
        if type(b) != int or not 0 <= b < max(i, 1):
            raise ValueError("Invalid body hierarchy")
    for part in geoms + joints:
        if not isinstance(part, dict) or type(part.get("body")) != int or not 0 < part["body"] < n:
            raise ValueError("Invalid body index")
    for joint in joints:
        if (
            joint.get("unit") not in ("rad", "m")
            or type(joint.get("column")) != int
            or joint["column"] < 0
        ):
            raise ValueError("Invalid joint descriptor")
    for r in ep["runs"]:
        motion = r.get("motion") if isinstance(r, dict) else None
        if (
            not isinstance(motion, dict)
            or not isinstance(motion.get("poses"), list)
            or not isinstance(motion.get("qpos"), list)
            or not isinstance(r.get("frames"), list)
        ):
            raise ValueError("Missing run motion for model")
        if len(motion["poses"]) != len(r["frames"]) or len(motion["qpos"]) != len(
            r["frames"]
        ):
            raise ValueError("Number of poses differs from frame count")
        for pose, q in zip(motion["poses"], motion["qpos"]):
            if not isinstance(pose, list) or len(pose) != n or any(
                not isinstance(p, list)
                or len(p) != 7
                or not all(type(c) in (int, float) and isfinite(c) for c in p)
                for p in pose
            ):
                raise ValueError("Invalid body pose")
            if (
                not isinstance(q, list)
                or not all(type(c) in (int, float) and isfinite(c) for c in q)
                or any(j["column"] >= len(q) for j in joints)
            ):
                raise ValueError("Invalid joint position vector")
