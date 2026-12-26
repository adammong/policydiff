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
    from .description import mimic_joints as model_mimics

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

    def geom_rgba(i):
        mat = m.geom_matid[i]
        return (
            m.mat_rgba[mat]
            if mat >= 0 and np.allclose(m.geom_rgba[i], [0.5, 0.5, 0.5, 1])
            else m.geom_rgba[i]
        )

    def is_visual(i):
        return not (m.geom_contype[i] or m.geom_conaffinity[i])

    visual_rgbas = {}
    for i in range(m.ngeom):
        body = int(m.geom_bodyid[i])
        if body and is_visual(i):
            visual_rgbas.setdefault(body, []).append(geom_rgba(i))
    visuals = {
        body
        for body, rgbas in visual_rgbas.items()
        if any(rgba[3] > 0 for rgba in rgbas)
    }
    mimics = model_mimics(m)
    geoms = []
    meshes = {}
    for i in range(m.ngeom):
        body = int(m.geom_bodyid[i])
        if not body:
            continue
        visual = is_visual(i)
        if groups is not None:
            if m.geom_group[i] not in groups:
                continue
        elif not visual and body in visuals:
            continue
        kind = mj.mjtGeom(int(m.geom_type[i])).name.removeprefix("mjGEOM_").lower()
        if kind not in {"box", "sphere", "capsule", "cylinder", "ellipsoid", "mesh"}:
            raise ValueError(f"Unsupported robot geometry {kind}")
        rgba = geom_rgba(i)
        if not rgba[3]:
            # A transparent visual can be inherited by collision geoms on the
            # same body. If every visual geom is transparent, fall back to an
            # opaque collision geom instead of dropping the body.
            if (
                groups is None
                and not visual
                and body in visual_rgbas
                and body not in visuals
                and any(np.allclose(r, rgba) for r in visual_rgbas[body])
            ):
                rgba = np.array([0.5, 0.5, 0.5, 1.0])
            else:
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
        name = m.joint(j).name or f"Joint {j}"
        if name in mimics:
            continue
        joints.append(
            dict(
                name=name,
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
    from .description import mimic_joints as model_mimics

    model = (
        path if isinstance(path, mj.MjModel) else _load(path, packages, xacro_args)
    )
    if not model.njnt or any(
        int(k) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
        for k in model.jnt_type
    ):
        raise ValueError("Use attach_model with full qpos for free or ball joints")
    names = [model.joint(i).name for i in range(model.njnt)]
    mimics = model_mimics(model)
    required = [name for name in names if not (name and name in mimics)]
    for ep in episodes:
        if "signals" not in ep:
            raise ValueError("Expected a generic PolicyDiff recording")
        state = ep["signals"][0]
        missing = [name for name in required if not name or state.count(name) != 1]
        if missing:
            raise ValueError(
                f"Expected exactly one state column per joint. Check {missing}"
            )
        cols = {name: state.index(name) + 1 for name in required if name}
        for r in ep["runs"]:
            run = SimpleNamespace(frames=r["frames"], schema=ep["signals"])

            def joint_value(row, name, values, seen=()):
                if name in values:
                    return values[name]
                spec = mimics.get(name)
                if spec is None or name in seen:
                    return 0.0
                target, multiplier, offset = spec
                return multiplier * joint_value(
                    row, target, values, seen + (name,)
                ) + offset

            poses = []
            for row in run.frames:
                values = {name: row[col] for name, col in cols.items()}
                poses.append([joint_value(row, name, values) for name in names])
            attach_model(run, model, poses, action_unit=action_unit)
            ep["model"] = run.model
            r["motion"] = run.motion
    return episodes


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value):
    from math import isfinite

    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _all_finite(values):
    """`all(_is_finite_number(x) for x in values)` for a list, at C speed when it holds plain numbers."""
    from math import isfinite

    if set(map(type, values)) <= {int, float}:
        return all(map(isfinite, values))
    return all(_is_finite_number(x) for x in values)


def _is_vec(value, length):
    return isinstance(value, list) and len(value) == length and _all_finite(value)


def _has_mesh(meshes, key):
    if isinstance(key, bool) or not isinstance(key, (str, int)):
        return False
    return isinstance(meshes, dict) and (key in meshes or str(key) in meshes)


def _valid_mesh(mesh):
    # Mirrors the mesh payload check in viewer3d.js validGeometry().
    if not isinstance(mesh, dict):
        return False
    vertices, faces = mesh.get("vertices"), mesh.get("faces")
    return (
        isinstance(vertices, list)
        and len(vertices) % 3 == 0
        and _all_finite(vertices)
        and isinstance(faces, list)
        and len(faces) % 3 == 0
        and (
            not faces
            or (all(t is int for t in set(map(type, faces))) and min(faces) >= 0 and 3 * max(faces) < len(vertices))
        )
    )


def geometry_issues(ep):
    """Collect every kinematics / model geometry problem as Issue instances."""
    from .artifacts import Issue

    issues = []
    if not isinstance(ep, dict):
        return issues
    m = ep.get("model")
    if m is None:
        return issues
    if not isinstance(m, dict):
        return [
            Issue(
                "geometry_invalid_layout",
                "error",
                "model",
                "Model metadata must be a mapping",
                None,
            )
        ]
    n = m.get("bodies")
    parents = m.get("parents")
    geoms = m.get("geoms")
    joints = m.get("joints")
    meshes = m.get("meshes")
    valid_n = _is_int(n) and n >= 2
    if (
        not valid_n
        or not isinstance(parents, list)
        or len(parents) != n
        or not isinstance(geoms, list)
        or not geoms
        or not isinstance(meshes, dict)
    ):
        issues.append(
            Issue(
                "geometry_invalid_layout",
                "error",
                "model",
                "Invalid model layout",
                None,
            )
        )
    if isinstance(parents, list):
        for i, b in enumerate(parents):
            if not _is_int(b) or not 0 <= b < max(i, 1):
                issues.append(
                    Issue(
                        "geometry_invalid_hierarchy",
                        "error",
                        f"model.parents[{i}]",
                        "Invalid body hierarchy",
                        None,
                    )
                )
    if isinstance(geoms, list) and valid_n:
        supported = {"box", "sphere", "capsule", "cylinder", "ellipsoid", "mesh"}
        for i, part in enumerate(geoms):
            if not isinstance(part, dict) or not _is_int(part.get("body")) or not 0 < part["body"] < n:
                issues.append(
                    Issue(
                        "geometry_invalid_body_index",
                        "error",
                        f"model.geoms[{i}]",
                        "Invalid body index",
                        None,
                    )
                )
            if not isinstance(part, dict):
                continue
            valid_geom = (
                part.get("kind") in supported
                and _is_vec(part.get("pos"), 3)
                and _is_vec(part.get("quat"), 4)
                and _is_vec(part.get("size"), 3)
                and _is_vec(part.get("color"), 4)
                and (
                    part.get("kind") != "mesh"
                    or _has_mesh(meshes, part.get("mesh"))
                )
            )
            if not valid_geom:
                issues.append(
                    Issue(
                        "geometry_invalid_geom",
                        "error",
                        f"model.geoms[{i}]",
                        "Invalid geometry descriptor",
                        None,
                    )
                )
    if isinstance(meshes, dict):
        for key, mesh in meshes.items():
            if not _valid_mesh(mesh):
                issues.append(
                    Issue(
                        "geometry_invalid_mesh",
                        "error",
                        f"model.meshes[{key!r}]",
                        "Invalid mesh vertices or faces",
                        None,
                    )
                )
    signals = ep.get("signals")
    actions = (
        signals[1]
        if isinstance(signals, list) and len(signals) > 1 and isinstance(signals[1], list)
        else None
    )
    valid_joints = []
    if not isinstance(joints, list):
        issues.append(
            Issue(
                "geometry_invalid_layout",
                "error",
                "model.joints",
                "Invalid model layout",
                None,
            )
        )
    else:
        for i, joint in enumerate(joints):
            if not isinstance(joint, dict):
                issues.append(
                    Issue(
                        "geometry_invalid_joint",
                        "error",
                        f"model.joints[{i}]",
                        "Invalid joint descriptor",
                        None,
                    )
                )
                continue
            if valid_n and (not _is_int(joint.get("body")) or not 0 < joint["body"] < n):
                issues.append(
                    Issue(
                        "geometry_invalid_body_index",
                        "error",
                        f"model.joints[{i}]",
                        "Invalid body index",
                        None,
                    )
                )
            if m.get("actionUnit") and (
                actions is None or joint.get("name") not in actions
            ):
                issues.append(
                    Issue(
                        "geometry_action_joint_mismatch",
                        "error",
                        f"model.joints[{i}]",
                        "Action heatmaps require matching joint names in actions",
                        None,
                    )
                )
            if (
                not isinstance(joint.get("name"), str)
                or joint.get("unit") not in ("rad", "m")
                or not _is_int(joint.get("column"))
                or joint["column"] < 0
            ):
                issues.append(
                    Issue(
                        "geometry_invalid_joint",
                        "error",
                        f"model.joints[{i}]",
                        "Invalid joint descriptor",
                        None,
                    )
                )
            else:
                valid_joints.append(joint)
    runs = ep.get("runs")
    if not isinstance(runs, list):
        return issues
    for ri, r in enumerate(runs):
        if not isinstance(r, dict):
            continue
        motion = r.get("motion")
        if (
            not isinstance(motion, dict)
            or not isinstance(motion.get("poses"), list)
            or not isinstance(motion.get("qpos"), list)
        ):
            issues.append(
                Issue(
                    "geometry_missing_motion",
                    "error",
                    f"runs[{ri}].motion",
                    "Missing or invalid motion data",
                    None,
                )
            )
            continue
        frames = r.get("frames")
        if isinstance(frames, list) and (
            len(motion["poses"]) != len(frames) or len(motion["qpos"]) != len(frames)
        ):
            issues.append(
                Issue(
                    "geometry_pose_count_mismatch",
                    "error",
                    f"runs[{ri}].motion",
                    "Number of poses differs from frame count",
                    None,
                )
            )
        for fi, pose in enumerate(motion["poses"]):
            if valid_n and (
                not isinstance(pose, list)
                or len(pose) != n
                or not all(isinstance(p, list) and len(p) == 7 for p in pose)
                or not _all_finite([x for p in pose for x in p])
            ):
                issues.append(
                    Issue(
                        "geometry_invalid_pose",
                        "error",
                        f"runs[{ri}].motion.poses[{fi}]",
                        "Invalid body pose",
                        None,
                    )
                )
        for fi, q in enumerate(motion["qpos"]):
            if (
                not isinstance(q, list)
                or not _all_finite(q)
                or any(j["column"] >= len(q) for j in valid_joints)
            ):
                issues.append(
                    Issue(
                        "geometry_invalid_qpos",
                        "error",
                        f"runs[{ri}].motion.qpos[{fi}]",
                        "Invalid joint position vector",
                        None,
                    )
                )
    return issues


def check_geometry(ep):
    """Reject inconsistent kinematics before export or comparison."""
    for issue in geometry_issues(ep):
        if issue.severity == "error":
            raise ValueError(issue.message)
