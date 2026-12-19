"""Load robot descriptions (MJCF, URDF, xacro, SDF, USD) into a MuJoCo model.

URDF, xacro, Gazebo SDF and OpenUSD / Isaac Sim files are preprocessed before
MuJoCo compiles them:

- xacro is expanded with optional ``name:=value`` arguments.
- Gazebo ``.sdf`` ``<model>`` descriptions are converted to URDF (world files
  and plugins are out of scope).
- OpenUSD ``.usd``/``.usda``/``.usdc`` articulations are converted to URDF
  (via optional ``usd-core`` / ``pxr``, or a stdlib fallback for ASCII ``.usda``).
- ``package://``, ``model://`` and ``file://`` mesh URIs become absolute paths.
- Meshes MuJoCo cannot read (Collada ``.dae`` and others) are converted to
  temporary OBJ files with trimesh, applying the Collada unit scale and up axis.
  Collada visuals with several materials split into one visual per color.
"""

from collections import deque
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlparse
import math
import os
import tempfile
import weakref
import xml.etree.ElementTree as ET

NATIVE_MESHES = {".stl", ".obj", ".msh"}
GAZEBO_MODEL_ENV_VARS = (
    "GZ_SIM_RESOURCE_PATH",
    "IGN_GAZEBO_RESOURCE_PATH",
    "GAZEBO_MODEL_PATH",
)
SUPPORTED_SDF_JOINTS = {
    "revolute",
    "continuous",
    "prismatic",
    "fixed",
    "ball",
    "universal",
}
_IDENTITY = (
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    (0.0, 0.0, 0.0),
)


def is_xacro(path):
    return Path(path).name.lower().endswith(".xacro")


def is_sdf(path):
    return Path(path).suffix.lower() == ".sdf"


def is_usd(path):
    from .usd_description import is_usd as _is_usd

    return _is_usd(path)


def usd_to_urdf(path, *, scratch=None):
    from .usd_description import usd_to_urdf as _usd_to_urdf

    return _usd_to_urdf(path, scratch=scratch)


def load_model(path, *, packages=None, xacro_args=None):
    """Compile a local MJCF, URDF, xacro, Gazebo SDF or OpenUSD file into an MjModel.

    ``packages`` maps ROS package or Gazebo model names to directories and
    takes precedence over ``ROS_PACKAGE_PATH``, ``AMENT_PREFIX_PATH``,
    ``package.xml`` files, ``GZ_SIM_RESOURCE_PATH``,
    ``IGN_GAZEBO_RESOURCE_PATH``, ``GAZEBO_MODEL_PATH`` and ``model.config``
    files found above the description. ``xacro_args`` maps xacro argument
    names to values.
    """
    import mujoco as mj

    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Missing robot description {path}")
    urdf = path.suffix.lower() == ".urdf" or is_xacro(path)
    sdf = is_sdf(path)
    usd = is_usd(path)
    if not (urdf or sdf or usd):
        if packages or xacro_args:
            raise ValueError(
                "Package and xacro options apply to URDF, xacro and SDF only"
            )
        return mj.MjModel.from_xml_path(str(path))
    if xacro_args and not is_xacro(path):
        raise ValueError("xacro arguments require a .xacro file")
    resolver = PackageResolver(path, packages)
    with tempfile.TemporaryDirectory(prefix="policydiff-mesh-") as scratch:
        scratch_dir = Path(scratch)
        try:
            if is_xacro(path):
                robot = ET.fromstring(expand_xacro(path, xacro_args, resolver))
            elif sdf:
                robot = ET.fromstring(sdf_to_urdf(path))
            elif usd:
                robot = ET.fromstring(usd_to_urdf(path, scratch=scratch_dir))
            else:
                robot = ET.parse(path).getroot()
        except ET.ParseError as exc:
            raise ValueError(f"Malformed URDF XML in {path}: {exc}") from exc
        if robot.tag != "robot":
            raise ValueError(f"Expected a URDF <robot> in {path}")
        mimics = _urdf_mimics(robot)
        prepare_urdf(robot, path, resolver, scratch_dir)
        try:
            model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        except ValueError as exc:
            raise ValueError(f"MuJoCo cannot compile {path.name}: {exc}") from exc
    if mimics:
        _MODEL_MIMICS[model] = mimics
    return model


_MODEL_MIMICS = weakref.WeakKeyDictionary()


MOVABLE_URDF_JOINTS = ("revolute", "continuous", "prismatic")


def urdf_movable_joints(robot):
    """Return movable non-mimic URDF joint names in document order.

    Shared by ``doctor --robot`` and ``load_model`` so both agree on which
    joints need a state column. Raises ``ValueError`` for unnamed joints and
    invalid ``<mimic>`` tags.
    """
    mimics = _urdf_mimics(robot)
    return [
        joint.get("name")
        for joint in robot.findall("joint")
        if joint.get("type") in MOVABLE_URDF_JOINTS
        and joint.get("name") not in mimics
    ]


def _urdf_mimics(robot):
    joints = robot.findall("joint")
    for joint in joints:
        if not (joint.get("name") or "").strip():
            raise ValueError("Malformed URDF: <joint> missing name")
    movable = {
        joint.get("name")
        for joint in joints
        if joint.get("type") in MOVABLE_URDF_JOINTS
    }
    mimics = {}
    for joint in joints:
        mimic = joint.find("mimic")
        name = joint.get("name")
        # MuJoCo only compiles movable joints; a mimic on a fixed joint is inert.
        if mimic is None or joint.get("type") not in MOVABLE_URDF_JOINTS:
            continue
        target = mimic.get("joint")
        if not (target or "").strip():
            raise ValueError(f"URDF mimic on joint {name!r} is missing its joint")
        if target == name or target not in movable:
            raise ValueError(
                f"URDF mimic on joint {name!r} references unknown or "
                f"non-movable joint {target!r}"
            )

        def number(attr, default):
            text = mimic.get(attr)
            if text is None or not text.strip():
                return default
            try:
                value = float(text)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid URDF mimic {attr} on joint {name!r}: {text!r}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(
                    f"Non-finite URDF mimic {attr} on joint {name!r}: {text!r}"
                )
            return value

        mimics[name] = (target, number("multiplier", 1.0), number("offset", 0.0))
    for name in mimics:
        seen = {name}
        target = mimics[name][0]
        while target in mimics:
            if target in seen:
                raise ValueError(f"Cyclic URDF mimic chain through joint {name!r}")
            seen.add(target)
            target = mimics[target][0]
    return mimics


def mimic_joints(model):
    """Return URDF mimic joint metadata for a model returned by ``load_model``."""
    return dict(_MODEL_MIMICS.get(model, {}))


class PackageResolver:
    """Find ROS package and Gazebo model directories without ROS or Gazebo."""

    def __init__(self, description, packages=None):
        self.description = Path(description).resolve()
        self.explicit = {k: Path(v).expanduser().resolve() for k, v in (packages or {}).items()}
        self.cache = {}
        self.model_cache = {}

    def __call__(self, name):
        if name in self.explicit:
            found = self.explicit[name]
            if not found.is_dir():
                raise ValueError(f"Package directory for {name} does not exist: {found}")
            return found
        if name not in self.cache:
            self.cache[name] = self._search(name)
        if self.cache[name] is None:
            raise ValueError(
                f"Cannot find ROS package {name!r}. Pass --package {name}=/path/to/{name} "
                "or set ROS_PACKAGE_PATH"
            )
        return self.cache[name]

    def resolve_model(self, name):
        """Find a Gazebo model directory for a ``model://`` URI."""
        if name in self.explicit:
            found = self.explicit[name]
            if not found.is_dir():
                raise ValueError(f"Model directory for {name} does not exist: {found}")
            return found
        if name not in self.model_cache:
            self.model_cache[name] = self._search_model(name)
        if self.model_cache[name] is None:
            raise ValueError(
                f"Cannot find Gazebo model {name!r}. Pass --package {name}=/path/to/{name} "
                "or set GZ_SIM_RESOURCE_PATH / GAZEBO_MODEL_PATH"
            )
        return self.model_cache[name]

    def _search(self, name):
        # Ancestors of the description, and their direct children (a workspace src folder).
        for parent in list(self.description.parents)[:6]:
            for candidate in (parent, parent / name):
                if _package_name(candidate) == name:
                    return candidate
        for root in filter(None, os.environ.get("ROS_PACKAGE_PATH", "").split(os.pathsep)):
            root = Path(root)
            if _package_name(root) == name:
                return root
            if root.is_dir():
                for xml in sorted(root.rglob("package.xml")):
                    if _package_name(xml.parent) == name:
                        return xml.parent
        for prefix in filter(None, os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)):
            share = Path(prefix) / "share" / name
            if share.is_dir():
                return share
        return None

    def _search_model(self, name):
        # Local model.config ancestor directories and their direct children.
        for parent in list(self.description.parents)[:6]:
            for candidate in (parent, parent / name):
                if _is_model_dir(candidate, name):
                    return candidate
        for env_var in GAZEBO_MODEL_ENV_VARS:
            for root in filter(None, os.environ.get(env_var, "").split(os.pathsep)):
                root = Path(root)
                if _is_model_dir(root, name):
                    return root
                direct = root / name
                if direct.is_dir():
                    return direct
                if root.is_dir():
                    for cfg in sorted(root.rglob("model.config")):
                        if _is_model_dir(cfg.parent, name):
                            return cfg.parent
        return None


def _package_name(directory):
    manifest = Path(directory) / "package.xml"
    if not manifest.is_file():
        return None
    try:
        return (ET.parse(manifest).getroot().findtext("name") or "").strip() or None
    except ET.ParseError:
        return None


def _model_config_name(directory):
    manifest = Path(directory) / "model.config"
    if not manifest.is_file():
        return None
    try:
        return (ET.parse(manifest).getroot().findtext("name") or "").strip() or None
    except ET.ParseError:
        return None


def _is_model_dir(directory, name):
    directory = Path(directory)
    if not (directory / "model.config").is_file():
        return False
    return _model_config_name(directory) == name or directory.name == name


def _rpy_to_matrix(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _quat_xyzw_to_matrix(qx, qy, qz, qw):
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid SDF quaternion with zero norm")
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _matrix_to_rpy(R):
    sp = max(-1.0, min(1.0, -R[2][0]))
    p = math.asin(sp)
    if abs(R[2][0]) < 1.0 - 1e-12:
        r = math.atan2(R[2][1], R[2][2])
        y = math.atan2(R[1][0], R[0][0])
    elif R[2][0] <= -1.0 + 1e-12:
        p = math.pi / 2
        y = 0.0
        r = math.atan2(R[0][1], R[1][1])
    else:
        p = -math.pi / 2
        y = 0.0
        r = math.atan2(-R[0][1], R[1][1])
    return (r, p, y)


def _mat_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _mat_t(a):
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))


def _mat_vec(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def _tf_mul(a, b):
    ra, ta = a
    rb, tb = b
    rt = _mat_vec(ra, tb)
    return (_mat_mul(ra, rb), (ta[0] + rt[0], ta[1] + rt[1], ta[2] + rt[2]))


def _tf_inv(tf):
    r, t = tf
    rt = _mat_t(r)
    nt = _mat_vec(rt, t)
    return (rt, (-nt[0], -nt[1], -nt[2]))


def _parse_floats(text, counts, label, *, allow_inf=False):
    parts = (text or "").split()
    if isinstance(counts, int):
        counts = (counts,)
    if len(parts) not in counts:
        raise ValueError(f"Expected {' or '.join(map(str, counts))} numbers for {label}, got {text!r}")
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value for {label}: {text!r}") from exc
    if not allow_inf and not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Non-finite value for {label}: {text!r}")
    if allow_inf and any(math.isnan(v) for v in vals):
        raise ValueError(f"NaN value for {label}: {text!r}")
    return vals


def _parse_pose(elem):
    if elem is None or not (elem.text or "").strip():
        return _IDENTITY
    fmt = (elem.get("rotation_format") or "euler_rpy").strip().lower()
    degrees = (elem.get("degrees") or "").strip().lower() in ("true", "1")
    if fmt == "euler_rpy":
        x, y, z, r, p, yaw = _parse_floats(elem.text, 6, "SDF <pose>")
        if degrees:
            r, p, yaw = math.radians(r), math.radians(p), math.radians(yaw)
        return (_rpy_to_matrix(r, p, yaw), (x, y, z))
    if fmt == "quat_xyzw":
        x, y, z, qx, qy, qz, qw = _parse_floats(elem.text, 7, "SDF <pose>")
        return (_quat_xyzw_to_matrix(qx, qy, qz, qw), (x, y, z))
    raise ValueError(f"Unsupported SDF pose rotation_format {fmt!r}")


def _fmt_num(v):
    return f"{0.0 if abs(v) < 1e-12 else v:.10g}"


def _fmt_vec(vals):
    return " ".join(_fmt_num(v) for v in vals)


def _add_origin(parent, tf):
    r, t = tf
    rpy = _matrix_to_rpy(r)
    ET.SubElement(parent, "origin", xyz=_fmt_vec(t), rpy=_fmt_vec(rpy))


def _unique_name(base, used):
    name = base
    suffix = 1
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def sdf_to_urdf(source):
    """Convert an SDF ``<sdf><model>`` robot description into a URDF XML string.

    ``source`` may be an SDF XML string, a path to an ``.sdf`` file, or a
    parsed ``xml.etree.ElementTree.Element``. World files are rejected and
    ``<plugin>`` elements inside a model are ignored.
    """
    try:
        if isinstance(source, ET.Element):
            root = source
        elif isinstance(source, os.PathLike):
            root = ET.parse(source).getroot()
        elif isinstance(source, str):
            root = ET.fromstring(source) if source.lstrip().startswith("<") else ET.parse(source).getroot()
        else:
            raise ValueError(f"Unsupported SDF source: {type(source).__name__}")
    except ET.ParseError as exc:
        raise ValueError(f"Invalid SDF XML: {exc}") from exc

    if root.tag != "sdf":
        raise ValueError(f"Expected an SDF <sdf> root element, got <{root.tag}>")
    if root.find("world") is not None:
        raise ValueError(
            "SDF <world> files are not supported (world files and plugins are out of scope); "
            "pass a standalone <sdf><model> robot description"
        )
    models = root.findall("model")
    if not models:
        raise ValueError(
            "Expected a <model> element inside <sdf> (world files and plugins are out of scope)"
        )
    if len(models) > 1:
        raise ValueError(f"Expected a single <model> inside <sdf>, found {len(models)}")
    model = models[0]
    model_name = (model.get("name") or "robot").strip() or "robot"

    links = {}
    for link in model.findall("link"):
        name = (link.get("name") or "").strip()
        if not name:
            raise ValueError(f"SDF <link> missing name in model {model_name!r}")
        if name in links:
            raise ValueError(f"Duplicate SDF <link> name {name!r}")
        links[name] = link
    if not links:
        raise ValueError(f"SDF model {model_name!r} contains no <link> elements")

    frames = {}
    for frame in model.findall("frame"):
        name = (frame.get("name") or "").strip()
        if not name:
            raise ValueError(f"SDF <frame> missing name in model {model_name!r}")
        frames[name] = frame

    def resolve_attached_link(name):
        seen = set()
        cur = name
        while cur in frames and cur not in links and cur != "world":
            if cur in seen:
                raise ValueError(f"Cyclic SDF <frame> attached_to reference involving {cur!r}")
            seen.add(cur)
            attached = (frames[cur].get("attached_to") or "").strip()
            if not attached or attached == "__model__":
                break
            cur = attached
        return cur

    joints = {}
    joint_endpoints = {}
    joint_raw_child = {}
    parent_joint_of = {}
    children_of = {name: [] for name in links}
    implicit_world = False

    for joint in model.findall("joint"):
        jname = (joint.get("name") or "").strip()
        if not jname:
            raise ValueError(f"SDF <joint> missing name in model {model_name!r}")
        if jname in joints:
            raise ValueError(f"Duplicate SDF <joint> name {jname!r}")
        jtype = (joint.get("type") or "").strip().lower()
        if jtype not in SUPPORTED_SDF_JOINTS:
            raise ValueError(
                f"Unsupported SDF joint type {jtype!r} on joint {jname!r}. "
                f"Supported types: {', '.join(sorted(SUPPORTED_SDF_JOINTS))}"
            )
        raw_parent = (joint.findtext("parent") or "").strip()
        raw_child = (joint.findtext("child") or "").strip()
        if not raw_parent or not raw_child:
            raise ValueError(f"SDF joint {jname!r} requires both <parent> and <child>")
        parent_link = resolve_attached_link(raw_parent)
        child_link = resolve_attached_link(raw_child)
        if parent_link == "world" and "world" not in links:
            implicit_world = True
            children_of.setdefault("world", [])
        elif parent_link not in links:
            raise ValueError(f"SDF joint {jname!r} references unknown parent link {raw_parent!r}")
        if child_link not in links:
            raise ValueError(f"SDF joint {jname!r} references unknown child link {raw_child!r}")
        if parent_link == child_link:
            raise ValueError(f"SDF joint {jname!r} connects link {child_link!r} to itself")
        if child_link in parent_joint_of:
            raise ValueError(
                f"SDF link {child_link!r} has multiple parent joints; kinematic loops are not supported"
            )
        joints[jname] = joint
        joint_endpoints[jname] = (parent_link, child_link)
        joint_raw_child[jname] = raw_child
        parent_joint_of[child_link] = jname
        children_of[parent_link].append(child_link)

    all_links = (["world"] if implicit_world else []) + list(links)
    roots = [name for name in all_links if name not in parent_joint_of]
    if not roots:
        raise ValueError(f"SDF model {model_name!r} contains a kinematic cycle with no root link")
    visited = set()
    queue = deque(roots)
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in children_of.get(cur, ()):
            queue.append(nxt)
    if len(visited) != len(all_links):
        raise ValueError(f"SDF model {model_name!r} contains a kinematic cycle")

    # Resolve all named frame transforms in model coordinates with cycle detection.
    resolved_frames = {}
    resolving = set()

    def resolve_frame(name, *, kind=None):
        if name == "__model__":
            return _IDENTITY
        if name == "world" and name not in links and name not in frames:
            return _IDENTITY
        if kind == "link" and name in links:
            key = ("link", name)
            elem = links[name]
            pose_el = elem.find("pose")
            rel = (pose_el.get("relative_to") if pose_el is not None else None) or "__model__"
            rel_kind = None
        elif kind == "joint" and name in joints:
            key = ("joint", name)
            elem = joints[name]
            pose_el = elem.find("pose")
            explicit_rel = pose_el.get("relative_to") if pose_el is not None else None
            rel = explicit_rel or joint_raw_child[name]
            rel_kind = "link" if (not explicit_rel and rel in links) else None
        elif name in links:
            return resolve_frame(name, kind="link")
        elif name in joints:
            return resolve_frame(name, kind="joint")
        elif name in frames:
            key = ("frame", name)
            elem = frames[name]
            pose_el = elem.find("pose")
            rel = (
                (pose_el.get("relative_to") if pose_el is not None else None)
                or (elem.get("attached_to") or "").strip()
                or "__model__"
            )
            rel_kind = None
        else:
            raise ValueError(f"Unknown SDF reference frame {name!r}")

        if key in resolved_frames:
            return resolved_frames[key]
        if key in resolving:
            raise ValueError(f"Cyclic SDF relative_to reference involving {name!r}")
        resolving.add(key)
        try:
            tf = _tf_mul(resolve_frame(rel, kind=rel_kind), _parse_pose(pose_el))
        finally:
            resolving.remove(key)
        resolved_frames[key] = tf
        return tf

    link_tf = {name: resolve_frame(name, kind="link") for name in links}
    if implicit_world:
        link_tf["world"] = _IDENTITY
    joint_tf = {jname: resolve_frame(jname, kind="joint") for jname in joints}

    def resolve_element_pose(pose_el, default_link):
        explicit_rel = pose_el.get("relative_to") if pose_el is not None else None
        base = resolve_frame(explicit_rel) if explicit_rel else link_tf[default_link]
        return _tf_mul(base, _parse_pose(pose_el))

    # Each non-root link's URDF frame coincides with its parent joint frame.
    used_links = set(all_links)
    used_joints = set(joints)
    extra_root = None
    urdf_frame = {}
    if len(roots) == 1:
        urdf_frame[roots[0]] = _IDENTITY
    else:
        extra_root = _unique_name("__sdf_root__", used_links)
        for root_link in roots:
            urdf_frame[root_link] = link_tf[root_link]
    for child_link, jname in parent_joint_of.items():
        urdf_frame[child_link] = joint_tf[jname]

    robot = ET.Element("robot", name=model_name)
    if extra_root is not None:
        ET.SubElement(robot, "link", name=extra_root)
    if implicit_world:
        ET.SubElement(robot, "link", name="world")

    mat_counter = iter(range(1 << 30))
    for lname, link in links.items():
        urdf_link = ET.SubElement(robot, "link", name=lname)
        inv_urdf = _tf_inv(urdf_frame[lname])

        inertial = link.find("inertial")
        if inertial is not None:
            _convert_inertial(urdf_link, inertial, inv_urdf, resolve_element_pose, lname)

        for visual in link.findall("visual"):
            _convert_shape(
                urdf_link,
                "visual",
                visual,
                inv_urdf,
                resolve_element_pose,
                lname,
                mat_counter,
            )

        for collision in link.findall("collision"):
            _convert_shape(
                urdf_link,
                "collision",
                collision,
                inv_urdf,
                resolve_element_pose,
                lname,
                mat_counter,
            )

    if extra_root is not None:
        for root_link in roots:
            jname = _unique_name(f"__sdf_root_to_{root_link}", used_joints)
            j = ET.SubElement(robot, "joint", name=jname, type="fixed")
            ET.SubElement(j, "parent", link=extra_root)
            ET.SubElement(j, "child", link=root_link)
            _add_origin(j, link_tf[root_link])

    for jname, joint in joints.items():
        jtype = (joint.get("type") or "").strip().lower()
        parent_link, child_link = joint_endpoints[jname]
        origin_tf = _tf_mul(_tf_inv(urdf_frame[parent_link]), joint_tf[jname])

        if jtype == "fixed":
            j = ET.SubElement(robot, "joint", name=jname, type="fixed")
            ET.SubElement(j, "parent", link=parent_link)
            ET.SubElement(j, "child", link=child_link)
            _add_origin(j, origin_tf)
        elif jtype == "ball":
            j = ET.SubElement(robot, "joint", name=jname, type="spherical")
            ET.SubElement(j, "parent", link=parent_link)
            ET.SubElement(j, "child", link=child_link)
            _add_origin(j, origin_tf)
        elif jtype == "universal":
            mid = _unique_name(f"{jname}__universal_link", used_links)
            ET.SubElement(robot, "link", name=mid)
            axis1_el = joint.find("axis")
            axis2_el = joint.find("axis2")
            axis1 = _resolve_axis(axis1_el, joint_tf[jname], resolve_frame, jname)
            default2 = (0.0, 1.0, 0.0) if abs(axis1[2]) > 0.9 else (0.0, 0.0, 1.0)
            axis2 = _resolve_axis(
                axis2_el, joint_tf[jname], resolve_frame, jname, default=default2
            )
            name1 = _unique_name(f"{jname}_1", used_joints)
            name2 = _unique_name(f"{jname}_2", used_joints)
            _emit_axis_joint(robot, name1, "revolute", parent_link, mid, origin_tf, axis1, axis1_el)
            _emit_axis_joint(robot, name2, "revolute", mid, child_link, _IDENTITY, axis2, axis2_el)
        else:
            axis_el = joint.find("axis")
            axis = _resolve_axis(axis_el, joint_tf[jname], resolve_frame, jname)
            _emit_axis_joint(robot, jname, jtype, parent_link, child_link, origin_tf, axis, axis_el)

    return ET.tostring(robot, encoding="unicode")


def _convert_inertial(urdf_link, inertial, inv_urdf, resolve_element_pose, lname):
    out = ET.SubElement(urdf_link, "inertial")
    local_tf = _tf_mul(inv_urdf, resolve_element_pose(inertial.find("pose"), lname))
    _add_origin(out, local_tf)
    mass_text = (inertial.findtext("mass") or "").strip()
    mass = (
        _parse_floats(mass_text, 1, f"SDF <mass> on link {lname!r}")[0]
        if mass_text
        else 1.0
    )
    ET.SubElement(out, "mass", value=_fmt_num(mass))
    inertia = inertial.find("inertia")
    if inertia is not None:
        attrs = {}
        for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            txt = (inertia.findtext(key) or "").strip()
            val = _parse_floats(txt, 1, f"SDF <{key}> on link {lname!r}")[0] if txt else 0.0
            attrs[key] = _fmt_num(val)
    else:
        attrs = dict(ixx="1", ixy="0", ixz="0", iyy="1", iyz="0", izz="1")
    ET.SubElement(out, "inertia", **attrs)


def _convert_shape(urdf_link, kind, elem, inv_urdf, resolve_element_pose, lname, mat_counter):
    geom = elem.find("geometry")
    if geom is None or len(geom) == 0:
        return
    shape = geom[0]
    if shape.tag == "empty":
        return

    urdf_geom_tag = None
    urdf_geom_attrs = {}
    if shape.tag == "box":
        size = _parse_floats(shape.findtext("size"), 3, f"SDF <box><size> on link {lname!r}")
        urdf_geom_tag = "box"
        urdf_geom_attrs = {"size": _fmt_vec(size)}
    elif shape.tag == "cylinder":
        (radius,) = _parse_floats(
            shape.findtext("radius"), 1, f"SDF <cylinder><radius> on link {lname!r}"
        )
        (length,) = _parse_floats(
            shape.findtext("length"), 1, f"SDF <cylinder><length> on link {lname!r}"
        )
        urdf_geom_tag = "cylinder"
        urdf_geom_attrs = {"radius": _fmt_num(radius), "length": _fmt_num(length)}
    elif shape.tag == "capsule":
        (radius,) = _parse_floats(
            shape.findtext("radius"), 1, f"SDF <capsule><radius> on link {lname!r}"
        )
        (length,) = _parse_floats(
            shape.findtext("length"), 1, f"SDF <capsule><length> on link {lname!r}"
        )
        if radius <= 0:
            raise ValueError(f"SDF <capsule><radius> on link {lname!r} must be positive")
        if length <= 0:
            raise ValueError(f"SDF <capsule><length> on link {lname!r} must be positive")
        urdf_geom_tag = "capsule"
        urdf_geom_attrs = {"radius": _fmt_num(radius), "length": _fmt_num(length)}
    elif shape.tag == "sphere":
        (radius,) = _parse_floats(
            shape.findtext("radius"), 1, f"SDF <sphere><radius> on link {lname!r}"
        )
        urdf_geom_tag = "sphere"
        urdf_geom_attrs = {"radius": _fmt_num(radius)}
    elif shape.tag == "mesh":
        uri = (shape.findtext("uri") or "").strip()
        if not uri:
            raise ValueError(f"SDF <mesh> missing <uri> on link {lname!r}")
        urdf_geom_tag = "mesh"
        urdf_geom_attrs = {"filename": uri}
        scale_text = (shape.findtext("scale") or "").strip()
        if scale_text:
            scale = _parse_floats(
                scale_text, (1, 3), f"SDF <mesh><scale> on link {lname!r}"
            )
            if len(scale) == 1:
                scale = (scale[0], scale[0], scale[0])
            urdf_geom_attrs["scale"] = _fmt_vec(scale)
    else:
        if kind == "collision":
            return
        raise ValueError(f"Unsupported SDF geometry <{shape.tag}> on link {lname!r}")

    attrs = {}
    if elem.get("name"):
        attrs["name"] = elem.get("name")
    out = ET.SubElement(urdf_link, kind, **attrs)
    local_tf = _tf_mul(inv_urdf, resolve_element_pose(elem.find("pose"), lname))
    _add_origin(out, local_tf)
    out_geom = ET.SubElement(out, "geometry")
    ET.SubElement(out_geom, urdf_geom_tag, **urdf_geom_attrs)

    if kind == "visual":
        material = elem.find("material")
        if material is not None:
            rgba = _extract_material_rgba(material, lname)
            if rgba is not None:
                mat = ET.SubElement(out, "material", name=f"sdf_mat_{next(mat_counter)}")
                ET.SubElement(mat, "color", rgba=_fmt_vec(rgba))


def _extract_material_rgba(material, lname):
    for tag in ("diffuse", "ambient"):
        text = (material.findtext(tag) or "").strip()
        if text:
            vals = _parse_floats(text, (3, 4), f"SDF <material><{tag}> on link {lname!r}")
            return vals if len(vals) == 4 else vals + (1.0,)
    return None


def _resolve_axis(axis_el, joint_tf, resolve_frame, jname, default=(0.0, 0.0, 1.0)):
    if axis_el is None:
        return default
    xyz_el = axis_el.find("xyz")
    if xyz_el is None or not (xyz_el.text or "").strip():
        return default
    xyz = _parse_floats(xyz_el.text, 3, f"SDF <axis><xyz> on joint {jname!r}")
    expressed_in = (xyz_el.get("expressed_in") or "").strip()
    use_model = (axis_el.findtext("use_parent_model_frame") or "").strip().lower() in ("true", "1")
    if expressed_in:
        ref_tf = resolve_frame(expressed_in)
        r_j_ref = _mat_mul(_mat_t(joint_tf[0]), ref_tf[0])
        vec = _mat_vec(r_j_ref, xyz)
    elif use_model:
        vec = _mat_vec(_mat_t(joint_tf[0]), xyz)
    else:
        vec = xyz
    norm = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
    if norm < 1e-12:
        raise ValueError(f"Zero joint axis on SDF joint {jname!r}")
    return (vec[0] / norm, vec[1] / norm, vec[2] / norm)


def _emit_axis_joint(robot, name, jtype, parent_link, child_link, origin_tf, axis, axis_el):
    limit_el = axis_el.find("limit") if axis_el is not None else None
    limit_attrs = {}
    urdf_type = jtype
    if limit_el is not None:
        lower_txt = (limit_el.findtext("lower") or "").strip()
        upper_txt = (limit_el.findtext("upper") or "").strip()
        effort_txt = (limit_el.findtext("effort") or "").strip()
        vel_txt = (limit_el.findtext("velocity") or "").strip()
        lower = _parse_floats(lower_txt, 1, f"SDF <limit><lower> on {name!r}", allow_inf=True)[0] if lower_txt else None
        upper = _parse_floats(upper_txt, 1, f"SDF <limit><upper> on {name!r}", allow_inf=True)[0] if upper_txt else None
        effort = _parse_floats(effort_txt, 1, f"SDF <limit><effort> on {name!r}", allow_inf=True)[0] if effort_txt else None
        vel = _parse_floats(vel_txt, 1, f"SDF <limit><velocity> on {name!r}", allow_inf=True)[0] if vel_txt else None

        if urdf_type != "continuous":
            if lower is not None and upper is not None and math.isfinite(lower) and math.isfinite(upper):
                limit_attrs["lower"] = _fmt_num(lower)
                limit_attrs["upper"] = _fmt_num(upper)
            elif urdf_type == "revolute" and (
                (lower is not None and not math.isfinite(lower))
                or (upper is not None and not math.isfinite(upper))
            ):
                urdf_type = "continuous"
        if effort is not None and math.isfinite(effort) and effort >= 0:
            limit_attrs["effort"] = _fmt_num(effort)
        elif "lower" in limit_attrs:
            limit_attrs["effort"] = "0"
        if vel is not None and math.isfinite(vel) and vel >= 0:
            limit_attrs["velocity"] = _fmt_num(vel)
        elif "lower" in limit_attrs:
            limit_attrs["velocity"] = "0"

    j = ET.SubElement(robot, "joint", name=name, type=urdf_type)
    ET.SubElement(j, "parent", link=parent_link)
    ET.SubElement(j, "child", link=child_link)
    _add_origin(j, origin_tf)
    ET.SubElement(j, "axis", xyz=_fmt_vec(axis))
    if limit_attrs:
        ET.SubElement(j, "limit", **limit_attrs)


def expand_xacro(path, args, resolver):
    """Run xacro with $(find pkg) answered by the package resolver."""
    try:
        import xacro
        from xacro import substitution_args
    except ImportError as exc:
        raise ValueError("Install the urdf extra to expand xacro files") from exc
    mappings = {str(k): str(v) for k, v in (args or {}).items()}
    with _patched(substitution_args, "_eval_find", lambda pkg: str(resolver(pkg))):
        try:
            return xacro.process_file(str(path), mappings=mappings).toxml()
        except ValueError:
            raise
        except Exception as exc:  # xacro raises its own XacroException and others
            raise ValueError(f"xacro failed on {Path(path).name}: {exc}") from exc


@contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def resolve_uri(uri, base, resolver):
    """Return an absolute local path for a URDF/SDF mesh filename or URI."""
    parsed = urlparse(uri)
    if parsed.scheme == "package":
        pkg = unquote(parsed.netloc)
        if not pkg:
            raise ValueError(f"Invalid package URI {uri!r}")
        relative = unquote(parsed.path).lstrip("/")
        found = resolver(pkg) / relative
    elif parsed.scheme == "model":
        model_name = unquote(parsed.netloc)
        if not model_name:
            raise ValueError(f"Invalid model URI {uri!r}")
        relative = unquote(parsed.path).lstrip("/")
        lookup = getattr(resolver, "resolve_model", resolver)
        found = lookup(model_name) / relative
    elif parsed.scheme == "file":
        found = Path(unquote(parsed.path))
    elif parsed.scheme and len(parsed.scheme) > 1:
        raise ValueError(f"Unsupported mesh URI {uri}. Download remote meshes first")
    else:
        found = Path(uri) if Path(uri).is_absolute() else base / uri
    found = found.resolve()
    if not found.is_file():
        raise ValueError(f"Mesh not found: {uri} (looked for {found})")
    return found


def prepare_urdf(robot, path, resolver, scratch):
    """Rewrite a parsed URDF in place so MuJoCo can compile it from a string."""
    options = robot.find("mujoco")
    if options is None:
        options = ET.SubElement(robot, "mujoco")
    compiler = options.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(options, "compiler")
    base = path.parent / compiler.get("meshdir", ".")
    # The URDF importer otherwise drops visual geometry and fuses fixed links.
    compiler.attrib.update(discardvisual="false", fusestatic="false", strippath="false")
    compiler.attrib.pop("meshdir", None)
    # Only kinematics are used. Accept visual-only links without <inertial> and
    # CAD-exported inertias that violate the triangle inequality.
    compiler.attrib.setdefault("boundmass", "1e-6")
    compiler.attrib.setdefault("boundinertia", "1e-9")
    compiler.attrib.setdefault("balanceinertia", "true")
    converted = {}
    counter = iter(range(1 << 30))
    for link in robot.findall("link"):
        for kind in ("visual", "collision"):
            for element in list(link.findall(kind)):
                mesh = element.find("geometry/mesh")
                if mesh is None:
                    continue
                source = resolve_uri(mesh.get("filename", ""), base, resolver)
                if source.suffix.lower() in NATIVE_MESHES:
                    mesh.set("filename", str(source))
                    continue
                if source not in converted:
                    converted[source] = convert_mesh(source, scratch, next(counter))
                parts = converted[source]
                if kind == "collision" or len(parts) == 1:
                    merged = parts if len(parts) == 1 else [_merged(source, parts, scratch)]
                    mesh.set("filename", str(merged[0][0]))
                    if kind == "visual" and merged[0][1] and element.find("material") is None:
                        _set_color(element, merged[0][1], next(counter))
                    continue
                # One visual per Collada material, so each keeps its color.
                index = list(link).index(element)
                link.remove(element)
                for offset, (obj, color) in enumerate(parts):
                    copy = ET.fromstring(ET.tostring(element))
                    copy.find("geometry/mesh").set("filename", str(obj))
                    if color:
                        for old in copy.findall("material"):
                            copy.remove(old)
                        _set_color(copy, color, next(counter))
                    link.insert(index + offset, copy)


def _set_color(visual, rgba, uid):
    material = ET.SubElement(visual, "material", name=f"policydiff_mesh_color_{uid}")
    ET.SubElement(material, "color", rgba=" ".join(f"{c:.4g}" for c in rgba))


def convert_mesh(source, scratch, uid):
    """Convert a mesh to OBJ parts in meters and Z up. Returns [(path, rgba or None)]."""
    try:
        import numpy as np
        import trimesh
    except ImportError as exc:
        raise ValueError(
            f"Install the urdf extra to convert {source.suffix} meshes such as {source.name}"
        ) from exc
    try:
        loaded = trimesh.load(str(source), process=False)
    except Exception as exc:
        raise ValueError(f"Cannot read mesh {source}: {exc}") from exc
    meshes = loaded.dump() if isinstance(loaded, trimesh.Scene) else [loaded]
    meshes = [m for m in meshes if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    if not meshes:
        raise ValueError(f"No triangles in mesh {source}")
    transform = np.eye(4)
    if source.suffix.lower() == ".dae":
        transform = _collada_frame(source)
    groups = {}
    for m in meshes:
        groups.setdefault(_color(m), []).append(m)
    parts = []
    for i, (color, group) in enumerate(groups.items()):
        mesh = trimesh.util.concatenate(group) if len(group) > 1 else group[0].copy()
        mesh.apply_transform(transform)
        target = scratch / f"mesh{uid}_{i}.obj"
        target.write_text(_obj(mesh.vertices, mesh.faces))
        parts.append((target, color))
    return parts


def _merged(source, parts, scratch):
    vertices, faces = [], []
    count = 0
    for obj, _ in parts:
        v, f = _read_obj(obj)
        vertices += v
        faces += [[i + count for i in face] for face in f]
        count += len(v)
    target = scratch / f"{parts[0][0].stem}_merged.obj"
    target.write_text(_obj(vertices, faces))
    return target, None


def _obj(vertices, faces):
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    return "\n".join(lines) + "\n"


def _read_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        kind, *rest = line.split()
        if kind == "v":
            vertices.append([float(x) for x in rest])
        elif kind == "f":
            faces.append([int(x) - 1 for x in rest])
    return vertices, faces


def _color(mesh):
    visual = getattr(mesh, "visual", None)
    color = None
    try:
        material = getattr(visual, "material", None)
        if material is not None and getattr(material, "main_color", None) is not None:
            color = material.main_color
        elif getattr(visual, "kind", None) == "face":
            color = visual.face_colors.mean(axis=0)
        elif getattr(visual, "kind", None) == "vertex":
            color = visual.vertex_colors.mean(axis=0)
    except (AttributeError, ValueError):
        color = None
    if color is None:
        return None
    rgba = tuple(round(float(c) / 255, 4) for c in color[:4])
    return rgba if len(rgba) == 4 else rgba + (1.0,)


def _collada_frame(source):
    """Scale to meters and rotate the declared up axis onto +Z, as RViz does."""
    import numpy as np

    asset = None
    for element in ET.parse(source).getroot():
        if element.tag.rsplit("}", 1)[-1] == "asset":
            asset = element
            break
    meter, up = 1.0, "Y_UP"
    if asset is not None:
        for child in asset:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "unit" and child.get("meter"):
                meter = float(child.get("meter"))
            elif tag == "up_axis" and child.text:
                up = child.text.strip().upper()
    rotation = {
        "Z_UP": np.eye(3),
        "Y_UP": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
        "X_UP": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]),
    }.get(up)
    if rotation is None:
        raise ValueError(f"Unknown Collada up axis {up} in {source}")
    transform = np.eye(4)
    transform[:3, :3] = rotation * meter
    return transform
