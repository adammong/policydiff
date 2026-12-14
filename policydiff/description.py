"""Load robot descriptions (MJCF, URDF, xacro) into a MuJoCo model.

URDF and xacro files are preprocessed before MuJoCo compiles them:

- xacro is expanded with optional ``name:=value`` arguments.
- ``package://`` and ``file://`` mesh URIs become absolute paths.
- Meshes MuJoCo cannot read (Collada ``.dae`` and others) are converted to
  temporary OBJ files with trimesh, applying the Collada unit scale and up axis.
  Collada visuals with several materials split into one visual per color.
"""

from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlparse
import os
import tempfile
import xml.etree.ElementTree as ET

NATIVE_MESHES = {".stl", ".obj", ".msh"}


def is_xacro(path):
    return Path(path).name.lower().endswith(".xacro")


def load_model(path, *, packages=None, xacro_args=None):
    """Compile a local MJCF, URDF or xacro file into an MjModel.

    ``packages`` maps ROS package names to directories and takes precedence
    over ROS_PACKAGE_PATH, AMENT_PREFIX_PATH and package.xml files found
    above the description. ``xacro_args`` maps xacro argument names to values.
    """
    import mujoco as mj

    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Missing robot description {path}")
    urdf = path.suffix.lower() == ".urdf" or is_xacro(path)
    if not urdf:
        if packages or xacro_args:
            raise ValueError("Package and xacro options apply to URDF and xacro only")
        return mj.MjModel.from_xml_path(str(path))
    resolver = PackageResolver(path, packages)
    if is_xacro(path):
        robot = ET.fromstring(expand_xacro(path, xacro_args, resolver))
    else:
        if xacro_args:
            raise ValueError("xacro arguments require a .xacro file")
        robot = ET.parse(path).getroot()
    if robot.tag != "robot":
        raise ValueError(f"Expected a URDF <robot> in {path}")
    with tempfile.TemporaryDirectory(prefix="policydiff-mesh-") as scratch:
        prepare_urdf(robot, path, resolver, Path(scratch))
        try:
            return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        except ValueError as exc:
            raise ValueError(f"MuJoCo cannot compile {path.name}: {exc}") from exc


class PackageResolver:
    """Find ROS package directories without a ROS installation."""

    def __init__(self, description, packages=None):
        self.description = Path(description).resolve()
        self.explicit = {k: Path(v).expanduser().resolve() for k, v in (packages or {}).items()}
        self.cache = {}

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


def _package_name(directory):
    manifest = Path(directory) / "package.xml"
    if not manifest.is_file():
        return None
    try:
        return (ET.parse(manifest).getroot().findtext("name") or "").strip() or None
    except ET.ParseError:
        return None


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
    """Return an absolute local path for a URDF mesh filename."""
    parsed = urlparse(uri)
    if parsed.scheme == "package":
        relative = unquote(parsed.path).lstrip("/")
        found = resolver(parsed.netloc) / relative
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
