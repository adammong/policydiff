"""Load OpenUSD / Isaac Sim robot descriptions (`.usd`, `.usda`, `.usdc`).

Primary path uses lazy-imported ``pxr`` (installed via ``pip install 'policydiff[usd]'``)
for full OpenUSD composition, binary Crate ``.usdc`` files, and ``UsdPhysics`` schemas.
When ``usd-core`` is not installed, a stdlib ASCII ``.usda`` fallback parser reads
standard ``UsdPhysics`` articulations, rigid bodies, joints, transforms, primitive
shapes, triangulated ``Mesh`` visuals, and ``primvars:displayColor``.

Both paths produce the same lightweight stage representation and emit a URDF XML
string compatible with :func:`policydiff.description.load_model` and
:func:`policydiff.description.prepare_urdf`.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import math
import os
import tempfile
import xml.etree.ElementTree as ET

USD_EXTENSIONS = {".usd", ".usda", ".usdc"}
_USDC_MAGIC = b"PXR-USDC"
_UNBOUNDED_LIMIT = 1e30

_JOINT_TYPE_MAP = {
    "PhysicsRevoluteJoint": "revolute",
    "PhysicsPrismaticJoint": "prismatic",
    "PhysicsFixedJoint": "fixed",
    "PhysicsSphericalJoint": "spherical",
}
_GEOM_TYPES = {"Mesh", "Cube", "Sphere", "Cylinder", "Capsule"}
_INSTALL_MSG = (
    "Reading binary USD files requires usd-core. "
    "Install it with: pip install 'policydiff[usd]'"
)


def is_usd(path):
    """Return True if ``path`` has a USD extension (``.usd``, ``.usda``, ``.usdc``)."""
    return Path(path).suffix.lower() in USD_EXTENSIONS


# ---------------------------------------------------------------------------
# Minimal 3D math helpers (column-vector 4x4 matrices: p' = M @ p)
# ---------------------------------------------------------------------------


def _mat3_identity():
    return (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def _mat3_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _mat3_t(a):
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))


def _mat3_vec(a, v):
    return (
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )


def _mat3_det(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _mat3_to_rpy(R):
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


def _quat_wxyz_to_mat3(w, x, y, z):
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid USD quaternion with zero norm")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def _rot_axis_mat3(axis, rad):
    c, s = math.cos(rad), math.sin(rad)
    if axis == "X":
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    if axis == "Y":
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    if axis == "Z":
        return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    raise ValueError(f"Unsupported rotation axis {axis!r}")


def _euler_deg_to_mat3(angles_deg, order):
    # USD row-vector order A,B,C transposes to column-vector C @ B @ A.
    m = _mat3_identity()
    for ch, deg in zip(reversed(order), reversed(angles_deg)):
        m = _mat3_mul(m, _rot_axis_mat3(ch, math.radians(deg)))
    return m


def _axis_token_vec(axis):
    token = (axis or "X").upper()
    if token == "X":
        return (1.0, 0.0, 0.0)
    if token == "Y":
        return (0.0, 1.0, 0.0)
    if token == "Z":
        return (0.0, 0.0, 1.0)
    raise ValueError(f"Unsupported USD axis token {axis!r}")


def _geom_axis_to_z_mat3(axis):
    """Rotation placing a URDF Z-aligned primitive along USD geom ``axis``."""
    token = (axis or "Z").upper()
    if token == "Z":
        return _mat3_identity()
    if token == "X":
        return _rot_axis_mat3("Y", math.pi / 2.0)
    if token == "Y":
        return _rot_axis_mat3("X", -math.pi / 2.0)
    raise ValueError(f"Unsupported USD geometry axis {axis!r}")


def _mat4_identity():
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def _mat4_from_rot_trans(R, t):
    return (
        (R[0][0], R[0][1], R[0][2], float(t[0])),
        (R[1][0], R[1][1], R[1][2], float(t[1])),
        (R[2][0], R[2][1], R[2][2], float(t[2])),
        (0.0, 0.0, 0.0, 1.0),
    )


def _mat4_translate(x, y, z):
    return _mat4_from_rot_trans(_mat3_identity(), (x, y, z))


def _mat4_scale(sx, sy, sz):
    return (
        (float(sx), 0.0, 0.0, 0.0),
        (0.0, float(sy), 0.0, 0.0),
        (0.0, 0.0, float(sz), 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def _mat4_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4))
        for i in range(4)
    )


def _mat4_inv(m):
    """Inverse of an affine 4x4 matrix."""
    a00, a01, a02 = m[0][0], m[0][1], m[0][2]
    a10, a11, a12 = m[1][0], m[1][1], m[1][2]
    a20, a21, a22 = m[2][0], m[2][1], m[2][2]
    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    if abs(det) < 1e-18:
        raise ValueError("Singular USD transform matrix cannot be inverted")
    inv_det = 1.0 / det
    r_inv = (
        (
            (a11 * a22 - a12 * a21) * inv_det,
            (a02 * a21 - a01 * a22) * inv_det,
            (a01 * a12 - a02 * a11) * inv_det,
        ),
        (
            (a12 * a20 - a10 * a22) * inv_det,
            (a00 * a22 - a02 * a20) * inv_det,
            (a02 * a10 - a00 * a12) * inv_det,
        ),
        (
            (a10 * a21 - a11 * a20) * inv_det,
            (a01 * a20 - a00 * a21) * inv_det,
            (a00 * a11 - a01 * a10) * inv_det,
        ),
    )
    t = (m[0][3], m[1][3], m[2][3])
    nt = _mat3_vec(r_inv, t)
    return _mat4_from_rot_trans(r_inv, (-nt[0], -nt[1], -nt[2]))


def _mat4_transform_point(m, p):
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def _mat4_extract_rigid_and_scale(m):
    """Split affine 4x4 matrix into orthonormal ``(R, t)`` and positive column scales."""
    cols = [(m[0][j], m[1][j], m[2][j]) for j in range(3)]
    scales = []
    norm_cols = []
    for c in cols:
        length = math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
        if length < 1e-12:
            scales.append(1.0)
            norm_cols.append((0.0, 0.0, 0.0))
        else:
            scales.append(length)
            norm_cols.append((c[0] / length, c[1] / length, c[2] / length))
    R = (
        (norm_cols[0][0], norm_cols[1][0], norm_cols[2][0]),
        (norm_cols[0][1], norm_cols[1][1], norm_cols[2][1]),
        (norm_cols[0][2], norm_cols[1][2], norm_cols[2][2]),
    )
    if _mat3_det(R) < 0:
        # Keep right-handed rotation by flipping X scale and column.
        scales[0] = -scales[0]
        R = (
            (-R[0][0], R[0][1], R[0][2]),
            (-R[1][0], R[1][1], R[1][2]),
            (-R[2][0], R[2][1], R[2][2]),
        )
    # Re-orthogonalize via Gram-Schmidt in case of slight shear/float drift.
    c0 = [R[0][0], R[1][0], R[2][0]]
    c1 = [R[0][1], R[1][1], R[2][1]]
    dot01 = sum(a * b for a, b in zip(c0, c1))
    c1 = [b - dot01 * a for a, b in zip(c0, c1)]
    n1 = math.sqrt(sum(v * v for v in c1))
    if n1 > 1e-12:
        c1 = [v / n1 for v in c1]
        c2 = [
            c0[1] * c1[2] - c0[2] * c1[1],
            c0[2] * c1[0] - c0[0] * c1[2],
            c0[0] * c1[1] - c0[1] * c1[0],
        ]
        R = (
            (c0[0], c1[0], c2[0]),
            (c0[1], c1[1], c2[1]),
            (c0[2], c1[2], c2[2]),
        )
    return (R, (m[0][3], m[1][3], m[2][3])), tuple(scales)


def _fmt_num(v):
    return f"{0.0 if abs(v) < 1e-12 else v:.10g}"


def _fmt_vec(vals):
    return " ".join(_fmt_num(v) for v in vals)


def _add_origin(parent, tf):
    R, t = tf
    ET.SubElement(parent, "origin", xyz=_fmt_vec(t), rpy=_fmt_vec(_mat3_to_rpy(R)))


def _unique_name(base, used):
    name = base
    suffix = 1
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def _sanitize_name(raw, fallback="part"):
    out = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(raw))
    out = out.strip("_")
    return out or fallback


# ---------------------------------------------------------------------------
# Shared intermediate representation
# ---------------------------------------------------------------------------


@dataclass
class _SdfPath:
    path: str


@dataclass
class _PrimData:
    path: str
    name: str
    type_name: str = ""
    api_schemas: set = field(default_factory=set)
    props: dict = field(default_factory=dict)
    parent_path: str | None = None
    children: list = field(default_factory=list)
    world_matrix: tuple = field(default_factory=_mat4_identity)
    material_color: tuple | None = None


@dataclass
class _StageData:
    name: str = "robot"
    up_axis: str = "Z"
    up_axis_authored: bool = False
    meters_per_unit: float = 1.0
    meters_per_unit_authored: bool = False
    default_prim: str | None = None
    prims: dict = field(default_factory=dict)
    order: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# pxr (usd-core) reader
# ---------------------------------------------------------------------------


def _convert_pxr_value(val):
    if val is None:
        return None
    if isinstance(val, (bool, int, float, str)):
        return val
    # Gf.Quatf / Gf.Quatd / Gf.Quath expose GetReal() and GetImaginary()
    if hasattr(val, "GetReal") and hasattr(val, "GetImaginary"):
        im = val.GetImaginary()
        return (float(val.GetReal()), float(im[0]), float(im[1]), float(im[2]))
    # Gf.Matrix4d / Matrix4f
    if hasattr(val, "ExtractTranslation") and hasattr(val, "GetRow"):
        return tuple(tuple(float(val[r][c]) for c in range(4)) for r in range(4))
    # Sequences / Vt arrays / Gf.Vec*
    if hasattr(val, "__len__") and hasattr(val, "__iter__"):
        items = list(val)
        if not items:
            return []
        first = items[0]
        if hasattr(first, "__len__") and not isinstance(first, (str, bytes)):
            return [tuple(float(x) for x in item) for item in items]
        if isinstance(first, bool):
            return [bool(x) for x in items]
        if isinstance(first, int):
            return [int(x) for x in items]
        if isinstance(first, float):
            return [float(x) for x in items]
        return [_convert_pxr_value(x) for x in items]
    return val


def _extract_pxr_material_color(prim, UsdShade):
    try:
        binding = UsdShade.MaterialBindingAPI(prim)
        material, _ = binding.ComputeBoundMaterial()
        if not material:
            return None
        surface = material.GetSurfaceOutput()
        if not surface:
            return None
        source = surface.GetConnectedSource()
        if not source:
            return None
        shader = UsdShade.Shader(source[0].GetPrim())
        if not shader:
            return None
        diffuse = shader.GetInput("diffuseColor")
        if diffuse and diffuse.HasAuthoredValue():
            rgb = diffuse.Get()
            if rgb is not None:
                opacity_in = shader.GetInput("opacity")
                alpha = 1.0
                if opacity_in and opacity_in.HasAuthoredValue():
                    op = opacity_in.Get()
                    if op is not None:
                        alpha = float(op)
                return (float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha)
    except Exception:
        return None
    return None


def _load_stage_pxr(path):
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"USD stage could not be opened: {path}")

    up_authored = stage.HasAuthoredMetadata("upAxis")
    up_axis = str(UsdGeom.GetStageUpAxis(stage)).upper() if up_authored else "Z"
    mpu_authored = stage.HasAuthoredMetadata("metersPerUnit")
    meters_per_unit = (
        float(UsdGeom.GetStageMetersPerUnit(stage)) if mpu_authored else 1.0
    )
    default_prim = stage.GetDefaultPrim()
    stage_name = (
        default_prim.GetName()
        if default_prim and default_prim.IsValid()
        else Path(path).stem
    )
    data = _StageData(
        name=_sanitize_name(stage_name, "robot"),
        up_axis=up_axis,
        up_axis_authored=up_authored,
        meters_per_unit=meters_per_unit,
        meters_per_unit_authored=mpu_authored,
        default_prim=str(default_prim.GetPath()) if default_prim and default_prim.IsValid() else None,
    )

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    time_code = Usd.TimeCode.Default()
    interesting_attrs = {
        "purpose",
        "visibility",
        "size",
        "radius",
        "height",
        "axis",
        "points",
        "faceVertexCounts",
        "faceVertexIndices",
        "primvars:displayColor",
        "primvars:displayOpacity",
        "physics:axis",
        "physics:lowerLimit",
        "physics:upperLimit",
        "physics:localPos0",
        "physics:localPos1",
        "physics:localRot0",
        "physics:localRot1",
        "physics:jointEnabled",
        "physics:mass",
        "physics:centerOfMass",
        "physics:diagonalInertia",
    }
    interesting_rels = {"physics:body0", "physics:body1"}

    for prim in stage.Traverse():
        if not prim.IsValid():
            continue
        p_path = str(prim.GetPath())
        parent = prim.GetParent()
        parent_path = str(parent.GetPath()) if parent and parent.IsValid() and str(parent.GetPath()) != "/" else None
        applied = set(prim.GetAppliedSchemas())
        props = {}
        for attr_name in interesting_attrs:
            attr = prim.GetAttribute(attr_name)
            if attr and attr.HasAuthoredValueOpinion():
                props[attr_name] = _convert_pxr_value(attr.Get(time_code))
        for rel_name in interesting_rels:
            rel = prim.GetRelationship(rel_name)
            if rel and rel.HasAuthoredTargets():
                targets = rel.GetTargets()
                if targets:
                    props[rel_name] = _SdfPath(str(targets[0]))
        gf_mat = xform_cache.GetLocalToWorldTransform(prim)
        # Transpose USD row-vector matrix into column-vector 4x4.
        world_mat = tuple(
            tuple(float(gf_mat[r][c]) for r in range(4)) for c in range(4)
        )
        tname = prim.GetTypeName()
        mat_color = _extract_pxr_material_color(prim, UsdShade) if tname in _GEOM_TYPES else None
        pdata = _PrimData(
            path=p_path,
            name=prim.GetName(),
            type_name=tname,
            api_schemas=applied,
            props=props,
            parent_path=parent_path,
            world_matrix=world_mat,
            material_color=mat_color,
        )
        data.prims[p_path] = pdata
        data.order.append(p_path)
        if parent_path and parent_path in data.prims:
            data.prims[parent_path].children.append(p_path)

    return data


# ---------------------------------------------------------------------------
# Stdlib ASCII .usda fallback parser
# ---------------------------------------------------------------------------


def _tokenize_usda(text):
    tokens = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "#":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated block comment in USDA file")
            i = end + 2
            continue
        if ch in "{}()[],=;":
            tokens.append(("PUNCT", ch))
            i += 1
            continue
        if ch == '"':
            if text[i : i + 3] == '"""':
                end = text.find('"""', i + 3)
                if end == -1:
                    raise ValueError("Unterminated triple-quoted string in USDA file")
                tokens.append(("STR", text[i + 3 : end]))
                i = end + 3
            else:
                j = i + 1
                buf = []
                while j < n and text[j] != '"':
                    if text[j] == "\\" and j + 1 < n:
                        esc = text[j + 1]
                        buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(esc, esc))
                        j += 2
                    else:
                        buf.append(text[j])
                        j += 1
                if j >= n:
                    raise ValueError("Unterminated string literal in USDA file")
                tokens.append(("STR", "".join(buf)))
                i = j + 1
            continue
        if ch == "@":
            end = text.find("@", i + 1)
            if end == -1:
                raise ValueError("Unterminated asset path in USDA file")
            tokens.append(("ASSET", text[i + 1 : end]))
            i = end + 1
            continue
        if ch == "<":
            end = text.find(">", i + 1)
            if end == -1:
                raise ValueError("Unterminated Sdf path in USDA file")
            tokens.append(("PATH", text[i + 1 : end].strip()))
            i = end + 1
            continue
        j = i
        while j < n and not text[j].isspace() and text[j] not in '{}()[],=;"@<>#':
            if text[j] == "/" and j + 1 < n and text[j + 1] == "*":
                break
            j += 1
        word = text[i:j]
        if word:
            tokens.append(("WORD", word))
        i = j
    return tokens


def _to_scalar_or_word(word):
    low = word.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "inf":
        return float("inf")
    if low == "-inf":
        return float("-inf")
    if low == "+inf":
        return float("inf")
    if low == "nan":
        return float("nan")
    try:
        return int(word)
    except ValueError:
        pass
    try:
        return float(word)
    except ValueError:
        return word


class _UsdaParser:
    _QUALIFIERS = {"uniform", "custom", "prepend", "append", "add", "delete", "varying"}

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset=0):
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def next(self):
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of USDA file")
        self.pos += 1
        return tok

    def match_punct(self, ch):
        tok = self.peek()
        if tok == ("PUNCT", ch):
            self.pos += 1
            return True
        return False

    def expect_punct(self, ch):
        tok = self.next()
        if tok != ("PUNCT", ch):
            raise ValueError(f"Expected {ch!r} in USDA file, got {tok!r}")

    def parse_value(self):
        tok = self.next()
        kind, val = tok
        if kind == "STR" or kind == "ASSET":
            return val
        if kind == "PATH":
            return _SdfPath(val)
        if kind == "PUNCT" and val == "[":
            items = []
            while True:
                if self.match_punct("]"):
                    return items
                items.append(self.parse_value())
                if self.match_punct(","):
                    continue
                if self.match_punct("]"):
                    return items
                raise ValueError(f"Expected ',' or ']' in USDA array, got {self.peek()!r}")
        if kind == "PUNCT" and val == "(":
            items = []
            while True:
                if self.match_punct(")"):
                    return tuple(items)
                items.append(self.parse_value())
                if self.match_punct(","):
                    continue
                if self.match_punct(")"):
                    return tuple(items)
                raise ValueError(f"Expected ',' or ')' in USDA tuple, got {self.peek()!r}")
        if kind == "PUNCT" and val == "{":
            # Skip dictionary metadata blocks (e.g. customData = { ... }).
            depth = 1
            while depth and self.peek() is not None:
                t = self.next()
                if t == ("PUNCT", "{"):
                    depth += 1
                elif t == ("PUNCT", "}"):
                    depth -= 1
            return {}
        if kind == "WORD":
            return _to_scalar_or_word(val)
        raise ValueError(f"Unexpected token in USDA value: {tok!r}")

    def parse_metadata(self):
        meta = {}
        self.expect_punct("(")
        while not self.match_punct(")"):
            tok = self.peek()
            if tok is None:
                raise ValueError("Unterminated metadata block in USDA file")
            if tok == ("PUNCT", ";") or tok == ("PUNCT", ","):
                self.pos += 1
                continue
            if tok[0] == "STR":
                # Doc string
                self.pos += 1
                continue
            # Optional qualifiers like `prepend apiSchemas = [...]`
            words = []
            while self.peek() and self.peek()[0] == "WORD":
                words.append(self.next()[1])
            if not words:
                self.pos += 1
                continue
            key = words[-1]
            if self.match_punct("="):
                val = self.parse_value()
                meta[key] = val
        return meta

    def parse_stage(self, fallback_name):
        stage_meta = {}
        if self.peek() == ("PUNCT", "("):
            stage_meta = self.parse_metadata()
        up_authored = "upAxis" in stage_meta
        up_axis = str(stage_meta.get("upAxis", "Z")).upper()
        mpu_authored = "metersPerUnit" in stage_meta
        meters_per_unit = float(stage_meta.get("metersPerUnit", 1.0)) if mpu_authored else 1.0
        default_prim = stage_meta.get("defaultPrim")
        stage = _StageData(
            name=_sanitize_name(default_prim or fallback_name, "robot"),
            up_axis=up_axis,
            up_axis_authored=up_authored,
            meters_per_unit=meters_per_unit,
            meters_per_unit_authored=mpu_authored,
            default_prim=f"/{default_prim}" if default_prim else None,
        )
        while self.peek() is not None:
            if self.match_punct(";"):
                continue
            tok = self.peek()
            if tok[0] == "WORD" and tok[1] in ("def", "over", "class"):
                self._parse_prim(stage, None)
            else:
                self._skip_statement()
        return stage

    def _skip_statement(self):
        # Skip unrecognized top-level metadata/variant assignments safely.
        tok = self.next()
        if tok == ("PUNCT", "{"):
            depth = 1
            while depth and self.peek() is not None:
                t = self.next()
                if t == ("PUNCT", "{"):
                    depth += 1
                elif t == ("PUNCT", "}"):
                    depth -= 1

    def _parse_prim(self, stage, parent_path):
        spec = self.next()[1]  # def / over / class
        type_name = ""
        tok = self.peek()
        if tok and tok[0] == "WORD":
            type_name = self.next()[1]
        name_tok = self.next()
        if name_tok[0] != "STR":
            raise ValueError(f"Expected prim name string after {spec!r} in USDA file, got {name_tok!r}")
        name = name_tok[1]
        meta = {}
        if self.peek() == ("PUNCT", "("):
            meta = self.parse_metadata()
        prim_path = f"/{name}" if parent_path is None else f"{parent_path}/{name}"
        if prim_path in stage.prims:
            prim = stage.prims[prim_path]
            if type_name and not prim.type_name:
                prim.type_name = type_name
        else:
            prim = _PrimData(
                path=prim_path,
                name=name,
                type_name=type_name,
                parent_path=parent_path,
            )
            stage.prims[prim_path] = prim
            stage.order.append(prim_path)
            if parent_path and parent_path in stage.prims:
                stage.prims[parent_path].children.append(prim_path)

        schemas = meta.get("apiSchemas")
        if isinstance(schemas, (list, tuple)):
            prim.api_schemas.update(str(s) for s in schemas)
        elif isinstance(schemas, str):
            prim.api_schemas.add(schemas)

        if self.match_punct("{"):
            while not self.match_punct("}"):
                if self.peek() is None:
                    raise ValueError(f"Unterminated prim block for {prim_path}")
                if self.match_punct(";"):
                    continue
                cur = self.peek()
                if cur[0] == "WORD" and cur[1] in ("def", "over", "class"):
                    self._parse_prim(stage, prim_path)
                    continue
                self._parse_property(prim)

    def _parse_property(self, prim):
        header = []
        while self.peek() and self.peek()[0] == "WORD":
            header.append(self.next()[1])
        # Handle array type suffix like `point3f[]` or `token[]`
        if self.match_punct("["):
            self.expect_punct("]")
            if header:
                header[-1] = header[-1] + "[]"
            if self.peek() and self.peek()[0] == "WORD":
                header.append(self.next()[1])
        if not header:
            self.next()
            return
        prop_name = header[-1]
        is_rel = "rel" in header[:-1]
        if self.match_punct("="):
            val = self.parse_value()
            if is_rel:
                if isinstance(val, list):
                    prim.props[prop_name] = val[0] if val else None
                else:
                    prim.props[prop_name] = val
            else:
                prim.props[prop_name] = val
        # Optional trailing property metadata block `(...)`
        if self.peek() == ("PUNCT", "("):
            self.parse_metadata()


def _xform_op_matrix(op_name, val):
    invert = False
    if op_name.startswith("!invert!"):
        invert = True
        op_name = op_name[len("!invert!") :]
    if op_name == "xformOp:translate" or op_name.startswith("xformOp:translate:"):
        m = _mat4_translate(float(val[0]), float(val[1]), float(val[2]))
    elif op_name == "xformOp:scale" or op_name.startswith("xformOp:scale:"):
        m = _mat4_scale(float(val[0]), float(val[1]), float(val[2]))
    elif op_name == "xformOp:orient" or op_name.startswith("xformOp:orient:"):
        R = _quat_wxyz_to_mat3(float(val[0]), float(val[1]), float(val[2]), float(val[3]))
        m = _mat4_from_rot_trans(R, (0.0, 0.0, 0.0))
    elif op_name == "xformOp:rotateX" or op_name.startswith("xformOp:rotateX:"):
        m = _mat4_from_rot_trans(_rot_axis_mat3("X", math.radians(float(val))), (0.0, 0.0, 0.0))
    elif op_name == "xformOp:rotateY" or op_name.startswith("xformOp:rotateY:"):
        m = _mat4_from_rot_trans(_rot_axis_mat3("Y", math.radians(float(val))), (0.0, 0.0, 0.0))
    elif op_name == "xformOp:rotateZ" or op_name.startswith("xformOp:rotateZ:"):
        m = _mat4_from_rot_trans(_rot_axis_mat3("Z", math.radians(float(val))), (0.0, 0.0, 0.0))
    elif op_name.startswith("xformOp:rotate"):
        # e.g. xformOp:rotateXYZ or xformOp:rotateXYZ:suffix
        parts = op_name.split(":")
        order = parts[1][len("rotate") :].upper()
        if len(order) != 3 or set(order) != {"X", "Y", "Z"}:
            raise ValueError(f"Unsupported USD rotation op {op_name!r}")
        R = _euler_deg_to_mat3((float(val[0]), float(val[1]), float(val[2])), order)
        m = _mat4_from_rot_trans(R, (0.0, 0.0, 0.0))
    elif op_name == "xformOp:transform" or op_name.startswith("xformOp:transform:"):
        # USD matrix4d is row-vector; transpose to column-vector 4x4.
        m = tuple(tuple(float(val[r][c]) for r in range(4)) for c in range(4))
    else:
        raise ValueError(f"Unsupported USD xformOp {op_name!r}")
    return _mat4_inv(m) if invert else m


def _compute_world_matrices(stage):
    for p_path in stage.order:
        prim = stage.prims[p_path]
        order = prim.props.get("xformOpOrder") or []
        reset = False
        local = _mat4_identity()
        for op in order:
            if op == "!resetXformStack!":
                reset = True
                continue
            key = op[len("!invert!") :] if op.startswith("!invert!") else op
            if key not in prim.props:
                continue
            local = _mat4_mul(local, _xform_op_matrix(op, prim.props[key]))
        if reset or not prim.parent_path or prim.parent_path not in stage.prims:
            prim.world_matrix = local
        else:
            prim.world_matrix = _mat4_mul(stage.prims[prim.parent_path].world_matrix, local)


def _load_stage_usda_fallback(path):
    path = Path(path)
    raw = path.read_bytes()
    if raw.startswith(_USDC_MAGIC):
        raise ImportError(_INSTALL_MSG)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ImportError(_INSTALL_MSG) from exc
    if not text.lstrip().startswith("#usda"):
        if path.suffix.lower() in (".usd", ".usdc"):
            raise ImportError(_INSTALL_MSG)
        raise ValueError(f"Expected an ASCII '#usda' header in {path}")
    tokens = _tokenize_usda(text)
    stage = _UsdaParser(tokens).parse_stage(path.stem)
    _compute_world_matrices(stage)
    return stage


# ---------------------------------------------------------------------------
# Stage -> URDF conversion
# ---------------------------------------------------------------------------


def _has_api(prim, api_name):
    return api_name in prim.api_schemas


def _is_hidden(stage, prim):
    cur = prim
    while cur is not None:
        vis = str(cur.props.get("visibility", "")).lower()
        if vis == "invisible":
            return True
        purpose = str(cur.props.get("purpose", "")).lower()
        if purpose == "guide":
            return True
        cur = stage.prims.get(cur.parent_path) if cur.parent_path else None
    return False


def _is_collision_prim(stage, prim):
    if str(prim.props.get("purpose", "")).lower() == "render":
        return False
    cur = prim
    while cur is not None:
        if _has_api(cur, "PhysicsCollisionAPI"):
            return True
        cur = stage.prims.get(cur.parent_path) if cur.parent_path else None
    return False


def _find_display_color(stage, prim):
    cur = prim
    while cur is not None:
        colors = cur.props.get("primvars:displayColor")
        if colors:
            first = colors[0] if isinstance(colors[0], (tuple, list)) else colors
            if len(first) >= 3:
                rgb = [max(0.0, min(1.0, float(c))) for c in first[:3]]
                opacity = 1.0
                op_vals = cur.props.get("primvars:displayOpacity")
                if op_vals:
                    op_first = op_vals[0] if isinstance(op_vals, (tuple, list)) else op_vals
                    opacity = max(0.0, min(1.0, float(op_first)))
                return (rgb[0], rgb[1], rgb[2], opacity)
        if cur.material_color is not None:
            r, g, b, a = cur.material_color
            return tuple(max(0.0, min(1.0, float(c))) for c in (r, g, b, a))
        cur = stage.prims.get(cur.parent_path) if cur.parent_path else None
    return None


def _rel_path(prim, prop_name):
    val = prim.props.get(prop_name)
    if isinstance(val, _SdfPath):
        return val.path or None
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _local_joint_tf(prim, suffix):
    pos = prim.props.get(f"physics:localPos{suffix}")
    rot = prim.props.get(f"physics:localRot{suffix}")
    t = (
        (float(pos[0]), float(pos[1]), float(pos[2]))
        if pos is not None
        else (0.0, 0.0, 0.0)
    )
    R = (
        _quat_wxyz_to_mat3(float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))
        if rot is not None
        else _mat3_identity()
    )
    return (R, t)


def _transform_stage_point(body_m, p_stage, unit_scale):
    return (
        (body_m[0][0] * p_stage[0] + body_m[0][1] * p_stage[1] + body_m[0][2] * p_stage[2]) * unit_scale + body_m[0][3],
        (body_m[1][0] * p_stage[0] + body_m[1][1] * p_stage[1] + body_m[1][2] * p_stage[2]) * unit_scale + body_m[1][3],
        (body_m[2][0] * p_stage[0] + body_m[2][1] * p_stage[1] + body_m[2][2] * p_stage[2]) * unit_scale + body_m[2][3],
    )


def _scale_matrix_translation(m, s):
    if s == 1.0:
        return m
    return (
        (m[0][0], m[0][1], m[0][2], m[0][3] * s),
        (m[1][0], m[1][1], m[1][2], m[1][3] * s),
        (m[2][0], m[2][1], m[2][2], m[2][3] * s),
        (0.0, 0.0, 0.0, 1.0),
    )


def _write_obj(path, vertices, faces):
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def _triangulate_mesh(prim):
    points = prim.props.get("points") or []
    counts = prim.props.get("faceVertexCounts") or []
    indices = prim.props.get("faceVertexIndices") or []
    if not points or not counts or not indices:
        return [], []
    verts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
    faces = []
    offset = 0
    n_verts = len(verts)
    for raw_count in counts:
        c = int(raw_count)
        if offset + c > len(indices):
            raise ValueError(
                f"USD Mesh {prim.path} faceVertexIndices truncated "
                f"(need {offset + c}, got {len(indices)})"
            )
        if c >= 3:
            v0 = int(indices[offset])
            for i in range(1, c - 1):
                v1 = int(indices[offset + i])
                v2 = int(indices[offset + i + 1])
                if not (0 <= v0 < n_verts and 0 <= v1 < n_verts and 0 <= v2 < n_verts):
                    raise ValueError(f"USD Mesh {prim.path} has out-of-range face vertex index")
                faces.append((v0, v1, v2))
        offset += c
    return verts, faces


def _stage_to_urdf(stage, scratch=None):
    unit_scale = stage.meters_per_unit if stage.meters_per_unit_authored else 1.0
    world_rot = _mat3_identity()
    if stage.up_axis_authored:
        if stage.up_axis == "Y":
            world_rot = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
        elif stage.up_axis == "X":
            world_rot = ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    stage_tf = _mat4_from_rot_trans(world_rot, (0.0, 0.0, 0.0))

    def to_meters_mat4(m):
        return _mat4_mul(stage_tf, _scale_matrix_translation(m, unit_scale))

    # Collect joints
    joint_prims = []
    for p_path in stage.order:
        prim = stage.prims[p_path]
        if prim.type_name in _JOINT_TYPE_MAP:
            enabled = prim.props.get("physics:jointEnabled", True)
            if enabled is False:
                continue
            joint_prims.append(prim)

    # Collect link prim paths: all RigidBodyAPI prims plus joint endpoints.
    link_paths = []
    link_set = set()

    def add_link(p_path):
        if p_path and p_path in stage.prims and p_path not in link_set:
            link_set.add(p_path)
            link_paths.append(p_path)

    for p_path in stage.order:
        prim = stage.prims[p_path]
        if _has_api(prim, "PhysicsRigidBodyAPI"):
            add_link(p_path)

    for jprim in joint_prims:
        b0 = _rel_path(jprim, "physics:body0")
        b1 = _rel_path(jprim, "physics:body1")
        if b0:
            add_link(b0)
        if b1:
            add_link(b1)

    if not link_paths:
        raise ValueError("USD stage contains no rigid bodies or articulation joints")

    # Assign unique URDF link names.
    name_counts = {}
    for p_path in link_paths:
        n = _sanitize_name(stage.prims[p_path].name, "link")
        name_counts[n] = name_counts.get(n, 0) + 1
    used_links = set()
    link_name_of = {}
    for p_path in link_paths:
        raw = stage.prims[p_path].name
        base = _sanitize_name(raw, "link")
        if name_counts[base] > 1:
            base = _sanitize_name(p_path.lstrip("/").replace("/", "_"), "link")
        link_name_of[p_path] = _unique_name(base, used_links)

    # Build kinematic tree from joints.
    used_joints = set()
    joints = []
    parent_joint_of = {}
    children_of = {p: [] for p in link_paths}
    implicit_world = False
    world_name = None

    for jprim in joint_prims:
        jtype = _JOINT_TYPE_MAP[jprim.type_name]
        b0 = _rel_path(jprim, "physics:body0")
        b1 = _rel_path(jprim, "physics:body1")
        if b1 is None:
            raise ValueError(f"USD joint {jprim.path} is missing physics:body1")
        if b1 not in link_set:
            raise ValueError(f"USD joint {jprim.path} references unknown body1 {b1!r}")
        if b0 is not None and b0 not in link_set:
            raise ValueError(f"USD joint {jprim.path} references unknown body0 {b0!r}")
        if b0 == b1:
            raise ValueError(f"USD joint {jprim.path} connects body {b1!r} to itself")
        if b1 in parent_joint_of:
            raise ValueError(
                f"USD body {b1!r} has multiple parent joints; kinematic loops are not supported"
            )
        if b0 is None:
            if not implicit_world:
                implicit_world = True
                world_name = _unique_name("world", used_links)
                children_of["__world__"] = []
            parent_key = "__world__"
            parent_urdf = world_name
        else:
            parent_key = b0
            parent_urdf = link_name_of[b0]

        jname = _unique_name(_sanitize_name(jprim.name, "joint"), used_joints)
        # Joint world transform from body0 + localPos0/localRot0 (or body1 if world).
        if b0 is not None:
            body0_m = to_meters_mat4(stage.prims[b0].world_matrix)
            R_l0, t_l0 = _local_joint_tf(jprim, "0")
            (R_b0, _), _ = _mat4_extract_rigid_and_scale(body0_m)
            t_j = _transform_stage_point(body0_m, t_l0, unit_scale)
            R_j = _mat3_mul(R_b0, R_l0)
            joint_m = _mat4_from_rot_trans(R_j, t_j)
        elif "physics:localPos0" in jprim.props or "physics:localRot0" in jprim.props:
            R_l0, t_l0 = _local_joint_tf(jprim, "0")
            t_m = (t_l0[0] * unit_scale, t_l0[1] * unit_scale, t_l0[2] * unit_scale)
            joint_m = _mat4_mul(stage_tf, _mat4_from_rot_trans(R_l0, t_m))
        else:
            body1_m = to_meters_mat4(stage.prims[b1].world_matrix)
            R_l1, t_l1 = _local_joint_tf(jprim, "1")
            (R_b1, _), _ = _mat4_extract_rigid_and_scale(body1_m)
            t_j = _transform_stage_point(body1_m, t_l1, unit_scale)
            R_j = _mat3_mul(R_b1, R_l1)
            joint_m = _mat4_from_rot_trans(R_j, t_j)

        parent_joint_of[b1] = jname
        children_of[parent_key].append(b1)
        joints.append((jname, jtype, jprim, parent_key, parent_urdf, b1, link_name_of[b1], joint_m))

    all_keys = (["__world__"] if implicit_world else []) + link_paths
    roots = [k for k in all_keys if k not in parent_joint_of]
    if not roots:
        raise ValueError("USD articulation contains a kinematic cycle with no root link")
    visited = set()
    q = deque(roots)
    while q:
        cur = q.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in children_of.get(cur, ()):
            q.append(nxt)
    if len(visited) != len(all_keys):
        raise ValueError("USD articulation contains a kinematic cycle")

    # Determine each link's URDF frame in world meters.
    extra_root = None
    urdf_frame = {}
    if implicit_world:
        urdf_frame["__world__"] = _mat4_identity()
    if len(roots) == 1:
        if roots[0] != "__world__":
            urdf_frame[roots[0]] = _mat4_identity()
    else:
        extra_root = _unique_name("__usd_root__", used_links)
        for r in roots:
            if r == "__world__":
                continue
            (R_r, t_r), _ = _mat4_extract_rigid_and_scale(to_meters_mat4(stage.prims[r].world_matrix))
            urdf_frame[r] = _mat4_from_rot_trans(R_r, t_r)

    for _, _, _, _, _, b1, _, joint_m in joints:
        urdf_frame[b1] = joint_m

    # Assign geometry prims to owning link (nearest link ancestor).
    geoms_by_link = {p: [] for p in link_paths}
    for p_path in stage.order:
        prim = stage.prims[p_path]
        if prim.type_name not in _GEOM_TYPES:
            continue
        if _is_hidden(stage, prim):
            continue
        owner = p_path
        while owner is not None and owner not in link_set:
            owner = stage.prims[owner].parent_path
        if owner is not None:
            geoms_by_link[owner].append(prim)

    mesh_dir = None
    if scratch is not None:
        mesh_dir = Path(scratch)
    elif any(
        prim.type_name == "Mesh"
        for geoms in geoms_by_link.values()
        for prim in geoms
    ):
        mesh_dir = Path(tempfile.mkdtemp(prefix="policydiff-usd-"))

    robot = ET.Element("robot", name=stage.name)
    if extra_root is not None:
        ET.SubElement(robot, "link", name=extra_root)
    if implicit_world:
        ET.SubElement(robot, "link", name=world_name)

    mat_counter = iter(range(1 << 30))
    mesh_counter = iter(range(1 << 30))

    for p_path in link_paths:
        lname = link_name_of[p_path]
        urdf_link = ET.SubElement(robot, "link", name=lname)
        inv_urdf = _mat4_inv(urdf_frame[p_path])

        # Optional inertial from PhysicsMassAPI
        lprim = stage.prims[p_path]
        mass = lprim.props.get("physics:mass")
        if mass is not None and float(mass) > 0:
            inertial = ET.SubElement(urdf_link, "inertial")
            com = lprim.props.get("physics:centerOfMass") or (0.0, 0.0, 0.0)
            body_m = to_meters_mat4(lprim.world_matrix)
            com_world = _transform_stage_point(body_m, com, unit_scale)
            (R_body, _), _ = _mat4_extract_rigid_and_scale(body_m)
            local_m = _mat4_mul(inv_urdf, _mat4_from_rot_trans(R_body, com_world))
            (R_i, t_i), _ = _mat4_extract_rigid_and_scale(local_m)
            _add_origin(inertial, (R_i, t_i))
            ET.SubElement(inertial, "mass", value=_fmt_num(float(mass)))
            diag = lprim.props.get("physics:diagonalInertia")
            if diag is not None and len(diag) >= 3:
                ET.SubElement(
                    inertial,
                    "inertia",
                    ixx=_fmt_num(max(0.0, float(diag[0]))),
                    ixy="0",
                    ixz="0",
                    iyy=_fmt_num(max(0.0, float(diag[1]))),
                    iyz="0",
                    izz=_fmt_num(max(0.0, float(diag[2]))),
                )
            else:
                ET.SubElement(
                    inertial, "inertia", ixx="1e-3", ixy="0", ixz="0", iyy="1e-3", iyz="0", izz="1e-3"
                )

        for gprim in geoms_by_link[p_path]:
            kind = "collision" if _is_collision_prim(stage, gprim) else "visual"
            _emit_geom(
                stage,
                urdf_link,
                kind,
                gprim,
                inv_urdf,
                to_meters_mat4(gprim.world_matrix),
                unit_scale,
                mesh_dir,
                mat_counter,
                mesh_counter,
            )

    if extra_root is not None:
        for r in roots:
            if r == "__world__":
                continue
            jname = _unique_name(f"__usd_root_to_{link_name_of[r]}", used_joints)
            j = ET.SubElement(robot, "joint", name=jname, type="fixed")
            ET.SubElement(j, "parent", link=extra_root)
            ET.SubElement(j, "child", link=link_name_of[r])
            (R_r, t_r), _ = _mat4_extract_rigid_and_scale(urdf_frame[r])
            _add_origin(j, (R_r, t_r))

    for jname, jtype, jprim, parent_key, parent_urdf, b1, child_urdf, joint_m in joints:
        origin_m = _mat4_mul(_mat4_inv(urdf_frame[parent_key]), joint_m)
        (R_o, t_o), _ = _mat4_extract_rigid_and_scale(origin_m)

        if jtype in ("fixed", "spherical"):
            j = ET.SubElement(robot, "joint", name=jname, type=jtype)
            ET.SubElement(j, "parent", link=parent_urdf)
            ET.SubElement(j, "child", link=child_urdf)
            _add_origin(j, (R_o, t_o))
            continue

        axis_vec = _axis_token_vec(jprim.props.get("physics:axis", "X"))
        raw_low = jprim.props.get("physics:lowerLimit")
        raw_high = jprim.props.get("physics:upperLimit")
        has_finite = (
            raw_low is not None
            and raw_high is not None
            and math.isfinite(float(raw_low))
            and math.isfinite(float(raw_high))
            and abs(float(raw_low)) < _UNBOUNDED_LIMIT
            and abs(float(raw_high)) < _UNBOUNDED_LIMIT
        )
        urdf_type = jtype
        limit_attrs = None
        if jtype == "revolute":
            if has_finite:
                low_rad = math.radians(float(raw_low))
                high_rad = math.radians(float(raw_high))
                if low_rad > high_rad:
                    raise ValueError(
                        f"USD joint {jprim.path} lowerLimit ({raw_low}) exceeds upperLimit ({raw_high})"
                    )
                limit_attrs = {
                    "lower": _fmt_num(low_rad),
                    "upper": _fmt_num(high_rad),
                    "effort": "0",
                    "velocity": "0",
                }
            else:
                urdf_type = "continuous"
        elif jtype == "prismatic" and has_finite:
            low_m = float(raw_low) * unit_scale
            high_m = float(raw_high) * unit_scale
            if low_m > high_m:
                raise ValueError(
                    f"USD joint {jprim.path} lowerLimit ({raw_low}) exceeds upperLimit ({raw_high})"
                )
            limit_attrs = {
                "lower": _fmt_num(low_m),
                "upper": _fmt_num(high_m),
                "effort": "0",
                "velocity": "0",
            }

        j = ET.SubElement(robot, "joint", name=jname, type=urdf_type)
        ET.SubElement(j, "parent", link=parent_urdf)
        ET.SubElement(j, "child", link=child_urdf)
        _add_origin(j, (R_o, t_o))
        ET.SubElement(j, "axis", xyz=_fmt_vec(axis_vec))
        if limit_attrs:
            ET.SubElement(j, "limit", **limit_attrs)

    return ET.tostring(robot, encoding="unicode")


def _emit_geom(
    stage,
    urdf_link,
    kind,
    gprim,
    inv_urdf,
    geom_world_m,
    unit_scale,
    mesh_dir,
    mat_counter,
    mesh_counter,
):
    gtype = gprim.type_name
    local_m = _mat4_mul(inv_urdf, geom_world_m)

    if gtype == "Mesh":
        verts, faces = _triangulate_mesh(gprim)
        if not faces:
            return
        # Bake full mesh-to-link transform (including scale) directly into OBJ vertices.
        scaled_m = (
            (local_m[0][0] * unit_scale, local_m[0][1] * unit_scale, local_m[0][2] * unit_scale, local_m[0][3]),
            (local_m[1][0] * unit_scale, local_m[1][1] * unit_scale, local_m[1][2] * unit_scale, local_m[1][3]),
            (local_m[2][0] * unit_scale, local_m[2][1] * unit_scale, local_m[2][2] * unit_scale, local_m[2][3]),
            (0.0, 0.0, 0.0, 1.0),
        )
        t_verts = [_mat4_transform_point(scaled_m, v) for v in verts]
        det = _mat3_det(((scaled_m[0][0], scaled_m[0][1], scaled_m[0][2]),
                         (scaled_m[1][0], scaled_m[1][1], scaled_m[1][2]),
                         (scaled_m[2][0], scaled_m[2][1], scaled_m[2][2])))
        if det < 0:
            faces = [(a, c, b) for a, b, c in faces]
        obj_path = mesh_dir / f"usd_mesh_{next(mesh_counter)}.obj"
        _write_obj(obj_path, t_verts, faces)
        elem = ET.SubElement(urdf_link, kind, name=_sanitize_name(gprim.name, "mesh"))
        ET.SubElement(elem, "origin", xyz="0 0 0", rpy="0 0 0")
        geom = ET.SubElement(elem, "geometry")
        ET.SubElement(geom, "mesh", filename=str(obj_path))
    else:
        (R_l, t_l), (sx, sy, sz) = _mat4_extract_rigid_and_scale(local_m)
        sx, sy, sz = abs(sx), abs(sy), abs(sz)
        if gtype == "Cube":
            size = float(gprim.props.get("size", 2.0)) * unit_scale
            tag = "box"
            attrs = {"size": _fmt_vec((size * sx, size * sy, size * sz))}
        elif gtype == "Sphere":
            radius = float(gprim.props.get("radius", 1.0)) * unit_scale
            avg_s = (sx + sy + sz) / 3.0
            tag = "sphere"
            attrs = {"radius": _fmt_num(radius * avg_s)}
        elif gtype in ("Cylinder", "Capsule"):
            default_r = 1.0 if gtype == "Cylinder" else 0.5
            default_h = 2.0 if gtype == "Cylinder" else 1.0
            radius = float(gprim.props.get("radius", default_r)) * unit_scale
            height = float(gprim.props.get("height", default_h)) * unit_scale
            axis = str(gprim.props.get("axis", "Z")).upper()
            if axis == "X":
                h_scale, r_scale = sx, (sy + sz) * 0.5
            elif axis == "Y":
                h_scale, r_scale = sy, (sx + sz) * 0.5
            else:
                h_scale, r_scale = sz, (sx + sy) * 0.5
            R_l = _mat3_mul(R_l, _geom_axis_to_z_mat3(axis))
            tag = gtype.lower()
            attrs = {
                "radius": _fmt_num(radius * r_scale),
                "length": _fmt_num(height * h_scale),
            }
        else:
            return
        elem = ET.SubElement(urdf_link, kind, name=_sanitize_name(gprim.name, tag))
        _add_origin(elem, (R_l, t_l))
        geom = ET.SubElement(elem, "geometry")
        ET.SubElement(geom, tag, **attrs)

    if kind == "visual":
        rgba = _find_display_color(stage, gprim)
        if rgba is not None:
            mat = ET.SubElement(elem, "material", name=f"usd_mat_{next(mat_counter)}")
            ET.SubElement(mat, "color", rgba=_fmt_vec(rgba))


def usd_to_urdf(path, *, scratch=None):
    """Convert a USD/USDA/USDC robot description file into a URDF XML string.

    Uses ``pxr`` (``usd-core``) when installed; otherwise falls back to a stdlib
    parser for ASCII ``.usda`` files. Binary ``.usd``/``.usdc`` files require
    ``pip install 'policydiff[usd]'``.

    When ``scratch`` is provided, triangulated ``Mesh`` visuals are written as
    OBJ files into that directory; otherwise a temporary directory is created.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Missing USD robot description {path}")
    try:
        import pxr  # noqa: F401
        from pxr import Usd  # noqa: F401
    except ImportError:
        stage = _load_stage_usda_fallback(path)
    else:
        stage = _load_stage_pxr(path)
    return _stage_to_urdf(stage, scratch=scratch)
