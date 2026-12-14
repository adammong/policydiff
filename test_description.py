"""Robot description loading: xacro, package:// URIs and Collada meshes."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAS = {m: importlib.util.find_spec(m) is not None for m in ("mujoco", "xacro", "trimesh", "collada")}

OBJ = "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"


def collada(unit, up):
    """A tetrahedron in millimeters with two materials, red and blue."""
    effects = "".join(
        f'<effect id="e{i}"><profile_COMMON><technique sid="t"><phong><diffuse>'
        f"<color>{c}</color></diffuse></phong></technique></profile_COMMON></effect>"
        for i, c in enumerate(["1 0 0 1", "0 0 1 1"])
    )
    return f"""<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit meter="{unit}"/><up_axis>{up}</up_axis></asset>
<library_effects>{effects}</library_effects>
<library_materials><material id="m0"><instance_effect url="#e0"/></material>
<material id="m1"><instance_effect url="#e1"/></material></library_materials>
<library_geometries><geometry id="g"><mesh>
<source id="p"><float_array id="pa" count="12">0 0 0 100 0 0 0 200 0 0 0 300</float_array>
<technique_common><accessor source="#pa" count="4" stride="3"><param name="X" type="float"/>
<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<triangles material="m0" count="2"><input semantic="VERTEX" source="#v" offset="0"/><p>0 2 1 0 1 3</p></triangles>
<triangles material="m1" count="2"><input semantic="VERTEX" source="#v" offset="0"/><p>0 3 2 1 2 3</p></triangles>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s"><node id="n"><instance_geometry url="#g"><bind_material>
<technique_common><instance_material symbol="m0" target="#m0"/><instance_material symbol="m1" target="#m1"/>
</technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene></COLLADA>"""


def urdf(mesh, extra=""):
    return f"""<robot name="r"><link name="base"/>
<link name="arm"><visual><geometry><mesh filename="{mesh}"/></geometry></visual>{extra}</link>
<joint name="elbow" type="continuous"><parent link="base"/><child link="arm"/>
<origin xyz="0 0 0.5"/><axis xyz="0 0 1"/></joint></robot>"""


@unittest.skipUnless(HAS["mujoco"], "requires the sim extra")
class Packages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ws = Path(temp.name) / "ws"
        self.pkg = self.ws / "src" / "arm_description"
        (self.pkg / "meshes").mkdir(parents=True)
        (self.pkg / "urdf").mkdir()
        (self.pkg / "package.xml").write_text(
            "<package format='3'><name>arm_description</name></package>"
        )
        (self.pkg / "meshes" / "link.obj").write_text(OBJ)

    def test_ancestor_package(self):
        from policydiff import load_model

        path = self.pkg / "urdf" / "arm.urdf"
        path.write_text(urdf("package://arm_description/meshes/link.obj"))
        model = load_model(path)
        self.assertEqual(model.nmesh, 1)
        self.assertEqual(model.joint(0).name, "elbow")

    def test_explicit_and_env_packages(self):
        from policydiff import load_model

        other = self.ws / "elsewhere.urdf"
        other.parent.mkdir(exist_ok=True)
        other.write_text(urdf("package://meshes_pkg/meshes/link.obj"))
        with self.assertRaisesRegex(ValueError, "--package meshes_pkg="):
            load_model(other)
        self.assertEqual(load_model(other, packages={"meshes_pkg": self.pkg}).nmesh, 1)
        other.write_text(urdf("package://arm_description/meshes/link.obj"))
        outside = Path(tempfile.mkdtemp()) / "x.urdf"
        self.addCleanup(lambda: outside.unlink())
        outside.write_text(other.read_text())
        with mock.patch.dict(os.environ, {"ROS_PACKAGE_PATH": str(self.ws / "src")}):
            self.assertEqual(load_model(outside).nmesh, 1)

    def test_file_uri_and_missing_mesh(self):
        from policydiff import load_model

        path = self.pkg / "urdf" / "arm.urdf"
        path.write_text(urdf((self.pkg / "meshes" / "link.obj").as_uri()))
        self.assertEqual(load_model(path).nmesh, 1)
        path.write_text(urdf("package://arm_description/meshes/missing.stl"))
        with self.assertRaisesRegex(ValueError, "Mesh not found"):
            load_model(path)

    @unittest.skipUnless(HAS["xacro"], "requires the urdf extra")
    def test_xacro(self):
        from policydiff import attach_model, load_model, Run

        path = self.pkg / "urdf" / "arm.urdf.xacro"
        path.write_text("""<robot name="r" xmlns:xacro="http://www.ros.org/wiki/xacro">
<xacro:arg name="height" default="0.5"/>
<link name="base"/><link name="arm"><visual><geometry>
<mesh filename="$(find arm_description)/meshes/link.obj"/></geometry></visual></link>
<joint name="elbow" type="continuous"><parent link="base"/><child link="arm"/>
<origin xyz="0 0 $(arg height)"/><axis xyz="0 0 1"/></joint></robot>""")
        self.assertAlmostEqual(load_model(path).body_pos[2][2], 0.5)
        model = load_model(path, xacro_args={"height": 1.25})
        self.assertAlmostEqual(model.body_pos[2][2], 1.25)
        run = Run("A")
        for q in (0, 1):
            run.log({"elbow": q}, {"u": 0})
        attach_model(run, path, [[0], [1]], xacro_args={"height": 2})
        self.assertAlmostEqual(run.motion["poses"][0][2][2], 2)
        with self.assertRaises(ValueError):
            load_model(self.pkg / "meshes" / "link.obj", xacro_args={"a": 1})


@unittest.skipUnless(all(HAS.values()), "requires the sim and urdf extras")
class ColladaMeshes(unittest.TestCase):
    def test_units_up_axis_and_colors(self):
        import numpy as np

        from policydiff import Run, attach_model
        from policydiff.description import convert_mesh

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for up, expected in (("Z_UP", [0.1, 0.2, 0.3]), ("Y_UP", [0.1, 0.3, 0.2])):
                dae = root / f"{up}.dae"
                dae.write_text(collada(0.001, up))
                parts = convert_mesh(dae, root, up)
                self.assertEqual([c for _, c in parts], [(1, 0, 0, 1), (0, 0, 1, 1)])
                points = np.array([
                    [float(x) for x in line.split()[1:]]
                    for obj, _ in parts
                    for line in obj.read_text().splitlines()
                    if line.startswith("v ")
                ])
                np.testing.assert_allclose(np.ptp(points, axis=0), expected, atol=1e-9)
            # Y_UP rotates +Y onto +Z, so the 300 mm Z edge points along -Y.
            self.assertLess(points[:, 1].min(), -0.29)
            path = root / "robot.urdf"
            path.write_text(urdf("Y_UP.dae", "<collision><geometry><mesh filename='Y_UP.dae'/></geometry></collision>"))
            run = Run("A")
            for q in (0, 1):
                run.log({"elbow": q}, {"u": 0})
            attach_model(run, path, [[0], [1]])
            colors = sorted(tuple(g["color"]) for g in run.model["geoms"])
            self.assertEqual(colors, [(0, 0, 1, 1), (1, 0, 0, 1)])


if __name__ == "__main__":
    unittest.main()
