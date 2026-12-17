"""Robot description loading: xacro, SDF, package:// and model:// URIs, Collada meshes."""

import importlib.util
import math
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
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

    def test_malformed_urdf(self):
        from policydiff import load_model

        path = self.pkg / "urdf" / "broken.urdf"
        path.write_text("<robot name='r'><link)")
        with self.assertRaisesRegex(ValueError, "Malformed URDF"):
            load_model(path)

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

    def test_empty_xacro_arg(self):
        from policydiff import load_model
        from policydiff.cli import pairs

        self.assertEqual(pairs(["prefix:="], ":=", "--xacro-arg"), {"prefix": ""})
        path = self.pkg / "urdf" / "empty.urdf.xacro"
        path.write_text("""<robot name="r" xmlns:xacro="http://www.ros.org/wiki/xacro">
<xacro:arg name="prefix" default="x"/>
<link name="base"/><link name="arm"/>
<joint name="$(arg prefix)elbow" type="continuous"><parent link="base"/>
<child link="arm"/><axis xyz="0 0 1"/></joint></robot>""")
        model = load_model(path, xacro_args={"prefix": ""})
        self.assertEqual(model.joint(0).name, "elbow")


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


def _floats(text):
    return [float(x) for x in text.split()]


class SdfToUrdf(unittest.TestCase):
    def assertVecAlmostEqual(self, actual, expected, places=6):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=places)

    def test_links_visuals_materials_inertial_and_plugins(self):
        from policydiff.description import sdf_to_urdf

        sdf = """<sdf version="1.7">
<model name="demo_bot">
  <plugin name="ignored_model_plugin" filename="libfoo.so"/>
  <link name="base">
    <plugin name="ignored_link_plugin" filename="libbar.so"/>
    <inertial>
      <pose>0.1 0.2 0.3 0 0 0</pose>
      <mass>2.5</mass>
      <inertia>
        <ixx>0.1</ixx><ixy>0.01</ixy><ixz>0</ixz>
        <iyy>0.2</iyy><iyz>0</iyz><izz>0.3</izz>
      </inertia>
    </inertial>
    <visual name="box_vis">
      <pose>0 0 0.1 0 0 0</pose>
      <geometry><box><size>0.2 0.3 0.4</size></box></geometry>
      <material><diffuse>0.2 0.4 0.6 0.8</diffuse></material>
    </visual>
    <visual name="cyl_vis">
      <geometry><cylinder><radius>0.05</radius><length>0.5</length></cylinder></geometry>
      <material><diffuse>1 0 0</diffuse></material>
    </visual>
    <visual name="sph_vis">
      <geometry><sphere><radius>0.08</radius></sphere></geometry>
      <material><ambient>0 1 0 1</ambient></material>
    </visual>
    <visual name="mesh_vis">
      <geometry>
        <mesh>
          <uri>model://demo_bot/meshes/part.obj</uri>
          <scale>2 3 4</scale>
        </mesh>
      </geometry>
    </visual>
    <visual name="mesh_uniform_scale">
      <geometry>
        <mesh>
          <uri>meshes/other.stl</uri>
          <scale>0.5</scale>
        </mesh>
      </geometry>
    </visual>
    <visual name="empty_vis"><geometry><empty/></geometry></visual>
  </link>
  <link name="mass_only">
    <inertial><mass>3.0</mass></inertial>
  </link>
  <joint name="base_to_mass_only" type="fixed">
    <parent>base</parent><child>mass_only</child>
  </joint>
</model></sdf>"""
        robot = ET.fromstring(sdf_to_urdf(sdf))
        self.assertEqual(robot.tag, "robot")
        self.assertEqual(robot.get("name"), "demo_bot")
        self.assertIsNone(robot.find("plugin"))

        base = robot.find("link[@name='base']")
        inertial = base.find("inertial")
        self.assertVecAlmostEqual(_floats(inertial.find("origin").get("xyz")), [0.1, 0.2, 0.3])
        self.assertEqual(inertial.find("mass").get("value"), "2.5")
        self.assertEqual(inertial.find("inertia").get("ixx"), "0.1")
        self.assertEqual(inertial.find("inertia").get("ixy"), "0.01")
        self.assertEqual(inertial.find("inertia").get("izz"), "0.3")

        visuals = {v.get("name"): v for v in base.findall("visual")}
        self.assertNotIn("empty_vis", visuals)
        self.assertEqual(visuals["box_vis"].find("geometry/box").get("size"), "0.2 0.3 0.4")
        self.assertVecAlmostEqual(
            _floats(visuals["box_vis"].find("material/color").get("rgba")), [0.2, 0.4, 0.6, 0.8]
        )
        cyl = visuals["cyl_vis"].find("geometry/cylinder")
        self.assertEqual((cyl.get("radius"), cyl.get("length")), ("0.05", "0.5"))
        self.assertVecAlmostEqual(
            _floats(visuals["cyl_vis"].find("material/color").get("rgba")), [1, 0, 0, 1]
        )
        self.assertEqual(visuals["sph_vis"].find("geometry/sphere").get("radius"), "0.08")
        self.assertVecAlmostEqual(
            _floats(visuals["sph_vis"].find("material/color").get("rgba")), [0, 1, 0, 1]
        )
        mesh = visuals["mesh_vis"].find("geometry/mesh")
        self.assertEqual(mesh.get("filename"), "model://demo_bot/meshes/part.obj")
        self.assertEqual(mesh.get("scale"), "2 3 4")
        self.assertIsNone(visuals["mesh_vis"].find("material"))
        mesh_u = visuals["mesh_uniform_scale"].find("geometry/mesh")
        self.assertEqual(mesh_u.get("scale"), "0.5 0.5 0.5")

        # Mass-only inertial receives default inertia so MuJoCo can compile it.
        mass_only = robot.find("link[@name='mass_only']/inertial")
        self.assertEqual(mass_only.find("mass").get("value"), "3")
        self.assertEqual(mass_only.find("inertia").get("ixx"), "1")

    def test_joint_types_limits_and_unsupported(self):
        from policydiff.description import sdf_to_urdf

        sdf = """<sdf version="1.8">
<model name="joints_bot">
  <link name="l0"/><link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/><link name="l7"/>
  <joint name="j_rev" type="revolute">
    <parent>l0</parent><child>l1</child>
    <axis><xyz>0 0 2</xyz><limit><lower>-1.5</lower><upper>1.5</upper><effort>20</effort><velocity>3</velocity></limit></axis>
  </joint>
  <joint name="j_rev_inf" type="revolute">
    <parent>l1</parent><child>l2</child>
    <axis><xyz>0 1 0</xyz><limit><lower>-inf</lower><upper>inf</upper></limit></axis>
  </joint>
  <joint name="j_cont" type="continuous">
    <parent>l2</parent><child>l3</child>
    <axis><xyz>1 0 0</xyz></axis>
  </joint>
  <joint name="j_pris" type="prismatic">
    <parent>l3</parent><child>l4</child>
    <axis><xyz>0 0 1</xyz><limit><lower>0</lower><upper>0.5</upper><effort>-1</effort></limit></axis>
  </joint>
  <joint name="j_fix" type="fixed">
    <parent>l4</parent><child>l5</child>
  </joint>
  <joint name="j_ball" type="ball">
    <parent>l5</parent><child>l6</child>
  </joint>
  <joint name="j_uni" type="universal">
    <parent>l6</parent><child>l7</child>
    <axis><xyz>1 0 0</xyz><limit><lower>-0.5</lower><upper>0.5</upper></limit></axis>
    <axis2><xyz>0 1 0</xyz><limit><lower>-0.25</lower><upper>0.25</upper></limit></axis2>
  </joint>
</model></sdf>"""
        robot = ET.fromstring(sdf_to_urdf(sdf))
        joints = {j.get("name"): j for j in robot.findall("joint")}

        self.assertEqual(joints["j_rev"].get("type"), "revolute")
        self.assertVecAlmostEqual(_floats(joints["j_rev"].find("axis").get("xyz")), [0, 0, 1])
        lim = joints["j_rev"].find("limit")
        self.assertEqual((lim.get("lower"), lim.get("upper"), lim.get("effort"), lim.get("velocity")), ("-1.5", "1.5", "20", "3"))

        self.assertEqual(joints["j_rev_inf"].get("type"), "continuous")
        self.assertIsNone(joints["j_rev_inf"].find("limit"))

        self.assertEqual(joints["j_cont"].get("type"), "continuous")

        self.assertEqual(joints["j_pris"].get("type"), "prismatic")
        plim = joints["j_pris"].find("limit")
        self.assertEqual((plim.get("lower"), plim.get("upper"), plim.get("effort")), ("0", "0.5", "0"))

        self.assertEqual(joints["j_fix"].get("type"), "fixed")
        self.assertEqual(joints["j_ball"].get("type"), "spherical")

        # Universal joint expands into two chained hinge joints with an intermediate link.
        self.assertIn("j_uni_1", joints)
        self.assertIn("j_uni_2", joints)
        mid = joints["j_uni_1"].find("child").get("link")
        self.assertEqual(joints["j_uni_2"].find("parent").get("link"), mid)
        self.assertEqual(joints["j_uni_2"].find("child").get("link"), "l7")
        self.assertIsNotNone(robot.find(f"link[@name='{mid}']"))
        self.assertVecAlmostEqual(_floats(joints["j_uni_1"].find("axis").get("xyz")), [1, 0, 0])
        self.assertVecAlmostEqual(_floats(joints["j_uni_2"].find("axis").get("xyz")), [0, 1, 0])

        # Unsupported joint types fail clearly.
        for bad_type in ("screw", "gearbox"):
            bad = f"""<sdf version="1.7"><model name="m">
<link name="a"/><link name="b"/>
<joint name="j" type="{bad_type}"><parent>a</parent><child>b</child></joint>
</model></sdf>"""
            with self.assertRaisesRegex(ValueError, f"Unsupported SDF joint type '{bad_type}'"):
                sdf_to_urdf(bad)

    def test_pose_semantics_relative_to_and_axis_frames(self):
        from policydiff.description import sdf_to_urdf

        # Default SDF joint pose is relative to the child link frame.
        # base is at z=1; arm is at z=1.5 rotated 90 deg around Z;
        # joint is at (0, 0, -0.5) relative to arm -> model z=1.0, yaw=pi/2.
        # In URDF: base visual shifts to (0, 0, 1); joint origin is at (0, 0, 1, yaw=pi/2);
        # arm visual shifts to (0, 0, +0.5) relative to joint frame!
        sdf = f"""<sdf version="1.8">
<model name="pose_bot">
  <frame name="mount" attached_to="base"><pose>0 0 0.2 0 0 0</pose></frame>
  <link name="base">
    <pose>0 0 1 0 0 0</pose>
    <visual name="v_base"><geometry><box><size>0.1 0.1 0.1</size></box></geometry></visual>
  </link>
  <link name="arm">
    <pose degrees="true">0 0 1.5 0 0 90</pose>
    <visual name="v_arm"><geometry><box><size>0.1 0.1 0.1</size></box></geometry></visual>
    <visual name="v_from_frame">
      <pose relative_to="mount">0 0 0 0 0 0</pose>
      <geometry><sphere><radius>0.02</radius></sphere></geometry>
    </visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent>base</parent><child>arm</child>
    <pose>0 0 -0.5 0 0 0</pose>
    <axis>
      <xyz expressed_in="__model__">1 0 0</xyz>
      <limit><lower>-1</lower><upper>1</upper></limit>
    </axis>
  </joint>
  <link name="wrist">
    <pose relative_to="elbow">0 0 0 0 0 0</pose>
    <visual name="v_wrist"><geometry><sphere><radius>0.03</radius></sphere></geometry></visual>
  </link>
  <joint name="elbow" type="continuous">
    <pose relative_to="arm" rotation_format="quat_xyzw">0.4 0 0 0 0 0 1</pose>
    <parent>arm</parent><child>wrist</child>
    <axis><xyz>0 0 1</xyz></axis>
  </joint>
</model></sdf>"""
        robot = ET.fromstring(sdf_to_urdf(sdf))

        base_vis = robot.find("link[@name='base']/visual[@name='v_base']/origin")
        self.assertVecAlmostEqual(_floats(base_vis.get("xyz")), [0, 0, 1])
        self.assertVecAlmostEqual(_floats(base_vis.get("rpy")), [0, 0, 0])

        shoulder = robot.find("joint[@name='shoulder']")
        self.assertVecAlmostEqual(_floats(shoulder.find("origin").get("xyz")), [0, 0, 1])
        self.assertVecAlmostEqual(_floats(shoulder.find("origin").get("rpy")), [0, 0, math.pi / 2])
        # Model +X expressed in a frame rotated +90 deg around Z is -Y!
        self.assertVecAlmostEqual(_floats(shoulder.find("axis").get("xyz")), [0, -1, 0])

        arm_vis = robot.find("link[@name='arm']/visual[@name='v_arm']/origin")
        self.assertVecAlmostEqual(_floats(arm_vis.get("xyz")), [0, 0, 0.5])
        self.assertVecAlmostEqual(_floats(arm_vis.get("rpy")), [0, 0, 0])

        # mount is at model (0, 0, 1.2); relative to arm URDF frame (0, 0, 1.0, yaw=pi/2) -> (0, 0, 0.2, yaw=-pi/2)
        mount_vis = robot.find("link[@name='arm']/visual[@name='v_from_frame']/origin")
        self.assertVecAlmostEqual(_floats(mount_vis.get("xyz")), [0, 0, 0.2])
        self.assertVecAlmostEqual(_floats(mount_vis.get("rpy")), [0, 0, -math.pi / 2])

        # elbow is at arm + (0.4, 0, 0); arm URDF frame is at arm + (0, 0, -0.5) with same orientation -> (0.4, 0, 0.5)
        elbow = robot.find("joint[@name='elbow']")
        self.assertVecAlmostEqual(_floats(elbow.find("origin").get("xyz")), [0.4, 0, 0.5])
        self.assertVecAlmostEqual(_floats(elbow.find("origin").get("rpy")), [0, 0, 0])

        # SDF 1.5/1.6 use_parent_model_frame transforms axis from model frame into joint frame.
        legacy = f"""<sdf version="1.6"><model name="legacy">
<link name="base"/><link name="arm"><pose>0 0 0 0 0 {math.pi / 2}</pose></link>
<joint name="j" type="revolute"><parent>base</parent><child>arm</child>
<axis><xyz>0 1 0</xyz><use_parent_model_frame>true</use_parent_model_frame></axis>
</joint></model></sdf>"""
        legacy_robot = ET.fromstring(sdf_to_urdf(legacy))
        # Model +Y expressed in a frame rotated +90 deg around Z is +X.
        self.assertVecAlmostEqual(
            _floats(legacy_robot.find("joint[@name='j']/axis").get("xyz")), [1, 0, 0]
        )

    def test_world_parent_and_multiple_roots(self):
        from policydiff.description import sdf_to_urdf

        world_parent_sdf = """<sdf version="1.7"><model name="anchored">
<link name="base"><pose>0 0 0.5 0 0 0</pose></link>
<joint name="anchor" type="fixed"><parent>world</parent><child>base</child></joint>
</model></sdf>"""
        robot = ET.fromstring(sdf_to_urdf(world_parent_sdf))
        self.assertIsNotNone(robot.find("link[@name='world']"))
        anchor = robot.find("joint[@name='anchor']")
        self.assertEqual(anchor.find("parent").get("link"), "world")
        self.assertVecAlmostEqual(_floats(anchor.find("origin").get("xyz")), [0, 0, 0.5])

        multi_root_sdf = """<sdf version="1.7"><model name="two_roots">
<link name="a"><pose>1 0 0 0 0 0</pose></link>
<link name="b"><pose>0 2 0 0 0 0</pose></link>
</model></sdf>"""
        robot2 = ET.fromstring(sdf_to_urdf(multi_root_sdf))
        self.assertIsNotNone(robot2.find("link[@name='__sdf_root__']"))
        joints = {j.find("child").get("link"): j for j in robot2.findall("joint")}
        self.assertVecAlmostEqual(_floats(joints["a"].find("origin").get("xyz")), [1, 0, 0])
        self.assertVecAlmostEqual(_floats(joints["b"].find("origin").get("xyz")), [0, 2, 0])

    def test_world_rejection_and_errors(self):
        from policydiff.description import sdf_to_urdf

        world_only = """<sdf version="1.7"><world name="empty">
<model name="m"><link name="a"/></model>
</world></sdf>"""
        with self.assertRaisesRegex(ValueError, "world"):
            sdf_to_urdf(world_only)

        with self.assertRaisesRegex(ValueError, "<model>"):
            sdf_to_urdf("<sdf version='1.7'/>")

        with self.assertRaisesRegex(ValueError, "<sdf>"):
            sdf_to_urdf("<robot name='r'/>")

        with self.assertRaisesRegex(ValueError, "single <model>"):
            sdf_to_urdf("<sdf><model name='a'><link name='x'/></model><model name='b'><link name='y'/></model></sdf>")

        with self.assertRaisesRegex(ValueError, "no <link>"):
            sdf_to_urdf("<sdf><model name='empty'/></sdf>")

        cycle_sdf = """<sdf><model name="c">
<link name="a"/><link name="b"/>
<joint name="j1" type="fixed"><parent>a</parent><child>b</child></joint>
<joint name="j2" type="fixed"><parent>b</parent><child>a</child></joint>
</model></sdf>"""
        with self.assertRaisesRegex(ValueError, "cycle"):
            sdf_to_urdf(cycle_sdf)

        bad_geom = """<sdf><model name="g"><link name="a">
<visual><geometry><plane><normal>0 0 1</normal></plane></geometry></visual>
</link></model></sdf>"""
        with self.assertRaisesRegex(ValueError, "Unsupported SDF geometry"):
            sdf_to_urdf(bad_geom)

    def test_path_and_element_inputs(self):
        from policydiff.description import sdf_to_urdf

        xml = "<sdf version='1.7'><model name='p'><link name='base'/></model></sdf>"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bot.sdf"
            path.write_text(xml)
            from_path = ET.fromstring(sdf_to_urdf(path))
            from_elem = ET.fromstring(sdf_to_urdf(ET.fromstring(xml)))
            self.assertEqual(from_path.get("name"), "p")
            self.assertEqual(from_elem.get("name"), "p")

    def test_capsule_visual_collision_fixture_and_validation(self):
        from policydiff.description import sdf_to_urdf

        fixture = Path(__file__).parent / "tests" / "fixtures" / "sdf_capsule.sdf"
        robot = ET.fromstring(sdf_to_urdf(fixture))
        self.assertEqual(robot.get("name"), "capsule_arm")

        base = robot.find("link[@name='base']")
        base_vis = base.find("visual[@name='base_cap_vis']")
        base_cap = base_vis.find("geometry/capsule")
        self.assertIsNotNone(base_cap)
        self.assertEqual((base_cap.get("radius"), base_cap.get("length")), ("0.06", "0.4"))
        self.assertVecAlmostEqual(_floats(base_vis.find("origin").get("xyz")), [0, 0, 0.25])
        self.assertVecAlmostEqual(_floats(base_vis.find("origin").get("rpy")), [0, 0, 0])
        self.assertVecAlmostEqual(
            _floats(base_vis.find("material/color").get("rgba")), [0.2, 0.5, 0.8, 1]
        )

        base_col_cap = base.find("collision[@name='base_cap_col']/geometry/capsule")
        self.assertIsNotNone(base_col_cap)
        self.assertEqual(
            (base_col_cap.get("radius"), base_col_cap.get("length")), ("0.07", "0.42")
        )

        upper_vis = robot.find("link[@name='upper_arm']/visual[@name='upper_cap_vis']")
        upper_cap = upper_vis.find("geometry/capsule")
        self.assertEqual((upper_cap.get("radius"), upper_cap.get("length")), ("0.04", "0.3"))
        self.assertVecAlmostEqual(_floats(upper_vis.find("origin").get("xyz")), [0.2, 0, 0])
        self.assertVecAlmostEqual(
            _floats(upper_vis.find("origin").get("rpy")), [0, math.pi / 2, 0]
        )

        forearm_col = robot.find("link[@name='forearm']/collision[@name='forearm_cap_col']")
        forearm_cap = forearm_col.find("geometry/capsule")
        self.assertEqual((forearm_cap.get("radius"), forearm_cap.get("length")), ("0.03", "0.24"))
        self.assertVecAlmostEqual(_floats(forearm_col.find("origin").get("xyz")), [0, 0, 0.15])

        for label, inner, pattern in (
            ("missing_radius", "<length>0.5</length>", r"<capsule><radius>"),
            ("missing_length", "<radius>0.05</radius>", r"<capsule><length>"),
            ("zero_radius", "<radius>0</radius><length>0.5</length>", "must be positive"),
            ("neg_radius", "<radius>-0.1</radius><length>0.5</length>", "must be positive"),
            ("zero_length", "<radius>0.05</radius><length>0</length>", "must be positive"),
            ("neg_length", "<radius>0.05</radius><length>-0.2</length>", "must be positive"),
            ("nan_length", "<radius>0.05</radius><length>nan</length>", "Non-finite"),
        ):
            with self.subTest(label):
                bad = f"""<sdf version="1.9"><model name="m"><link name="a">
                <visual><geometry><capsule>{inner}</capsule></geometry></visual>
                </link></model></sdf>"""
                with self.assertRaisesRegex(ValueError, pattern):
                    sdf_to_urdf(bad)


class ModelUriResolution(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model_dir = self.root / "models" / "my_bot"
        (self.model_dir / "meshes").mkdir(parents=True)
        (self.model_dir / "model.config").write_text(
            "<model><name>my_bot</name><sdf version='1.7'>model.sdf</sdf></model>"
        )
        self.mesh = self.model_dir / "meshes" / "arm.obj"
        self.mesh.write_text(OBJ)
        self.sdf_file = self.model_dir / "model.sdf"
        self.sdf_file.write_text("<sdf version='1.7'><model name='my_bot'><link name='base'/></model></sdf>")

    def test_local_model_config_and_sibling(self):
        from policydiff.description import PackageResolver, resolve_uri

        resolver = PackageResolver(self.sdf_file)
        resolved = resolve_uri("model://my_bot/meshes/arm.obj", self.sdf_file.parent, resolver)
        self.assertEqual(resolved, self.mesh.resolve())

        # Folder-name match even when model.config <name> is a human display name.
        sibling = self.root / "models" / "gripper_v2"
        (sibling / "meshes").mkdir(parents=True)
        (sibling / "model.config").write_text("<model><name>Two-Finger Gripper</name></model>")
        tip = sibling / "meshes" / "tip.obj"
        tip.write_text(OBJ)
        resolved_sib = resolve_uri("model://gripper_v2/meshes/tip.obj", self.sdf_file.parent, resolver)
        self.assertEqual(resolved_sib, tip.resolve())

    def test_explicit_packages_and_gazebo_env_vars(self):
        from policydiff.description import PackageResolver, resolve_uri

        elsewhere = self.root / "elsewhere" / "robot.sdf"
        elsewhere.parent.mkdir()
        elsewhere.write_text("<sdf version='1.7'><model name='x'><link name='a'/></model></sdf>")

        clean_env = {
            "GZ_SIM_RESOURCE_PATH": "",
            "IGN_GAZEBO_RESOURCE_PATH": "",
            "GAZEBO_MODEL_PATH": "",
        }
        with mock.patch.dict(os.environ, clean_env):
            resolver = PackageResolver(elsewhere)
            with self.assertRaisesRegex(ValueError, "GZ_SIM_RESOURCE_PATH"):
                resolve_uri("model://my_bot/meshes/arm.obj", elsewhere.parent, resolver)

            explicit_resolver = PackageResolver(elsewhere, {"my_bot": self.model_dir})
            self.assertEqual(
                resolve_uri("model://my_bot/meshes/arm.obj", elsewhere.parent, explicit_resolver),
                self.mesh.resolve(),
            )

        for var in ("GZ_SIM_RESOURCE_PATH", "IGN_GAZEBO_RESOURCE_PATH", "GAZEBO_MODEL_PATH"):
            env = dict(clean_env)
            env[var] = str(self.root / "models")
            with mock.patch.dict(os.environ, env):
                resolver = PackageResolver(elsewhere)
                self.assertEqual(
                    resolve_uri("model://my_bot/meshes/arm.obj", elsewhere.parent, resolver),
                    self.mesh.resolve(),
                )

        # Missing file inside an existing model reports Mesh not found.
        with mock.patch.dict(os.environ, {**clean_env, "GZ_SIM_RESOURCE_PATH": str(self.root / "models")}):
            resolver = PackageResolver(elsewhere)
            with self.assertRaisesRegex(ValueError, "Mesh not found"):
                resolve_uri("model://my_bot/meshes/missing.obj", elsewhere.parent, resolver)


@unittest.skipUnless(HAS["mujoco"], "requires the sim extra")
class SdfModels(unittest.TestCase):
    def test_compile_joints_poses_and_fk(self):
        import mujoco as mj
        import numpy as np

        from policydiff import load_model

        sdf = """<sdf version="1.7">
<model name="kinematic_arm">
  <plugin name="ignored" filename="libsim.so"/>
  <link name="base">
    <pose>0 0 0.5 0 0 0</pose>
    <visual name="v_base">
      <geometry><box><size>0.2 0.2 0.2</size></box></geometry>
      <material><diffuse>0.2 0.3 0.4 1</diffuse></material>
    </visual>
  </link>
  <link name="upper">
    <pose>0 0 1.0 0 0 0</pose>
    <visual name="v_upper">
      <geometry><cylinder><radius>0.04</radius><length>0.6</length></cylinder></geometry>
      <material><diffuse>0.8 0.1 0.1 1</diffuse></material>
    </visual>
  </link>
  <link name="slider">
    <pose>0 0 1.4 0 0 0</pose>
    <visual name="v_slider">
      <geometry><sphere><radius>0.05</radius></sphere></geometry>
    </visual>
  </link>
  <link name="wrist">
    <pose>0 0 1.6 0 0 0</pose>
    <visual name="v_wrist"><geometry><box><size>0.05 0.05 0.05</size></box></geometry></visual>
  </link>
  <link name="gimbal">
    <pose>0 0 1.8 0 0 0</pose>
    <visual name="v_gimbal"><geometry><box><size>0.05 0.05 0.05</size></box></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent>base</parent><child>upper</child>
    <pose>0 0 -0.3 0 0 0</pose>
    <axis><xyz>0 1 0</xyz><limit><lower>-1.5</lower><upper>1.5</upper></limit></axis>
  </joint>
  <joint name="ext" type="prismatic">
    <parent>upper</parent><child>slider</child>
    <axis><xyz>0 0 1</xyz><limit><lower>0</lower><upper>0.3</upper></limit></axis>
  </joint>
  <joint name="ball_j" type="ball">
    <parent>slider</parent><child>wrist</child>
  </joint>
  <joint name="uni_j" type="universal">
    <parent>wrist</parent><child>gimbal</child>
    <axis><xyz>1 0 0</xyz></axis>
    <axis2><xyz>0 1 0</xyz></axis2>
  </joint>
</model></sdf>"""
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "arm.sdf"
            path.write_text(sdf)
            model = load_model(path)

        # 1 hinge (shoulder) + 1 slide (ext) + 1 ball (nq=4) + 2 universal hinges -> nq = 8
        self.assertEqual(model.nq, 8)
        data = mj.MjData(model)
        mj.mj_forward(model, data)

        # Verify world geom centers at qpos = 0 match the SDF link poses!
        geom_z = sorted(round(float(p[2]), 4) for p in data.geom_xpos)
        self.assertEqual(geom_z, [0.5, 1.0, 1.4, 1.6, 1.8])

        # Rotating shoulder (+pi/2 around +Y) pivots around z=0.7 (upper at z=1.0, offset -0.3).
        # Upper center (0, 0, 1.0) is +0.3 above pivot -> rotates to (+0.3, 0, 0.7)!
        data.qpos[0] = math.pi / 2
        mj.mj_forward(model, data)
        upper_body = model.body("upper").id
        upper_geom = [i for i in range(model.ngeom) if model.geom_bodyid[i] == upper_body][0]
        np.testing.assert_allclose(data.geom_xpos[upper_geom], [0.3, 0.0, 0.7], atol=1e-6)

    def test_model_uri_mesh_and_attach_model(self):
        from policydiff import Run, attach_model, load_model

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model_dir = root / "models" / "sdf_arm"
            (model_dir / "meshes").mkdir(parents=True)
            (model_dir / "model.config").write_text(
                "<model><name>sdf_arm</name><sdf version='1.7'>model.sdf</sdf></model>"
            )
            (model_dir / "meshes" / "link.obj").write_text(OBJ)
            sdf_path = model_dir / "model.sdf"
            sdf_path.write_text("""<sdf version="1.7">
<model name="sdf_arm">
  <link name="base">
    <visual><geometry><box><size>0.1 0.1 0.1</size></box></geometry></visual>
  </link>
  <link name="arm">
    <pose>0 0 0.5 0 0 0</pose>
    <visual>
      <geometry>
        <mesh>
          <uri>model://sdf_arm/meshes/link.obj</uri>
          <scale>2 2 2</scale>
        </mesh>
      </geometry>
      <material><diffuse>0.1 0.5 0.9 1</diffuse></material>
    </visual>
  </link>
  <joint name="elbow" type="continuous">
    <parent>base</parent><child>arm</child>
    <axis><xyz>0 0 1</xyz></axis>
  </joint>
</model></sdf>""")

            model = load_model(sdf_path)
            self.assertEqual(model.nmesh, 1)
            self.assertEqual(model.joint(0).name, "elbow")

            # Also test attach_model with explicit packages dict from outside the model folder.
            copy_sdf = root / "standalone.sdf"
            copy_sdf.write_text(sdf_path.read_text())
            run = Run("A")
            for q in (0.0, 0.5):
                run.log({"elbow": q}, {"u": 0.0})
            attach_model(run, copy_sdf, [[0.0], [0.5]], packages={"sdf_arm": model_dir})
            self.assertEqual(len(run.model["meshes"]), 1)
            self.assertEqual([j["name"] for j in run.model["joints"]], ["elbow"])
            self.assertAlmostEqual(run.motion["poses"][0][2][2], 0.5, places=6)

            # xacro_args are rejected on .sdf files, and world-only .sdf files fail cleanly.
            with self.assertRaisesRegex(ValueError, "xacro"):
                load_model(sdf_path, xacro_args={"a": 1})
            world_sdf = root / "scene.sdf"
            world_sdf.write_text("<sdf version='1.7'><world name='w'/></sdf>")
            with self.assertRaisesRegex(ValueError, "world"):
                load_model(world_sdf)

    @unittest.skipUnless(
        HAS["trimesh"] and HAS["collada"], "requires the urdf extra"
    )
    def test_sdf_collada_mesh(self):
        from policydiff import Run, attach_model

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model_dir = root / "dae_bot"
            (model_dir / "meshes").mkdir(parents=True)
            (model_dir / "model.config").write_text("<model><name>dae_bot</name></model>")
            (model_dir / "meshes" / "part.dae").write_text(collada(0.001, "Y_UP"))
            sdf_path = model_dir / "model.sdf"
            sdf_path.write_text("""<sdf version="1.7">
<model name="dae_bot">
  <link name="base"/>
  <link name="arm">
    <pose>0 0 0.5 0 0 0</pose>
    <visual><geometry><mesh><uri>model://dae_bot/meshes/part.dae</uri></mesh></geometry></visual>
  </link>
  <joint name="elbow" type="continuous">
    <parent>base</parent><child>arm</child>
    <axis><xyz>0 0 1</xyz></axis>
  </joint>
</model></sdf>""")
            run = Run("A")
            for q in (0.0, 1.0):
                run.log({"elbow": q}, {"u": 0.0})
            attach_model(run, sdf_path, [[0.0], [1.0]])
            colors = sorted(tuple(g["color"]) for g in run.model["geoms"])
            self.assertEqual(colors, [(0, 0, 1, 1), (1, 0, 0, 1)])

    def test_sdf_capsule_compile_sizes_and_local_z_orientation(self):
        import mujoco as mj
        import numpy as np

        from policydiff import load_model

        fixture = Path(__file__).parent / "tests" / "fixtures" / "sdf_capsule.sdf"
        model = load_model(fixture)

        # Base has visual + collision capsule; upper_arm has tilted visual capsule;
        # forearm has collision-only capsule.
        self.assertEqual(model.ngeom, 4)
        for i in range(model.ngeom):
            self.assertEqual(int(model.geom_type[i]), int(mj.mjtGeom.mjGEOM_CAPSULE))

        by_body = {}
        for i in range(model.ngeom):
            bname = model.body(int(model.geom_bodyid[i])).name
            by_body.setdefault(bname, []).append(i)

        base_vis = [i for i in by_body["base"] if not (model.geom_contype[i] or model.geom_conaffinity[i])]
        base_col = [i for i in by_body["base"] if (model.geom_contype[i] or model.geom_conaffinity[i])]
        self.assertEqual(len(base_vis), 1)
        self.assertEqual(len(base_col), 1)
        np.testing.assert_allclose(model.geom_size[base_vis[0]], [0.06, 0.2, 0.0], atol=1e-7)
        np.testing.assert_allclose(model.geom_size[base_col[0]], [0.07, 0.21, 0.0], atol=1e-7)

        upper_i = by_body["upper_arm"][0]
        forearm_i = by_body["forearm"][0]
        np.testing.assert_allclose(model.geom_size[upper_i], [0.04, 0.15, 0.0], atol=1e-7)
        np.testing.assert_allclose(model.geom_size[forearm_i], [0.03, 0.12, 0.0], atol=1e-7)

        # Verify local-Z axis convention under rest pose and joint rotations.
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        # Base capsule is upright along +Z; upper_arm capsule is pitched +90 deg around Y -> +X;
        # forearm capsule is upright along +Z.
        np.testing.assert_allclose(
            data.geom_xmat[base_vis[0]].reshape(3, 3)[:, 2], [0.0, 0.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            data.geom_xmat[upper_i].reshape(3, 3)[:, 2], [1.0, 0.0, 0.0], atol=1e-6
        )
        np.testing.assert_allclose(data.geom_xpos[upper_i], [0.2, 0.0, 0.5], atol=1e-6)
        np.testing.assert_allclose(
            data.geom_xmat[forearm_i].reshape(3, 3)[:, 2], [0.0, 0.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(data.geom_xpos[forearm_i], [0.4, 0.0, 0.65], atol=1e-6)

        # Rotate shoulder +90 deg around +Y: upper_arm +X axis maps to -Z, center (0.2,0,0) -> (0,0,0.3).
        data.qpos[:] = [math.pi / 2, 0.0]
        mj.mj_forward(model, data)
        np.testing.assert_allclose(
            data.geom_xmat[upper_i].reshape(3, 3)[:, 2], [0.0, 0.0, -1.0], atol=1e-6
        )
        np.testing.assert_allclose(data.geom_xpos[upper_i], [0.0, 0.0, 0.3], atol=1e-6)

        # Verify SDF <capsule> matches SDF <cylinder> orientation/size/pose identically.
        def build_primitive(tag):
            return f"""<sdf version="1.9"><model name="cmp">
            <link name="base">
              <visual name="v">
                <pose>0.1 -0.2 0.3 0.4 0.5 -0.6</pose>
                <geometry><{tag}><radius>0.05</radius><length>0.4</length></{tag}></geometry>
              </visual>
            </link></model></sdf>"""

        with tempfile.TemporaryDirectory() as root:
            cap_path = Path(root) / "cap.sdf"
            cyl_path = Path(root) / "cyl.sdf"
            cap_path.write_text(build_primitive("capsule"))
            cyl_path.write_text(build_primitive("cylinder"))
            m_cap = load_model(cap_path)
            m_cyl = load_model(cyl_path)
            d_cap, d_cyl = mj.MjData(m_cap), mj.MjData(m_cyl)
            mj.mj_forward(m_cap, d_cap)
            mj.mj_forward(m_cyl, d_cyl)
            np.testing.assert_allclose(m_cap.geom_size[0], m_cyl.geom_size[0], atol=1e-7)
            np.testing.assert_allclose(m_cap.geom_pos[0], m_cyl.geom_pos[0], atol=1e-7)
            np.testing.assert_allclose(m_cap.geom_quat[0], m_cyl.geom_quat[0], atol=1e-7)
            np.testing.assert_allclose(d_cap.geom_xmat[0], d_cyl.geom_xmat[0], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
