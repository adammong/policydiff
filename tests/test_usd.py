"""OpenUSD / Isaac Sim robot description loading (pxr + stdlib .usda fallback)."""

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

FIXTURE = Path(__file__).parent / "fixtures" / "arm.usda"
HAS = {m: importlib.util.find_spec(m) is not None for m in ("mujoco", "pxr")}


def _floats(text):
    return [float(x) for x in text.split()]


def _pair_json(joints, steps=12, dt=0.05):
    frames_a = []
    frames_b = []
    for i in range(steps):
        t = i * dt
        s_a = [round(0.4 * math.sin(t + k * 0.5), 5) for k in range(len(joints))]
        s_b = [round(v + 0.15 * math.sin(1.7 * t + k), 5) for k, v in enumerate(s_a)]
        u_a = [round(0.2 * math.cos(t + k), 5) for k in range(len(joints))]
        u_b = [round(u + 0.05, 5) for u in u_a]
        frames_a.append([round(0.1 * i, 4), *s_a, *u_a, None])
        frames_b.append([round(0.08 * i, 4), *s_b, *u_b, None])
    return [
        {
            "task": "USD Arm Reach",
            "seed": 7,
            "dt": dt,
            "signals": [list(joints), [f"{j}_cmd" for j in joints]],
            "runs": [
                {"name": "Baseline", "source": "Test", "outcome": "Success", "score": 1.2, "frames": frames_a},
                {"name": "Candidate", "source": "Test", "outcome": "Time limit", "score": 0.9, "frames": frames_b},
            ],
        }
    ]


class UsdPureUnitTests(unittest.TestCase):
    def assertVecAlmostEqual(self, actual, expected, places=5):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=places)

    def test_is_usd_extensions(self):
        from policydiff.description import is_usd as desc_is_usd
        from policydiff.usd_description import is_usd

        for ok in ("robot.usd", "robot.usda", "robot.usdc", "ARM.USDA", "sub/bot.Usd"):
            self.assertTrue(is_usd(ok), ok)
            self.assertTrue(desc_is_usd(ok), ok)
        for bad in ("robot.urdf", "robot.sdf", "robot.xml", "robot.usda.bak", "robot.obj"):
            self.assertFalse(is_usd(bad), bad)
            self.assertFalse(desc_is_usd(bad), bad)

    def test_usda_fallback_parses_arm_fixture(self):
        from policydiff.usd_description import usd_to_urdf

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, {"pxr": None}):
                urdf_xml = usd_to_urdf(FIXTURE, scratch=Path(tmp))
            robot = ET.fromstring(urdf_xml)
            self.assertEqual(robot.tag, "robot")
            self.assertEqual(robot.get("name"), "Arm")

            links = {el.get("name"): el for el in robot.findall("link")}
            self.assertEqual(
                set(links),
                {"base_link", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_link"},
            )
            joints = {el.get("name"): el for el in robot.findall("joint")}
            self.assertEqual(
                list(joints),
                ["shoulder_yaw", "shoulder_pitch", "elbow_pitch", "wrist_roll"],
            )
            # Degree -> radian limit conversion on revolute joints
            expected_deg = {
                "shoulder_yaw": (-180.0, 180.0),
                "shoulder_pitch": (-110.0, 110.0),
                "elbow_pitch": (-135.0, 135.0),
                "wrist_roll": (-180.0, 180.0),
            }
            for jname, (lo_deg, hi_deg) in expected_deg.items():
                lim = joints[jname].find("limit")
                self.assertIsNotNone(lim)
                self.assertAlmostEqual(float(lim.get("lower")), math.radians(lo_deg), places=5)
                self.assertAlmostEqual(float(lim.get("upper")), math.radians(hi_deg), places=5)

            # Check triangulated fairing mesh OBJ exists with 14 triangles (5 quads + 4 tris)
            fairing = links["forearm_link"].find("visual[@name='forearm_fairing']/geometry/mesh")
            self.assertIsNotNone(fairing)
            obj_path = Path(fairing.get("filename"))
            self.assertTrue(obj_path.is_file())
            faces = [line for line in obj_path.read_text().splitlines() if line.startswith("f ")]
            self.assertEqual(len(faces), 14)

            # Verify displayColor preserved
            color = links["upper_arm_link"].find("visual[@name='upper_beam']/material/color")
            self.assertVecAlmostEqual(_floats(color.get("rgba")), [0.20, 0.50, 0.90, 1.0], places=4)

    def test_shapes_joints_limits_and_transforms_without_pxr(self):
        from policydiff.usd_description import usd_to_urdf

        usda = """#usda 1.0
(
    defaultPrim = "ShapesBot"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "ShapesBot" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        customData = {
            string author = "test"
        }
    )
    {
        def Cube "box_vis"
        {
            double size = 0.5
            double3 xformOp:translate = (0.1, 0.2, 0.3)
            float3 xformOp:rotateXYZ = (0, 0, 90)
            float3 xformOp:scale = (2, 1, 0.5)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
            color3f[] primvars:displayColor = [(1, 0, 0)]
            float[] primvars:displayOpacity = [0.75]
        }
        def Sphere "sph_vis"
        {
            double radius = 0.2
            quatf xformOp:orient = (0.7071068, 0, 0, 0.7071068)
            uniform token[] xformOpOrder = ["xformOp:orient"]
        }
        def Cylinder "cyl_vis"
        {
            token axis = "X"
            double radius = 0.05
            double height = 0.4
        }
        def Capsule "cap_vis"
        {
            token axis = "Y"
            double radius = 0.04
            double height = 0.3
        }
        def Mesh "quad_and_tri"
        {
            point3f[] points = [(0,0,0), (0.2,0,0), (0.2,0.2,0), (0,0.2,0), (0.1,0.1,0.2)]
            int[] faceVertexCounts = [4, 3]
            int[] faceVertexIndices = [0,1,2,3, 0,1,4]
        }
    }

    def Xform "slider" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Xform "tip" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0.7)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Xform "spinner" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0.9)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def PhysicsPrismaticJoint "lift"
    {
        rel physics:body0 = </ShapesBot/base>
        rel physics:body1 = </ShapesBot/slider>
        token physics:axis = "Z"
        point3f physics:localPos0 = (0, 0, 0.5)
        float physics:lowerLimit = -0.25
        float physics:upperLimit = 0.75
    }

    def PhysicsFixedJoint "mount"
    {
        rel physics:body0 = </ShapesBot/slider>
        rel physics:body1 = </ShapesBot/tip>
        point3f physics:localPos0 = (0, 0, 0.2)
    }

    def PhysicsRevoluteJoint "spin"
    {
        rel physics:body0 = </ShapesBot/tip>
        rel physics:body1 = </ShapesBot/spinner>
        token physics:axis = "Z"
        point3f physics:localPos0 = (0, 0, 0.2)
        float physics:lowerLimit = -45
        float physics:upperLimit = 90
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shapes.usda"
            p.write_text(usda, encoding="utf8")
            with mock.patch.dict(sys.modules, {"pxr": None}):
                robot = ET.fromstring(usd_to_urdf(p, scratch=Path(tmp)))

            base = robot.find("link[@name='base']")
            box = base.find("visual[@name='box_vis']")
            self.assertVecAlmostEqual(_floats(box.find("origin").get("xyz")), [0.1, 0.2, 0.3])
            self.assertVecAlmostEqual(_floats(box.find("origin").get("rpy")), [0.0, 0.0, math.pi / 2])
            self.assertVecAlmostEqual(_floats(box.find("geometry/box").get("size")), [1.0, 0.5, 0.25])
            self.assertVecAlmostEqual(_floats(box.find("material/color").get("rgba")), [1.0, 0.0, 0.0, 0.75])

            sph = base.find("visual[@name='sph_vis']")
            self.assertAlmostEqual(float(sph.find("geometry/sphere").get("radius")), 0.2)
            self.assertVecAlmostEqual(_floats(sph.find("origin").get("rpy")), [0.0, 0.0, math.pi / 2], places=4)

            cyl = base.find("visual[@name='cyl_vis']")
            self.assertAlmostEqual(float(cyl.find("geometry/cylinder").get("radius")), 0.05)
            self.assertAlmostEqual(float(cyl.find("geometry/cylinder").get("length")), 0.4)
            self.assertVecAlmostEqual(_floats(cyl.find("origin").get("rpy")), [0.0, math.pi / 2, 0.0])

            cap = base.find("visual[@name='cap_vis']")
            self.assertAlmostEqual(float(cap.find("geometry/capsule").get("radius")), 0.04)
            self.assertAlmostEqual(float(cap.find("geometry/capsule").get("length")), 0.3)
            self.assertVecAlmostEqual(_floats(cap.find("origin").get("rpy")), [-math.pi / 2, 0.0, 0.0])

            mesh = base.find("visual[@name='quad_and_tri']/geometry/mesh")
            obj_faces = [
                line for line in Path(mesh.get("filename")).read_text().splitlines() if line.startswith("f ")
            ]
            # 1 quad -> 2 triangles + 1 triangle = 3 triangles
            self.assertEqual(len(obj_faces), 3)

            lift = robot.find("joint[@name='lift']")
            self.assertEqual(lift.get("type"), "prismatic")
            self.assertAlmostEqual(float(lift.find("limit").get("lower")), -0.25)
            self.assertAlmostEqual(float(lift.find("limit").get("upper")), 0.75)

            mount = robot.find("joint[@name='mount']")
            self.assertEqual(mount.get("type"), "fixed")

            spin = robot.find("joint[@name='spin']")
            self.assertEqual(spin.get("type"), "revolute")
            self.assertAlmostEqual(float(spin.find("limit").get("lower")), math.radians(-45.0), places=5)
            self.assertAlmostEqual(float(spin.find("limit").get("upper")), math.radians(90.0), places=5)

    def test_binary_usdc_without_pxr_raises_clear_install_error(self):
        from policydiff.usd_description import usd_to_urdf

        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "robot.usdc"
            fake.write_bytes(b"PXR-USDC\x00\x00\x00\x00dummy")
            with mock.patch.dict(sys.modules, {"pxr": None}):
                with self.assertRaisesRegex(ImportError, r"pip install 'policydiff\[usd\]'"):
                    usd_to_urdf(fake)

    def test_missing_file_raises_value_error(self):
        from policydiff.usd_description import usd_to_urdf

        with self.assertRaisesRegex(ValueError, "Missing USD"):
            usd_to_urdf("/nonexistent/robot.usda")


@unittest.skipUnless(HAS["mujoco"] and HAS["pxr"], "requires mujoco and usd-core")
class UsdPxrIntegrationTests(unittest.TestCase):
    def test_load_model_arm_fixture_and_fallback_parity(self):
        import numpy as np
        from policydiff.description import load_model

        model_pxr = load_model(FIXTURE)
        with mock.patch.dict(sys.modules, {"pxr": None}):
            model_fb = load_model(FIXTURE)

        self.assertEqual(model_pxr.njnt, 4)
        self.assertEqual(model_fb.njnt, 4)
        names_pxr = [model_pxr.joint(i).name for i in range(model_pxr.njnt)]
        names_fb = [model_fb.joint(i).name for i in range(model_fb.njnt)]
        self.assertEqual(names_pxr, ["shoulder_yaw", "shoulder_pitch", "elbow_pitch", "wrist_roll"])
        self.assertEqual(names_pxr, names_fb)

        np.testing.assert_allclose(model_pxr.jnt_range, model_fb.jnt_range, atol=1e-5)
        np.testing.assert_allclose(model_pxr.body_pos, model_fb.body_pos, atol=1e-5)
        np.testing.assert_allclose(model_pxr.jnt_axis, model_fb.jnt_axis, atol=1e-5)
        self.assertEqual(model_pxr.nmesh, 1)
        self.assertEqual(model_fb.nmesh, 1)
        self.assertEqual(model_pxr.ngeom, model_fb.ngeom)
        np.testing.assert_allclose(model_pxr.geom_pos, model_fb.geom_pos, atol=1e-5)
        np.testing.assert_allclose(model_pxr.geom_quat, model_fb.geom_quat, atol=1e-5)
        np.testing.assert_allclose(model_pxr.geom_size, model_fb.geom_size, atol=1e-5)
        np.testing.assert_allclose(model_pxr.geom_rgba, model_fb.geom_rgba, atol=1e-4)

    def test_binary_usdc_and_usd_round_trip(self):
        from pxr import Usd
        from policydiff.description import load_model

        with tempfile.TemporaryDirectory() as tmp:
            for ext in (".usdc", ".usd"):
                out = Path(tmp) / f"arm{ext}"
                stage = Usd.Stage.Open(str(FIXTURE))
                stage.GetRootLayer().Export(str(out))
                self.assertTrue(out.read_bytes().startswith(b"PXR-USDC"))
                model = load_model(out)
                self.assertEqual(model.njnt, 4)
                self.assertEqual(model.nmesh, 1)

    def test_attach_bind_validate_and_cli_export(self):
        from policydiff import Run, attach_model
        from policydiff.artifacts import check
        from policydiff.geometry import bind_recordings

        joints = ["shoulder_yaw", "shoulder_pitch", "elbow_pitch", "wrist_roll"]
        run = Run("Baseline")
        for i in range(6):
            vals = {j: 0.2 * math.sin(i * 0.3 + k) for k, j in enumerate(joints)}
            run.log(vals, {f"{j}_cmd": 0.1 for j in joints})
        attach_model(run, FIXTURE, [[0.1 * k for k in range(4)] for _ in range(6)])
        self.assertEqual(len(run.model["joints"]), 4)
        self.assertEqual(len(run.model["meshes"]), 1)

        episodes = _pair_json(joints)
        bound = bind_recordings(episodes, FIXTURE)
        issues = [i for i in check(bound) if i.severity == "error"]
        self.assertEqual(issues, [])

        with tempfile.TemporaryDirectory() as tmp:
            pair_path = Path(tmp) / "pair.json"
            html_path = Path(tmp) / "out.html"
            pair_path.write_text(json.dumps(_pair_json(joints)), encoding="utf8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "export",
                    str(html_path),
                    "--file",
                    str(pair_path),
                    "--model",
                    str(FIXTURE),
                    "--no-demos",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            html = html_path.read_text(encoding="utf8")
            self.assertIn("shoulder_yaw", html)
            self.assertIn('"meshes":', html)
            self.assertIn('"vertices":', html)

    def test_prismatic_fixed_and_spherical_with_pxr(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        from policydiff.description import load_model

        with tempfile.TemporaryDirectory() as tmp:
            usd_path = Path(tmp) / "mixed.usdc"
            stage = Usd.Stage.CreateNew(str(usd_path))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            root = UsdGeom.Xform.Define(stage, "/Bot")
            UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

            base = UsdGeom.Xform.Define(stage, "/Bot/base")
            UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
            box = UsdGeom.Cube.Define(stage, "/Bot/base/box")
            box.CreateSizeAttr(0.2)
            box.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.7, 0.3)])

            slide = UsdGeom.Xform.Define(stage, "/Bot/slide")
            UsdPhysics.RigidBodyAPI.Apply(slide.GetPrim())
            slide.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.3))
            cap = UsdGeom.Capsule.Define(stage, "/Bot/slide/cap")
            cap.CreateRadiusAttr(0.05)
            cap.CreateHeightAttr(0.25)

            j_p = UsdPhysics.PrismaticJoint.Define(stage, "/Bot/j_slide")
            j_p.CreateBody0Rel().SetTargets([base.GetPath()])
            j_p.CreateBody1Rel().SetTargets([slide.GetPath()])
            j_p.CreateAxisAttr("Z")
            j_p.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.3))
            j_p.CreateLowerLimitAttr(-0.1)
            j_p.CreateUpperLimitAttr(0.5)

            end = UsdGeom.Xform.Define(stage, "/Bot/end")
            UsdPhysics.RigidBodyAPI.Apply(end.GetPrim())
            end.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.5))
            j_f = UsdPhysics.FixedJoint.Define(stage, "/Bot/j_fix")
            j_f.CreateBody0Rel().SetTargets([slide.GetPath()])
            j_f.CreateBody1Rel().SetTargets([end.GetPath()])
            j_f.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.2))

            stage.GetRootLayer().Save()
            model = load_model(usd_path)
            self.assertEqual(model.njnt, 1)
            self.assertEqual(model.joint(0).name, "j_slide")
            self.assertAlmostEqual(float(model.jnt_range[0][0]), -0.1, places=5)
            self.assertAlmostEqual(float(model.jnt_range[0][1]), 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
