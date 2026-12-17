"""Model export and alignment tests."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from policydiff import Run, attach_model, save, save_run
from policydiff.artifacts import paired


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires sim extra")
class Geometry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model.xml"
        self.model.write_text("""<mujoco><worldbody><body>
        <joint name="elbow" axis="0 0 1"/><geom type="box" size=".05 .02 .02"/>
        <body pos="1 0 0"><joint type="slide" name="rail" axis="1 0 0"/>
        <geom type="sphere" size=".1"/></body></body></worldbody></mujoco>""")
        self.a, self.b = Run("A"), Run("B")
        self.poses = [[0, 0], [1.57079632679, 0.25]]
        for run in (self.a, self.b):
            for q, x in self.poses:
                run.log({"elbow": q, "rail": x}, {"u": 0})

    def test_fk_and_pairing(self):
        for r in (self.a, self.b):
            attach_model(r, self.model, self.poses)
        self.assertEqual([j["unit"] for j in self.a.model["joints"]], ["rad", "m"])
        self.assertAlmostEqual(self.a.motion["poses"][1][2][1], 1.25)
        path = self.root / "pair.json"
        save(path, self.a, self.b, dt=0.01)
        ep = json.loads(path.read_text())[0]
        self.assertEqual(len(ep["model"]["geoms"]), 2)
        self.assertNotIn("model", ep["runs"][1])
        left, right = self.root / "a.json", self.root / "b.json"
        save_run(left, self.a, dt=0.01)
        self.b.model["geoms"][0]["size"][0] = 0.09
        save_run(right, self.b, dt=0.01)
        with self.assertRaises(ValueError):
            paired([left, right])
        with self.assertRaises(ValueError):
            save(path, self.a, self.b, dt=0.01)

    def test_urdf_visual_mesh(self):
        (self.root / "shape.obj").write_text(
            "v 0 0 0\nv 0 1 0\nv 0 0 1\nv 1 0 0\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
        )
        urdf = self.root / "test.urdf"
        urdf.write_text("""<robot name="arm"><link name="base"/><link name="wrist">
        <visual><geometry><mesh filename="shape.obj"/></geometry></visual>
        <collision><geometry><sphere radius=".1"/></geometry></collision></link>
        <joint name="hinge" type="continuous"><parent link="base"/><child link="wrist"/>
        <axis xyz="0 1 0"/></joint></robot>""")
        attach_model(self.a, urdf, [[0], [1]])
        self.assertEqual([g["kind"] for g in self.a.model["geoms"]], ["mesh"])
        self.assertEqual(len(self.a.model["meshes"]["0"]["faces"]), 12)

    def test_named_binding(self):
        from policydiff.geometry import bind_recordings, check_geometry

        path = self.root / "runs.json"
        save(path, self.a, self.b, dt=0.01)
        ep = json.loads(path.read_text())[0]
        ep["signals"][0].reverse()
        for r in ep["runs"]:
            for f in r["frames"]:
                f[1], f[2] = f[2], f[1]
        bind_recordings([ep], self.model)
        self.assertEqual(ep["runs"][0]["motion"]["qpos"], self.poses)
        check_geometry(ep)
        ep["model"]["parents"][1] = 1
        with self.assertRaises(ValueError):
            check_geometry(ep)
        ep["signals"][0][0] = "unknown"
        with self.assertRaises(ValueError):
            bind_recordings([ep], self.model)

    def test_invalid_input(self):
        for poses in [[[0, 0]], [[0, 0], [1, float("nan")]], [[1], [2]]]:
            with self.assertRaises(ValueError):
                attach_model(self.a, self.model, poses)
        with self.assertRaises(ValueError):
            attach_model(self.a, self.model, self.poses, action_unit="rad")
        with self.assertRaises(ValueError):
            attach_model(self.a, self.model, self.poses, groups=[4])

    def test_geometry_issues_validate_geom_fields_and_meshes(self):
        from policydiff.geometry import check_geometry, geometry_issues

        for r in (self.a, self.b):
            attach_model(r, self.model, self.poses)
        path = self.root / "pair.json"
        save(path, self.a, self.b, dt=0.01)
        ep = json.loads(path.read_text())[0]
        check_geometry(ep)

        missing_field = copy.deepcopy(ep)
        missing_field["model"]["geoms"][0].pop("pos")
        self.assertIn(
            "geometry_invalid_geom",
            [i.code for i in geometry_issues(missing_field)],
        )
        with self.assertRaises(ValueError):
            check_geometry(missing_field)

        dangling = copy.deepcopy(ep)
        dangling["model"]["geoms"][0]["kind"] = "mesh"
        dangling["model"]["geoms"][0]["mesh"] = "missing"
        self.assertIn(
            "geometry_invalid_geom",
            [i.code for i in geometry_issues(dangling)],
        )
        with self.assertRaises(ValueError):
            check_geometry(dangling)

        bad_kind = copy.deepcopy(ep)
        bad_kind["model"]["geoms"][0]["kind"] = "cone"
        with self.assertRaises(ValueError):
            check_geometry(bad_kind)

    def test_transparent_visual_falls_back_to_collision(self):
        urdf = self.root / "transparent.urdf"
        urdf.write_text("""<robot name="r"><link name="base"/><link name="arm">
        <visual><geometry><box size=".2 .2 .2"/></geometry>
        <material name="clear"><color rgba="1 0 0 0"/></material></visual>
        <collision><geometry><box size=".1 .1 .1"/></geometry></collision>
        </link><joint name="elbow" type="continuous"><parent link="base"/>
        <child link="arm"/><axis xyz="0 0 1"/></joint></robot>""")
        run = Run("A")
        for q in (0.0, 1.0):
            run.log({"elbow": q}, {"u": 0.0})
        attach_model(run, urdf, [[0.0], [1.0]])
        self.assertEqual([g["kind"] for g in run.model["geoms"]], ["box"])
        self.assertGreater(run.model["geoms"][0]["color"][3], 0)

    def test_mimic_joint_binding_and_doctor(self):
        from types import SimpleNamespace

        from policydiff.diff import doctor
        from policydiff.geometry import bind_recordings

        urdf = self.root / "mimic.urdf"
        urdf.write_text("""<robot name="r"><link name="base"/><link name="arm">
        <visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
        <link name="tip"/><joint name="shoulder" type="continuous">
        <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/></joint>
        <joint name="finger" type="continuous"><parent link="arm"/>
        <child link="tip"/><axis xyz="0 0 1"/>
        <mimic joint="shoulder" multiplier="2" offset="0.25"/></joint></robot>""")
        run = Run("A")
        for q in (0.5, 1.0):
            run.log({"shoulder": q}, {"u": 0.0})
        trace = self.root / "mimic.json"
        save_run(trace, run, dt=0.01)
        data = json.loads(trace.read_text())
        bind_recordings(data, urdf)
        self.assertEqual(
            [j["name"] for j in data[0]["model"]["joints"]], ["shoulder"]
        )
        self.assertEqual(
            data[0]["runs"][0]["motion"]["qpos"], [[0.5, 1.25], [1.0, 2.25]]
        )

        dep = self.root / "deployment.json"
        dep.write_text('{"joint_names": ["shoulder"], "action_dim": 1}')
        result = doctor(
            SimpleNamespace(
                input=trace,
                second=None,
                deployment=dep,
                robot=urdf,
                allow_torchscript=False,
            )
        )
        self.assertEqual(result["errors"], [])

        bad = self.root / "unnamed.urdf"
        bad.write_text("""<robot name="r"><link name="base"/><link name="arm"/>
        <joint type="continuous"><parent link="base"/><child link="arm"/>
        <axis xyz="0 0 1"/></joint></robot>""")
        with self.assertRaisesRegex(ValueError, "missing name"):
            doctor(
                SimpleNamespace(
                    input=trace,
                    second=None,
                    deployment=dep,
                    robot=bad,
                    allow_torchscript=False,
                )
            )
