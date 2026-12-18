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
        result = doctor(
            SimpleNamespace(
                input=trace,
                second=None,
                deployment=dep,
                robot=bad,
                allow_torchscript=False,
            )
        )
        robot_issues = [i for i in result["issues"] if i["code"] == "invalid_robot"]
        self.assertEqual(len(robot_issues), 1)
        self.assertRegex(robot_issues[0]["message"], "missing name")
        # Earlier deployment diagnostics survive a bad URDF.
        self.assertIn("Configuration parsed", result["checks"])

        # doctor --robot and --model binding agree on the required state columns.
        other = Run("A")
        for q in (0.5, 1.0):
            other.log({"finger": q}, {"u": 0.0})
        unbound = self.root / "finger_only.json"
        save_run(unbound, other, dt=0.01)
        with self.assertRaisesRegex(ValueError, r"Check \['shoulder'\]") as bind_error:
            bind_recordings(json.loads(unbound.read_text()), urdf)
        result = doctor(
            SimpleNamespace(
                input=unbound,
                second=None,
                deployment=dep,
                robot=urdf,
                allow_torchscript=False,
            )
        )
        state_issues = [
            i for i in result["issues"] if i["code"] == "robot_state_joint_mismatch"
        ]
        self.assertEqual(len(state_issues), 1)
        self.assertEqual(state_issues[0]["message"], str(bind_error.exception))

    def test_geometry_issues_match_viewer_mesh_and_joint_checks(self):
        from policydiff.geometry import geometry_issues

        urdf = self.root / "mesh.urdf"
        (self.root / "shape.obj").write_text(
            "v 0 0 0\nv 0 1 0\nv 0 0 1\nv 1 0 0\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
        )
        urdf.write_text("""<robot name="r"><link name="base"/><link name="arm">
        <visual><geometry><mesh filename="shape.obj"/></geometry></visual></link>
        <joint name="elbow" type="continuous"><parent link="base"/>
        <child link="arm"/><axis xyz="0 0 1"/></joint></robot>""")
        run = Run("A")
        for q in (0.0, 1.0):
            run.log({"elbow": q}, {"elbow": 0.0})
        attach_model(run, urdf, [[0.0], [1.0]], action_unit="rad")
        path = self.root / "mesh.json"
        save_run(path, run, dt=0.01)
        ep = json.loads(path.read_text())[0]
        self.assertEqual(geometry_issues(ep), [])
        key = ep["model"]["geoms"][0]["mesh"]

        def codes(mutate):
            bad = copy.deepcopy(ep)
            mutate(bad)
            return [i.code for i in geometry_issues(bad)]

        for mutate in (
            lambda e: e["model"]["meshes"][key]["faces"].append(10**6),
            lambda e: e["model"]["meshes"][key]["vertices"].pop(),
            lambda e: e["model"]["meshes"][key]["vertices"].__setitem__(0, "x"),
            lambda e: e["model"]["meshes"].__setitem__("extra", {"vertices": []}),
        ):
            self.assertIn("geometry_invalid_mesh", codes(mutate))
        self.assertIn(
            "geometry_invalid_joint",
            codes(lambda e: e["model"]["joints"][0].__setitem__("name", 3)),
        )
        self.assertIn(
            "geometry_action_joint_mismatch",
            codes(lambda e: e["model"]["joints"][0].__setitem__("name", "wrist")),
        )
        # Without an action unit, joint names need not match action columns.
        self.assertEqual(
            codes(
                lambda e: (
                    e["model"].__setitem__("actionUnit", None),
                    e["model"]["joints"][0].__setitem__("name", "wrist"),
                )
            ),
            [],
        )

    def test_invalid_urdf_mimics_and_names_rejected_consistently(self):
        from types import SimpleNamespace

        from policydiff import load_model
        from policydiff.diff import doctor

        run = Run("A")
        for q in (0.0, 1.0):
            run.log({"shoulder": q}, {"u": 0.0})
        trace = self.root / "t.json"
        save_run(trace, run, dt=0.01)
        dep = self.root / "deployment.json"
        dep.write_text('{"joint_names": ["shoulder"], "action_dim": 1}')
        head = """<robot name="r"><link name="base"/><link name="arm"/><link name="tip"/>
        <joint name="shoulder" type="continuous"><parent link="base"/>
        <child link="arm"/><axis xyz="0 0 1"/></joint>"""
        cases = {
            "unnamed_mimic": (
                '<joint type="continuous"><parent link="arm"/><child link="tip"/>'
                '<mimic joint="shoulder"/></joint>',
                "missing name",
            ),
            "unnamed_fixed": (
                '<joint type="fixed"><parent link="arm"/><child link="tip"/></joint>',
                "missing name",
            ),
            "no_target": (
                '<joint name="f" type="continuous"><parent link="arm"/>'
                '<child link="tip"/><mimic/></joint>',
                "missing its joint",
            ),
            "unknown_target": (
                '<joint name="f" type="continuous"><parent link="arm"/>'
                '<child link="tip"/><mimic joint="zzz"/></joint>',
                "unknown or non-movable",
            ),
            "cycle": (
                '<joint name="f" type="continuous"><parent link="arm"/>'
                '<child link="tip"/><mimic joint="g"/></joint>'
                '<link name="end"/><joint name="g" type="continuous">'
                '<parent link="tip"/><child link="end"/><mimic joint="f"/></joint>',
                "Cyclic",
            ),
        }
        for name, (tail, message) in cases.items():
            with self.subTest(name):
                urdf = self.root / f"{name}.urdf"
                urdf.write_text(head + tail + "</robot>")
                with self.assertRaisesRegex(ValueError, message):
                    load_model(urdf)
                result = doctor(
                    SimpleNamespace(
                        input=trace,
                        second=None,
                        deployment=dep,
                        robot=urdf,
                        allow_torchscript=False,
                    )
                )
                robot_issues = [
                    i for i in result["issues"] if i["code"] == "invalid_robot"
                ]
                self.assertEqual(len(robot_issues), 1)
                self.assertRegex(robot_issues[0]["message"], message)
                self.assertIn(robot_issues[0]["message"], result["errors"])

    def test_cli_model_rejects_malformed_urdf_cleanly(self):
        import contextlib
        import io
        from unittest.mock import patch

        from policydiff.cli import main

        trace = self.root / "pair.json"
        save(trace, self.a, self.b, dt=0.01)
        broken = self.root / "broken.urdf"
        broken.write_text("<robot name='r'><link)")
        out = self.root / "out"
        for argv in (
            ["export", out / "a.html", "--file", trace],
            ["export-site", out / "site", trace],
            ["serve", trace, "--no-browser"],
        ):
            with self.subTest(argv[0]):
                stderr = io.StringIO()
                with (
                    patch("sys.argv", ["policydiff", *map(str, argv), "--model", str(broken)]),
                    patch("policydiff.cli.serve") as serve,
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exit_,
                ):
                    main()
                self.assertEqual(exit_.exception.code, 2)
                self.assertIn("Malformed URDF XML", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                serve.assert_not_called()

    def test_sdf_capsule_attach_save_and_bind(self):
        import math

        from policydiff.geometry import bind_recordings, check_geometry, geometry_issues

        fixture = Path(__file__).parent / "tests" / "fixtures" / "sdf_capsule.sdf"
        poses = [[0.0, 0.0], [math.pi / 2, 0.0], [0.0, math.pi / 2]]
        run_a, run_b = Run("A"), Run("B")
        for run in (run_a, run_b):
            for shoulder, elbow in poses:
                run.log({"shoulder": shoulder, "elbow": elbow}, {"u": 0.0})

        for run in (run_a, run_b):
            attach_model(run, fixture, poses)

        geoms = run_a.model["geoms"]
        # One visual capsule on base (preferred over base collision), one tilted visual
        # capsule on upper_arm, and one collision-only capsule on forearm.
        self.assertEqual(len(geoms), 3)
        self.assertEqual([g["kind"] for g in geoms], ["capsule", "capsule", "capsule"])

        # Base visual capsule: radius=0.06, half-length=0.2, upright (+Z), blue diffuse.
        base_g, upper_g, forearm_g = geoms
        self.assertEqual([round(v, 6) for v in base_g["size"]], [0.06, 0.2, 0.0])
        self.assertEqual([round(v, 6) for v in base_g["pos"]], [0.0, 0.0, 0.25])
        self.assertEqual([round(v, 6) for v in base_g["quat"]], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual([round(v, 6) for v in base_g["color"]], [0.2, 0.5, 0.8, 1.0])

        # Upper arm visual capsule: radius=0.04, half-length=0.15, rotated +90 deg around Y.
        self.assertEqual([round(v, 6) for v in upper_g["size"]], [0.04, 0.15, 0.0])
        self.assertEqual([round(v, 6) for v in upper_g["pos"]], [0.2, 0.0, 0.0])
        s = round(math.sqrt(0.5), 6)
        self.assertEqual([round(v, 6) for v in upper_g["quat"]], [s, 0.0, s, 0.0])
        self.assertEqual([round(v, 6) for v in upper_g["color"]], [0.9, 0.3, 0.2, 1.0])

        # Forearm collision-only capsule exported with radius=0.03, half-length=0.12.
        self.assertEqual([round(v, 6) for v in forearm_g["size"]], [0.03, 0.12, 0.0])
        self.assertEqual([round(v, 6) for v in forearm_g["pos"]], [0.0, 0.0, 0.15])
        self.assertEqual([round(v, 6) for v in forearm_g["quat"]], [1.0, 0.0, 0.0, 0.0])

        # Verify joint list, saved episode schema, and geometry validation.
        self.assertEqual([j["name"] for j in run_a.model["joints"]], ["shoulder", "elbow"])
        pair_path = self.root / "capsule_pair.json"
        save(pair_path, run_a, run_b, dt=0.02)
        ep = json.loads(pair_path.read_text())[0]
        self.assertEqual(geometry_issues(ep), [])
        check_geometry(ep)

        # Also verify bind_recordings binds the SDF capsule model by joint name.
        plain_a, plain_b = Run("A"), Run("B")
        for run in (plain_a, plain_b):
            for shoulder, elbow in poses:
                run.log({"shoulder": shoulder, "elbow": elbow}, {"u": 0.0})
        plain_path = self.root / "plain_capsule.json"
        save(plain_path, plain_a, plain_b, dt=0.02)
        bound = bind_recordings(json.loads(plain_path.read_text()), fixture)
        self.assertEqual([g["kind"] for g in bound[0]["model"]["geoms"]], ["capsule", "capsule", "capsule"])
        self.assertEqual(bound[0]["runs"][0]["motion"]["qpos"], poses)
        check_geometry(bound[0])
