"""Both robots of a pair in one MuJoCo scene."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from policydiff import video

READY = all(importlib.util.find_spec(m) for m in ("av", "mujoco", "numpy", "PIL"))
SIZE = (320, 180)


def box(body, x=0.0, size=0.1, colour=(0.5, 0.5, 0.5, 1)):
    return {"body": body, "kind": "box", "size": [size] * 3, "pos": [x, 0, 0], "quat": [1, 0, 0, 0], "color": list(colour)}


def pair(a=(-0.5, -0.5, -0.5), b=(0.5, 0.5, 0.5), prop=((0, 0, 0), (0, 0, 0))):
    """A robot of one box at the given x in each frame, and a prop beside it."""
    def run(name, xs, ys):
        poses = [[[0, 0, 0, 1, 0, 0, 0], [x, 0, 0.3, 1, 0, 0, 0], [0, 1.5 + y, 0.1, 1, 0, 0, 0]] for x, y in zip(xs, ys)]
        return {"name": name, "source": "T", "outcome": "Recorded", "score": 0, "frames": [[0, x, 0, None] for x in xs],
                "motion": {"poses": poses, "qpos": [[x] for x in xs]}}

    ys = [list(p) + [p[-1]] * 9 for p in prop]
    return {"format": 1, "task": "T", "seed": 0, "dt": 0.1, "signals": [["x"], ["u"]],
            "model": {"bodies": 3, "parents": [0, 0, 0], "geoms": [box(1, size=0.2), box(2, colour=(0, 1, 0, 1))], "meshes": {},
                      "joints": [{"name": "x", "body": 1, "unit": "m", "column": 0}]},
            "runs": [run("Alpha", a, ys[0]), run("π0.5", b, ys[1])]}


class Bodies(unittest.TestCase):
    def test_what_belongs_to_the_robot(self):
        model = {"bodies": 6, "parents": [0, 0, 1, 2, 0, 4], "joints": [{"body": 2}]}
        self.assertEqual(video.robot_bodies(model), {1, 2, 3})  # its base, itself and its hand; not the table with its cup
        self.assertEqual(video.robot_bodies({"bodies": 3}), {1, 2})  # nothing says, so everything

    def test_missing_packages_are_named(self):
        with mock.patch.dict("sys.modules", {"av": None}), self.assertRaisesRegex(ImportError, r"pip install '\.\[overlay\]'"):
            video.Overlay(pair())


@unittest.skipUnless(READY, "needs av, mujoco, numpy and pillow")
class Scene(unittest.TestCase):
    def scene(self, ep, **view):
        try:
            scene = video.Overlay(ep, **{"size": SIZE, "labels": False, **view})
        except ValueError as exc:
            if "nothing to draw with" in str(exc):
                self.skipTest(str(exc))
            raise
        self.addCleanup(scene.close)
        return scene

    def count(self, picture, colour):
        """Pixels that lean towards blue (A), orange (B) or green (the prop)."""
        r, g, b = (picture[..., k].astype(int) for k in range(3))
        return int({"blue": (b > r + 70) & (b > 170), "orange": r > b + 40, "green": (g > r + 60) & (g > b + 60)}[colour].sum())

    def test_both_robots_show_in_one_picture(self):
        picture = self.scene(pair()).frame(0)
        self.assertEqual(picture.shape, (180, 320, 3))
        self.assertGreater(self.count(picture, "blue"), 100)
        self.assertGreater(self.count(picture, "orange"), 100)
        half = picture.shape[1] // 2
        self.assertGreater(self.count(picture[:, :half], "blue"), self.count(picture[:, half:], "blue"))

    def test_only_a_shows_where_the_two_agree(self):
        picture = self.scene(pair(b=(-0.5, -0.5, -0.5))).frame(0)
        self.assertGreater(self.count(picture, "blue"), 100)
        self.assertLess(self.count(picture, "orange"), 15)

    def test_b_is_see_through(self):
        ep = pair(a=(0, 0, 0), b=(0, 0, 0))
        ep["runs"][1]["motion"]["poses"] = [[p[0], [0, -0.7, 0.3, 1, 0, 0, 0], p[2]] for p in ep["runs"][1]["motion"]["poses"]]
        picture = self.scene(ep, azimuth=90, elevation=-5).frame(0).astype(int)  # B stands in front of A and looks larger
        over_a, beside = picture[70:90, 150:170].mean(axis=(0, 1)), picture[70:90, 75:95].mean(axis=(0, 1))
        for spot in over_a, beside:
            self.assertGreater(spot[0], spot[2] + 20)  # both are B's orange
        self.assertGreater(over_a[2], beside[2] + 25)  # and A's blue comes through

    def test_scenery_in_one_place_is_shared(self):
        self.assertEqual(self.scene(pair()).shared, {2})
        self.assertEqual(self.scene(pair(prop=((0, 0, 0), (0, 0, 0.5)))).shared, set())
        self.assertEqual(self.scene(pair(prop=((0, 0.1, 0.2), (0, 0.1, 0.2)))).shared, {2})  # moves alike in both
        longer = pair(b=(0.5,) * 5, prop=((0, 0, 0), (0, 0, 0, 0.4, 0.4)))  # moves after A has ended
        self.assertEqual(self.scene(longer).shared, set())

    def test_places_between_samples_and_after_the_end(self):
        scene = self.scene(pair(a=(0, 1), b=(0, 1, 2)))
        self.assertAlmostEqual(scene._pose(0, 0.05)[1, 0], 0.5)
        self.assertAlmostEqual(scene._pose(0, 0.2)[1, 0], 1)  # stays where it ended
        self.assertAlmostEqual(scene._pose(1, 0.15)[1, 0], 1.5)
        self.assertAlmostEqual(scene.duration, 0.2)
        scene.poses[0][1, 1, 3:] = [-1, 0, 0, 0]  # the same rotation, written the other way
        self.assertAlmostEqual(abs(scene._pose(0, 0.05)[1, 3]), 1)

    def test_shapes_it_cannot_draw_are_left_out(self):
        ep = pair()
        ep["model"]["geoms"] += [box(1, size=0), {**box(1), "kind": "mesh", "mesh": "0"}, {**box(1), "kind": "mesh", "mesh": "1"}]
        ep["model"]["meshes"] = {"0": {"vertices": [0, 0, 0, 1, 0, 0, 0, 1, 0], "faces": [0, 1, 2]},
                                 "1": {"vertices": [0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0.1, 0.1, 0], "faces": [0, 1, 2, 1, 3, 2]}}  # flat
        self.assertEqual(self.scene(ep).frame(0).shape, (180, 320, 3))

    def test_a_video_from_the_command(self):
        import av
        from policydiff import cli

        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "pair.json", Path(folder) / "both.mp4"
            source.write_text(json.dumps([pair(a=(0, 0, 0)), {**pair(), "seed": 7}]))
            said = io.StringIO()
            argv = ["policydiff", "video", str(source), "-o", str(out), "--size", "320x180", "--fps", "10", "--speed", "0.5", "--seed", "7"]
            self.scene(pair())  # skips where nothing can be drawn
            with mock.patch("sys.argv", argv), contextlib.redirect_stdout(said):
                self.assertEqual(cli.main() or 0, 0)
            with av.open(str(out)) as f:
                self.assertEqual((f.streams.video[0].codec_context.width, f.streams.video[0].codec_context.height), SIZE)
                self.assertEqual(len(list(f.decode(video=0))), 5)
        self.assertIn("Alpha is solid and π0.5 is see-through", said.getvalue())

    def test_clear_errors(self):
        no_model = {k: v for k, v in pair().items() if k != "model"}
        for ep, view, message in ((no_model, {}, "no 3D model"), ({**pair(), "runs": pair()["runs"][:1]}, {}, "two runs"),
                                  (pair(), {"size": (321, 180)}, "even width"), (pair(), {"zoom": 0}, "Zoom")):
            with self.assertRaisesRegex(ValueError, message):
                video.Overlay(ep, **view)
        for name, options, message in (("a.gif", {}, "mp4"), ("a.mp4", {"fps": 0}, "frames per second"), ("a.mp4", {"speed": 0}, "speed")):
            with self.assertRaisesRegex(ValueError, message):
                video.save_video(pair(), name, **options)


if __name__ == "__main__":
    unittest.main()
