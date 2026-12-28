import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from policydiff import Run, episode, save_episodes
from policydiff.cli import main
from policydiff.response import response

COMMAND, SPEED = "command (m/s)", "speed (m/s)"


def pair(asked, a, b, seed=0, outcomes=("Success", "Success"), names=("old", "new"), b_asked=None):
    """2 s at 10 Hz. The command starts after 0.5 s; speed is wrong until 1 s after that."""
    runs = []
    for name, got, cmd in ((names[0], a, asked), (names[1], b, asked if b_asked is None else b_asked)):
        run = Run(name)
        for k in range(20):
            run.log({COMMAND: cmd if k >= 5 else 0, SPEED: got if k >= 15 else 99}, {"u": 0})
        runs.append(run)
    return episode(*runs, dt=0.1, seed=seed, task=f"walk {asked}", outcomes=outcomes)


class ResponseTest(unittest.TestCase):
    def test_dead_zone_and_settling(self):
        result = response([pair(.1, 0, .1), pair(.3, .3, .2), pair(-.3, 0, -.3)], COMMAND, SPEED)
        self.assertEqual([r["command"] for r in result["rows"]], [-.3, .1, .3])
        self.assertAlmostEqual(result["rows"][2]["b"]["mean"], .2)
        a, b = result["summary"]["a"], result["summary"]["b"]
        self.assertEqual(a["responds_from"], {"positive": .3, "negative": None})
        self.assertEqual(b["responds_from"], {"positive": .1, "negative": -.3})
        self.assertAlmostEqual(b["mean_error"], .1 / 3)

    def test_wrong_direction_is_not_a_response(self):
        result = response([pair(.3, -.3, .3)], COMMAND, SPEED)
        self.assertEqual(result["rows"][0]["a"]["responding"], 0)

    def test_failed_runs_are_counted_not_averaged(self):
        fell = pair(.3, 5, .3, seed=1, outcomes=("Failed: fell at step 9", "Success"))
        side = response([pair(.3, .3, .3), fell], COMMAND, SPEED)["rows"][0]["a"]
        self.assertEqual((side["runs"], side["failed"], side["responding"]), (2, 1, 1))
        self.assertAlmostEqual(side["mean"], .3)
        all_fell = response([fell], COMMAND, SPEED)
        self.assertIsNone(all_fell["rows"][0]["a"]["mean"])
        self.assertIsNone(all_fell["summary"]["a"]["mean_error"])

    def test_rejects_unusable_input(self):
        good = pair(.3, .3, .3)
        for episodes, args, message in (
            ([good], ("nope", SPEED), "no state signal"),
            ([], (COMMAND, SPEED), "at least one"),
            ([good, pair(.1, 0, 0, names=("x", "y"))], (COMMAND, SPEED), "not old vs new"),
            ([pair(.3, .3, .3, b_asked=.2)], (COMMAND, SPEED), "different commands"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                response(episodes, *args)
        with self.assertRaisesRegex(ValueError, "less than 2 s"):
            response([good], COMMAND, SPEED, settle=2)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path, page = Path(folder) / "p.json", Path(folder) / "p.html"
            save_episodes(path, [pair(0, 0, 0, names=("<old>", "new")), pair(.3, 0, .3, names=("<old>", "new"))])
            base = ["policydiff", "response", str(path), "--command", COMMAND, "--measured", SPEED]
            for extra in (["--html", str(page)], ["--json"]):
                out = io.StringIO()
                with mock.patch("sys.argv", base + extra), contextlib.redirect_stdout(out):
                    self.assertEqual(main(), 0)
                if extra == ["--json"]:
                    self.assertEqual(json.loads(out.getvalue())["rows"][1]["a"]["responding"], 0)
                else:
                    self.assertIn("<old>: responds to no command", out.getvalue())
            self.assertIn("&lt;old&gt;", page.read_text(encoding="utf8"))
            self.assertNotIn("<old>", page.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
