"""Tests for interactive `policydiff import` fix wizard and saved mapping files."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pty
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from policydiff.adapters import FieldMapping, MissingExtraError, UnitSpec
from policydiff.artifacts import read_json, validate
from policydiff.importer import (
    ImportMapping,
    LagTrimSpec,
    default_map_filename,
    import_recordings,
    load_import_mapping,
    save_import_mapping,
)

ROOT = Path(__file__).resolve().parent.parent
HAS_YAML = importlib.util.find_spec("yaml") is not None


def _write_native_single(
    path: Path,
    *,
    task: str = "Reach",
    seed: int = 0,
    dt: float = 0.05,
    signals: list[list[str]] | None = None,
    frames: list[list[object]] | None = None,
    name: str = "Run",
    source: str = "Simulation",
    timestamps: list[float] | None = None,
) -> Path:
    sigs = signals or [["shoulder", "elbow"], ["cmd_shoulder", "cmd_elbow"]]
    rows = frames or [
        [1.0, 0.0, 0.1, 0.5, -0.5, None],
        [1.0, 0.1, 0.2, 0.6, -0.4, None],
        [1.0, 0.2, 0.3, 0.7, -0.3, None],
        [1.0, 0.3, 0.4, 0.8, -0.2, None],
    ]
    run_obj: dict[str, object] = {
        "name": name,
        "source": source,
        "outcome": "Recorded",
        "score": sum(float(r[0]) for r in rows),
        "frames": rows,
    }
    if timestamps is not None:
        run_obj["timestamps"] = timestamps
    ep = {
        "format": 1,
        "task": task,
        "signals": sigs,
        "seed": seed,
        "dt": dt,
        "runs": [run_obj],
    }
    path.write_text(json.dumps([ep]), encoding="utf8")
    return path


def _write_urdf(path: Path, joints: list[str]) -> Path:
    lines = ['<robot name="test_arm">', '  <link name="base_link"/>']
    prev = "base_link"
    for j in joints:
        link = f"{j}_link"
        lines.append(f'  <link name="{link}"/>')
        lines.append(f'  <joint name="{j}" type="revolute">')
        lines.append(f'    <parent link="{prev}"/>')
        lines.append(f'    <child link="{link}"/>')
        lines.append("  </joint>")
        prev = link
    lines.append("</robot>")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    lines = [",".join(header)] + [",".join(str(x) for x in r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _pulse_frames(n: int, shift: int = 0, *, reverse_signals: bool = False) -> list[list[object]]:
    """Build frames with a sharp asymmetric pulse so lag estimation is unambiguous."""
    frames: list[list[object]] = []
    for i in range(n):
        idx = i - shift
        val = math.exp(-((idx - 8) ** 2) / 3.0) + 0.3 * math.sin(0.5 * max(idx, 0))
        elbow = 0.2 + 0.05 * idx  # both signals lag, as with a late clock
        if reverse_signals:
            frames.append([1.0, elbow, val, -0.5, 0.5, None])
        else:
            frames.append([1.0, val, elbow, 0.5, -0.5, None])
    return frames


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakeNonTTY(io.StringIO):
    def isatty(self) -> bool:
        return False


class ImportMappingTests(unittest.TestCase):
    def test_json_round_trip_and_validation(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "policydiff-map.json"
            imp = ImportMapping(
                field_mapping=FieldMapping(
                    state=["shoulder", "elbow"],
                    action=["cmd_s", "cmd_e"],
                    renames={"shouldr": "shoulder"},
                    units={
                        "shoulder": UnitSpec(unit="rad"),
                        "elbow": UnitSpec(unit="rad", scale=math.pi / 180.0),
                        "cmd_s": UnitSpec(scale=2.0),
                    },
                ),
                dt=0.05,
                reorder=True,
                lag_trim=LagTrimSpec(side="b", samples=3),
                task="Pick",
                seed=7,
            )
            save_import_mapping(imp, p)
            loaded = load_import_mapping(p)
            assert loaded is not None
            self.assertEqual(loaded.dt, 0.05)
            self.assertTrue(loaded.reorder)
            self.assertEqual(loaded.lag_trim, LagTrimSpec(side="b", samples=3))
            self.assertEqual(loaded.task, "Pick")
            self.assertEqual(loaded.seed, 7)
            assert loaded.field_mapping is not None
            self.assertEqual(loaded.field_mapping.renames, {"shouldr": "shoulder"})
            self.assertEqual(loaded.field_mapping.units["shoulder"], UnitSpec(unit="rad"))
            self.assertAlmostEqual(
                loaded.field_mapping.units["elbow"].scale, math.pi / 180.0
            )
            self.assertEqual(loaded.field_mapping.units["cmd_s"], UnitSpec(scale=2.0))

        with self.assertRaisesRegex(ValueError, "Unknown import-mapping keys"):
            ImportMapping.from_dict({"bogus": 1})
        with self.assertRaisesRegex(ValueError, "boolean"):
            ImportMapping.from_dict({"reorder": "yes"})
        with self.assertRaisesRegex(ValueError, "lag_trim.side"):
            LagTrimSpec(side="c", samples=1)
        with self.assertRaisesRegex(ValueError, "lag_trim.samples"):
            LagTrimSpec(side="b", samples=-1)
        with self.assertRaisesRegex(ValueError, "lag_trim.samples"):
            LagTrimSpec(side="b", samples=True)  # type: ignore[arg-type]

    @unittest.skipUnless(HAS_YAML, "requires pyyaml")
    def test_yaml_round_trip(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "policydiff-map.yaml"
            imp = ImportMapping(
                field_mapping=FieldMapping(
                    renames={"shouldr": "shoulder"},
                    units={"shoulder": UnitSpec(unit="rad")},
                ),
                dt=0.02,
                reorder=True,
                lag_trim=LagTrimSpec(side="a", samples=2),
                task="Reach",
                seed=4,
            )
            save_import_mapping(imp, p)
            text = p.read_text(encoding="utf8")
            self.assertIn("shouldr: shoulder", text)
            self.assertIn("reorder: true", text)
            loaded = load_import_mapping(p)
            assert loaded is not None
            self.assertEqual(loaded.dt, 0.02)
            self.assertEqual(loaded.lag_trim, LagTrimSpec(side="a", samples=2))
            self.assertEqual(loaded.task, "Reach")
            self.assertEqual(loaded.seed, 4)

    def test_default_map_filename_and_yaml_fallback(self):
        with patch("policydiff.importer._try_import", return_value=object()):
            self.assertEqual(default_map_filename(), "policydiff-map.yaml")
        with patch("policydiff.importer._try_import", return_value=None):
            self.assertEqual(default_map_filename(), "policydiff-map.json")
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.yaml"
            with patch.dict(sys.modules, {"yaml": None}):
                with self.assertRaises(MissingExtraError):
                    save_import_mapping(ImportMapping(dt=0.05), p)


class NonInteractiveSafetyTests(unittest.TestCase):
    def test_non_tty_never_prompts_and_exits_2(self):
        with TemporaryDirectory() as tmp:
            a = _write_native_single(
                Path(tmp) / "a.json",
                dt=0.05,
                signals=[["shoulder", "elbow"], ["cmd_0", "cmd_1"]],
                seed=0,
            )
            b = _write_native_single(
                Path(tmp) / "b.json",
                dt=0.1,
                signals=[["shouldr", "elbow"], ["cmd_0", "cmd_1"]],
                seed=1,
                task="Other",
            )
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            with (
                patch("sys.stdin", _FakeNonTTY()),
                patch("builtins.input", side_effect=AssertionError("input() must not be called")),
            ):
                rc = import_recordings([a, b], out, stream=buf)
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())
            self.assertIn("dt_mismatch", buf.getvalue())

    def test_non_interactive_flag_never_prompts_on_tty(self):
        with TemporaryDirectory() as tmp:
            a = _write_native_single(Path(tmp) / "a.json", dt=0.05, seed=0)
            b = _write_native_single(Path(tmp) / "b.json", dt=0.1, seed=0)
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=AssertionError("input() must not be called")),
            ):
                rc = import_recordings([a, b], out, non_interactive=True, stream=buf)
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

    def test_yes_applies_safe_fixes_without_prompting_on_tty(self):
        with TemporaryDirectory() as tmp:
            a = _write_native_single(
                Path(tmp) / "a.json",
                dt=0.05,
                signals=[["j0", "j1"], ["c0", "c1"]],
                frames=[
                    [0.0, 1.0, 2.0, 10.0, 20.0, None],
                    [0.0, 1.5, 2.5, 15.0, 25.0, None],
                    [0.0, 2.0, 3.0, 20.0, 30.0, None],
                ],
                seed=0,
            )
            b = _write_native_single(
                Path(tmp) / "b.json",
                dt=0.1,
                signals=[["j1", "j0"], ["c1", "c0"]],
                frames=[
                    [0.0, 20.0, 10.0, 200.0, 100.0, None],
                    [0.0, 30.0, 20.0, 300.0, 200.0, None],
                ],
                seed=0,
            )
            out = Path(tmp) / "pair.json.gz"
            buf = io.StringIO()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=AssertionError("input() must not be called")),
            ):
                rc = import_recordings([a, b], out, yes=True, stream=buf)
            self.assertEqual(rc, 0, buf.getvalue())
            data = read_json(out)
            validate(data[0])
            self.assertAlmostEqual(data[0]["dt"], 0.05)
            self.assertEqual(data[0]["signals"], [["j0", "j1"], ["c0", "c1"]])


class InteractiveWizardTests(unittest.TestCase):
    def test_full_pair_wizard_save_and_deterministic_replay(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a_frames = _pulse_frames(20, shift=0, reverse_signals=False)
            # B has a 2-sample delay (0.10s at dt=0.05), sampled at dt=0.10 (every 2nd sample),
            # with swapped signal order and typo 'shouldr'.
            b_full = _pulse_frames(24, shift=2, reverse_signals=True)
            b_frames_slow = b_full[::2]

            a = _write_native_single(
                tmp_path / "a.json",
                task="Pick",
                seed=0,
                dt=0.05,
                signals=[["shoulder", "elbow"], ["cmd_shoulder", "cmd_elbow"]],
                frames=a_frames,
                name="Sim",
                source="Simulation",
            )
            b = _write_native_single(
                tmp_path / "b.json",
                task="PickUp",
                seed=1,
                dt=0.10,
                signals=[["elbow", "shouldr"], ["cmd_elbow", "cmd_shoulder"]],
                frames=b_frames_slow,
                name="Real",
                source="Hardware",
            )
            urdf = _write_urdf(tmp_path / "arm.urdf", ["shoulder", "elbow"])
            out_wiz = tmp_path / "pair_wiz.json.gz"
            map_path = tmp_path / ("policydiff-map.yaml" if HAS_YAML else "policydiff-map.json")

            prompts_seen: list[str] = []
            answers = iter(
                [
                    "",       # dt_mismatch: accept default 0.05
                    "y",      # task/seed mismatch: pair under shared task/seed
                    "Pick",   # task name
                    "0",      # seed
                    "",       # fuzzy rename B 'shouldr' -> 'shoulder' (accept default)
                    "y",      # reorder B's signals to match A
                    "rad",    # missing unit for state 'shoulder'
                    "rad",    # missing unit for state 'elbow'
                    "Nm",     # missing unit for action 'cmd_shoulder'
                    "Nm",     # missing unit for action 'cmd_elbow'
                    "y",      # trim 2 leading samples from B
                    "y",      # save mapping file
                    str(map_path),  # chosen map path
                ]
            )

            def fake_input(prompt: str = "") -> str:
                prompts_seen.append(prompt)
                return next(answers)

            buf = _FakeTTY()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=fake_input),
            ):
                rc = import_recordings([a, b], out_wiz, robot=urdf, stream=buf)

            self.assertEqual(rc, 0, buf.getvalue())
            self.assertTrue(map_path.is_file())
            output_text = buf.getvalue()
            self.assertIn("Robot model check (2 joint(s)): 2 matched", output_text)
            self.assertIn("estimated via tracking", output_text)
            self.assertIn(f"Saved mapping to {map_path}", output_text)
            self.assertTrue(any("[matches URDF joint]" in p for p in prompts_seen))

            wiz_data = read_json(out_wiz)
            validate(wiz_data[0])
            ep = wiz_data[0]
            self.assertEqual(ep["task"], "Pick")
            self.assertEqual(ep["seed"], 0)
            self.assertAlmostEqual(ep["dt"], 0.05)
            self.assertEqual(
                ep["signals"],
                [
                    ["shoulder (rad)", "elbow (rad)"],
                    ["cmd_shoulder (Nm)", "cmd_elbow (Nm)"],
                ],
            )
            # Verify lag trim shortened B by 2 samples relative to its resampled length (23 -> 21).
            self.assertEqual(len(ep["runs"][0]["frames"]), 20)
            self.assertEqual(len(ep["runs"][1]["frames"]), 21)

            # Replay deterministically with --map: ZERO prompts even with isatty()=True!
            out_replay = tmp_path / "pair_replay.json.gz"
            buf_replay = io.StringIO()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=AssertionError("replay must not prompt")),
            ):
                rc_replay = import_recordings(
                    [a, b],
                    out_replay,
                    mapping=map_path,
                    stream=buf_replay,
                )
            self.assertEqual(rc_replay, 0, buf_replay.getvalue())
            replay_data = read_json(out_replay)
            validate(replay_data[0])
            self.assertEqual(ep["task"], replay_data[0]["task"])
            self.assertEqual(ep["seed"], replay_data[0]["seed"])
            self.assertAlmostEqual(ep["dt"], replay_data[0]["dt"])
            self.assertEqual(ep["signals"], replay_data[0]["signals"])
            self.assertEqual(
                len(ep["runs"][1]["frames"]), len(replay_data[0]["runs"][1]["frames"])
            )
            for row_w, row_r in zip(ep["runs"][1]["frames"], replay_data[0]["runs"][1]["frames"]):
                for vw, vr in zip(row_w[:-1], row_r[:-1]):
                    self.assertAlmostEqual(float(vw), float(vr), places=6)

    def test_save_json_without_pyyaml_and_replay(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a = _write_native_single(
                tmp_path / "a.json",
                signals=[["shoulder", "elbow"], ["cmd_0", "cmd_1"]],
                seed=0,
            )
            b = _write_native_single(
                tmp_path / "b.json",
                signals=[["shouldr", "elbow"], ["cmd_0", "cmd_1"]],
                seed=0,
            )
            out = tmp_path / "out.json.gz"
            answers = iter(
                [
                    "",   # accept fuzzy rename shouldr -> shoulder
                    "",   # skip unit shoulder
                    "",   # skip unit elbow
                    "",   # skip unit cmd_0
                    "",   # skip unit cmd_1
                    "y",  # save mapping
                    "",   # accept default filename (policydiff-map.json without PyYAML)
                ]
            )
            cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                buf = _FakeTTY()
                with (
                    patch("sys.stdin", _FakeTTY()),
                    patch("policydiff.importer._try_import", return_value=None),
                    patch("builtins.input", side_effect=lambda _="": next(answers)),
                ):
                    rc = import_recordings([a, b], out, stream=buf)
            finally:
                os.chdir(cwd)
            self.assertEqual(rc, 0, buf.getvalue())
            expected_map = tmp_path / "policydiff-map.json"
            self.assertTrue(expected_map.is_file())
            payload = json.loads(expected_map.read_text(encoding="utf8"))
            self.assertEqual(payload, {"renames": {"shouldr": "shoulder"}})

            out2 = tmp_path / "replay.json.gz"
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=AssertionError("must not prompt")),
            ):
                rc2 = import_recordings([a, b], out2, mapping=expected_map, stream=io.StringIO())
            self.assertEqual(rc2, 0)
            validate(read_json(out2)[0])

    def test_unit_mismatch_conversion_deg_to_rad(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a = _write_native_single(
                tmp_path / "a.json",
                signals=[["shoulder (rad)"], ["cmd (Nm)"]],
                frames=[
                    [0.0, 0.0, 1.0, None],
                    [0.0, math.pi / 2, 2.0, None],
                ],
                seed=0,
            )
            b = _write_native_single(
                tmp_path / "b.json",
                signals=[["shoulder (deg)"], ["cmd (Nm)"]],
                frames=[
                    [0.0, 0.0, 1.0, None],
                    [0.0, 90.0, 2.0, None],
                ],
                seed=0,
            )
            out = tmp_path / "converted.json.gz"
            map_file = tmp_path / "unit_map.json"
            answers = iter([""])  # accept default deg -> rad conversion scale (pi/180)
            buf = _FakeTTY()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=lambda _="": next(answers)),
            ):
                rc = import_recordings([a, b], out, save_map=map_file, stream=buf)
            self.assertEqual(rc, 0, buf.getvalue())
            data = read_json(out)
            validate(data[0])
            self.assertEqual(data[0]["signals"], [["shoulder (rad)"], ["cmd (Nm)"]])
            self.assertAlmostEqual(data[0]["runs"][1]["frames"][1][1], math.pi / 2, places=6)

            # Replay with saved map converts deterministically with no prompts.
            out2 = tmp_path / "converted2.json.gz"
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=AssertionError("must not prompt")),
            ):
                rc2 = import_recordings([a, b], out2, mapping=map_file, stream=io.StringIO())
            self.assertEqual(rc2, 0)
            data2 = read_json(out2)
            self.assertAlmostEqual(data2[0]["runs"][1]["frames"][1][1], math.pi / 2, places=6)

    def test_no_trim_is_offered_when_only_one_signal_lags(self):
        with TemporaryDirectory() as tmp:
            lagged = _pulse_frames(24, shift=2)
            aligned = _pulse_frames(24)
            only_one = [[row[0], late[1], *row[2:]] for row, late in zip(aligned, lagged)]
            a = _write_native_single(Path(tmp) / "a.json", seed=0, frames=aligned)
            b = _write_native_single(Path(tmp) / "b.json", seed=0, frames=only_one)
            buf, asked = _FakeTTY(), []
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=lambda prompt="": asked.append(prompt) or ""),
            ):
                import_recordings([a, b], Path(tmp) / "pair.json", stream=buf)
            self.assertFalse([p for p in asked if "Trim" in p], buf.getvalue())

    def test_negative_lag_trims_side_a(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # A is delayed relative to B (i.e. B leads A by 2 samples).
            a_frames = _pulse_frames(22, shift=2)
            b_frames = _pulse_frames(20, shift=0)
            a = _write_native_single(
                tmp_path / "a.json",
                signals=[["shoulder (rad)"], ["cmd (Nm)"]],
                frames=[[r[0], r[1], r[3], None] for r in a_frames],
                seed=0,
            )
            b = _write_native_single(
                tmp_path / "b.json",
                signals=[["shoulder (rad)"], ["cmd (Nm)"]],
                frames=[[r[0], r[1], r[3], None] for r in b_frames],
                seed=0,
            )
            out = tmp_path / "trimmed_a.json.gz"
            map_file = tmp_path / "lag_a.json"
            buf = _FakeTTY()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=["y"]),
            ):
                rc = import_recordings([a, b], out, save_map=map_file, stream=buf)
            self.assertEqual(rc, 0, buf.getvalue())
            saved = json.loads(map_file.read_text(encoding="utf8"))
            self.assertEqual(saved["lag_trim"]["side"], "a")
            self.assertEqual(saved["lag_trim"]["samples"], 2)
            ep = read_json(out)[0]
            validate(ep)
            self.assertEqual(len(ep["runs"][0]["frames"]), 20)
            self.assertEqual(len(ep["runs"][1]["frames"]), 20)

    def test_irregular_csv_and_robot_urdf_single_wizard(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            irreg = _write_csv(
                tmp_path / "irreg.csv",
                ["t", "q_shulder", "q_elbow", "cmd_0", "cmd_1", "reward"],
                [
                    [0.00, 0.0, 0.1, 1.0, -1.0, 0.0],
                    [0.03, 0.1, 0.2, 1.0, -1.0, 0.5],
                    [0.14, 0.4, 0.5, 0.0, 0.0, 1.0],
                    [0.19, 0.5, 0.6, 0.0, 0.0, 1.5],
                    [0.25, 0.6, 0.7, -1.0, 1.0, 2.0],
                ],
            )
            urdf = _write_urdf(tmp_path / "arm.urdf", ["q_shoulder", "q_elbow"])
            out = tmp_path / "fixed.json.gz"
            map_file = tmp_path / "single_map.json"
            answers = iter(
                [
                    "0.05",  # resample irregular CSV to uniform dt=0.05
                    "",      # rename q_shulder -> q_shoulder (fuzzy robot joint match)
                    "rad",   # unit for q_shoulder
                    "rad",   # unit for q_elbow
                    "Nm",    # unit for cmd_0
                    "Nm",    # unit for cmd_1
                ]
            )
            buf = _FakeTTY()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=lambda _="": next(answers)),
            ):
                rc = import_recordings(
                    [irreg], out, robot=urdf, save_map=map_file, stream=buf
                )
            self.assertEqual(rc, 0, buf.getvalue())
            data = read_json(out)
            validate(data[0])
            self.assertAlmostEqual(data[0]["dt"], 0.05)
            self.assertEqual(
                data[0]["signals"],
                [["q_shoulder (rad)", "q_elbow (rad)"], ["cmd_0 (Nm)", "cmd_1 (Nm)"]],
            )
            self.assertTrue(map_file.is_file())

    def test_custom_rename_when_fuzzy_rejected(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a = _write_native_single(
                tmp_path / "a.json",
                signals=[["pan (rad)", "tilt (rad)"], ["u0 (Nm)", "u1 (Nm)"]],
                seed=0,
            )
            b = _write_native_single(
                tmp_path / "b.json",
                signals=[["j_a (rad)", "tilt (rad)"], ["u0 (Nm)", "u1 (Nm)"]],
                seed=0,
            )
            out = tmp_path / "custom.json.gz"
            map_file = tmp_path / "custom.json"
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=["pan (rad)"]),
            ):
                rc = import_recordings([a, b], out, save_map=map_file, stream=_FakeTTY())
            self.assertEqual(rc, 0)
            saved = json.loads(map_file.read_text(encoding="utf8"))
            self.assertEqual(saved["renames"], {"j_a (rad)": "pan (rad)"})

    def test_eof_during_prompt_exits_cleanly_with_2(self):
        with TemporaryDirectory() as tmp:
            a = _write_native_single(Path(tmp) / "a.json", dt=0.05, seed=0)
            b = _write_native_single(Path(tmp) / "b.json", dt=0.1, seed=0)
            out = Path(tmp) / "pair.json.gz"
            buf = _FakeTTY()
            with (
                patch("sys.stdin", _FakeTTY()),
                patch("builtins.input", side_effect=EOFError()),
            ):
                rc = import_recordings([a, b], out, stream=buf)
            self.assertEqual(rc, 2)
            self.assertIn("EOF", buf.getvalue())
            self.assertFalse(out.exists())


class PtyEndToEndTests(unittest.TestCase):
    def test_real_pty_interactive_import_save_replay_and_diff(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a_frames = _pulse_frames(20, shift=0, reverse_signals=False)
            b_frames = _pulse_frames(22, shift=2, reverse_signals=True)
            a = _write_native_single(
                tmp_path / "a.json",
                task="Pick",
                seed=0,
                dt=0.05,
                signals=[["shoulder", "elbow"], ["cmd_s", "cmd_e"]],
                frames=a_frames,
                name="Base",
            )
            b = _write_native_single(
                tmp_path / "b.json",
                task="PickAlt",
                seed=2,
                dt=0.05,
                signals=[["elbow", "shouldr"], ["cmd_e", "cmd_s"]],
                frames=b_frames,
                name="Cand",
            )
            map_path = tmp_path / "saved_map.json"
            out_wiz = tmp_path / "wiz.json.gz"

            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            master_fd, slave_fd = pty.openpty()
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "import",
                    str(a),
                    str(b),
                    "-o",
                    str(out_wiz),
                    "--save-map",
                    str(map_path),
                ],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                cwd=str(ROOT),
                close_fds=True,
            )
            os.close(slave_fd)

            responses = [
                ("Pair these recordings", "y\n"),
                ("Task [Pick]:", "Pick\n"),
                ("Seed [0]:", "0\n"),
                ("Rename B 'shouldr'", "\n"),
                ("Reorder B's signal", "y\n"),
                ("Unit for state signal 'shoulder'", "rad\n"),
                ("Unit for state signal 'elbow'", "rad\n"),
                ("Unit for action signal 'cmd_s'", "Nm\n"),
                ("Unit for action signal 'cmd_e'", "Nm\n"),
                ("Trim 2 leading sample", "y\n"),
            ]
            resp_idx = 0
            transcript = ""
            deadline = time.monotonic() + 15.0
            try:
                while proc.poll() is None and time.monotonic() < deadline:
                    rlist, _, _ = select.select([master_fd], [], [], 0.1)
                    if rlist:
                        try:
                            chunk = os.read(master_fd, 4096).decode("utf8", errors="replace")
                        except OSError:
                            break
                        if not chunk:
                            break
                        transcript += chunk
                        while resp_idx < len(responses) and responses[resp_idx][0] in transcript:
                            os.write(master_fd, responses[resp_idx][1].encode("utf8"))
                            resp_idx += 1
                rc = proc.wait(timeout=5.0)
            finally:
                os.close(master_fd)

            self.assertEqual(rc, 0, f"PTY transcript:\n{transcript}")
            self.assertEqual(resp_idx, len(responses), f"PTY transcript:\n{transcript}")
            self.assertTrue(map_path.is_file())
            self.assertTrue(out_wiz.is_file())
            validate(read_json(out_wiz)[0])

            # Non-interactive replay with --map
            out_replay = tmp_path / "replay.json.gz"
            res_replay = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "policydiff",
                    "import",
                    str(a),
                    str(b),
                    "-o",
                    str(out_replay),
                    "--map",
                    str(map_path),
                ],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(ROOT),
            )
            self.assertEqual(res_replay.returncode, 0, res_replay.stderr)
            validate(read_json(out_replay)[0])

            res_diff = subprocess.run(
                [sys.executable, "-m", "policydiff", "diff", str(out_replay), "--stat"],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(ROOT),
            )
            self.assertEqual(res_diff.returncode, 0, res_diff.stderr)


if __name__ == "__main__":
    unittest.main()
