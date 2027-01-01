import gzip
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from policydiff import RevisionTracker, compare_revisions
from policydiff.revisions import (
    format_revision_report,
    generate_replays,
    render_revision_html,
)


def _make_episode(
    *,
    task: str,
    seed: int,
    name: str,
    steps: int = 10,
    dt: float = 0.1,
    reward_per_step: float = 1.0,
    height_offset: float = 0.0,
    action_offset: float = 0.0,
    paired: bool = False,
    has_rewards: bool | None = None,
    ep_has_rewards: bool | None = None,
) -> dict:
    def _build_run(run_name: str, r_step: float, h_off: float, a_off: float, n_steps: int) -> dict:
        frames = [
            [
                r_step,
                round(1.0 + h_off + i * 0.02, 6),
                round(0.0 + i * 0.01, 6),
                round(a_off + 0.1 * i, 6),
                None,
            ]
            for i in range(n_steps)
        ]
        run = {
            "name": run_name,
            "source": "Simulation",
            "outcome": "Recorded",
            "score": round(r_step * n_steps, 6),
            "frames": frames,
        }
        if has_rewards is not None:
            run["has_rewards"] = has_rewards
        return run

    runs = (
        [
            _build_run("base", 1.0, 0.0, 0.0, steps),
            _build_run(name, reward_per_step, height_offset, action_offset, steps),
        ]
        if paired
        else [_build_run(name, reward_per_step, height_offset, action_offset, steps)]
    )
    ep = {
        "format": 1,
        "task": task,
        "seed": seed,
        "dt": dt,
        "signals": [["height", "pitch"], ["torque"]],
        "runs": runs,
    }
    if ep_has_rewards is not None:
        ep["has_rewards"] = ep_has_rewards
    return ep


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, allow_nan=False)
    if path.name.endswith(".gz"):
        path.write_bytes(gzip.compress(text.encode("utf8")))
    else:
        path.write_text(text, encoding="utf8")
    return path


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "policydiff", *args],
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
    )


class NothingJudged(unittest.TestCase):
    def _report(self, candidate: dict, *flags: str) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = _write_json(root / "base.json", [_make_episode(task="Reach", seed=1, name="base")])
            cand = _write_json(root / "cand.json", [candidate])
            tracker = RevisionTracker(root / "history.json")
            tracker.add(base, "base")
            tracker.add(cand, "cand")
            return _run_cli("track", "report", "--store", str(tracker.store_path), *flags)

    def _unscored(self, steps: int = 10) -> dict:
        return _make_episode(task="Reach", seed=1, name="cand", steps=steps, has_rewards=False)

    def test_unscored_runs_cannot_pass_a_return_threshold(self):
        done = self._report(self._unscored(), "--return-drop", "5", "--fail-on-breach", "--fail-on-missing")
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("--return-drop judged no episode of revision cand", done.stderr)

    def test_no_threshold_cannot_pass(self):
        done = self._report(_make_episode(task="Reach", seed=1, name="cand"), "--fail-on-breach")
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("no threshold", done.stderr)

    def test_thresholds_without_rewards_still_judge_unscored_runs(self):
        done = self._report(self._unscored(), "--duration-drop", "0.5", "--fail-on-breach")
        self.assertEqual(done.returncode, 0, done.stderr)
        done = self._report(self._unscored(steps=2), "--duration-drop", "0.5", "--fail-on-breach")
        self.assertEqual(done.returncode, 1, done.stderr)

    def test_a_breach_outranks_a_threshold_that_judged_nothing(self):
        done = self._report(
            self._unscored(steps=2), "--return-drop", "5", "--duration-drop", "0.5", "--fail-on-breach"
        )
        self.assertEqual(done.returncode, 1, done.stderr)

    def test_one_of_two_thresholds_judging_nothing_is_not_a_pass(self):
        done = self._report(
            self._unscored(), "--return-drop", "5", "--duration-drop", "0.5", "--fail-on-breach"
        )
        self.assertEqual(done.returncode, 2, done.stderr)

    def test_without_fail_on_breach_the_report_still_exits_zero(self):
        done = self._report(self._unscored(), "--return-drop", "5", "--fail-on-missing")
        self.assertEqual(done.returncode, 0, done.stderr)


class RevisionTrackingTests(unittest.TestCase):
    def _build_four_revisions(self, root: Path) -> tuple[Path, list[Path]]:
        store = root / "history.json"
        # ckpt-000: baseline with 3 episodes (Reach 1, Reach 2, Push 10)
        r0 = _write_json(
            root / "ckpt_000.json",
            [
                _make_episode(task="Reach", seed=1, name="ckpt-000", steps=10, reward_per_step=1.0),
                _make_episode(task="Reach", seed=2, name="ckpt-000", steps=10, reward_per_step=1.0),
                _make_episode(task="Push", seed=10, name="ckpt-000", steps=10, reward_per_step=2.0),
            ],
        )
        # ckpt-010: first breach on Reach seed 2 (return drop 6 > 4, height gap 0.6 > 0.3)
        # and Push seed 10 (duration drop 0.4s > 0.2s)
        r1 = _write_json(
            root / "ckpt_010.json.gz",
            [
                _make_episode(task="Reach", seed=1, name="ckpt-010", steps=10, reward_per_step=1.0),
                _make_episode(
                    task="Reach",
                    seed=2,
                    name="ckpt-010",
                    steps=10,
                    reward_per_step=0.4,
                    height_offset=0.6,
                ),
                _make_episode(task="Push", seed=10, name="ckpt-010", steps=6, reward_per_step=2.0),
            ],
        )
        # ckpt-020: drops Reach seed 2 (missing coverage!), Push seed 10 still breaching
        r2 = _write_json(
            root / "ckpt_020.json",
            [
                _make_episode(task="Reach", seed=1, name="ckpt-020", steps=10, reward_per_step=0.95),
                _make_episode(task="Push", seed=10, name="ckpt-020", steps=5, reward_per_step=1.5),
            ],
        )
        # ckpt-030: Reach seed 2 returns still breaching, new seed Lift 99 added
        r3 = _write_json(
            root / "ckpt_030.json",
            [
                _make_episode(task="Reach", seed=1, name="ckpt-030", steps=10, reward_per_step=1.0),
                _make_episode(
                    task="Reach",
                    seed=2,
                    name="ckpt-030",
                    steps=10,
                    reward_per_step=0.2,
                    height_offset=0.9,
                ),
                _make_episode(task="Push", seed=10, name="ckpt-030", steps=4, reward_per_step=1.0),
                _make_episode(task="Lift", seed=99, name="ckpt-030", steps=10, reward_per_step=3.0),
            ],
        )
        return store, [r0, r1, r2, r3]

    def test_four_revisions_missing_coverage_and_first_breach(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store, [r0, r1, r2, r3] = self._build_four_revisions(root)
            tracker = RevisionTracker(store)
            tracker.add(
                r0, "ckpt-000", kind="checkpoint", label="Initial", timestamp="2026-01-01T00:00:00Z"
            )
            tracker.add(
                r1, "ckpt-010", kind="checkpoint", label="Regressed", timestamp="2026-01-02T00:00:00Z", metadata={"step": 10000}
            )
            tracker.add(
                r2, "ckpt-020", kind="commit", label="Missing seed", timestamp="2026-01-03T00:00:00Z"
            )
            tracker.add(
                r3, "ckpt-030", kind="run", label="Added seed", timestamp="2026-01-04T00:00:00Z"
            )

            report = tracker.report(return_drop=4.0, duration_drop=0.2, signal_gap=0.3)
            self.assertEqual(report["baseline_revision"], "ckpt-000")
            self.assertEqual(report["summary"]["revision_count"], 4)
            self.assertEqual(report["summary"]["episode_count"], 3)
            self.assertEqual(report["summary"]["breached_episodes"], 2)
            self.assertEqual(report["summary"]["missing_coverage_events"], 1)
            self.assertTrue(report["summary"]["has_breach"])
            self.assertTrue(report["summary"]["has_missing_coverage"])

            # Verify first observed breach points to ckpt-010, not ckpt-030.
            by_ep = {b["episode"]: b for b in report["summary"]["first_breaches"]}
            self.assertIn("Reach · seed 2", by_ep)
            self.assertIn("Push · seed 10", by_ep)
            self.assertEqual(by_ep["Reach · seed 2"]["revision"], "ckpt-010")
            self.assertEqual(by_ep["Push · seed 10"]["revision"], "ckpt-010")
            reach_metrics = {r["metric"] for r in by_ep["Reach · seed 2"]["reasons"]}
            self.assertEqual(reach_metrics, {"return_drop", "signal_gap"})
            push_metrics = {r["metric"] for r in by_ep["Push · seed 10"]["reasons"]}
            self.assertEqual(push_metrics, {"return_drop", "duration_drop"})
            self.assertIn("policydiff compare", by_ep["Reach · seed 2"]["replay_command"])

            # Verify ckpt-020 missing coverage and ckpt-030 added seed.
            revs = {r["revision"]: r for r in report["revisions"]}
            self.assertEqual(revs["ckpt-020"]["matched_count"], 2)
            self.assertEqual(revs["ckpt-020"]["expected_count"], 3)
            self.assertAlmostEqual(revs["ckpt-020"]["coverage_ratio"], 2 / 3, places=5)
            self.assertEqual(
                [m["episode"] for m in revs["ckpt-020"]["missing_seeds"]],
                ["Reach · seed 2"],
            )
            self.assertEqual(
                [a["episode"] for a in revs["ckpt-030"]["added_seeds"]],
                ["Lift · seed 99"],
            )
            # Confirm ckpt-030 cells are breaches but NOT marked is_first_breach.
            self.assertFalse(revs["ckpt-030"]["episodes"]["Reach · seed 2"]["is_first_breach"])
            self.assertTrue(revs["ckpt-010"]["episodes"]["Reach · seed 2"]["is_first_breach"])

            # Previous-revision step deltas are tracked.
            push_30 = revs["ckpt-030"]["episodes"]["Push · seed 10"]
            self.assertEqual(push_30["prev_steps_delta"], -1)
            self.assertAlmostEqual(push_30["prev_duration_delta"], -0.1, places=6)

            # Replay generation works even when ckpt-020 is missing a seed and ckpt-030 adds one.
            html_out = root / "report.html"
            replay_dir = root / "replays"
            generated = generate_replays(report, replay_dir, html_path=html_out)
            self.assertEqual(set(generated.keys()), {"ckpt-010", "ckpt-020", "ckpt-030"})
            for path in generated.values():
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 1000)

            html_text = render_revision_html(report)
            html_out.write_text(html_text, encoding="utf8")
            self.assertIn("First Observed Threshold Breaches", html_text)
            self.assertIn("Missing Coverage Warnings", html_text)
            hrefs = re.findall(r'href="([^"]+)"', html_text)
            self.assertIn("replays/ckpt-010.html", hrefs)
            for href in hrefs:
                target = (html_out.parent / href).resolve()
                self.assertTrue(target.is_file(), f"Broken replay link: {href}")

            term_text = format_revision_report(report)
            self.assertIn("ckpt-010", term_text)
            self.assertIn("Missing coverage:", term_text)
            self.assertIn("BREACH*", term_text)

    def test_chronological_sorting_and_explicit_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = _write_json(
                root / "a.json",
                [_make_episode(task="T", seed=1, name="rev-a", reward_per_step=1.0)],
            )
            b = _write_json(
                root / "b.json",
                [_make_episode(task="T", seed=1, name="rev-b", reward_per_step=0.5)],
            )
            c = _write_json(
                root / "c.json",
                [_make_episode(task="T", seed=1, name="rev-c", reward_per_step=0.2)],
            )
            entries = [
                {"revision": "rev-c", "path": str(c), "timestamp": "2026-02-03T00:00:00Z"},
                {"revision": "rev-a", "path": str(a), "timestamp": "2026-02-01T00:00:00Z"},
                {"revision": "rev-b", "path": str(b), "timestamp": "2026-02-02T00:00:00Z"},
            ]
            report = compare_revisions(entries, return_drop=2.0)
            self.assertEqual([r["revision"] for r in report["revisions"]], ["rev-a", "rev-b", "rev-c"])
            self.assertEqual(report["summary"]["first_breaches"][0]["revision"], "rev-b")

            # Explicit baseline changes comparison origin.
            report_b = compare_revisions(entries, baseline="rev-b", return_drop=2.0)
            self.assertEqual(report_b["baseline_revision"], "rev-b")
            self.assertEqual(report_b["summary"]["first_breaches"][0]["revision"], "rev-c")

    def test_signals_filter_for_divergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = _write_json(
                root / "a.json",
                [_make_episode(task="T", seed=1, name="a", height_offset=0.0, action_offset=0.0)],
            )
            b = _write_json(
                root / "b.json",
                [_make_episode(task="T", seed=1, name="b", height_offset=0.1, action_offset=0.8)],
            )
            entries = [
                {"revision": "r0", "path": str(a), "timestamp": "2026-01-01T00:00:00Z"},
                {"revision": "r1", "path": str(b), "timestamp": "2026-01-02T00:00:00Z"},
            ]
            only_height = compare_revisions(entries, signal_gap=0.5, signals=["height"])
            self.assertFalse(only_height["summary"]["has_breach"])

            only_torque = compare_revisions(entries, signal_gap=0.5, signals=["action:torque"])
            self.assertTrue(only_torque["summary"]["has_breach"])
            self.assertEqual(only_torque["summary"]["first_breaches"][0]["peak_signal"], "action:torque")

    def test_unscored_recordings_do_not_fake_zero_return_breach(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r0 = _write_json(
                root / "r0.json",
                [_make_episode(task="Arm", seed=7, name="base", steps=10, reward_per_step=5.0)],
            )
            # Unscored recording with score=0.0 on disk must NOT breach return_drop.
            r1 = _write_json(
                root / "r1.json",
                [
                    _make_episode(
                        task="Arm",
                        seed=7,
                        name="unscored",
                        steps=10,
                        reward_per_step=0.0,
                        has_rewards=False,
                    )
                ],
            )
            # Episode-level has_rewards=False with a duration drop MUST still breach duration_drop.
            r2 = _write_json(
                root / "r2.json",
                [
                    _make_episode(
                        task="Arm",
                        seed=7,
                        name="short",
                        steps=5,
                        reward_per_step=0.0,
                        ep_has_rewards=False,
                    )
                ],
            )
            entries = [
                {"revision": "r0", "path": str(r0), "timestamp": "2026-01-01T00:00:00Z"},
                {"revision": "r1", "path": str(r1), "timestamp": "2026-01-02T00:00:00Z"},
                {"revision": "r2", "path": str(r2), "timestamp": "2026-01-03T00:00:00Z"},
            ]
            report = compare_revisions(entries, return_drop=1.0, duration_drop=0.2)
            revs = {r["revision"]: r for r in report["revisions"]}
            cell_r1 = revs["r1"]["episodes"]["Arm · seed 7"]
            self.assertFalse(cell_r1["scored"])
            self.assertIsNone(cell_r1["return"])
            self.assertEqual(cell_r1["status"], "unscored")
            self.assertEqual(cell_r1["breaches"], [])

            cell_r2 = revs["r2"]["episodes"]["Arm · seed 7"]
            self.assertFalse(cell_r2["scored"])
            self.assertEqual(cell_r2["status"], "breach")
            self.assertTrue(cell_r2["is_first_breach"])
            self.assertEqual([b["metric"] for b in cell_r2["breaches"]], ["duration_drop"])

    def test_paired_recording_replay_command_and_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p0 = _write_json(
                root / "p0.json",
                [_make_episode(task="Hop", seed=42, name="c0", paired=True, reward_per_step=1.0)],
            )
            p1 = _write_json(
                root / "p1.json",
                [_make_episode(task="Hop", seed=42, name="c1", paired=True, reward_per_step=0.2)],
            )
            entries = [
                {"revision": "p0", "path": str(p0), "timestamp": "2026-01-01T00:00:00Z"},
                {"revision": "p1", "path": str(p1), "timestamp": "2026-01-02T00:00:00Z"},
            ]
            report = compare_revisions(entries, return_drop=2.0)
            fb = report["summary"]["first_breaches"][0]
            self.assertEqual(fb["revision"], "p1")
            self.assertTrue(fb["replay_command"].startswith("policydiff compare "))
            self.assertNotIn(str(p0), fb["replay_command"])
            generated = generate_replays(report, root / "replays", html_path=root / "tl.html")
            self.assertIn("p1", generated)
            self.assertTrue(generated["p1"].is_file())

    def test_cli_workflow_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store, [r0, r1, r2, r3] = self._build_four_revisions(root)
            for rev, path, kind, ts in (
                ("ckpt-000", r0, "checkpoint", "2026-01-01T00:00:00Z"),
                ("ckpt-010", r1, "checkpoint", "2026-01-02T00:00:00Z"),
                ("ckpt-020", r2, "commit", "2026-01-03T00:00:00Z"),
                ("ckpt-030", r3, "run", "2026-01-04T00:00:00Z"),
            ):
                proc = _run_cli(
                    "track", "add", str(path),
                    "--store", str(store),
                    "--revision", rev,
                    "--kind", kind,
                    "--timestamp", ts,
                    "--meta", f"rev={rev}",
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            # Duplicate revision rejected.
            dup = _run_cli(
                "track", "add", str(r0),
                "--store", str(store),
                "--revision", "ckpt-000",
            )
            self.assertNotEqual(dup.returncode, 0)
            self.assertIn("already exists", dup.stderr)

            # JSON report + --html (auto sibling replay dir) + --fail-on-breach
            html_out = root / "timeline.html"
            rep_json = _run_cli(
                "track", "report",
                "--store", str(store),
                "--return-drop", "4",
                "--duration-drop", "0.2",
                "--signal-gap", "0.3",
                "--json",
                "--html", str(html_out),
                "--fail-on-breach",
            )
            self.assertEqual(rep_json.returncode, 1, rep_json.stderr)
            payload = json.loads(rep_json.stdout)
            self.assertEqual(payload["summary"]["breached_episodes"], 2)
            self.assertTrue(html_out.is_file())
            sibling_dir = root / "timeline_replays"
            self.assertTrue((sibling_dir / "ckpt-010.html").is_file())

            # --fail-on-missing exits 1 even when no thresholds breach.
            rep_miss = _run_cli(
                "track", "report",
                "--store", str(store),
                "--fail-on-missing",
            )
            self.assertEqual(rep_miss.returncode, 1, rep_miss.stderr)
            self.assertIn("Missing coverage:", rep_miss.stdout)

            # Passing thresholds exit 0.
            rep_ok = _run_cli(
                "track", "report",
                "--store", str(store),
                "--return-drop", "100",
                "--fail-on-breach",
            )
            self.assertEqual(rep_ok.returncode, 0, rep_ok.stderr)

    def test_error_handling_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = _write_json(
                root / "r.json",
                [_make_episode(task="T", seed=1, name="r0")],
            )
            tracker = RevisionTracker(root / "history.json")
            with self.assertRaises(ValueError):
                tracker.add(rec, "", kind="commit")
            with self.assertRaises(ValueError):
                tracker.add(rec, "r0", kind="bogus")
            with self.assertRaises(ValueError):
                tracker.add(rec, "r0", timestamp="not-a-timestamp")
            with self.assertRaises(ValueError):
                tracker.add(root / "missing.json", "r0")
            with self.assertRaises(ValueError):
                tracker.report()  # empty store

            tracker.add(rec, "r0", kind="commit")
            with self.assertRaises(ValueError):
                tracker.add(rec, "r0", kind="commit")  # duplicate
            with self.assertRaises(ValueError):
                tracker.report(baseline="unknown")
            with self.assertRaises(ValueError):
                tracker.report(return_drop=-1.0)
            with self.assertRaises(ValueError):
                tracker.report(signal_gap=float("nan"))
            with self.assertRaises(ValueError):
                tracker.report(signals=["nonexistent_signal"])


if __name__ == "__main__":
    unittest.main()
