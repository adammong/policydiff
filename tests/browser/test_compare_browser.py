"""Exercise the installed React comparison without a server or Node."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


def main():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        root = Path(tmp)
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        def open_report(name, *sources):
            report = root / name
            subprocess.run(
                [sys.executable, "-m", "policydiff", "compare", *sources, "--html", report],
                check=True,
            )
            page.goto(report.as_uri())

        open_report("demo.html")
        expect(page.locator("canvas")).to_be_visible()
        expect(page.locator("aside button")).to_have_count(6)
        page.locator("aside button").filter(has_text="Seed 42").click()
        slider = page.get_by_label("Replay frame", exact=True)
        expect(slider).to_have_value("302")
        page.get_by_label("Previous frame").click()
        expect(slider).to_have_value("301")
        page.get_by_text("Peak gap", exact=True).click()
        expect(slider).to_have_value("302")
        page.get_by_text("First divergence", exact=True).click()
        page.get_by_text("Jump to 1.464 s", exact=True).click()
        expect(slider).to_have_value("183")
        add = page.get_by_label("Add signal", exact=True)
        add.select_option(label="Hip action")
        add.select_option(label="Reward")
        hip = page.get_by_label("Hip action replay frame")
        hip.press("ArrowRight")
        expect(slider).to_have_value("184")
        expect(page.get_by_label("Reward replay frame")).to_have_value("184")
        page.get_by_label("Signal", exact=True).select_option(label="Hip action")
        expect(slider).to_have_value("184")
        expect(page.get_by_label("Torso height replay frame")).to_have_value("184")
        page.get_by_label("Remove Reward").click()
        expect(page.locator(".chart")).to_have_count(2)
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1200, "height": 900})
        page.get_by_text("First divergence", exact=True).click()
        page.get_by_text("Overlay", exact=True).click()
        expect(page.get_by_text("Split", exact=True)).to_be_visible()
        page.get_by_role("button", name="Play", exact=True).click()
        expect(slider).not_to_have_value("302")
        page.get_by_role("button", name="Pause").click()
        page.get_by_label("Signal", exact=True).select_option(label="Hip action")
        expect(page.locator("footer")).to_contain_text("hip action")
        page.set_viewport_size({"width": 375, "height": 800})
        page.get_by_label("Episode", exact=True).select_option(index=0)
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)

        pair = Path(__file__).resolve().parents[1] / "fixtures/format/valid/minimal_generic.json"
        open_report("paired.html", pair)
        expect(page.locator("footer")).to_contain_text("0.020")
        episode = json.loads(pair.read_text())[0]
        sources = []
        for i, run in enumerate(episode["runs"]):
            run["name"] += "</script><script>throw Error()</script>"
            source = root / f"{i}.json"
            source.write_text(json.dumps(dict(episode, runs=[run])))
            sources.append(source)
        open_report("separate.html", *sources)
        expect(page.locator("header")).to_contain_text("Baseline</script>")
        expect(page.locator("section code")).to_contain_text("+0.020")
        # A sustained drop in each gripper signal is a separate jump target.
        episode["signals"][0] = ["Gripper"]
        episode["dt"] = 0.1
        for i, run in enumerate(episode["runs"]):
            run["name"] = f"Robot {i}"
            run["frames"] = [[0, int(t < 4 + i), 0, None] for t in range(12)]
        gripper = root / "gripper.json"
        gripper.write_text(json.dumps(episode))
        open_report("events.html", gripper)
        expect(page.locator("aside")).to_have_count(0)
        expect(slider).to_have_value("4")
        page.get_by_label("Gripper events").select_option(index=2)
        expect(slider).to_have_value("5")
        # Ignore spikes, equality and samples beyond the shared interval.
        episode["signals"][0] = ["Position"]
        for run, values in zip(episode["runs"], ([0] * 5, [1, 0.1, 0, 1, 1, 1])):
            run["frames"] = [[0, v, 0, None] for v in values]
        spike = root / "spike.json"
        spike.write_text(json.dumps(episode))
        open_report("spike.html", spike)
        page.get_by_text("First divergence", exact=True).click()
        duration = page.get_by_label("Duration in milliseconds")
        duration.fill("200")
        page.get_by_text("Jump to 0.300 s", exact=True).click()
        expect(slider).to_have_value("3")
        duration.fill("201")
        expect(page.get_by_role("status")).to_have_text("No sustained gap")
        duration.fill("0")
        page.get_by_label("Gap threshold").fill("1")
        expect(page.get_by_role("status")).to_have_text("No sustained gap")
        # Generic episode without paired milestones disables Milestones option.
        alignment = page.get_by_label("Alignment", exact=True)
        expect(alignment.locator('option[value="milestone"]')).to_be_disabled()
        expect(alignment.locator('option[value="start"]')).to_be_enabled()
        expect(alignment.locator('option[value="phase"]')).to_be_enabled()

        # SO-101-style dual-trial recording: Close 1 at 5.57 s (A) and 8.33 s (B), 100 Hz.
        import math

        def make_trial(name, total, idle_s, close_s, open_s):
            dt = 0.01
            frames = []
            for i in range(total):
                t = i * dt
                if t <= idle_s:
                    arm = 0.0
                elif t < close_s:
                    u = (t - idle_s) / (close_s - idle_s)
                    arm = 0.5 * (1.0 - math.cos(math.pi * u))
                elif t < open_s:
                    u = (t - close_s) / (open_s - close_s)
                    arm = 1.0 - 0.3 * u
                else:
                    u = min(1.0, (t - open_s) / 1.5)
                    arm = 0.7 * (1.0 - 0.7 * u)
                closed = close_s <= t < open_s
                grip = 0.05 if closed else 0.95
                frames.append([0.0, round(arm, 5), grip, round(arm, 5), grip, None])
            return {
                "name": name,
                "source": "Hardware",
                "outcome": "Placed cube",
                "score": 1.0,
                "frames": frames,
            }

        so101_ep = {
            "task": "SO-101 Pick Cube",
            "seed": 1,
            "dt": 0.01,
            "signals": [["Arm joint", "Gripper"], ["Arm joint", "Gripper"]],
            "runs": [
                make_trial("pi0.5", 950, 1.00, 5.57, 7.57),
                make_trial("SmolVLA", 1230, 1.80, 8.33, 10.33),
            ],
        }
        # Include a second episode without milestones to verify safe sync reset.
        no_ms_ep = {
            "task": "No Milestones",
            "seed": 2,
            "dt": 0.01,
            "signals": [["Position"], ["Command"]],
            "runs": [
                {"name": "A", "source": "Sim", "outcome": "Done", "score": 0.0, "frames": [[0, i * 0.01, 0, None] for i in range(100)]},
                {"name": "B", "source": "Sim", "outcome": "Done", "score": 0.0, "frames": [[0, i * 0.01, 0, None] for i in range(100)]},
            ],
        }
        so101_path = root / "so101.json"
        so101_path.write_text(json.dumps([so101_ep, no_ms_ep]))
        page.set_viewport_size({"width": 1280, "height": 800})
        open_report("so101.html", so101_path)
        page.locator("aside button").filter(has_text="SO-101 Pick Cube").click()
        # Initial Raw time lands on Close 1 (5.57 s) with large raw-time peak gap.
        expect(alignment).to_have_value("time")
        expect(slider).to_have_value("557")
        expect(page.locator(".tools code")).to_contain_text("5.570 s")
        expect(page.locator("footer")).to_contain_text("0.900")
        expect(page.locator("section code").first).to_contain_text("+0.900")
        # Record raw-time peak gap for Arm joint so we can confirm DTW collapses it.
        page.get_by_label("Signal", exact=True).select_option(label="Arm joint")
        raw_arm_footer = page.locator("footer").inner_text()
        raw_arm_gap = float(raw_arm_footer.split("was ")[1].split(" at ")[0])
        assert raw_arm_gap > 0.4, raw_arm_footer
        page.get_by_label("Signal", exact=True).select_option(label="Gripper")
        # Stack Arm joint chart to verify ExtraChart tracks aligned samples.
        page.get_by_label("Add signal", exact=True).select_option(label="Arm joint")

        # Switch to Motion start: both clocks appear and match policydiff.milestones.motion_onsets().
        from policydiff.milestones import motion_onsets

        onset_a, onset_b = motion_onsets(so101_ep)
        expected_b = (557 + (onset_b - onset_a)) * 0.01
        alignment.select_option("start")
        expect(page.get_by_label("Aligned clocks")).to_contain_text(
            f"A: 5.57 s · B: {expected_b:.2f} s"
        )
        expect(page.locator("footer")).to_contain_text("Motion start")
        expect(page.locator("footer")).to_contain_text("matched samples")

        # Switch to Milestones: Close 1 aligns 5.57 s vs 8.33 s and Δ is 0.000 at the matched pair.
        alignment.select_option("milestone")
        expect(page.get_by_label("Aligned clocks")).to_contain_text("A: 5.57 s · B: 8.33 s")
        expect(page.locator("section code").first).to_contain_text("0.000")
        expect(page.locator("footer")).to_contain_text("Milestones on Gripper (2 paired)")
        expect(page.locator("footer")).to_contain_text("matched samples")
        # One frame earlier, baseline is waiting at Close 1 while candidate finishes approaching.
        page.get_by_label("Previous frame").click()
        expect(page.locator("figure code").first).to_contain_text("Waiting at Close 1")
        page.get_by_label("Next frame").click()
        expect(page.get_by_label("Aligned clocks")).to_contain_text("A: 5.57 s · B: 8.33 s")

        # Switch to Phase (DTW): both clocks update and DTW sharply reduces the Arm joint peak gap.
        alignment.select_option("phase")
        expect(page.get_by_label("Aligned clocks")).to_contain_text("A: 5.57 s")
        expect(page.locator("footer")).to_contain_text("Phase (DTW)")
        expect(page.locator("footer")).to_contain_text("matched samples")
        page.get_by_label("Signal", exact=True).select_option(label="Arm joint")
        dtw_arm_footer = page.locator("footer").inner_text()
        dtw_arm_gap = float(dtw_arm_footer.split("was ")[1].split(" at ")[0])
        assert dtw_arm_gap < raw_arm_gap * 0.25, (raw_arm_gap, dtw_arm_gap, dtw_arm_footer)
        page.get_by_label("Signal", exact=True).select_option(label="Gripper")
        # ExtraChart clock/delta updates when scrubbing in Phase (DTW).
        arm_slider = page.get_by_label("Arm joint replay frame")
        arm_slider.press("ArrowRight")
        expect(page.get_by_label("Aligned clocks")).to_contain_text("A:")
        # Mobile width check with alignment active + stacked extra chart.
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1280, "height": 800})

        # Switch back to Raw time: single clock (preserving A's 5.58 s frame) and original 0.900 gap restore cleanly.
        alignment.select_option("time")
        expect(page.locator(".tools code")).to_contain_text("5.580 s / 9.490 s")
        expect(page.get_by_label("Aligned clocks")).to_have_count(0)
        expect(page.locator("footer")).to_contain_text("0.900")

        # Switching to an episode without milestones resets milestone alignment safely to Raw time.
        alignment.select_option("milestone")
        expect(alignment).to_have_value("milestone")
        page.locator("aside button").filter(has_text="No Milestones").click()
        expect(alignment).to_have_value("time")
        expect(alignment.locator('option[value="milestone"]')).to_be_disabled()

        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
