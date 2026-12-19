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
        # Replay loop interval controls and synchronized chart bands.
        loop_toggle = page.get_by_role("button", name="Loop", exact=True)
        loop_start = page.get_by_label("Loop start", exact=True)
        loop_end = page.get_by_label("Loop end", exact=True)
        clear_loop = page.get_by_label("Clear loop", exact=True)
        expect(loop_toggle).to_be_disabled()
        expect(clear_loop).to_be_disabled()
        loop_start.fill("200")
        loop_end.fill("190")
        expect(loop_toggle).to_be_disabled()
        expect(page.get_by_role("status")).to_contain_text("Start must be < end")
        expect(page.locator(".chart .loop-band")).to_have_count(0)
        # Quick capture captures current frame (184).
        page.get_by_label("Set loop start", exact=True).click()
        expect(loop_start).to_have_value("184")
        loop_start.fill("180")
        loop_end.fill("195")
        expect(page.locator(".chart .loop-band")).to_have_count(2)
        expect(loop_toggle).to_be_enabled()
        page.get_by_text("Peak gap", exact=True).click()
        expect(slider).to_have_value("163")
        page.get_by_label("Playback speed", exact=True).select_option("2")
        loop_toggle.click()
        expect(loop_toggle).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".chart .loop-band.active")).to_have_count(2)
        page.get_by_role("button", name="Play", exact=True).click()
        samples = []
        wrapped = False
        for _ in range(25):
            page.wait_for_timeout(20)
            p_val, s_val, insp = page.evaluate(
                """() => {
                    const p = document.querySelector('input[aria-label="Replay frame"]');
                    const s = document.querySelector('input[aria-label="Torso height replay frame"]');
                    const b = document.querySelector('.inspector b');
                    return [Number(p.value), Number(s.value), b ? b.textContent : ''];
                }"""
            )
            assert s_val == p_val, f"Desynced charts: primary={p_val} stacked={s_val}"
            assert insp == f"Frame {p_val}", f"Desynced inspector: {insp} vs {p_val}"
            assert 180 <= p_val <= 195, f"Loop escaped bounds: {p_val}"
            if samples and p_val < samples[-1]:
                wrapped = True
            samples.append(p_val)
        assert wrapped, f"Expected loop to wrap within [180, 195], got {samples}"
        expect(page.get_by_role("button", name="Pause", exact=True)).to_be_visible()
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1200, "height": 900})
        page.get_by_role("button", name="Pause", exact=True).click()
        paused_frame = slider.input_value()
        expect(page.locator(".inspector b").first).to_have_text(f"Frame {paused_frame}")
        clear_loop.click()
        expect(page.locator(".chart .loop-band")).to_have_count(0)
        expect(loop_start).to_have_value("")
        expect(loop_end).to_have_value("")
        expect(loop_toggle).to_be_disabled()
        expect(loop_toggle).to_have_attribute("aria-pressed", "false")
        # Switching to a shorter episode resets invalid loop bounds.
        loop_start.fill("290")
        loop_end.fill("300")
        loop_toggle.click()
        expect(page.locator(".chart .loop-band.active")).to_have_count(2)
        page.locator("aside button").filter(has_text="Seed 88").click()
        expect(loop_start).to_have_value("")
        expect(loop_end).to_have_value("")
        expect(loop_toggle).to_be_disabled()
        expect(loop_toggle).to_have_attribute("aria-pressed", "false")
        expect(page.locator(".chart .loop-band")).to_have_count(0)
        # Return to Seed 42 for remaining playback checks.
        page.locator("aside button").filter(has_text="Seed 42").click()
        page.get_by_label("Add signal", exact=True).select_option(label="Hip action")
        page.get_by_text("First divergence", exact=True).click()
        page.get_by_label("Playback speed", exact=True).select_option("1")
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
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
