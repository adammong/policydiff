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
        # Unequal lengths (12 vs 22 frames at 10 Hz) keep late events and playback
        # through the longer run while restricting deltas and peak gap to shared samples.
        episode["signals"] = [["Gripper"], ["Force"]]
        episode["dt"] = 0.1
        episode["runs"][0]["name"] = "Short"
        episode["runs"][0]["frames"] = [
            [0, int(t < 5), 0.1, None] for t in range(12)
        ]
        episode["runs"][1]["name"] = "Long"
        episode["runs"][1]["frames"] = [
            [0, int(t < 15), 0.2 if t < 12 else 9.0, None] for t in range(22)
        ]
        unequal = root / "unequal.json"
        unequal.write_text(json.dumps(episode))
        page.set_viewport_size({"width": 1200, "height": 900})
        open_report("unequal.html", unequal)
        expect(slider).to_have_attribute("max", "21")
        events = page.get_by_label("Gripper events")
        expect(events.locator("option")).to_have_text(
            [
                "Gripper events",
                "Short · Close 1 · 0.50 s",
                "Long · Close 1 · 1.50 s",
            ]
        )
        events.select_option(index=1)
        expect(slider).to_have_value("5")
        events.select_option(index=2)
        expect(slider).to_have_value("15")
        expect(page.locator(".ended-badge")).to_have_text("Ended at 1.10 s")
        expect(page.locator("section code").first).to_have_text("Δ — (run ended)")
        expect(page.locator(".inspector td.ended").first).to_have_text("—")
        expect(page.locator("footer")).to_contain_text("Short ended at 1.10 s")
        expect(page.locator("footer")).to_contain_text("shared samples 0–11")
        # Confirm chart diff area ends at sharedEnd (11/21) while longer line reaches 21/21.
        bounds = page.evaluate(
            """() => {
              const xs = (pts) => pts.trim().split(/\\s+/).map(p => +p.split(',')[0]);
              const svg = document.querySelector('.chart svg');
              const poly = xs(svg.querySelector('polygon').getAttribute('points'));
              const lines = [...svg.querySelectorAll('polyline')].map(l => xs(l.getAttribute('points')));
              return { areaMax: Math.max(...poly), shortMax: Math.max(...lines[0]), longMax: Math.max(...lines[1]) };
            }"""
        )
        shared_x = 11 / 21 * 1000
        assert abs(bounds["areaMax"] - shared_x) < 0.1, bounds
        assert abs(bounds["shortMax"] - shared_x) < 0.1, bounds
        assert abs(bounds["longMax"] - 1000) < 0.1, bounds
        # Check ExtraChart also restricts delta to shared samples.
        page.get_by_label("Add signal", exact=True).select_option(label="Force")
        expect(page.locator("section code").nth(1)).to_have_text("Δ — (run ended)")
        page.get_by_text("Peak gap", exact=True).click()
        assert int(slider.input_value()) <= 11
        # Confirm late Force spike (9.0) after frame 11 does not alter shared peak gap (0.100).
        page.get_by_label("Signal", exact=True).select_option(label="Force")
        expect(page.locator("footer")).to_contain_text("Peak force gap was 0.100")
        page.get_by_label("Remove Gripper").click()
        # Scrub to the final frame of the longer run.
        slider.fill("21")
        expect(slider).to_have_value("21")
        expect(page.locator(".ended-badge")).to_have_text("Ended at 1.10 s")
        # Play across the boundary from frame 10 through frame 21 at 2x speed.
        slider.fill("10")
        page.get_by_label("Playback speed").select_option("2")
        page.get_by_role("button", name="Play", exact=True).click()
        expect(slider).to_have_value("21", timeout=5000)
        expect(page.locator(".ended-badge")).to_have_text("Ended at 1.10 s")
        # Mobile layout remains free of horizontal overflow with ended badge.
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1200, "height": 900})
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
