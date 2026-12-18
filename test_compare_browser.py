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
        add = page.get_by_label("Add signal", exact=True)
        add.select_option(label="Hip action")
        add.select_option(label="Reward")
        hip = page.get_by_label("Hip action replay frame")
        hip.press("ArrowLeft")
        expect(slider).to_have_value("301")
        expect(page.get_by_label("Reward replay frame")).to_have_value("301")
        page.get_by_label("Signal", exact=True).select_option(label="Hip action")
        expect(slider).to_have_value("301")
        expect(page.get_by_label("Torso height replay frame")).to_have_value("301")
        page.get_by_label("Remove Reward").click()
        expect(page.locator(".chart")).to_have_count(2)
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1200, "height": 900})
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

        pair = Path("tests/fixtures/format/valid/minimal_generic.json")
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
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
