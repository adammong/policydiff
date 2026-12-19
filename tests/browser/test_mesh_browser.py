"""Exercise both built-in demos using Chromium, including real WebGL rendering."""

import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw, TemporaryDirectory() as temp:
        browser = pw.chromium.launch(
            executable_path=shutil.which("chromium"), args=["--no-sandbox"]
        )
        p = browser.new_page(viewport=dict(width=1280, height=980))
        p.set_default_timeout(7000)
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(os.getenv("POLICYDIFF_URL", "http://127.0.0.1:8765/"))
        assert p.locator(".heatRow").count() == 3
        assert p.locator("#c0").evaluate("c=>!!c.getContext('webgl2')")
        p.select_option("#heatMode", "replay")
        p.locator(".heatRow button").first.click()
        assert p.input_value("#seek") == "142"
        assert "on" in p.get_attribute("#replay", "class")
        p.locator("#seek").press("End")
        assert "Outside" in p.inner_text("#heatStatus")
        assert p.locator(".heatRow output").first.inner_text() == "—"
        p.select_option("#changeRobot", "arm")
        assert p.locator(".heatRow").count() == 6
        assert p.locator(".heatRow output").nth(2).inner_text() == "0.324 rad"
        assert p.evaluate("ep.model.geoms.length") == 20
        assert (
            p.evaluate(
                "Object.values(ep.model.meshes).reduce((s,m)=>s+m.faces.length/3,0)"
            )
            == 121783
        )
        c = p.locator("#c0")
        # The orange forearm is centered just left of the default camera target.
        box = c.bounding_box()
        c.click(position={"x": box["width"]*.395, "y": box["height"]*.48})
        assert p.input_value("#signal")=="3",p.input_value("#signal")
        hot = c.screenshot()
        p.click("#heatToggle")
        assert hot != c.screenshot()
        p.click("#heatToggle")
        p.locator(".heatRow button").nth(2).click()
        assert p.input_value("#seek") == "164"
        assert p.input_value("#signal") == "3"
        p.select_option("#heatMode", "control")
        p.locator(".heatRow button").nth(2).click()
        assert p.input_value("#signal") == "9"
        before = p.locator("#c1").screenshot()
        c.hover()
        p.mouse.down()
        p.mouse.move(460, 320, steps=4)
        p.mouse.up()
        assert p.locator("#c1").screenshot() != before
        p.click("#resetView")
        p.click("#overlay")
        assert p.locator(".scene").count() == 1
        p.click("#split")
        with p.expect_download() as download:
            p.click("#exportBtn")
        path = Path(temp) / "mesh.json"
        download.value.save_as(path)
        p.select_option("#changeRobot", "demo")
        p.click("#importBtn")
        p.set_input_files("#file", path)
        p.wait_for_selector("#modal", state="hidden")
        assert p.locator(".heatRow").count() == 6
        p.set_viewport_size(dict(width=390, height=860))
        assert p.evaluate("document.documentElement.scrollWidth") <= 390
        assert not errors, errors
        print(
            "PASS 3D, heat, replay, end of overlap, overlay, synchronized orbit, import, mobile"
        )
