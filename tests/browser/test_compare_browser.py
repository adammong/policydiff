"""Exercise the installed React comparison without a server or Node."""
import json
from pathlib import Path
import re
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

        # URL fragment persistence across reload (Seed 42, signal, extra, frame 183).
        page.set_viewport_size({"width": 1200, "height": 900})
        page.locator("aside button").filter(has_text="Seed 42").click()
        page.get_by_label("Signal", exact=True).select_option(label="Hip action")
        slider.fill("183")
        expect(slider).to_have_value("183")
        page.get_by_label("Add signal", exact=True).select_option(label="Torso height")
        expect(page.locator(".chart")).to_have_count(2)
        expect(page).to_have_url(re.compile(r".*#.*seed=42.*"))
        hash_before = page.evaluate("window.location.hash")
        assert "signal=Hip+action" in hash_before, hash_before
        assert "extra=Torso+height" in hash_before, hash_before
        assert "frame=183" in hash_before, hash_before
        page.reload()
        expect(page.locator("aside button").filter(has_text="Seed 42")).to_have_attribute(
            "aria-pressed", "true"
        )
        hip_option = page.evaluate(
            "() => [...document.querySelector('select[aria-label=\"Signal\"]').options].find(o => o.text === 'Hip action').value"
        )
        expect(page.get_by_label("Signal", exact=True)).to_have_value(hip_option)
        expect(slider).to_have_value("183")
        expect(page.locator(".chart")).to_have_count(2)
        expect(page.get_by_label("Torso height replay frame")).to_have_value("183")

        # Annotated bookmarks: add, persist across reload, jump, mobile width, delete.
        page.get_by_text("Bookmarks", exact=False).first.click()
        page.get_by_label("Bookmark note").fill("Hip kick divergence")
        page.get_by_role("button", name="Add bookmark").click()
        expect(page.locator(".bookmark-item")).to_have_count(1)
        expect(page.locator(".bookmark-item")).to_contain_text("Seed 42 · Hip action")
        expect(page.locator(".bookmark-item")).to_contain_text("1.46 s")
        expect(page.locator(".bookmark-item")).to_contain_text("Hip kick divergence")
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1200, "height": 900})
        # Copy link button works on file:// (via Clipboard API or execCommand fallback).
        page.get_by_role("button", name="Copy link", exact=True).click()
        expect(page.get_by_role("button", name="Copied", exact=True)).to_be_visible()
        # Switch away to another episode and frame, then reload.
        page.locator("aside button").filter(has_text="Seed 7").click()
        slider.fill("10")
        expect(slider).to_have_value("10")
        page.reload()
        expect(page.locator("aside button").filter(has_text="Seed 7")).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(slider).to_have_value("10")
        page.get_by_text("Bookmarks (1)", exact=True).click()
        # Click bookmark to jump back to exact episode, signal, and frame.
        page.locator(".bookmark-jump").first.click()
        expect(page.locator("aside button").filter(has_text="Seed 42")).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(page.get_by_label("Signal", exact=True)).to_have_value(hip_option)
        expect(slider).to_have_value("183")
        # Delete bookmark and verify removal persists across reload.
        page.locator(".bookmark-item button[title='Delete bookmark']").click()
        expect(page.locator(".bookmark-item")).to_have_count(0)
        page.reload()
        expect(page.get_by_text("Bookmarks", exact=True)).to_be_visible()

        # Respond to hashchange events directly.
        page.evaluate("window.location.hash = '#seed=7&signal=Reward&frame=55'")
        expect(page.locator("aside button").filter(has_text="Seed 7")).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(slider).to_have_value("55")
        expect(page.locator("footer")).to_contain_text("reward")

        # Stale/invalid hash: graceful fallback + visible status notice + zero JS errors.
        stale_url = (
            (root / "demo.html").as_uri()
            + "#seed=9999&signal=MissingSignal&frame=99999&bookmarks=not-valid-json"
        )
        page.goto(stale_url)
        notice = page.locator(".notice[role='status']")
        expect(notice).to_be_visible()
        expect(notice).to_contain_text("Link adjusted")
        expect(notice).to_contain_text("episode not found")
        expect(notice).to_contain_text("signal reset")
        expect(notice).to_contain_text("clamped")
        expect(notice).to_contain_text("invalid bookmarks")
        expect(page.locator("aside button").first).to_have_attribute("aria-pressed", "true")
        page.set_viewport_size({"width": 375, "height": 800})
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
        page.set_viewport_size({"width": 1200, "height": 900})
        page.get_by_label("Dismiss notice").click()
        expect(notice).to_have_count(0)

        # Malformed bookmark array entry and corrupt percent-encoding never throw.
        page.goto(
            (root / "demo.html").as_uri()
            + "#seed=42&bookmarks=%5B%7B%22bad%22%3Atrue%7D%5D"
        )
        expect(page.locator(".notice[role='status']")).to_contain_text("skipped 1 invalid bookmark")
        page.goto((root / "demo.html").as_uri() + "#%E0%A4%A")
        expect(page.locator(".notice[role='status']")).to_be_visible()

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
