"""What the viewer says about failures, and the controls used to inspect them.

Run with Playwright and Chromium installed: python tests/browser/test_failures_browser.py
"""
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

import policydiff
from policydiff.cli import render_episodes

PACKAGE = Path(policydiff.__file__).parent


def demo(name, models=False):
    raw = (PACKAGE / name).read_bytes()
    data = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
    episodes = data if isinstance(data, list) else [data]
    if not models:
        # Recordings with 3D models would open in the classic viewer.
        for ep in episodes:
            ep.pop("model", None)
            for run in ep["runs"]:
                run.pop("motion", None)
                run.pop("skeleton", None)
    return episodes


def pair(seed, a, b, lengths=(100, 100), dt=0.1):
    def run(name, outcome, length, offset):
        frames = [[0.0, (k % 10) / 10 + offset, None] for k in range(length)]
        return {"name": name, "source": "Test", "outcome": outcome, "score": 0.0,
                "has_rewards": False, "frames": frames}

    return {"seed": seed, "task": "outcomes", "dt": dt, "signals": [["x"], []],
            "runs": [run("A", a, lengths[0], 0.0), run("B", b, lengths[1], 0.01)]}


def idle_then_move(name, crash):
    """Idle, then motion. The two runs are identical for the first 300 samples."""
    frames = []
    for k in range(600):
        x = max(0, k - 100) * 0.01
        if crash and k >= 300:
            x += (k - 300) * 0.2
        frames.append([0.0, x, None])
    return {"name": name, "source": "Test", "outcome": "Recorded", "score": 0.0, "frames": frames}


def main():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        slider = page.get_by_label("Replay frame", exact=True)
        chips = page.locator("aside .flag-chip")
        outcomes = page.locator(".run-outcome")
        filters = page.get_by_label("Filter episodes", exact=True)

        def open_episodes(episodes, **options):
            report = Path(tmp) / "report.html"
            report.write_text(render_episodes(json.loads(json.dumps(episodes)), **options), encoding="utf8")
            page.goto("about:blank")
            page.goto(report.as_uri())

        def seed(n):
            return page.locator(".episode-item").filter(has_text=f"Seed {n}")

        # 1 and 2. G1: a fall without a time is not given one, and both sides are flagged.
        open_episodes(demo("humanoid.json.gz"))
        expect(seed(0).locator(".flag-early-stop")).to_have_text(["Candidate: Fell"])
        expect(seed(1).locator(".flag-early-stop")).to_have_text(["Candidate: Fell", "Baseline: Collision"])
        # A candidate-only failure sorts first.
        expect(page.locator(".episode-item").first).to_contain_text("Seed 0")
        fell = seed(0).get_by_role("button", name="Candidate: Fell")
        title = fell.get_attribute("title")
        assert "time not recorded" in title and "18.00" not in title, title
        fell.click()
        expect(slider).to_have_value("0")
        expect(outcomes).to_have_text(["Reached goal", "Fell · time not recorded"])
        seed(1).locator("button[aria-pressed]").click()
        expect(outcomes).to_have_text(["Collision · time not recorded", "Fell · time not recorded"])

        # 2. Hopper: the baseline's falls are early stops, with the time each recording ended.
        open_episodes(demo("episodes.json"))
        filters.select_option("early-stop")
        expect(page.locator(".episode-item")).to_have_count(5)
        seed(42).get_by_role("button", name="Baseline: Terminated").click()
        expect(slider).to_have_value("302")
        expect(outcomes).to_have_text(["Terminated · recording ended at 2.42 s", "Time limit"])

        # 1 and 2. Outcome texts: stated steps count from 1, and success or a negation is no failure.
        open_episodes([
            pair(1, "Reached goal", "Failed: fell at step 90"),
            pair(2, "Reached (collision)", "No success in 100 steps"),
            pair(3, "Success at step 50", "Time limit", lengths=(50, 100)),
            pair(4, "Reached goal, no collision", "Recorded"),
            pair(5, "Time limit", "Recorded", lengths=(100, 40)),
            pair(6, "Failed: fell at step 500", "Time limit"),
        ])
        stated = seed(1).get_by_role("button", name="Candidate: Failed: fell at step 90")
        assert "at 8.90 s" in stated.get_attribute("title")
        stated.click()
        expect(slider).to_have_value("89")
        expect(seed(2).locator(".flag-early-stop")).to_have_text(
            ["Candidate: No success in 100 steps", "Baseline: Reached (collision)"])
        expect(seed(1).locator(".flag-early-stop")).to_have_count(1)
        expect(seed(3).locator(".flag-early-stop")).to_have_count(0)
        expect(seed(4).locator(".flag-early-stop")).to_have_count(0)
        seed(5).get_by_role("button", name="Candidate: ended early").click()
        expect(slider).to_have_value("39")
        expect(outcomes).to_have_text(["Time limit", "Outcome not recorded · recording ended at 3.90 s"])
        # A step past the end of the run is not a time.
        assert "time not recorded" in seed(6).locator(".flag-early-stop").get_attribute("title")

        # 3. At the default, the gap flag separates the bundled demos.
        flagged = {}
        for name in ("episodes.json", "arm.json.gz", "humanoid.json.gz",
                     "quadruped.json.gz", "bimanual.json.gz"):
            episodes = demo(name)
            # A single episode has no navigator, so list it twice.
            open_episodes(episodes * 2 if len(episodes) == 1 else episodes)
            flagged[name] = page.locator("aside .flag-threshold").count()
        assert flagged == {"episodes.json": 0, "arm.json.gz": 0, "humanoid.json.gz": 2,
                           "quadruped.json.gz": 0, "bimanual.json.gz": 0}, flagged
        open_episodes(demo("quadruped.json.gz"))
        gap = page.get_by_label("Violation threshold", exact=True)
        expect(gap).to_have_value("40")
        gap.fill("30")
        expect(page.locator("aside .flag-threshold")).to_have_text([re.compile("^Gap > 30% on ")])

        # 4. Arrow keys work after clicking a button or the chart; Space still activates controls.
        open_episodes(demo("episodes.json"))
        play = page.locator("button.play")
        seed(42).locator("button[aria-pressed]").click()
        page.get_by_label("Previous frame").click()
        expect(slider).to_have_value("301")
        page.keyboard.press("ArrowRight")
        expect(slider).to_have_value("302")
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("ArrowLeft")
        expect(slider).to_have_value("300")
        slider.click()
        before = int(slider.input_value())
        page.keyboard.press("ArrowRight")
        expect(slider).to_have_value(str(before + 1))
        page.keyboard.press("Space")
        expect(play).to_have_attribute("aria-label", "Pause")
        page.keyboard.press("Space")
        expect(play).to_have_attribute("aria-label", "Play")
        for heading, details in (("First divergence", ".divergence"), ("Bookmarks", ".bookmarks"),
                                 ("All diverging signals", ".divergence-list")):
            page.locator(details + " summary").focus()
            page.keyboard.press("Space")
            expect(page.locator(details)).to_have_attribute("open", "")
            expect(play).to_have_attribute("aria-label", "Play")
        before = int(slider.input_value())
        page.keyboard.press("ArrowRight")
        expect(slider).to_have_value(str(before + 1))
        note = page.get_by_label("Bookmark note")
        note.fill("ab")
        note.press("ArrowLeft")
        note.press("Space")
        expect(note).to_have_value("a b")
        page.get_by_label("Playback speed").focus()
        page.keyboard.press("ArrowLeft")
        expect(slider).to_have_value(str(before + 1))
        page.get_by_label("Next frame").focus()
        page.keyboard.press("Space")
        expect(slider).to_have_value(str(before + 2))
        expect(play).to_have_attribute("aria-label", "Play")
        chip = seed(19).locator(".flag-chip").first
        chip.focus()
        page.keyboard.press("Space")
        expect(play).to_have_attribute("aria-label", "Play")

        # 5. The chart labels its top, middle and bottom, beside the plot.
        page.get_by_label("Add signal", exact=True).select_option(label="Hip action")
        for width in (420, 1440):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
            for chart in page.locator(".chart").all():
                labels = chart.locator(".y-axis span")
                expect(labels).to_have_count(3)
                values = [float(text.replace("−", "-")) for text in labels.all_inner_texts()]
                assert values[0] > values[1] > values[2], values
                plot = chart.locator("svg").bounding_box()
                boxes = [label.bounding_box() for label in labels.all()]
                assert all(b["x"] >= 0 and b["x"] + b["width"] <= plot["x"] for b in boxes), (width, boxes)
                assert all(a["y"] + a["height"] <= b["y"] for a, b in zip(boxes, boxes[1:])), (width, boxes)
        page.set_viewport_size({"width": 1440, "height": 900})

        # 6. Runs that start alike are not offset by "Motion start".
        open_episodes([{"seed": 1, "task": "onset", "dt": 0.01, "signals": [["x"], []],
                        "runs": [idle_then_move("A", False), idle_then_move("B", True)]}])
        page.get_by_label("Alignment", exact=True).select_option("start")
        clocks = page.get_by_label("Aligned clocks").inner_text()
        a, b = re.findall(r"[\d.]+(?= s)", clocks)
        assert a == b, clocks

        # 1. The classic viewer's header gives the recording's length, not the time of the outcome.
        open_episodes(demo("quadruped.json.gz", models=True), classic=True)
        expect(page.locator(".panel.a .status")).to_have_text("Collision · recording 18.040 s")

        assert not errors, errors
        browser.close()
        print("PASS failure flags, outcomes, gap flag, keyboard, chart axis and motion start")


if __name__ == "__main__":
    main()
