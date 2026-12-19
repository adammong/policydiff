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

        # Failure navigator: rank suspicious & unscored episodes ahead of clean ones.
        navigator_episodes = [
            {
                "task": "Navigator",
                "signals": [["Gripper", "Position"], ["Force"]],
                "seed": 4,
                "dt": 0.1,
                "runs": [
                    {
                        "name": "Baseline",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 10.0,
                        "has_rewards": True,
                        "frames": [[0.5, 1.0, 0.1, 0.0, None] for _ in range(20)],
                    },
                    {
                        "name": "Candidate",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 10.5,
                        "has_rewards": True,
                        "frames": [[0.525, 1.0, 0.15, 0.0, None] for _ in range(20)],
                    },
                ],
            },
            {
                "task": "Navigator",
                "signals": [["Gripper", "Position"], ["Force"]],
                "seed": 3,
                "dt": 0.1,
                "runs": [
                    {
                        "name": "Baseline",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 10.0,
                        "has_rewards": True,
                        "frames": [[0.5, 1.0, 0.0, 0.0, None] for _ in range(20)],
                    },
                    {
                        "name": "Candidate",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 10.0,
                        "has_rewards": True,
                        "frames": [
                            [0.5, 1.0, 0.0 if t < 10 else 1.2, 0.0, None]
                            for t in range(20)
                        ],
                    },
                ],
            },
            {
                "task": "Navigator",
                "signals": [["Gripper", "Position"], ["Force"]],
                "seed": 2,
                "dt": 0.1,
                "runs": [
                    {
                        "name": "Baseline",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 0.0,
                        "has_rewards": False,
                        "frames": [[0.0, 1.0, 0.2, 0.1, None] for _ in range(20)],
                    },
                    {
                        "name": "Candidate",
                        "source": "Simulation",
                        "outcome": "Terminated",
                        "score": 0.0,
                        "has_rewards": False,
                        "frames": [[0.0, 1.0, 0.2, 0.1, None] for _ in range(8)],
                    },
                ],
            },
            {
                "task": "Navigator",
                "signals": [["Gripper", "Position"], ["Force"]],
                "seed": 1,
                "dt": 0.1,
                "runs": [
                    {
                        "name": "Baseline",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 0.0,
                        "has_rewards": False,
                        "frames": [
                            [0.0, 1.0 if t < 5 else 0.0, 0.0, 0.0, None]
                            for t in range(16)
                        ],
                    },
                    {
                        "name": "Candidate",
                        "source": "Simulation",
                        "outcome": "Time limit",
                        "score": 0.0,
                        "has_rewards": False,
                        "frames": [[0.0, 1.0, 0.0, 0.0, None] for _ in range(16)],
                    },
                ],
            },
        ]
        nav_path = root / "navigator.json"
        nav_path.write_text(json.dumps(navigator_episodes))
        page.set_viewport_size({"width": 1200, "height": 900})
        open_report("navigator.html", nav_path)
        ep_buttons = page.locator("aside button")
        expect(ep_buttons).to_have_count(4)
        # Flagged episodes (including unscored and delta=0) rank ahead of clean Seed 4.
        expect(ep_buttons.nth(0)).to_contain_text("Seed 1")
        expect(ep_buttons.nth(0)).to_contain_text("Unscored")
        expect(ep_buttons.nth(1)).to_contain_text("Seed 2")
        expect(ep_buttons.nth(1)).to_contain_text("Unscored")
        expect(ep_buttons.nth(2)).to_contain_text("Seed 3")
        expect(ep_buttons.nth(3)).to_contain_text("Seed 4")
        expect(page.locator("aside")).to_contain_text("Missed Close 1")
        expect(page.locator("aside")).to_contain_text("Early stop")
        expect(page.locator("aside")).to_contain_text("Gap > 0.50 on Position")

        # Filters narrow the list accurately.
        filter_select = page.get_by_label("Filter episodes", exact=True)
        filter_select.select_option(label="Early stops")
        expect(ep_buttons).to_have_count(1)
        expect(ep_buttons.nth(0)).to_contain_text("Seed 2")
        filter_select.select_option(label="Missed milestones")
        expect(ep_buttons).to_have_count(1)
        expect(ep_buttons.nth(0)).to_contain_text("Seed 1")
        filter_select.select_option(label="Threshold violations")
        expect(ep_buttons).to_have_count(2)
        # Raising threshold dynamically removes violations.
        threshold_input = page.get_by_label("Violation threshold", exact=True)
        threshold_input.fill("1.5")
        expect(ep_buttons).to_have_count(0)
        expect(page.locator("aside")).to_contain_text("No matching episodes")
        threshold_input.fill("0.5")
        expect(ep_buttons).to_have_count(2)
        filter_select.select_option(label="All")
        expect(ep_buttons).to_have_count(4)

        # Sorting by return puts scored episodes ahead of unscored ones.
        page.get_by_label("Sort episodes", exact=True).select_option(label="Return change")
        expect(ep_buttons.nth(0)).to_contain_text("Seed 3")
        expect(ep_buttons.nth(1)).to_contain_text("Seed 4")
        page.get_by_label("Sort episodes", exact=True).select_option(label="Suspicious")
        expect(ep_buttons.nth(0)).to_contain_text("Seed 1")

        # Clicking flagged reasons / episodes jumps straight to the relevant frame and signal.
        page.locator("aside .flag-chip", has_text="Gap > 0.50 on Position").click()
        expect(slider).to_have_value("10")
        expect(page.get_by_label("Signal", exact=True)).to_have_value("1")
        page.locator("aside .flag-chip", has_text="Early stop").click()
        expect(slider).to_have_value("7")
        page.locator("aside .flag-chip", has_text="Missed Close 1").click()
        expect(slider).to_have_value("5")
        expect(page.get_by_label("Signal", exact=True)).to_have_value("0")

        # Mobile width check with Failure navigator open.
        page.set_viewport_size({"width": 375, "height": 800})
        page.locator(".navigator-mobile summary").click()
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)

        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
