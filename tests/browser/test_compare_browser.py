"""Exercise the installed React comparison without a server or Node."""
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image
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
        page.get_by_role("button", name="Analyze", exact=True).click()
        page.get_by_label("Loop settings").click()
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
        # Playback spans the longer run, so bounds past the shorter run's end
        # (Seed 88 SAC ends at frame 294) stay valid after switching episodes.
        loop_start.fill("290")
        loop_end.fill("300")
        loop_toggle.click()
        expect(page.locator(".chart .loop-band.active")).to_have_count(2)
        page.locator("aside button").filter(has_text="Seed 88").click()
        expect(loop_start).to_have_value("290")
        expect(loop_end).to_have_value("300")
        expect(loop_toggle).to_be_enabled()
        clear_loop.click()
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
        page.get_by_role("button", name="Analyze", exact=True).click()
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
                        "frames": [[0.525, 1.0, 0.1, 0.0, None] for _ in range(20)],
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
        expect(page.locator("aside")).to_contain_text("Candidate: Terminated")
        expect(page.locator("aside")).to_contain_text("Gap > 40% on Position")

        # Filters narrow the list accurately.
        filter_select = page.get_by_label("Filter episodes", exact=True)
        filter_select.select_option(label="Failures and early stops")
        expect(ep_buttons).to_have_count(1)
        expect(ep_buttons.nth(0)).to_contain_text("Seed 2")
        filter_select.select_option(label="Missed milestones")
        expect(ep_buttons).to_have_count(1)
        expect(ep_buttons.nth(0)).to_contain_text("Seed 1")
        filter_select.select_option(label="Large average gaps")
        expect(ep_buttons).to_have_count(2)
        # Raising threshold dynamically removes violations.
        threshold_input = page.get_by_label("Violation threshold", exact=True)
        threshold_input.fill("150")
        expect(ep_buttons).to_have_count(0)
        expect(page.locator("aside")).to_contain_text("No matching episodes")
        threshold_input.fill("40")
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
        page.locator("aside .flag-chip", has_text="Gap > 40% on Position").click()
        expect(slider).to_have_value("10")
        expect(page.get_by_label("Signal", exact=True)).to_have_value("1")
        page.locator("aside .flag-chip", has_text="Candidate: Terminated").click()
        expect(slider).to_have_value("7")
        page.locator("aside .flag-chip", has_text="Missed Close 1").click()
        expect(slider).to_have_value("5")
        expect(page.get_by_label("Signal", exact=True)).to_have_value("0")

        # Mobile width check with Failure navigator open.
        page.set_viewport_size({"width": 375, "height": 800})
        page.locator(".navigator-mobile summary").click()
        page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)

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
        # Raw time spans the longer run (#118).
        expect(page.locator(".tools code")).to_contain_text("5.580 s / 12.290 s")
        expect(page.get_by_label("Aligned clocks")).to_have_count(0)
        expect(page.locator("footer")).to_contain_text("0.900")

        # Switching to an episode without milestones resets milestone alignment safely to Raw time.
        alignment.select_option("milestone")
        expect(alignment).to_have_value("milestone")
        page.locator("aside button").filter(has_text="No Milestones").click()
        expect(alignment).to_have_value("time")
        expect(alignment.locator('option[value="milestone"]')).to_be_disabled()

        # Two real JPEG streams with opposite lead directions and an unmatched tail.
        camera = json.loads(pair.read_text())[0]
        camera["signals"] = [["Gripper"], ["Force"]]
        camera["dt"] = 0.1
        for i, run in enumerate(camera["runs"]):
            image = io.BytesIO()
            Image.new("RGB", (80, 60), ["red", "blue"][i]).save(image, "JPEG")
            jpeg = base64.b64encode(image.getvalue()).decode()
            run["frames"] = [
                [0, int(not (5 + 3*i <= t < 18 - 2*i)), t, jpeg]
                for t in range(24 + 4*i)
            ]
        recording = root / "camera.json"
        recording.write_text(json.dumps(camera))
        open_report("camera.html", recording)
        expect(page.locator(".stage img")).to_have_count(2)
        expect(page.locator(".finding")).to_contain_text("leads by 0.30 s")
        page.get_by_text("Align this event").click()
        clocks = page.get_by_label("Aligned clocks")
        expect(clocks).to_contain_text("A: 0.50 s · B: 0.80 s")
        page.get_by_label("Next frame").click()
        expect(clocks).to_contain_text("A: 0.60 s · B: 0.90 s")
        page.get_by_role("button", name=re.compile("^First open")).click()
        expect(clocks).to_contain_text("A: 1.80 s · B: 1.60 s")
        expect(slider).to_have_attribute("max", "21")
        page.get_by_text("Wipe", exact=True).click()
        divider = page.get_by_label("Reveal baseline")
        divider.fill("65")
        expect(page.locator(".wiping figure").last).to_have_css("clip-path", "inset(0px 0px 0px 65%)")
        page.get_by_text("Restore original timing").click()
        expect(slider).to_have_value("18")
        slider.fill("27")
        expect(divider).to_have_count(0)
        expect(page.get_by_text("Wipe", exact=True)).to_be_disabled()
        slider.fill("12")
        expect(divider).to_have_value("65")
        page.get_by_text("Split", exact=True).click()
        page.get_by_text("Analyze", exact=True).click()
        page.get_by_text("Commands", exact=True).click()
        expect(page.locator(".inspector tbody tr")).to_have_count(1)
        page.locator(".inspector tbody button").click()
        expect(page.get_by_label("Signal", exact=True)).to_have_value("1")
        page.get_by_text("Measured", exact=True).click()
        expect(page.locator(".inspector tbody")).to_contain_text("Gripper")
        page.get_by_text("Recordings", exact=True).click()
        page.get_by_text("Full comparison", exact=True).click()
        expect(slider).to_have_value("0")
        for width in (320, 375, 768, 1024, 1440):
            page.set_viewport_size({"width": width, "height": 800})
            page.get_by_text("Wipe", exact=True).click()
            assert page.evaluate("document.body.scrollWidth <= innerWidth")
            assert divider.bounding_box()["width"] <= page.locator(".stage").bounding_box()["width"]
            page.get_by_text("Split", exact=True).click()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
