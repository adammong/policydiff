"""The viewer's diverging-signal list must match policydiff/divergence.py, and work."""
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

import policydiff
from policydiff.cli import render_episodes
from policydiff.divergence import divergences

PACKAGE = Path(policydiff.__file__).parent
DEMOS = ("episodes.json", "arm.json.gz", "humanoid.json.gz", "quadruped.json.gz", "bimanual.json.gz")


def recordings():
    for name in DEMOS:
        raw = (PACKAGE / name).read_bytes()
        data = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
        for ep in data if isinstance(data, list) else [data]:
            # Recordings with 3D models would open in the classic viewer.
            ep.pop("model", None)
            for run in ep["runs"]:
                run.pop("motion", None)
                run.pop("skeleton", None)
            yield name, ep
    yield "edges", edges()


def edges():
    """Ties, rounding noise, a constant, a short stretch and runs of unequal length."""
    def run(name, length, late):
        frames = []
        for k in range(length):
            moved = late and k >= 10
            frames.append([
                0.0, float(moved), float(moved), 1000.0 + (1e-9 if moved else 0.0), 2.0,
                float(late and k == 3), k * 0.01 + (0.4 if late and k >= 6 else 0.0), float(moved), None,
            ])
        return {"name": name, "source": "Test", "outcome": "Recorded", "score": 0.0, "frames": frames}

    return {
        "seed": 1, "task": "edges", "dt": 0.05,
        "signals": [["x", "y", "noise", "constant", "spike", "ramp"], ["x"]],
        "runs": [run("A", 40, False), run("B", 31, True)],
    }


def listed(page):
    return page.locator(".divergence-list ol button").evaluate_all(
        """nodes => nodes.map(n => ({kind: n.dataset.kind, signal: +n.dataset.signal,
           step: +n.dataset.step, gap: +n.dataset.gap, relative: +n.dataset.relative}))"""
    )


def expected(ep):
    if "signals" in ep:
        names = [("state", n) for n in ep["signals"][0]] + [("action", n) for n in ep["signals"][1]]
    else:
        names = [("state", n) for n in (
            "Torso height", "Position X", "Pitch", "Hip", "Knee", "Ankle", "Forward speed",
            "Vertical speed", "Pitch velocity", "Hip velocity", "Knee velocity", "Ankle velocity")]
        names += [("action", n) for n in ("Hip action", "Knee action", "Ankle action")]
    return [
        {"kind": d["kind"], "signal": names.index((d["kind"], d["signal"])),
         "step": d["step"], "gap": d["gap"], "relative": d["relative"]}
        for d in divergences(ep)
    ]


def main():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        summary = page.get_by_text("All diverging signals", exact=True)
        buttons = page.locator(".divergence-list ol button")

        def open_episode(ep):
            report = Path(tmp) / "report.html"
            report.write_text(render_episodes([json.loads(json.dumps(ep))]), encoding="utf8")
            page.goto("about:blank")
            page.goto(report.as_uri())

        checked = 0
        cases = list(recordings())
        for source, ep in cases:
            open_episode(ep)
            summary.click()
            expect(page.locator(".divergence-list > small").first).to_be_visible()
            assert listed(page) == expected(ep), (source, ep.get("seed"), listed(page), expected(ep))
            checked += len(listed(page))
        assert [d["signal"] for d in divergences(cases[-1][1])] == ["ramp", "x", "y", "x"]

        # Hopper: click an entry, keep the single-signal control, and use the keyboard.
        hopper = cases[0][1]
        open_episode(hopper)
        slider = page.get_by_label("Replay frame", exact=True)
        signal = page.get_by_label("Signal", exact=True)
        before = slider.input_value()
        summary.focus()
        summary.press("Space")
        expect(buttons.first).to_be_visible()
        expect(slider).to_have_value(before)
        want = expected(hopper)
        buttons.first.press("Enter")
        expect(slider).to_have_value(str(want[0]["step"]))
        expect(signal).to_have_value(str(want[0]["signal"]))
        expect(buttons.first).to_have_attribute("aria-current", "true")
        buttons.nth(2).click()
        expect(slider).to_have_value(str(want[2]["step"]))
        expect(signal).to_have_value(str(want[2]["signal"]))
        page.get_by_text("First divergence", exact=True).click()
        page.get_by_label("Gap threshold").fill("0.2")
        expect(page.get_by_role("button", name=re.compile("^Jump to"))).to_be_visible()

        # An aligned timeline is used and named, and entries seek on it. Only recordings
        # with named signals can be aligned.
        _, many = max(cases, key=lambda case: len(expected(case[1])))
        open_episode(many)
        summary.click()
        expect(buttons).to_have_count(len(expected(many)), timeout=2000)
        page.get_by_label("Alignment", exact=True).select_option("start")
        note = page.locator(".divergence-list > small").first
        expect(note).to_contain_text("on the aligned timeline (Motion start")
        expect(buttons.first.locator("code")).to_contain_text(re.compile(r"A .+ · B .+ s"))
        entry = listed(page)[0]
        buttons.first.click()
        expect(slider).to_have_value(str(entry["step"]))
        expect(signal).to_have_value(str(entry["signal"]))

        for width in (420, 1440):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_function("document.body.scrollWidth <= innerWidth", timeout=3000)
            overflow = page.locator(".divergence-list ol").evaluate("n => n.scrollWidth - n.clientWidth")
            assert overflow <= 0, (width, overflow)

        assert not errors, errors
        browser.close()
        print(f"Divergence list matches Python on {len(cases)} episodes ({checked} entries)")


if __name__ == "__main__":
    main()
