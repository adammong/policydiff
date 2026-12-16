"""Check viewer sync modes and flicker-free camera playback on a synthetic paired recording.

Run with Playwright and Chromium installed: python test_sync_browser.py
"""

import base64
import io
import math
import sys
import tempfile
from pathlib import Path

from policydiff import Run, episode
from policydiff.cli import render

DELAY = 40  # B idles this many extra samples before moving
DT = 0.1


def jpeg(shade):
    """Tiny solid-colour JPEG so camera frames exist without extra dependencies."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (shade, 200 - shade // 2, 90)).save(buf, "JPEG")
    return buf.getvalue()


def run(name, idle, carry=40):
    r = Run(name, "Hardware")
    for i in range(idle + 120):
        t = max(0, i - idle) * DT
        q = 1.2 * (1 - math.cos(min(t, 6) * math.pi / 6)) / 2
        closed = idle + 30 <= i < idle + 30 + carry
        r.log(
            {"Joint 1 (rad)": q, "Joint 2 (rad)": 0.5 * q, "gripper.pos": 5.0 if closed else 90.0},
            {"Cmd 1 (rad)": q},
            jpeg=jpeg(i % 200),
        )
    return r


def main():
    from playwright.sync_api import sync_playwright

    ep = episode(run("A", 10), run("B", 10 + DELAY, carry=60), dt=DT, seed=0, task="Sync")
    html = render(episodes=[ep])
    with tempfile.TemporaryDirectory() as tmp:
        page_path = Path(tmp) / "sync.html"
        page_path.write_text(html, encoding="utf8")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(page_path.as_uri())
            page.wait_for_selector("#c0")
            assert page.is_visible("#sync"), "sync control should show for imported camera data"

            def choose(mode):
                page.select_option("#sync", mode)
                return page.evaluate(
                    "() => ({max: +document.getElementById('seek').max,"
                    " note: document.getElementById('note').textContent})"
                )

            time_mode = choose("time")
            assert time_mode["max"] == 120 + 10 + DELAY - 1, time_mode

            start = choose("start")
            # B's extra idle is skipped, so the shared timeline is DELAY samples shorter
            assert start["max"] == 120 + 10 - 1, start
            assert "Motion start sync" in start["note"], start
            page.evaluate(
                "() => {const s=document.getElementById('seek');s.value=60;s.dispatchEvent(new Event('input'))}"
            )
            steps = page.text_content("#frame")
            assert steps == f"Steps 60 · {60 + DELAY}", steps
            delta = page.evaluate("() => document.getElementById('tbl').rows[1].cells[3].textContent")
            assert abs(float(delta)) < 1e-3, f"aligned joints should match, got Δ {delta}"

            phase = choose("phase")
            assert "Phase sync" in phase["note"], phase
            assert phase["max"] >= 120 + 10 + DELAY - 1, phase

            # Milestones: B grasps DELAY samples later and carries 2 s longer, so the strip and
            # sync should pair Grasp 1 and Release 1 and report the segment timings.
            ms = choose("milestone")
            assert "Milestone sync on gripper.pos" in ms["note"], ms
            summary = page.text_content("#msSummary")
            assert summary.startswith("2 matched"), summary
            table = page.evaluate(
                "() => [...document.getElementById('msTable').rows].map(r => [...r.cells].map(c => c.textContent))"
            )
            carry = next(r for r in table if r[0] == "Grasp 1 → Release 1")
            assert carry[1:] == ["4.0 s", "6.0 s", "+2.0 s"], table
            page.click("#laneA .mk:has-text('Release 1')")
            steps = page.text_content("#frame")
            # A releases first; B is still 2 s from its own release
            assert steps == f"Steps {10 + 30 + 40} · {10 + DELAY + 30 + 40}", steps
            page.evaluate(
                "() => {const s=document.getElementById('seek');s.value=+s.value+5;s.dispatchEvent(new Event('input'))}"
            )
            waiting = page.text_content(".panel.a .status")
            assert waiting == "Waiting at Release 1", waiting
            assert page.text_content("#frame") == f"Steps {10 + 30 + 40} · {10 + DELAY + 30 + 45}"
            page.click("#laneB .mk:has-text('Release 1')")
            steps = page.text_content("#frame")
            assert steps == f"Steps {10 + 30 + 40} · {10 + DELAY + 30 + 60}", steps

            # Playback must never show the empty canvas background between camera frames.
            choose("time")
            blanks = page.evaluate(
                """async () => {
                  const $ = id => document.getElementById(id)
                  $('seek').value = 0; $('seek').dispatchEvent(new Event('input'))  // stay inside both runs
                  $('rate').value = '2×'; $('rate').dispatchEvent(new Event('change'))
                  $('play').click()
                  await new Promise(r => setTimeout(r, 300))
                  let blank = 0, n = 0
                  await new Promise(res => { const t0 = performance.now(); (function f() {
                    for (const k of [0, 1]) {
                      const c = $('c' + k), x = c.getContext('2d').getImageData(c.width / 2 | 0, c.height / 2 | 0, 1, 1).data
                      if (x[0] === 17 && x[1] === 22 && x[2] === 31) blank++
                    }
                    n++; if (performance.now() - t0 < 2500) requestAnimationFrame(f); else res() })() })
                  $('play').click()
                  return {blank, n}
                }"""
            )
            assert blanks["n"] > 30, blanks
            assert blanks["blank"] == 0, f"camera flashed blank {blanks['blank']} times"
            assert not errors, errors
            browser.close()
    print("PASS time, motion start, milestone and phase sync; no blank camera frames during playback")


if __name__ == "__main__":
    sys.exit(main())
