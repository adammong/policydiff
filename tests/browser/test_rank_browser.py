"""Exercise the ranking page: picking policies, scenes, tasks and layouts, live and saved."""
import base64
import gzip
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image
from playwright.sync_api import expect, sync_playwright

import policydiff

SOLVES = {"alpha": 6, "bravo": 5, "charlie": 4, "delta": 3, "echo": 0}


def write(folder, *, camera):
    """Five policies on six scenes. The 3D ones reuse the bundled UR5e demo's motion."""
    demo = json.loads(gzip.decompress((Path(policydiff.__file__).parent / "arm.json.gz").read_bytes()))
    demo = demo if isinstance(demo, dict) else demo[0]
    for number, (name, solved) in enumerate(SOLVES.items()):
        for seed in range(6):
            run = json.loads(json.dumps(demo["runs"][number % 2]))
            keep = len(run["frames"]) - 20 * number
            run["frames"] = run["frames"][:keep]
            ok = seed < solved
            run.update(name=name, outcome="Success at step 50" if ok else "No success", score=float(ok))
            ep = {**demo, "seed": seed, "task": f"suite task {seed % 2}", "runs": [run]}
            if camera:
                shot = io.BytesIO()
                Image.new("RGB", (32, 24), (40 * number, 90, 120)).save(shot, "JPEG")
                for frame in run["frames"]:
                    frame[-1] = base64.b64encode(shot.getvalue()).decode()
                del ep["model"], run["motion"]
            else:
                run["motion"] = {k: v[:keep] for k, v in run["motion"].items()}
            path = folder / name / f"{seed}.json.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(json.dumps([ep]).encode(), 1))


def main():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        root = Path(tmp)
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        write(root / "arm", camera=False)
        server = subprocess.Popen(
            [sys.executable, "-m", "policydiff", "rank", root / "arm", "--open", "--no-browser", "--port", "8799"],
            stdout=subprocess.PIPE, text=True,
        )
        try:
            for line in server.stdout:
                if "Ranking at" in line:
                    break
            page.goto(re.search(r"http://\S+/", line)[0])
            row = page.locator("tr[data-policy]")
            expect(row).to_have_count(5)
            expect(page.locator("tr.on")).to_have_count(4)
            expect(page.locator("#labels span")).to_have_count(4)
            clock = page.locator("#clock")

            # The fifth stays locked until one is unticked.
            echo = page.get_by_label("echo", exact=True)
            expect(echo).to_be_disabled()
            expect(page.locator("#limit")).to_contain_text("Untick one")
            page.get_by_label("delta", exact=True).uncheck()
            page.get_by_label("charlie", exact=True).uncheck()
            echo.check()
            expect(page.locator("#labels span")).to_have_text(["alpha", "bravo", "echo"])

            # A clicked scene plays, and the robots are drawn.
            page.locator("#scenes button").first.click()
            expect(page.locator("#play")).to_have_attribute("aria-label", "Pause")
            page.locator("#play").click()
            shot = Image.open(io.BytesIO(page.locator("#view").screenshot())).convert("RGB")
            assert len(shot.getcolors(1_000_000)) > 200, "the 3D view is blank"
            before = clock.text_content()
            page.keyboard.press("ArrowRight")
            assert clock.text_content() != before
            page.get_by_role("button", name="Side by side").click()
            expect(page.locator("#labels .corner")).to_have_count(3)

            # Tasks filter the scenes, and so does asking where one policy fails.
            page.locator("#tasks button").first.click()
            expect(page.locator("#scenes button")).to_have_count(3)
            page.locator("#tasks button[aria-pressed=true]").click()
            page.get_by_label("Which scenes to list").select_option("bravo")
            expect(page.locator("#scenes button")).to_have_count(1)

            # Sorting keeps policies on their side of the line.
            above = page.locator("tr[data-policy]:not(.out)").count()
            page.locator("th button", has_text="Success").first.click()
            page.locator("th button", has_text="Success").first.click()
            expect(page.locator("tr[data-policy]:not(.out)")).to_have_count(above)

            # Two policies open in the detailed viewer.
            page.get_by_label("bravo", exact=True).uncheck()
            link = page.get_by_role("link", name="Compare these two in detail")
            expect(link).to_be_visible()
            page.goto(page.url.rstrip("/") + link.get_attribute("href"))
            expect(page.locator("#la")).to_have_text("alpha")
        finally:
            server.terminate()

        # A saved page works from disk, with cameras side by side.
        write(root / "camera", camera=True)
        saved = root / "ranking.html"
        subprocess.run([sys.executable, "-m", "policydiff", "rank", root / "camera", "--html", saved], check=True)
        page.goto(saved.as_uri())
        expect(page.locator("#cameras img")).to_have_count(4)
        expect(page.locator("#cameras img").first).to_have_attribute("src", re.compile("^data:image/jpeg"))
        expect(page.locator("#pair")).to_be_hidden()
        page.set_viewport_size({"width": 390, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
