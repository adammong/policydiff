"""Exercise report navigation with the embedded HTML served by the package."""

import shutil
import subprocess
import sys

if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "policydiff",
            "diff",
            "--same-input",
            "--observations",
            "--visual",
            "--no-browser",
            "--port",
            "0",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            for line in server.stdout:
                if line.startswith("PolicyDiff at "):
                    url = line.split()[2]
                    break
            else:
                raise RuntimeError("Report server did not start")
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=shutil.which("chromium"), args=["--no-sandbox"]
                )
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(e))
                page.set_default_timeout(10000)
                page.goto(url)
                for label, step in [
                    ("Seed 42 · same_input · hip", 142),
                    ("Seed 42 · observations · height", 302),
                    ("Seed 7 · same_input · knee", 88),
                ]:
                    page.click("#diffReport summary")
                    if label.startswith("Seed 7"):
                        page.select_option("#peakEpisode", "1")
                    page.get_by_role("button", name=label).first.click()
                    assert page.input_value("#seek") == str(step), page.inner_text(
                        "#finding"
                    )
                    print(label, page.inner_text("#finding"))
                assert not errors, errors
        finally:
            server.terminate()
