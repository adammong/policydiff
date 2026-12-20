"""Smoke-test the exported static PolicyDiff site in Playwright Chromium."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from urllib.parse import quote

EXPECTED_ASSETS = (
    "index.html",
    "classic.html",
    "compare.js",
    "compare.css",
    "compare-LICENSE.txt",
    "app.js",
    "three.min.js",
    "viewer3d.js",
    "episodes.json",
    "arm.json.gz",
    "humanoid.json.gz",
    "quadruped.json.gz",
    "bimanual.json.gz",
    "three-LICENSE.txt",
)


def make_site_server(site_dir, fixture_bytes):
    site_root = str(Path(site_dir).resolve())

    class SiteHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=site_root, **kwargs)

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/__fixture__/url.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(fixture_bytes)))
                self.end_headers()
                self.wfile.write(fixture_bytes)
                return
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), SiteHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/"


def verify_site(site_dir):
    from playwright.sync_api import sync_playwright
    from policydiff import Run, save

    site_path = Path(site_dir)
    for asset in EXPECTED_ASSETS:
        asset_path = site_path / asset
        assert asset_path.is_file() and asset_path.stat().st_size > 0, (
            f"Missing or empty split asset: {asset_path}"
        )

    with TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.json"
        run_a, run_b = Run("Baseline"), Run("Candidate", "Hardware")
        for i in range(6):
            run_a.log({"position": i * 0.2}, {"effort": 0.1})
            run_b.log({"position": i * 0.35}, {"effort": 0.25})
        save(fixture_path, run_a, run_b, dt=0.05, task="UrlSmokeTest")
        fixture_bytes = fixture_path.read_bytes()

        server, base_url = make_site_server(site_path, fixture_bytes)
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=shutil.which("chromium"),
                    args=["--no-sandbox", "--enable-unsafe-swiftshader"],
                )
                try:
                    page = browser.new_page(viewport={"width": 1280, "height": 980})
                    page.set_default_timeout(15000)

                    page_errors = []
                    console_errors = []
                    bad_responses = []
                    failed_requests = []
                    requested_urls = []

                    page.on("pageerror", lambda err: page_errors.append(str(err)))
                    page.on(
                        "console",
                        lambda msg: console_errors.append(
                            f"{msg.text} ({msg.location.get('url', '')})"
                        )
                        if msg.type == "error"
                        else None,
                    )
                    page.on(
                        "response",
                        lambda resp: bad_responses.append((resp.status, resp.url))
                        if resp.status >= 400
                        else None,
                    )
                    page.on(
                        "requestfailed",
                        lambda req: failed_requests.append(
                            (req.url, req.failure)
                        ),
                    )
                    page.on("request", lambda req: requested_urls.append(req.url))

                    # The public landing page must use Compare for every robot.
                    page.goto(base_url)
                    picker = page.get_by_label("Demo", exact=True)
                    for count, kind in enumerate(
                        ("demo", "arm", "humanoid", "quadruped", "bimanual")
                    ):
                        if kind != "demo":
                            picker.select_option(kind)
                            page.wait_for_url(f"**/?demo={kind}*")
                        canvas = page.locator(".stage canvas")
                        canvas.wait_for()
                        assert canvas.evaluate("c => !!c.getContext('webgl2')")
                        assert picker.input_value() == kind
                        assert sum(u.endswith(".json.gz") for u in requested_urls) == count
                        page.get_by_role("button", name="Analyze", exact=True).click()
                        page.locator(".inspector").wait_for()
                        page.get_by_role("button", name="Play", exact=True).click()
                        page.get_by_role("button", name="Pause", exact=True).click()
                        page.get_by_role("button", name="Overlay", exact=True).click()
                        page.get_by_role("button", name="Split", exact=True).click()
                        assert f"demo={kind}" in page.url or kind == "demo"

                    page.get_by_role("link", name="Classic viewer").click()
                    page.wait_for_function(
                        "() => document.querySelectorAll('.heatRow').length === 16"
                    )
                    assert page.input_value("#changeRobot") == "bimanual"
                    requested_urls.clear()

                    # Classic still supports the original analysis and import flows.
                    page.goto(base_url + "classic.html", wait_until="networkidle")
                    page.wait_for_function(
                        "() => document.querySelectorAll('.heatRow').length === 3"
                    )
                    assert "Hopper" in page.inner_text("h1")
                    assert page.locator("#c0").is_visible()
                    assert page.locator("#c0").evaluate("c => !!c.getContext('webgl2')")
                    assert any(u.endswith("/episodes.json") for u in requested_urls)
                    assert any(u.endswith("/three.min.js") for u in requested_urls)
                    assert any(u.endswith("/viewer3d.js") for u in requested_urls)
                    assert any(u.endswith("/app.js") for u in requested_urls)
                    for lazy in ("arm", "humanoid", "quadruped", "bimanual"):
                        assert not any(
                            u.endswith(f"/{lazy}.json.gz") for u in requested_urls
                        ), lazy
                    assert page.eval_on_selector_all(
                        "#changeRobot option", "os => os.map(o => o.value)"
                    ) == ["demo", "arm", "humanoid", "quadruped", "bimanual"]

                    # 2. Privacy notice is visible in header and Import modal
                    privacy = page.locator("#privacyNotice")
                    assert privacy.is_visible()
                    privacy_text = privacy.inner_text().lower()
                    assert (
                        "never uploaded" in privacy_text
                        and "in your browser" in privacy_text
                    ), privacy_text

                    page.click("#importBtn")
                    modal_privacy = page.locator("#importPrivacy")
                    assert modal_privacy.is_visible()
                    assert "never uploaded" in modal_privacy.inner_text().lower()
                    page.locator("#modal button").first.click()
                    page.wait_for_selector("#modal", state="hidden")

                    # 3. Playback controls work (Peak gap, Play/Pause, Seek)
                    page.click("#peak")
                    assert "302" in page.inner_text("#frame")
                    start_step = int(page.input_value("#seek"))
                    page.click("#play")
                    page.wait_for_timeout(300)
                    page.click("#play")
                    assert int(page.input_value("#seek")) > start_step

                    # 4. Switch to UR5e 3D arm demo via UI
                    page.select_option("#changeRobot", "arm")
                    page.wait_for_function(
                        "() => document.querySelectorAll('.heatRow').length === 6"
                    )
                    assert sum(u.endswith("/arm.json.gz") for u in requested_urls) == 1
                    assert page.locator("#c0").is_visible()
                    assert page.evaluate("ep.model.geoms.length") == 20
                    assert page.locator(".heatRow output").nth(2).inner_text() == "0.324 rad"

                    # 4b. Humanoid, quadruped and bimanual demos load lazily from the picker
                    for kind, title, joints, outcomes in (
                        (
                            "humanoid",
                            "Unitree G1 · Crowded plaza",
                            29,
                            ["Reached goal", "Fell"],
                        ),
                        (
                            "quadruped",
                            "Unitree Go2 · Obstacle course",
                            12,
                            ["Collision", "Reached (collision)"],
                        ),
                        (
                            "bimanual",
                            "ALOHA · Cluttered assembly",
                            16,
                            ["Placed (2/2)", "Collision (1/2)"],
                        ),
                    ):
                        page.select_option("#changeRobot", kind)
                        page.wait_for_function(
                            "t => document.querySelector('h1').textContent === t",
                            arg=title,
                        )
                        assert page.locator(".heatRow").count() == joints
                        assert page.locator("#c0").is_visible()
                        assert page.evaluate("runs.map(r => r.outcome)") == outcomes
                        assert page.input_value("#changeRobot") == kind
                        assert sum(u.endswith(f"/{kind}.json.gz") for u in requested_urls) == 1

                    # 5. ?url= query loading works cleanly from the same localhost server
                    fixture_url = f"{base_url}__fixture__/url.json"
                    page.goto(
                        f"{base_url}?url={quote(fixture_url, safe='')}",
                        wait_until="networkidle",
                    )
                    page.wait_for_function(
                        "() => document.querySelector('h1').textContent === 'UrlSmokeTest'"
                    )
                    page.wait_for_selector("#modal", state="hidden")
                    assert "position" in page.inner_text("#tbl")

                    # Filter out browser-initiated /favicon.ico 404 only if requested
                    unexpected_bad = [
                        item
                        for item in bad_responses
                        if not item[1].endswith("/favicon.ico")
                    ]
                    unexpected_console = [
                        msg
                        for msg in console_errors
                        if "favicon.ico" not in msg
                    ]
                    assert not page_errors, f"Page errors: {page_errors}"
                    assert not unexpected_console, f"Console errors: {unexpected_console}"
                    assert not unexpected_bad, f"HTTP errors: {unexpected_bad}"
                    assert not failed_requests, f"Failed requests: {failed_requests}"
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()

    print(f"PASS static site smoke test ({site_path})")


def main():
    parser = argparse.ArgumentParser(
        description="Smoke-test an exported split-asset PolicyDiff site in Chromium."
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        help="Path to exported site directory (runs export-site to a temp dir when omitted)",
    )
    args = parser.parse_args()

    if args.site_dir is not None:
        verify_site(args.site_dir)
    else:
        with TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "site"
            subprocess.run(
                [sys.executable, "-m", "policydiff", "export-site", str(site_dir)],
                check=True,
            )
            verify_site(site_dir)


if __name__ == "__main__":
    main()
