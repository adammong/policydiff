"""Run against the local demo server with Python Playwright and Chromium."""
import base64
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from http.server import SimpleHTTPRequestHandler
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
from urllib.parse import quote


def start_fixture_server(json_bytes, gz_bytes):
    stop_event = threading.Event()

    class FixtureHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/url.json":
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(json_bytes)))
                self.end_headers()
                self.wfile.write(json_bytes)
            elif self.path == "/url.json.gz":
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(gz_bytes)))
                self.end_headers()
                self.wfile.write(gz_bytes)
            elif self.path == "/resolve/main/url.json.gz":
                self.send_response(302)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Location", "/url.json.gz")
                self.end_headers()
            elif self.path == "/blocked.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(json_bytes)))
                self.end_headers()
                self.wfile.write(json_bytes)
            elif self.path == "/huge.json":
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Expose-Headers", "Content-Length")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(220 * 1024 * 1024))
                self.end_headers()
                try:
                    self.wfile.write(b"[")
                    self.wfile.flush()
                    stop_event.wait(1.0)
                except OSError:
                    pass
            else:
                self.send_response(404)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", "0")
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, stop_event


def drop_bytes(page, name, raw_bytes, mime="application/json", fake_size=None):
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    page.evaluate(
        """({name, b64, mime, fakeSize}) => {
            const bin = atob(b64);
            const arr = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
            const file = new File([arr], name, { type: mime });
            if (fakeSize !== null) {
                Object.defineProperty(file, 'size', { value: fakeSize });
            }
            const dt = new DataTransfer();
            dt.items.add(file);
            document.body.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: dt }));
            document.body.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""",
        {"name": name, "b64": b64, "mime": mime, "fakeSize": fake_size},
    )


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def serve_dir(directory):
    handler = partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/"


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    from policydiff import Run, render, render_site, save

    base_url = os.getenv("POLICYDIFF_URL", "http://127.0.0.1:8765/")

    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            executable_path=shutil.which("chromium"), args=["--no-sandbox"]
        )
        p = browser.new_page(viewport={"width": 1280, "height": 970})
        errors = []
        p.on("pageerror", lambda e: errors.append(e))
        p.goto(base_url)
        p.set_default_timeout(5000)
        p.click("#peak")
        assert "302" in p.inner_text("#frame")
        assert "0.624" in p.inner_text("#finding")
        p.click("#overlay")
        assert p.locator(".scene").count() == 1
        p.click("#replay")
        p.click("#peak")
        assert "Hip action" in p.inner_text("#tbl")
        p.click("#evals")
        assert p.locator("#runs button").count() == 6
        p.locator("#runs button").nth(1).click()
        p.click("#play")
        p.wait_for_timeout(260)
        p.click("#play")
        assert int(p.input_value("#seek")) > 270

        # Privacy notice near Import button and inside Import modal
        assert p.locator("#privacyNotice").is_visible()
        assert "never uploaded" in p.inner_text("#privacyNotice").lower()
        p.click("#importBtn")
        assert p.locator("#importPrivacy").is_visible()
        assert "never uploaded" in p.inner_text("#importPrivacy").lower()
        assert ".json.gz" in (p.get_attribute("#file", "accept") or "")
        p.click("#reset")

        with p.expect_download() as download:
            p.click("#exportBtn")
        path = Path(tmp) / "run.json"
        download.value.save_as(path)

        def load(file_path):
            p.click("#importBtn")
            p.set_input_files("#file", file_path)
            p.wait_for_selector("#modal", state="hidden")

        load(path)
        assert p.locator("#seed option").count() == 1

        a, b = Run("First"), Run("Second", "Hardware")
        jpeg = p.screenshot(type="jpeg")
        for i in range(4):
            a.log({"position": i}, {"effort": 0})
            b.log({"position": 2 * i}, {"effort": 1}, jpeg=jpeg)
        save(path, a, b, dt=0.05)
        load(path)
        p.click("#actions")
        assert "effort" in p.inner_text("#tbl")

        # File picker supports .json.gz via Import path
        gz_picker_path = Path(tmp) / "picker.json.gz"
        a_gz, b_gz = Run("PickA"), Run("PickB", "Hardware")
        for i in range(3):
            a_gz.log({"q": i}, {"u": 0})
            b_gz.log({"q": i + 1}, {"u": 1})
        raw_picker = Path(tmp) / "picker.json"
        save(raw_picker, a_gz, b_gz, dt=0.04, task="PickerGzip")
        gz_picker_path.write_bytes(gzip.compress(raw_picker.read_bytes()))
        load(gz_picker_path)
        assert p.inner_text("h1") == "PickerGzip"

        # Drop overlay ARIA attributes + dragenter / dragleave visibility
        overlay = p.locator("#dropOverlay")
        assert overlay.get_attribute("role") == "status"
        assert overlay.get_attribute("aria-live") == "polite"
        assert overlay.get_attribute("aria-label")
        assert not overlay.is_visible()
        p.evaluate(
            """() => {
                const dt = new DataTransfer();
                dt.items.add(new File(['[]'], 'sample.json', { type: 'application/json' }));
                document.body.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
            }"""
        )
        assert overlay.is_visible()
        assert ".json" in p.inner_text("#dropStatus")
        assert "never uploaded" in overlay.inner_text().lower()
        p.evaluate(
            """() => {
                const dt = new DataTransfer();
                dt.items.add(new File(['[]'], 'sample.json', { type: 'application/json' }));
                document.body.dispatchEvent(new DragEvent('dragleave', { bubbles: true, cancelable: true, dataTransfer: dt }));
            }"""
        )
        assert not overlay.is_visible()

        # Drag-and-drop .json and .json.gz
        drop_json_path = Path(tmp) / "drop.json"
        save(drop_json_path, a_gz, b_gz, dt=0.05, task="DropJson")
        drop_bytes(p, "drop.json", drop_json_path.read_bytes(), "application/json")
        p.wait_for_function("() => document.querySelector('h1').textContent === 'DropJson'")
        assert not overlay.is_visible()

        drop_gz_src = Path(tmp) / "drop_gz.json"
        save(drop_gz_src, a_gz, b_gz, dt=0.05, task="DropGzip")
        drop_bytes(
            p,
            "drop.json.gz",
            gzip.compress(drop_gz_src.read_bytes()),
            "application/gzip",
        )
        p.wait_for_function("() => document.querySelector('h1').textContent === 'DropGzip'")
        assert not overlay.is_visible()

        # Large file (>200 MB) confirmation warning on drop (cancel then confirm)
        huge_src = Path(tmp) / "huge.json"
        save(huge_src, a_gz, b_gz, dt=0.05, task="HugeOk")
        huge_bytes = huge_src.read_bytes()
        drop_bytes(p, "huge.json", huge_bytes, fake_size=220 * 1024 * 1024)
        p.wait_for_selector("#confirmLoad", state="visible")
        assert "200 MB" in p.inner_text("#body")
        p.click("#cancelLoad")
        p.wait_for_selector("#modal", state="hidden")
        assert p.inner_text("h1") == "DropGzip"

        drop_bytes(p, "huge.json", huge_bytes, fake_size=220 * 1024 * 1024)
        p.wait_for_selector("#confirmLoad", state="visible")
        p.click("#confirmLoad")
        p.wait_for_function("() => document.querySelector('h1').textContent === 'HugeOk'")
        p.wait_for_selector("#modal", state="hidden")

        # ?url= loading (.json, .json.gz, 302 redirect, CORS error, 404, unsafe schemes, >200 MB)
        url_json_path = Path(tmp) / "url.json"
        url_gz_path = Path(tmp) / "url_gz.json"
        save(url_json_path, a_gz, b_gz, dt=0.05, task="UrlJson")
        save(url_gz_path, a_gz, b_gz, dt=0.05, task="UrlGzip")
        fixture_server, stop_event = start_fixture_server(
            url_json_path.read_bytes(), gzip.compress(url_gz_path.read_bytes())
        )
        try:
            fixture_base = f"http://127.0.0.1:{fixture_server.server_port}"

            p.goto(f"{base_url}?url={quote(fixture_base + '/url.json', safe='')}")
            p.wait_for_function("() => document.querySelector('h1').textContent === 'UrlJson'")
            p.wait_for_selector("#modal", state="hidden")

            p.goto(f"{base_url}?url={quote(fixture_base + '/url.json.gz', safe='')}")
            p.wait_for_function("() => document.querySelector('h1').textContent === 'UrlGzip'")
            p.wait_for_selector("#modal", state="hidden")

            p.goto(f"{base_url}?url={quote(fixture_base + '/resolve/main/url.json.gz', safe='')}")
            p.wait_for_function("() => document.querySelector('h1').textContent === 'UrlGzip'")
            p.wait_for_selector("#modal", state="hidden")

            # CORS-blocked cross-origin URL
            p.goto(f"{base_url}?url={quote(fixture_base + '/blocked.json', safe='')}")
            p.wait_for_selector("#modal [role='alert']", state="visible")
            assert "CORS" in p.inner_text("#modal [role='alert']")

            # HTTP 404 error
            p.goto(f"{base_url}?url={quote(fixture_base + '/missing.json', safe='')}")
            p.wait_for_selector("#modal [role='alert']", state="visible")
            assert "404" in p.inner_text("#modal [role='alert']")

            # Unsafe URL schemes rejected
            for bad_url in ("javascript:alert(1)", "file:///etc/passwd"):
                p.goto(f"{base_url}?url={quote(bad_url, safe='')}")
                p.wait_for_selector("#modal [role='alert']", state="visible")
                assert "http://" in p.inner_text("#modal [role='alert']")

            # >200 MB Content-Length warning on ?url=
            p.goto(f"{base_url}?url={quote(fixture_base + '/huge.json', safe='')}")
            p.wait_for_selector("#confirmLoad", state="visible")
            assert "200 MB" in p.inner_text("#body")
            p.click("#cancelLoad")
            p.wait_for_selector("#modal", state="hidden")
        finally:
            stop_event.set()
            fixture_server.shutdown()
            fixture_server.server_close()

        p.goto(base_url)
        p.click("#importBtn")
        p.click("#reset")
        p.set_viewport_size({"width": 390, "height": 844})
        mobile_width = p.evaluate("document.documentElement.scrollWidth")
        print("mobile width", mobile_width)
        assert mobile_width <= 390, mobile_width
        assert not errors, errors
        save(path, a, b, dt=.05, task="Bench")

        # --no-demos standalone HTML with initial data
        no_demos_html = Path(tmp) / "no_demos.html"
        no_demos_html.write_text(render(path, demos=False), encoding="utf8")
        p2 = browser.new_page(viewport={"width": 1280, "height": 970})
        p2.set_default_timeout(5000)
        p2.on("pageerror", lambda e: errors.append(e))
        p2.goto(no_demos_html.as_uri())
        assert p2.inner_text("h1") == "Bench"
        assert "position" in p2.inner_text("#tbl")
        p2.click("#actions")
        assert "effort" in p2.inner_text("#tbl")
        assert not p2.locator("#changeRobot").is_visible()
        assert not p2.locator("#env").is_visible()
        p2.click("#importBtn")
        assert not p2.locator("#reset").is_visible()
        p2.close()
        assert not errors, errors

        # --no-demos standalone HTML with no initial data (clean empty/import state)
        empty_html = Path(tmp) / "empty.html"
        empty_html.write_text(render(demos=False), encoding="utf8")
        p3 = browser.new_page(viewport={"width": 1280, "height": 970})
        p3.set_default_timeout(5000)
        p3.on("pageerror", lambda e: errors.append(e))
        p3.goto(empty_html.as_uri())
        assert p3.locator("#emptyState").is_visible()
        assert not p3.locator("#changeRobot").is_visible()
        assert not p3.locator("#env").is_visible()
        assert p3.locator("#exportBtn").is_disabled()
        p3.click("#emptyImport")
        assert not p3.locator("#reset").is_visible()
        p3.set_input_files("#file", path)
        p3.wait_for_selector("#modal", state="hidden")
        assert not p3.locator("#emptyState").is_visible()
        assert p3.inner_text("h1") == "Bench"
        assert "position" in p3.inner_text("#tbl")
        p3.close()
        assert not errors, errors

        # Split-asset site served over HTTP with lazy arm.json.gz loading
        site_dir = Path(tmp) / "site"
        render_site(site_dir)
        server, site_url = serve_dir(site_dir)
        try:
            requests = []
            p4 = browser.new_page(viewport={"width": 1280, "height": 980})
            p4.set_default_timeout(10000)
            p4.on("pageerror", lambda e: errors.append(e))
            p4.on("request", lambda req: requests.append(req.url))
            p4.goto(site_url)
            p4.locator(".stage canvas").wait_for()
            assert p4.get_by_label("Demo", exact=True).input_value() == "demo"
            p4.get_by_role("link", name="Classic viewer").click()
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 3")
            p4.click("#peak")
            assert "302" in p4.inner_text("#frame")
            assert any(u.endswith("/episodes.json") for u in requests), requests
            assert any(u.endswith("/three.min.js") for u in requests), requests
            assert any(u.endswith("/viewer3d.js") for u in requests), requests
            assert any(u.endswith("/app.js") for u in requests), requests
            assert not any(u.endswith("/arm.json.gz") for u in requests), requests
            p4.select_option("#changeRobot", "arm")
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 6")
            assert sum(u.endswith("/arm.json.gz") for u in requests) == 1, requests
            assert p4.locator(".heatRow output").nth(2).inner_text() == "0.324 rad"
            assert p4.evaluate("ep.model.geoms.length") == 20
            assert p4.locator("#c0").evaluate("c=>!!c.getContext('webgl2')")
            # Switching back and forth reuses cached demos without refetching
            p4.select_option("#changeRobot", "demo")
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 3")
            p4.select_option("#changeRobot", "arm")
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 6")
            assert sum(u.endswith("/arm.json.gz") for u in requests) == 1, requests
            p4.close()
        finally:
            server.shutdown()
            server.server_close()
        assert not errors, errors

        # Split-asset site with demos=False and user recording
        slim_site = Path(tmp) / "slim_site"
        render_site(slim_site, path=path, demos=False)
        server2, slim_url = serve_dir(slim_site)
        try:
            slim_reqs = []
            p5 = browser.new_page(viewport={"width": 1280, "height": 970})
            p5.set_default_timeout(5000)
            p5.on("pageerror", lambda e: errors.append(e))
            p5.on("request", lambda req: slim_reqs.append(req.url))
            p5.goto(slim_url)
            p5.wait_for_function("document.querySelector('h1').textContent === 'Bench'")
            assert any(u.endswith("/initial.json") for u in slim_reqs), slim_reqs
            assert not any(u.endswith("/episodes.json") for u in slim_reqs), slim_reqs
            assert not any(u.endswith("/arm.json.gz") for u in slim_reqs), slim_reqs
            assert not p5.locator("#changeRobot").is_visible()
            assert not p5.locator("#env").is_visible()
            p5.close()
        finally:
            server2.shutdown()
            server2.server_close()
        assert not errors, errors
        print('PASS')
