"""Run against the local demo server with Python Playwright and Chromium."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading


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
    import shutil

    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
        p=browser.new_page(viewport={'width':1280,'height':970})
        errors=[]
        p.on('pageerror',lambda e:errors.append(e))
        p.goto(os.getenv('POLICYDIFF_URL','http://127.0.0.1:8765/'))
        p.set_default_timeout(3500)
        p.click('#peak')
        assert '302' in p.inner_text('#frame')
        assert '0.624' in p.inner_text('#finding')
        p.click('#overlay')
        assert p.locator('.scene').count()==1
        p.click('#replay')
        p.click('#peak')
        assert 'Hip action' in p.inner_text('#tbl')
        p.click('#evals')
        assert p.locator('#runs button').count()==6
        p.locator('#runs button').nth(1).click()
        p.click('#play')
        p.wait_for_timeout(260)
        p.click('#play')
        assert int(p.input_value('#seek'))>270
        with p.expect_download() as download:
            p.click('#exportBtn')
        path=Path(tmp)/'run.json'
        download.value.save_as(path)
        def load():
            p.click('#importBtn')
            p.set_input_files('#file',path)
            p.wait_for_selector('#modal',state='hidden')
        load()
        assert p.locator('#seed option').count()==1
        a,b=Run('First'),Run('Second','Hardware')
        jpeg=p.screenshot(type='jpeg')
        for i in range(4):
            a.log({'position':i},{'effort':0})
            b.log({'position':2*i},{'effort':1},jpeg=jpeg)
        save(path,a,b,dt=.05,task='Bench')
        load()
        p.click('#actions')
        assert 'effort' in p.inner_text('#tbl')
        p.click('#importBtn');p.click('#reset')
        p.set_viewport_size({'width':390,'height':844})
        print('mobile width',p.evaluate('document.documentElement.scrollWidth'))
        assert not errors,errors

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
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 3")
            p4.click("#peak")
            assert "302" in p4.inner_text("#frame")
            assert any(u.endswith("/episodes.json") for u in requests), requests
            assert any(u.endswith("/three.min.js") for u in requests), requests
            assert any(u.endswith("/viewer3d.js") for u in requests), requests
            assert any(u.endswith("/app.js") for u in requests), requests
            assert not any(u.endswith("/arm.json.gz") for u in requests), requests
            p4.click("#changeRobot")
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 6")
            assert sum(u.endswith("/arm.json.gz") for u in requests) == 1, requests
            assert p4.locator(".heatRow output").nth(2).inner_text() == "0.324 rad"
            assert p4.evaluate("ep.model.geoms.length") == 20
            assert p4.locator("#c0").evaluate("c=>!!c.getContext('webgl2')")
            # Switching back and forth reuses cached demos without refetching
            p4.click("#changeRobot")
            p4.wait_for_function("document.querySelectorAll('.heatRow').length === 3")
            p4.click("#changeRobot")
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
