"""Run against the local demo server with Python Playwright and Chromium."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    from policydiff import Run, save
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
        save(path,a,b,dt=.05)
        load()
        p.click('#actions')
        assert 'effort' in p.inner_text('#tbl')
        p.click('#importBtn');p.click('#reset')
        p.set_viewport_size({'width':390,'height':844})
        print('mobile width',p.evaluate('document.documentElement.scrollWidth'))
        assert not errors,errors
        print('PASS')
