from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

scope = sys.argv[1] if len(sys.argv)>1 else 'smoke'
page = Path(__file__).resolve().parents[3]/'artifacts/evaluation/public582_v1'/(scope+'_fashionclip.html')
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
    p = browser.new_page()
    p.set_default_timeout(6000)
    errors = []
    p.on('pageerror',lambda ex:errors.append(str(ex)))
    p.goto(page.as_uri())
    p.locator('.numbers button').first.wait_for()
    count = dict(development=48,special=24,feedback=3,recheck=5,events=6,recall=2,cold=1,eventfix=6,slate=6,weather=6,regression78=78,smoke=6)[scope]
    if scope == 'regression78':
        import json
        pack = json.loads(page.with_suffix('.json').read_text(encoding='utf8'))
    assert p.locator('.numbers button').count()==count
    for i in range(count):
        p.locator('.numbers button').nth(i).click()
        if scope == 'regression78':
            size = len(pack['closets'][pack['rows'][i]['closet']])
            assert str(size) in p.locator('.thread .line button').first.inner_text()
        elif i<46:
            assert '582' in p.locator('.thread .line button').first.inner_text()
        assert p.locator('.thread .assistant').count()
        p.evaluate('Promise.all([...document.querySelectorAll(".thread img")].map(i=>i.decode()))')
    p.locator('.numbers button').first.click()
    p.locator('.thread .line button').first.click()
    assert p.locator('.gallery img').count()==582
    p.evaluate('Promise.all([...document.querySelectorAll(".gallery img")].map(i=>{i.loading="eager";return i.decode()}))')
    p.locator('.gallery button').first.click()
    assert p.locator('dialog .large').is_visible()
    assert not errors, errors
    print('OK:',count,'conversations, 582 images')
    browser.close()
