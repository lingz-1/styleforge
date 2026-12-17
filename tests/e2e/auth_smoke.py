"""Exercise protected API, Vite, identity changes and image downloads on loopback."""

import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import Error, expect, sync_playwright

from styleforge_smoke import EDGE_PATH, PNG_BASE64

ROOT = Path(__file__).resolve().parents[2]
WEB = "http://127.0.0.1:15174"
API = "http://127.0.0.1:18001"


def start(stack, command, env, cwd):
    process = subprocess.Popen(command, cwd=cwd, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
    stack.callback(process.wait, timeout=10)
    stack.callback(process.terminate)
    return process


def main():
    user = "browser-" + secrets.token_hex(6)
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode()).hexdigest()
    with ExitStack() as stack:
        api = start(stack, [sys.executable, "tests/e2e/run_api.py"], dict(
            os.environ, STYLEFORGE_E2E_API_PORT="18001",
            STYLEFORGE_TOKEN_DIGESTS=json.dumps({digest: user}),
        ), ROOT)
        web = start(stack, [os.getenv("STYLEFORGE_NODE", "node.exe"), "node_modules/vite/bin/vite.js", "--port", "15174"],
                    dict(os.environ, STYLEFORGE_API_PROXY_TARGET=API, VITE_TASK_TIMEOUT_MS="500"),
                    ROOT / "apps/web")
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(executable_path=str(EDGE_PATH), headless=True)
        stack.callback(browser.close)
        page = browser.new_page()
        for _ in range(60):
            assert api.poll() is None and web.poll() is None
            try:
                with urlopen(WEB, timeout=1):
                    if page.request.get(API + "/health").status == 401:
                        break
            except OSError:
                pass
            except Error:
                if api.poll() is not None:
                    raise
            time.sleep(0.5)
        else:
            raise AssertionError("Protected server did not start")
        auth = {"Authorization": "Bearer " + token}
        assert page.request.get(API + "/health", headers=auth).status == 200
        assert page.request.get(API + "/metrics", headers=auth).status == 200
        upload = page.request.post(API + f"/wardrobes/{user}/items/photo", headers=auth, data={
            "filename": "top.png", "content_base64": PNG_BASE64, "item_type": "top",
            "name": "Fixture", "color": "white", "gender": "women",
        })
        assert upload.status == 201, upload.status
        page.goto(WEB + "/settings", wait_until="networkidle")
        page.get_by_placeholder("用户 ID").fill(user)
        page.locator('input[type="password"]').fill(token)
        with page.expect_response(lambda r: r.url.endswith(f"/preferences/{user}/evaluation")) as result:
            page.get_by_text("应用身份并刷新", exact=True).click()
        assert result.value.status == 200
        page.goto(WEB + "/wardrobe", wait_until="networkidle")
        page.get_by_role("button", name="全部展开").click()
        expect(page.locator('img[src^="blob:"]').first).to_be_visible()
        page.goto(WEB + "/settings", wait_until="networkidle")
        with page.expect_response(lambda r: r.url.endswith(f"/preferences/{user}/evaluation")) as result:
            page.get_by_text("清除令牌", exact=True).click()
        assert result.value.status == 401
        print("Bearer API, browser identity, images and logout passed")
        subprocess.run([sys.executable, "tests/e2e/recommend_timeout_recovery.py"],
                       cwd=ROOT, check=True, timeout=60)


if __name__ == "__main__":
    main()
