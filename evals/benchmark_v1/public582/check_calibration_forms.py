"""Smoke-test the two offline calibration forms without creating ratings."""
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(__file__).resolve().parents[3] / "artifacts/evaluation/public582_v1"
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
        headless=True,
    )
    for name, count in (("primary36", 36), ("overlap18", 18)):
        page = browser.new_page()
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((out / f"{name}_fashionclip.html").as_uri())
        page.locator(".numbers button").first.wait_for()
        assert page.locator(".numbers button").count() == count
        assert page.locator(".criteria").is_visible()
        for index in range(count):
            page.locator(".numbers button").nth(index).click()
            assert page.locator(".thread .assistant").count() > 0
            assert page.locator(".criteria select").count() >= 2
            assert page.locator(".choices button").count() >= 4
        saved = page.evaluate("localStorage.length")
        assert not errors, errors
        print(f"OK {name}: {count} rows, interactive criteria, saved entries={saved}")
        page.close()
    browser.close()
