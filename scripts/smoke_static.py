"""Smoke-test the standalone site through the actual Chromium browser."""
from playwright.sync_api import sync_playwright
import os,sys
base=os.getenv("FRESHFLOW_STATIC_URL","http://127.0.0.1:8765/demo/")
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE") or None, args=["--no-sandbox","--disable-dev-shm-usage"])
    for viewport in [{"width":1440,"height":1050},{"width":390,"height":844}]:
        page=browser.new_page(viewport=viewport)
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(base,wait_until="networkidle")
        page.wait_for_function("document.querySelector('#v2Cost').textContent !== '—'")
        assert page.locator("#v2ForecastRows tr").count()==7
        assert "live browser model inference" in page.locator("#v2SeriesMeta").inner_text()
        assert page.locator("#v2Wape").inner_text()=="30.28%"
        assert page.locator("#scheduleBody tr").count()==1
        original=page.locator("#v2Cost").inner_text()
        page.locator("#v2Series").select_option(index=1)
        page.wait_for_function("document.querySelector('#v2SeriesMeta').textContent.includes(document.querySelector('#v2Series').value)")
        page.locator("#addSku").click()
        page.locator("#sharedCap").fill("30")
        page.locator("#orderCap").fill("10")
        page.locator("#optimizeButton").click()
        page.wait_for_function("document.querySelectorAll('#scheduleBody tr').length === 2")
        assert page.locator("#v2Cost").inner_text()!=original
        page.locator("#v2Origin").select_option("2024-06-26")
        page.wait_for_function("document.querySelector('#planContext').textContent.includes('2024-06-26')")
        assert "historical" in page.locator("#v2SeriesMeta").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
        assert not errors,errors
        if os.getenv("FRESHFLOW_SCREENSHOTS"):
            page.screenshot(path=f"/tmp/ff-static-{viewport['width']}.png",full_page=True)
        print(f"{viewport['width']}px: live forecast, constrained two-product LP, historical replay, layout, no page errors")
        page.close()
    browser.close()
