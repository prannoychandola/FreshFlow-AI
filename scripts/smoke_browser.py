"""Run with Playwright + Chromium already installed and server running."""
import argparse
import os
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser()
p.add_argument("--url",default="http://127.0.0.1:8000")
p.add_argument("--screenshot",default="docs/dashboard.png")
a=p.parse_args()
with sync_playwright() as playwright:
    browser=playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None,headless=True,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":1100},device_scale_factor=1)
    errors=[]
    page.on("pageerror",lambda error:errors.append(str(error)))
    page.goto(a.url,wait_until="networkidle")
    page.wait_for_function("document.querySelector('#systemStatus').textContent==='Benchmark ready'")
    assert page.locator("#forecastRows tr").count()==7
    initial=page.locator("#orderQty").inner_text()
    page.locator("#planDate").select_option(index=7)
    page.wait_for_function("document.querySelector('#planNote').textContent.includes('unscored')")
    page.locator("#capacity").fill("0")
    page.locator("#planForm button").click()
    page.wait_for_function("document.querySelector('#orderQty').textContent==='0'")
    page.locator("#replayBtn").click()
    page.wait_for_function("document.querySelector('#replayBtn').disabled===false")
    assert page.locator("#replayRows tr").count()==5
    page.locator("#capacity").fill("")
    page.locator("#planDate").select_option(index=0)
    page.wait_for_function("!document.querySelector('#planNote').textContent.includes('unscored')")
    page.locator("#seriesSelect").select_option(index=1)
    page.wait_for_function("document.querySelector('#seriesMeta').textContent.includes('Anonymized IDs')")
    page.locator("#replayBtn").click()
    page.wait_for_function("document.querySelector('#replayScenario').textContent.includes('no capacity cap')")
    page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
    page.locator("body").click(position={"x":5,"y":5})
    page.screenshot(path=a.screenshot,full_page=False)
    assert not errors,errors
    mobile=browser.new_page(viewport={"width":390,"height":844},device_scale_factor=1,is_mobile=True)
    mobile.goto(a.url,wait_until="networkidle")
    mobile.wait_for_function("document.querySelector('#systemStatus').textContent==='Benchmark ready'")
    assert mobile.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
    mobile.screenshot(path=a.screenshot.replace(".png","-mobile.png"),full_page=False)
    browser.close()
    print("Browser smoke passed: dashboard, next-day inference, capacity-constrained plan, replay, series selector, mobile overflow.")
