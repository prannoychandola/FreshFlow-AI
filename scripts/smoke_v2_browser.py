"""V2 end-to-end browser smoke; install Playwright and Chromium separately."""
import argparse
import os
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser()
p.add_argument("--url",default="http://127.0.0.1:8000")
p.add_argument("--screenshot",default="docs/dashboard-v2.png")
a=p.parse_args()
with sync_playwright() as playwright:
    browser=playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None,headless=True,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":1100},device_scale_factor=1)
    errors=[];page.on("pageerror",lambda err:errors.append(str(err)))
    page.goto(a.url,wait_until="networkidle")
    page.wait_for_function("document.querySelector('#v2Status').textContent==='Verified model bundle'")
    page.wait_for_function("document.querySelectorAll('#scheduleBody tr').length===1")
    assert page.locator("#v2ForecastRows tr").count()==7
    assert page.locator("#v2ReplayRows tr").count()==4
    assert page.locator("#horizonTable tr").count()==7
    assert page.locator("#v2Wape").inner_text()=="30.28%"
    page.locator("#v2Origin").select_option("2024-07-03")
    page.wait_for_function("document.querySelector('#v2SeriesMeta').textContent.includes('saved-model inference')")
    page.locator("#v2Series").select_option(index=1)
    page.wait_for_function("document.querySelector('#v2SeriesMeta').textContent.includes(document.querySelector('#v2Series').value)")
    page.locator("#addSku").click()
    assert page.locator(".basket-item").count()==2
    page.locator("#sharedCap").fill("0")
    page.locator("#multiForm button.primary").click()
    page.wait_for_function("document.querySelectorAll('#scheduleBody tr').length===2 && document.querySelector('#v2Total').textContent==='0'")
    page.locator(".basket-item input").first.fill("1")
    page.locator("#multiForm button.primary").click()
    page.wait_for_function("document.querySelector('#planContext').textContent.includes('No feasible')")
    assert page.locator("#scheduleBody tr").count()==0
    page.locator(".basket-item input").first.fill("0")
    page.locator("#sharedCap").fill("15")
    page.locator("#orderCap").fill("8")
    page.locator("#multiForm button.primary").click()
    page.wait_for_function("document.querySelectorAll('#scheduleBody tr').length===2")
    assert "capacity 15" in page.locator("#planContext").inner_text()
    page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
    page.screenshot(path=a.screenshot,full_page=False)
    page.locator("#planner").scroll_into_view_if_needed()
    page.screenshot(path=a.screenshot.replace(".png","-planner.png"),full_page=False)
    assert not errors,errors
    mobile=browser.new_page(viewport={"width":390,"height":844},device_scale_factor=1,is_mobile=True)
    mobile.goto(a.url,wait_until="networkidle")
    mobile.wait_for_function("document.querySelector('#v2Status').textContent==='Verified model bundle'")
    assert mobile.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
    mobile.screenshot(path=a.screenshot.replace(".png","-mobile.png"),full_page=False)
    legacy=browser.new_page()
    legacy.goto(a.url+"/v1",wait_until="networkidle")
    legacy.wait_for_function("document.querySelector('#systemStatus').textContent==='Benchmark ready'")
    assert legacy.locator("#forecastRows tr").count()==7
    browser.close()
    print("V2 browser smoke passed: actual seven-horizon inference, basket, shared capacity zero, infeasible stock, constrained schedule, mobile, legacy V1.")
