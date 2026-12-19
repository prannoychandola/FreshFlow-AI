"""Rebuild the standalone frontend; vendored solver is pinned with its license."""
from pathlib import Path
import shutil
from scripts.export_browser import run
root=Path(__file__).resolve().parents[1]; out=root/'docs'/'demo'; web=root/'web'
run()
for name in ['style.css','advanced.css']: shutil.copy2(web/name,out/name)
for name in ['model.mjs','planner.mjs','planner-worker.mjs','api.mjs']: shutil.copy2(root/'browser'/name,out/name)
html=(web/'advanced.html').read_text().replace('/static/','./').replace('href="/"','href="./"')
repo='https://github.com/prannoychandola/FreshFlow-AI'
live='https://freshflow-ai-live.onrender.com/'
html=html.replace('href="/v1"','href="'+repo+'/blob/main/docs/V1-README.md"')
html=html.replace('<a href="https://prannoychandola.github.io/FreshFlow-AI/demo/">Instant browser fallback ↗</a>','')
html=html.replace('<a href="/docs" target="_blank" rel="noopener">API documentation ↗</a>',f'<a href="{live}" target="_blank" rel="noopener">Full live FastAPI studio ↗</a><a href="{repo}" target="_blank" rel="noopener">Source & setup ↗</a>')
html=html.replace('/api/v2/replay','./data/replay.json').replace('/api/v2/report','./data/report.json').replace('/api/v2/registry','./data/registry.json')
html=html.replace('Research prototype · 0.2','Browser demo · 0.2').replace('Historical benchmark and scenario planner.','Browser-native inference and planning.').replace('No point-of-sale connection or commercial results are claimed.','Choose from 24 high-volume series; evaluation metrics use all 1,200 holdout series. No POS connection or commercial results claimed.')
html=html.replace('At the next unscored origin the app evaluates the saved trained temporal model on snapshot history (PyTorch locally, equivalent NumPy inference in the hosted service).','At the next unscored origin, the trained PyTorch weights are evaluated directly in your browser on snapshot history. Earlier origins use frozen benchmark forecasts.')
html=html.replace('<script src="./advanced.js" defer>','<script type="module" src="./advanced.js">')
(out/'index.html').write_text(html)
js=(web/'advanced.js').read_text()
start=js.index('async function api('); end=js.index('\nfunction err(',start)
js=js[:start]+'async function api(path,opts){return browserApi(path,opts)}'+js[end:]
js="import {browserApi} from './api.mjs';\n"+js
js=js.replace('reportUI(r);replayUI(replay);', "reportUI(r);$('v2Origin').value=r.next_unscored_date;replayUI(replay);")
js=js.replace("$('v2Origin').addEventListener('change',()=>getForecast().catch(err))","$('v2Origin').addEventListener('change',()=>getForecast().then(()=>plan()).catch(err))")
js=js.replace('Verified model bundle','Browser model ready').replace('saved-model inference; no observed targets','live browser model inference; no observed targets')
(out/'advanced.js').write_text(js)
(root/'docs'/'.nojekyll').touch()
(root/'docs'/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=./demo/"><title>FreshFlow AI</title><p>Opening <a href="./demo/">FreshFlow AI browser studio</a>.</p></html>\n')
