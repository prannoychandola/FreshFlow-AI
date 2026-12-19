import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {infer} from '../docs/demo/model.mjs';
import {optimize} from '../docs/demo/planner.mjs';
const data='./docs/demo/data/';
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const ref=read('./browser/parity-fixtures.json'),w=read(data+'weights.json'),protocol=read(data+'report.json').protocol;
let maxAbs=0,maxRel=0;
for(const {key,path} of ref.forecasts){
  const rec=read(data+key.replace(':','-')+'.json'),actual=infer(w,rec.input,protocol,ref.origin,key);
  for(let i=0;i<7;i++)for(const q of ['q10','q50','q90','lower80','upper80']){
    const error=Math.abs(actual[i][q]-path[i][q]);
    maxAbs=Math.max(maxAbs,error);maxRel=Math.max(maxRel,error/Math.max(1,Math.abs(path[i][q])));
    assert(error<=2e-5*Math.max(1,Math.abs(path[i][q])),key+' '+q+' '+error);
  }
}
console.log('Forecast parity: '+ref.forecasts.length+' series, max abs '+maxAbs+', max normalized '+maxRel);
for(const {request,paths,expected_cost} of ref.plans){
  const start=performance.now(),s=optimize(paths,request),error=Math.abs(s.expected_cost-expected_cost);
  assert(error<=1e-5*Math.max(1,expected_cost),JSON.stringify({expected_cost,result:s.expected_cost,error}));
  console.log('LP parity: '+request.items.length+' products; cost '+s.expected_cost.toFixed(8)+' vs '+expected_cost.toFixed(8)+'; '+Math.round(performance.now()-start)+' ms');
}
const req=structuredClone(ref.plans[0].request);req.capacity=0;req.items[0].fresh_stock=1;
assert.throws(()=>optimize(ref.plans[0].paths,req),/No feasible plan/);
console.log('Infeasible capacity correctly rejected');
