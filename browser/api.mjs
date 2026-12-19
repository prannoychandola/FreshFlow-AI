import {infer} from './model.mjs';
const cache=new Map();
function load(path) {
  if(!cache.has(path)) cache.set(path,fetch(new URL('data/'+path,import.meta.url)).then(r=>{if(!r.ok)throw Error('Demo artifact unavailable');return r.json()}).catch(e=>{cache.delete(path);throw e}));
  return cache.get(path);
}
async function forecast(key,origin) {
  if(!/^\d+:\d+$/.test(key))throw Error('Invalid series');
  const [record,report]=await Promise.all([load(key.replace(':','-')+'.json'),load('report.json')]);
  const unscored=origin===report.next_unscored_date;
  const path=unscored?infer(await load('weights.json'),record.input,report.protocol,origin,key):record.paths[origin];
  if(!path)throw Error('Forecast origin outside the snapshot');
  return {series:key,origin,unscored,path,history:record.history.filter(x=>x.date<origin).slice(-28)};
}
const optimize=(paths,req)=>new Promise((resolve,reject)=>{
  const worker=new Worker(new URL('./planner-worker.mjs',import.meta.url),{type:'module'});
  const finish=()=>{clearTimeout(timer);worker.terminate()};
  const timer=setTimeout(()=>{finish();reject(Error('Planner exceeded 25 seconds on this device. Try fewer products or a shorter shelf life.'))},25000);
  worker.onmessage=({data})=>{finish();data.error?reject(Error(data.error)):resolve(data.result)};
  worker.onerror=()=>{finish();reject(Error('Local optimizer could not run'))};
  worker.postMessage({paths,req});
});
export async function browserApi(path,opts) {
  const url=new URL(path,'https://local.invalid'),p=url.pathname;
  if(p==='/report'||p==='/replay')return load(p.slice(1)+'.json');
  if(p==='/series'){
    const q=url.searchParams.get('q')??'', all=(await load('catalogue.json')).filter(i=>i.series.includes(q));
    return {total:all.length,items:all.slice(0,40)};
  }
  if(p.startsWith('/forecast/'))return forecast(decodeURIComponent(p.slice(10)),url.searchParams.get('origin'));
  if(p==='/plan'){
    const req=JSON.parse(opts.body);
    const data=await Promise.all(req.items.map(i=>forecast(i.series,req.origin)));
    const paths=data.map(d=>d.path.map(x=>[x.q10,x.q50,x.q90]));
    return {items:req.items.map(i=>i.series),dates:data[0].path.map(x=>x.target_date),origin:req.origin,unscored:data[0].unscored,normalized_unit:true,result:await optimize(paths,req)};
  }
  throw Error('Unknown offline demo operation');
}
