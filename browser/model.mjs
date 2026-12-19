// Portable inference for the frozen PyTorch TemporalQuantileNet.
// Float64 accumulation, exact architecture; GELU erf approximation.
const sigmoid=x=>1/(1+Math.exp(-x));
const softplus=x=>Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x)));
function gelu(x) {
  const u=Math.abs(x)/Math.SQRT2,t=1/(1+0.3275911*u);
  const e=1-(((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t)*Math.exp(-u*u);
  return x*.5*(1+Math.sign(x)*e);
}
function dense(x,w,b){return w.map((v,i)=>v.reduce((s,a,j)=>s+a*x[j],b[i]));}
export function infer(weights,input,protocol,origin,key) {
  const {x,calendar,scale,rolling}=input;
  const width=weights['input.bias'].length,T=x.length;
  let z=x.map(row=>weights['input.weight'].map((w,i)=>w.reduce((s,a,j)=>s+a[0]*row[j],weights['input.bias'][i])));
  for(const [block,d] of [1,2,4].entries()) {
    const prefix='blocks.'+block+'.',w=weights[prefix+'conv.weight'],b=weights[prefix+'conv.bias'],nw=weights[prefix+'norm.weight'],nb=weights[prefix+'norm.bias'];
    z=z.map((old,t)=>{
      const values=w.map((filters,o)=>{
        let sum=b[o];for(let c=0;c<width;c++)for(let k=0;k<3;k++){const j=t+(k-2)*d;if(j>=0)sum+=filters[c][k]*z[j][c];}return sum;
      });
      const mean=values.reduce((s,v)=>s+v,0)/width;
      const var_=values.reduce((s,v)=>s+(v-mean)**2,0)/width;
      return old.map((v,c)=>v+gelu((values[c]-mean)/Math.sqrt(var_+1e-5)*nw[c]+nb[c]));
    });
  }
  const state=[...z[T-1],...Array.from({length:width},(_,c)=>z.reduce((s,row)=>s+row[c],0)/T)];
  return calendar.map((cal,h)=>{
    const hidden=dense([...state,...cal],weights['head.0.weight'],weights['head.0.bias']).map(gelu);
    const out=dense(hidden,weights['head.2.weight'],weights['head.2.bias']);
    const mid=softplus(out[0]), delta=(1-protocol.blend_weight)*(rolling[h]-scale*mid);
    const [q10,q50,q90]=[mid*sigmoid(out[1]),mid,mid+softplus(out[2])].map(v=>Math.max(0,v*scale+delta));
    const margin=scale*protocol.normalized_margins[h];
    const date=new Date(origin+'T00:00:00Z');date.setUTCDate(date.getUTCDate()+h);
    return {series:key,origin,horizon:h+1,target_date:date.toISOString().slice(0,10),actual:null,clean:false,q10,q50,q90,lower80:Math.max(0,q10-margin),upper80:q90+margin,rolling:rolling[h]};
  });
}
