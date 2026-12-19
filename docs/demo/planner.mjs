import Solver from './vendor/solver.mjs';

// Continuous scenario-recourse LP: one shared schedule, age-specific flows.
export function optimize(paths, req) {
  const P=paths.length,H=7,S=3,L=req.shelf_life,lead=req.lead;
  const weights=[.2,.6,.2], costs={shortage:req.shortage,expiry:req.expiry,holding:req.holding,ordering:req.ordering};
  const finite=(x,max=1e6)=>Number.isFinite(x)&&x>=0&&x<=max;
  if(P<1||P>8||req.items.length!==P||new Set(req.items.map(i=>i.series)).size!==P||
     !Number.isInteger(L)||L<1||L>7||!Number.isInteger(lead)||lead<0||lead>3||
     Object.values(costs).some(c=>!finite(c,1000))||costs.shortage<=0||costs.expiry<=0||
     !req.items.every(i=>finite(i.fresh_stock))||[req.capacity,req.daily_order_limit].some(v=>v!==null&&!finite(v))||
     paths.some(p=>p.length!==H||p.some(q=>q.length!==3||q.some(v=>!Number.isFinite(v)||v<0)||q[0]>q[1]||q[1]>q[2]))) {
    throw Error('Invalid scenario assumptions or forecast paths.');
  }
  const variables={},constraints={};
  const order=(i,t)=>'o_'+i+'_'+t;
  const sold=(i,k,t,a)=>'s_'+i+'_'+k+'_'+t+'_'+a;
  const remain=(i,k,t,a)=>'r_'+i+'_'+k+'_'+t+'_'+a;
  const unmet=(i,k,t)=>'u_'+i+'_'+k+'_'+t;
  function variable(name,cost) {variables[name]={cost};}
  let row=0;
  function constraint(terms,type,rhs){
    const id='c'+row++;constraints[id]={[type]:rhs};
    for(const [name,coefficient] of terms){variables[name][id]=coefficient;}
  }
  for(let i=0;i<P;i++){
    for(let t=0;t<H;t++){
      variable(order(i,t),costs.ordering);
      if(t+lead>=H)constraint([[order(i,t),1]],'max',0);
    }
    for(let k=0;k<S;k++)for(let t=0;t<H;t++){
      variable(unmet(i,k,t),weights[k]*costs.shortage);
      for(let a=0;a<L;a++){
        variable(sold(i,k,t,a),0);
        variable(remain(i,k,t,a),weights[k]*(a===0?costs.expiry:costs.holding+(t===H-1?costs.expiry:0)));
      }
    }
    for(let k=0;k<S;k++)for(let t=0;t<H;t++){
      const demand=[[unmet(i,k,t),1]];
      for(let a=0;a<L;a++){
        const flow=[[sold(i,k,t,a),1],[remain(i,k,t,a),1]];
        if(t>0&&a<L-1)flow.push([remain(i,k,t-1,a+1),-1]);
        if(a===L-1&&t>=lead)flow.push([order(i,t-lead),-1]);
        constraint(flow,'equal',t===0&&a===L-1?req.items[i].fresh_stock:0);
        demand.push([sold(i,k,t,a),1]);
      }
      constraint(demand,'equal',paths[i][t][k]);
    }
  }
  if(req.capacity!==null)for(let k=0;k<S;k++)for(let t=0;t<H;t++){
    const terms=[];for(let i=0;i<P;i++)for(let a=0;a<L;a++)terms.push([sold(i,k,t,a),1],[remain(i,k,t,a),1]);
    constraint(terms,'max',req.capacity);
  }
  if(req.daily_order_limit!==null)for(let t=0;t<H;t++)constraint(Array.from({length:P},(_,i)=>[order(i,t),1]),'max',req.daily_order_limit);
  const solution=Solver.Solve({optimize:'cost',opType:'min',constraints,variables},1e-8);
  if(!solution.feasible||!solution.bounded||!Number.isFinite(solution.result))throw Error('No feasible plan. Check opening stock, capacity and lead time.');
  const value=name=>Math.max(0,solution[name]??0);
  // Recheck every returned flow and cap; never show an invalid schedule.
  const lhs={};for(const [name,coeffs] of Object.entries(variables))for(const [id,c] of Object.entries(coeffs))if(id!=='cost')lhs[id]=(lhs[id]??0)+c*value(name);
  for(const [id,c] of Object.entries(constraints)){
    const v=lhs[id]??0,rhs=c.equal??c.max,tol=2e-6*Math.max(1,Math.abs(rhs));
    if(c.equal!==undefined?Math.abs(v-rhs)>tol:v>rhs+tol)throw Error('Numerical feasibility check failed. Try a smaller scenario.');
  }
  const orders=Array.from({length:P},(_,i)=>Array.from({length:H},(_,t)=>value(order(i,t))));
  const orderTotal=orders.flat().reduce((s,v)=>s+v,0);
  const scenario_results=weights.map((weight,k)=>{
    let expiry=0,holding=0,terminal=0,shortage=0,total=0;
    for(let i=0;i<P;i++)for(let t=0;t<H;t++){
      shortage+=value(unmet(i,k,t));total+=paths[i][t][k];expiry+=value(remain(i,k,t,0));
      for(let a=1;a<L;a++){holding+=value(remain(i,k,t,a));if(t===H-1)terminal+=value(remain(i,k,t,a));}
    }
    return {scenario:['low','median','high'][k],weight,shortage,expiry,surviving_inventory_days:holding,terminal_stock:terminal,total_demand:total,scenario_cost:shortage*costs.shortage+(expiry+terminal)*costs.expiry+holding*costs.holding+orderTotal*costs.ordering};
  });
  const expected_cost=scenario_results.reduce((s,v)=>s+v.weight*v.scenario_cost,0);
  if(Math.abs(expected_cost-solution.result)>2e-6*Math.max(1,expected_cost))throw Error('Numerical objective check failed.');
  return {orders,expected_cost,scenario_results,lead_time:lead,shelf_life:L,capacity:req.capacity,daily_order_limit:req.daily_order_limit,status:'optimal',optimizer_note:'Scenario recourse LP may choose non-FEFO allocation; independent replay always uses FEFO. Surviving terminal stock is penalized, not counted as actual expiry.'};
}
