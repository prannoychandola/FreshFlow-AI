import { optimize } from './planner.mjs';
self.onmessage=({data})=>{try{self.postMessage({result:optimize(data.paths,data.req)})}catch(e){self.postMessage({error:e.message})}};
