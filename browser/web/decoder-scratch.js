// Color closed lifetimes (a tensor's final read cannot overlap another tensor's
// first write in the same dispatch). Plan largest first so later, smaller images
// can reuse high-resolution slots. Weights and external bindings have no key.
export function planScratch(ops) {
  const ranges=new Map(),slots=[],resets=new Map();
  ops.forEach(({bindings},i)=>{
    for(const t of bindings) if(t.key){
      if(!ranges.has(t))ranges.set(t,{t,first:i,last:i});else ranges.get(t).last=i;
    }
  });
  for(const r of [...ranges.values()].sort((a,b)=>b.t.size-a.t.size)){
    let best;
    for(const slot of slots){
      if(slot.size<r.t.size || (best && slot.size>=best.size))continue;
      if(slot.ranges.every(s=>r.last<s.first || s.last<r.first))best=slot;
    }
    if(!best){best={size:r.t.size,ranges:[]};slots.push(best);}
    best.ranges.push(r);
  }
  for(const slot of slots){
    slot.ranges.sort((a,b)=>a.first-b.first);
    let prev=slot.ranges.at(-1).t; // include reuse across successive frames
    for(const {t,first} of slot.ranges){
      if(t.w && prev.key!==t.key){if(!resets.has(first))resets.set(first,[]);resets.get(first).push(t);}
      prev=t;
    }
  }
  return {slots,resets};
}
