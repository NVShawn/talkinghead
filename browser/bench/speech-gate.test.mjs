import assert from 'node:assert/strict';import test from 'node:test';import {classifyFrames,speechGate} from '../web/speech-gate.js';
const clock=times=>({timeSpeechFrames:async()=>times});
test('strict threshold uses unrounded median warm-frame throughput',()=>{
  assert.deepEqual(classifyFrames([600,500,300]),{audioOnly:false,fps:2});
  assert.equal(classifyFrames([499,499.999,500]).audioOnly,false);
  assert.ok(classifyFrames([500.001,400,600]).audioOnly);
  for(const bad of [[],[0,1,1],[1,1,Infinity]])assert.throws(()=>classifyFrames(bad));
});
test('persist both outcomes per renderer, migrate deployed slow result, retest explicitly',async t=>{
  for(const k of ['localStorage','sessionStorage']){const prev=Object.getOwnPropertyDescriptor(globalThis,k),m=new Map();
    Object.defineProperty(globalThis,k,{configurable:true,value:{getItem:k=>m.get(k),setItem:(k,v)=>m.set(k,v),removeItem:k=>m.delete(k)}});
    t.after(()=>{if(prev)Object.defineProperty(globalThis,k,prev);else delete globalThis[k];});}
  const g=speechGate('low','build','ua');assert.equal(g.cached(),null);g.begin();assert.equal(g.cached().reason,'interrupted');
  assert.equal((await g.measure(clock([600,600,700]))).audioOnly,true);assert.equal(g.cached().cached,true);
  assert.equal(speechGate('standard','build','ua').cached(),null);assert.equal(speechGate('low','new','ua').cached(),null);
  const never={timeSpeechFrames(){throw Error('should not probe');}};
  assert.ok((await speechGate('low','build','ua').measure(never)).audioOnly);
  g.reset();assert.equal(g.cached(),null);g.begin();await g.measure(clock([500,500,500]));
  const fresh=speechGate('low','build','ua');fresh.begin();assert.deepEqual(await fresh.measure(never),{audioOnly:false,fps:2,reason:'measured',cached:true});
  const legacy='talkinghead-speech-gate:v1:997c3e47a29ae068:low:ua';localStorage.setItem(legacy,'1.25');
  const migrated=speechGate('low',undefined,'ua');assert.equal((await migrated.measure(never)).fps,1.25);migrated.reset();assert.equal(migrated.cached(),null);
  g.reset();g.begin();await assert.rejects(g.measure({timeSpeechFrames:async()=>{throw Error('lost')}}));assert.equal(g.cached(),null);
  // Private modes can deny localStorage writes; still reuse within the tab.
  localStorage.setItem=()=>{throw Error('denied')};let calls=0;
  const engine={async timeSpeechFrames(){calls++;return [250,250,250];}};
  await Promise.all([g.measure(engine),g.measure(engine)]);assert.equal(calls,1);
  assert.equal((await speechGate('low','build','ua').measure(never)).fps,4);
});
