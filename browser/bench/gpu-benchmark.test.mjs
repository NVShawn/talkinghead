import test from 'node:test';
import assert from 'node:assert/strict';
import {measureStage,unsupported,profileKey,readChoices,saveChoices} from '../web/gpu-benchmark.js';

function fixture({ref=100,opt=40,badPose,broken=false,reason}={}){
  let clock=0,disposed=0,created=0; const order=[];
  const session=(name,ms)=>({async run(i){order.push(name+i);clock+=ms;if(broken&&name==='t')throw Error('allocation failed');
    created++;return {feat:{i:name==='t'&&i===badPose?-1:i,dispose(){disposed++;}}};}});
  return {args:{stage:'warp',field:'feat',reference:session('r',ref),prepareCandidate:async()=>{order.push('build');return session('t',opt);},
    reason,feeds:i=>i,sync:async()=>{},equals:(a,b)=>a.i===b.i,now:()=>clock},order,balanced:()=>assert.equal(disposed,created)};
}

test('warm reference first, alternate measured order, only choose a faster exact candidate',async()=>{
  const f=fixture(),r=await measureStage(f.args);assert.equal(r.selected,'tiled-fp32');assert.equal(r.verified_poses,4);
  assert.deepEqual(f.order,['r0','build','t0','t1','r1','r2','t2','t3','r3']);assert.equal(r.reference_ms,100);assert.equal(r.candidate_ms,40);f.balanced();
  for(const opt of [97,140]){const g=fixture({opt});assert.equal((await measureStage(g.args)).selected,'ort');g.balanced();}
});
test('reject mismatch, failed build/run or insufficient limits without losing reference times',async()=>{
  for(const options of [{badPose:2},{broken:true},{reason:'missing feature'}]){
    const f=fixture(options),r=await measureStage(f.args);assert.equal(r.selected,'ort');assert.equal(r.reference_ms,100);assert.equal(r.candidate_ms,null);
    if(options.reason)assert.ok(!f.order.includes('build'));f.balanced();
  }
  const f=fixture();f.args.prepareCandidate=()=>{throw Error('OOM');};assert.match((await measureStage(f.args)).reason,/OOM/);f.balanced();
});
test('slow phone stages shorten the trial; cancel releases all outputs',async()=>{
  const f=fixture({ref:2000});assert.equal((await measureStage(f.args)).samples,2);f.balanced();
  const g=fixture(),ctrl=new AbortController();g.args.signal=ctrl.signal;g.args.equals=()=>{ctrl.abort();return true;};
  await assert.rejects(measureStage(g.args),{name:'AbortError'});g.balanced();
});
test('feature/limit checks and browser/model/adapter-specific profile reuse',()=>{
  const device={features:new Set(),limits:{maxStorageBufferBindingSize:128*2**20,maxComputeInvocationsPerWorkgroup:256}};
  assert.match(unsupported('decoder',device),/shader-f16/);device.features.add('shader-f16');assert.equal(unsupported('decoder',device),null);
  device.limits.maxStorageBufferBindingSize=1024;assert.match(unsupported('warp',device),/maxStorageBufferBindingSize/);
  const key=(vendor,model,browser)=>profileKey({vendor},device,model,browser),k=key('img-tec','model1','Chrome/159');
  assert.notEqual(k,key('apple','model1','Chrome/159'));assert.notEqual(k,key('img-tec','model2','Chrome/159'));assert.notEqual(k,key('img-tec','model1','Chrome/160'));
  assert.equal(profileKey({},device,'model','Chrome'),null);
  const old=Object.getOwnPropertyDescriptor(globalThis,'localStorage'),entries=new Map();
  try {Object.defineProperty(globalThis,'localStorage',{configurable:true,value:{setItem:(k,v)=>entries.set(k,v),getItem:k=>entries.get(k)??null,removeItem:k=>entries.delete(k)}});
    const mixed={warp:'ort',decoder:'tiled-fp32'};assert.ok(saveChoices(k,mixed));assert.deepEqual(readChoices(k),mixed);
    entries.set(k,'{"warp":"unknown","decoder":"ort"}');assert.equal(readChoices(k),null);saveChoices(k,null);assert.equal(entries.size,0);
  }finally{if(old)Object.defineProperty(globalThis,'localStorage',old);else delete globalThis.localStorage;}
});
