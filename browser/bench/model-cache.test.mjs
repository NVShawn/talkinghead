import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {ModelCache,graphVersions} from '../web/model-cache.js';

function fixture(t, cache, fetcher){
  const prev=Object.getOwnPropertyDescriptor(globalThis,'caches');
  Object.defineProperty(globalThis,'caches',{configurable:true,value:{open:async()=>cache}});
  t.after(()=>prev?Object.defineProperty(globalThis,'caches',prev):delete globalThis.caches);
  t.mock.method(globalThis,'fetch',fetcher);
}
test('reuse pinned request URL across instances; new revision misses',async t=>{
  const entries=new Map(),requested=[];
  fixture(t,{match:async k=>entries.get(k)?.clone(),put:async(k,r)=>entries.set(k,r)},async url=>{requested.push(url);return new Response(Uint8Array.of(1,2,3));});
  const a='https://example.org/v1/model.onnx',b=a.replace('v1','v2');
  await new ModelCache('test').bytes(a);
  const warm=new ModelCache('test');assert.deepEqual([...new Uint8Array(await warm.bytes(a))],[1,2,3]);
  await warm.bytes(b);assert.deepEqual(requested,[a,b]);assert.equal(warm.stats.hits,1);assert.equal(warm.stats.localBytes,3);
});
test('cache lookup and quota failures do not stop inference',async t=>{
  fixture(t,{match:async()=>{throw Error('unavailable');},put:async()=>{throw Error('quota');}},async()=>new Response(Uint8Array.of(9)));
  const c=new ModelCache('test');assert.deepEqual([...new Uint8Array(await c.bytes('https://example.org/model'))],[9]);assert.equal(c.stats.notSaved,1);
});
test('partial response is never persisted',async t=>{
  let puts=0;fixture(t,{match:async()=>undefined,put:async()=>puts++},async()=>new Response('partial',{status:206}));
  await assert.rejects(new ModelCache('test').bytes('https://example.org/model'),/206/);assert.equal(puts,0);
});
test('local graph cache keys match shipped assets',async()=>{
  for(const [path,digest] of Object.entries(graphVersions)){
    const bytes=await readFile(new URL('../web/'+path,import.meta.url));assert.equal(createHash('sha256').update(bytes).digest('hex'),digest,path);
  }
});
