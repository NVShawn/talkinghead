import assert from 'node:assert/strict';
import test from 'node:test';
import {LocalVoice,LowMemoryVoice} from '../web/text-playback.js';

function mockWorkers(t,reply){
  const prev=globalThis.Worker,workers=[];
  globalThis.Worker=class {
    constructor(){workers.push(this);}
    postMessage(msg){queueMicrotask(()=>this.onmessage({data:{id:msg.id,...reply(msg)}}));}
    terminate(){this.closed=true;}
  };
  t.after(()=>{if(prev===undefined)delete globalThis.Worker;else globalThis.Worker=prev;});
  return workers;
}
test('retries a blocked thread pool using a fresh single-thread worker',async t=>{
  const seen=[],url='https://example.test/revision/voice.onnx';
  const workers=mockWorkers(t,({maxThreads,modelURL})=>{seen.push(modelURL);return maxThreads===1?{result:{sampleRate:22050,threads:1}}:{error:'blocked nested worker',retrySingleThread:true};});
  const voice=new LocalVoice();await voice.init({modelURL:url});
  assert.deepEqual(seen,[url,url]);
  assert.equal(workers.length,2);assert.ok(workers[0].closed);
  assert.equal(voice.threads,1);assert.equal(voice.sampleRate,22050);
  voice.close();assert.ok(workers[1].closed);
});
test('low-memory voice never keeps a worker resident during rendering',async t=>{
  const calls=[],pcm=Float32Array.of(.5,-.25);
  const workers=mockWorkers(t,msg=>{calls.push(msg);return {result:msg.op==='speak'?pcm:{sampleRate:22050,threads:1,cache:{hits:2}}};});
  const voice=new LowMemoryVoice(),modelURL='https://example.test/version/puck.onnx';
  await voice.init({modelURL});assert.ok(workers[0].closed);assert.equal(voice.sampleRate,22050);
  assert.deepEqual(await voice.synthesize('Hi'),pcm);assert.ok(workers[1].closed);
  assert.deepEqual(calls.map(m=>m.op),['prefetch','init','speak']);
  for(const m of calls.slice(0,2)){assert.equal(m.maxThreads,1);assert.equal(m.modelURL,modelURL);}
});
test('unrelated initialization failures are surfaced without another download',async t=>{
  const workers=mockWorkers(t,()=>({error:'voice download failed',retrySingleThread:false}));
  const voice=new LocalVoice();await assert.rejects(voice.init(),/voice download failed/);
  assert.equal(workers.length,1);voice.close();
});
