import assert from 'node:assert/strict';
import test from 'node:test';
import {planScratch} from '../web/decoder-scratch.js';
import {guardedFullPrecision} from '../web/tiled-warp.js';

const image=(key,size)=>({key,size,w:8});
test('decoder scratch never aliases live inputs and outputs; clears halos across frame wrap',()=>{
  const a=image('A',2048),b=image('B',1024),c=image('C',1024),d=image('C',1024);
  const ops=[[a],[a,b],[b,c],[c],[d]].map(bindings=>({bindings}));
  const {slots,resets}=planScratch(ops);
  for(const slot of slots) {
    for(let i=0;i<slot.ranges.length;i++) {
      const r=slot.ranges[i],prev=slot.ranges.at(i-1);
      assert.ok(slot.size>=r.t.size);
      if(i) assert.ok(prev.last<r.first);
      assert.equal(resets.get(r.first)?.includes(r.t)??false,prev.t.key!==r.t.key);
    }
  }
  assert.equal(slots.length,2); assert.equal(slots.reduce((s,x)=>s+x.size,0),3072);
});

test('a decoder RGB mismatch returns the original image on the same frame',async()=>{
  const images=[];
  const session=label=>({async run(){const img={label,dispose(){this.disposed=true;}};images.push(img);return {img};},close(){}});
  const dec=guardedFullPrecision(null,session('reference'),session('candidate'),'decoder','img',()=>false);
  const photo={};
  assert.equal((await dec.run({feat:{}},photo)).img.label,'reference');
  assert.equal(images[0].disposed,true); assert.equal(dec.backend,'ort');
  assert.equal((await dec.run({feat:{}},photo)).img.label,'reference');
  assert.equal(images.length,3);
});
