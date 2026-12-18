import assert from 'node:assert/strict';
import test from 'node:test';
import {guardedDecoder} from '../web/mixed-decoder.js';

function session() {
  return {runs:0,disposals:0,closes:0, async run(){this.runs++;return {img:{dispose:()=>this.disposals++}};},
    healthy:async()=>true, async close(){this.closes++;}};
}

test('mixed decoding checks health every frame and compares against FP32 once per portrait',async()=>{
  const ref=session(),fast=session(),a={},b={}; let checks=0,health=0;
  fast.healthy=async()=>{health++;return true;};
  const decoder=guardedDecoder(null,ref,fast,()=>{checks++;return {rms:.005,max:.05};});
  for(const photo of [a,a,b,b]) (await decoder.run({},photo)).img.dispose();
  assert.equal(decoder.precision,'mixed-fp16'); assert.equal(checks,2); assert.equal(health,4);
  assert.equal(ref.disposals,2); assert.equal(fast.disposals,4);
});

test('failed first-frame RGB check returns the reference instead of the bad candidate',async()=>{
  const ref=session(),fast=session(),decoder=guardedDecoder(null,ref,fast,()=>({rms:NaN,max:.01}));
  const {img}=await decoder.run({},{}); assert.equal(ref.disposals,0); img.dispose();
  assert.equal(decoder.precision,'fp32'); assert.equal(ref.runs,1); assert.equal(fast.disposals,1); assert.equal(fast.closes,1);
});

test('a corrupted later frame is rerun at FP32 before compositing',async()=>{
  const ref=session(),fast=session(),photo={}; fast.healthy=async()=>fast.runs===1;
  const decoder=guardedDecoder(null,ref,fast,()=>({rms:0,max:0}));
  for(let i=0;i<3;i++) (await decoder.run({},photo)).img.dispose();
  assert.equal(decoder.precision,'fp32'); assert.equal(ref.runs,3); assert.equal(fast.runs,2); assert.equal(fast.closes,1);
});
