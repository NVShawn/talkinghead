import assert from 'node:assert/strict';
import test from 'node:test';
import {guardedWarp} from '../web/tiled-warp.js';

function mockSession() {
  return {runs:0,closes:0,disposals:0, async run() {
    this.runs++;
    return {feat:{dispose:()=>this.disposals++}};
  }, async close(){this.closes++;}};
}

test('checks the original once per portrait, still runs the fast neural path on every frame',async()=>{
  const original=mockSession(),fast=mockSession(); let checks=0;
  const warp=guardedWarp(null,original,fast,()=>{checks++;return true;});
  const a={},b={};
  for(const photo of [a,a,b,b,b]) (await warp.run({f_s:photo})).feat.dispose();
  assert.equal(warp.backend,'tiled-fp32'); assert.equal(checks,2);
  assert.equal(original.runs,2); assert.equal(original.disposals,2);
  assert.equal(fast.runs,5); assert.equal(fast.disposals,5);
});

test('a mismatch returns the reference for that frame and disables the candidate',async()=>{
  const original=mockSession(),fast=mockSession();
  const warp=guardedWarp(null,original,fast,()=>false);
  const first=await warp.run({f_s:{}});
  assert.equal(warp.backend,'ort'); assert.equal(fast.disposals,1); assert.equal(original.disposals,0);
  first.feat.dispose(); (await warp.run({f_s:{}})).feat.dispose();
  assert.equal(original.runs,2); assert.equal(fast.runs,1); assert.equal(fast.closes,1);
});
