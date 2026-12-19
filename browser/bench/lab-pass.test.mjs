import assert from 'node:assert/strict';
import test from 'node:test';
import {differences,preset} from '../web/lab-pass.js';

test('lab jobs can only name shipped fixed-shape presets',()=>{
  assert.deepEqual(preset('decoder-split:up0'),{stage:'decoder',variant:'split',tap:'up0'});
  assert.equal(preset('warp-p2q4').variant,'p2q4');assert.equal(preset('decoder').tap,'rgb');
  for(const s of ['../decoder.js','decoder:foo','https://example.com','warp-p8q8'])assert.throws(()=>preset(s));
});
test('reports bit differences even for signed zero or one ULP, and flags shared NaNs',()=>{
  const a=Uint32Array.of(0,0x3f800000,0x7fc00000),b=Uint32Array.of(0x80000000,0x3f800001,0x7fc00000);
  const diff=differences(a,b);assert.equal(diff.changed,2);assert.equal(diff.first,0);assert.equal(diff.nonfinite,1);
  assert.equal(diff.max_ulp,1);assert.equal(diff.signed_zero,1);assert.equal(diff.max_abs,2**-23);
});
