import assert from 'node:assert/strict';
import test from 'node:test';
import {planPoses} from '../web/pose-atlas.js';

const sequence = (...values) => Float32Array.from(values.flatMap(v => [v, ...Array(62).fill(0)]));

test('singleton and static clips need exactly one layer', () => {
  for (const kp of [sequence(1), sequence(2,2,2,2)]) {
    const {anchors,layers,weights} = planPoses(kp);
    assert.deepEqual(anchors,[0]);
    for (let f=0; f<kp.length/63; f++) {
      assert.equal(layers[3*f],0);
      assert.deepEqual([...weights.subarray(3*f,3*f+3)],[1,0,0]);
    }
  }
});

test('farthest-first retains short outliers; selected poses reproduce their own layer', () => {
  const kp = sequence(0,0,1,2,9,3,2,1);
  const {anchors,layers,weights,bank} = planPoses(kp,{limit:3});
  assert.deepEqual(anchors,[0,4,5]);
  anchors.forEach((f,z) => { assert.equal(layers[3*f],z); assert.equal(weights[3*f],1); });
  const reuse = planPoses(kp,{bank});
  assert.deepEqual(reuse.layers,layers);
  assert.deepEqual(reuse.weights,weights);
  for (let i=0; i<kp.length/63; i++) {
    assert.ok(Math.abs(weights.subarray(3*i,3*i+3).reduce((a,b)=>a+b)-1)<1e-6);
  }
});

test('new clip can interpolate against a smaller cached bank', () => {
  const {weights} = planPoses(sequence(1,3),{bank:sequence(0,2)});
  assert.deepEqual([...weights.subarray(0,3)],[.5,.5,0]);
  assert.ok(weights[3] > .9 && weights[3] < 1);
  assert.equal(weights[5],0);
});
