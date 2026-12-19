import assert from 'node:assert/strict';
import test from 'node:test';
import {LiveRate,nextLiveFrame} from '../web/live-rate.js';
const track={slots:250,poseHz:25,audio:{duration:10}};

test('fast GPU targets 24, not 5 or 25, using distinct native poses',()=>{
  const rate=new LiveRate();rate.observe(12);
  let last={at:0,pose:0},count=1;
  for(let frame;(frame=nextLiveFrame('auto',rate,last,-Infinity,track));last=frame){
    assert.ok(frame.at-last.at>=1/24-1e-12);assert.ok(frame.pose>last.pose);
    assert.ok(Math.abs(frame.pose/25-frame.at)<=.021);count++;
  }
  assert.equal(count,240);assert.equal(rate.fps,24);
});
test('slower GPUs choose intermediate rates and recover when load clears',()=>{
  const rate=new LiveRate();rate.observe(80);assert.ok(rate.fps>11 && rate.fps<12);
  for(let i=0;i<10;i++)rate.observe(250);assert.ok(rate.fps<4);
  rate.observe(14);assert.ok(rate.fps<4);
  for(let i=0;i<10;i++)rate.observe(14);assert.equal(rate.fps,24);
});
test('overruns advance along the audio timeline without a burst of obsolete frames',()=>{
  const r=new LiveRate();r.observe(100);
  const next=nextLiveFrame('auto',r,{at:.1,pose:3},2,track);
  assert.ok(next.at>=2.1 && next.pose>=52);
  assert.equal(nextLiveFrame('auto',r,next,10,track),null);
});
test('fixed 5 preserves sparse slot numbering independent of timings',()=>{
  const tr={slots:4,poseHz:5,audio:{duration:.7}},r=new LiveRate();r.observe(10);
  assert.deepEqual(nextLiveFrame('fixed5',r,{at:0,pose:0},-Infinity,tr),{at:.2,pose:1});
  assert.deepEqual(nextLiveFrame('fixed5',r,{at:0,pose:0},.49,tr),{at:.6,pose:3});
});
