import test from 'node:test';import assert from 'node:assert/strict';
import {tabletClips} from '../web/tablet-clips.js';
const rate=22050,hop=882;
test('tablet clips cover the original PCM exactly, with bounded model inputs and no tiny tail',()=>{
  for(const n of [1,hop*50,hop*50+1,hop*100,hop*303+17]){
    const pcm=Float32Array.from({length:n},(_,i)=>Math.sin(i/13));let pos=0;
    for(const clip of tabletClips(pcm,rate)){
      assert.equal(clip.buffer,pcm.buffer);assert.equal(clip.byteOffset,pos*4);
      assert.ok(clip.length<=rate*2);assert.ok(n<=2*rate||clip.length>=15*hop);pos+=clip.length;
      if(pos<n)assert.equal(pos%hop,0);
    }assert.equal(pos,n);
  }
});
test('prefers a quiet cut over a loud midpoint',()=>{
  const pcm=new Float32Array(rate*4).fill(.3);pcm.fill(0,37*hop-hop/2,37*hop+hop/2);
  assert.equal(tabletClips(pcm,rate)[0].length,37*hop);
});
