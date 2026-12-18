import assert from 'node:assert/strict';
import test from 'node:test';
import {renderText} from '../web/text-playback.js';

const pcm = Float32Array.of(-0.25, 0.0312345, 0.5);
const voice = {sampleRate:22050, synthesize:async () => pcm};

test('typed speech forwards unquantized voice PCM to the full neural renderer', async () => {
  const clip = new Blob(['video']);
  const engine = {timings:{speak:{frames:3}}, async speak(audio,options) {
    assert.deepEqual(options,{renderer:'neural'});
    const bytes = await audio.arrayBuffer(), header = new DataView(bytes);
    assert.equal(header.getUint16(20,true),3); // IEEE float
    assert.equal(header.getUint32(24,true),voice.sampleRate);
    assert.deepEqual(new Float32Array(bytes,44),pcm);
    return clip;
  }};
  const result = await renderText(engine,voice,'hello');
  assert.equal(result.clip,clip);
  assert.equal(result.stats.frames,3);
});

test('neural failure is surfaced, never retried using an atlas', async () => {
  const attempts = [];
  await assert.rejects(renderText({async speak(_,options) {
    attempts.push(options.renderer); throw Error('device lost');
  }}, voice,'hello'),/device lost/);
  assert.deepEqual(attempts,['neural']);
});
