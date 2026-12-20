// English-only Piper inference. Nothing in the input text is used in a URL or sent to a server.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import {phonemize} from 'https://cdn.jsdelivr.net/npm/phonemizer@1.2.1/dist/phonemizer.js';

import {ModelCache} from './model-cache.js';
const cache = new ModelCache('talkinghead-piper-v1');

const BASE = 'https://huggingface.co/rhasspy/piper-voices/resolve/fec14c5593f04daee96577858146fbe02efa85b3/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx';
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
let config, session;

async function synthesize(text) {
  if (typeof text !== 'string' || !text.trim() || text.length > 300) throw Error('Enter 1–300 characters of English text.');
  const phones = await phonemize(text, config.espeak.voice);
  const map = config.phoneme_id_map;
  const ids = [...map['^'], ...map['_']];
  for (const ch of phones.join('. ').normalize('NFD')) {
    if (map[ch]) ids.push(...map[ch], ...map['_']);
  }
  if (ids.length === 2) throw Error('No pronounceable text.');
  ids.push(...map['$']);
  const {noise_scale, length_scale, noise_w} = config.inference;
  const {output} = await session.run({
    input: new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]),
    input_lengths: new ort.Tensor('int64',BigInt64Array.of(BigInt(ids.length)),[1]),
    scales: new ort.Tensor('float32',Float32Array.of(noise_scale,length_scale,noise_w),[3]),
  });
  try { return output.data.slice(); } finally { output.dispose(); }
}

self.onmessage = async ({data:{id, op, text, maxThreads, modelURL}}) => {
  let retrySingleThread = false,stage='voice assets';
  try {
    if (op === 'init' || op === 'prefetch') {
      const threads = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
        ? Math.max(1,Math.min(4, maxThreads ?? 4, navigator.hardwareConcurrency || 1)) : 1;
      ort.env.wasm.numThreads = threads;
      let base=BASE;
      if(modelURL!==undefined){
        const u=new URL(modelURL);
        if(u.origin!==self.location.origin || !['https:','http:'].includes(u.protocol) || u.search || u.hash || u.username || u.password || !u.pathname.endsWith('.onnx')) throw Error('Expected a same-origin Piper ONNX asset');
        base=u.href;
      }
      const [meta, bytes] = await Promise.all([cache.bytes(base+'.json'),cache.bytes(base)]);
      config = JSON.parse(new TextDecoder().decode(meta));
      if(config.num_speakers!==1 || config.phoneme_type!=='espeak' || !config.espeak?.voice?.startsWith('en') || !(config.audio?.sample_rate>0)) throw Error('Expected a single-speaker English eSpeak Piper voice');
      if(op==='prefetch'){
        self.postMessage({id,result:{sampleRate:config.audio.sample_rate,threads,cache:cache.stats}});return;
      }
      retrySingleThread = threads > 1; // e.g. CSP forbids nested WASM workers
      stage='Piper WASM session startup';
      session = await ort.InferenceSession.create(bytes, {executionProviders:['wasm']});
      self.postMessage({id, result:{sampleRate:config.audio.sample_rate,threads:ort.env.wasm.numThreads,cache:cache.stats}});
    } else {
      stage='Piper synthesis';
      const pcm = await synthesize(text);
      self.postMessage({id,result:pcm},[pcm.buffer]);
    }
  } catch (e) { self.postMessage({id,error:`${stage}: ${e.message || e}`,retrySingleThread,cacheStats:cache.stats}); }
};
