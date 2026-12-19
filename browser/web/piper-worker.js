// English-only Piper inference. Nothing in the input text is used in a URL or sent to a server.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import {phonemize} from 'https://cdn.jsdelivr.net/npm/phonemizer@1.2.1/dist/phonemizer.js';

const BASE = 'https://huggingface.co/rhasspy/piper-voices/resolve/fec14c5593f04daee96577858146fbe02efa85b3/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx';
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
let config, session;

async function asset(url) {
  let cache;
  try { cache = await caches.open('talkinghead-piper-v1'); } catch { /* storage optional */ }
  const hit = cache && await cache.match(url);
  if (hit) return hit;
  const response = await fetch(url);
  if (!response.ok) throw Error(`Voice download failed: HTTP ${response.status}`);
  try { await cache?.put(url,response.clone()); } catch { /* still usable without persistent storage */ }
  return response;
}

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

self.onmessage = async ({data:{id, op, text, maxThreads}}) => {
  let retrySingleThread = false;
  try {
    if (op === 'init') {
      const threads = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
        ? Math.max(1,Math.min(4, maxThreads ?? 4, navigator.hardwareConcurrency || 1)) : 1;
      ort.env.wasm.numThreads = threads;
      const [meta, model] = await Promise.all([asset(BASE+'.json'), asset(BASE)]);
      config = await meta.json();
      const bytes = await model.arrayBuffer();
      retrySingleThread = threads > 1; // e.g. CSP forbids nested WASM workers
      session = await ort.InferenceSession.create(bytes, {executionProviders:['wasm']});
      self.postMessage({id, result:{sampleRate:config.audio.sample_rate,threads:ort.env.wasm.numThreads}});
    } else {
      const pcm = await synthesize(text);
      self.postMessage({id,result:pcm},[pcm.buffer]);
    }
  } catch (e) { self.postMessage({id,error:String(e.message || e),retrySingleThread}); }
};
