// Text -> mono PCM in a dedicated CPU/WASM worker. GPU inference remains on the main engine.

export class LocalVoice {
  constructor({lowMemory=false}={}) {
    this.lowMemory=lowMemory;
    this.pending = new Map();
    this.id = 0;
    this.#open();
  }
  #open() {
    const url=new URL('./piper-worker.js',import.meta.url);
    if(this.lowMemory)url.searchParams.set('memory','low');
    const worker = this.worker = new Worker(url,{type:'module'});
    worker.onmessage = ({data:{id,result,error,retrySingleThread,cacheStats}}) => {
      const task = this.pending.get(id);
      if (!task) return;
      this.pending.delete(id);
      if (error) task.reject(Object.assign(Error(error),{retrySingleThread,cacheStats})); else task.resolve(result);
    };
    worker.onerror = e => { if(this.worker===worker)this.close(Error(e.message || 'Could not load the local voice worker.')); };
  }
  #call(op,text,maxThreads,modelURL) {
    if (!this.worker) return Promise.reject(Error('Local voice worker is closed.'));
    const id = ++this.id;
    return new Promise((resolve,reject) => {
      this.pending.set(id,{resolve,reject});
      this.worker.postMessage({id,op,text,maxThreads,modelURL});
    });
  }
  async init({maxThreads=4,modelURL}={}) {
    if (!Number.isInteger(maxThreads) || maxThreads<1 || maxThreads>4) throw RangeError('maxThreads must be 1–4');
    let result;
    try { result=await this.#call('init',undefined,maxThreads,modelURL); }
    catch(e){
      if (!e.retrySingleThread || maxThreads===1) throw e;
      console.warn('Threaded Piper unavailable; retrying in a fresh single-thread worker.',e);
      this.close();this.#open();result=await this.#call('init',undefined,1,modelURL);
      // Count downloads on the original worker too, not just its replacement's hits.
      if(result.cache && e.cacheStats) for(const key of Object.keys(result.cache)) result.cache[key]+=e.cacheStats[key];
    }
    this.sampleRate=result.sampleRate;this.threads=result.threads;this.cacheStats=result.cache;
  }
  prefetch(modelURL) { return this.#call('prefetch',undefined,1,modelURL); }
  synthesize(text) { return this.#call('speak',text); }
  close(error = Error('Voice closed.')) {
    this.worker?.terminate(); this.worker = null;
    for (const p of this.pending.values()) p.reject(error);
    this.pending.clear();
  }
}

// Keep the model in Cache Storage rather than leaving a second ORT heap resident
// during rendering. Each utterance pays worker/session startup in exchange for RAM.
export class LowMemoryVoice {
  async init({modelURL}={}) {
    this.modelURL=modelURL;this.threads=1;
    const v=new LocalVoice({lowMemory:true});
    try {const r=await v.prefetch(modelURL);this.sampleRate=r.sampleRate;this.cacheStats=r.cache;}
    finally {v.close();}
  }
  async synthesize(text) {
    const v=new LocalVoice({lowMemory:true});this.active=v;
    try {await v.init({maxThreads:1,modelURL:this.modelURL});return await v.synthesize(text);}
    finally {v.close();this.active=null;}
  }
  close(){this.active?.close();}
}

// Lossless PCM input to the exact same decode, motion, warp, decoder and mux path as audio-file input.
export function wave(pcm,rate) {
  const bytes = new ArrayBuffer(44+pcm.byteLength), v = new DataView(bytes);
  const tag = (i,s) => new Uint8Array(bytes,i,4).set(new TextEncoder().encode(s));
  tag(0,'RIFF'); v.setUint32(4,bytes.byteLength-8,true); tag(8,'WAVE'); tag(12,'fmt ');
  v.setUint32(16,16,true); v.setUint16(20,3,true); v.setUint16(22,1,true); v.setUint32(24,rate,true);
  v.setUint32(28,rate*4,true); v.setUint16(32,4,true); v.setUint16(34,32,true); tag(36,'data'); v.setUint32(40,pcm.byteLength,true);
  new Float32Array(bytes,44).set(pcm); return new Blob([bytes],{type:'audio/wav'});
}

export async function renderText(engine,voice,text) {
  const start = performance.now();
  const pcm = await voice.synthesize(text);
  let energy = 0;
  for (const sample of pcm) energy += sample*sample;
  const rms = Math.sqrt(energy/pcm.length);
  if (!(rms > 0 && Number.isFinite(rms))) throw Error('Voice returned empty, silent or invalid audio.');
  const synthesized = performance.now();
  const clip = await engine.speak(wave(pcm,voice.sampleRate),{renderer:'neural'});
  return {clip, stats:{...engine.timings.speak, tts_ms:synthesized-start, tts_threads:voice.threads, ready_ms:performance.now()-start,
    audio_s:pcm.length/voice.sampleRate, pcm_rms:rms}};
}
