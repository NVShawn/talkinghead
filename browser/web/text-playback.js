// Text -> mono PCM in a dedicated CPU/WASM worker. GPU inference remains on the main engine.
const CALIBRATION = 'Peter packed five bright blue boxes. We choose fresh green apples, juicy peaches, and warm bread. Can you see the moon? Oh, what a lovely view! She smiled, waved goodbye, and quietly shut the door.';

export class LocalVoice {
  constructor() {
    this.worker = new Worker(new URL('./piper-worker.js',import.meta.url),{type:'module'});
    this.pending = new Map();
    this.id = 0;
    this.worker.onmessage = ({data:{id,result,error}}) => {
      const task = this.pending.get(id);
      if (!task) return;
      this.pending.delete(id);
      if (error) task.reject(Error(error)); else task.resolve(result);
    };
    this.worker.onerror = e => this.close(Error(e.message || 'Could not load the local voice worker.'));
  }
  #call(op,text) {
    if (!this.worker) return Promise.reject(Error('Local voice worker is closed.'));
    const id = ++this.id;
    return new Promise((resolve,reject) => {
      this.pending.set(id,{resolve,reject});
      this.worker.postMessage({id,op,text});
    });
  }
  async init() {
    const {sampleRate} = await this.#call('init');
    this.sampleRate = sampleRate;
    // Also exercises the phonemizer and inference runtime before the interactive path.
    this.calibration = await motionSamples(await this.synthesize(CALIBRATION),sampleRate);
  }
  synthesize(text) { return this.#call('speak',text); }
  close(error = Error('Voice closed.')) {
    this.worker?.terminate(); this.worker = null;
    for (const p of this.pending.values()) p.reject(error);
    this.pending.clear();
  }
}

function monoBuffer(pcm,rate) {
  const buf = new AudioBuffer({length:pcm.length,numberOfChannels:1,sampleRate:rate});
  buf.copyToChannel(pcm,0);
  return buf;
}
async function motionSamples(pcm,rate) {
  if (rate === 16000) return pcm;
  const off = new OfflineAudioContext(1, Math.ceil(pcm.length*16000/rate),16000);
  const src = off.createBufferSource(); src.buffer = monoBuffer(pcm,rate); src.connect(off.destination); src.start();
  return (await off.startRendering()).getChannelData(0);
}

// Resolves after playback. Call from a user gesture. Whole-utterance synthesis and planning,
// no media encoding. The audio output clock is authoritative, not a chain of 40 ms timers.
export async function playText(engine,voice,text,canvas,ctx) {
  const submit = performance.now();
  await ctx.resume();
  const pcm = await voice.synthesize(text), synthesized = performance.now();
  let energy = 0;
  for (const sample of pcm) energy += sample*sample;
  const rms = Math.sqrt(energy/pcm.length);
  if (!(rms > 0 && Number.isFinite(rms))) throw Error('Voice returned empty, silent or invalid audio.');
  const buf = monoBuffer(pcm,voice.sampleRate);
  const target = canvas.getContext('bitmaprenderer');
  if (!target) throw Error('An ImageBitmap rendering context is required.');
  const track = await engine.planPlayback(await motionSamples(pcm,voice.sampleRate),target);
  const planned = performance.now();
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
  const outputTime = () => ctx.getOutputTimestamp?.().contextTime ?? ctx.currentTime;
  const gaps = [];
  let raf, tailTimer, last = 0, drawn = 1, firstAV, prev, start;
  try {
    track.draw(0);
    await ort.env.webgpu.device.queue.onSubmittedWorkDone();
    const frameReady = performance.now();
    await new Promise((resolve,reject) => {
      // onended is the graph end, which may precede the device output clock by a frame.
      // Give the visible canvas time to present the tail; don't hang if rAF gets suspended.
      src.onended = () => {
        const tailMs = Math.max(0,(start+buf.duration-outputTime())*1000);
        tailTimer = setTimeout(resolve,Math.min(1000,tailMs+80));
      };
      start = ctx.currentTime + 0.020;
      src.start(start);
      function tick() {
        try {
          const elapsed = outputTime()-start;
          if (elapsed >= 0) {
            const now = performance.now();
            if (firstAV == null) { firstAV = now; prev = now; }
            const i = Math.min(track.frames-1, Math.floor(elapsed*track.fps));
            if (i > last) {
              track.draw(i); drawn++; gaps.push(now-prev); prev = now; last = i;
            }
          }
          if (elapsed >= buf.duration) resolve(); else raf = requestAnimationFrame(tick);
        } catch (e) { reject(e); }
      }
      raf = requestAnimationFrame(tick);
    });
    return {tts_ms:synthesized-submit, plan_ms:planned-synthesized, audio_s:buf.duration, pcm_rms:rms,
      first_frame_ready_ms:frameReady-submit, first_av_ms:firstAV == null ? null : firstAV-submit,
      frames:track.frames, drawn, skipped:track.frames-drawn,
      max_draw_gap_ms:gaps.reduce((a,b)=>Math.max(a,b),0), playback_fps:drawn/buf.duration};
  } finally {
    clearTimeout(tailTimer); cancelAnimationFrame(raf); src.onended = null;
    try { src.stop(); } catch { /* not started */ }
    src.disconnect();
  }
}
