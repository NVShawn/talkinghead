// ampixa talkinghead, in the browser: photo + speech -> lip-synced mp4, all on the visitor's machine.
//
// Pipeline (mirrors ampixa_talkinghead/avatar.py):
//   Python (Pyodide, the package's own ops/): face crop, eye state, audio features, motion, per-frame keypoints
//   onnxruntime-web (WebGPU): every network; MediaPipe tasks-vision: face landmarks (same .task model as the package)
//   JS: per frame warp -> decoder -> paste-back (the package's PutBack maps) -> WebCodecs H.264 -> mp4 with the audio
//
// Requires the global `ort` (onnxruntime-web, loaded by the page) and a browser with WebGPU + WebCodecs + JSPI.

import {FaceLandmarker, FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";
import {loadPyodide} from "https://cdn.jsdelivr.net/pyodide/v0.29.0/full/pyodide.mjs";
import {ArrayBufferTarget, Muxer} from "https://cdn.jsdelivr.net/npm/mp4-muxer@5.2.2/+esm";

import {planPoses} from "./pose-atlas.js";
import {createCompositor} from "./gpu-compositor.js";
import {profileKey,readChoices,saveChoices,unsupported,measureStage,STAGES,TILED} from './gpu-benchmark.js';
import {loadFastDecoder} from "./decoder-kernels.js";
import {loadTiledWarp, sameFeatures, guardedFullPrecision} from "./tiled-warp.js";
import {loadMixedDecoder, guardedDecoder} from "./mixed-decoder.js";

import {AVATAR_CACHE, ModelCache, graphBytes} from "./model-cache.js";

const FPS = 25, SR = 16000;
// Models: the public Hugging Face repo, pinned to the published commit so a later upload can never change this page.
export const HF_MODELS = "https://huggingface.co/ampixa/talkinghead/resolve/4e02c982dae1924c907ea22ecd2d7fe7f1b79e3a/";
// warp needs NCHW (ORT WebGPU has no NHWC 3D pooling); appearance is ~3x faster in NCHW; the rest are faster in NHWC
const NCHW = new Set(["warp", "appearance"]);
// Keep network intermediates and the compositor's planar RGB input on ORT's device.
const GPU_OUT = {appearance: ["f_s"], warp: ["feat"], decoder: ["img"]};

export function checkBrowser() {
  const missing = [];
  if (!("gpu" in navigator)) missing.push("WebGPU");
  if (typeof VideoEncoder === "undefined") missing.push("WebCodecs");
  if (typeof WebAssembly.Suspending === "undefined") missing.push("JSPI (WebAssembly stack switching)");
  return missing;
}

export class Engine {
  // base: where engine.js's py/ files live; models: where web/*.onnx and common/* live (default: the HF repo)
  constructor({base = new URL(".", import.meta.url).href, models = HF_MODELS, optimizeWarp, optimizeDecoder, lowMemory=false, decoderPrecision = 'fp32', onStatus = () => {}, onDownload = () => {}} = {}) {
    this.base = base;
    this.models = models;
    this.modelCache = new ModelCache(AVATAR_CACHE);
    this.lowMemory = lowMemory;
    this.optimizeWarp = optimizeWarp;
    this.optimizeDecoder = optimizeDecoder;
    if (!['fp32','mixed-fp16'].includes(decoderPrecision)) throw Error(`Unknown decoder precision: ${decoderPrecision}`);
    this.decoderPrecision = decoderPrecision;
    this.status = onStatus;
    this.download = onDownload;  // (bytesDone, bytesTotal) while the model files download
    this.sessions = new Map();
    this.timings = {};
  }

  url(path) { return new URL(path, this.base).href; }

  async #fetch(path) {
    const r = await fetch(this.url(path));
    if (!r.ok) throw new Error(`could not download ${path}: HTTP ${r.status}`);
    return r;
  }

  async #fetchBytes(path) { return (await this.#fetch(path)).arrayBuffer(); }

  // a model file from `models`, through Cache Storage; reports bytes to onDownload
  async #model(rel) {
    const url = new URL(rel, this.models).href;
    if(this.lowMemory) return this.modelCache.bytes(url); // avoid a chunk list + Blob copy at peak load
    return this.modelCache.bytes(url, {onHit:()=>this.#got(rel,0,0,true), read:async r=>{
      const total = +r.headers.get("content-length") || 0, parts = [];
      const reader = r.body.getReader();
      let done = 0;
      for (;;) {
        const {done:end,value} = await reader.read();
        if (end) break;
        parts.push(value);done += value.length;
        this.#got(rel,done,total,false);
      }
      return new Blob(parts).arrayBuffer();
    }});
  }

  #got(rel, done, total, cached) {
    this.progress ??= {};
    this.progress[rel] = {done, total, cached};
    const all = Object.values(this.progress);
    this.download(all.reduce((a, p) => a + p.done, 0), all.reduce((a, p) => a + p.total, 0), all.every((p) => p.cached));
  }
  async #fetchText(path) { return (await this.#fetch(path)).text(); }
  async #fetchJSON(path) { return (await this.#fetch(path)).json(); }

  async init() {
    const missing = checkBrowser();
    if (missing.length) throw new Error(`this browser lacks ${missing.join(", ")}; use a recent Chrome or Edge`);
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("WebGPU is present but no GPU adapter is available");
    // Qualify other GPU families before changing their default memory/performance tradeoff.
    this.gpuInfo={vendor:adapter.info?.vendor || 'unknown',architecture:adapter.info?.architecture || 'unknown'};
    const appleMetal = adapter.info?.vendor === 'apple' && adapter.info?.architecture?.startsWith('metal');

    const t0 = performance.now();
    const names = ["motion_extractor", "appearance", "hubert_body", "hubert_out", "lmdm", "stitch", "warp", "decoder"];
    if(this.lowMemory){
      // Start the first ORT backend before Pyodide, MediaPipe or the voice runtime.
      // Populate Cache Storage serially for reuse by later phases, without
      // retaining all eight ONNX ArrayBuffers or constructing all eight sessions.
      ort.env.wasm.numThreads=1;
      this.status('starting single-thread avatar runtime');await this.#session('appearance');
      for(const name of names.filter(n=>n!=='appearance')){
        if(this.modelCache.stats.notSaved)break; // don't fetch and discard a whole batch if storage is full
        this.status(`caching ${name}`);await this.#model(`web/${name}.onnx`);
      }
      this.status('loading Python runtime');this.py=await this.#initPython();
    }else{
      this.status('loading Python runtime');
      [this.py,this.landmarker]=await Promise.all([this.#initPython(),this.#initLandmarker()]);
    }
    globalThis.thNet = (name, feeds) => this.#run(name, feeds);
    globalThis.thAppearance = (img256) => this.#appearance(img256);
    globalThis.thMesh = (rgb, w, h) => this.#mesh(rgb, w, h);
    this.status("loading models");
    if(this.lowMemory){
      this.optimizeWarp=this.optimizeDecoder=false;this.decoderPrecision='fp32';
      this.timings.init_s=(performance.now()-t0)/1000;return;
    }
    const bytes = await Promise.all(names.map((n) => this.#model(`web/${n}.onnx`)));
    for (let i = 0; i < names.length; i++) {
      this.status(`preparing model ${i + 1} / ${names.length}`);
      await this.#session(names[i], bytes[i]);
    }
    const device=ort.env.webgpu.device;
    // Only persist choices for the known immutable model URL, never mutable custom weights.
    const info=device.adapterInfo?.vendor ? device.adapterInfo : adapter.info;
    this.gpuProfileKey=this.models===HF_MODELS ? profileKey(info,device,this.models,navigator.userAgent) : null;
    device.lost.then(event=>{this.gpuLost=event.message || event.reason || 'unknown reason';});
    this.savedGPUChoices=readChoices(this.gpuProfileKey);
    this.optimizeWarp ??= this.savedGPUChoices ? this.savedGPUChoices.warp===TILED : appleMetal;
    this.optimizeDecoder ??= this.savedGPUChoices ? this.savedGPUChoices.decoder===TILED : appleMetal;
    for(const stage of STAGES){
      if(!(stage==='warp'?this.optimizeWarp:this.optimizeDecoder && this.decoderPrecision==='fp32'))continue;
      this.status('preparing full-precision '+stage+' kernels');
      try {
        const raw=await this.#buildCandidate(stage,new Uint8Array(bytes[names.indexOf(stage)]));
        this.#installCandidate(stage,raw);
      }catch(e){this.forgetGPUChoices();console.warn('Using original ONNX '+stage,e);}
    }
    if (this.decoderPrecision === 'mixed-fp16') {
      this.status('preparing experimental mixed-precision decoder');
      try {
        const fast = await loadMixedDecoder(ort,new Uint8Array(bytes[names.indexOf('decoder')]),this.base,this.modelCache);
        this.mixedDecoder = guardedDecoder(ort.env.webgpu.device,this.sessions.get('decoder'),fast);
      } catch (e) { console.warn('Mixed decoder unavailable; using FP32.',e); }
    }
    this.timings.init_s = (performance.now() - t0) / 1000;
  }

  forgetGPUChoices(){this.savedGPUChoices=null;saveChoices(this.gpuProfileKey,null);}

  async #buildCandidate(stage,bytes){
    const reason=unsupported(stage,ort.env.webgpu.device);if(reason)throw Error(reason);
    const model=bytes ?? new Uint8Array(await this.#model('web/'+stage+'.onnx'));
    return (stage==='warp'?loadTiledWarp:loadFastDecoder)(ort,model,this.base,this.modelCache);
  }

  #installCandidate(stage,raw){
    const wrapper=guardedFullPrecision(ort.env.webgpu.device,this.sessions.get(stage),raw,stage,
      stage==='warp'?'feat':'img',sameFeatures,()=>this.forgetGPUChoices());
    if(stage==='warp')this.tiledWarp=wrapper;else this.fastDecoder=wrapper;
  }

  async benchmarkGPU({signal,onProgress=()=>{},onStage=()=>{}}={}){
    if(this.lowMemory)throw Error('GPU comparisons require standard memory mode');
    if(!this.avatar || this.decoderPrecision!=='fp32')throw Error('Register a portrait in exact mode first');
    if(this.gpuTestRunning)throw Error('Benchmark already running');
    this.gpuTestRunning=true;
    const device=ort.env.webgpu.device,photo=this.fS,features=[],keys=[],pending={},report={};
    const sync=async()=>{
      await device.queue.onSubmittedWorkDone();
      if(this.gpuLost)throw Error('GPU device lost; reload before retrying: '+this.gpuLost);
    };
    try {
      const plan=this.avatar.ambient('idle',1,1,25);
      for(const i of [0,8,16,12]){
        const key=kp=>new ort.Tensor('float32',kp.subarray(i*63,(i+1)*63),[1,21,3]);
        keys.push({f_s:photo,kp_s:key(plan.kp_s),kp_d:key(plan.kp_d)});
      }
      for(const stage of STAGES){
        signal?.throwIfAborted();
        const existing=stage==='warp'?this.tiledWarp:this.fastDecoder;
        report[stage]=await measureStage({stage,field:stage==='warp'?'feat':'img',reference:this.sessions.get(stage),
          candidate:existing?.candidate, reason:unsupported(stage,device),prepareCandidate:async()=>pending[stage]=await this.#buildCandidate(stage),
          feeds:i=>stage==='warp'?keys[i]:{feat:features[i%features.length]},sync,
          equals:(a,b)=>sameFeatures(device,a,b),keepReference:stage==='warp'?t=>features.push(t):null,signal,progress:onProgress});
        onStage(report[stage]);
        if(report[stage].selected==='ort' && pending[stage]){await pending[stage].close();delete pending[stage];}
        if(existing?.candidate && report[stage].candidate_ms===null){await existing.close();this.forgetGPUChoices();}
      }
      await sync();signal?.throwIfAborted();if(this.fS!==photo)throw Error('Portrait changed during benchmark');
      const choices={},retired=[];
      for(const stage of STAGES){
        choices[stage]=report[stage].selected;
        if(choices[stage]===TILED){
          if(pending[stage]){this.#installCandidate(stage,pending[stage]);delete pending[stage];}
        }else{retired.push((stage==='warp'?this.tiledWarp:this.fastDecoder)?.close());}
      }
      this.optimizeWarp=choices.warp===TILED;this.optimizeDecoder=choices.decoder===TILED;
      this.kernelEpoch=(this.kernelEpoch??0)+1; // remeasure Auto FPS on the next utterance
      const saved=saveChoices(this.gpuProfileKey,choices);this.savedGPUChoices=saved?choices:null;
      await Promise.all(retired);
      return {gpu:this.gpuInfo,...report,saved};
    } finally {
      try {
        for(const t of features)t.dispose();for(const k of keys){k.kp_s.dispose();k.kp_d.dispose();}
        await Promise.allSettled(Object.values(pending).map(raw=>raw.close()));
      } finally {this.gpuTestRunning=false;}
    }
  }

  async #initPython() {
    const py = await loadPyodide({indexURL: "https://cdn.jsdelivr.net/pyodide/v0.29.0/full/"});
    await py.loadPackage(["numpy", "opencv-python"]);
    const manifest = await this.#fetchJSON("py/pkg/manifest.json");
    const home = "/home/pyodide";
    const files = [...Object.keys(manifest.files).map((f) => [`py/pkg/${f}`, `${home}/${f}`]), ["py/web_avatar.py", `${home}/web_avatar.py`]];
    await Promise.all(files.map(async ([src, dst]) => {
      const bytes = new Uint8Array(await this.#fetchBytes(src));
      py.FS.mkdirTree(dst.slice(0, dst.lastIndexOf("/")));
      py.FS.writeFile(dst, bytes);
    }));
    const wa = py.pyimport("web_avatar");
    const [meta, npz] = await Promise.all([this.#model("common/defaults.json").then((b) => new TextDecoder().decode(b)),
                                           this.#model("common/defaults.npz")]);
    this.kw = wa.load_defaults(meta, new Uint8Array(npz));
    this.wa = wa;
    this.packageRevision = manifest.package_revision;
    return py;
  }

  async #initLandmarker() {
    const fileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm");
    // CPU delegate: closest to the Python package's MediaPipe (also CPU)
    return FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {modelAssetBuffer: new Uint8Array(await this.#model("common/face_landmarker.task")), delegate: "CPU"},
      runningMode: "IMAGE", numFaces: 1, outputFaceBlendshapes: false, outputFacialTransformationMatrixes: false,
    });
  }

  async #session(name, preloaded = null) {
    if (!this.sessions.has(name)) {
      const opts = {executionProviders: [{name: "webgpu", preferredLayout: NCHW.has(name) ? "NCHW" : "NHWC"}]};
      if (GPU_OUT[name]) opts.preferredOutputLocation = Object.fromEntries(GPU_OUT[name].map((k) => [k, "gpu-buffer"]));
      const bytes = preloaded || await this.#model(`web/${name}.onnx`);
      try {
        this.sessions.set(name, await ort.InferenceSession.create(new Uint8Array(bytes), opts));
      } catch (e) {
        throw new Error(`could not load model ${name}: ${e.message || e}`);
      }
    }
    return this.sessions.get(name);
  }

  async #dropSessions(...names){
    if(!this.lowMemory)return;
    for(const name of names){const sess=this.sessions.get(name);this.sessions.delete(name);await sess?.release();}
  }

  // Python -> JS bridge: feeds {name: {data: TypedArray, shape}} -> {name: {data, shape}} (CPU copies)
  async #run(name, feeds) {
    if(this.motionStage && this.motionStage!==`motion inference: ${name}`){
      this.motionStage=`motion inference: ${name}`;this.status(this.motionStage);
      // Diffusion predictions are complete before stitching the first pose.
      if(name==='stitch')await this.#dropSessions('lmdm');
    }
    if(this.registrationStage && name==='motion_extractor') this.#registrationStep('motion extractor inference');
    const sess = await this.#session(name);
    const inputs = {};
    for (const [k, v] of Object.entries(feeds)) {
      const data = v.data, shape = Array.from(v.shape);
      const type = data instanceof BigInt64Array ? "int64" : data instanceof Float32Array ? "float32" : null;
      if (!type) throw new Error(`${name}.${k}: unsupported input array ${data && data.constructor.name}`);
      inputs[k] = new ort.Tensor(type, data, shape);
    }
    const out = await sess.run(inputs);
    const res = {};
    for (const [k, t] of Object.entries(out)) {
      res[k] = {data: t.location === "cpu" ? t.data : await t.getData(true), shape: t.dims};
    }
    if(this.lowMemory && (name==='hubert_body'||name==='hubert_out'))await this.#dropSessions(name);
    return res;
  }

  async #appearance(img256) {
    if(this.registrationStage)this.#registrationStep('appearance inference');
    const sess = await this.#session("appearance");
    if (this.fS) this.fS.dispose();
    const out = await sess.run({img256: new ort.Tensor("float32", new Float32Array(img256), [1, 3, 256, 256])});
    this.fS = out.f_s;  // stays on the GPU; fed to the warp every frame
  }

  #mesh(rgb, w, h) {
    if(this.registrationStage)this.#registrationStep(`face landmark detection (${w}×${h})`);
    const src = rgb, rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0, j = 0; i < w * h; i++, j += 3) {
      rgba[4 * i] = src[j]; rgba[4 * i + 1] = src[j + 1]; rgba[4 * i + 2] = src[j + 2]; rgba[4 * i + 3] = 255;
    }
    const res = this.landmarker.detect(new ImageData(rgba, w, h));
    if (!res.faceLandmarks || !res.faceLandmarks.length) return null;
    const lm = res.faceLandmarks[0], arr = new Float32Array(lm.length * 3);
    lm.forEach((p, i) => { arr[3 * i] = p.x; arr[3 * i + 1] = p.y; arr[3 * i + 2] = p.z; });
    return arr;
  }

  // ---- inputs ----
  async decodePhoto(file) {
    // raw decoded pixels, EXIF orientation applied (cv2.imread does the same), no colour conversion
    const bmp = await createImageBitmap(file, {colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image"});
    const canvas = new OffscreenCanvas(bmp.width, bmp.height), ctx = canvas.getContext("2d");
    ctx.drawImage(bmp, 0, 0);
    const {data} = ctx.getImageData(0, 0, bmp.width, bmp.height);
    const rgb = new Uint8Array(bmp.width * bmp.height * 3);
    for (let i = 0, j = 0; i < data.length; i += 4, j += 3) { rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2]; }
    return {rgb, width: bmp.width, height: bmp.height};
  }

  async decodeAudio(file) {
    // Decoding should not open an audio output device. Keep the same 48 kHz decode
    // rate and 16 kHz OfflineAudioContext resample as the audio-file reference path.
    const ctx = new OfflineAudioContext(1,1,48000);
    let buf;
    try {
      buf = await ctx.decodeAudioData(await file.arrayBuffer());
    } catch (e) {
      throw new Error(`could not decode the audio file: ${e.message || e}`);
    }
    if (!buf.length) throw new Error("the audio file contains no samples");
    // 16 kHz mono for the models (Web Audio downmixes stereo as 0.5 * (L + R), as librosa's mono mean)
    const off = new OfflineAudioContext(1, Math.ceil(buf.duration * SR), SR);
    const src = off.createBufferSource();
    src.buffer = buf;
    src.connect(off.destination);
    src.start();
    const mono16k = (await off.startRendering()).getChannelData(0);
    return {original: buf, mono16k};
  }

  // ---- the pipeline ----
  clearPoseAtlas() {
    this.poseAtlas?.compositor.close();
    this.poseAtlas = null;
  }

  #registrationStep(stage) { this.registrationStage=stage;this.status('Portrait: '+stage); }

  async register(photoFile,{usePreparedExample=false}={}) {
    const t0=performance.now();let img,prepared=false;
    this.registrationError=null;
    try {
      this.#registrationStep('decoding photo');
      const {rgb,width,height}=await this.decodePhoto(photoFile);
      this.#registrationStep('copying photo to Python');
      img=this.wa.array(rgb,'uint8',[height,width,3]);
      this.clearPoseAtlas();
      if(this.avatar){this.avatar.destroy();this.avatar=null;}
      if(this.lowMemory && this.fS){
        this.fS.dispose();this.fS=null;this.photo=null;this.maps=null;
        await this.#dropSessions('appearance');
      }
      if(usePreparedExample && this.models===HF_MODELS){
        this.#registrationStep('checking bundled portrait');
        const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await photoFile.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');
        prepared=sha==='bddf2aa030b8e295d948411a284695a6449f995553ce34f436260ce01dc4aa1f';
      }
      if(prepared){
        this.#registrationStep('restoring bundled portrait geometry');
        const bytes=await graphBytes('example/face06.npz',this.base,this.modelCache);
        this.avatar=this.wa.prepared_example(img,this.kw,new Uint8Array(bytes));
        await this.#appearance(this.avatar.take_prepared_crop());
      }else{
        this.#registrationStep('initializing MediaPipe face landmarker');
        this.landmarker ??= await this.#initLandmarker();
        this.#registrationStep('running portrait registration');
        this.avatar=await this.wa.WebAvatar.callPromising(img,this.kw);
      }
      this.#registrationStep('building compositor maps');
      const image=this.avatar.image();let pixels;
      try{pixels=image.toJs();}finally{image.destroy();}
      const [bytes,w,h]=pixels;this.photo={rgb:bytes,width:w,height:h};this.maps=this.avatar.putback_maps();
      this.timings.register_s=(performance.now()-t0)/1000;
      this.timings.registration=prepared?'bundled-example':'local-detection';
    }catch(e){
      this.registrationError={stage:this.registrationStage,message:pyError(e)};
      throw Error(`Portrait [${this.registrationStage}]: ${this.registrationError.message}`);
    }finally{
      this.registrationStage=null;img?.destroy();
      if(this.lowMemory){this.landmarker?.close();this.landmarker=null;await this.#dropSessions('motion_extractor');}
    }
  }

  async speak(audioFile, {emotion = null, headMotion = 1.0, seed = 1, onFrame = () => {}, renderer = "neural", reusePoses = false, frameStride = 1} = {}) {
    if (frameStride!==1 && !(frameStride===5 && renderer==='neural'))throw Error('Invalid video frame stride');
    if (!["neural", "atlas"].includes(renderer)) throw new Error(`unknown renderer: ${renderer}`);
    if (!this.avatar) throw new Error("register a photo first");
    const t0 = performance.now();
    this.status("reading the audio");
    const {original, mono16k} = await this.decodeAudio(audioFile);
    const plan = await this.#motionPlan(mono16k, {emotion, headMotion, seed, frameStride});
    this.debug = {mono16k, plan};  // for test.html diagnostics
    const t1 = performance.now();
    const {blob, stats} = await this.#render(plan, original, onFrame, renderer, reusePoses, undefined, FPS/frameStride);
    const t2 = performance.now();
    this.timings.speak = {frames: plan.n, audio_motion_s: (t1 - t0) / 1000, render_s: (t2 - t1) / 1000,
                          ms_per_frame: (t2 - t1) / plan.n, clip_s: original.duration, fps: FPS/frameStride, ...stats};
    return blob;
  }

  get renderBackends() {
    return {decoder_backend:(this.decoderPrecision==='fp32' && this.optimizeDecoder && this.fastDecoder?.backend) || 'ort',
      decoder_precision:(this.decoderPrecision==='mixed-fp16' && this.mixedDecoder?.precision) || 'fp32',
      warp_backend:(this.optimizeWarp && this.tiledWarp?.backend) || 'ort'};
  }

  // Four real FP32 frames with registered source features and changing keypoints.
  // The first pays for lazy sessions, shader compilation and kernel qualification.
  // No speech features, diffusion, video encoder or audio clock in this measurement.
  async timeSpeechFrames(){
    if(!this.avatar)throw Error('Register a portrait first');
    this.status('Checking whether portrait rendering reaches 2 FPS…');
    const plan=this.avatar.ambient('idle',1,1,FPS),comp=await this.#buildCompositor(plan),times=[];
    try{
      for(const i of [0,6,12,18]){
        const start=performance.now();
        const bitmap=await this.#withImage(plan,i,img=>comp.neuralBitmap(img));
        try{await ort.env.webgpu.device.queue.onSubmittedWorkDone();}finally{bitmap.close();}
        if(i)times.push(performance.now()-start);
      }
      return times;
    }finally{comp.close();await this.#dropSessions('warp','decoder');}
  }

  prepareLive5(audioFile,options={}) { return this.prepareLive(audioFile,{...options,mode:'fixed5'}); }

  // Auto needs all 25 Hz keypoints available to change cadence without replanning.
  // Fixed 5 retains the sparse planner. Neither mode renders unrequested images.
  async prepareLive(audioFile, {signal,mode='auto'} = {}) {
    if (!['auto','fixed5'].includes(mode)) throw Error('Unknown live cadence');
    if (!this.avatar) throw Error('Register a portrait first.');
    const start = performance.now();
    const {original,mono16k} = await this.decodeAudio(audioFile);
    const decoded = performance.now();
    signal?.throwIfAborted();
    const frameStride=mode==='fixed5'?5:1, poseHz=FPS/frameStride;
    const plan = await this.#motionPlan(mono16k,{frameStride});
    const planned = performance.now();
    signal?.throwIfAborted();
    const comp = await this.#buildCompositor(plan), device = ort.env.webgpu.device;
    const slots = Math.min(Math.ceil(original.duration*poseHz),plan.n);
    const timings = {audio_decode_ms:decoded-start, motion_plan_ms:planned-decoded, compositor_ms:performance.now()-planned};
    return {audio:original, slots, poseHz, timings, close:async()=>{comp.close();await this.#dropSessions('warp','decoder');}, render:async slot=>{
      if (!Number.isInteger(slot) || slot<0 || slot>=slots) throw RangeError('Invalid live pose index');
      const bitmap=await this.#withImage(plan,slot,img=>comp.neuralBitmap(img));
      try { await device.queue.onSubmittedWorkDone(); return bitmap; }
      catch(e) { bitmap.close(); throw e; }
    }};
  }

  async #motionPlan(mono16k, {emotion = null, headMotion = 1, seed = 1, frameStride = 1} = {}) {
    if (!this.avatar) throw Error('Register a portrait first.');
    this.status('planning the motion');this.motionStage='starting async motion planner';
    const wav = this.wa.array(mono16k, 'float32', [mono16k.length]);
    try {
      const kwargs = {wav, head_motion:headMotion, seed, frame_stride:frameStride};
      if (emotion != null) kwargs.emotion = emotion;
      // plan is a Python coroutine. Await its PyProxy normally; never suspend a WASM stack here.
      return await this.avatar.plan.callKwargs(kwargs);
    } catch (e) { throw Error(`${this.motionStage}: ${pyError(e)}`); } finally { this.motionStage=null;wav.destroy();await this.#dropSessions('hubert_body','hubert_out','lmdm','stitch'); }
  }

  async #withImage(plan, i, consume) {
    const key = kp => new ort.Tensor('float32', kp.subarray(i*63,(i+1)*63),[1,21,3]);
    const warp = (this.optimizeWarp && this.tiledWarp) || this.sessions.get('warp') || await this.#session('warp');
    const {feat} = await warp.run({f_s:this.fS, kp_s:key(plan.kp_s), kp_d:key(plan.kp_d)});
    try {
      const candidate = this.decoderPrecision === 'mixed-fp16' ? this.mixedDecoder : this.optimizeDecoder && this.fastDecoder;
      const {img} = candidate ? await candidate.run({feat},this.fS) : await (this.sessions.get('decoder') || await this.#session('decoder')).run({feat});
      try { return await consume(img); } finally { img.dispose(); }
    } finally { feat.dispose(); }
  }

  #poses(plan, bank) {
    return planPoses(plan.kp_d, {limit: Math.min(32, Math.max(4, Math.floor(plan.n/20))), bank});
  }

  async #buildCompositor(plan, poses, readback=false) {
    const {width:W,height:H,rgb} = this.photo;
    const frame = new Uint8ClampedArray(W*H*4);
    for (let i=0,j=0; i<W*H; i++,j+=3) {
      frame[4*i]=rgb[j]; frame[4*i+1]=rgb[j+1]; frame[4*i+2]=rgb[j+2]; frame[4*i+3]=255;
    }
    const device = ort.env.webgpu.device;
    const compositor = await createCompositor(device, frame, W,H,this.maps,poses?.anchors.length,readback);
    try {
      if (poses) {
        for (const [z,i] of poses.anchors.entries()) {
          this.status(`preparing face pose ${z+1} / ${poses.anchors.length}`);
          await this.#withImage(plan,i,img => compositor.store(img,z));
        }
        await device.queue.onSubmittedWorkDone();
      }
      return compositor;
    } catch (e) { compositor.close(); throw e; }
  }

  // Build once from calibration speech, without rendering or encoding a calibration movie.
  async prewarmPortrait(mono16k) {
    const plan = await this.#motionPlan(mono16k), poses = this.#poses(plan);
    const compositor = await this.#buildCompositor(plan, poses);
    this.clearPoseAtlas();
    this.poseAtlas = {compositor, bank:poses.bank};
    return poses.anchors.length;
  }

  // A playback track holds only indices/weights; invalid after changing the portrait or atlas.
  async planPlayback(mono16k, target) {
    const atlas = this.poseAtlas;
    if (!atlas) throw Error('Prewarm a portrait before playback.');
    const plan = await this.#motionPlan(mono16k), poses = this.#poses(plan,atlas.bank);
    return {frames:plan.n, fps:FPS, draw: i => {
      if (this.poseAtlas !== atlas) throw Error('Playback atlas changed.');
      atlas.compositor.presentAtlas(poses,i,target);
    }};
  }

  // Build a silent, native-rate loop, not a sampled live speech track. The page
  // keeps the encoded result per portrait so normal video playback does no inference.
  async ambient(mode, {duration=4, seed=1, fps=FPS, signal}={}) {
    if (!this.avatar) throw Error('Register a portrait first.');
    if (!['blink','idle'].includes(mode) || !Number.isFinite(duration) || duration<1 || duration>12) throw Error('Expected blink or idle, lasting 1–12 seconds');
    signal?.throwIfAborted();
    if (![25,50].includes(fps)) throw Error('Ambient playback rate must be 25 or 50 FPS');
    const start=performance.now(), plan=this.avatar.ambient(mode,duration,seed,fps);
    const {blob,stats}=await this.#render(plan,null,()=>{},'neural',false,signal,fps);
    return {blob,stats:{mode,frames:plan.n,playback_fps:fps,clip_s:plan.n/fps,build_ms:performance.now()-start,...stats}};
  }

  async #render(plan, audio, onFrame, renderer, reusePoses, signal, fps=FPS) {
    const {width: W, height: H} = this.photo;
    const cached = renderer === "atlas" && reusePoses && this.poseAtlas;
    const {muxer, video, audioEnc, done, check} = await this.#encoders(W, H, audio, fps);
    let poses, compositor, neutral, reusedNeutral = 0, worst = 0, missed = 0, setupMs = 0;
    try {
      const start = performance.now();
      if (renderer === "atlas") poses = this.#poses(plan, cached?.bank);
      const device = ort.env.webgpu.device;
      const readback=this.lowMemory && renderer==='neural' && fps===5;
      compositor = cached ? cached.compositor : await this.#buildCompositor(plan,poses,readback);
      setupMs = performance.now() - start;
      for (let i = 0; i < plan.n; i++) {
        const start = performance.now();
        signal?.throwIfAborted();
        this.status(`rendering frame ${i + 1} / ${plan.n}`);
        const init = {timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps)};
        let vf;
        if (neutral && plan.neutral[i]) { vf=new VideoFrame(neutral,init); reusedNeutral++; }
        else {
          vf=poses ? compositor.atlasFrame(poses,i,init) : await this.#withImage(plan,i,img=>readback?compositor.readbackFrame(img,init):compositor.neuralFrame(img,init));
          if (plan.neutral?.[i]) neutral=vf.clone(); // identical source/driving keypoints, not an approximation
        }
        try { video.encode(vf, {keyFrame: i % (2 * fps) === 0}); } finally { vf.close(); }
        // Include GPU completion in the frame deadline, not just JS command submission. This
        // also yields to browser events without a fixed per-frame progress timer.
        await device.queue.onSubmittedWorkDone();
        while (video.encodeQueueSize > (this.lowMemory?1:8)) await new Promise((r) => setTimeout(r, 1));
        check();
        onFrame(i, plan.n);
        const elapsed = performance.now() - start;
        worst = Math.max(worst, elapsed);
        if (elapsed > 1000 / 24) missed++;
      }
      await video.flush();
      if(audioEnc){await encodeAudio(audioEnc,audio);await audioEnc.flush();}
      signal?.throwIfAborted();
      check();
      muxer.finalize();
      if (poses && reusePoses && !cached) this.poseAtlas = {compositor, bank: poses.bank};
    } finally {
      neutral?.close();
      if (compositor !== this.poseAtlas?.compositor) compositor?.close();
      if (video.state !== "closed") video.close();
      if (audioEnc && audioEnc.state !== "closed") audioEnc.close();
      await this.#dropSessions('warp','decoder');
    }
    return {blob:new Blob([done()], {type:"video/mp4"}), stats:{renderer,...this.renderBackends,
      decoder_first_frame_error:this.decoderPrecision === 'mixed-fp16' ? this.mixedDecoder?.check : undefined, neural_frames:cached ? 0 : (poses?.anchors.length ?? plan.n-reusedNeutral),
      render_setup_ms:setupMs, max_frame_loop_ms:worst, frames_over_24fps_budget:missed}};
  }

  async #encoders(W, H, audio, fps) {
    let vcfg = null;
    for (const codec of ["avc1.640033", "avc1.4d0033", "avc1.42003e"]) {
      const cfg = {codec, width: W, height: H, bitrate: 8e6, framerate: fps, avc: {format: "avc"}};
      if ((await VideoEncoder.isConfigSupported(cfg)).supported) { vcfg = cfg; break; }
    }
    let videoCodec='avc';
    if (!vcfg && !audio) {
      const cfg={codec:'vp09.00.40.08',width:W,height:H,bitrate:8e6,framerate:fps};
      if ((await VideoEncoder.isConfigSupported(cfg)).supported) {vcfg=cfg;videoCodec='vp9';}
    }
    if (!vcfg) throw new Error(`this browser cannot encode ${audio?'H.264':'H.264 or VP9'} at ${W}x${H}`);
    let acfg = null, acodec = null;
    if (audio) for (const [codec, mux] of [["mp4a.40.2", "aac"], ["opus", "opus"]]) {
      const cfg = {codec, sampleRate: audio.sampleRate, numberOfChannels: audio.numberOfChannels, bitrate: 128000};
      if ((await AudioEncoder.isConfigSupported(cfg)).supported) { acfg = cfg; acodec = mux; break; }
    }
    if (audio && !acfg) throw new Error("this browser cannot encode AAC or Opus audio");
    const target = new ArrayBufferTarget();
    const muxer = new Muxer({target, fastStart: "in-memory", firstTimestampBehavior: "offset",
                             video: {codec: videoCodec, width: W, height: H},
                             ...(audio ? {audio:{codec:acodec,sampleRate:audio.sampleRate,numberOfChannels:audio.numberOfChannels}} : {})});
    const state = {error: null};
    const fail = (what) => (e) => { state.error ??= new Error(`${what} encoder failed: ${e.message || e}`); };
    const video = new VideoEncoder({output: (c, m) => muxer.addVideoChunk(c, m), error: fail("video")});
    video.configure(vcfg);
    const audioEnc = acfg ? new AudioEncoder({output: (c, m) => muxer.addAudioChunk(c, m), error: fail("audio")}) : null;
    audioEnc?.configure(acfg);
    return {muxer, video, audioEnc, done: () => target.buffer, check: () => { if (state.error) throw state.error; }};
  }
}

async function encodeAudio(enc, buf) {
  const ch = buf.numberOfChannels, step = 4096;
  for (let s = 0; s < buf.length; s += step) {
    const n = Math.min(step, buf.length - s), data = new Float32Array(n * ch);
    for (let c = 0; c < ch; c++) data.set(buf.getChannelData(c).subarray(s, s + n), c * n);
    const ad = new AudioData({format: "f32-planar", sampleRate: buf.sampleRate, numberOfFrames: n, numberOfChannels: ch,
                              timestamp: Math.round(s * 1e6 / buf.sampleRate), data});
    enc.encode(ad);
    ad.close();
  }
}

function pyError(e) {
  // a PythonError's message ends with the Python exception line; show that, keep the traceback in the console
  console.error(e);
  const lines = String(e.message || e).trim().split("\n");
  return lines[lines.length - 1];
}
