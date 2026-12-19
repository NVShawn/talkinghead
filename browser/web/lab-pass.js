// Lab only: all model URLs, shapes, operations, seeds and shader variants are
// defined in this published module. Job messages select presets, never executable code.
import {AVATAR_CACHE,ModelCache} from './model-cache.js';
import {loadFastDecoder} from './decoder-kernels.js';
import {loadTiledWarp} from './tiled-warp.js';
import {unsupported} from './gpu-benchmark.js';

const base=new URL('.',import.meta.url), models='https://huggingface.co/ampixa/talkinghead/resolve/4e02c982dae1924c907ea22ecd2d7fe7f1b79e3a/web/';
const cache=new ModelCache(AVATAR_CACHE);
export function preset(name){
  if(name==='warp'||name==='warp-p2q4'||name==='warp-p4q8')return {stage:'warp',variant:name==='warp'?'p4q4':name.slice(5),tap:'final'};
  const m=/^(decoder|decoder-split)(?::(fc|middle0|middle5|up0|up1))?$/.exec(name);
  if(!m)throw Error('Unknown kernel lab preset');
  return {stage:'decoder',variant:m[1]==='decoder'?'fused':'split',tap:m[2]||'rgb'};
}
export function differences(a,b){
  if(a.length!==b.length)throw Error('Tensor length mismatch');
  const af=new Float32Array(a.buffer,a.byteOffset,a.length),bf=new Float32Array(b.buffer,b.byteOffset,b.length);
  let changed=0,nonfinite=0,max=0,squares=0,first=-1,maxUlp=0,signedZero=0;
  const ordered=u=>(u>=0x80000000 ? 0xffffffff-u : u+0x80000000);
  for(let i=0;i<a.length;i++){
    if(a[i]!==b[i]){changed++;if(first<0)first=i;}
    if(!Number.isFinite(af[i])||!Number.isFinite(bf[i])){nonfinite++;continue;}
    if(a[i]!==b[i]){
      if(af[i]===0 && bf[i]===0)signedZero++;
      maxUlp=Math.max(maxUlp,Math.abs(ordered(a[i])-ordered(b[i])));
    }
    const delta=Math.abs(af[i]-bf[i]);max=Math.max(max,delta);squares+=delta*delta;
  }
  return {elements:a.length,changed,first,nonfinite,max_ulp:maxUlp,signed_zero:signedZero,max_abs:max,rms:Math.sqrt(squares/Math.max(1,a.length-nonfinite))};
}
async function compare(d,a,b){
  if(a.type!=='float32'||a.type!==b.type||a.dims.join()!==b.dims.join())throw Error('Tensor type/shape mismatch');
  const n=a.size,bytes=n*4,buf=d.createBuffer({size:bytes*2,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  try{const cmd=d.createCommandEncoder();cmd.copyBufferToBuffer(a.gpuBuffer,0,buf,0,bytes);cmd.copyBufferToBuffer(b.gpuBuffer,0,buf,bytes,bytes);
    d.queue.submit([cmd.finish()]);await buf.mapAsync(GPUMapMode.READ);const u=new Uint32Array(buf.getMappedRange());
    return differences(u.subarray(0,n),u.subarray(n));
  }finally{buf.destroy();}
}

export async function runPass(name,signal,progress){
  const {stage,variant,tap}=preset(name),dec=stage==='decoder',prefix=dec&&tap!=='rgb';
  let ref,fast,input,storage,seed=19013;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296-.5;
  const report={status:'ok',reference_ms:[],candidate_ms:[],diff:[]};
  try{
    if(!navigator.gpu)throw Error('WebGPU unavailable');
    progress('loading pinned model');signal.throwIfAborted();
    const bytes=new Uint8Array(await cache.bytes(models+stage+'.onnx'));
    let graph=bytes;
    if(prefix){const r=await fetch(new URL('lab-refs/'+tap+'.onnx',base));if(!r.ok)throw Error('Missing prefix graph');graph=new Uint8Array(await r.arrayBuffer());}
    signal.throwIfAborted();progress('creating reference');
    ref=await ort.InferenceSession.create(graph,{executionProviders:[{name:'webgpu',preferredLayout:dec?'NHWC':'NCHW'}],
      preferredOutputLocation:'gpu-buffer',...(prefix?{externalData:[{path:'decoder.onnx',data:bytes}]}:{})});
    const d=ort.env.webgpu.device,why=unsupported(stage,d);
    if(why){report.status='unsupported';report.detail=why;}
    const dims=dec?[1,256,64,64]:[1,32,16,64,64],array=new Float32Array(dims.reduce((p,x)=>p*x,1));
    storage=d.createBuffer({size:array.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
    input=ort.Tensor.fromGpuBuffer(storage,{dataType:'float32',dims});
    for(let i=0;i<3;i++){
      signal.throwIfAborted();for(let j=0;j<array.length;j++)array[j]=random();d.queue.writeBuffer(storage,0,array);
      const kp=()=>new ort.Tensor('float32',Float32Array.from({length:63},random),[1,21,3]);
      const feeds=dec?{feat:input}:{f_s:input,kp_s:kp(),kp_d:kp()},outputs={};
      try{
        for(const impl of i===1?['candidate','reference']:['reference','candidate']){
          signal.throwIfAborted();if(impl==='candidate'&&why)continue;
          if(impl==='candidate'&&!fast){progress('compiling '+variant);fast=dec?await loadFastDecoder(ort,bytes,base,cache,{tap,split:variant==='split'}):await loadTiledWarp(ort,bytes,base,cache,variant);}
          progress(`${impl} · ${i===0?'warm-up':'sample '+i+'/2'}`);
          await d.queue.onSubmittedWorkDone();signal.throwIfAborted();const t=performance.now();
          outputs[impl]=Object.values(await (impl==='reference'?ref:fast).run(feeds))[0];await d.queue.onSubmittedWorkDone();
          report[impl+'_ms'].push(performance.now()-t);
        }
        if(fast){const diff=await compare(d,outputs.reference,outputs.candidate);report.diff.push(diff);if(diff.changed||diff.nonfinite)report.status='mismatch';}
      }finally{for(const t of Object.values(outputs))t.dispose();if(!dec){feeds.kp_s.dispose();feeds.kp_d.dispose();}}
    }
  }catch(e){report.status=signal.aborted?'aborted':'error';report.detail=String(e.message||e).slice(0,240);}
  finally{input?.dispose();storage?.destroy();try{await fast?.close();}finally{await ref?.release();}}
  return report;
}
