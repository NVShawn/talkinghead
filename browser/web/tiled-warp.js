import {graphBytes} from './model-cache.js';
import {buildHourglass} from './warp-kernels.js';

// Split only the nine fixed-shape Conv3D+ReLU blocks and their hourglass connections
// out of warp.onnx. Everything before/after, including GridSample and mask prediction,
// stays in ORT. The 2 partitions refer back to byte ranges in the original weights.
export async function loadTiledWarp(ort, bytes, base, cache, tile) {
  const [meta,head,tail]=await Promise.all(['manifest.json','head.onnx','tail.onnx'].map(name=>graphBytes('warp/'+name,base,cache)));
  const manifest=JSON.parse(new TextDecoder().decode(meta));
  return createTiledWarp(ort,bytes,manifest,new Uint8Array(head),new Uint8Array(tail),tile);
}

export async function createTiledWarp(ort, bytes, manifest, headBytes, tailBytes, tile) {
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if (digest !== manifest.sha256 || digest !== '3dd0f1475e1c101b9f4085d65d7fb7e859830e7f7bb3358c0b20f8f9fcf32f31') throw Error('Not the qualified warp model revision');
  const opts={executionProviders:[{name:'webgpu',preferredLayout:'NCHW'}],preferredOutputLocation:'gpu-buffer',
    externalData:[{path:'warp.onnx',data:bytes}]};
  let head, tail, kernels, prediction;
  const close=async()=>{prediction?.dispose(); kernels?.close(); await tail?.release(); await head?.release();};
  try {
    head=await ort.InferenceSession.create(headBytes,opts);
    tail=await ort.InferenceSession.create(tailBytes,opts);
    const device=ort.env.webgpu.device;
    device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');
    try { kernels=await buildHourglass(device,bytes,manifest.layers,tile); }
    finally {
      const memoryError=await device.popErrorScope(), validationError=await device.popErrorScope();
      if (memoryError || validationError) throw Error((memoryError || validationError).message);
    }
    prediction=ort.Tensor.fromGpuBuffer(kernels.output,{dataType:'float32',dims:[1,142,16,32,32]});
    return {close, async run(feeds) {
      const {volume,grid}=await head.run(feeds);
      try {
        kernels.run(volume.gpuBuffer);
        return await tail.run({prediction,grid,f_s:feeds.f_s});
      } finally { volume.dispose(); grid.dispose(); }
    }};
  } catch(e) {await close();throw e;}
}

// Do not change ORT tensor ownership/location to check parity. Read back only on the
// first driving frame of a new portrait. No per-frame readback on the qualified path.
export async function sameFeatures(device,a,b) {
  if (a.type!=='float32' || b.type!==a.type || a.dims.join()!==b.dims.join()) return false;
  const words=a.dims.reduce((x,y)=>x*y,1), size=words*4;
  const staging=device.createBuffer({size:size*2,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  try {
    const cmd=device.createCommandEncoder();
    cmd.copyBufferToBuffer(a.gpuBuffer,0,staging,0,size);
    cmd.copyBufferToBuffer(b.gpuBuffer,0,staging,size,size); device.queue.submit([cmd.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const u=new Uint32Array(staging.getMappedRange());
    for(let i=0;i<words;i++) if(u[i]!==u[i+words]) return false;
    return true;
  } finally { staging.destroy(); }
}

export function guardedWarp(device,reference,fast,check=sameFeatures,onFailure) {
  return guardedFullPrecision(device,reference,fast,'warp','feat',check,onFailure);
}

// Shared gate for an exact GPU replacement. Keep the untouched ONNX session as the
// oracle, not another optimized implementation. Never return a mismatching frame.
export function guardedFullPrecision(device,reference,fast,label,field,check=sameFeatures,onFailure) {
  let qualifiedPhoto, disabled=false;
  const close=async()=>{
    if(disabled)return;disabled=true;qualifiedPhoto=null;
    try {await fast.close();} catch(e){console.warn(`Could not release tiled ${label}`,e);}
  };
  return {close,get candidate(){return disabled?null:fast;},
    get backend() {return disabled?'ort':qualifiedPhoto?'tiled-fp32':'unverified';},
    async run(feeds,photo=feeds.f_s) {
      if (disabled) return reference.run(feeds);
      let candidate, baseline;
      try {
        candidate=await fast.run(feeds);
        if (!qualifiedPhoto || qualifiedPhoto!==photo) {
          baseline=await reference.run(feeds);
          if (!await check(device,baseline[field],candidate[field])) throw Error(`${label} output differs from full-neural reference`);
          qualifiedPhoto=photo; baseline[field].dispose();
        }
        return candidate;
      } catch(e) {
        candidate?.[field].dispose();
        console.warn(`Tiled ${label} disabled; using original ONNX session.`,e);
        await close();onFailure?.();
        return baseline ?? reference.run(feeds);
      }
    }
  };
}
