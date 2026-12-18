// Opt-in: unlike FP16 *storage* of originally half weights, FP16 convolutions do
// change the image. Keep a full-precision session available to recover a bad frame.
const DIGEST='f5a6d96bf239bcc866c80055df2450be39233d28f677b8e33a917886fa286541';
const PIXELS=3*512*512;

export async function loadMixedDecoder(ort,bytes,base) {
  const device=ort.env.webgpu.device;
  if (!device.features.has('shader-f16')) throw Error('ORT device lacks shader-f16');
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if (sha!==DIGEST) throw Error('Not the qualified decoder model revision');
  const r=await fetch(new URL('mixed/decoder-fp16.onnx',base));
  if (!r.ok) throw Error(`Could not load FP16 decoder graph: HTTP ${r.status}`);
  const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{entryPoint:'main',module:device.createShaderModule({code:`
    @group(0) @binding(0) var<storage,read> img:array<u32>;
    @group(0) @binding(1) var<storage,read_write> flags:array<atomic<u32>>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
      let i=id.x;if(i>=${PIXELS}u){return;}let bits=img[i];
      // Output of sigmoid: [0,1]. Unsigned bit comparison also catches infinities and NaNs.
      if(bits>0x3f800000u && bits!=0x80000000u){atomicStore(&flags[0],1u);}
      if(i%256u==0u && bits>0x3c23d70au && bits<0x3f7d70a4u){atomicStore(&flags[1],1u);}
    }`})}});
  const sess=await ort.InferenceSession.create(new Uint8Array(await r.arrayBuffer()),{executionProviders:[{name:'webgpu',preferredLayout:'NHWC'}],
    preferredOutputLocation:{img:'gpu-buffer'}, externalData:[{path:'decoder.onnx',data:bytes}]});
  const flags=device.createBuffer({size:8,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
  const read=device.createBuffer({size:8,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  return {run:feeds=>sess.run(feeds), async close(){flags.destroy();read.destroy();await sess.release();}, async healthy(img){
    if(img.type!=='float32' || img.dims.join()!=='1,3,512,512') return false;
    const cmd=device.createCommandEncoder();cmd.clearBuffer(flags);
    const pass=cmd.beginComputePass();pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:img.gpuBuffer}},{binding:1,resource:{buffer:flags}}]}));
    pass.dispatchWorkgroups(Math.ceil(PIXELS/64));pass.end();cmd.copyBufferToBuffer(flags,0,read,0,8);
    device.queue.submit([cmd.finish()]);await read.mapAsync(GPUMapMode.READ);
    try {const u=new Uint32Array(read.getMappedRange());return u[0]===0 && u[1]===1;} finally {read.unmap();}
  }};
}

// Compare raw face RGB, before paste-back, so the static portrait cannot mask an error.
export async function faceError(device,a,b) {
  const size=4*PIXELS;
  const staging=device.createBuffer({size:2*size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  try {
    const cmd=device.createCommandEncoder();cmd.copyBufferToBuffer(a.gpuBuffer,0,staging,0,size);
    cmd.copyBufferToBuffer(b.gpuBuffer,0,staging,size,size);device.queue.submit([cmd.finish()]);
    await staging.mapAsync(GPUMapMode.READ);const p=new Float32Array(staging.getMappedRange());
    let ss=0,max=0;
    for(let i=0;i<PIXELS;i++){const diff=p[i]-p[i+PIXELS];ss+=diff*diff;max=Math.max(max,Math.abs(diff));}
    return {rms:Math.sqrt(ss/PIXELS),max};
  } finally {staging.destroy();}
}

export function guardedDecoder(device,reference,fast,compare=faceError) {
  let qualifiedPhoto,disabled=false,lastError;
  return {get precision(){return disabled?'fp32':qualifiedPhoto?'mixed-fp16':'unverified';},get check(){return lastError;},
    async run(feeds,photo){
      if(disabled) return reference.run(feeds);
      let candidate,baseline;
      try {
        candidate=await fast.run(feeds);
        if (!await fast.healthy(candidate.img)) throw Error('Invalid or collapsed decoder output');
        if (qualifiedPhoto!==photo) {
          baseline=await reference.run(feeds); lastError=await compare(device,baseline.img,candidate.img);
          if (!(lastError.rms<=0.005 && lastError.max<=0.05)) throw Error(`First-frame RGB check failed: ${JSON.stringify(lastError)}`);
          qualifiedPhoto=photo; baseline.img.dispose();
        }
        return candidate;
      } catch(e) {
        disabled=true; qualifiedPhoto=null; candidate?.img.dispose(); console.warn('FP16 decoder disabled; using FP32.',e);
        try {await fast.close();} catch(cleanup){console.warn('Could not release mixed decoder',cleanup);}
        return baseline ?? reference.run(feeds);
      }
    }};
}
