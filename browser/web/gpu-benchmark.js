// Benchmark policies are pure and testable without WebGPU. Bump the revision when
// changing a kernel or its qualification rules; do not reuse an old speed decision.
import {graphVersions} from './model-cache.js';
const REVISION='warp-v2-decoder-v1-bench1';
export const STAGES=['warp','decoder'];
export const TILED='tiled-fp32';
const median=xs=>{const a=[...xs].sort((x,y)=>x-y);return (a[a.length>>1]+a[(a.length-1)>>1])/2;};

export function profileKey(info,device,models,browser){
  if(!info?.vendor && !info?.architecture && !info?.device && !info?.description)return null;
  return 'talkinghead-gpu-profile:'+JSON.stringify([REVISION,'ort-web-1.31.1',models,
    graphVersions['warp/manifest.json'],graphVersions['decoder/manifest.json'],browser,
    ...['vendor','architecture','device','description'].map(k=>info[k]||''),
    [...device.features].sort(),...['maxBufferSize','maxStorageBufferBindingSize','maxComputeWorkgroupSizeX','maxComputeWorkgroupSizeY',
      'maxComputeInvocationsPerWorkgroup','maxComputeWorkgroupsPerDimension','maxStorageBuffersPerShaderStage','maxComputeWorkgroupStorageSize'].map(k=>device.limits[k])]);
}
export function readChoices(key){
  try {const v=key && JSON.parse(localStorage.getItem(key));
    return v && STAGES.every(s=>v[s]==='ort'||v[s]===TILED)?v:null;
  } catch{return null;}
}
export function saveChoices(key,value){
  if(!key)return false;
  try {if(value)localStorage.setItem(key,JSON.stringify(value));else localStorage.removeItem(key);return true;}catch{return false;}
}

export function unsupported(stage,device){
  const decoder=stage==='decoder',limits=device.limits;
  if(decoder && !device.features.has('shader-f16'))return 'Device lacks shader-f16 weight storage';
  // Largest required storage binding, not a claim about available VRAM. Build-time
  // validation/OOM error scopes still apply when the total allocation cannot fit.
  const largest=decoder?258*258*128*4:Math.max(18*34*34*36*16,27*128*256*(device.features.has('shader-f16')?8:16));
  const requirements={maxBufferSize:largest,maxStorageBufferBindingSize:largest,maxComputeWorkgroupSizeX:decoder?256:64,
    maxComputeWorkgroupSizeY:8,maxComputeInvocationsPerWorkgroup:decoder?256:64,maxComputeWorkgroupsPerDimension:32768,
    maxStorageBuffersPerShaderStage:decoder?5:4,maxComputeWorkgroupStorageSize:decoder?8192:0};
  for(const [name,min] of Object.entries(requirements))if(limits[name]<min)return `${name} below required ${min}`;
  return null;
}

// Compare the raw sessions, never their guarded wrappers (a fallback must not win
// under the tiled name). Reuse the *reference* features as inputs to the decoder.
export async function measureStage({stage,field,reference,candidate,prepareCandidate,reason,feeds,sync,equals,keepReference,signal,progress=()=>{},now=()=>performance.now()}){
  let eligible=!reason && !!(candidate||prepareCandidate),verified=0,count=3;
  const times={ort:[],tiled:[]};
  for(let i=0;i<=count;i++){
    const inputs=feeds(i),outputs={};
    try {
      for(const name of i%2?['tiled','ort']:['ort','tiled']){
        if(name==='tiled' && !eligible)continue;
        signal?.throwIfAborted();
        if(name==='tiled' && !candidate){
          await progress(`${stage} · preparing candidate`);signal?.throwIfAborted();
          try {candidate=await prepareCandidate();}catch(e){eligible=false;reason=`Unavailable: ${e.message||e}`;continue;}
        }
        await progress(`${stage} · ${name} · ${i?`sample ${i}/${count}`:'warm-up'}`);
        await sync();signal?.throwIfAborted();
        try {
          const start=now();outputs[name]=(await (name==='ort'?reference:candidate).run(inputs))[field];await sync();
          const ms=now()-start;
          if(!Number.isFinite(ms)||ms<=0)throw Error('Invalid GPU timing');
          if(i)times[name].push(ms);else if(ms>=1000)count=2; // bounded work on slow phones
          await progress(`${stage} · ${name} ${ms.toFixed(1)} ms (${i?'measured':'warm-up'})`);
        }catch(e){if(name==='ort')throw e;eligible=false;reason=`Candidate failed: ${e.message||e}`;}
      }
      signal?.throwIfAborted();
      if(eligible){
        try {if(!await equals(outputs.ort,outputs.tiled))throw Error('output bits differ');verified++;}
        catch(e){eligible=false;reason=`Parity rejected: ${e.message||e}`;}
      }
      if(keepReference){keepReference(outputs.ort);delete outputs.ort;}
    }finally{for(const t of Object.values(outputs))t?.dispose();}
  }
  const referenceMs=median(times.ort),candidateMs=eligible?median(times.tiled):null;
  const selected=eligible && candidateMs<=referenceMs*.95?TILED:'ort';
  return {stage,selected,reference_ms:referenceMs,candidate_ms:candidateMs,verified_poses:verified,samples:count,
    reason:reason ? String(reason).replace(/\s+/g,' ').slice(0,300) : (selected===TILED?'Bit-identical and faster':'Less than 5% benefit; keep reference')};
}
