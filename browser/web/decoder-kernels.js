// Fixed topology for the *pinned* slim512 decoder. Internal images are NHWC vec4f,
// with a persistent one-pixel zero border so convolution does not branch per tap.
// Half-stored original weights widen on load. Products, reductions and activations are FP32.
import {graphBytes} from './model-cache.js';
import {planScratch} from './decoder-scratch.js';

const DIGEST='f5a6d96bf239bcc866c80055df2450be39233d28f677b8e33a917886fa286541';
const emit=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('\n');
const storage=(i,name,type,rw=false)=>`@group(0) @binding(${i}) var<storage,${rw?'read_write':'read'}> ${name}:array<${type}>;`;

export async function loadFastDecoder(ort,bytes,base,cache,options) {
  const table=JSON.parse(new TextDecoder().decode(await graphBytes('decoder/manifest.json',base,cache))), device=ort.env.webgpu.device;
  device.pushErrorScope('validation');device.pushErrorScope('out-of-memory');
  let built;
  try { built=await createFastDecoder(ort,bytes,table,options); }
  finally {
    const oom=await device.popErrorScope(), invalid=await device.popErrorScope();
    if(oom||invalid){built?.close();throw Error((oom||invalid).message);}
  }
  return built;
}

export async function createFastDecoder(ort,bytes,manifest,{tap='rgb',split=false}={}) {
  // Lab-only checkpoints and a separate-pass rounding variant. Production uses
  // the full fused graph; no lab job can supply shader text, URLs or dimensions.
  const blocks={fc:0,middle0:1,middle5:6,up0:7,up1:8,rgb:8};
  if(!Object.hasOwn(blocks,tap))throw Error('Unknown decoder checkpoint');
  const d=ort.env.webgpu.device;
  if(!d.features.has('shader-f16')) throw Error('Decoder requires native half-weight storage');
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
  if(sha!==DIGEST || manifest.sha256!==DIGEST) throw Error('Not the supported decoder revision');
  const owned=[], ops=[], pipes=new Map(), calls=[];
  const usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST;
  const alloc=size=>{const buffer=d.createBuffer({size,usage});owned.push(buffer);return buffer;};
  const close=()=>{for(const b of owned)b.destroy();};
  const image=(w,c)=>({w,c,size:(w+2)**2*c*4,key:`image:${w}:${c}`});
  const input={external:'input'}, output={external:'output'};
  function add(code,bindings,dispatch){
    if(!pipes.has(code))pipes.set(code,null);
    ops.push({code,bindings,dispatch});
  }
  // Unary/binary pointwise ops can also resample the input by integer addressing.
  function point(inputs,w,c,body,sourcePixel=(_,i)=>i,types=inputs.map(()=> 'vec4f')) {
    const out=image(w,c), vc=c/4, bound=w*w*vc;
    const loads=inputs.map((a,j)=>{
      if(!a.w) return '';
      const p=sourcePixel(j,'p');return `let p${j}=${p};let a${j}=x${j}[((p${j}/${a.w}u+1u)*${a.w+2}u+p${j}%${a.w}u+1u)*${a.c/4}u+ch];`;
    }).join('\n');
    add(emit(inputs.length,j=>storage(j,`x${j}`,types[j]))+storage(inputs.length,'y','vec4f',true)+`
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let i=id.x;if(i>=${bound}u){return;}let ch=i%${vc}u;let p=i/${vc}u;
        ${loads} y[((p/${w}u+1u)*${w+2}u+p%${w}u+1u)*${vc}u+ch]=${body};
      }`,[...inputs,out],[Math.ceil(bound/64)]);
    return out;
  }
  function resize(a,w,compact=false) {
    const s=w/a.w;
    // Upsample from the 3 unique 3x3 neighborhoods of a four-pixel repeat:
    // phases [left, interior, interior, right] map to positions [0,1,1,2].
    const coord=v=>compact?`((${v})/4u*3u+min((${v})%4u,1u)+((${v})%4u)/3u)`:`((${v})/${s}u)`;
    return point([a],w,a.c,'a0',()=>`${coord('p/'+w+'u')}*${a.w}u+${coord('p%'+w+'u')}`);
  }
  const leaky=v=>`select(0.2*${v},${v},${v}>=vec4f(0))`;
  // Unroll a four-pixel by four-output-channel tile. The loop order and the
  // multiply/add expression match ORT Conv2dMM: kernel row, column, input channel.
  function conv(name,x,{relu=false,w=x.w,extra,epilogue}={}){
    const {ic,oc,k,weight,bias}=manifest.conv[name],ci=ic/4,co=oc/4;
    const zoom=w/x.w;
    if(ic!==x.c || ic%4 || oc%4 || (k!==1&&k!==3))throw Error(`Bad convolution: ${name}`);
    if(extra && (co%8 || w*w%32 || extra.w!==w || extra.c!==oc))throw Error('Incomplete decoder epilogue tile');
    const source=new Uint16Array(bytes.slice(weight[0],weight[0]+weight[1]).buffer);
    const packed=new Uint16Array(source.length);
    for(let o=0;o<oc;o++)for(let i=0;i<ic;i++)for(let t=0;t<k*k;t++)packed[(t*ic+i)*oc+o]=source[(o*ic+i)*k*k+t];
    const wb={buffer:alloc(weight[1])},bb={buffer:alloc(oc*4)};
    d.queue.writeBuffer(wb.buffer,0,packed);if(bias)d.queue.writeBuffer(bb.buffer,0,bytes.subarray(bias[0],bias[0]+bias[1]));
    const y=image(w,oc);
    // For a fused epilogue, lane (x,y) stores its rounded bias result in shared
    // memory. Lane (x,y^1) reads it after the barrier and writes its partner's
    // spatial pixels. Unlike a same-lane temporary, this can't be folded into
    // the following multiply/add. All fused shapes cover complete 8x8 groups.
    add('enable f16;'+storage(0,'x','vec4f')+storage(1,'wt','vec4h')+storage(2,'b','vec4f')+storage(3,'y','vec4f',true)+(extra?storage(4,'other','vec4f')+'var<workgroup> rounded:array<vec4f,256>;':'')+`
      @compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lid:u32){
        let o=id.x;let p=id.y*4u;${extra?'':`if(o>=${co}u || p>=${w*w}u){return;}`}
        let row=p/${w}u;let col=p%${w}u;let pos=(row+1u)*${w+2}u+col+1u;
        ${emit(4,j=>`var s${j}=vec4f(0);`)}
        for(var t=0u;t<${k*k}u;t++){
          ${zoom===1?`let base=(${k===1?'pos':`row*${w+2}u+col+t/3u*${w+2}u+t%3u`})*${ci}u;`:
            emit(4,j=>`let base${j}=((row+t/3u+${zoom-1}u)/${zoom}u*${x.w+2}u+(col+t%3u+${j+zoom-1}u)/${zoom}u)*${ci}u;`)}
          for(var c=0u;c<${ci}u;c++){
            ${emit(4,i=>`let b${i}=vec4f(wt[(t*${ic}u+c*4u+${i}u)*${co}u+o]);`)}
            ${emit(4,j=>`let a${j}=x[${zoom===1?`base+${j*ci}u`:`base${j}`}+c];`+emit(4,i=>`s${j}=b${i}*a${j}[${i}]+s${j};`))}
          }
        }
        ${extra?emit(4,j=>`rounded[lid*4u+${j}u]=s${j}+b[o];`)+'workgroupBarrier();let p2=(id.y^1u)*4u;let dst=(p2/'+w+'u+1u)*'+(w+2)+'u+p2%'+w+'u+1u;':''}
        ${emit(4,j=>{const ix=`(${extra?'dst':'pos'}+${j}u)*${co}u+o`,val=extra?`rounded[(lid^8u)*4u+${j}u]`:`(s${j}+b[o])`;return `y[${ix}]=${epilogue?epilogue(val,`other[${ix}]`):relu?'max('+val+',vec4f(0))':val};`;})}
      }`,extra?[x,wb,bb,y,extra]:[x,wb,bb,y],[Math.ceil(co/8),Math.ceil(w*w/32)]);
    return y;
  }
  function normalize(x){
    const {w,c}=x;
    const stats={size:c*8,key:`stats:${c}`};
    // Preserve ORT's 256-lane tree of vec4 sums over four consecutive spatial samples
    // per channel. All learned scale/bias for these InstanceNorm nodes are one/zero.
    add(storage(0,'x','f32')+storage(1,'y','vec2f',true)+`
      var<workgroup> sums:array<vec4f,256>;var<workgroup> squares:array<vec4f,256>;
      @compute @workgroup_size(256) fn main(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) group:vec3u){
        let ch=group.x;var sum=vec4f(0);var sq=vec4f(0);
        for(var i=l*4u;i<${w*w}u;i+=1024u){let base=((i/${w}u+1u)*${w+2}u+i%${w}u+1u)*${c}u+ch;
          let v=vec4f(${Array.from({length:4},(_,j)=>`x[base+${j*c}u]`).join(',')});sum+=v;sq+=v*v;}
        sums[l]=sum;squares[l]=sq;workgroupBarrier();for(var n=128u;n>0u;n>>=1u){if(l<n){sums[l]+=sums[l+n];squares[l]+=squares[l+n];}workgroupBarrier();}
        if(l==0u){let a=sums[0];let b=squares[0];let mean=(a.x+a.y+a.z+a.w)/${w*w}.;
          let ms=(b.x+b.y+b.z+b.w)/${w*w}.;let scale=inverseSqrt(ms-mean*mean+0.00001);y[ch]=vec2f(scale,0.-mean*scale);}
      }`,[x,stats],[c]);
    const vals=i=>`vec4f(${[0,1,2,3].map(j=>`x1[ch*4u+${j}u][${i}]`).join(',')})`;
    return point([x,stats],w,c,`a0*${vals(0)}+${vals(1)}`,undefined,['vec4f','vec2f']);
  }
  try {
    const feat=image(64,256);
    add(storage(0,'x','f32')+storage(1,'y','vec4f',true)+`
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x;let p=i/64u;let c=i%64u*4u;let src=c*4096u+p;
        y[((p/64u+1u)*66u+p%64u+1u)*64u+c/4u]=vec4f(x[src],x[src+4096u],x[src+8192u],x[src+12288u]);}`,[input,feat],[4096]);
    let x=conv('fc',feat);
    function modulated(prefix,norm,activate){
      // Read the identical nearest-neighbor inputs in-place, without allocating a
      // 256-channel upsampled copy. For 4x, only 3x3 output phases are distinct.
      let shared=conv(prefix+'.mlp_shared.0',feat,{relu:true,w:norm.w===256?192:norm.w});
      if(shared.w!==norm.w) shared=resize(shared,norm.w,true);
      // The bias result crosses a workgroup-memory barrier before another lane
      // applies modulation. Without this FP32 rounding boundary, contraction
      // changes values even though the algebra of the fused kernel is the same.
      if(split){
        const g=conv(prefix+'.mlp_gamma',shared), m=point([norm,g],norm.w,norm.c,'a0*(a1+vec4f(1))');
        const b=conv(prefix+'.mlp_beta',shared);
        return point([m,b],norm.w,norm.c,activate?leaky('(a0+a1)'):'a0+a1');
      }
      const mul=conv(prefix+'.mlp_gamma',shared,{extra:norm,epilogue:(g,n)=>`${n}*(${g}+vec4f(1))`});
      return conv(prefix+'.mlp_beta',shared,{extra:mul,epilogue:(b,m)=>activate?leaky(`(${m}+${b})`):`${m}+${b}`});
    }
    for(let i=0;i<blocks[tap];i++){
      const up=i>=6,block=up?`up_${i-6}`:`G_middle_${i}`;
      if(up)x=resize(x,x.w*2);
      const norm=normalize(x);
      const skip=up?conv(block+'.conv_s',modulated(block+'.norm_s',norm,false)):x;
      const a=conv(block+'.conv_0',modulated(block+'.norm_0',norm,true));
      const drive=modulated(block+'.norm_1',normalize(a),true);
      if(split){const v=conv(block+'.conv_1',drive);x=point([skip,v],v.w,v.c,'a0+a1');}
      else x=conv(block+'.conv_1',drive,{extra:skip,epilogue:(v,s)=>`${s}+${v}`});
    }
    const dims=tap==='rgb'?[1,3,512,512]:[1,x.c,x.w,x.w];
    if(tap!=='rgb'){
      const {w,c}=x, n=w*w*c;
      add(storage(0,'x','f32')+storage(1,'y','f32',true)+`
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x;
          let p=i%${w*w}u;let pos=(p/${w}u+1u)*${w+2}u+p%${w}u+1u;
          y[i]=x[pos*${c}u+i/${w*w}u];}`,[x,output],[n/64]);
    }else{
      x=conv('conv_img.0',point([x],x.w,x.c,leaky('a0')));
      add(storage(0,'x','f32')+storage(1,'y','f32',true)+`
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x;let p=i%262144u;let row=p/512u;let col=p%512u;
          let ch=i/262144u*4u+(row%2u)*2u+col%2u;let pos=(row/2u+1u)*258u+col/2u+1u;
          y[i]=1./(1.+exp(-x[pos*12u+ch]));}`,[x,output],[12288]);
    }

    // Only the halo needs clearing when a slot changes geometry: each op overwrites
    // its complete interior. Clear on reuse, including wrap-around to the next frame.
    const {slots,resets}=planScratch(ops);
    for(const slot of slots){const b=alloc(slot.size);for(const {t} of slot.ranges)t.buffer=b;}
    await Promise.all([...pipes.keys()].map(async code=>{
      pipes.set(code,await d.createComputePipelineAsync({layout:'auto',compute:{module:d.createShaderModule({code}),entryPoint:'main'}}));
    }));
    const haloCache=new Map();
    for(let i=0;i<ops.length;i++){
      const {code,bindings,dispatch}=ops[i],pipe=pipes.get(code);
      for(const t of resets.get(i)??[]){
        const {w,c}=t, n=(4*w+4)*c/4;
        if(!haloCache.has(t.key)){
          const halo=storage(0,'a','vec4f',true)+`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
            let i=id.x;if(i>=${n}u){return;}let p=i/${c/4}u;let ch=i%${c/4}u;var pos=p;
            if(p>=${2*(w+2)}u){let side=p-${2*(w+2)}u;pos=(side/2u+1u)*${w+2}u+(side%2u)*${w+1}u;}
            else if(p>=${w+2}u){pos+=${w*(w+2)}u;} a[pos*${c/4}u+ch]=vec4f(0);}`;
          haloCache.set(t.key,await d.createComputePipelineAsync({layout:'auto',compute:{module:d.createShaderModule({code:halo}),entryPoint:'main'}}));
        }
        const hp=haloCache.get(t.key),hg=d.createBindGroup({layout:hp.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:t.buffer}}]});
        calls.push(pass=>{pass.setPipeline(hp);pass.setBindGroup(0,hg);pass.dispatchWorkgroups(Math.ceil(n/64));});
      }
      const bind=(src,dst)=>d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:bindings.map((t,binding)=>({binding,resource:{buffer:t===input?src:t===output?dst:t.buffer}}))});
      const group=bindings.some(t=>t.external)?null:bind();
      calls.push((pass,src,dst)=>{pass.setPipeline(pipe);pass.setBindGroup(0,group??bind(src,dst));pass.dispatchWorkgroups(...dispatch);});
    }
    return {close, bytes:owned.reduce((n,b)=>n+b.size,0), async run({feat}){
      if(feat.type!=='float32' || feat.dims.join()!=='1,256,64,64')throw Error('Unexpected decoder feature tensor');
      let buf;
      try {
        d.pushErrorScope('validation');d.pushErrorScope('out-of-memory');
        try {
          buf=d.createBuffer({size:dims.reduce((s,n)=>s*n,4),usage});
          const cmd=d.createCommandEncoder(),pass=cmd.beginComputePass();for(const run of calls)run(pass,feat.gpuBuffer,buf);
          pass.end();d.queue.submit([cmd.finish()]);
        } finally {
          const oom=await d.popErrorScope(),invalid=await d.popErrorScope();
          if(oom||invalid)throw Error((oom||invalid).message);
        }
        return {img:ort.Tensor.fromGpuBuffer(buf,{dataType:'float32',dims,dispose:()=>buf.destroy()})};
      }catch(e){buf?.destroy();throw e;}
    }};
  }catch(e){close();throw e;}
}
