// Fixed-shape, FP32 kernels for the pinned warp hourglass; NCDHW at all stage boundaries.
// The reference ORT Conv3DNaive sums taps in z,y,x order, then dot(vec4) over input
// channels (dot(vec2) for a two-channel tail), then adds bias and applies ReLU.
// Tile *independent outputs*, not the reduction: no reassociation or half-precision MACs.
const D = 16;
const emit = (n, f) => Array.from({length:n}, (_,i)=>f(i)).join('\n');
const storage = (binding, name, type, write=false) =>
  `@group(0) @binding(${binding}) var<storage,${write?'read_write':'read'}> ${name}:array<${type}>;`;
const pipeline = (d, code) => d.createComputePipelineAsync({layout:'auto',compute:{module:d.createShaderModule({code}),entryPoint:'main'}});
const bind = (d, p, buffers) => d.createBindGroup({layout:p.getBindGroupLayout(0),
  entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
function dispatch(cmd,p,bg,x,y=1) {
  const pass=cmd.beginComputePass(); pass.setPipeline(p); pass.setBindGroup(0,bg); pass.dispatchWorkgroups(x,y); pass.end();
}

async function layer(d, alloc, bytes, spec, width, scratch, P, Q) {
  const {ic, oc} = spec, c4=Math.ceil(ic/4), paddedO=Math.ceil(oc/Q)*Q;
  if (ic%4 !== 0 && ic%4 !== 2) throw Error('Unsupported warp channel tail');
  const S=D*width*width, pitch=width+2, plane=pitch*pitch, paddedN=(D+2)*plane*c4;
  // The source weights are already FP16. On supporting devices keep that storage
  // format when repacking, then widen on load. Inputs, dots and sums stay FP32.
  const half=d.features.has('shader-f16'), enable=half?'enable f16;':'', wtype=half?'vec4h':'vec4f';
  const y=alloc(S*oc*4), weight=alloc(27*c4*paddedO*(half?8:16)), bias=alloc(oc*4);
  const range=([off,len])=>bytes.subarray(off,off+len);
  d.queue.writeBuffer(bias,0,range(spec.bias));

  // Repack ONCE: [O,I,3,3,3] -> [tap,I/4,O,4].
  const packWeights=await pipeline(d,enable+storage(0,'raw','u32')+storage(1,'w',wtype,true)+`
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
      let i=id.x; if(i>=${27*c4*paddedO}u){return;} let o=i%${paddedO}u;
      let c=i/${paddedO}u%${c4}u*4u; let tap=i/${paddedO*c4}u; var v=vec4f(0);
      for(var j=0u;j<4u;j++){if(o<${oc}u && c+j<${ic}u){let ix=(o*${ic}u+c+j)*27u+tap; v[j]=unpack2x16float(raw[ix/2u])[ix%2u];}}
      w[i]=${wtype}(v);
    }`);
  const raw=d.createBuffer({size:spec.weight[1],usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.STORAGE});
  try {
    d.queue.writeBuffer(raw,0,range(spec.weight)); const cmd=d.createCommandEncoder();
    dispatch(cmd,packWeights,bind(d,packWeights,[raw,weight]),Math.ceil(27*c4*paddedO/64)); d.queue.submit([cmd.finish()]);
  } finally { raw.destroy(); }

  // Spatial-major vec4 input with a one-voxel zero border removes address/bounds work
  // from the hot dot-product loop. One scratch buffer is shared by all nine layers.
  const pack=await pipeline(d,storage(0,'x','f32')+storage(1,'packed','vec4f',true)+`
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
      let i=id.x;if(i>=${paddedN}u){return;} let c=(i%${c4}u)*4u;let p=i/${c4}u;
      let xx=p%${pitch}u-1u;let yy=p/${pitch}u%${pitch}u-1u;let zz=p/${plane}u-1u;
      var v=vec4f(0);if(xx<${width}u && yy<${width}u && zz<${D}u){
        let off=c*${S}u+zz*${width*width}u+yy*${width}u+xx;
        ${emit(4,j=>`if(c+${j}u<${ic}u){v[${j}]=x[off+${j*S}u];}`)}
      } packed[i]=v;
    }`);
  // Each invocation reuses P input vectors and Q weight vectors for P*Q dot products.
  const mac=tail=>{
    const lanes=tail?'.xy':'';
    return emit(Q,j=>`let w${j}=vec4f(w[(k*${c4}u+c)*${paddedO}u+o+${j}u])${lanes};`)+
      emit(P,i=>`let a${i}=x[off+${i*c4}u+c]${lanes};`+emit(Q,j=>`s${i*Q+j}+=dot(a${i},w${j});`));
  };
  const conv=await pipeline(d,enable+storage(0,'x','vec4f')+storage(1,'w',wtype)+storage(2,'b','f32')+storage(3,'y','f32',true)+`
    @compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u) {
      let p=id.x*${P}u;let o=id.y*${Q}u;if(p>=${S}u || o>=${oc}u){return;}
      let base=(p%${width}u+(p/${width}u%${width}u)*${pitch}u+p/${width*width}u*${plane}u)*${c4}u;
      ${emit(P*Q,j=>`var s${j}=0.;`)}
      for(var k=0u;k<27u;k++){
        let off=base+(k%3u+(k/3u%3u)*${pitch}u+k/9u*${plane}u)*${c4}u;
        for(var c=0u;c<${ic>>2}u;c++){${mac(false)}}
        ${ic%4 ? `{let c=${ic>>2}u;${mac(true)}}` : ''}
      }
      ${emit(Q,j=>`if(o+${j}u<${oc}u){`+emit(P,i=>`y[(o+${j}u)*${S}u+p+${i}u]=max(s${i*Q+j}+b[o+${j}u],0.);`)+'}')}
    }`);
  const bg=bind(d,conv,[scratch,weight,bias,y]);
  return {y, run(cmd,x) {
    dispatch(cmd,pack,bind(d,pack,[x,scratch]),Math.ceil(paddedN/64));
    dispatch(cmd,conv,bg,Math.ceil(S/P/8),Math.ceil(oc/Q/8));
  }};
}

async function resize(d,alloc,channels,inputWidth,up) {
  const w=up?inputWidth*2:inputWidth/2, n=channels*D*w*w, y=alloc(n*4);
  const p=await pipeline(d,storage(0,'x','f32')+storage(1,'y','f32',true)+`
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
      let i=id.x;if(i>=${n}u){return;}let row=(i/${w}u)%${w}u;let col=i%${w}u;
      let base=i/${w*w}u*${inputWidth*inputWidth}u;
      ${up?`y[i]=x[base+row/2u*${inputWidth}u+col/2u];`:
        `let s=base+row*${2*inputWidth}u+col*2u;y[i]=(x[s]+x[s+1u]+x[s+${inputWidth}u]+x[s+${inputWidth+1}u])*.25;`}
    }`);
  return {y,run(cmd,x){dispatch(cmd,p,bind(d,p,[x,y]),Math.ceil(n/64));}};
}

export async function buildHourglass(device,bytes,specs,tile='p4q4') {
  // Preset alternate tilings only change independent output work per invocation.
  // P must divide every volume width (including 4). Production stays at p4q4.
  const allowed={p4q4:[4,4],p2q4:[2,4],p4q8:[4,8]};
  if(!Object.hasOwn(allowed,tile))throw Error('Unknown warp tile');
  const [P,Q]=allowed[tile];
  const owned=[];
  const alloc=size=>{const b=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});owned.push(b);return b;};
  const close=()=>owned.forEach(b=>b.destroy());
  try {
    // Encoder: Conv/ReLU then XY average pool. Decoder: nearest XY upsample,
    // Conv/ReLU then channel-concat the matching skip. The final conv consumes
    // up-block 3 concatenated with the original 110-channel volume.
    const widths=[32,16,8,4,4,8,16,32,32];
    const scratch=alloc(Math.max(...specs.map(({ic},i)=>(D+2)*(widths[i]+2)**2*Math.ceil(ic/4)*16)));
    const layers=[], pools=[], ups=[], joins=[];
    for (let i=0;i<9;i++) {
      layers.push(await layer(device,alloc,bytes,specs[i],widths[i],scratch,P,Q));
      if(i<4) pools.push(await resize(device,alloc,specs[i].oc,widths[i],false));
      else if(i<8) {
        ups.push(await resize(device,alloc,specs[i].ic,widths[i]/2,true));
        joins.push(alloc(specs[i+1].ic*D*widths[i]**2*4));
      }
    }
    return {close, output:layers[8].y, run(volume) {
      const cmd=device.createCommandEncoder(); let x=volume;
      for(let i=0;i<4;i++){layers[i].run(cmd,x);pools[i].run(cmd,layers[i].y);x=pools[i].y;}
      for(let i=0;i<4;i++){
        ups[i].run(cmd,x);const conv=layers[i+4];conv.run(cmd,ups[i].y);
        const skip=i===3?volume:pools[2-i].y;
        cmd.copyBufferToBuffer(conv.y,0,joins[i],0,conv.y.size);
        // ORT can allocate a larger buffer than the volume tensor requires.
        cmd.copyBufferToBuffer(skip,0,joins[i],conv.y.size,joins[i].size-conv.y.size);
        x=joins[i];
      }
      layers[8].run(cmd,x);device.queue.submit([cmd.finish()]);
    }};
  } catch(e) {close();throw e;}
}
