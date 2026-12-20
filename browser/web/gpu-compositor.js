// Compose directly from ORT's GPU buffer into a canvas VideoFrame. Source pixels outside
// the registered face are never sampled from a generated pose. All coordinates are in pixels.
const SIZE = 512, PADDED = SIZE + 2;

export function packMaps({roi:[x0,x1,y0,y1], map1, map2, mask}) {
  const data = new Uint32Array((x1-x0)*(y1-y0)*2), f32 = new Float32Array(data.buffer);
  // OpenCV BORDER_CONSTANT: all positions beyond the 1px apron yield black.
  const coord = (s, frac) => Math.min(513*32, Math.max(0,(s+1)*32+frac));
  for (let i=0; i<mask.length; i++) {
    const f = map2[i];
    data[2*i] = coord(map1[2*i], f&31) | (coord(map1[2*i+1], f>>5)<<16);
    f32[2*i+1] = mask[i];
  }
  return data;
}

const common = `
struct Params { layers: vec4u, weights: vec4f, origin: vec2i };
@group(0) @binding(0) var photo: texture_2d<f32>;
@group(0) @binding(1) var maps: texture_2d<u32>;
@group(0) @binding(2) var<uniform> p: Params;
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u))*2.-1., 0., 1.);
}
@fragment fn fs(@builtin(position) pos:vec4f) -> @location(0) vec4f {
  let xy = vec2i(pos.xy); let q = xy - p.origin; let base = textureLoad(photo,xy,0);
  if (any(q < vec2i(0)) || any(q >= vec2i(textureDimensions(maps)))) { return base; }
  let m = textureLoad(maps,q,0).xy; let mask = bitcast<f32>(m.y);
  if (mask == 0.) { return base; }
  let coord = vec2f(vec2u(m.x & 65535u, m.x >> 16u))/32.;
  return vec4f(floor(clamp(mix(base.rgb, face(coord), mask),vec3f(0),vec3f(1))*255.)/255., 1.);
}`;
const planar = `
@group(0) @binding(3) var<storage,read> img: array<f32>;
fn pixel(xy:vec2i) -> vec3f {
  if (any(xy<vec2i(0)) || any(xy>=vec2i(512))) { return vec3f(0); }
  let k = xy.y*512+xy.x;
  return clamp(vec3f(img[k],img[k+262144],img[k+524288]),vec3f(0),vec3f(1));
}`;
const exact = planar + `
fn face(coord:vec2f) -> vec3f {
  let q = vec2i(coord)-1; let a = fract(coord);
  return mix(mix(pixel(q),pixel(q+vec2i(1,0)),a.x),mix(pixel(q+vec2i(0,1)),pixel(q+vec2i(1)),a.x),a.y);
}`;
const blend = `
@group(0) @binding(3) var poses: texture_2d_array<f32>;
@group(0) @binding(4) var linearSampler: sampler;
fn face(coord:vec2f) -> vec3f {
  let uv = (coord+.5)/514.;
  return textureSampleLevel(poses,linearSampler,uv,p.layers.x,0.).rgb*p.weights.x
       + textureSampleLevel(poses,linearSampler,uv,p.layers.y,0.).rgb*p.weights.y
       + textureSampleLevel(poses,linearSampler,uv,p.layers.z,0.).rgb*p.weights.z;
}`;
const pack = planar + `
@group(0) @binding(0) var layer: texture_storage_2d<rgba8unorm,write>;
@compute @workgroup_size(8,8) fn cs(@builtin(global_invocation_id) gid:vec3u) {
  if (any(gid.xy >= vec2u(514))) { return; }
  textureStore(layer,gid.xy,vec4f(pixel(vec2i(gid.xy)-1),1));
}`;

export async function createCompositor(device, rgba, W, H, maps, count, readback=false) {
  const canvas = readback ? null : new OffscreenCanvas(W,H), ctx = canvas?.getContext('webgpu');
  const format = readback?'rgba8unorm':navigator.gpu.getPreferredCanvasFormat(), resources = [];
  const own = r => { resources.push(r); return r; };
  const close = () => { ctx?.unconfigure(); for (const r of resources) r.destroy(); };
  try {
    ctx?.configure({device,format,alphaMode:'opaque'});
    // Native video on tablets: encode completed RGBA bytes, not a canvas surface
    // whose drawable may be replaced before the media encoder consumes it.
    const stride=Math.ceil(W*4/256)*256;
    const surface=readback && own(device.createTexture({size:[W,H],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC}));
    const staging=readback && own(device.createBuffer({size:stride*H,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}));
    const module = device.createShaderModule({code:common+(count ? blend : exact)});
    const pipeline = await device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vs'},
      fragment:{module,entryPoint:'fs',targets:[{format}]},primitive:{topology:'triangle-list'}});
    const upload = (format, w, h, data, stride) => {
      const tex = own(device.createTexture({size:[w,h],format,usage:GPUTextureUsage.COPY_DST|GPUTextureUsage.TEXTURE_BINDING}));
      device.queue.writeTexture({texture:tex},data,{bytesPerRow:w*stride},[w,h]); return tex.createView();
    };
    const [x0,x1,y0,y1] = maps.roi;
    const base = upload('rgba8unorm',W,H,rgba,4), lut = upload('rg32uint',x1-x0,y1-y0,packMaps(maps),8);
    const uniform = own(device.createBuffer({size:48,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}));
    const bytes = new ArrayBuffer(48), ids = new Uint32Array(bytes,0,3), mix = new Float32Array(bytes,16,3);
    new Int32Array(bytes,32,2).set([x0,y0]); device.queue.writeBuffer(uniform,0,bytes);
    const bind = (...extra) => device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries:[base,lut,{buffer:uniform},...extra].map((resource,binding)=>({binding,resource}))});
    let atlas, group, packer;
    if (count) {
      atlas = own(device.createTexture({format:'rgba8unorm',size:[PADDED,PADDED,count],usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING}));
      group = bind(atlas.createView({dimension:'2d-array'}),device.createSampler({minFilter:'linear',magFilter:'linear'}));
      packer = await device.createComputePipelineAsync({layout:'auto',compute:{module:device.createShaderModule({code:pack}),entryPoint:'cs'}});
    }
    function draw(bindGroup, init) {
      const cmd = device.createCommandEncoder(), pass = cmd.beginRenderPass({colorAttachments:[{
        view:(surface||ctx.getCurrentTexture()).createView(),loadOp:'clear',clearValue:[0,0,0,1],storeOp:'store'}]});
      pass.setPipeline(pipeline); pass.setBindGroup(0,bindGroup); pass.draw(3); pass.end();
      if(surface)cmd.copyTextureToBuffer({texture:surface},{buffer:staging,bytesPerRow:stride},[W,H]);
      device.queue.submit([cmd.finish()]);
      if (init) return new VideoFrame(canvas,init);
    }
    function atlasDraw(poses,i,init) {
      ids.set(poses.layers.subarray(3*i,3*i+3)); mix.set(poses.weights.subarray(3*i,3*i+3));
      device.queue.writeBuffer(uniform,0,bytes);
      return draw(group,init);
    }
    return {close, store(img,z) {
      const view = atlas.createView({dimension:'2d',baseArrayLayer:z,arrayLayerCount:1});
      const bg = device.createBindGroup({layout:packer.getBindGroupLayout(0),entries:[{binding:0,resource:view},{binding:3,resource:{buffer:img.gpuBuffer}}]});
      const cmd = device.createCommandEncoder(), pass = cmd.beginComputePass();
      pass.setPipeline(packer); pass.setBindGroup(0,bg); pass.dispatchWorkgroups(Math.ceil(PADDED/8),Math.ceil(PADDED/8)); pass.end(); device.queue.submit([cmd.finish()]);
    }, neuralFrame(img,init) { return draw(bind({buffer:img.gpuBuffer}),init); },
    async readbackFrame(img,init) {
      draw(bind({buffer:img.gpuBuffer}));await staging.mapAsync(GPUMapMode.READ);
      try{return new VideoFrame(new Uint8Array(staging.getMappedRange()),{...init,format:'RGBA',codedWidth:W,codedHeight:H,layout:[{offset:0,stride}]});}
      finally{staging.unmap();}
    },
    neuralBitmap(img) { draw(bind({buffer:img.gpuBuffer})); return canvas.transferToImageBitmap(); }, atlasFrame: atlasDraw, presentAtlas(poses,i,target) {
      atlasDraw(poses,i);
      target.transferFromImageBitmap(canvas.transferToImageBitmap());
    }};
  } catch (e) { close(); throw e; }
}
