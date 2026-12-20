// Only use with immutable/versioned URLs. Key by the requested URL, not a CDN's
// temporary redirect. Keep existing cache names to reuse previously downloaded weights.
export const AVATAR_CACHE='ampixa-talkinghead-4e02c98';
export class ModelCache {
  constructor(name) {
    this.name=name;
    this.stats={hits:0,localBytes:0,fetched:0,fetchedBytes:0,notSaved:0};
  }
  async bytes(url,{read=r=>r.arrayBuffer(),onHit,check}={}) {
    let cache,cachedBytes;
    try {
      this.opening ??= Promise.resolve().then(()=>globalThis.caches.open(this.name));
      cache=await this.opening;
      const hit=await cache.match(url);
      if(hit?.ok){
        const bytes=await hit.arrayBuffer();
        if(check) await check(bytes);
        cachedBytes=bytes;
      }
    } catch(e){console.warn('Model cache read unavailable; trying network.',e);}
    if(cachedBytes){this.stats.hits++;this.stats.localBytes+=cachedBytes.byteLength;onHit?.();return cachedBytes;}
    const response=await fetch(url);
    if(!response.ok || response.status===206) throw Error(`Could not download ${url}: HTTP ${response.status}`);
    const bytes=await read(response); // never store a partial/failed read
    if(check) await check(bytes);
    this.stats.fetched++;this.stats.fetchedBytes+=bytes.byteLength;
    if(cache){
      try {await cache.put(url,new Response(bytes));return bytes;}
      catch(e){console.warn('Could not save model for the next visit.',e);}
    }
    this.stats.notSaved++;return bytes;
  }
}

// These small graph partitions/metadata are shipped alongside the JS, not at
// pinned Hugging Face URLs. Change their cache keys whenever their contents change.
export const graphVersions={
  'example/face06.npz':'58b6eb6e4bf9aeda39e1439097744e201efa7b9fd60390ca5e176e41ff2fbc30',
  'warp/head.onnx':'719b2dce299f0ee97d35e8fc45eecf2aa8438f7aaee8a1f4853d97a8817ce5d1',
  'warp/tail.onnx':'f3eba409b8d6c1b97d908a7e9480363e2ce1b4ee03efbda1c21d94301cc2f59e',
  'warp/manifest.json':'3cc95c4930e55edaf615bc92a7720058556e68ac32be211e3b4449bda6fab6dc',
  'decoder/manifest.json':'d884a7abae3eb00587ff952430707cfd7cbce121ec8ad2edc10fc7fba907a5e3',
  'mixed/decoder-fp16.onnx':'62546c34bafdbabd0680d16007449b3647f1e122b6502335e36335b72b19370b',
};
export async function graphBytes(path,base,cache=new ModelCache(AVATAR_CACHE)) {
  const digest=graphVersions[path];if(!digest) throw Error(`Unknown graph asset ${path}`);
  const url=new URL(path,base);url.searchParams.set('v',digest);
  return cache.bytes(url.href,{async check(bytes){
    const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
    if(sha!==digest)throw Error(`Graph asset revision mismatch: ${path}`);
  }});
}
