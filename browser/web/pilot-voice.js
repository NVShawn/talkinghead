// Optional authoring artifact. A clean checkout has no pilot weights or reference audio.
export async function loadPilotVoice(){
  const base=new URL('./voice-pilot/',import.meta.url);
  const r=await fetch(new URL('manifest.json',base),{cache:'no-cache'});
  if(!r.ok)throw Error('Puck pilot package is not installed on this host.');
  const m=await r.json();
  if(m.version!==1 || m.character!=='puck' || !/^[a-f0-9]{64}$/.test(m.revision) || !Array.isArray(m.heldout) || m.heldout.length!==3 || !m.heldout.every(t=>typeof t==='string'))throw Error('Invalid voice pilot manifest');
  const assets=new URL(m.revision+'/',base);
  return {modelURL:new URL('voice.onnx',assets).href,assets,heldout:m.heldout,hasReference:m.has_reference_audio===true};
}
