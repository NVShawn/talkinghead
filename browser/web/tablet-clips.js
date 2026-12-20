// Preserve every Piper sample. Bound each independent *motion* plan, preferring
// quiet 25 Hz source-frame boundaries. Never split/re-synthesize the input text.
export function tabletClips(pcm,rate){
  if(!(pcm instanceof Float32Array) || !pcm.length || !Number.isInteger(rate) || rate<100)throw Error('Invalid synthesized audio');
  const hop=Math.round(rate/25),max=50*hop,clips=[];
  for(let from=0;from<pcm.length;){
    let end=pcm.length;
    if(end-from>max){
      let best=Infinity;
      for(let offset=30*hop;offset<=Math.min(max,pcm.length-from-15*hop);offset+=hop){
        const cut=from+offset;let energy=0;
        for(let j=cut-(hop>>1);j<Math.min(cut+(hop>>1),pcm.length);j++)energy+=pcm[j]*pcm[j];
        if(energy<=best){end=cut;best=energy;}
      }
    }
    if(end-from>max)throw Error('Cannot determine a bounded motion window');
    clips.push(pcm.subarray(from,end));from=end;
  }
  return clips;
}
