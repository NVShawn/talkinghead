import {wave} from './text-playback.js';

const FPS=5, BUFFER=2;
// Advance to the most recent ready image due according to the audio output clock.
export function takeDue(queue,slot) {
  let due;
  while(queue.length && queue[0].slot<=slot){due?.bitmap.close();due=queue.shift();}
  return due;
}

export async function playLive5(engine,voice,text,canvas,ctx,signal,onUpdate=()=>{}) {
  const submit=performance.now();
  await ctx.resume(); // called from the Play gesture, before synthesis
  const voiceStart=performance.now(),pcm=await voice.synthesize(text),ttsMs=performance.now()-voiceStart;
  signal.throwIfAborted();
  const track=await engine.prepareLive5(wave(pcm,voice.sampleRate),{signal}),prepared=performance.now();
  const queue=[];let source,raf,tailTimer,wake,producer,finish,stopped=false,failure;
  let rendered=0,presented=0,next=0,firstPaint,lastPaint,start,maxLate=0;
  const clock=()=>ctx.getOutputTimestamp?.().contextTime ?? ctx.currentTime;
  const slotNow=()=>Math.floor((clock()-start)*FPS);
  const cadence=()=>presented<2?0:(presented-1)*1000/(lastPaint-firstPaint);
  const notify=()=>{wake?.();wake=null;};
  const abort=()=>finish?.(signal.reason);
  try {
    const target=canvas.getContext('bitmaprenderer');
    if(!target)throw Error('Live playback requires an ImageBitmap rendering context.');
    while(next<Math.min(BUFFER,track.slots)){
      signal.throwIfAborted();queue.push({slot:next,bitmap:await track.render(next)});rendered++;next++;
    }
    signal.throwIfAborted();
    const preroll=rendered, prerollMs=performance.now()-prepared;
    source=ctx.createBufferSource();source.buffer=track.audio;source.connect(ctx.destination);
    const done=new Promise(resolve=>{finish=e=>{if(stopped)return;stopped=true;failure=e;notify();resolve();};});
    signal.addEventListener('abort',abort,{once:true});
    // The graph can finish before the last samples reach the output device. Let
    // the last pose have its slot, with a bounded fallback if rAF is suspended.
    source.onended=()=>{tailTimer=setTimeout(()=>finish(),Math.min(1000,Math.max(0,(start+track.audio.duration-clock())*1000)+40));};
    start=ctx.currentTime+0.03;source.start(start);
    function tick(){
      if(stopped)return;
      try {
        const frame=takeDue(queue,slotNow());
        if(frame){
          try {target.transferFromImageBitmap(frame.bitmap);} finally {frame.bitmap.close();}
          presented++;lastPaint=performance.now();firstPaint??=lastPaint;
          maxLate=Math.max(maxLate,1000*(clock()-start-frame.slot/FPS));notify();
          onUpdate({slot:frame.slot,presented,planned:track.slots,rendered,cadence:cadence()});
        }
        if(clock()>=start+track.audio.duration)finish();else raf=requestAnimationFrame(tick);
      } catch(e){finish(e);}
    }
    raf=requestAnimationFrame(tick);
    producer=(async()=>{
      while(!stopped && next<track.slots){
        if(queue.length>=BUFFER){await new Promise(resolve=>{wake=resolve;});continue;}
        // If compute falls behind, do not waste it on expired poses. Audio never slows down.
        const slot=Math.max(next,slotNow()+1);
        if(slot>=track.slots)break;
        const bitmap=await track.render(slot);rendered++;next=slot+1;
        if(stopped){bitmap.close();break;}queue.push({slot,bitmap});
      }
    })().catch(e=>finish(e));
    await done;
    if(failure)throw failure;
    return {target_fps:FPS,planned:track.slots,presented,skipped:track.slots-presented,preroll_frames:preroll,
      tts_ms:ttsMs,tts_threads:voice.threads,...track.timings,preroll_ms:prerollMs,
      cadence_fps:cadence(),audio_s:track.audio.duration,max_late_ms:maxLate,first_frame_ms:firstPaint==null?null:firstPaint-submit};
  } finally {
    stopped=true;clearTimeout(tailTimer);cancelAnimationFrame(raf);notify();signal.removeEventListener('abort',abort);
    if(source){source.onended=null;try {source.stop();}catch{}source.disconnect();}
    await producer;for(const f of queue)f.bitmap.close();track.close();
  }
}
