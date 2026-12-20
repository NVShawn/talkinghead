import {wave} from './text-playback.js';
import {LiveRate,nextLiveFrame} from './live-rate.js';

const BUFFER=2, history=new WeakMap(); // a registered portrait's source tensor, never a GPU-name heuristic
export function takeDue(queue,time){
  let due;
  while(queue.length && queue[0].at<=time){due?.bitmap.close();due=queue.shift();}
  return due;
}

export async function playLive(engine,voice,text,canvas,ctx,signal,onUpdate=()=>{},mode='auto'){
  const submit=performance.now();
  await ctx.resume();
  const voiceStart=performance.now(),pcm=await voice.synthesize(text),ttsMs=performance.now()-voiceStart;
  signal.throwIfAborted();
  const track=await engine.prepareLive(wave(pcm,voice.sampleRate),{signal,mode}),prepared=performance.now();
  const auto=mode==='auto';
  const prior=auto && history.get(engine.fS);
  const rate=prior && prior.epoch===engine.kernelEpoch ? prior.rate : new LiveRate();
  if(auto && !rate.samples.length && engine.speechFPS>0)rate.observe(1000/engine.speechFPS);
  if(auto)history.set(engine.fS,{epoch:engine.kernelEpoch,rate});
  const targetFPS=()=>auto?rate.fps:5;
  const queue=[];let source,raf,tailTimer,wake,producer,finish,stopped=false,failure;
  let rendered=0,presented=0,firstPaint,lastPaint,start,maxLate=0,probes=0;
  let minRate=Infinity,maxRate=0,last={at:0,pose:0};
  const clock=()=>ctx.getOutputTimestamp?.().contextTime ?? ctx.currentTime;
  const cadence=()=>presented<2?0:(presented-1)*1000/(lastPaint-firstPaint);
  const notify=()=>{wake?.();wake=null;};
  const abort=()=>finish?.(signal.reason);
  const draw=async(frame,measure=true)=>{
    const begin=performance.now(),bitmap=await track.render(frame.pose);
    if(measure)rate.observe(performance.now()-begin);
    return {...frame,bitmap};
  };
  const enqueue=frame=>{queue.push(frame);last={at:frame.at,pose:frame.pose};rendered++;};
  const noteRate=()=>{minRate=Math.min(minRate,targetFPS());maxRate=Math.max(maxRate,targetFPS());};
  try {
    const target=canvas.getContext('bitmaprenderer');
    if(!target)throw Error('Live playback requires an ImageBitmap rendering context.');
    if(auto)engine.status?.('Preparing live frames…');
    signal.throwIfAborted();enqueue(await draw(last,false)); // cold qualification is not sustainable render time
    signal.throwIfAborted();
    let second=nextLiveFrame(mode,rate,last,-Infinity,track);
    if(second && auto && !rate.samples.length){
      // Probe at the ceiling on the first utterance. Reuse it if it is the right
      // pose; otherwise render the pose that belongs at the measured deadline.
      const probe=await draw(second);second=nextLiveFrame(mode,rate,last,-Infinity,track);
      if(second?.pose===probe.pose){enqueue({...probe,at:second.at});second=null;}
      else{probe.bitmap.close();probes++;}
    }
    if(second){signal.throwIfAborted();enqueue(await draw(second));}
    signal.throwIfAborted();noteRate();
    const preroll=rendered,prerollMs=performance.now()-prepared;
    source=ctx.createBufferSource();source.buffer=track.audio;source.connect(ctx.destination);
    const done=new Promise(resolve=>{finish=e=>{if(stopped)return;stopped=true;failure=e;notify();resolve();};});
    signal.addEventListener('abort',abort,{once:true});
    source.onended=()=>{tailTimer=setTimeout(()=>finish(),Math.min(1000,Math.max(0,(start+track.audio.duration-clock())*1000)+40));};
    start=ctx.currentTime+0.03;source.start(start);
    function tick(){
      if(stopped)return;
      try {
        const frame=takeDue(queue,clock()-start);
        if(frame){
          try {target.transferFromImageBitmap(frame.bitmap);} finally {frame.bitmap.close();}
          presented++;lastPaint=performance.now();firstPaint??=lastPaint;
          maxLate=Math.max(maxLate,1000*(clock()-start-frame.at));notify();
          onUpdate({presented,cadence:cadence(),target:targetFPS(),renderP90:rate.p90});
        }
        if(clock()>=start+track.audio.duration)finish();else raf=requestAnimationFrame(tick);
      }catch(e){finish(e);}
    }
    raf=requestAnimationFrame(tick);
    producer=(async()=>{
      while(!stopped){
        if(queue.length>=BUFFER){await new Promise(resolve=>{wake=resolve;});continue;}
        const frame=nextLiveFrame(mode,rate,last,clock()-start,track);if(!frame)break;
        const ready=await draw(frame);
        if(stopped){ready.bitmap.close();break;}enqueue(ready);noteRate();
      }
    })().catch(e=>finish(e));
    await done;if(failure)throw failure;
    const planned=auto?rendered:track.slots;
    return {mode,...engine.renderBackends,target_fps:targetFPS(),min_target_fps:minRate,max_target_fps:maxRate,render_p90_ms:rate.p90,
      source_poses:track.slots,planned,rendered,presented,skipped:planned-presented,preroll_frames:preroll,discarded_probes:probes,
      tts_ms:ttsMs,tts_threads:voice.threads,...track.timings,preroll_ms:prerollMs,
      cadence_fps:cadence(),audio_s:track.audio.duration,max_late_ms:maxLate,first_frame_ms:firstPaint==null?null:firstPaint-submit};
  } finally {
    stopped=true;clearTimeout(tailTimer);cancelAnimationFrame(raf);notify();signal.removeEventListener('abort',abort);
    if(source){source.onended=null;try {source.stop();}catch{}source.disconnect();}
    await producer;for(const f of queue)f.bitmap.close();await track.close();
  }
}

export const playLive5=(engine,voice,text,canvas,ctx,signal,onUpdate)=>playLive(engine,voice,text,canvas,ctx,signal,onUpdate,'fixed5');
