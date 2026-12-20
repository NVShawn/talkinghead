// Measure full portrait rendering, not a decoder benchmark or the video's encoded FPS.
export const MIN_SPEECH_FPS=2;
export function classifyFrames(times){
  if(times.length!==3 || times.some(ms=>!Number.isFinite(ms)||ms<=0))throw Error('Invalid frame timing');
  const median=[...times].sort((a,b)=>a-b)[1];return {fps:1000/median,audioOnly:median>1000/MIN_SPEECH_FPS};
}
// Bump only when the renderer/models or qualification workload materially change.
export const SPEECH_RENDER_REVISION='fp32-portrait-v1';
export function speechGate(profile,revision=SPEECH_RENDER_REVISION,agent=navigator.userAgent){
  const key=`talkinghead-speech-gate:v2:${revision}:${profile}:${agent}`,pending=key+':pending';
  const legacy=`talkinghead-speech-gate:v1:997c3e47a29ae068:${profile}:${agent}`;
  let memory=null,inflight;
  const read=(store,k)=>{try{return globalThis[store].getItem(k);}catch{return null;}};
  const set=(store,k,v)=>{try{if(v===null)globalThis[store].removeItem(k);else globalThis[store].setItem(k,v);}catch{}};
  const valid=n=>Number.isFinite(n)&&n>0;
  const save=fps=>{memory=fps;set('localStorage',key,String(fps));if(Number(read('localStorage',key))!==fps)set('sessionStorage',key,String(fps));else set('sessionStorage',key,null);};
  function measured(){
    let fps=[Number(read('localStorage',key)),Number(read('sessionStorage',key)),memory].find(valid);
    if(!fps && revision===SPEECH_RENDER_REVISION){const old=Number(read('localStorage',legacy));
      if(valid(old)&&old<MIN_SPEECH_FPS){save(old);fps=old;set('localStorage',legacy,null);}}
    return fps?{fps,audioOnly:fps<MIN_SPEECH_FPS,reason:'measured',cached:true}:null;
  }
  return {
    cached(){return measured() || (read('sessionStorage',pending)==='pending'?{audioOnly:true,reason:'interrupted'}:null);},
    begin(){if(!measured())set('sessionStorage',pending,'pending');},
    finish(){set('sessionStorage',pending,null);},
    reset(){memory=null;set('localStorage',key,null);set('sessionStorage',key,null);set('localStorage',legacy,null);this.finish();},
    async measure(engine){const prior=measured();if(prior)return prior;
      return inflight??=(async()=>{try{const result=classifyFrames(await engine.timeSpeechFrames());save(result.fps);
        return {...result,reason:'measured',cached:false};}finally{this.finish();}})().finally(()=>{inflight=null;});},
  };
}
export function audioReason(d){return d.reason==='measured'?`Measured ${d.fps.toFixed(2)} FPS (below 2 FPS).`:d.reason==='slow'?'Measured below 2 FPS.':d.reason==='interrupted'?'The last graphics check did not finish.':'Graphics unavailable.';}
