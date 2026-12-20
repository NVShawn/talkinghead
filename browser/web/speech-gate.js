// Measure full portrait rendering, not a decoder benchmark or the video's encoded FPS.
export const MIN_SPEECH_FPS=2;
export function classifyFrames(times){
  if(times.length!==3 || times.some(ms=>!Number.isFinite(ms)||ms<=0))throw Error('Invalid frame timing');
  const median=[...times].sort((a,b)=>a-b)[1];return {fps:1000/median,audioOnly:median>1000/MIN_SPEECH_FPS};
}
export function speechGate(profile,build=document.querySelector('meta[name="demo-build"]')?.content||'checkout',agent=navigator.userAgent){
  const key=`talkinghead-speech-gate:v1:${build}:${profile}:${agent}`;
  const read=(store,k)=>{try{return globalThis[store].getItem(k);}catch{return null;}};
  const set=(store,k,v)=>{try{if(v===null)globalThis[store].removeItem(k);else globalThis[store].setItem(k,v);}catch{}};
  return {
    cached(){const fps=Number(read('localStorage',key));if(fps>0 && fps<MIN_SPEECH_FPS)return {audioOnly:true,fps,reason:'measured',cached:true};
      if(read('sessionStorage',key)==='pending')return {audioOnly:true,reason:'interrupted'};return null;},
    begin(){set('sessionStorage',key,'pending');},
    finish(){set('sessionStorage',key,null);},
    reset(){set('localStorage',key,null);this.finish();},
    async measure(engine){try{const result=classifyFrames(await engine.timeSpeechFrames());
      set('localStorage',key,result.audioOnly?String(result.fps):null);return {...result,reason:'measured',cached:false};
    }finally{this.finish();}},
  };
}
export function audioReason(d){return d.reason==='measured'?`Measured ${d.fps.toFixed(2)} FPS (below 2 FPS).`:d.reason==='slow'?'Measured below 2 FPS.':d.reason==='interrupted'?'The last graphics check did not finish.':'Graphics unavailable.';}
