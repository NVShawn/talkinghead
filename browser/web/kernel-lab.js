import {runPass} from './lab-pass.js';
const el=id=>document.getElementById(id),status=s=>el('status').textContent=s;
const build=document.querySelector('meta[name="demo-build"]')?.content;
el('build').textContent=build||'not staged';
const storageKey='talkinghead-kernel-lab-tab-v1',sleep=ms=>new Promise(r=>setTimeout(r,ms));
let state={};try{const prior=JSON.parse(sessionStorage.getItem(storageKey));if(prior && typeof prior==='object' && !Array.isArray(prior))state=prior;}catch{}
const save=()=>sessionStorage.setItem(storageKey,JSON.stringify(state));
if(state.last)el('report').textContent=state.last;
let controller,wake;
function notify(){wake?.();}
function wait(ms){return new Promise(r=>{const timer=setTimeout(done,ms);function done(){clearTimeout(timer);wake=null;r();}wake=done;});}
function controls(){el('toggle').textContent=state.paused?'Resume testing':'Pause testing';el('tab').textContent=state.id||'not enrolled';}
el('toggle').onclick=()=>{state.paused=!state.paused;delete state.pauseReason;if(state.paused)controller?.abort();save();controls();notify();};
document.addEventListener('visibilitychange',()=>{if(document.hidden)controller?.abort();notify();});
window.addEventListener('pagehide',()=>controller?.abort());
async function post(op,body){
  const r=await fetch('/lab/'+op,{method:'POST',mode:'same-origin',credentials:'omit',referrerPolicy:'same-origin',redirect:'error',cache:'no-store',signal:AbortSignal.timeout(15000),
    headers:{'Content-Type':'application/json',...(state.token?{Authorization:'Bearer '+state.token}:{})},body:JSON.stringify({...body,id:state.id})});
  if(!r.ok){const e=Error(`Lab ${op}: HTTP ${r.status}`);e.status=r.status;e.refusal=r.headers.get('X-Lab-Refusal');throw e;}return r.json();
}
function empty(status,detail){return {status,detail,reference_ms:[],candidate_ms:[],diff:[]};}
async function loop(){
  if(!build)throw Error('Use the dedicated kernel lab URL, not the unstaged developer page.');
  try{save();}catch{throw Error('Session storage is required for this tab to stay enrolled across kernel revisions.');}
  if(!navigator.gpu)throw Error('WebGPU is unavailable on this device/origin.');
  const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No WebGPU adapter available.');
  let retry=1000;controls();
  for(;;){
    try{
      if(state.pending){
        const ack=await post('result',state.pending);
        state.last=`Job ${state.pending.job} · ${ack.accepted?'recorded':ack.state}\n`+JSON.stringify(state.pending.result,null,2);
        const failed=state.pending.result.status==='error';
        el('report').textContent=state.last;delete state.pending;save();
        if(failed){location.replace('/');return;} // discard a potentially lost device; never retry the claimed job
      }
      if(state.expires && Date.now()>=state.expires){state={paused:true,pauseReason:'Enrollment expired. Tap Resume testing to enroll again.'};save();controls();}
      if(state.paused||document.hidden){status(state.paused?(state.pauseReason||'Paused. No new tests will run.'):'Hidden. Tests paused until this tab is visible.');await wait(5000);continue;}
      if(!state.token){const info=adapter.info||{};const enrollment=await post('join',{gpu:{vendor:info.vendor||'unknown',architecture:info.architecture||'unknown'}});
        Object.assign(state,{id:enrollment.id,token:enrollment.token,expires:enrollment.expires});save();controls();}
      const next=await post('next',{build});retry=1000;
      if(next.build!==build){if(!/^[0-9a-f]{16}$/.test(next.build))throw Error('Invalid build ID');
        status('Loading new published kernels…');location.replace(`/${next.build}/web/kernel-lab.html`);return;}
      if(!next.job){status('Enrolled · waiting for a kernel pass');await wait(4000);continue;}
      const job=next.job;controller=new AbortController();const ctl=controller;
      if(state.paused||document.hidden)ctl.abort();
      const deadline=setTimeout(()=>ctl.abort(),Math.min(5*60*1000,Math.max(0,state.expires-Date.now())));
      let beating=false;
      const heartbeat=setInterval(async()=>{if(beating)return;beating=true;try{if((await post('beat',{job:job.id,build})).cancel)ctl.abort();}catch{/* lease is bounded even if disconnected */}finally{beating=false;}},5000);
      let result;
      try{result=await runPass(job.preset,ctl.signal,s=>status(`#${job.id} ${job.preset} · ${s}`));}
      catch(e){result=empty(ctl.signal.aborted?'aborted':'error',String(e.message||e).slice(0,240));}
      finally{clearTimeout(deadline);clearInterval(heartbeat);controller=null;}
      if(ctl.signal.aborted)result.status='aborted';
      state.pending={job:job.id,build,result};save();status('Reporting completed pass…');
      await sleep(1000); // no tight loop, including on fast devices
    }catch(e){
      if(e.status===400 && state.pending){delete state.pending;state.paused=true;state.pauseReason='Report rejected. Paused; no automatic rerun.';save();controls();continue;}
      if(e.status===403){const hint=e.refusal?.startsWith('origin-')?'Open the lab HTTPS root directly, then tap Resume testing.':'Tap Resume testing to enroll again.';
        state={paused:true,pauseReason:`${e.message} (${e.refusal||'refused'}). ${hint}`};save();controls();continue;}
      status(`${e.message||e} · retrying connection`);await wait(retry);retry=Math.min(15000,retry*2);
    }
  }
}
loop().catch(e=>{status(String(e.message||e));el('toggle').disabled=true;});
