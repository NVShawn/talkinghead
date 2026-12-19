// Generate the listening test with the actual browser worker, not Python inference.
// node browser/bench/voice-pilot.mjs <local origin> <output directory>
import puppeteer from 'puppeteer-core';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
const [origin,out]=process.argv.slice(2); if(!origin||!out)throw Error('Pass local origin and WAV output directory');
const b=await puppeteer.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
try{const p=await b.newPage();await p.goto(new URL('/browser/web/voice-review.html',origin).href);
  const rows=await p.evaluate(async()=>{
    const {LocalVoice,wave}=await import('./text-playback.js'),{loadPilotVoice}=await import('./pilot-voice.js');
    const pilot=await loadPilotVoice(),results=[];
    for(const [label,url] of [['base',new URL('./models/puck-base/voice.onnx',location.href).href],['student',pilot.modelURL]]){
      const voice=new LocalVoice();try{
        await voice.init({modelURL:url});
        for(const [i,text] of pilot.heldout.entries()){
          const t=performance.now(),pcm=await voice.synthesize(text);const ms=performance.now()-t;
          if(!pcm.length||!pcm.every(Number.isFinite)||!pcm.some(x=>Math.abs(x)>.005))throw Error('Invalid synthesis');
          const blob=wave(pcm,voice.sampleRate),data=await new Promise((yes,no)=>{const r=new FileReader();r.onload=()=>yes(r.result.split(',')[1]);r.onerror=no;r.readAsDataURL(blob);});
          results.push({name:`${label}-${i}`,text,sample_rate:voice.sampleRate,threads:voice.threads,audio_s:pcm.length/voice.sampleRate,ms,data});
        }
      }finally{voice.close();}
    }
    return results;
  });await mkdir(out,{recursive:true});
  for(const {data,name,...r} of rows){await writeFile(join(out,name+'.wav'),Buffer.from(data,'base64'));console.log(name,JSON.stringify(r));}
  await writeFile(join(out,'browser-trial.json'),JSON.stringify(rows.map(({data,...r})=>r),null,2)+'\n');
}finally{await b.close();}
