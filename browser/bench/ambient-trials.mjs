// node browser/bench/ambient-trials.mjs [demo-url] [output-directory]
import puppeteer from 'puppeteer-core';
import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
import {join} from 'node:path';
const [url='http://127.0.0.1:8793/browser/web/text.html?live=5',out]=process.argv.slice(2);
const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,
  args:[...(process.platform==='darwin'?['--use-angle=metal']:[]),...(process.env.DEMO_HOST_MAP?[`--host-resolver-rules=${process.env.DEMO_HOST_MAP}`]:[])]});
try {
  const page=await browser.newPage();page.on('pageerror',e=>console.error(e.message));await page.goto(url);
  async function finished(){
    await page.waitForFunction(()=>!document.querySelector('#blink').disabled || document.querySelector('#status').textContent.startsWith('Error:'),{timeout:240000});
    const state=await page.$eval('#status',e=>e.textContent);if(state.startsWith('Error:'))throw Error(state);
  }
  await finished();
  console.log(await page.evaluate(async()=>({origin:location.origin,secure:isSecureContext,isolated:crossOriginIsolated,gpu:(await navigator.gpu.requestAdapter()).info.vendor})));
  await page.setOfflineMode(true);
  // Check the actual Pyodide plan on the registered portrait before its first encode.
  await page.evaluate(async()=>{
    const {Engine}=await import(new URL('engine.js',location.href));const original=Engine.prototype.ambient;
    Engine.prototype.ambient=async function(mode,opts){
      const a=this.avatar.ambient(mode,4,1,25),b=this.avatar.ambient(mode,4,1,50);
      if(a.n!==100 || b.n!==200 || !a.neutral[0] || !a.neutral[99] || !b.neutral[199])throw Error('Invalid loop endpoints');
      for(const k of ['kp_s','kp_d'])if(!a[k].every((v,i)=>v===b[k][Math.floor(i/63)*126+i%63]))throw Error('50 Hz lost a native pose');
      return original.call(this,mode,opts);
    };
  });
  const links={};
  for(const mode of ['blink','idle','blink','idle']){
    const fps=mode==='blink'?25:50;
    await page.select('#loop-fps',String(fps));await page.click('#'+mode);await finished();
    await page.waitForFunction(()=>{const v=document.querySelector('#screen');return !v.hidden && !v.paused && v.currentTime>0 && v.loop && v.videoWidth>0;},{timeout:10000});
    const metrics=await page.$eval('#metrics',e=>JSON.parse(e.textContent.trim().split('\n').at(-1).slice(5)));
    const video=await page.$eval('#screen',v=>({url:v.src,duration:v.duration}));
    assert.equal(metrics.mode,mode);assert.equal(metrics.playback_fps,fps);assert.ok(Math.abs(video.duration-4)<.05);
    if(links[mode]) {assert.equal(links[mode],video.url);assert.equal(metrics.cached,true);}
    else {
      assert.equal(metrics.frames,4*fps);assert.ok(metrics.neural_frames>1);links[mode]=video.url;
      if(out){const data=await page.evaluate(async url=>{
        const blob=await(await fetch(url)).blob();return new Promise((resolve,reject)=>{const f=new FileReader();f.onload=()=>resolve(f.result.split(',')[1]);f.onerror=reject;f.readAsDataURL(blob);});
      },video.url);await writeFile(join(out,mode+'.mp4'),Buffer.from(data,'base64'));}
    }
    console.log(metrics);
  }
  // Speaking must take over the display, and the selected loop must resume afterwards.
  await page.$eval('#words',e=>{e.value='Hello!';});await page.click('#speak');
  await page.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Playing idle') && !document.querySelector('#speak').disabled,{timeout:120000});
  assert.equal(await page.$eval('#screen',v=>v.src),links.idle);
  await page.click('#loop-off');await page.waitForFunction(()=>!document.querySelector('#screen').loop);
  // Cancel preparation of a different, uncached mode/rate and regain the controls.
  await page.select('#loop-fps','50');await page.click('#blink');await page.click('#stop');await finished();
  assert.equal(await page.$eval('#status',e=>e.textContent),'Ready — stopped.');
  await (await page.$('#photo')).uploadFile('examples/faces/face04.jpg');await finished();
  await page.select('#loop-fps','25');await page.click('#blink');await finished();
  assert.notEqual(await page.$eval('#screen',v=>v.src),links.blink);
  const rebuilt=await page.$eval('#metrics',e=>JSON.parse(e.textContent.trim().split('\n').at(-1).slice(5)));
  assert.ok(rebuilt.neural_frames>0 && !rebuilt.cached);
  console.log('PASS: offline generation, 25/50 Hz pose parity, reuse, speech handoff, cancellation and portrait invalidation.');
} finally {await browser.close();}
