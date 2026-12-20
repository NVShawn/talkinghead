// Run against a --demo-only --voice-pilot snapshot using Playwright's desktop WebKit.
import assert from 'node:assert/strict';
import {webkit} from 'playwright';
const url=process.argv[2]||'http://127.0.0.1:8802/browser/web/puck-sequential.html';
const browser=await webkit.launch();
try {
  const page=await browser.newPage();
  await page.addInitScript(()=>{
    const Native=Worker;window.voiceWorkers=0;
    window.Worker=class extends Native {
      constructor(url,opts){super(url,opts);if(String(url).includes('piper-worker')){this.voice=true;++window.voiceWorkers;}}
      terminate(){super.terminate();if(this.voice){--window.voiceWorkers;this.voice=false;}}
    };
  });
  let avatarLoads=0;
  await page.route('**/ort.webgpu.min.js',async route=>{
    const clean=await page.evaluate(()=>window.voiceWorkers===0 && document.querySelector('#metrics').textContent.includes('voice_complete'));
    if(!clean)return route.abort();++avatarLoads;await route.continue();
  });
  await page.goto(url);if(process.argv[3])await page.locator('#words').fill(process.argv[3]);await page.locator('#speak').click();
  await page.locator('#again').waitFor({timeout:180000});
  const metrics=await page.locator('#metrics').innerText();console.log(metrics);
  assert.equal(avatarLoads,1);assert.doesNotMatch(metrics,/stage_error|graphics_error/);
  if(metrics.includes('audio_only ')){
    const decision=JSON.parse(metrics.split('audio_only ')[1].split('\n')[0]);assert.ok(decision.fps>0 && decision.fps<2);
    assert.ok(await page.locator('#face').isHidden());assert.ok(await page.locator('#audio').isVisible());
    await page.locator('#again').click();await page.locator('#speak').click();await page.locator('#again').waitFor({timeout:60000});
    assert.match(await page.locator('#metrics').innerText(),/audio_only .*"cached":true/);assert.equal(avatarLoads,1);
    console.log('verified cached voice without avatar startup');
  }else{
  assert.match(metrics,/video_clip \{/);
  const total=JSON.parse(metrics.split('voice_complete ')[1].split('\n')[0]).clips;
  if(process.argv[3])assert.ok(total>1);
  const rows=()=>page.evaluate(()=>document.querySelector('#metrics').textContent.split('\n').filter(x=>x.startsWith('video_clip ')).map(x=>JSON.parse(x.slice(11))));
  // Mobile autoplay is optional. Advance manually if the browser paused at native controls.
  for(let i=1;i<total;i++){
    await page.evaluate(()=>{if(document.querySelector('#face').paused&&!document.querySelector('#next').hidden)document.querySelector('#next').click();});
    await page.waitForFunction(n=>document.querySelector('#metrics').textContent.includes(`video_clip {"clip":${n},`)||document.querySelector('#metrics').textContent.includes('stage_error'),i+1,{timeout:180000});
  }
  console.log(await page.locator('#metrics').innerText());assert.ok((await rows()).every(x=>x.seconds<=2 && x.decoded_range>12));assert.equal((await rows()).length,total);
  // Decode two real frames from the native player; a nonblank still poster is not motion.
  const changed=await page.locator('#face').evaluate(async v=>{
    v.pause();const c=document.createElement('canvas');c.width=c.height=96;const ctx=c.getContext('2d');
    const read=async t=>{await new Promise(ok=>{v.onseeked=ok;v.currentTime=t;});ctx.drawImage(v,0,0,96,96);return ctx.getImageData(0,0,96,96).data;};
    const a=await read(.01),b=await read(Math.min(v.duration-.02,.61));return a.some((x,i)=>Math.abs(x-b[i])>4);
  });assert.ok(changed,'decoded video frames must change');console.log('verified changing decoded video',await rows());
  await page.locator('#again').click();await page.waitForFunction(()=>!document.querySelector('#speak').disabled);
  assert.match((await page.locator('#metrics').innerText()).trim(),/^app \{[^\n]*"playback":"buffered-video"\}$/);
  }
} finally {await browser.close();}
