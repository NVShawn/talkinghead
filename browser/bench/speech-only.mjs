// Check the live page's cached slow-device route and real Puck WASM playback.
import assert from 'node:assert/strict';import {webkit} from 'playwright';
const root=process.argv[2]||'http://127.0.0.1:8803/browser/web/';const b=await webkit.launch();
try{
  const page=await b.newPage();await page.goto(new URL('speech-only.html',root).href);
  await page.evaluate(()=>{const build=document.querySelector('meta[name="demo-build"]').content;localStorage.setItem(`talkinghead-speech-gate:v1:${build}:low:${navigator.userAgent}`,'1.5');});
  let gpu=0;page.on('request',r=>{if(/ort\.webgpu|\/engine\.|\/py\/pkg\//.test(r.url()))gpu++;});
  await page.goto(new URL('text.html?live=auto&voice=puck-pilot&memory=low',root).href);await page.waitForURL('**/speech-only.html?**');
  assert.match(await page.locator('#why').innerText(),/1\.50 FPS/);assert.match(page.url(),/voice=puck-pilot/);
  await page.locator('#words').fill('This is only audio.');await page.locator('#speak').click();
  await page.waitForFunction(()=>document.querySelector('#player').duration>0,null,{timeout:60000});assert.equal(gpu,0);
  console.log('PASS: measured slow profile reached local Puck audio, no avatar resources requested');
}finally{await b.close();}
