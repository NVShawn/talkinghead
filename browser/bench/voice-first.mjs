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
  await page.goto(url);await page.locator('#speak').click();
  await page.locator('#again').waitFor({timeout:180000});
  const metrics=await page.locator('#metrics').innerText();console.log(metrics);
  assert.equal(avatarLoads,1);assert.match(metrics,/live \{[^\n]*"presented":[1-9]/);
  await page.locator('#again').click();await page.waitForFunction(()=>!document.querySelector('#speak').disabled);
  assert.match((await page.locator('#metrics').innerText()).trim(),/^app \{[^\n]*"planner":"async"\}$/);
} finally {await browser.close();}
