// Desktop Chrome fast-path integration: a fresh visit measures, the next renders
// speech with the saved speed even with the qualification method disabled.
import assert from 'node:assert/strict';import {chromium} from 'playwright';
const url=process.argv[2]||'http://127.0.0.1:8803/browser/web/text.html?live=auto';
const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
try{
  const page=await browser.newPage();
  for(const cached of [false,true]){
    if(cached)await page.route(/\/engine\.[\da-f]+\.js$/,async route=>{const r=await route.fetch(),s=await r.text(),name='async timeSpeechFrames(){';assert.ok(s.includes(name));await route.fulfill({response:r,body:s.replace(name,name+"throw Error('Unexpected benchmark');")});});
    await page.goto(url);await page.locator('#speak:enabled').waitFor({timeout:180000});
    const metrics=await page.locator('#metrics').innerText(),d=JSON.parse(metrics.split('render_speed ')[1].split('\n')[0]);assert.ok(!d.audioOnly && d.cached===cached);console.log(d);
  }
  await page.locator('#words').fill('Hello again.');await page.locator('#speak').click();
  await page.waitForFunction(()=>document.querySelector('#metrics').textContent.includes('live {'),null,{timeout:120000});
  const r=JSON.parse((await page.locator('#metrics').innerText()).split('live ')[1].split('\n')[0]);assert.ok(r.presented>0);assert.equal(r.discarded_probes,0);console.log('PASS: cached video renders without a qualification or discarded cadence probe');
}finally{await browser.close();}
