// Exercise the real user-facing selector, persistent profile, and subsequent speech.
// node browser/bench/gpu-choice.mjs [url]; DEMO_HOST_MAP is optional for tailnet DNS.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';
const b=await puppeteer.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,
  args:[...(process.platform==='darwin'?['--use-angle=metal']:[]),...(process.env.DEMO_HOST_MAP?[`--host-resolver-rules=${process.env.DEMO_HOST_MAP}`]:[])]});
try {
  const page=await b.newPage();await page.goto(process.argv[2]||'http://127.0.0.1:8793/browser/web/text.html?live=auto');
  async function ready(){await page.waitForFunction(()=>!document.querySelector('#benchmark').disabled || document.querySelector('#status').textContent.startsWith('Error:'),{timeout:240000});
    if(await page.$eval('#benchmark',e=>e.disabled))throw Error(await page.$eval('#status',e=>e.textContent));}
  await ready();
  if(process.env.TEST_LAZY_BUILD==='1'){
    // Exercise cold candidate construction even on an Apple machine that normally
    // preloads both. Seed an ORT-only choice in this disposable test profile.
    await page.click('#benchmark');await ready();
    await page.evaluate(()=>{const k=Object.keys(localStorage).find(k=>k.startsWith('talkinghead-gpu-profile:'));
      if(!k)throw Error('No generated profile');localStorage.setItem(k,JSON.stringify({warp:'ort',decoder:'ort'}));});
    await page.reload();await ready();assert.match(await page.$eval('#gpu-report',e=>e.textContent),/Saved selection: warp ort · decoder ort/);
  }
  await page.click('#benchmark');await page.click('#bench-cancel');await ready();
  assert.match(await page.$eval('#gpu-report',e=>e.textContent),/Cancelled/);
  await page.click('#benchmark');await ready();
  const metric=key=>page.$eval('#metrics',(e,k)=>JSON.parse(e.textContent.trim().split('\n').findLast(l=>l.startsWith(k+' ')).slice(k.length+1)),key);
  const report=await metric('gpu_benchmark');console.log(JSON.stringify(report));assert.ok(report.saved);
  for(const s of ['warp','decoder']){const r=report[s];assert.ok(r.reference_ms>0);if(r.selected==='tiled-fp32')assert.ok(r.verified_poses>=3 && r.candidate_ms<r.reference_ms);}
  await page.reload();await ready();const summary=await page.$eval('#gpu-report',e=>e.textContent);assert.ok(summary.includes(`Saved selection: warp ${report.warp.selected} · decoder ${report.decoder.selected}`));
  await page.$eval('#words',e=>{e.value='Good morning. This is a local GPU test.';});await page.click('#speak');await ready();
  const live=await metric('live');assert.equal(live.warp_backend,report.warp.selected);assert.equal(live.decoder_backend,report.decoder.selected);assert.ok(live.presented>0);
  console.log(JSON.stringify(live));await Promise.all([page.waitForNavigation(),page.click('#forget-gpu')]);await ready();
  assert.ok(await page.$eval('#forget-gpu',e=>e.disabled));console.log('PASS: cancel, measure, apply, reload, render and forget');
}finally{await b.close();}
