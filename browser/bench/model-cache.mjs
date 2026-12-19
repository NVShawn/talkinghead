// Cold visit and warm browser restart on a disposable profile. App/runtime URLs
// remain reachable, but the second visit must not fetch any model again.
import puppeteer from 'puppeteer-core';
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const url=process.argv[2] || 'http://127.0.0.1:8793/browser/web/text.html';
const profile=await mkdtemp(join(tmpdir(),'talkinghead-model-cache-'));
async function visit(warm){
  const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    userDataDir:profile,headless:true,args:[...(process.platform==='darwin'?['--use-angle=metal']:[]),
      ...(warm?['--host-resolver-rules=MAP huggingface.co ~NOTFOUND,MAP *.hf.co ~NOTFOUND']:[])]});
  try {
    const page=await browser.newPage();await page.setCacheEnabled(false);
    if(warm){const client=await page.createCDPSession();await client.send('Network.enable');
      await client.send('Network.setBlockedURLs',{urls:['*huggingface.co/*','*.hf.co/*','*/web/warp/*','*/web/decoder/manifest.json*','*/web/mixed/*.onnx*']});}
    await page.goto(url);
    await page.waitForFunction(()=>/^(Ready|Error:)/.test(document.querySelector('#status').textContent),{timeout:240000});
    const status=await page.$eval('#status',e=>e.textContent);assert.match(status,/^Ready/);
    const stats=await page.$eval('#metrics',e=>JSON.parse(e.textContent.split('\n').find(s=>s.startsWith('models ')).slice(7)).cache);
    console.log(warm?'restart':'cold',stats);return stats;
  } finally {await browser.close();}
}
try {
  const cold=await visit(false),warm=await visit(true);
  for(const k of ['avatar','speech']){
    assert.ok(cold[k].fetched >= (k==='avatar'?11:2));assert.equal(cold[k].notSaved,0);
    assert.equal(warm[k].fetched,0);assert.equal(warm[k].hits,cold[k].fetched);
    assert.equal(warm[k].localBytes,cold[k].fetchedBytes);
  }
  console.log('PASS: model bytes survived browser restart without a model fetch.');
} finally {await rm(profile,{recursive:true,force:true});}
