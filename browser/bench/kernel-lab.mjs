// Integration smoke: open a tab once; all subsequent jobs are submitted via the host CLI.
// LAB_STATE must refer to the state directory of the lab being tested.
import puppeteer from 'puppeteer-core';
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';
const url=process.argv[2]||'http://127.0.0.1:8804/',cli=(...args)=>JSON.parse(execFileSync('python3',['browser/scripts/kernel_lab.py',...(process.env.LAB_STATE?['--state',process.env.LAB_STATE]:[]),...args],{encoding:'utf8'}));
const b=await puppeteer.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:[...(process.platform==='darwin'?['--use-angle=metal']:[]),...(process.env.DEMO_HOST_MAP?[`--host-resolver-rules=${process.env.DEMO_HOST_MAP}`]:[])]});
try{
  const page=await b.newPage();page.on('pageerror',e=>console.error(e.message));await page.goto(url);
  await page.waitForFunction(()=>/^[a-f0-9]{12}$/.test(document.querySelector('#tab').textContent));
  const id=await page.$eval('#tab',e=>e.textContent);console.log('enrolled',id);
  async function complete(job){const end=Date.now()+240000;while(Date.now()<end){const results=cli('results','--job',String(job));
    if(results[0]?.result){const r=results[0];console.log(r.id,r.build,r.preset,JSON.stringify(r.result));assert.equal(r.state,'ok');return r;}
    await new Promise(r=>setTimeout(r,1500));}throw Error('timed out waiting for '+job);}
  await complete(cli('results','--device',id)[0].id);
  if(process.env.LAB_REPUBLISH==='1'){
    // Test-only: the parent manages publishing a changed staged build now.
    const old=new URL(page.url()).pathname;await page.waitForFunction(p=>location.pathname!==p,{timeout:90000},old);
    await page.waitForFunction(id=>document.querySelector('#tab')?.textContent===id,{},id);
  }
  const presets=['decoder:fc','decoder-split:middle0','warp'];
  if(process.env.LAB_SWEEP==='1')presets.push('decoder:middle5','decoder:up0','decoder:up1','decoder-split','warp-p2q4','warp-p4q8');
  const jobs=cli('queue',id,...presets);for(const j of jobs)await complete(j);
  await page.click('#toggle');const [paused]=cli('queue',id,'decoder');await new Promise(r=>setTimeout(r,5500));
  assert.equal(cli('results','--job',String(paused))[0].state,'queued');execFileSync('python3',['browser/scripts/kernel_lab.py',...(process.env.LAB_STATE?['--state',process.env.LAB_STATE]:[]),'cancel',String(paused)]);
  console.log('PASS: automatic enrollment, per-tab host jobs, numeric results and pause.');
}finally{await b.close();}
