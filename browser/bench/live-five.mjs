// Serve the repo root; SHOW=1 leaves a visible Chrome demo open for replay.
import puppeteer from 'puppeteer-core';
const show=process.env.SHOW==='1';
const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless:!show,defaultViewport:{width:960,height:900},args:[...(process.platform==='darwin'?['--use-angle=metal']:[]),...(process.env.DEMO_HOST_MAP?[`--host-resolver-rules=${process.env.DEMO_HOST_MAP}`]:[])]});
let keep=false;
try {
  const page=await browser.newPage();await page.goto(process.argv[2]||'http://127.0.0.1:8793/browser/web/text.html?live=auto');
  await page.waitForFunction(()=>!document.querySelector('#speak').disabled || document.querySelector('#status').textContent.startsWith('Error:'),{timeout:240000});
  if(await page.$eval('#speak',e=>e.disabled))throw Error(await page.$eval('#status',e=>e.textContent));
  const mode=await page.$eval('#speech-rate',e=>e.value);
  await page.$eval('#words',e=>{e.value='Hello! This portrait is running live. Each new mouth shape is rendered by the neural network right here in your browser, while I speak.';});
  await page.bringToFront();
  if(!show){
    await page.setOfflineMode(true);
    await page.click('#speak');
    await page.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Live ·'),{timeout:120000});
    await page.click('#stop');
    await page.waitForFunction(()=>document.querySelector('#status').textContent==='Ready — stopped.' && !document.querySelector('#speak').disabled,{timeout:30000});
  }
  await page.click('#speak');
  await page.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Live ·') || document.querySelector('#status').textContent.startsWith('Error:'),{timeout:120000});
  console.log(await page.$eval('#status',e=>e.textContent));
  await page.waitForFunction(()=>!document.querySelector('#speak').disabled,{timeout:120000});
  const lines=await page.$eval('#metrics',e=>e.textContent.trim().split('\n'));
  const row=lines.find(x=>x.startsWith('live '));if(!row)throw Error(await page.$eval('#status',e=>e.textContent));
  const stats=JSON.parse(row.slice(5));console.log(stats);
  if(!(stats.mode===mode && stats.render_p90_ms>0 && stats.min_target_fps>0 && stats.max_target_fps<=(mode==='auto'?24:5) && stats.preroll_frames===2 && stats.planned>stats.preroll_frames && stats.presented>stats.preroll_frames && stats.first_frame_ms>0))throw Error('No progressive playback');
  keep=show;
}finally{if(keep)await browser.disconnect();else await browser.close();}
