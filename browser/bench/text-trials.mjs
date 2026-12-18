// With repo root served over HTTP: node browser/bench/text-trials.mjs [url] [second-portrait.jpg]
import puppeteer from 'puppeteer-core';
const [url='http://127.0.0.1:8793/browser/web/text.html',portrait] = process.argv.slice(2);
// Short trials: full neural inference is slower than playback on the reference M4.
const prompts = ['Good morning!', 'The blue mug is mine.'];
const precision = new URL(url).searchParams.get('precision')==='fp16' ? 'mixed-fp16' : 'fp32';
const browser = await puppeteer.launch({executablePath:process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless:true, args:['--enable-unsafe-webgpu', ...(process.platform==='darwin' ? ['--use-angle=metal'] : [])]});
try {
  const page = await browser.newPage(), errors = [], requests = [];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url);
  async function ready() {
    await page.waitForFunction(()=>!document.querySelector('#speak').disabled || document.querySelector('#status').textContent.startsWith('Error:'),{timeout:240000});
    const msg = await page.$eval('#status',e=>e.textContent);
    if (!msg.startsWith('Ready')) throw Error(msg);
  }
  await ready();
  await page.setOfflineMode(true);
  for (const worker of page.workers()) {
    await worker.client.send('Network.enable');
    worker.client.on('Network.requestWillBeSent',e=>requests.push(e.request.url));
    // Worker targets don't implement emulateNetworkConditions. Block HTTP(S) there explicitly.
    await worker.client.send('Network.setBlockedURLs',{urls:['http://*','https://*']});
  }
  page.on('request',r=>{ if (/^https?:/.test(r.url())) requests.push(r.url()); });
  if (portrait) {
    await (await page.$('#photo')).uploadFile(portrait);
    await ready();
  }
  for (const prompt of prompts) {
    await page.$eval('#words',(el,value)=>{el.value=value;},prompt);
    await page.click('#speak');
    await ready();
    await page.$eval('#screen',v=>v.ended ? undefined : v.play());
    await page.waitForFunction(()=>document.querySelector('#screen').ended,{timeout:30000});
    const playback = await page.$eval('#screen',v=>({frames:v.getVideoPlaybackQuality().totalVideoFrames,
      dropped:v.getVideoPlaybackQuality().droppedVideoFrames,width:v.videoWidth,height:v.videoHeight}));
    if (!playback.width || !playback.frames) throw Error('No decoded neural video');
    console.log('playback',playback);
  }
  const lines = await page.$eval('#metrics',e=>e.textContent.trim().split('\n'));
  for (const line of lines) console.log(line);
  const trials = lines.filter(s=>s.startsWith('render ')).map(s=>JSON.parse(s.slice(7)));
  const portraits = lines.filter(s=>s.startsWith('portrait ')).length;
  if (errors.length || requests.length || portraits !== (portrait ? 2 : 1) || trials.length!==prompts.length ||
      trials.some(t=>!(t.ready_ms>0 && t.pcm_rms>0 && t.frames>1 && t.renderer==='neural' && t.decoder_precision===precision && t.neural_frames===t.frames))) {
    throw Error(`Trial failed: ${JSON.stringify({errors,requests,trials:trials.length})}`);
  }
  console.log('PASS: offline full-neural rendering and playback, requested decoder confirmed, no network requests.');
} finally { await browser.close(); }
