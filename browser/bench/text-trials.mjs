// With repo root served over HTTP: node browser/bench/text-trials.mjs [url] [second-portrait.jpg]
import puppeteer from 'puppeteer-core';
const [url='http://127.0.0.1:8793/browser/web/text.html',portrait] = process.argv.slice(2);
const prompts = ['Hello, good morning!', 'Can you see my lips move? This sentence was made entirely inside your browser.',
  'Before we leave, please pack the blue paper bag with five fresh peaches, a little green tea, and enough warm bread for everyone.'];
const browser = await puppeteer.launch({executablePath:process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless:true, args:['--enable-unsafe-webgpu', ...(process.platform==='darwin' ? ['--use-angle=metal'] : [])]});
try {
  const page = await browser.newPage(), errors = [], requests = [];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url);
  async function ready() {
    await page.waitForFunction(()=>!document.querySelector('#speak').disabled || document.querySelector('#status').textContent.startsWith('Error:'),{timeout:240000});
    const msg = await page.$eval('#status',e=>e.textContent);
    if (msg !== 'Ready') throw Error(msg);
  }
  await ready();
  await page.setOfflineMode(true);
  for (const worker of page.workers()) {
    await worker.client.send('Network.enable');
    worker.client.on('Network.requestWillBeSent',e=>requests.push(e.request.url));
    // Worker targets don't implement emulateNetworkConditions. Block HTTP(S) there explicitly.
    await worker.client.send('Network.setBlockedURLs',{urls:['http://*','https://*']});
  }
  page.on('request',r=>requests.push(r.url()));
  if (portrait) {
    await (await page.$('#photo')).uploadFile(portrait);
    await ready();
  }
  for (const prompt of prompts) {
    await page.$eval('#words',(el,value)=>{el.value=value;},prompt);
    await page.click('#speak');
    await ready();
  }
  const lines = await page.$eval('#metrics',e=>e.textContent.trim().split('\n'));
  for (const line of lines) console.log(line);
  const trials = lines.filter(s=>s.startsWith('play ')).map(s=>JSON.parse(s.slice(5)));
  const portraits = lines.filter(s=>s.startsWith('portrait ')).length;
  if (errors.length || requests.length || portraits !== (portrait ? 2 : 1) || trials.length!==prompts.length ||
      trials.some(t=>!(t.first_av_ms>0 && t.pcm_rms>0 && t.drawn>1 && t.playback_fps>=24))) {
    throw Error(`Trial failed: ${JSON.stringify({errors,requests,trials:trials.length})}`);
  }
  console.log('PASS: offline playback, no network requests, at least 24 distinct frames per second on every clip.');
} finally { await browser.close(); }
