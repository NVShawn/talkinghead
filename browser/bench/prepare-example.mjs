// Build the optional *bundled example only* registration fixture using the ordinary
// browser pipeline. No user-selected portrait or live page writes any such asset.
import puppeteer from 'puppeteer-core';
import {mkdir,writeFile} from 'node:fs/promises';
import {dirname} from 'node:path';
const [origin='http://127.0.0.1:8796',out='browser/web/example/face06.npz']=process.argv.slice(2);
const br=await puppeteer.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
try{
  const p=await br.newPage();await p.goto(new URL('/browser/',origin).href);
  await p.addScriptTag({url:'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.js'});
  const encoded=await p.evaluate(async()=>{
    const {Engine}=await import('/browser/web/engine.js');const e=new Engine({optimizeWarp:false,optimizeDecoder:false});await e.init();
    let crop;const appearance=globalThis.thAppearance;globalThis.thAppearance=async x=>{crop=new Float32Array(x);return appearance(x);};
    const r=await fetch('/examples/faces/face06.jpg');if(!r.ok)throw Error('Missing sample');await e.register(await r.blob());
    e.py.globals.set('_sample_avatar',e.avatar);e.py.globals.set('_sample_crop',crop);
    return e.py.runPython(`
import io, base64, numpy as np
info = _sample_avatar.info
x = np.asarray(_sample_crop.to_py(), dtype=np.float32)
rgb8 = np.rint(x * 255).astype(np.uint8)
assert np.array_equal(x, rgb8.astype(np.float32) / 255) and rgb8.size == 3 * 256 * 256
buf = io.BytesIO()
np.savez_compressed(buf, crop=rgb8, image_hw=np.int32(info['img_rgb_lst'][0].shape[:2]),
                    transform=info['M_c2o_lst'][0], eye_open=info['eye_open_lst'][0],
                    eye_ball=info['eye_ball_lst'][0], **info['x_s_info_lst'][0])
base64.b64encode(buf.getvalue()).decode('ascii')`);
  });await mkdir(dirname(out),{recursive:true});await writeFile(out,Buffer.from(encoded,'base64'));console.log(out);
}finally{await br.close();}
