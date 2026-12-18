# talkinghead in the browser

The whole pipeline in a browser tab: [ampixa.com/talkinghead/demo](https://ampixa.com/talkinghead/demo). Nothing is uploaded.

| part | what runs it |
|---|---|
| every network (motion extractor, appearance, HuBERT student, LMDM student, stitching, warp, decoder) | onnxruntime-web 1.31, WebGPU |
| face crop, eye state, motion conditioning and smoothing, stitching, gestures, paste-back maps | the package's own `ampixa_talkinghead/ops/` etc., unchanged, in Pyodide 0.29 (numpy + OpenCV) |
| face landmarks | MediaPipe tasks-vision 1.2.3 (same `face_landmarker.task` as the package) |
| audio decode / resample | Web Audio |
| per-frame warp → decoder → paste-back → H.264 + AAC mp4 | `web/engine.js`, WebCodecs, mp4-muxer |

Models load from [huggingface.co/ampixa/talkinghead](https://huggingface.co/ampixa/talkinghead) (`web/`, `common/`),
pinned to a commit, and are kept in the browser's Cache Storage after the first visit. The eight ONNX graphs total
167.9 MB. With the face landmarker and defaults, the model download is 171.7 MB (171,700,729 bytes).

Requirements: WebGPU, WebCodecs and WebAssembly JSPI (recent desktop Chrome or Edge). The page needs a CSP that allows
`cdn.jsdelivr.net` scripts, `'wasm-unsafe-eval'`, and `connect-src` to `huggingface.co` / `*.hf.co`.

## Files

- `web/engine.js`: the engine (`new Engine().init()`, `register(photoFile)`, `speak(audioFile)` → mp4 Blob).
- `web/py/web_avatar.py`: the Pyodide driver; mirrors `ampixa_talkinghead/avatar.py` for a photo.
- `scripts/sync_pkg.py`: copies the package files the driver imports into `web/py/pkg/` with a manifest (commit hash).
- `export/export_nets.py`: exports six networks to ONNX and checks each against PyTorch; `compress_weights.py` stores
  the weights as int8/fp16 exactly as the package ships them (bit-exact); `make_refs.py` + `bench/models.html` check
  every graph in the browser; `parity_desktop.py` runs the browser driver on the desktop stage by stage against `Avatar`.
- `web/test.html` + `bench/run.mjs`: headless end-to-end run in Chrome (saves the mp4).

## Choosing speed or fidelity

`engine.speak(audioFile)` still runs the warp and decoder for **every** pose. This is the quality path.
Both renderers now keep the decoder's 3 MiB planar RGB tensor on the GPU. A WGSL fragment shader uses the original
OpenCV sampling maps and mask to composite directly to a WebGPU canvas for WebCodecs.

For faster exports, opt in to a **pose atlas**:

```js
const options = {renderer: "atlas", reusePoses: true};
const first = await engine.speak(firstAudio, options);    // builds an atlas for this portrait
const next = await engine.speak(secondAudio, options);    // uses it without running warp or decoder
engine.clearPoseAtlas();                                 // release it, or register a different photo
```

With `reusePoses` omitted, each clip gets its own poses. The renderer picks up to 32 representative driving poses
from the actual speech plan, weighting the six lip keypoints more heavily. A compute shader packs each neural image
into one layer of a GPU texture. Each output frame blends its three closest layers and composites against the original
photo; the frame count, 25 Hz timestamps, audio and output dimensions are unchanged. This is an approximation, not
faster identical inference: teeth can blur, a blink can be softened, and a reused atlas cannot produce an expression
it never saw. Use a representative first utterance, rebuild for substantially different motion, or use the neural path.

The first atlas must be built before the first output frame. `speak` also plans the whole utterance before rendering
and returns a muxed MP4, not a live stream. Short clips may not amortize setup. `timings.speak.ms_per_frame` includes
setup and final encoder drain; `max_frame_loop_ms` measures the worst individual output iteration **after** setup,
including GPU completion and encoder backpressure (not a per-frame hardware-encode completion fence).

### Measured on a 10-core GPU Apple M4, Chrome 159 (headless Metal)

`face06.jpg`, 852×1280, seed 1. The first clip is `english_female_1.wav` (309 frames); the warm run uses
`english_male_1.wav` (290 frames) with the **same** portrait and atlas. These are generation speeds, not playback rates.

| Renderer | Neural evaluations | Render ms/output frame, including setup and drain | FPS including audio/motion | Worst post-setup frame iteration |
|---|---:|---:|---:|---:|
| Neural, first clip | 309 | 574.2 | 1.7 | 600.8 ms |
| Atlas, first clip | 15 | 31.3 | 29.3 | 22.6 ms |
| Atlas reused, second clip | 0 | 2.7 | 215.2 | 13.4 ms |

The first atlas took **8.73 s** to build. Neither atlas run missed the 41.67 ms output-loop budget on this machine;
this is not a worst-case guarantee across browsers, inputs or GPU load. As a quality spot check on the first clip,
the encoded atlas vs. full neural output scored **0.940 SSIM** in a 220×120 mouth crop (x=315, y=565, FFmpeg `ssim`,
all frames/channels). This measures image similarity, not phoneme accuracy; the package parity numbers below are
for full inference, not the atlas.

For the proposed blend-only client, see [server-prepared facial poses](../docs/server-pose-atlas.md): asset split, measured weight-matching cost, and what remains untested.

### Reproduce the browser checks

From the repository root, run `python3 browser/scripts/sync_pkg.py --package-only`, then `python3 -m http.server 8793`.
Open `/browser/bench/compositor.html` for a synthetic GPU pixel/parity check, or
`/browser/web/test.html?renderer=atlas&minfps=24` for the real clip gate. The gate checks **both** total post-registration
throughput (including audio/motion, atlas construction, and muxing) and the worst output iteration. Append
`&again=/examples/audio/english_male_1.wav` to also test reuse on a different utterance. Omit `minfps` to report
measurements without enforcing the threshold. On macOS with Chrome (else set `CHROME_BIN`), automate with:

```sh
npm install --prefix browser/bench --no-save puppeteer-core
node browser/bench/run.mjs 'http://127.0.0.1:8793/browser/web/test.html?renderer=atlas&minfps=24' /tmp/atlas.mp4
node --test browser/bench/pose-atlas.test.mjs
```

## Two things worth knowing

- **The motion extractor reproduces an fp16 overflow on purpose.** The package runs it under CPU fp16 autocast, and the
  downstream models were trained on those outputs. In the channels-first LayerNorm, `(x - u).pow(2)` overflows fp16 once
  `|x - u| > ~256`, which zeroes the normalized value at that position; plain fp32 gives a very different head scale
  (0.9-1.6 vs 1.8-2.0 on the example faces). The ONNX graph is fp32 and emulates exactly that overflow without inf
  (`export_nets._layer_norm_fp16_overflow`): <= 0.0017 from the package's output on all 14 example faces.
- **Full neural rendering is not real time on the reference Mac.** Previously measured on an M4 Pro (Chrome, WebGPU): warp 109 ms + decoder 115 ms per frame,
  about 240 ms in total, vs 36.5 ms natively with Core ML, which can use the Neural Engine that a browser cannot reach.

## Parity with the Python package

Same photo, audio and seed (face06, Chrome, M4 Pro), SyncNet LSE-C: browser 5.66 vs package 5.44 (english_female_2),
4.54 vs 4.63 (english_male_1). Stage by stage on the desktop: crop transform identical, source keypoints <= 0.0016,
audio features 1.5e-5, motion 7.9e-8 with the package's noise injected. The browser draws its motion noise with numpy
rather than torch, so a given seed gives a different (equally valid) sample than the package.
