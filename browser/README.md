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

## Local text playback

`web/text.html` takes **a portrait and English text**, not a speech recording. From the repository root:

```sh
python3 browser/scripts/sync_pkg.py --package-only
python3 -m http.server 8793 --bind 127.0.0.1
```

Open **http://127.0.0.1:8793/browser/web/text.html** in recent Chrome or Edge, wait for **Ready**, type text and click **Speak**. It starts with the example portrait; choosing another local photo rebuilds the atlas. Keep the tab visible. An initial network connection is required; once prepared, speaking and changing the portrait work without one. This is not an offline page-reload/install feature.

On page load a dedicated worker loads the [Piper LJSpeech medium voice and its model card](https://huggingface.co/rhasspy/piper-voices/tree/fec14c5593f04daee96577858146fbe02efa85b3/en/en_US/ljspeech/medium) (~63.5 MB extra ONNX weights). It uses eSpeak NG via `phonemizer@1.2.1` and single-threaded ORT/WASM for synthesis, independently of the face models on WebGPU. No OS voice, microphone, uploaded text, server inference or external speech API. A fixed calibration passage is synthesized once; each portrait gets a pose atlas made from that speech **before** interactive use. Voice/portrait/model loading, calibration and atlas preparation are not counted as text latency.

On submit the worker returns 22.05 kHz mono PCM. The browser plays those samples with Web Audio and uses a 16 kHz resample of the **same** signal for motion inference. The compositor presents the chosen poses directly to a canvas; no MP4 encoding or decoding. The audio clock determines frame index, so a slow display skips stale frames rather than letting the mouth drift. This prototype plans a whole utterance (1–300 characters) before playing, not a streaming TTS service. Approximate poses may soften teeth or omit expressions absent from calibration.

To repeat the offline playback trials (with the server above and `puppeteer-core` installed in `browser/bench`):

```sh
node browser/bench/text-trials.mjs
# Also register a new portrait after disabling the network:
node browser/bench/text-trials.mjs http://127.0.0.1:8793/browser/web/text.html examples/faces/face04.jpg
```

`first_av_ms` is submit to the first animation callback where the audio output clock has crossed the scheduled start, with the first frame already submitted and GPU-complete. It is not a physical speaker/display latency measurement. `playback_fps` is distinct drawn frames per second of audio; `skipped` and `max_draw_gap_ms` expose missed frames and display pacing separately. At 25 Hz on a 60 Hz display, even correct scheduling can alternate ~33 and ~50 ms presentation gaps.

### Offline playback trials: Apple M4, 10-core GPU, Chrome 159 (headless Metal)

Two fresh browser profiles, default `face06.jpg` and a second run switching to `face04.jpg` **offline**. Model/runtime loading plus synthesizing calibration took 17.0–18.4 s; each 18-pose portrait atlas took another 11.2–11.5 s. Those are one-time costs for the session and portrait respectively. Timings below are observed ranges across those two portraits, not worst-case bounds. Piper can produce slightly different durations per run.

| Prompt (exact text in `bench/text-trials.mjs`) | Audio length | Local TTS | Motion plan incl. resampling | Submit → first AV |
|---|---:|---:|---:|---:|
| “Hello, good morning!” | 1.28–1.38 s | 176–190 ms | 72–73 ms | 293–322 ms |
| “Can you see my lips move? …” | 4.88–4.97 s | 595–649 ms | 230–247 ms | 897–931 ms |
| “Before we leave, please pack …” | 8.43–8.73 s | 1050–1108 ms | 406–435 ms | 1511–1597 ms |

The six runs drew **744 of 744 planned frames** at nominal 25 Hz, with no post-setup HTTP requests observed. The longest interval between distinct draws was 54.3 ms. This checks timing, non-silent synthesized PCM, and offline operation; it is not a perceptual lip-sync score or a universal 24 FPS minimum. Time to first AV still grows with utterance length because synthesis and planning process the whole input.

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

### See the fidelity tradeoff on typed speech

[Watch the synchronized A/B with mouth close-ups](../docs/demo/pose-atlas-comparison.mp4) · [Inspect the frame with the largest mouth discrepancy, at 0.44 s](../docs/demo/pose-atlas-comparison.jpg).
Left is the original per-frame **warp + decoder** method on the current compositor. Right is the text demo's **reused calibration atlas**: 18 poses from a different passage, with the three nearest blended per output frame. The prompt was “Bob bought two purple mugs. Watch my mouth when I say five, nine, and wow.” Both clips use one Piper recording, the same portrait, identical source and driving keypoints, and the same 147 timestamps at 25 Hz. The atlas was not fitted to this prompt.

On this M4 run the 5.88 s clip took **83.47 s** to render and mux with full inference versus **0.43 s** with the already-prepared atlas (excludes setup, synthesis and motion planning). On the original-resolution decoded exports, FFmpeg SSIM was **0.981** over the full frame but only **0.866** in the mouth crop (`crop=220:120:315:565`). The background inflates the first number. In the selected still, the reference opens the mouth while the blend keeps the teeth much closer together; eye detail also softens. This compares images, not phoneme correctness or fidelity to real footage.

To repeat with a fresh synth, serve the repository as above, open `/browser/bench/text-fidelity.html`, click **Render comparison**, and download `neural.mp4` and `atlas.mp4`. Links appear only after checking that both motion plans match and no neural frames were recomputed on the atlas pass. Measure the mouth region before any resizing:

```sh
ffmpeg -i neural.mp4 -i atlas.mp4 -lavfi '[0:v]crop=220:120:315:565[a];[1:v]crop=220:120:315:565[b];[a][b]ssim' -an -f null -
```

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
