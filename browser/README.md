# talkinghead in the browser

The portrait, typed text and generated speech stay on the device. For the adaptive live demo on `main`, use the checkout below; the [hosted demo](https://ampixa.com/talkinghead/demo) is a separate deployment.

## Quick start: live talking portrait

1. Clone **this repository** and open a terminal in its root (the directory containing `browser/`). The host needs Git and Python 3.10+; no `pip install`, Node.js, model export or server GPU is needed for the demo. The **viewer's** machine needs recent desktop Chrome or Edge with WebGPU enabled, WebCodecs and WebAssembly JSPI.
2. Run these commands and leave the server running:

   ```sh
   python3 browser/scripts/sync_pkg.py --package-only
   python3 browser/scripts/serve.py --port 8793
   ```

3. Open **[the local live page](http://127.0.0.1:8793/browser/web/text.html?live=auto)**. Wait for **Ready**; the first visit needs internet access for the models (about 235 MB including the voice) and runtime libraries. Start with the example portrait or select a local frontal photo.
4. Type a short English sentence. If the page selected **audio only**, click **Speak**; this is the expected route below 2 measured FPS. Otherwise leave **Live speech rate** on **Auto · up to 24 FPS** and click **Start live speech**. The counter shows the GPU-based target and actual displayed rate. A slower GPU may correctly settle near 5 FPS; 24 is a ceiling, not a guarantee.
5. On the animated page, to try a silent animation, choose **25 FPS** or **50 FPS** under **Silent portrait loops**, then click **Blink** or **Idle**. The first click builds the loop; later clicks replay it immediately in the same tab. **Stop loop** turns it off. This selector does not change the live speech rate.

Press **Ctrl+C** in the terminal to stop serving. To open the demo on a *different* computer, use the [tailnet HTTPS instructions](#serving-other-gpus-on-a-tailnet), not the localhost link. If you see a missing `py/pkg/manifest.json`, run the sync command above; if the page says WebGPU is unavailable, check hardware acceleration and use localhost or trusted HTTPS, not plain HTTP on a remote IP.

## How it runs

| part | what runs it |
|---|---|
| neural inference | onnxruntime-web 1.31 on WebGPU; the full-neural warp hourglass and decoder have parity-checked FP32 WGSL implementations on Apple Metal |
| face crop, eye state, motion conditioning and smoothing, stitching, gestures, paste-back maps | the package's own `ampixa_talkinghead/ops/` etc., unchanged, in Pyodide 0.29 (numpy + OpenCV) |
| face landmarks | MediaPipe tasks-vision 1.2.3 (same `face_landmarker.task` as the package) |
| audio decode / resample | Web Audio |
| per-frame warp → decoder → paste-back → H.264 + AAC mp4 | `web/engine.js`, WebCodecs, mp4-muxer |

Models load from [huggingface.co/ampixa/talkinghead](https://huggingface.co/ampixa/talkinghead) (`web/`, `common/`),
pinned to a commit, and are kept in the browser's Cache Storage after the first visit. The eight ONNX graphs total
167.9 MB. With the face landmarker and defaults, the model download is 171.7 MB (171,700,729 bytes).

**Repeat visits:** the avatar weights, landmarker, defaults, Piper voice/config and optional local graph assets are read from Cache Storage before attempting a fetch. The demo reports local hits, bytes, fetches, and files that could not be saved. Remote cache keys use the pinned model URL (not expiring CDN redirects); the small graphs/manifests shipped alongside the JS use content-versioned keys in `web/model-cache.js`. Update those keys when regenerating graph assets. Existing avatar and Piper cache names are preserved.

In Chrome on the M4, the default text page reused **17 files / 235.4 MB** after a browser restart, with zero model fetches. Reproduce with `node browser/bench/model-cache.mjs http://127.0.0.1:8793/browser/web/text.html` (requires `puppeteer-core` in `browser/bench`). It uses an empty temporary profile, closes Chrome, then restarts on the same profile with model hosts blocked. This is **model caching**, not full offline page installation: application code and runtime libraries still have to load, and inference sessions must still initialize. Use the same origin (scheme, hostname and port); another profile/origin, cleared or evicted site data, or a new model revision can require fresh downloads. If storage is unavailable or full, the page can still run online.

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

For a **finished MP4** rather than live speech, start the server from the [quick start](#quick-start-live-talking-portrait), then open **http://127.0.0.1:8793/browser/web/text.html** in recent Chrome or Edge, wait for **Ready**, enter English text (1–300 characters) and click **Render and play**. Choose a local portrait or use the example. Setup needs a network connection; synthesis, rendering and playback then work offline in the loaded tab.

The local Piper worker uses the [LJSpeech medium voice](https://huggingface.co/rhasspy/piper-voices/tree/fec14c5593f04daee96577858146fbe02efa85b3/en/en_US/ljspeech/medium) (~63.5 MB extra weights), eSpeak NG and ORT/WASM. Its 22.05 kHz mono PCM is wrapped losslessly and passed to `engine.speak(audio, {renderer:"neural"})`. **Every planned frame runs the original warp and decoder at full resolution.** The demo does not synthesize a calibration passage, build an atlas, interpolate frames or fall back to blending. The browser buffers the finished MP4 and plays it with synchronized audio and native replay controls. If autoplay is blocked, press Play on the video.

**Adaptive live speech:** open `/browser/web/text.html?live=auto` and click **Start live speech**. **Auto · up to 24 FPS** is the default, including on the old `?live=5` bookmark. The speech-rate selector also offers **Fixed 5 FPS** (`?live=fixed5`). The separate 25/50 FPS selector applies only to silent loops.

Auto times full-resolution warp → decoder → compositor through GPU completion, not just command submission. It excludes the cold first render and measures a warm preroll render before choosing the initial cadence. During playback it targets at most 24 FPS using the p90 of the last ten render times, 5% time headroom and a 5% change threshold. History stays in memory for the registered portrait. No GPU-name speed table or manual calibration is needed. The HUD reports **target FPS**, **actual presentation cadence**, and **render p90 in milliseconds**.

TTS and motion planning still finish before speech starts. Auto keeps the native 25 Hz motion poses and selects the nearest distinct pose to each adaptive audio-clock deadline; only selected images run warp/decoder. Normal-speed audio starts after at most two prepared images. Backlog is bounded, and expired poses are not replayed to catch up. Fixed 5 retains the sparse planner for lower startup cost on slow machines. Keep the tab visible. This is progressive inference, not MP4 playback or an atlas. Use `node browser/bench/live-five.mjs [url]` for a real GPU trial or `/browser/bench/live-rate.html` for a fast/slow/fast scheduling simulation (not an inference benchmark).

**Interactive speech uses audio only below 2 measured FPS.** The live speech page (Auto or Fixed 5) and voice-first Puck tablet page qualify the full FP32 portrait renderer before planning speech. They discard one cold frame and use the median of three completed warm warp + decoder + compositing frames, synchronized with the GPU. A median over 500 ms means audio only; exactly 500 ms still qualifies for animation. This is not based on GPU brand, encoded FPS, TTS time or an isolated kernel benchmark. Both audio-only and video results are stored in this browser, keyed by renderer revision, user agent and standard/low-memory profile—not sentence, portrait or UI build. A slow result from the previous deployment is carried forward. Subsequent visits skip the speed test; audio-only also skips avatar setup. Live video starts its cadence from the measured FPS, then adapts using frames already needed for playback. **Retest animation speed** clears the decision without clearing downloaded models. Explicitly benchmarking/changing GPU kernels requalifies the renderer. An interrupted check in the same tab is treated as unqualified, not as a measured speed. The explicit offline video export still renders on demand regardless of speed.

**25 FPS is the encoded playback rate, not generation throughput.** Rendering may take much longer than the utterance. The page reports TTS time, neural frame count, render time and submit-to-clip-ready time separately. It does not claim real-time generation on the reference M4.

With the server above and `puppeteer-core` installed in `browser/bench`, run `node browser/bench/text-trials.mjs` to exercise the text UI offline. The test checks that the finished videos decode and that the neural frame count matches each motion plan. For a matched-input comparison with audio-file rendering, open `/browser/bench/text-fidelity.html?verify=text`, render the pair, and download both clips. This uses one synthesized waveform, the same portrait and seed, and checks all source and driving keypoints before offering the downloads. Compare decoded video frames (not MP4 container metadata):

```sh
for f in neural text; do
  ffmpeg -loglevel error -i "$f.mp4" -map 0:v:0 -f framemd5 "$f.frames"
done
diff neural.frames text.frames
```

Before the tiled-warp optimization, on the 10-core GPU M4 in Chrome 159, the matched “Good morning.” trial had **19/19 identical decoded frame checksums**. Two offline UI trials rendered 19 and 36 neural frames at **564–570 ms/frame** including muxing (about 1.8 generated FPS). These are fidelity results, **not** a pass on the 24 FPS generation target.

### Pilot: build a character voice from a reference WAV

The [WAV-to-Piper pilot](../experiments/piper-pilot/README.md) used Persona's synthetic Puck reference to condition Chatterbox, generated a labeled corpus, and fine-tuned a single-speaker Piper voice. The resulting ONNX + JSON runs in the same cached WASM worker; no teacher service or Kokoro preset is needed at playback. The authoring recipe, held-out lines, browser trial and measured results are in `experiments/piper-pilot/`. With an installed pilot package, open `/browser/web/voice-review.html` for listening comparisons or `/browser/web/text.html?live=auto&voice=puck-pilot` for the portrait. The default voice is still LJSpeech. Weights, reference audio and training data are not in the repo.

### Silent blink and idle loops

Both the adaptive live page and the 25 FPS export page have **Blink**, **Idle**, and a **25 / 50 FPS** loop-rate selector. Blink holds the head and mouth still; idle adds gentle head drift. Build one four-second silent video on first selection, then replay it with the browser's native looping video player (no inference per playback frame). Selecting speech interrupts the loop; the selected loop resumes after speech playback. **Stop** cancels a build; **Stop loop** turns off standby animation. The in-tab cache is per portrait, mode and rate; changing portrait revokes the old videos. No portrait or generated clip is uploaded or persisted in model storage.

The driver reuses `ampixa_talkinghead/_ambient.py`, its calibrated eyelid curve, and the registered source pose; it does not synthesize silence or invoke the speech-motion models. At 50 FPS it samples intermediate *keypoints* between the native 25 Hz controls so a blink doesn't run at double speed. Each distinct displayed pose uses the neural warp/decoder; frames with exactly neutral keypoints can reuse the neutral image. `engine.ambient('idle', {duration:4, fps:50, seed:1})` returns `{blob, stats}`. Check **build_ms** and **neural_frames**, not the loop's playback FPS, when comparing GPU generation performance. The demo reports the browser's GPU vendor/architecture when available. In an M4 Chrome trial over the tailnet HTTPS endpoint, four seconds of blink at 25 FPS encoded 100 frames from 14 neural renders in 3.6 s; idle at 50 FPS encoded 200 frames from 198 neural renders in 37.2 s. Both files had only a video track. Cached replay required zero new renders. Build time depends on the client GPU.

### Tablet startup: `motion_extractor` out of memory

**Start here on an iPad:** [Puck on tablets: audio or animation?](TABLET_PLAYBACK.md) covers the voice-first page, saved speed decision, bounded video clips, diagnostic rows and verification commands. The following details explain failures on the full avatar path.

`no available backend found … [webgpu] RangeError: Out of memory` while loading the first avatar graph is **not a frame-rate result**. The GPU lab runs one stage in isolation; a passing lab benchmark does not prove that the complete avatar, Python, landmark and voice runtimes fit in a browser tab. Close other GPU/demo tabs (pausing a tab need not free its memory). Keep site storage: clearing cached model bytes does not free the running tab's GPU/WASM heaps.

For an installed Puck voice, open **`/browser/web/text.html?live=auto&voice=puck-pilot&memory=low`** in a fresh tab. The ordinary demo also has a low-memory link. This opt-in starts single-thread ORT with the smaller appearance model before Pyodide, caches the remaining avatar model files one at a time, releases any registration detector/motion extractor, runs the voice in a temporary one-thread worker, and loads motion/render sessions by phase. Appearance features remain resident. Extra tiled/mixed kernel sessions and manual kernel comparisons are disabled. The automatic 2 FPS check still runs if no routing result is saved. It keeps the neural model, resolution and audio timing; it trades setup time and generation speed for less simultaneous allocation. Session release does not guarantee that the browser returns all reserved memory to the OS.

For the built-in `face06.jpg` in low-memory mode, the browser restores the sample's static face transform, source keypoints, eye state and losslessly packed 256-pixel appearance crop from `web/example/face06.npz` (~131 KiB). These came from the ordinary browser registration path. The JPEG must match the expected SHA-256 and the fixture has its own content digest. This avoids MediaPipe and a fresh motion extraction for **that example only**; appearance inference, motion planning and every speech frame still run locally. Uploading any portrait uses normal local detection instead. A matched 40-frame export on the M4 had identical decoded-frame checksums and timestamps; the example reached Ready and played in desktop WebKit. A `setup_error` row identifies where registration, preview or voice preparation failed. The name of a missing JavaScript variable alone doesn't identify the component.

If registration succeeds but **Start live speech** reports `[wasm] RangeError: Out of memory`, the `voice` row in low-memory mode means the files are cached, not that Piper has created a session. On a server with `--voice-pilot`, open `/browser/web/puck-sequential.html` in place of the original demo. This example-only page runs single-thread Piper first, retains just the generated PCM after terminating its worker, and only then loads the avatar runtime. It uses the same Puck weights and full-neural FP32 renderer. For this tablet page it buffers a native 5 FPS MP4 with audio rather than trying to meet live canvas deadlines. Its encoder takes a completed RGBA readback from the exact compositor instead of an offscreen canvas drawable. Only one readback is in flight. The compositor's synthetic pixel check compares this path to its regular frame input byte-for-byte. Piper speaks the entire text once. For audio beyond two seconds it selects quiet 25 Hz boundaries and independently plans clips of at most two seconds each. No speech samples are discarded; motion context resets and there may be a pause at joins. The next clip renders when the current one ends (or tap **Next clip**). Clip duration is a conservative bound, not a measured iPad memory limit. The ordinary adaptive live demo is unchanged. A new sentence reloads the page instead of starting a second voice heap while the avatar is resident. No generated audio or typed text is persisted by the app. `voice_complete` distinguishes successful synthesis from a model-cache hit; `video_clip` reports a decoded native frame's pixel range rather than a canvas submission count. `stage_error` identifies a caught failure; `previous_unfinished` can recover the last operation after an unexpected reload when session storage survives (no text or audio). Browser memory reclamation and physical iPad playback are not guaranteed. A physical iPad completed synthesis and bundled-example registration but rejected the old motion planner's JSPI stack suspension. The planner now awaits the same ONNX calls as ordinary Python coroutines; it does not use `callPromising` or `run_sync` to plan speech. This change does not remove JSPI from the general custom-photo registration path.

To regenerate the sample from a running repo-root server: `node browser/bench/prepare-example.mjs http://127.0.0.1:8793 /tmp/face06.npz` (requires `puppeteer-core`). Recheck registration/render parity before replacing the fixture or updating its digest in `web/model-cache.js`.

The supplied server does not request cross-origin isolation on the low-memory page/voice worker; threaded WASM isn't needed there, and desktop WebKit blocked the worker's CDN module imports under `credentialless` in testing. Standard pages keep their isolation headers. Model caching remains enabled, but **keep a network connection in low-memory mode**: fresh workers or evicted assets can require network access even after Ready. This mode reached Ready and ran Puck live on desktop WebKit and Chromium; actual iPad memory limits vary. For audio alone use `/browser/web/voice-review.html?memory=low` (with the Puck pilot installed).

### Benchmark this GPU

For **unattended, agent-driven experiments** on a participating device, use the separate [private GPU kernel lab](KERNEL_LAB.md). Opening its page enrolls the visible tab to run bounded, versioned passes; timings and parity diagnostics go back to a local operator queue. It does not modify the normal demo's choices.

On the exact-mode demo (including live speech), wait for **Ready** and click **Benchmark this GPU**. No TTS or speech is needed. It uses the registered portrait and different procedural poses. For warp and decoder separately it times the original ONNX Runtime WebGPU session (**ORT**, not a CPU-only renderer) and the raw tiled candidate. Decoder trials receive the same reference warp features in both paths. Queue fences bracket each individual run; initialization, output comparisons and warm-up aren't in the median. The test alternates order on three measured poses (two if either warm-up takes ≥1 s), and compares every bit of every candidate output, including warm-up. **Copy result** copies the local report to the clipboard; the app doesn't upload timings or portrait data.

A stage switches only if supported, bit-identical on the tested poses and at least 5% faster by median. Warp and decoder can pick different backends. Unsupported features, insufficient binding/dispatch limits, allocation failures, slower candidates and parity failures are reported or retain ORT. GPU limits do not report free VRAM: keep the tab visible, close other heavy tabs on small devices, and reload if the browser loses the GPU device. Testing can take minutes on slow phones; Cancel stops between GPU operations, not in the middle of a submitted kernel. Per-portrait runtime parity checks still apply to selected kernels.

Results apply to the next utterance and reset the live FPS estimator. For the pinned models, the two choices are saved in this origin's local storage, keyed by browser/adapter identity as exposed by WebGPU, device features/limits, and model/kernel revisions. Unidentifiable adapters or blocked storage use session-only results. The page shows the saved selection after reload. Use **Forget selection and reload** or rerun after changing drivers, browser, or power settings. Without a profile the previous defaults still apply (Apple Metal tries tiled kernels; other adapters start with ORT). This does not select FP16 arithmetic, an atlas or a different output resolution.

Run `node browser/bench/gpu-choice.mjs` against the local server for the real UI gate. `TEST_LAZY_BUILD=1` also exercises starting with both candidates unloaded. The M4/Chrome 159 tailnet trial measured warp **338 → 74 ms**, decoder **232 → 113 ms**, with four bit-identical poses per stage. The selections survived reload and were used for live speech. This is not a result for Android or a guarantee of a speedup on every GPU.

### Serving other GPUs on a tailnet

WebGPU requires a secure browser context. Plain HTTP to a `100.x` address is not equivalent to localhost. Use tailnet-only HTTPS with a trusted certificate; **do not use Funnel**. Keep the backend on loopback and serve a snapshot of *only* the demo assets, not the repository checkout:

```sh
python3 browser/scripts/sync_pkg.py --package-only
python3 browser/scripts/serve.py --demo-only --port 8797  # leave running
# In another terminal, after checking `tailscale serve status` for a free port:
tailscale serve --bg --https=8443 http://127.0.0.1:8797
```

Open the HTTPS URL printed by Tailscale Serve on another authorized tailnet device. `/` opens the live demo; `/browser/bench/decoder.html` and `/browser/bench/warp.html` are available for isolated GPU tests. Each browser needs WebGPU, WebCodecs and JSPI; it downloads its own models, and that browser's cache is scoped to the HTTPS origin. The isolation headers for threaded WASM are forwarded. The backend snapshot excludes `.git`, directory listings, ignored local models and unrelated files. Restart it after a code update. Each staged snapshot gives its JS modules and worker entrypoint build-specific filenames, so a new UI cannot accidentally import an older cached engine. HTML revalidates on reload; pinned model cache keys do not change with an app build. If an already-open tab reports a missing method after deployment, reopen the demo in a new tab rather than clearing site data. The `models` metrics line includes `app_build` for troubleshooting.

For an optional numeric-IP entry point, run a **redirect-only** listener on the host's own Tailscale address (substitute the actual HTTPS URL):

```sh
python3 browser/scripts/serve.py --port 8080 --redirect-bind "$(tailscale ip -4)" \
  --redirect-to 'https://YOUR-MACHINE.YOUR-TAILNET.ts.net:8443/browser/web/text.html?live=auto'
```

The HTTP link redirects to the certificate hostname, so clients must resolve it to the tailnet IP (normally via MagicDNS) and have tailnet access to the requested ports. Stop the Python listeners and run `tailscale serve --https=8443 off` to withdraw this demo without changing other Serve routes. `node browser/bench/ambient-trials.mjs URL` tests silent-loop generation, cached replay and speech handoff.

### Host-side latency: voice, audio decode and live motion planning

The included localhost server sets `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`. These allow the dedicated Piper WASM worker to use up to four CPU threads (capped by `navigator.hardwareConcurrency`). For deployment, cross-origin assets must also be compatible with your isolation policy. A plain `python3 -m http.server 8793` or a non-isolated embedding still works with **one** voice thread; a blocked threaded session initialization retries in a fresh one-thread worker. `LocalVoice.init({maxThreads:1})` forces the original execution mode. `tts_threads` reports the chosen pool size.

For the fixed 5 FPS preview, audio features, diffusion, temporal smoothing, blink generation and gestures stay on the **full 25 Hz** timeline. Only after smoothing do we convert and stitch the poses at indices 0, 5, 10, … . The complete export still requests stride 1. Both modes decode audio at the original 48 kHz using an offline context instead of opening an output device just to decode a file; the downstream 16 kHz resample is unchanged.

| Measured on M4 / Chrome 159 | Before | After |
|---|---:|---:|
| Warm Piper synthesis, ms per second of generated speech | 116–118 (1 thread) | 61 (2 threads), **35** (4 threads) |
| Plan a 12.36 s clip for live playback, median | 591 ms / 309 stitch calls | **218 ms / 62 calls** |
| Of that plan, time outside the JS network bridge¹ | 94 ms | **24 ms** |
| Audio decode + resample for the same clip, median | 8.1 ms | **6.0 ms** |

¹ The plan includes model execution; the bridge timer includes network calls and waiting, not just GPU arithmetic. Seven interleaved, seeded full-vs-live comparisons (including gestures and head-motion controls) matched **every retained source and driving keypoint bit**. The original and offline audio decode paths produced identical PCM in the browser check. A 40-frame 25 FPS export from fixed audio also matched the earlier decoded-frame checksums and encoded audio payload. Piper normally samples noise, so timing is normalized by actual output duration. Threaded TTS is not claimed to be bit-identical: in a separate zero-noise check, one vs. four threads differed by at most 1.6×10⁻⁶ in PCM sample value.

In a warm isolated-page fixed 5 FPS trial, a 10.30 s utterance started displaying **1.08 s after submit**: 429 ms TTS, 6 ms audio decode/resampling, 196 ms motion plan, 7 ms compositor setup, and 375 ms GPU preroll (the remainder includes display/audio scheduling). All 52 poses were presented. This improves time to speech and first frame, **not** sustained full-neural GPU generation FPS. The live metrics break these phases out for your hardware.

Reproduce the motion/PCM gate at `/browser/bench/host.html` and the 1/2/4/1-thread voice benchmark at `/browser/bench/host.html?stage=voice`. Use the isolated server for threaded results; the voice benchmark also reports the actual worker thread count.

### Faster full-neural warp (no pose approximation)

The original warp's nine 3×3×3 convolutions in the hourglass are expensive in ORT's generic Conv3D shader. `web/warp-kernels.js` packs the unchanged weights once and computes a 4×4 tile of independent outputs per invocation, reusing input and weight loads. It retains FP32 accumulation in the original tap/channel order, including the two-channel tail. Pooling, skip connections and nearest upsampling stay at the original shapes. ORT still runs the rest of the warp. The following measurements used the original ORT decoder; the optimized decoder is measured separately below.

Default on Apple Metal adapters; elsewhere the original ORT warp remains the default. `new Engine({optimizeWarp:false})` forces the reference, `true` explicitly tries the candidate. On each new portrait, the first optimized warp output is checked **bit for bit** against ORT before use. A mismatch, missing assets, unsupported model revision or kernel failure falls back to the original neural path, **not** an atlas. The first-frame check adds latency. The optimized warp uses about 103 MiB of additional persistent WebGPU buffers without `shader-f16`, or about 82 MiB with it, plus ORT session overhead. On supporting devices the repacked weights stay in their original FP16 storage format and widen on load; every dot product and sum still uses FP32. This storage optimization also applies to exact mode. `timings.speak.warp_backend` identifies which path actually ran.

Measured on a 10-core GPU Apple M4, Chrome 159, headless Metal:

| Same-input comparison | Original ONNX | Tiled FP32 |
|---|---:|---:|
| Warp only, median of 12 warmed runs in alternating order | 356.4 ms | 101.6 ms |
| Full neural render + mux, 40 frames, excluding setup and qualification | 27.01 s | 17.62 s |
| Typed-speech render + mux, 19 frames, including first-portrait qualification on the optimized pass | 12.81 s | 8.58 s |

All 14 tested warp feature tensors (two warmups plus 12 measured poses) matched in every FP32 bit. All 40 + 19 decoded frames and timestamps matched the corresponding reference runs. The 19-frame optimized trial still took **451 ms/frame**, far from the 41.67 ms real-time generation budget. A separate 3D-to-2D convolution experiment was faster than the reference but changed decoded pixels and was not enabled.

To reproduce, serve the repository as above. `/browser/bench/warp.html` benchmarks the warp alone; `/browser/bench/text-fidelity.html?verify=warp` compares two complete renders and fails if the candidate fell back. Compare downloaded `neural.mp4` and `text.mp4` with the frame checksum command above. `browser/export/split_warp.py path/to/warp.onnx` (Python ONNX 1.24) regenerates `web/warp/`: two small ONNX graph partitions and a manifest of weight offsets, pinned to the original download's SHA-256. Ship those files with the JS; no second set of trained weights is needed.

### Faster full-neural GPU decoder (exact mode)

The default exact text demo now uses `web/decoder-kernels.js` on Apple Metal when available. It computes all 74 learned convolutions with the original weights and resolution. It keeps intermediates in one layout, with a zero border, and reuses weights across four pixels and four output channels per thread. The weights widen from their original FP16 storage **before** FP32 multiplication. At the 4× nearest-neighbor expansion, phases 1 and 2 have identical 3×3 neighborhoods along each axis: compute the three unique phases, then restore the duplicate before the next convolution. No frame or distinct neighborhood is approximated. Fused modulation and residual kernels hand the rounded bias result to a neighboring lane via workgroup memory; simply fusing the arithmetic changed RGB bits and was rejected.

`new Engine({optimizeDecoder:false})` forces the original decoder. `true` explicitly tries the GPU implementation. The additional model asset is an ~12 KB manifest indexing the existing pinned download, not another set of weights. Persistent decoder buffers on the M4: **155.7 MiB** in addition to keeping the reference session. The runtime compares **all** raw RGB bits on the first frame of each new portrait, uses the original output if that check fails, and falls back to ORT on failure. This first-use check costs an extra decode; it is not included in the warmed decoder-only benchmark. See `timings.speak.decoder_backend` (`tiled-fp32` or `ort`).

Measured on a 10-core GPU M4, Chrome 159, headless Metal:

| Matched comparison | Original GPU decoder | Optimized GPU decoder |
|---|---:|---:|
| Decoder alone, median (12 warmed, alternating order, GPU completion timed) | 232.80 ms | **114.05 ms** |
| `face06`, 19 frames, render + mux | 6.34 s | **3.84 s** |
| `face04`, 47 frames, render + mux | 14.98 s | **9.12 s** |

The clip trials used the same optimized warp and checked identical keypoints in both passes. Both clips had **identical decoded frame checksums, timestamps and audio payloads**; the decoder-only gate also matched every FP32 bit in 14 raw RGB tensors. Two additional offline text trials rendered all 18 and 35 planned frames with the optimized decoder and made no post-setup HTTP requests. These are measured cases, not a universal equivalence or timing guarantee. The 47-frame clip generated at **5.15 FPS** (194 ms/frame); it plays at 25 FPS after rendering. **24 FPS generation is still unmet**, and the warp alone also exceeds that budget on this GPU.

Reproduce with `/browser/bench/decoder.html` and `/browser/bench/text-fidelity.html?verify=decoder` (append `&case=2` for the second portrait). The latter holds the warp fixed and refuses to call an ORT fallback an optimization. Use the decoded-frame diff command above for the two downloads. `python browser/export/decoder_manifest.py /path/to/published/decoder.onnx` regenerates `web/decoder/manifest.json`.

### Optional mixed FP16 decoder (not pixel-identical)

Keep the default for exact output. On the tested M4, the new exact GPU decoder is also faster than the previously measured ORT mixed decoder. The historical mixed-precision comparisons below used the original ORT decoder as the FP32 reference. To try lower precision, open **`/browser/web/text.html?precision=fp16`** or construct `new Engine({decoderPrecision:'mixed-fp16'})` before `init()`. It still evaluates warp and decoder for **every** pose, at full resolution. The 74 decoder convolutions reuse the existing half-stored kernels and round their inputs, biases and outputs to FP16; normalization, residual arithmetic, resize, sigmoid, the compositor, and warp computation remain FP32. This changes pixel values; it does not blend poses or repeat frames.

The opt-in graph (`web/mixed/decoder-fp16.onnx`, ~164 KiB) references the existing pinned decoder weights by byte offset. The engine keeps the original FP32 session for fallback. It checks the first decoded face of each portrait against the reference in raw RGB before paste-back (RMS ≤0.005 and max ≤0.05 on [0,1]). Every mixed output also gets a non-finite/range check and a check for entirely saturated sampled pixels. If a check fails, it uses FP32 for that frame and the rest of the session. These are gross-error safeguards, not a guarantee of perceptual or per-frame parity. Unsupported `shader-f16`, incompatible weights or initialization failure also leave FP32 active. Check `timings.speak.decoder_precision` for the mode actually used.

[Watch the synchronized comparison, with mouth close-ups](../docs/demo/mixed-decoder-comparison.mp4). On the 10-core GPU M4 in Chrome 159, “Bob bought two purple mugs” yielded 49 identical motion frames and an identical audio track. With the same optimized warp, **render + mux took 16.04 s in FP32 vs 13.48 s mixed** (327 vs 275 ms/frame, including first-use checks, excluding model setup and TTS). FFmpeg SSIM between the encoded outputs was 0.993 full-frame and **0.991** in the 220×120 mouth crop on `face06`. This is a single-clip image measure, not a lip-sync score or a 24 FPS generation result. A second portrait also rendered offline using mixed precision.

In isolated trials the decoder fell from ~237 to ~189 ms. Keeping most *other* decoder activations in half precision was faster (~157 ms) but produced a black face on real speech and was rejected. Half-precision arithmetic in the warp also changed the reference features; only its lossless weight-storage change is enabled.

Reproduce the decoder comparison at `/browser/bench/text-fidelity.html?verify=fp16`; it checks matched motion, leaves the warp fixed and refuses to report an FP16 result if the decoder fell back. `python browser/export/mixed_decoder.py /path/to/published/decoder.onnx` regenerates the overlay (ONNX 1.24, NumPy). Ship the overlay with the demo; do not replace the reference decoder.

### Can FP8 make the browser renderer smaller or faster?

**Smaller decoder download: yes. Faster generation on this M4: no measurable gain.** These are research artifacts, not a new default or an FP8 compute mode. The tested Chrome/WebGPU path has FP16 shaders but no native FP8 convolution. The exporter encodes all 74 decoder kernels as one byte per weight (E4M3FN FP8 or symmetric INT8), with a separate FP32 scale per output channel. A constant lookup/scale/cast in the ONNX graph reconstructs FP16 weights for the existing mixed-precision convolutions. Activations and the warp are not quantized further in this test.

[Watch FP16 vs FP8 weight storage with mouth close-ups](../docs/demo/fp8-storage-comparison.mp4). One M4/Chrome 159 run, `face06`, 48 matched driving frames, same synthesized “Bob bought two purple mugs” audio. Decoder times exclude the first two calls and fence the GPU **before and after** the timed call. SSIM is the decoded 220×120 mouth crop vs the FP32-compute reference; the error column is the largest raw RGB difference on [0,1] observed on **every eighth frame**, before compositing.

| Decoder | Model-file bytes¹ | Median decoder ms | Render + mux, s² | Mouth SSIM | Peak sampled RGB error |
|---|---:|---:|---:|---:|---:|
| Original FP32 compute | 31,097,525 | 239.9 | 15.82 | reference | 0 |
| Mixed FP16 | same + 167,417 | 191.8 | 13.14 | 0.9906 | 0.0275 |
| FP8 weights → FP16 conv | 15,712,965 | 191.6 | 13.10 | 0.9900 | 0.1263 |
| INT8 weights → FP16 conv | 15,712,965 | 196.2 | 13.33 | 0.9904 | 0.0349 |

¹ Uncompressed standalone decoder file or original + overlay, not whole-app bytes or GPU working memory. Keeping the original for an offline reference/fallback would also retain its download cost. ² Includes the benchmark's sampled readbacks; excludes model load, TTS and portrait setup. Each candidate runs directly so fallback cannot disguise precision loss. FP8 passed the existing mixed mode's **first-frame** RGB thresholds on this clip but exceeded the 0.05 peak threshold on a later sampled frame. On `face04` with a different utterance (42 frames), FP8 also **failed the first-frame check** (peak RGB error 0.0791); INT8 passed (0.0201). Decoder medians were 193.8 ms FP16, 191.1 ms FP8-stored and 193.7 ms INT8-stored. Similar mouth SSIM is not pixel parity or proof of perceptual lip sync.

Separate synthetic warp probes: storing packed E4M3FN directly on GPU and unpacking in the convolution loop reduced weight-buffer bytes but measured 86.4 ms vs 81–84 ms with the existing FP16-stored weights. An experimental W8A8 integer-dot kernel with per-layer dynamic activation scaling also lost here (106.5 vs 80–81 ms). Neither kernel is in the product. For bandwidth-limited distribution, INT8 storage is worth further qualification; for the 24 FPS generation goal, neither decoder packaging change addresses the arithmetic bottleneck.

Reproduce with the existing ONNX export environment (tested with ONNX 1.24, NumPy 2.5, ml_dtypes 0.7). Put the pinned published `web/decoder.onnx` in `browser/web/models/decoder.onnx`, then run:

```sh
for fmt in fp8 int8; do
  python browser/export/packed_decoder.py browser/web/models/decoder.onnx --format "$fmt" -o "browser/web/models/decoder-$fmt.onnx"
done
python browser/export/test_packed_decoder.py
```

Serve the repository as above and open `/browser/bench/packed-decoder.html`. The benchmark verifies the frame count and driving keypoints and offers the four matched clips for download. `?case=2` selects a second portrait and utterance. Large generated models are intentionally not committed. The exact and opt-in mixed demo paths are unchanged.

### Historical atlas prototype trials (not the current text demo)

The figures below are for the **rejected approximate renderer** at commit `04fea68`. Do not use them to estimate full-neural performance.

Two fresh browser profiles, default `face06.jpg` and a second run switching to `face04.jpg` **offline**. Model/runtime loading plus synthesizing calibration took 17.0–18.4 s; each 18-pose portrait atlas took another 11.2–11.5 s. Those are one-time costs for the session and portrait respectively. Timings below are observed ranges across those two portraits, not worst-case bounds. Piper can produce slightly different durations per run.

| Prompt (`bench/text-trials.mjs` at `04fea68`) | Audio length | Local TTS | Motion plan incl. resampling | Submit → first AV |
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
Left is the original per-frame **warp + decoder** method on the current compositor. Right is the previous text prototype’s **reused calibration atlas**: 18 poses from a different passage, with the three nearest blended per output frame. The prompt was “Bob bought two purple mugs. Watch my mouth when I say five, nine, and wow.” Both clips use one Piper recording, the same portrait, identical source and driving keypoints, and the same 147 timestamps at 25 Hz. The atlas was not fitted to this prompt.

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
