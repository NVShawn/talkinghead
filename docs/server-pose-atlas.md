# Server-prepared facial poses for a blend-only browser client

**Finding:** Given a bank of poses for a portrait and driving keypoints for an utterance, computing blend weights took less than 0.5 ms for an entire 11.6-second clip on an Apple M4. If the input is raw speech, size the server around **audio-to-motion inference**, not pose matching.

**Status:** Research note, not a shipped server API. Commit `8b010d6` implements in-memory atlas generation and reuse in the browser. See the [browser measurements and reproduction steps](../browser/README.md#choosing-speed-or-fidelity) for the 24 FPS gate. On the M4, the first atlas took 8.73 s to prepare; the fresh and reused atlas runs generated 29.3 and 215.2 FPS respectively after registration. Neither is a measurement of a networked client.

## What would move across the network?

| When | Proposed server output | Client work |
|---|---|---|
| Once per portrait | Versioned atlas of representative face images, base photo, crop dimensions, sampling maps and mask | Download, cache, upload textures to the GPU |
| Once per utterance | Audio plus a track keyed to that atlas version: three layer indices and three blend weights per frame | Use the audio clock to select the frame; blend and composite to canvas |

Keep the matching keypoint bank on the server. Atlas layer order must match the track; a rebuilt atlas needs a new ID. At a fixed 25 Hz, three one-byte indices and three quantized one-byte weights would cost **150 bytes/s** before headers, excluding audio and portrait assets. This is a wire-format estimate, not a measured payload. The current matcher returns floating-point weights; a wire implementation should normalize decoded weights and check the resulting images against the float path.

This split removes neural inference, Pyodide, and MP4 encoding from interactive playback on the client. It moves, rather than eliminates, the one-time neural render cost. A precomputed track can be served directly for repeated speech; for a single fixed portrait and utterance, compare against simply serving a video. If microphone audio must stay on the device, the audio-to-motion step cannot be offloaded this way.

## What was actually timed?

Apple M4, Node v26.3.0, one CPU process, synthetic 63-coordinate driving poses. Each sample matched **all 290 frames** against an existing bank using [`planPoses(kp, {bank})`](../browser/web/pose-atlas.js). After 15 warm-up calls, 100 calls per bank size were timed. No GPU, model inference, atlas build, serialization or network traffic was included.

| Existing layers | Median ms / clip | p95 ms / clip |
|---:|---:|---:|
| 15 | 0.216 | 0.243 |
| 32 | 0.438 | 0.449 |

For comparison, the warm browser run spent **555 ms** on audio decode and motion planning for 11.6 s of speech (~48 ms per second of audio). That is a browser measurement, **not** server request latency, throughput under concurrency, or time to first audio. The current planner consumes the whole clip.

Reproduce the matching benchmark from the repository root:

```sh
node --input-type=module <<'JS'
import {planPoses} from './browser/web/pose-atlas.js';
let seed = 137;
const poses = n => Float32Array.from({length: n * 63}, () =>
  ((seed = Math.imul(1664525, seed) + 1013904223 | 0) >>> 0) / 4294967296);
for (const layers of [15, 32]) {
  const kp = poses(290), bank = poses(layers), ms = [];
  for (let i = 0; i < 115; i++) {
    const start = performance.now();
    planPoses(kp, {bank});
    if (i >= 15) ms.push(performance.now() - start);
  }
  ms.sort((a, b) => a - b);
  console.log({layers, median_ms: ms[50], p95_ms: ms[94]});
}
JS
```

## Where to resume

The smallest useful experiment is to export **one existing portrait atlas and one track**, then play them in a browser without loading any models. Compare the same frames with in-memory rendering to catch layer-order, color, sampling-map and weight-quantization errors. Measure cold download/upload-to-first-frame separately from warm frame deadlines. Before choosing this over video, also measure atlas bytes, lip sync on utterances not used to build the atlas (missing expressions and blurred teeth are known risks), and audio-to-motion latency under the intended server load.
