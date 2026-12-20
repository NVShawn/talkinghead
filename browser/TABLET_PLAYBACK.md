# Puck on tablets: audio or animation?

**The browser checks whether it can render the portrait at 2 FPS. Below 2 FPS it speaks without animation; at exactly 2 FPS or above it keeps video. Both results are saved.** Typing another sentence, starting a new clip, reloading the page or deploying a UI update does not require another benchmark with the same saved profile.

## Open the demo

For Puck on iPad, open **`/browser/web/puck-sequential.html`** on the demo's trusted HTTPS origin and tap **Speak and animate** (or **Speak** if audio only was already selected). Keep the page online; model downloads are cached, but a new worker can still need runtime libraries. Text, synthesis and rendering stay on the device. No server TTS or rendering service is needed.

The host needs the [installed Puck pilot package](../experiments/piper-pilot/README.md), which is not included in Git. From the repository root:

```sh
python3 browser/scripts/sync_pkg.py --package-only
python3 browser/scripts/serve.py --demo-only --port 8797 --voice-pilot
```

Use [tailnet-only HTTPS](README.md#serving-other-gpus-on-a-tailnet) for another device; do not expose the checkout or use public Funnel. Puck is opt-in. Other portraits still use the default LJSpeech voice unless a different voice is requested.

| Page | What to expect |
|---|---|
| `puck-sequential.html` | Synthesizes the whole sentence in a single-thread Piper worker and closes it before loading avatar models. A saved slow result skips avatar startup entirely. If video qualifies, the page renders replayable 5 FPS clips using the bundled example portrait. |
| `text.html?live=auto` | Uses the same cutoff. A qualifying renderer animates at an adaptive rate up to 24 FPS. A slow one opens `speech-only.html`, keeping the selected voice. Add `&voice=puck-pilot` for Puck and `&memory=low` for phase-by-phase model loading. |
| `voice-review.html?memory=low` | Puck listening examples and synthesis of new text; never needs avatar models or a GPU speed check. |
| `text.html` (no `live` option) | Explicit 25 FPS video export. The interactive cutoff does not prevent an intentionally slow export. Encoded playback FPS is not generation speed. |

## What is measured and remembered

On an unknown renderer, the app registers the portrait, renders one untimed warm-up frame, then times three complete FP32 warp, decoder and compositing frames. It waits for GPU completion. The **median** decides the route: **over 500 ms/frame** means audio only. Downloads, Piper startup, motion planning and encoding aren't in that timing. This is automatic; neither the manual **Benchmark this GPU** kernel comparison nor the separate [unattended kernel lab](KERNEL_LAB.md) is required.

- The decision and measured FPS belong to the browser origin, user agent, renderer revision and standard/low-memory profile. They are **not** keyed by sentence, portrait or UI build. The low-memory result saved by the previous release carries forward. A previous fast result that was never saved needs one measurement.
- On a video cache hit, avatar sessions still initialize, but the speed check does not run. Live playback starts from the saved FPS and adjusts using frames it already renders for display. On an audio-only hit, the avatar models are not initialized at all.
- **Retest animation speed** discards the routing result, not downloaded models. Retest after changing hardware or power settings if performance has changed. Changing the renderer revision or profile, resetting kernel choices, switching browsers/origins or removing site data can also require a new check. If persistent storage is blocked, the app tries session storage, then memory; reuse across visits is not guaranteed in that case.

## If the page speaks but shows no video

First check the outcome. `audio_only` with `reason:"measured"` is a successful result, not a video failure. `render_speed` reports the measured FPS; `cached:true` means it was reused. An **interrupted** check is different: no valid speed was recorded. If the tab closed or reloaded mid-check, it can offer audio only rather than immediately repeating the same work.

On the tablet's **video** route, Piper still speaks the text once. For long speech, the page chooses quiet boundaries and plans **at most two seconds of motion at a time**. No speech samples are dropped, but motion restarts at cuts and there can be a pause while the next clip renders. It encodes completed composited pixels into a native video with controls. Tap **Play** if autoplay is blocked. `voice_complete` means PCM exists; `video_clip` means a clip decoded and its first frame was checked—not that the person saw motion.

If the tab unexpectedly reloads, look for `previous_unfinished` (last stage, if session storage survived). For a caught failure, copy `stage_error`, the app build, browser and iPadOS version. A reload during planning is **not** proof of a particular memory limit. Close other avatar/lab tabs before retrying; don't clear the model cache. See [tablet startup troubleshooting](README.md#tablet-startup-motion_extractor-out-of-memory) for WebGPU versus Piper WASM allocation errors, bundled-photo registration and the async motion planner.

## Verification

The affected iPad user confirmed routing worked. This does not establish peak memory or video performance for all iPads. Desktop tests exercised both sides: WebKit measured about 1.21 FPS and reused audio only without avatar startup; Chromium reused a 5.33 FPS result and displayed video with the qualification method disabled. A separate desktop WebKit test of the buffered renderer decoded a three-clip sentence and checked changing frames.

From the repository root, run the routing tests with `node --test browser/bench/speech-gate.test.mjs browser/bench/tablet-clips.test.mjs`. For end-to-end checks, make Playwright available to the bench scripts, install its WebKit browser, and start the `--demo-only --voice-pilot` server above:

```sh
# Slow-profile migration: Puck audio with no avatar resources requested
node browser/bench/speech-only.mjs http://127.0.0.1:8797/browser/web/
# Video-capable Chrome: render on the second visit with the speed probe disabled
node browser/bench/reuse-speech-speed.mjs 'http://127.0.0.1:8797/browser/web/text.html?live=auto&voice=puck-pilot'
# Exercise the tablet page's actual decision on desktop WebKit
node browser/bench/voice-first.mjs http://127.0.0.1:8797/browser/web/puck-sequential.html
```

The Chrome check expects a renderer that qualifies for video; set `CHROME_BIN` if Chrome isn't at the default macOS location. These checks do not substitute for testing on the target device.
