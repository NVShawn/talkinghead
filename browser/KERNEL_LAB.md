# Unattended browser GPU lab

This is a **separate tailnet page**, not remote access to someone's browser or the normal talking portrait. Open the lab root in a WebGPU-capable browser and leave the tab visible. Opening it enrolls that tab; the first decoder comparison starts without a click. The page shows a short device/session ID, progress, current build and last report. **Pause testing**, hide the page, or close it to stop accepting work. A submitted GPU operation may finish before cancellation. Keep the phone awake; this does not work around browser/OS suspension. Enrollment expires after eight hours.

If an iPad shows **not enrolled / Resume testing**, open the HTTPS root in Safari rather than refreshing an old build-specific URL, then tap **Resume testing** once. A paused tab retains its choice in session storage. Enrollment errors on current builds show a persistent reason; `origin-null` or `origin-mismatch` is an HTTP enrollment problem, not a failed GPU kernel. Use the configured hostname and port. The page uses a same-origin referrer policy for enrollment so WebKit sends the actual Origin; the server still rejects missing, opaque and other origins.

## What runs automatically

* Each pass uses deterministic synthetic features, the pinned original ORT WebGPU graph and **one** shipped candidate. No portrait, microphone, voice, TTS, speech plan or production kernel choice is involved. The first decoder download is about 31 MB, plus the runtime; warp weights are fetched only for warp jobs. A separate origin has its own browser model cache.
* Each side has one warm-up and two measured runs, in alternating order. Timings fence GPU completion. In `reference_ms` and `candidate_ms`, **element 0 is warm-up**; compare the remaining two. Treat small differences with caution and repeat passes. If the candidate is unsupported, record the reason and measure the reference alone.
* `diff` contains scalar summaries of full FP32 tensor comparisons (including the warm-up): number of differing bit patterns, first differing offset, nonfinite count, signed-zero differences, max finite ULP distance, maximum absolute error and RMS. A nonfinite result or **any** differing bit fails parity. No tensor contents are uploaded.
* A mismatch on the automatic full decoder job triggers a bounded sequence of **prefix comparisons**: `fc`, `middle0`, `middle5`, `up0`, `up1`. At the first failing sampled boundary it tries the split-epilogue version; if that passes, it tests the entire split decoder. These checkpoints narrow the search; they do not identify a unique failing instruction. Extracted reference prefixes can be optimized differently by ORT. Always confirm on the complete graph and then on matched real portraits before promotion.
* Once that sequence finishes, the page waits. It does not continuously burn GPU cycles, silently change the normal demo, or automatically promote a candidate. Additional queued jobs and published builds run without someone pressing a button on the device.

## Operator: start and publish

From the repo root (Python 3.10+):

```sh
python3 browser/scripts/kernel_lab.py publish
python3 browser/scripts/kernel_lab.py serve --port 8804 --origin https://YOUR-HOST.YOUR-TAILNET.ts.net:8444
# Another terminal; choose an unused port and keep this tailnet-only:
tailscale serve --bg --https=8444 http://127.0.0.1:8804
```

Share the HTTPS **root** URL with testers. For local-only testing use `--origin http://127.0.0.1:8804` and open that exact origin instead. The origin check on browser POSTs is intentional. `--state /path/to/private/state` goes **before** the subcommand; default is `~/.local/state/talkinghead-kernel-lab`. The host CLI and server use the same SQLite file. Only the allowlisted static snapshots under `builds/` are served, never the database or checkout.

## Operator: iterate on a particular GPU

```sh
python3 browser/scripts/kernel_lab.py devices                   # ID, adapter, last contact
python3 browser/scripts/kernel_lab.py summary --device TAB_ID    # warmed medians + worst numeric error
python3 browser/scripts/kernel_lab.py results --device TAB_ID    # all samples + build IDs
python3 browser/scripts/kernel_lab.py queue TAB_ID decoder:fc decoder-split:fc
python3 browser/scripts/kernel_lab.py queue TAB_ID warp warp-p2q4 warp-p4q8
python3 browser/scripts/kernel_lab.py results --job JOB_ID
python3 browser/scripts/kernel_lab.py cancel JOB_ID
```

For a new implementation, **edit and test the local source**, run `publish`, then queue the preset(s) on the desired tab ID. Publication snapshots the checked-out files and atomically updates the active build. An idle enrolled page polls about every four seconds, loads the new version and keeps its tab ID; a busy page finishes its pinned build first. Queued jobs for obsolete builds are marked superseded. Results are attributed to the build that actually claimed the job. No user reload is required. The normal demo and its saved ORT/tiled selections are a separate deployment.

Available presets: `warp` (4 pixels × 4 channels per invocation), `warp-p2q4`, `warp-p4q8`, `decoder` (fused), `decoder-split` (separate modulation/residual passes). Both decoder names accept `:fc`, `:middle0`, `:middle5`, `:up0`, `:up1`. Prefix ONNX files contain graph structure and small constants, not another set of trained weights; regenerate with `python browser/export/decoder_checkpoints.py path/to/pinned/decoder.onnx` in the ONNX export environment.

## Boundaries and operations

Job creation, publishing, device listing, cancellation and result retrieval are **local CLI operations**. The browser protocol only supports enrollment, claim/poll, heartbeat and result submission. Jobs cannot carry JS, WGSL, shell commands, URLs, model paths or arbitrary parameters. Browser writes require the configured origin; after enrollment they also require a tab-scoped bearer token in session storage. The page cannot be framed. Do not expose the service with Funnel. GPU reports are measurements from participating clients, not device attestation.

There is at most one running job per tab, up to 16 waiting, and a five-minute client-side timeout checked between GPU operations. Abandoned claims expire after eight minutes, without automatic reexecution. Results/leases survive a server restart. Old snapshots and reports are kept locally for comparison; stop serving and remove the state directory to discard them. Stop the Python process and run `tailscale serve --https=8444 off` to withdraw the lab without affecting the portrait demo.

For integration testing with `puppeteer-core` installed in `browser/bench`, use `node browser/bench/kernel-lab.mjs LAB_URL` on the same host as the controller. `LAB_SWEEP=1` also exercises the upper decoder prefixes, full split decoder and alternate warp tiles. Python queue/protocol tests: `python3 browser/scripts/test_kernel_lab.py`; numerical/preset tests: `node --test browser/bench/lab-pass.test.mjs`.
