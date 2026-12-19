# Character WAV → browser-native Piper: Puck pilot

**Listening decision: keep the epoch-48 “Piper after training” voice for Puck.** The accepted browser package revision (SHA-256 of ONNX + config) is `1a392491870b124691009890fbe0a749dc40159a188478b666d2bc3e77bdb7a4`. Use this artifact as Puck’s baseline rather than retraining it. This decision does not change the global default voice or qualify other characters.

**Pilot setup.** The only character-specific training input was Persona's authorized 15.85 s mono, 24 kHz `puck_voice_reference.wav`. No Kokoro weights, preset or character embedding were supplied. The shared Chatterbox Turbo teacher produced the paired speech. All training happened offline on one RTX PRO 4500 Blackwell Server Edition; playback runs in the existing browser WASM worker. No running Persona character/service was switched.

## What was measured

* `prompts.txt`: 64 original training lines, 192.08 s of synthetic audio. `heldout.txt`: three disjoint lines, 9.60 s of teacher speech, never used for optimizer updates. The checkpoint was chosen by a **fixed budget** (epoch 48), not by selecting on those three lines.
* Single-speaker **Bryce medium** warm start. Strict parameter load, new optimizers, batch 8, 48 epochs (384 minibatches / 768 generator + discriminator optimizer steps). Only about six vocoder passes over the waveform: this is a short adaptation run. No claim about generalization to arbitrary WAVs, accents or languages.
* Browser-ready student: **63,516,050-byte ONNX** + config. Held-out browser synthesis at 22,050 Hz, four WASM threads on the M4: **114–180 ms for 2.91–3.36 s of audio** (after voice load). A fresh live-portrait trial synthesized 6.65 s in 267 ms and presented 32/32 scheduled frames after disabling network access for playback.

| Mean speaker-embedding cosine, three held-out lines | To original reference | To same-line teacher |
|---|---:|---:|
| Chatterbox teacher | .909 | — |
| Piper before training | .701 | .681 |
| Piper after training | **.900** | **.919** |

The encoder is **Chatterbox's own** `ve.safetensors`, not independent evidence or a percentage of voice likeness. At fixed text the student moved toward both the reference and teacher. Whisper-small (local CPU INT8, English, beam 5) returned raw word-edit counts of teacher **3/30**, base **0/30**, student **1/30**. All observed edits were spelling/tokenization (`six` vs `6`, `teacups` vs `tea cups`), not evidence that one system was easier for people to understand. The actual waveforms are generated with normal inference noise. Use the listening page and new, longer text to assess timbre, prosody, skipped words and artifacts. See [`results.json`](results.json) for per-line transcripts, scores and timing.

## Reproduce

Use separate working directories per voice/run, and only reference audio authorized for training and distribution. Paths below assume a fresh writable `$RUN` and `$PILOT` set to this directory. The reference and generated recordings, checkpoints and exported weights are **not** committed to this repository.

1. **Teacher:** Chatterbox Turbo (`ResembleAI/chatterbox-turbo` snapshot `749d1c1a46eb10492095d68fbcf55691ccf137cd`). Run in a Chatterbox-compatible CUDA environment with `torch`, `numpy`, `soundfile` and the local snapshot. The pilot used an isolated instance of the existing Persona teacher image, with read-only mounts for the WAV and snapshot. No network or production TTS endpoint is needed.

   ```sh
   cd "$RUN"
   python "$PILOT/make_teacher.py" --snapshot "$CHATTERBOX_SNAPSHOT" --reference "$REFERENCE_WAV" --out corpus
   ```

   Inspect the teacher's output before a larger run: its text labels are the requested sentences, not independently transcribed training data. Do not reuse an old corpus directory for a different voice.

2. **Base checkpoint:** download `en/en_US/bryce/medium/bryce-3499.ckpt` as `base.ckpt` from [rhasspy/piper-checkpoints](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/df33c79f0e3150aad7c83e86b281fddf0c31bc41/en/en_US/bryce/medium). The trainer checks the SHA-256 and loads weights only. The [upstream model card](https://huggingface.co/datasets/rhasspy/piper-checkpoints/blob/df33c79f0e3150aad7c83e86b281fddf0c31bc41/en/en_US/bryce/medium/MODEL_CARD) lists the source dataset as public domain. Review applicable model, trainer and voice rights before redistribution.

3. **Train and export:** Python 3.12, torch 2.9.1+cu128, `piper-tts` 1.9.2, Lightning 2.5.6, ONNX and the upstream compiled `monotonic_align` extension are required. The inference wheel alone is not a trainer: follow [Piper's training setup](https://github.com/OHF-Voice/piper1-gpl/blob/cb32f9bd2cbb308aa01bb2c5503190654d22641d/docs/TRAINING.md) and check `from piper_tts.train.vits.monotonic_align import maximum_path` works. Use the matching source `core.pyx` to build the extension into `piper_tts/train/vits/monotonic_align/monotonic_align/` if the wheel lacks it.

   ```sh
   cd "$RUN"
   python "$PILOT/train_pilot.py" --epochs 48
   mkdir -p compare
   python -m piper_tts.train.export_onnx --checkpoint checkpoints/puck-048.ckpt --output-file compare/puck.onnx
   python -m piper_tts.train.export_onnx --checkpoint base.ckpt --output-file compare/base.onnx
   cp puck.onnx.json compare/puck.onnx.json
   ```

4. **Install and audition** on the browser demo host (copy artifacts there first if separate). From the talkinghead repo root, with `$RUN` pointing to those artifacts:

   ```sh
   assets=$(python3 experiments/piper-pilot/package.py --model "$RUN/compare/puck.onnx" --config "$RUN/puck.onnx.json" \
     --reference "$REFERENCE_WAV" --teacher-dir "$RUN/corpus/heldout")
   mkdir -p browser/web/models/puck-base
   cp "$RUN/compare/base.onnx" browser/web/models/puck-base/voice.onnx
   cp "$RUN/puck.onnx.json" browser/web/models/puck-base/voice.onnx.json
   python3 browser/scripts/sync_pkg.py --package-only
   python3 browser/scripts/serve.py --port 8793
   # In another terminal (set assets to the directory printed by package.py):
   npm install --prefix browser/bench --no-save puppeteer-core
   node browser/bench/voice-pilot.mjs http://127.0.0.1:8793 "$assets"
   ```

   The base control deliberately uses the same `en-us` phonemization and inference settings as the student, differing in weights. Open `/browser/web/voice-review.html` for teacher/base/student comparisons and free text. `/browser/web/text.html?live=auto&voice=puck-pilot` selects the student for the avatar. The default voice does not change. Only **single-speaker English eSpeak Piper** models are supported; the versioned same-origin model/config URLs use the existing worker model cache.

   For intentional **private tailnet** sharing, the documented demo-only server also takes `--voice-pilot` *after* packaging and generating listening examples. It stages the versioned student and nine generated WAVs only, not the raw reference, training set, base control weights or checkpoints. Without the flag, the demo-only snapshot does not include the pilot assets.

5. **Optional scores:** `score_words.py --model LOCAL_FASTER_WHISPER_SMALL --heldout "$RUN/corpus/heldout" --trial "$assets" --output words.json` (needs faster-whisper, NumPy, FFmpeg). `score_speaker.py --encoder LOCAL_VE_SAFETENSORS --reference "$REFERENCE_WAV" --heldout "$RUN/corpus/heldout" --trial "$assets" --output speaker.json` (Chatterbox Python environment). Listen before scaling the recipe: more samples from a poor teacher won't correct the speaker identity.
