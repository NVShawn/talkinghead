"""Offline Chatterbox Turbo teacher. Inputs: local model snapshot, authorized WAV and prompt lists."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import soundfile as sf
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('snapshot', 'reference', 'out'):
        p.add_argument('--' + arg, required=True, type=Path)
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    # Resuming a different reference or edited prompts must not silently reuse old WAVs.
    specs = {'reference_sha256': hashlib.sha256(a.reference.read_bytes()).hexdigest(),
             'snapshot': a.snapshot.resolve().name,
             'prompts': {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in ('heldout.txt','prompts.txt')}}
    a.out.mkdir(parents=True, exist_ok=True)
    provenance = a.out / 'teacher-inputs.json'
    if provenance.exists():
        if json.loads(provenance.read_text()) != specs:
            raise ValueError('Teacher inputs changed; choose a fresh output directory')
    elif any(a.out.iterdir()):
        raise ValueError('Cannot verify existing corpus; choose a fresh output directory')
    else:
        provenance.write_text(json.dumps(specs, indent=2) + '\n')
    model = ChatterboxTurboTTS.from_local(a.snapshot, device='cuda')
    model.prepare_conditionals(str(a.reference))
    seen = set()
    for split, promptfile in [('heldout', 'heldout.txt'), ('train', 'prompts.txt')]:
        dst = a.out / split
        dst.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, line in enumerate((here / promptfile).read_text().splitlines()):
            text = line.strip()
            if not text:
                continue
            assert text not in seen and '|' not in text
            seen.add(text)
            name = f'{i:03}.wav'
            path = dst / name
            if not path.exists():
                seed = i + (2000 if split == 'heldout' else 1000)
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
                start = time.monotonic()
                with torch.inference_mode():
                    samples = model.generate(text).detach().float().cpu().numpy().reshape(-1)
                if not np.isfinite(samples).all() or len(samples) < model.sr // 3 or not np.any(np.abs(samples) > .005):
                    raise ValueError(f'Bad teacher waveform: {split}/{name}')
                tmp = path.with_suffix('.partial.wav')
                sf.write(tmp, samples, model.sr, subtype='PCM_16'); tmp.replace(path)
                print(f'{split}/{name} {len(samples)/model.sr:.2f}s in {time.monotonic()-start:.2f}s', flush=True)
            rows.append(f'{name}|{text}')
        (dst / 'metadata.csv').write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
