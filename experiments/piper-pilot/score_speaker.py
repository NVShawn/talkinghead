"""Descriptive speaker-embedding cosine, not human similarity or independent verification."""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from safetensors.torch import load_file
from chatterbox.models.voice_encoder import VoiceEncoder


def main():
    p = argparse.ArgumentParser()
    for k in ('encoder', 'reference', 'heldout', 'trial', 'output'):
        p.add_argument('--' + k, required=True, type=Path)
    a = p.parse_args()
    ve = VoiceEncoder().eval()
    ve.load_state_dict(load_file(a.encoder))

    def emb(path):
        wav, sr = librosa.load(path, sr=16000)
        with torch.inference_mode():
            e = np.asarray(ve.embeds_from_wavs([wav], sample_rate=sr)).reshape(-1)
        return e / np.linalg.norm(e)

    ref = emb(a.reference)
    rows = []
    for i in range(3):
        teacher = emb(a.heldout / f'{i:03}.wav')
        row = {'index': i, 'teacher_to_reference': float(teacher @ ref)}
        for label in ('base', 'student'):
            e = emb(a.trial / f'{label}-{i}.wav')
            row[label + '_to_reference'] = float(e @ ref)
            row[label + '_to_teacher'] = float(e @ teacher)
        rows.append(row)
    report = {'rows': rows, 'mean': {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'index'}}
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['mean'])


if __name__ == '__main__':
    main()
