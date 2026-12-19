"""Fixed local ASR probe for the three held-out lines; teacups/tea cups counts as a difference."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel


def words(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", s.lower())


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def main():
    p = argparse.ArgumentParser()
    for k in ('model', 'heldout', 'trial', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    args = p.parse_args()
    model = WhisperModel(str(args.model), device='cpu', compute_type='int8', cpu_threads=4, local_files_only=True)
    rows = []
    for i, target in enumerate(Path(__file__).with_name('heldout.txt').read_text().strip().splitlines()):
        for label in ('teacher', 'base', 'student'):
            path = args.heldout / f'{i:03}.wav' if label == 'teacher' else args.trial / f'{label}-{i}.wav'
            pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'])
            segs, _ = model.transcribe(np.frombuffer(pcm, dtype='<f4'), language='en', temperature=0.0, beam_size=5, condition_on_previous_text=False, vad_filter=False)
            heard = ' '.join(s.text.strip() for s in segs)
            rows.append(dict(index=i, label=label, target=target, asr=heard, words=len(words(target)), edits=edits(words(target), words(heard))))
    report = {'rows': rows, 'wer': {label: sum(r['edits'] for r in rows if r['label']==label) / sum(r['words'] for r in rows if r['label']==label) for label in ('teacher','base','student')}}
    args.output.write_text(json.dumps(report, indent=2)+'\n'); print(report['wer'])


if __name__ == '__main__':
    main()
