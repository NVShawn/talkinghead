"""Install a locally trained pilot for browser evaluation. Never checks weights or WAVs into Git."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def package(model, config, reference, teacher_dir, dest):
    h = hashlib.sha256()
    for p in (model, config):
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    revision = h.hexdigest()
    out = dest / revision
    out.mkdir(parents=True, exist_ok=True)
    lines = Path(__file__).with_name('heldout.txt').read_text().strip().splitlines()
    assert len(lines) == 3
    shutil.copyfile(model, out / 'voice.onnx')
    shutil.copyfile(config, out / 'voice.onnx.json')
    shutil.copyfile(reference, out / 'reference.wav')
    for i in range(len(lines)):
        shutil.copyfile(teacher_dir / f'{i:03}.wav', out / f'teacher-{i}.wav')
    (dest / 'manifest.json').write_text(json.dumps(dict(version=1, character='puck', revision=revision, heldout=lines, has_reference_audio=True), indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('model', 'config', 'reference', 'teacher-dir'):
        p.add_argument('--' + n, required=True, type=Path)
    p.add_argument('--dest', type=Path, default=Path(__file__).resolve().parents[2] / 'browser/web/voice-pilot')
    a = p.parse_args()
    package(a.model, a.config, a.reference, a.teacher_dir, a.dest)
