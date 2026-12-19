"""Index the original decoder weights for the specialized FP32 WebGPU renderer.

python browser/export/decoder_manifest.py /path/to/published/decoder.onnx
Only the offset/shape table is emitted; all parameters remain in the pinned download.
"""
import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto as T

from mixed_decoder import DIGEST


def export(source, dest):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Expected pinned browser decoder.onnx')
    g = onnx.load_model_from_string(raw).graph
    inits = {t.name: t for t in g.initializer}

    def span(t):
        off = raw.find(t.raw_data)
        assert t.raw_data and off >= 0
        return [off, len(t.raw_data)]

    conv = {}
    for n in g.node:
        if n.op_type != 'Conv':
            continue
        name = n.input[1].removesuffix('.weight')
        w = inits[n.input[1] + '__h']
        oc, ic, kh, kw = w.dims
        assert w.data_type == T.FLOAT16 and kh == kw and kh in (1, 3)
        bias = None
        if len(n.input) == 3:
            b = inits[n.input[2]]
            assert b.data_type == T.FLOAT and list(b.dims) == [oc]
            bias = span(b)
        conv[name] = dict(ic=ic, oc=oc, k=kh, weight=span(w), bias=bias)
    assert len(conv) == 74
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(dict(sha256=DIGEST, conv=conv), indent=1) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('decoder', type=Path)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'web/decoder/manifest.json')
    a = p.parse_args()
    export(a.decoder, a.out)
