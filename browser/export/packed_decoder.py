"""Experimental weight-only FP8 / INT8 decoder, NOT native 8-bit inference.

python browser/export/packed_decoder.py /path/to/published/decoder.onnx --format fp8 -o decoder-fp8.onnx
Consumes the checked-in mixed-FP16 overlay; folds its original convolution weights
into a self-contained install artifact. The exact and mixed demo defaults are unchanged.
"""
import argparse
import hashlib
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from mixed_decoder import DIGEST

OVERLAY = Path(__file__).resolve().parents[1] / 'web/mixed/decoder-fp16.onnx'


def quantize(weight, fmt):
    w = weight.astype(np.float32)
    peak = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
    limit = {'fp8': 448, 'int8': 127}[fmt]
    scale = np.where(peak > 0, peak / limit, 1).astype(np.float32).reshape(-1, 1, 1, 1)
    x = np.clip(w / scale, -limit, limit)
    if fmt == 'fp8':
        codes = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        assert not np.any((codes & 127) == 127), 'NaN code in finite E4M3FN weights'
    else:
        codes = np.rint(x).astype(np.int8).view(np.uint8)
    return codes, scale


def export(source, dest, fmt):
    if dest.resolve() in (source.resolve(), OVERLAY.resolve()):
        raise ValueError('Write the experimental model to a separate output file')
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Expected the pinned decoder.onnx')
    m = onnx.load(OVERLAY, load_external_data=False)
    g = m.graph
    table = np.arange(256, dtype=np.uint8).view({'fp8': ml_dtypes.float8_e4m3fn, 'int8': np.int8}[fmt]).astype(np.float32)
    table = np.nan_to_num(table)  # 0x7f and 0xff are never emitted by the FP8 packer
    inits = [nh.from_array(table, 'weight_decode_table')]
    unpack = []
    for t in g.initializer:
        if t.data_location != T.EXTERNAL:
            inits.append(t)
            continue
        ref = {item.key: item.value for item in t.external_data}
        assert ref['location'] == 'decoder.onnx' and t.data_type == T.FLOAT16
        n = t.name
        w = np.frombuffer(raw, '<f2', count=int(ref['length']) // 2, offset=int(ref['offset'])).reshape(t.dims)
        codes, scale = quantize(w, fmt)
        inits.extend([nh.from_array(codes, n + '_codes'), nh.from_array(scale, n + '_scale')])
        # All four ops have constant inputs. Use standard opset-17 types and recover
        # FP16 weights for the existing mixed graph; no unsupported FP8 Conv operator.
        unpack.extend([h.make_node('Cast', [n + '_codes'], [n + '_index'], to=T.INT32),
                       h.make_node('Gather', ['weight_decode_table', n + '_index'], [n + '_unscaled'], axis=0),
                       h.make_node('Mul', [n + '_unscaled', n + '_scale'], [n + '_value']),
                       h.make_node('Cast', [n + '_value'], [n], to=T.FLOAT16)])
    assert len(unpack) == 4 * 74
    nodes = unpack + list(g.node)
    del g.initializer[:]
    g.initializer.extend(inits)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m, full_check=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, dest)
    print(f'{fmt}: {dest.stat().st_size:,} bytes, standalone vs {len(raw):,} for published decoder')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--format', choices=['fp8', 'int8'], required=True)
    p.add_argument('-o', '--out', type=Path, required=True)
    args = p.parse_args()
    export(args.source, args.out, args.format)
