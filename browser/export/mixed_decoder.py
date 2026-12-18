"""Build the optional FP16-convolution overlay for the pinned decoder.

python browser/export/mixed_decoder.py /path/to/published/web/decoder.onnx
The FP32-IO model reuses all the original weights; no second large model download.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, external_data_helper, helper as h, numpy_helper as nh

DIGEST = 'f5a6d96bf239bcc866c80055df2450be39233d28f677b8e33a917886fa286541'


def export(path, out):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Expected the pinned decoder.onnx')
    m = onnx.load_model_from_string(raw)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    upcasts = {n.output[0]: n.input[0] for n in g.node if n.op_type == 'Cast' and n.input[0] in inits
               and inits[n.input[0]].data_type == T.FLOAT16}
    nodes, casts = [], {}
    for n in g.node:
        if n.op_type != 'Conv':
            nodes.append(n)
            continue
        x, weight, *bias = n.input
        if x not in casts:
            casts[x] = x + '_fp16_input'
            nodes.append(h.make_node('Cast', [x], [casts[x]], to=T.FLOAT16))
        for b in bias:
            if b not in casts:
                casts[b] = b + '_fp16_bias'
                g.initializer.append(nh.from_array(nh.to_array(inits[b]).astype(np.float16), casts[b]))
        y = n.output[0]
        n.input[:] = [casts[x], upcasts[weight], *(casts[b] for b in bias)]
        n.output[0] = y + '_fp16_conv'
        nodes.extend([n, h.make_node('Cast', [n.output[0]], [y], to=T.FLOAT)])
    needed = {name for n in nodes for name in n.input}
    del g.node[:]
    g.node.extend(n for n in nodes if not (n.op_type == 'Cast' and n.output[0] in upcasts and n.output[0] not in needed))
    kept = [i for i in g.initializer if i.name in needed]
    del g.initializer[:]
    g.initializer.extend(kept)
    del g.value_info[:]
    onnx.checker.check_model(m, full_check=True)
    # Original weights were stored as half then upcast by the FP32 graph. These slices
    # are unchanged for both the FP32 and FP16 convolutions in the mixed graph.
    half_weights = set(upcasts.values())
    linked = set()
    for t in g.initializer:
        if t.name in half_weights:
            offset = raw.find(t.raw_data)
            assert t.raw_data and offset >= 0
            external_data_helper.set_external_data(t, 'decoder.onnx', offset=offset, length=len(t.raw_data))
            t.ClearField('raw_data')
            linked.add(t.name)
    assert linked == half_weights and len(linked) == 74
    assert sum(n.op_type == 'Conv' and n.output[0].endswith('_fp16_conv') for n in g.node) == 74
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(m.SerializeToString())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('decoder', type=Path)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'web/mixed/decoder-fp16.onnx')
    args = p.parse_args()
    export(args.decoder, args.out)
