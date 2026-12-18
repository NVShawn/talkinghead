"""Reproduce the two small ONNX partitions and kernel manifest in web/warp/.

python browser/export/split_warp.py /path/to/published/web/warp.onnx
No retraining, republished weights or run-time Python model conversion. The ONNX partitions
and the WGSL kernels read their original initializer bytes from the same pinned download.
"""
import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, external_data_helper, shape_inference
from onnx.utils import Extractor

DIGEST = '3dd0f1475e1c101b9f4085d65d7fb7e859830e7f7bb3358c0b20f8f9fcf32f31'
PREFIX = '/dense_motion_network/'
VOLUME = PREFIX + 'Reshape_14_output_0'
GRID = PREFIX + 'Concat_1_output_0'
PRED = PREFIX + 'hourglass/decoder/Relu_output_0'


def export(path, out):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Expected the pinned browser warp.onnx, not a different model revision')
    model = shape_inference.infer_shapes(onnx.load_model_from_string(raw))
    out.mkdir(parents=True, exist_ok=True)
    ex = Extractor(model)
    rename = {VOLUME: 'volume', GRID: 'grid', PRED: 'prediction'}

    def span(tensor):
        data = tensor.raw_data
        offset = raw.find(data)
        assert data and offset >= 0, tensor.name
        return offset, len(data)

    for name, inputs, outputs in [('head', ['f_s', 'kp_s', 'kp_d'], [VOLUME, GRID]),
                                  ('tail', ['f_s', GRID, PRED], ['feat'])]:
        part = ex.extract_model(inputs, outputs)
        onnx.checker.check_model(part)
        for vi in [*part.graph.input, *part.graph.output, *part.graph.value_info]:
            vi.name = rename.get(vi.name, vi.name)
        for n in part.graph.node:
            for keys in [n.input, n.output]:
                for i, key in enumerate(keys):
                    keys[i] = rename.get(key, key)
        for t in part.graph.initializer:
            if len(t.raw_data) > 4096:
                offset, length = span(t)
                external_data_helper.set_external_data(t, 'warp.onnx', offset=offset, length=length)
                t.ClearField('raw_data')
        (out / f'{name}.onnx').write_bytes(part.SerializeToString())

    tensors = {t.name: t for t in model.graph.initializer}
    layers = []
    for node in model.graph.node:
        if '/hourglass/' not in node.name or node.op_type != 'Conv':
            continue
        w, b = tensors[node.input[1] + '__h'], tensors[node.input[2]]
        oc, ic, *kernel = w.dims
        assert kernel == [3, 3, 3] and list(b.dims) == [oc]
        assert w.data_type == TensorProto.FLOAT16 and b.data_type == TensorProto.FLOAT
        layers.append(dict(ic=ic, oc=oc, weight=span(w), bias=span(b)))
    assert len(layers) == 9
    (out / 'manifest.json').write_text(json.dumps(dict(sha256=DIGEST, layers=layers), indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'web/warp')
    args = p.parse_args()
    export(args.model, args.out)
