"""Emit weight-free reference decoder prefixes for the device lab. Run with pinned decoder.onnx."""

import argparse
import hashlib
from pathlib import Path

import onnx
from mixed_decoder import DIGEST
from onnx import external_data_helper, utils


def export(source, dest):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the published decoder.onnx")
    model = onnx.shape_inference.infer_shapes(onnx.load_model_from_string(raw))
    dest.mkdir(parents=True, exist_ok=True)
    for name, node in [
        ("fc", "/fc/Conv"),
        ("middle0", "/G_middle_0/Add"),
        ("middle5", "/G_middle_5/Add"),
        ("up0", "/up_0/Add"),
        ("up1", "/up_1/Add"),
    ]:
        target = node + "_output_0"
        # Extractor may share tensor protos with the original; serialize the slice before editing it.
        part = onnx.load_model_from_string(
            utils.Extractor(model).extract_model(["feat"], [target]).SerializeToString()
        )
        onnx.checker.check_model(part)
        for t in part.graph.initializer:
            if t.raw_data:
                pos = raw.find(t.raw_data)
                assert pos >= 0
                external_data_helper.set_external_data(t, "decoder.onnx", offset=pos, length=len(t.raw_data))
                t.ClearField("raw_data")
        (dest / f"{name}.onnx").write_bytes(part.SerializeToString())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "web/lab-refs")
    a = p.parse_args()
    export(a.source, a.out)
