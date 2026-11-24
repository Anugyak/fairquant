"""Clipping-measurement tests, including the finding that motivates the module."""
from pathlib import Path

import numpy as np
import pytest

from fairquant.clipping import ClippingResult, clipping_disparity

ONNX = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"


def _r(group, rate):
    return ClippingResult(group=group, n_images=10, overall_rate=rate,
                          per_layer={}, above_rate=rate / 2, below_rate=rate / 2)


def test_disparity_is_one_when_equal():
    d = clipping_disparity([_r("A", 0.01), _r("B", 0.01)])
    assert d["ratio_max_min"] == pytest.approx(1.0)
    assert d["abs_gap"] == pytest.approx(0.0)


def test_disparity_identifies_worst_group():
    d = clipping_disparity([_r("A", 0.01), _r("B", 0.03), _r("C", 0.02)])
    assert d["max_group"] == "B"
    assert d["min_group"] == "A"
    assert d["ratio_max_min"] == pytest.approx(3.0)


def test_disparity_handles_single_group():
    d = clipping_disparity([_r("A", 0.01)])
    assert "ratio_max_min" not in d
    assert d["per_group_rate"] == {"A": 0.01}


def test_disparity_handles_zero_rate_without_dividing_by_zero():
    d = clipping_disparity([_r("A", 0.0), _r("B", 0.02)])
    assert np.isfinite(d["ratio_max_min"])


@pytest.mark.skipif(not ONNX.exists(), reason="buffalo_l not downloaded")
def test_clipping_requires_calibration_first():
    from fairquant.onnx_quant import OnnxFakeQuantModel

    from fairquant.clipping import measure_clipping

    m = OnnxFakeQuantModel(str(ONNX), w_bits=None, a_bits=8)
    with pytest.raises(ValueError):
        measure_clipping(m, [], group="A", n_images=0)


@pytest.mark.skipif(not ONNX.exists(), reason="buffalo_l not downloaded")
def test_clipping_alone_destroys_arcface():
    """The finding this whole module rests on.

    Clipping activations to the calibrated range -- with NO quantization -- collapses
    ArcFace. Only ~0.2% of activations lie outside the p99.9 range, but they carry the
    identity signal. This is why the calibration range functions as a damage mechanism,
    and why `clip_to_calibration` defaults to False.
    """
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    from fairquant.onnx_quant import OnnxFakeQuantModel

    rng = np.random.default_rng(0)
    x = ((rng.integers(0, 255, (8, 112, 112, 3)).astype(np.float32) - 127.5) / 127.5)
    x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    base = OnnxFakeQuantModel(str(ONNX))
    ref = base.embed([x])

    cal = OnnxFakeQuantModel(str(ONNX), w_bits=None, a_bits=8, act_percentile=99.9)
    cal.calibrate([x])

    g = onnx.load(str(ONNX))
    inits = {i.name for i in g.graph.initializer}
    n_consumers: dict[str, int] = {}
    for node in g.graph.node:
        for i in node.input:
            if i not in inits:
                n_consumers[i] = n_consumers.get(i, 0) + 1
    produced = {o for n in g.graph.node for o in n.output}

    new_i, new_n, ren = [], [], {}
    for t, lo in cal.ranges.mins.items():
        hi = cal.ranges.maxs[t]
        if t in inits or t not in produced or n_consumers.get(t, 0) > 1:
            continue
        ln, hn, cn = f"{t}_lo", f"{t}_hi", f"{t}_clip"
        new_i += [numpy_helper.from_array(np.array(lo, dtype=np.float32), ln),
                  numpy_helper.from_array(np.array(hi, dtype=np.float32), hn)]
        new_n.append(helper.make_node("Clip", [t, ln, hn], [cn], name=f"{t}_C"))
        ren[t] = cn
    for node in g.graph.node:
        if node.op_type in ("Conv", "Gemm"):
            for i, inp in enumerate(node.input):
                if inp in ren:
                    node.input[i] = ren[inp]
    g.graph.initializer.extend(new_i)
    g.graph.node.extend(new_n)
    m = helper.make_model(g.graph, opset_imports=[helper.make_opsetid("", 13)])
    m = onnx.shape_inference.infer_shapes(m)
    sess = ort.InferenceSession(m.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    e = sess.run([cal._oname], {cal._iname: x})[0]
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    cos = float(np.mean(np.sum(ref * e, axis=1)))

    assert len(ren) > 40, "expected most tensors to be clipped"
    assert cos < 0.5, (
        f"clipping alone gave cosine {cos:.3f}; if this ever rises, the premise of "
        "the clipping analysis has changed and the mechanism story needs revisiting"
    )
