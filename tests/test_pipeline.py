"""End-to-end checks on the real pretrained ArcFace model.

These are the tests that catch pipeline-level mistakes the unit tests cannot: a model
that silently returns garbage, a quantizer that destroys rather than degrades, a
calibration set that has no effect at all.

Skipped automatically when the buffalo_l model has not been downloaded.
"""
from pathlib import Path

import numpy as np
import pytest

ONNX = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"
pytestmark = pytest.mark.skipif(not ONNX.exists(), reason="buffalo_l not downloaded")


def _rand_batch(n=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 255, (n, 112, 112, 3)).astype(np.float32)
    return ((x - 127.5) / 127.5).transpose(0, 3, 1, 2)


@pytest.fixture(scope="module")
def fp32():
    from fairquant.onnx_quant import OnnxFakeQuantModel

    return OnnxFakeQuantModel(str(ONNX))


def test_fp32_produces_normalized_512d_embeddings(fp32):
    e = fp32.embed([_rand_batch()])
    assert e.shape == (4, 512)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-5)
    assert np.isfinite(e).all()


def test_identical_inputs_give_identical_embeddings(fp32):
    x = _rand_batch()
    assert np.allclose(fp32.embed([x]), fp32.embed([x]), atol=1e-6)


def test_different_inputs_give_different_embeddings(fp32):
    e1 = fp32.embed([_rand_batch(seed=1)])
    e2 = fp32.embed([_rand_batch(seed=2)])
    assert not np.allclose(e1, e2)


def test_weight_quantization_degrades_monotonically(fp32):
    """Weight-only quantization: more bits must mean less error.

    Weights have no calibration range and so no clipping behaviour, which makes this
    the clean monotonicity check. (The same assertion on *activation* bits does not
    hold -- see test_activation_bits_are_not_monotonic.)
    """
    from fairquant.onnx_quant import OnnxFakeQuantModel

    x = _rand_batch()
    ref = fp32.embed([x])
    cos = {}
    for b in (8, 6, 4):
        q = OnnxFakeQuantModel(str(ONNX), w_bits=b, a_bits=None)
        cos[b] = float(np.mean(np.sum(ref * q.embed([x]), axis=1)))
    assert cos[8] > cos[6] > cos[4], f"not monotone: {cos}"
    assert cos[8] > 0.95, f"W8 weight-only should be near-lossless, got {cos[8]:.3f}"


def test_activation_bits_are_not_monotonic(fp32):
    """Documents a real, initially surprising property of the implementation.

    ONNX QuantizeLinear with an int8 zero-point stores to int8 regardless of the
    nominal activation bit-width. At a_bits=8 the int8 limit coincides with the
    calibrated range, so the quantizer also *clips*; at 6 or 4 bits the coarser scale
    leaves int8 headroom and out-of-range activations pass through. Since ArcFace is
    extremely clipping-sensitive, A8 scores WORSE than A6.

    This is the mechanism the clipping analysis is built on, so it is asserted rather
    than silently relied upon: if it ever changes, the mechanism story must change too.
    """
    from fairquant.onnx_quant import OnnxFakeQuantModel

    x = _rand_batch()
    ref = fp32.embed([x])
    calib = [_rand_batch(8, seed=9)]
    cos = {}
    for b in (8, 6):
        q = OnnxFakeQuantModel(str(ONNX), w_bits=None, a_bits=b,
                               act_percentile=99.9).calibrate(calib)
        cos[b] = float(np.mean(np.sum(ref * q.embed([x]), axis=1)))
    assert cos[6] > cos[8], (
        f"expected A6 > A8 due to int8 saturation clipping at 8 bits, got {cos}"
    )


def test_weight_quantization_dominates_activation_quantization(fp32):
    """Why the first experimental design could not have detected the hypothesis.

    Weights are calibration-INDEPENDENT. If weight error swamps activation error, the
    calibration set controls almost nothing, and no calibration composition can move
    the result. This is why the primary grid holds weights at FP32.
    """
    from fairquant.onnx_quant import OnnxFakeQuantModel

    x = _rand_batch()
    ref = fp32.embed([x])
    calib = [_rand_batch(8, seed=9)]

    w_only = OnnxFakeQuantModel(str(ONNX), w_bits=4, a_bits=None)
    cos_w = float(np.mean(np.sum(ref * w_only.embed([x]), axis=1)))

    both = OnnxFakeQuantModel(str(ONNX), w_bits=4, a_bits=4,
                              act_percentile=99.9).calibrate(calib)
    cos_both = float(np.mean(np.sum(ref * both.embed([x]), axis=1)))

    assert cos_w < 0.5, f"W4 should be badly degraded, got {cos_w:.3f}"
    assert abs(cos_both - cos_w) < 0.25, (
        f"adding activation quantization changed W4 by {abs(cos_both-cos_w):.3f}; "
        "weight error is expected to dominate"
    )


def test_calibration_set_actually_affects_the_model():
    """If calibration had no effect, RQ1 would be unanswerable by construction."""
    from fairquant.onnx_quant import OnnxFakeQuantModel

    x = _rand_batch()
    a = OnnxFakeQuantModel(str(ONNX), w_bits=6, a_bits=6)
    a.calibrate([_rand_batch(8, seed=11) * 0.2])  # narrow activation range
    b = OnnxFakeQuantModel(str(ONNX), w_bits=6, a_bits=6)
    b.calibrate([_rand_batch(8, seed=12) * 3.0])  # wide activation range
    assert a.ranges.maxs != b.ranges.maxs
    assert not np.allclose(a.embed([x]), b.embed([x]), atol=1e-4)


def test_calibration_records_image_count():
    from fairquant.onnx_quant import OnnxFakeQuantModel

    q = OnnxFakeQuantModel(str(ONNX), w_bits=8, a_bits=8)
    q.calibrate([_rand_batch(4, seed=1), _rand_batch(6, seed=2)])
    assert q.ranges.n_images == 10
