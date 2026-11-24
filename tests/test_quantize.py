"""Quantizer correctness.

The headline test is `test_matches_quantface_reference`: our NumPy fake-quant must be
numerically identical to QuantFace's PyTorch implementation, because comparability with
the prior work (BIOSIG 2023, which used QuantFace) depends on identical arithmetic.
"""
import numpy as np
import pytest
import torch

from fairquant.onnx_quant import quantize_dequantize
from fairquant.quantization_utils.quant_utils import AsymmetricQuantFunction


@pytest.mark.parametrize("bits", [8, 6, 4])
def test_matches_quantface_reference(bits):
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.05, (32, 16, 3, 3)).astype(np.float32)
    mine = quantize_dequantize(w, bits, float(w.min()), float(w.max()))
    ref = AsymmetricQuantFunction.apply(
        torch.from_numpy(w), bits, torch.tensor(float(w.min())), torch.tensor(float(w.max()))
    ).numpy()
    assert np.abs(mine - ref).max() < 1e-6


@pytest.mark.parametrize("bits,max_levels", [(8, 256), (6, 64), (4, 16)])
def test_level_count_matches_bit_width(bits, max_levels):
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.1, 5000).astype(np.float32)
    q = quantize_dequantize(w, bits, float(w.min()), float(w.max()))
    assert 2 <= len(np.unique(q)) <= max_levels


def test_error_grows_as_bits_shrink():
    """Monotone degradation is the dose-response the experiment depends on."""
    rng = np.random.default_rng(2)
    w = rng.normal(0, 0.05, (16, 16, 3, 3)).astype(np.float32)
    errs = []
    for b in (8, 6, 4):
        q = quantize_dequantize(w, b, float(w.min()), float(w.max()))
        errs.append(float(np.linalg.norm(q - w) / np.linalg.norm(w)))
    assert errs[0] < errs[1] < errs[2], f"not monotone: {errs}"
    assert errs[0] < 0.05, "8-bit should be near-lossless"


def test_does_not_collapse_to_constant():
    """Regression: a zero-point sign error once mapped every weight to one value."""
    rng = np.random.default_rng(3)
    w = rng.normal(0, 0.05, 1000).astype(np.float32)
    q = quantize_dequantize(w, 8, float(w.min()), float(w.max()))
    assert len(np.unique(q)) > 50
    assert q.std() > 0.5 * w.std()


def test_output_stays_within_input_range():
    rng = np.random.default_rng(4)
    w = rng.normal(0, 0.05, 2000).astype(np.float32)
    lo, hi = float(w.min()), float(w.max())
    q = quantize_dequantize(w, 6, lo, hi)
    pad = (hi - lo) * 0.05
    assert q.min() >= lo - pad and q.max() <= hi + pad


def test_degenerate_range_is_passthrough():
    x = np.full(10, 0.3, dtype=np.float32)
    assert np.allclose(quantize_dequantize(x, 8, 0.3, 0.3), x)


def test_calibration_range_changes_output():
    """Different calibration ranges must yield different quantization -- this is the
    mechanism by which calibration-set composition can affect the model at all."""
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1.0, 1000).astype(np.float32)
    narrow = quantize_dequantize(x, 6, -1.0, 1.0)
    wide = quantize_dequantize(x, 6, -4.0, 4.0)
    assert not np.allclose(narrow, wide)
    # A wider range wastes levels on unused space -> coarser near zero.
    centre = np.abs(x) < 0.5
    assert np.abs(wide - x)[centre].mean() > np.abs(narrow - x)[centre].mean()
