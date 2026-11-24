# Per-layer activation quantization: two real bugs + one design insight
Nov 22-23, 2026

## Why this matters
The interim RQ1 null (notes 06) was traced to weight quantization dominating. Fix =
hold weights at FP32 and quantize ACTIVATIONS only, since activations are the ONLY
thing the calibration set controls. Implementing that surfaced the following.

---

## BUG 1 (FIXED): multi-consumer tensors desynchronised the residual path
Symptom: cosine-vs-FP32 fell off a cliff at the 6th quantized tensor (0.9987 -> 0.7697).
Looked like accumulation; wasn't.

Cause: tensor `479` is consumed by BOTH a `BatchNormalization` AND a `Conv`.
My graph rewrite redirected only Conv/Gemm consumers to the dequantized tensor.
=> Conv branch got the QUANTIZED value, BN branch got the ORIGINAL. The two halves of
   the residual connection silently disagreed, corrupting the network.
4 such tensors exist in w600k_r50 (479, 505, 539, 653 — all PRelu outputs feeding both
a BN and a Conv).

Fix: skip any tensor with >1 consumer (`n_consumers` check in `_act_quant_session`).
Effect: A4 0.5005 -> 0.7941 @pct=99.9.

## BUG 2 (FIXED): raw min/max activation ranges are outlier-destroyed
Raw min/max is extremely outlier-sensitive — one rare large activation stretches the
range so most quantization levels land on empty space.
Measured (per-layer act quant, FP32 weights, real-face calibration):
   pct=100.00 (raw):  A6=0.4823   A4=-0.0201
   pct= 99.99      :  A6=0.9762   A4= 0.5005
   pct= 99.90      :  A6=0.9859   A4= 0.7912
   pct= 99.00      :  A6=0.9421   A4= 0.9158
Fix: `ActivationRanges.percentile`, default 99.99. Standard PTQ practice.
NOTE: optimal percentile is bit-width dependent (99.9 best at A6, 99.0 best at A4)
-> percentile should arguably be a reported hyperparameter, or swept.

---

## *** DESIGN INSIGHT (not a bug): int8 storage caps the 8-bit case ***
After both fixes, A8 was STILL broken (0.0159) while A6 was fine (0.9930).
More bits CANNOT be worse — so something was structurally different at 8 bits.

Isolated it. ONNX `QuantizeLinear` with an **int8** zero-point always stores to int8
[-128,127], regardless of our nominal `a_bits`:

| a_bits | scale  | int8 saturation cap | behaviour on input outside calib range |
|--------|--------|---------------------|----------------------------------------|
| 8 | 0.0335 | **6.672** (== calibrated hi) | HARD CLIPS at the calibrated range |
| 6 | 0.1357 | 19.679 (3x headroom) | passes through |
| 4 | 0.5700 | 75.240 (11x headroom) | passes through |

Verified: feeding input[-5, 15] through a range calibrated on [-1.89, 6.66] gives
  bits=8 -> output clamped to [-1.878, 6.672]
  bits=6 -> output [-5.021, 15.064]   (NOT clipped)
  bits=4 -> output [-5.130, 14.820]   (NOT clipped)

=> At 8 bits the quantizer is a genuine clipper; at <8 bits the coarse scale leaves
   int8 headroom so out-of-range activations survive. That is why A8 looked "worse".

### This is the scientifically interesting part
**The 8-bit case is the one where the calibration range is BINDING.** If a subgroup's
activations fall outside the calibrated range, 8-bit CLIPS them and <8-bit does not.
That is precisely the mechanism by which calibration-set demographics could cause
subgroup-specific damage — and it is *strongest at 8 bits*, the deployment-realistic
setting, not at the exotic 4-bit end.

This REVERSES my earlier expectation (notes 05) that signal would only appear at W4.
It also means the comparison must be apples-to-apples: either
  (a) let int8 saturation be part of the modelled behaviour (realistic — real INT8
      hardware does exactly this), and report that 8-bit clipping is the mechanism; or
  (b) equalise headroom across bit-widths so bit-width is the only variable.
**Do BOTH**: (a) is the deployment-faithful result, (b) is the controlled experiment.

## Status
- BUG 1 fixed (skip multi-consumer tensors)
- BUG 2 fixed (percentile clipping, default 99.99)
- Design insight -> implement `clip_to_calibration` switch, then re-run.
- Weight-dominated grid (23/54 cells) STOPPED and preserved as
  outputs/results_weightdominated.csv — it is the control that motivates this redesign.

---
# *** DEFINITIVE DIAGNOSIS: ArcFace is EXTREMELY clipping-sensitive ***

## The decisive experiment
Inserted ONLY `Clip` nodes at the calibrated [p0.1, p99.9] range — **no quantization at
all**, 49 tensors clipped:
    **cosine vs FP32 = 0.0160**

Clipping ~0.2% of activations destroys the model completely. Quantization was never the
problem. This single test explains every confusing result above.

## Why A8 looked "worse" than A6 (resolved)
ONNX `QuantizeLinear` with an int8 zero-point stores to int8 [-128,127] regardless of
nominal `a_bits`:
- **a_bits=8**: the int8 limit coincides exactly with the calibrated range -> the
  quantizer IS a clipper -> model destroyed (0.0159).
- **a_bits=6/4**: coarser scale leaves 3x/11x int8 headroom -> out-of-range activations
  pass through unclipped -> model survives (0.9930 / 0.7941).
So A8 was never "broken by a bug" — it was the only setting where clipping was active,
and clipping is fatal. The non-monotonicity was REAL behaviour of the implementation,
not a numerical error.

## Measured ranges confirm it
Only ~0.2% of activations lie outside the p99.9 range, yet removing that 0.2% collapses
the network. ArcFace's discriminative signal lives in rare large activations — exactly
the tail that outlier-clipping discards. (Consistent with the known difficulty of
quantizing PRelu-heavy face models; the toolchain agent independently measured only
0.92-0.95 INT8 cosine on this model vs 0.9999 for a generic CNN.)

## What this means for the RESEARCH (this is the real finding)
This is not merely an implementation note. It is a mechanism:

1. **The calibration range is a CLIPPING THRESHOLD.** If a demographic subgroup's
   activations extend beyond the range estimated from the calibration set, those
   activations are clipped and that subgroup's identity signal is destroyed.
2. **Whose activations define the range is therefore decisive** — precisely H1.
3. The effect is strongest at **8 bits**, the deployment-realistic setting, NOT at 4 bits.
   This REVERSES the expectation in notes 05/06.
4. It also supplies a mechanism for the BIOSIG'23 synthetic-data result: synthetic faces
   likely have WIDER activation ranges than any single real demographic, so calibrating
   on them clips less for everyone -> less bias. That is a concrete, testable explanation
   for a finding whose authors offered only "it might be possible that...".

## Required measurement (replaces the old plan)
Stop treating accuracy-after-quantization as the only readout. Measure directly:
  **per-subgroup CLIPPING RATE** = fraction of a subgroup's activations outside the
  calibration-derived range, per layer.
This is a far more sensitive and mechanistically interpretable dependent variable than
end-to-end accuracy, and it is cheap (one forward pass per subgroup, no quantization).
Predicts H1 directly: calibrate on group A -> group B clips more -> group B degrades.

## Implementation decisions
- `clip_to_calibration` default **False**. Clipping is fatal and would floor every cell.
- Keep the flag: `True` is the "realistic INT8 hardware" regime and is worth ONE
  reported row, not the whole grid.
- Primary grid: FP32 weights + a_bits in {6,4} (where the model survives), plus the
  per-subgroup clipping-rate analysis at the 8-bit range as the mechanism evidence.
- `strict_rewrite` flag added: the silent fallback in `_act_quant_session` previously
  returned FP32 numbers under a quantized label. That is the worst possible failure mode
  for an experiment; it now records `rewrite_error` and can raise.
