# INTERIM RESULT (18/54 cells, Nov 22 2026) — currently a NULL for RQ1

## State
Conditions complete: `balanced`, `caucasian_only` (x3 bits x3 seeds).
STILL PENDING and DECISIVE: `african_only`, `asian_only`, `skewed_5p9to1`, `random`.
The single-minority conditions are the real test of H1 and have not run yet.
**Do not draw conclusions until the grid finishes.**

## What the data says SO FAR — report this honestly
Permutation test + effect-over-noise (3 seeds/cell):

| bits | metric | effect_range | seed_noise_sd | effect/noise | perm_p |
|------|--------|--------------|---------------|--------------|--------|
| 4 | std_accuracy    | 0.00467 | 0.01423 | **0.33** | 0.80 |
| 4 | max_group_gap   | 0.00954 | 0.03710 | **0.26** | 0.80 |
| 4 | overall_accuracy| 0.00218 | 0.00348 | **0.63** | 0.62 |
| 6 | std_accuracy    | 0.00016 | 0.00026 | **0.61** | 0.60 |
| 8 | (all)           | 0.00000 | 0.00000 | n/a      | 1.00 |

**Every effect/noise ratio is < 1.0.** The difference between `balanced` and
`caucasian_only` calibration is SMALLER than run-to-run seed variation.
=> So far: **no detectable effect of calibration composition.** This is a NULL.

## Per-group accuracy @ W4
| condition | African | Asian | Caucasian | Indian |
|-----------|---------|-------|-----------|--------|
| balanced       | 0.5642 | 0.6573 | 0.5815 | 0.6848 |
| caucasian_only | 0.5658 | 0.6468 | 0.5683 | 0.7059 |

Note: calibrating ONLY on Caucasian faces did NOT help Caucasians
(0.5815 -> 0.5683, slightly WORSE). That is the opposite of H1's naive prediction.

## RQ3 mechanism: per-group embedding drift is FLAT — a clean negative result
@W4: African 1.3951, Asian 1.3972, Caucasian 1.4041, Indian 1.4011.
Max-min across ALL groups AND conditions = **0.0095** on a mean of ~1.40 (0.7%).
=> Compression damage to the embedding space is **demographically UNIFORM**.
=> This CONTRADICTS the PreFIQs-derived prediction (that minority faces, being the
   "fragile peripheral" part of the distribution, should drift more).
**This is a publishable negative result in its own right** and should be reported as
such, not buried. It is evidence against a plausible and widely-assumed mechanism.

## Why a null is still a good outcome here (as designed)
From PROPOSAL.md: "Calibration demographics DON'T matter -> Falsifies the leading
explanation for the synthetic-data effect; redirects the field."
That is exactly the branch we may be on. The BIOSIG'23 synthetic-data benefit would then
need a different explanation than demographic composition (e.g. domain gap / distribution
width of synthetic images, not WHO is in them).

## IMPORTANT caveats before publishing any null
1. **Activation quantization is applied at the INPUT tensor only**, not per-layer.
   Calibration composition may matter much more for DEEP layer activation ranges, where
   features are identity/demographic specific. This is the most likely reason for a null
   and MUST be addressed before claiming one. -> see Next steps.
2. **Weight quantization dominates at W4.** Weights are calibration-INDEPENDENT, so if
   weight error swamps activation error, calibration can't show through. Test by holding
   weights at FP32/W8 and sweeping ONLY activation bits.
3. W4 accuracy ~0.61 is near the point of model collapse; effects may be masked by noise.
   Consider W5 as an intermediate point.
4. Only 3 seeds -> low power. Null != "no effect", it is "no effect detectable at n=3".

## Next steps (in priority order)
1. FINISH the grid (african_only / asian_only / skewed / random).
2. **Implement per-layer activation quantization** — the single most important fix.
   Without it, a null is a statement about our implementation, not about the hypothesis.
3. Ablation: W8 weights + {8,6,4}-bit activations, isolating the calibration-sensitive part.
4. If still null, that IS the paper: "calibration-set demographics do not explain
   compression-induced bias; the effect must lie elsewhere" + the flat-drift negative result.

---
# *** ROOT CAUSE OF THE NULL FOUND (ablation, Nov 22 2026) ***

Isolating weight- vs activation-quantization on the real ArcFace (cosine vs FP32):

| config            | cosine |
|-------------------|--------|
| W4 weights only   | **0.1993** |
| A4 activations only | **0.9750** |
| W4A4 both         | 0.1986 |
| W8A4              | 0.9613 |
| W4A8              | 0.1992 |

## Interpretation — this INVALIDATES the current null, it does not confirm it
**Weight quantization does ~all the damage; activation quantization is nearly free.**
W4A4 (0.1986) ~= W4-weights-alone (0.1993). Activations contribute almost nothing.

**Weights are CALIBRATION-INDEPENDENT.** The calibration set only ever sets activation
ranges. So in the current design the calibration set controls a component that accounts
for ~2.5% of the degradation, while the other ~97.5% is fixed regardless of which images
we calibrate on.

=> The W4A4 accuracy collapse to 0.61 is a WEIGHT effect. No calibration composition
   could have changed it. **The experiment as run could not have detected H1 even if
   H1 is true.** The null is an artifact of the design, NOT evidence about the hypothesis.

## This is the single most important finding so far
It would have been easy — and wrong — to publish "calibration demographics don't matter."
The honest statement is: *in a regime where weight quantization dominates, calibration
composition cannot matter much.* That is a statement about WHERE to look, not about H1.

## Required design change
Run the calibration sweep in the regime where activations actually matter:
**hold weights at FP32 (or W8) and sweep ACTIVATION bits only** (A8/A6/A4/A3/A2).
That isolates the calibration-sensitive pathway. W8A4 = 0.9613 shows there IS headroom
to degrade via activations alone — and that degradation is driven by activation ranges,
i.e. by the calibration set.

Secondary: per-layer activation quantization (currently input-tensor only) will further
increase activation sensitivity. Both changes push in the same direction.

## Revised experimental grid
PRIMARY   : w_bits=None (FP32 weights) x a_bits in {8,6,4,3,2} x 6 conditions x 3 seeds
SECONDARY : w_bits=8 x same activation sweep (realistic deployment: W8 is standard)
RETAIN    : the W/A-matched sweep already running, as the "weight-dominated regime"
            control that MOTIVATES the redesign. It is a real and reportable finding.
