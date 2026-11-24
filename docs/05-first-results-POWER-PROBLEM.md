# First real results + a STATISTICAL POWER PROBLEM (Nov 22, 2026)

## GOOD: the pipeline is VALIDATED
**FP32 baseline on LFW = 0.9986 accuracy, d' = 8.222**
Published ArcFace LFW accuracy is ~99.8%. **We match it.**
=> alignment, embedding extraction, pair protocol, and metrics are all CORRECT.
This was the Phase-1 gate in the proposal. PASSED.

W8A8 first cell: acc=0.9986, drift=0.098 — quantization path works end to end.

## BAD: LFW has too few minority pairs to measure subgroup fairness
Per-group pair counts in the standard 2,200-pair protocol, after majority-vote labelling:

| group     | pairs | genuine | impostor | FP32 acc |
|-----------|-------|---------|----------|----------|
| Caucasian | 1000  | 638     | 362      | 0.9990   |
| Unknown   | 1055  | 328     | 727      | 0.9981   |
| Asian     |   81  |  76     |   5      | 1.0000   |
| African   |   56  |  51     |   5      | 1.0000   |
| Indian    |    8  |   7     |   1      | 1.0000   |

**African has 5 impostor pairs. Indian has 1.**
FMR on 5 impostor pairs has granularity 0.2 — it can only ever be 0, .2, .4, .6, .8, 1.0.
=> SER = 1895 is an ARTIFACT of dividing by a near-zero error count, not a real disparity.
=> A single additional error flips the metric wildly. **Confidence intervals would be
   enormous and would swamp any calibration effect we hope to detect.**

## This is a MEASUREMENT problem, not a hypothesis problem
The hypothesis (calibration demographics -> subgroup degradation) is untouched.
What's broken is LFW's ability to TEST it. Three honest options:

### Option 1 — GET RFW (the right fix)
RFW is purpose-built for exactly this: **6,000 pairs PER racial group x 4 groups**,
balanced genuine/impostor. That is ~100x more minority impostor pairs than LFW gives us.
It is also what the prior work (BIOSIG'23) used -> direct comparability.
**=> The RFW application is no longer "upside". It is now the critical path.**
   SEND the RFW access request from the UNT institutional address (kept outside this repo).

### Option 2 — build many more pairs from LFW ourselves (do this NOW, in parallel)
We are NOT limited to the canonical 2,200 pairs. We have all 13,233 images with
identity + predicted group labels. We can synthesise a BALANCED, WITHIN-GROUP pair
protocol: for each group, sample all available genuine pairs + an equal number of
within-group impostor pairs.
Estimated yield (needs confirming against identity image counts):
  African 418 imgs, Asian 419, Indian 73, Caucasian 3299
  -> within-group impostor pairs are O(n^2): African ~87k possible, Indian ~2.6k.
  Genuine pairs are limited by identities with >=2 images (the real constraint).
**This is standard practice** (BFW/RFW were themselves built by re-pairing existing data)
and must be documented as a custom protocol, NOT presented as the canonical LFW benchmark.

### Option 3 — reframe to what LFW CAN support
Report Caucasian-vs-rest only, or drop per-group claims and report aggregate
degradation + embedding drift per group (drift is per-IMAGE, so Indian has 73 images
not 8 pairs -> far better powered than pair-based metrics).
Weakest scientifically but always available.

## DECISION
Do **Option 2 immediately** (it is free, uses data already on disk, and raises power by
~1-2 orders of magnitude), and **Option 1 in parallel** (send the email). Keep the
canonical 2,200-pair LFW result as a VALIDATION artifact proving the pipeline is correct
(0.9986 matches published) — not as the fairness measurement.

## Also note
Ceiling effect: FP32 is at 99.86% and W8A8 is identical. On LFW, 8-bit quantization is
essentially free — consistent with the LLM-literature warning that INT8 shows little
effect. **The W4A4 cells are where signal should appear** (cosine vs FP32 was 0.080).
This VALIDATES the design decision to extend the grid to 4-bit; an 8-bit-only study
would have returned a flat null.

---
# RESOLVED — balanced protocol built, and it WORKS (Nov 22, 2026)

## The fix (Option 2, executed)
scripts/01b_build_pairs.py builds a WITHIN-GROUP balanced protocol from the same
13,233 aligned LFW images. Yield:

| group     | pairs | genuine | impostor | note |
|-----------|-------|---------|----------|------|
| Caucasian | 2000  | 1000    | 1000     | from 190,104 available genuine |
| African   | 2000  | 1000    | 1000     | from 2,726 available genuine |
| Asian     | 2000  | 1000    | 1000     | from 5,038 available |
| Indian    | 1324  |  324    | 1000     | CAPPED — only 11 multi-image identities |
TOTAL 7,324 pairs.

African impostor pairs: **5 -> 1,000** (200x). FMR granularity 0.2 -> 0.001.
Indian genuine is a HARD LIMIT of LFW (73 images, 11 identities w/ >=2 images). Report honestly.
Impostors are drawn WITHIN group (correct for per-group FMR; cross-group impostors are an
easier problem and would flatter minority groups).

## VALIDATION on the new protocol — FP32 baseline
acc=0.9997  d'=8.594  STD=0.0002  FDR=0.9990
| group | n | acc | FMR | FNMR | d' |
|-------|---|-----|-----|------|-----|
| African   | 2000 | 0.9995 | 0.0010 | 0.0000 | 7.290 |
| Asian     | 2000 | 1.0000 | 0.0000 | 0.0000 | 9.649 |
| Caucasian | 2000 | 0.9995 | 0.0000 | 0.0010 | 10.175 |
| Indian    | 1324 | 1.0000 | 0.0000 | 0.0000 | 8.319 |
Note even at FP32 there is a real **d' ordering: Caucasian 10.18 > Asian 9.65 > Indian 8.32
> African 7.29**. Threshold-independent, so this is genuine discriminability difference,
not a threshold artifact. Consistent with the known FR bias literature. Good sanity check.

## *** THE KEY RESULT: W4A4 shows LARGE, MEASURABLE SIGNAL ***
balanced calibration, W4A4, seed 0:
  **acc 0.9997 -> 0.6189**   (catastrophic, as expected at 4-bit)
  **STD 0.0002 -> 0.0440  = 220x increase in subgroup disparity**
  SER 500 -> 1.33 (now a MEANINGFUL number, not a near-zero-denominator artifact)
  FDR 0.9990 -> 0.8755
  embedding drift 1.401

=> There IS a measurable fairness effect to study, and it lives at 4-bit.
=> **This VINDICATES the design decision to extend beyond the prior work's 8/6-bit grid.**
   An 8-bit-only study (which is what the field has done) would have returned a flat null:
   W8A8 was acc=0.9986 == FP32, indistinguishable.
   THIS IS ITSELF A PUBLISHABLE OBSERVATION: the prior work's bit-range may be too
   shallow to surface compression-induced bias at all.

## Performance fixes applied
- probe session now exposes only 1 internal tensor (max_probes=1) instead of 54 ->
  ONNX Runtime no longer materialises 54 intermediate tensors per calibration batch.
- eval images DEDUPLICATED (7,324 pairs -> 4,240 unique images) -> each image embedded
  once per cell, not twice.
- batch size 64 -> 128.
Net: ~8 min/cell -> ~3 min/cell.

## Full grid now RUNNING
6 conditions x 3 bit-widths x 3 seeds = 54 cells + FP32 baseline. ETA ~2.5-3 h.
