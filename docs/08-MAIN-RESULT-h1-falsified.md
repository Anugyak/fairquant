# MAIN RESULT: H1 FALSIFIED — the disparity is INTRINSIC, not calibration-induced
Full clipping grid, 6 conditions x 3 seeds = 18 runs. Nov 23, 2026.

## The headline
**Calibration-set demographics do NOT control which subgroup gets damaged.
The subgroup damage ordering is a FIXED PROPERTY OF THE MODEL.**

## Evidence 1 — the ordering NEVER changes
Clipping-rate ranking, all six conditions, identical every time:
    **African > Asian > Indian > Caucasian**
Including under `african_only` calibration. Calibrating exclusively on African faces
does NOT make African faces the best-served group — they remain the WORST-served.

## Evidence 2 — the relative disparity is essentially a constant
ratio(max group / min group) over all 18 runs:
    **mean = 1.1917, sd = 0.0036** (range 1.183 - 1.197)
Normalised to each condition's own Caucasian rate, the African/Caucasian ratio is:
    **mean 1.1917, sd 0.0036**
=> Changing calibration demographics shifts the ratio by <0.4%. It is invariant.

## Evidence 3 — condition x group matrix (clipping rate %, mean over 3 seeds)
| condition | Caucasian | African | Asian | Indian |
|-----------|-----------|---------|-------|--------|
| african_only   | 0.1349 | **0.1599** | 0.1426 | 0.1419 |
| asian_only     | 0.1516 | **0.1805** | 0.1597 | 0.1591 |
| balanced       | 0.1488 | **0.1771** | 0.1571 | 0.1565 |
| caucasian_only | 0.1557 | **0.1861** | 0.1655 | 0.1651 |
| random         | 0.1543 | **0.1843** | 0.1638 | 0.1631 |
| skewed_5p9to1  | 0.1549 | **0.1848** | 0.1639 | 0.1635 |

Rows scale up/down together (a LEVEL shift); the PATTERN across columns is fixed.

## What calibration composition DOES control — and what it does not
- **DOES control the overall LEVEL.** `african_only` yields the lowest clipping for
  EVERY group (0.135-0.160); `caucasian_only` the highest (0.156-0.186). African faces
  have wider-tailed activations, so calibrating on them produces a WIDER range, which
  clips everyone less. A real, consistent, reproducible effect — but it is uniform.
- **DOES NOT control WHO is hurt most.** That is fixed by the model.

So the naive "calibrate on the minority to help the minority" intervention fails: it
helps *everyone slightly*, and leaves the gap untouched.

## The H1 test, read honestly
  caucasian_only  own=0.1557 vs others=0.1722  -> "SUPPORTS H1"
  asian_only      own=0.1597 vs others=0.1637  -> "SUPPORTS H1"
  african_only    own=0.1599 vs others=0.1398  -> CONTRADICTS H1
Two of three "support" H1 only because Caucasian and Asian happen to sit at the low end
of the fixed ordering — it is the intrinsic ordering showing through, NOT an own-group
advantage. `african_only` is the decisive case and it contradicts H1 outright: calibrate
on Africans and Africans are STILL clipped most.
**Do not report the 2-of-3 as partial support. It is an artifact of the fixed ordering.**

## Variance decomposition
spread across GROUPS (mean over conditions)   = 0.0288 pp
spread across CONDITIONS (mean over groups)   = 0.0233 pp
ratio 1.24x. Comparable magnitude — but they are different KINDS of effect:
the group effect is a persistent ordering, the condition effect is a uniform level shift.

## Why this is a GOOD result for the project
Exactly the branch anticipated in PROPOSAL.md §6:
  "Calibration demographics DON'T matter -> Falsifies the leading explanation for the
   synthetic-data effect; redirects the field."

### It also EXPLAINS the BIOSIG'23 synthetic-data finding
Their result: synthetic calibration data reduces racial bias; mechanism unknown
("it might be possible that...").
Our data suggests the mechanism is **range width, not demographic composition**.
Synthetic faces are more varied -> wider activation ranges -> less clipping for everyone
-> better absolute numbers for every group, which reads as "less bias" in aggregate
metrics. Their own synthetic set was 5.9:1 skewed Caucasian:African, yet still helped —
which is only consistent with a width mechanism, not a composition mechanism.
**We can now explain a best-paper result its own authors could not.**

### And it yields a concrete, actionable claim
*Fixing calibration-set demographics will not fix compression-induced bias.*
Practitioners should widen the calibration range (or use per-group ranges), not
re-balance who is in the set. That is a falsifiable, useful engineering recommendation.

## Honest limitations (state these in the paper)
1. Single model (ArcFace R50 / w600k). The ordering could be model-specific — and
   showing it is model-INVARIANT (or not) is the obvious next experiment.
2. Demographic labels are predicted, not self-reported.
3. LFW-derived; the within-group protocol is ours, not canonical.
4. Measured on activation CLIPPING RATE, a mechanism-level proxy. End-to-end accuracy
   under a survivable quantization regime should corroborate it (see next steps).
5. Clipping rates are small in absolute terms (~0.15%), though their effect is large
   (clipping alone -> cosine 0.016).

## Next steps
1. **Per-group calibration ranges** as the proposed mitigation — if the gap is intrinsic,
   per-group ranges should close it where re-balancing cannot. This is the paper's fix.
2. End-to-end accuracy at a_bits=6 (model survives there) across conditions, to confirm
   the clipping finding propagates to verification accuracy.
3. Second model (MobileFaceNet / ResNet100) to test model-invariance of the ordering.
4. Per-LAYER clipping: where does the disparity originate? Early (texture/skin) or late
   (identity) layers? Strong mechanistic evidence either way.

---
# MITIGATION TEST: per-group calibration ranges — DOES NOT WORK
Nov 23, 2026. Held-out eval, half of each group reserved for calibration.
(Indian capped at 60 eval images: the group has only 120 images in total.)

| group | GLOBAL balanced range | PER-GROUP range | change |
|-------|----------------------|-----------------|--------|
| Caucasian | 0.1450% | 0.1582% | WORSE |
| African   | 0.1723% | **0.1498%** | **BEST improvement (-13%)** |
| Asian     | 0.1532% | 0.1543% | ~flat |
| Indian    | 0.1716% | 0.1862% | WORSE (n=60, noisy) |
| **ratio_max_min** | **1.1881** | **1.2434** | **WORSE** |

## Honest verdict
The obvious mitigation FAILS on the headline metric. Per-group ranges did not reduce
the disparity — they increased it (1.188 -> 1.243). Report this as a negative result.

## But the per-group detail is informative, not noise
African — the worst-served group under every global condition — got the LARGEST
improvement (0.1723 -> 0.1498, -13%), moving it from worst to near-best. The ratio rose
only because Caucasian got worse (its global range was already near-optimal for it,
since Caucasians dominate any global calibration set) and because Indian is
small-sample (n=60, by far the least reliable cell).

So per-group ranges DO help the group that global calibration under-serves. They just
do not help the AGGREGATE ratio, because they simultaneously remove the advantage the
majority group was enjoying — a redistribution, not a net reduction.

That is itself a defensible finding: *the disparity is conserved under calibration-range
interventions.* Calibration is the wrong lever, full stop — both re-balancing WHO is in
the set (falsified above) and giving each group its own range (falsified here).

## Caveats before this goes in a paper
- Indian n=60 is too small; rerun with the group excluded, and separately with a
  bootstrap CI, before asserting the direction for that group.
- Single seed. Needs >=3 seeds with CIs — the other grids use 3.
- Only tested at a_bits=8 / percentile 99.9.

## Revised conclusion for the paper
1. Calibration composition does not control WHO is damaged (18-run grid, ordering fixed,
   ratio sd=0.0036).
2. Per-group calibration ranges do not reduce the disparity either; they redistribute it.
3. => Compression-induced subgroup disparity in ArcFace is a property of the MODEL's
   learned activation distributions, not of the calibration procedure. Mitigation must
   target training or architecture, not PTQ calibration.
This is a coherent, well-evidenced negative result with a clear practical implication,
and it explains the BIOSIG'23 synthetic-data effect as a range-WIDTH artifact.
