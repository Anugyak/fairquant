# MODEL-INVARIANCE TEST: the finding REPLICATES on a different architecture
Nov 23, 2026. MobileFaceNet (buffalo_s/w600k_mbf.onnx), 18 runs, identical protocol.

## Why this model is a real test, not a near-duplicate
| | ArcFace R50 | MobileFaceNet |
|---|---|---|
| Conv | 53 | 49 |
| PRelu | 25 | **34** |
| BatchNormalization | 26 | **1** |
| residual Add | 24 | **12** |
| size | 174.4 MB | **13.6 MB** (12.8x smaller) |
| calibrated tensors | 54 | 50 |
Standard residual vs depthwise-separable. Same training set (WebFace600K), same 512-d
output — so the training data is held constant and ARCHITECTURE is the variable.

## RESULT 1 — H1 is falsified identically on both models
    caucasian_only  own < others  -> "SUPPORTS H1"
    african_only    own > others  -> **CONTRADICTS H1**
    asian_only      own < others  -> "SUPPORTS H1"
The exact same 2-of-3 pattern, and for the same reason: it is the fixed ordering showing
through, not an own-group advantage. `african_only` is decisive on BOTH models —
calibrate exclusively on African faces and African faces are STILL clipped most.

## RESULT 2 — African is the worst-served group on BOTH models, in EVERY condition
ArcFace-R50 : African > Asian > Indian > Caucasian  (1 ordering, all 6 conditions)
MobileFaceNet: African > Asian > {Indian, Caucasian} (2 orderings — only the last two
               places swap; African-first and Asian-second are invariant)
**African first and Asian second holds in 12/12 model x condition cells.**

## RESULT 3 — the disparity RATIO is again near-constant within a model
| model | ratio mean | sd | range |
|-------|-----------|-----|-------|
| ArcFace-R50 | 1.1917 | 0.0036 | 1.183 - 1.197 |
| MobileFaceNet | 1.0976 | 0.0052 | 1.085 - 1.104 |
Within each model the ratio is invariant to calibration composition (sd < 0.006).
**Between models it differs substantially: 1.19 vs 1.10.**

## RESULT 4 (NEW, and the most interesting) — magnitude is MODEL-dependent
Normalised to each condition's own Caucasian rate:
| group | ArcFace-R50 | MobileFaceNet |
|-------|-------------|---------------|
| Caucasian | 1.0000 | 1.0000 |
| African | **1.1917** | **1.0919** |
| Asian | 1.0581 | 1.0156 |
| Indian | 1.0544 | **0.9956** |

=> The DIRECTION of the disparity is architecture-invariant.
=> The MAGNITUDE is not: MobileFaceNet's African penalty is ~half ArcFace's
   (+9.2% vs +19.2% relative to Caucasian), and its Indian penalty vanishes entirely
   (0.9956, i.e. marginally BETTER than Caucasian).

## Interpretation — this strengthens the paper considerably
1. **The claim generalises.** "Calibration composition does not control who is damaged"
   now holds across two architectures differing in depth, normalisation scheme, and
   parameter count by 12.8x. It is not an ArcFace-R50 quirk.
2. **The disparity is a property of the LEARNED REPRESENTATION, not of PTQ.** Same
   training data, different architecture -> same direction, different magnitude. That is
   exactly the signature of something learned, modulated by capacity/architecture.
3. **Architecture is a lever where calibration is not.** The one intervention that moved
   the disparity (1.19 -> 1.10) was changing the model. Calibration composition never
   moved it (sd 0.004-0.005). This converts the paper's negative result into a positive
   recommendation: *to reduce compression-induced subgroup disparity, change the
   architecture or training, not the calibration set.*
4. Counter-intuitive and worth flagging: the SMALLER model is the FAIRER one here
   (1.10 vs 1.19). Contradicts the common assumption that compact models are necessarily
   more biased (cf. 2308.11840's "smaller models are indeed more biased"). Worth a
   dedicated sentence — with the caveat below.

## Caveats
- Clipping rate is a mechanism proxy. MobileFaceNet's lower RATIO does not establish it
  is fairer in VERIFICATION ACCURACY — it has lower absolute accuracy to begin with, and
  a weaker representation can compress disparities simply by being worse for everyone.
  **Must corroborate with per-group accuracy before claiming "smaller is fairer".**
- Both models share WebFace600K training data. Training-set invariance is NOT yet tested.
  antelopev2 (ResNet-100, Glint360K) is downloading and would test exactly that.
- Indian n is small throughout (120 images total in LFW).

## Status
- ArcFace-R50:   18 runs  -> outputs/clipping_results.csv
- MobileFaceNet: 18 runs  -> outputs/clipping_mobilefacenet.csv
- antelopev2 (R100/Glint360K): downloading, will test TRAINING-SET invariance

---
# THIRD MODEL: Glint-R100 — replicates across a DIFFERENT TRAINING SET
Nov 23, 2026. glintr100.onnx (antelopev2), 18 runs, identical protocol. 2128s.

## Why this model adds a new axis
ArcFace-R50 and MobileFaceNet share WebFace600K training data, so those two only varied
ARCHITECTURE. Glint-R100 is **ResNet-100 trained on Glint360K** — different depth AND
different training corpus. This is the first test of TRAINING-SET invariance.

| | ArcFace-R50 | MobileFaceNet | Glint-R100 |
|---|---|---|---|
| Conv / BN / PRelu | 53 / 26 / 25 | 49 / 1 / 34 | **103 / 51 / 50** |
| size | 174.4 MB | 13.6 MB | **260.7 MB** |
| training set | WebFace600K | WebFace600K | **Glint360K** |

## THE HEADLINE: 3/3 models, H1 falsified by the decisive test
`african_only` calibration — calibrate EXCLUSIVELY on African faces, are African faces
then best-served? On every model, no:
| model | own | others | verdict |
|-------|-----|--------|---------|
| ArcFace-R50 | 0.1599% | 0.1398% | **CONTRADICTS H1** |
| MobileFaceNet | 0.1697% | 0.1581% | **CONTRADICTS H1** |
| Glint-R100 | 0.1553% | 0.1410% | **CONTRADICTS H1** |

## African is worst-served in 18/18 model x condition cells
Across 3 models x 6 conditions, African is ranked first (most clipped) EVERY time,
including under african_only calibration. Caucasian is last (least clipped) in 17/18.
The only movement is in the middle (Asian/Indian swap places on 2 of 3 models).

## Ratio invariant to calibration WITHIN each model; differs BETWEEN models
| model | ratio mean | sd |
|-------|-----------|-----|
| ArcFace-R50 | 1.1917 | 0.0036 |
| MobileFaceNet | 1.0976 | 0.0052 |
| Glint-R100 | 1.1226 | 0.0073 |
Calibration composition never moves the ratio (sd <= 0.007 over 6 wildly different
conditions). Changing the MODEL moves it by up to 0.09.

## Normalised penalty vs Caucasian (mean over 6 conditions)
| model | African | Asian | Indian |
|-------|---------|-------|--------|
| ArcFace-R50 | **+19.2%** | +5.8% | +5.4% |
| MobileFaceNet | **+9.2%** | +1.6% | -0.4% |
| Glint-R100 | **+12.3%** | +1.6% | +1.6% |

## What this establishes
1. **The African penalty survives a change of training set.** Glint360K vs WebFace600K,
   same direction, comparable magnitude (+12.3% vs +19.2%). So it is not an artifact of
   one corpus's demographic composition.
2. **The falsification of H1 is now robust across 3 models, 2 training sets, 3
   architectures, and a 19x parameter range** (13.6MB - 260.7MB). This is no longer a
   single-model observation; it is a general property.
3. **Architecture/training is the lever; calibration is not.** Within-model ratio sd is
   <=0.007 across six very different calibration conditions. Between-model the ratio
   spans 1.10-1.19. The actionable recommendation is unchanged and now much better
   supported.

## The "smaller is fairer" claim — still NOT established
Ratio ordering is MobileFaceNet (1.10) < Glint-R100 (1.12) < ArcFace-R50 (1.19).
That is NOT monotonic in model size (13.6MB < 260.7MB < 174.4MB), so "smaller is fairer"
is already contradicted as a simple size story — Glint-R100 is the LARGEST model and
sits in the middle. Whatever drives the magnitude, it is not parameter count alone.
STILL REQUIRED before any claim: per-group VERIFICATION ACCURACY per model. A weaker
representation can compress disparities by being worse for everyone.

## Remaining caveats (unchanged)
- Clipping rate is a mechanism proxy, not accuracy.
- Predicted demographic labels; LFW-derived; Indian n small (120 images total).
- All three models are insightface ONNX exports with the same preprocessing.
