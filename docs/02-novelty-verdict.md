# Novelty Verdict (verified Nov 22, 2026)

| Q | Status | Verdict |
|---|---|---|
| (A) Calibration-set DEMOGRAPHICS as independent variable | **GENUINELY OPEN** | PRIMARY contribution |
| (B) Per-subgroup threshold shift under compression | **GENUINELY OPEN** | SECOND axis |
| (C) Head-to-head quant vs prune vs KD on face verification | PARTIALLY COVERED | demote to breadth axis |
| (D) Layer-wise damage localization | PARTIALLY COVERED | analysis section only |

## (A) — THE KEY INSIGHT
2308.11840 (BIOSIG 2023 **Best Paper**) found synthetic calibration data REDUCES bias
but offers **NO MECHANISM**. Live untested explanation: *the synthetic set happened to be
more demographically uniform.*
=> Our (A) is the controlled experiment that EXPLAINS the strongest existing result in
   the subfield. That is a far stronger framing than "a gap nobody filled."
- QuantFace (2206.10526, ICPR'22) = the underlying PTQ method, uses synthetic faces for
  activation-range calibration, never discusses their demographic composition.
- Fair-GPTQ (2509.15206, TACL) = closest conceptual prior art BUT LLM-only, and modifies
  the quantization OBJECTIVE (we don't). It does report that demographically diverse
  calibration data improves group-bias metrics -> supports plausibility w/o claiming it for vision.

### CRITICAL DESIGN FIX from agent
INT8 may produce a NULL result — LLM lit finds INT8 has 4-6x fewer bias changes than INT4.
**MUST sweep INT8 / INT6 / INT4** to get a dose-response curve instead of a possible null.
This single change protects the whole project from a dead end.

## (B) — stronger than I thought
Decompose post-compression unfairness into:
  (i) score-distribution DISPLACEMENT (fixable free by re-thresholding) vs
  (ii) genuine DISCRIMINABILITY loss (real information destroyed).
Nobody has done this decomposition. Operationally meaningful: single global threshold is
the standard deployment assumption.
=> Report a threshold-DEPENDENT metric (FDR/SER) alongside a threshold-INDEPENDENT one (d')
   side by side. That pairing is how you PROVE a shift is a threshold artifact.
Prior (uncompressed only): FairCal 2106.03761, fair score norm 2002.03592,
Linghu IJCB'24, FALCON WACV'25.

## Metrics — final set
PRIMARY: STD of per-subgroup FMR/FNMR + SER (skewed error ratio) + FDR (NIST-adopted since 2019)
CONTROL: d' (threshold-INDEPENDENT) <- essential for (B)
Also exists: GARBE (Gini), IR, SEDG, CEI, MAD.

## Venues (with real deadlines)
1. **IJCB 2026** — Rome, Sep 1-4 2026. Lists bias/fairness AND efficient/compact models. Best fit.
2. **BIOSIG 2026** — Darmstadt, Nov 25-26 2026; submission ~Jul 30 2026. Where 2308.11840 won Best Paper.
3. CVPR/ECCV workshops (BIOM, DVPBA, FRCSyn at WACV); ACM FAccT.
NOTE: these 2026 dates are mostly PAST as of Nov 22 2026 -> target the 2027 editions.

## TWO CAVEATS TO RESOLVE
1. **Agent could NOT extract full text of 2308.11840 or PreFIQs** (PDF/403 blocked).
   Reads rest on abstracts + secondary sources. **MUST get full text of 2308.11840** — it
   could contain a calibration-composition ablation no abstract mentions. That is the ONE
   thing that would kill (A). PRIORITY ACTION.
2. In related work, distinguish **image/codec compression** (2505.02949 "Gone With the Bits",
   2208.07613, 2608.22866) from **MODEL compression**. Conflating them reads as a literature
   misunderstanding to a reviewer.

## Also flagged — check before finalizing
- **PreFIQs** (Kolf et al., CVPR 2026 BIOM workshop): uses pruning-induced EMBEDDING DRIFT
  as a quality signal, on faces. Very close to our (D)/(B) methodology. Agent was 403-blocked.
- Pruning disparate impact: 2205.13574 (NeurIPS'22, gradient norms + boundary distance),
  2304.12622 (CVPR'23 Bias in Pruned Vision Models).
- 2405.18302 (Pattern Recognition Letters 2025) — pruning on face VERIFICATION w/ layer
  analysis but ZERO demographic eval. Clean complement to cite.

---
# CAVEATS RESOLVED (full text obtained Nov 22, 2026)

## 2308.11840 full text — (A) IS SAFE. Better than safe.
- Calibration method: "open-source implementation of QuantFace, batch size 128" — **minimal
  detail given**, no description of activation-range estimation or calibration set size.
- **NO demographic-composition ablation. Confirmed absent.** (A) is NOT scooped.
- **THE SMOKING GUN**: their synthetic calibration data is itself severely imbalanced —
  **365,889 Caucasian vs 61,966 African (5.9:1)**. The authors NOTE this imbalance and
  **do not test balanced vs unbalanced**.
  => So their headline result ("synthetic data reduces bias") was obtained with a 5.9:1
     SKEWED calibration set. Nobody has asked what a BALANCED one does. This is a gift.
- Their only proffered mechanism is explicit speculation, quoted verbatim:
  "It MIGHT BE POSSIBLE that introducing variability and unseen data for the quantization
   increases the capability of the model to be robust for all ethnicities."
  => An admitted non-explanation. Our (A) supplies the real one.
- Bit-widths: ONLY 8-bit and 6-bit (+FP32 baseline). **They never went to 4-bit.**
  => Our INT8/6/4 sweep EXTENDS their grid, giving dose-response where they had 2 points.
- Architectures: MobileFaceNet, ResNet-18/34/50/100. Training: MS1MV2, BUPT-Balancedface,
  BUPT-Globalface. Eval: RFW.
- Their future work explicitly asks for **GENDER** bias ("not known if this behaviour is the
  same for gender biases") — our design covers race x gender intersectionally. Direct hit on
  their stated open question.

## PreFIQs (2605.13396, CVPR 2026 BIOM Workshop, **Best Paper**) — NOT a competitor; a GIFT
- Defines face image quality as **stability of L2-normalized embeddings under pruning**,
  measured as Euclidean distance between embeddings from original vs sparsified model.
- Training-free, deterministic. Core thesis: high-utility images live in redundant/stable
  network structures; low-quality images depend on fragile peripheral weights.
- **It is a FIQA paper. Zero demographic analysis.**
=> We can ADOPT their embedding-drift metric as our measurement instrument for (B)/(D), and
   ask the question they did not: **is drift distributed unequally across demographic groups?**
   Their own thesis PREDICTS it should be — if minority faces are the "peripheral/fragile"
   part of the learned distribution, they should drift more. We would be testing a
   best-paper's central claim on an axis its authors never examined, using their own metric.
   Strong, citable, and flattering to a reviewer pool that likely includes them.
