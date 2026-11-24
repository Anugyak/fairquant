# Literature & Feasibility Scan — Nov 22, 2026

## Prior work found (the space is CROWDED — read before claiming novelty)

| Paper | arXiv / Venue | What it did | Gap it leaves |
|---|---|---|---|
| Compressed Models Decompress Race Biases | 2308.11840, BIOSIG 2023 (Oral) | **Quantization only** on face recognition; synthetic vs real calibration data; 5 architectures, 3 training sets; race subgroups | Varies calibration **data source** (synthetic vs real), NOT calibration **demographic composition**. No pruning. No threshold analysis. |
| FairGRAPE | 2207.10888 | Fairness-aware gradient pruning | Face **attribute classification**, not verification |
| Effect of Model Compression on Fairness in FER | 2201.01709 | Compression + fairness | Facial **expression** recognition, not identity verification |
| What Do Compressed DNNs Forget? | 1911.05248 (Hooker) | Pruning → selective forgetting of long tail | General/CelebA, not face verification |
| Characterising Bias in Compressed Models | 2010.03058 (Hooker) | CIE — compression-identified exemplars | General, not face verification |
| Impact of Calibration Data in PTQ and Pruning | 2311.09755 | Calibration data matters | General/LLM, NOT demographic, NOT face |

## Established facts
- Pruning amplifies bias more than quantization (consistent across papers).
- Bias stays flat up to high sparsity then spikes sharply (~>95% in one study) → **non-linear, there's a knee to find**.
- Quantization w/ synthetic calibration data REDUCED bias (2308.11840) — surprising, under-explained.
- Aggregate accuracy is a misleading summary statistic — core motivating claim, well supported.

## Candidate gap (TO BE CONFIRMED by novelty agent)
Calibration-set **demographic composition** as a controlled independent variable in face
verification PTQ. 2308.11840 varied synthetic-vs-real, not who-is-in-it.
Second candidate: per-subgroup **decision threshold** shift after compression.

## Dataset access status
- **RFW**: whdeng.cn UNREACHABLE from here (ECONNREFUSED). Needs email to wangmei1@bnu.edu.cn
  w/ name, affiliation, dept, position, institutional email. NO institutional email = risk.
  Anugya has UNT -> should use UNT address, not gmail. LONG POLE — start immediately.
- **BFW**: Dropbox, no agreement. BUT ships image PATHS + precomputed scores, NOT raw images.
  Underlying images are VGGFace2-derived (VGGFace2 withdrawn) → access risk.
- **FairFace**: CC BY 4.0, GitHub/HuggingFace, immediate download, 108,501 imgs, 7 race groups,
  gender + age. NO GATEKEEPING. ← safest foundation.
  CAVEAT: FairFace is an ATTRIBUTE dataset (no identity labels) → cannot do verification
  pairs natively. Need identity-labelled data for verification protocol.

## Fairness metrics standard in subfield (confirm w/ agent)
STD of subgroup accuracy; max-min gap; SER (Skewed Error Ratio); FDR (Fairness Discrepancy Rate).

## Hardware constraint
M4 MacBook Air, 16GB, 48GB free. Python 3.14 installed (TOO NEW — pin 3.11). No torch yet.
No CUDA. INT8 PTQ backend on arm64 macOS = open question (agent verifying).

## Dataset decision tree (SOLVED — key insight)
Problem: FairFace = ungated but NO identity labels -> cannot build verification pairs.
Solution found in lit (arXiv 2307.10011, 2405.15965): annotate an IDENTITY-labelled set with
demographics predicted by a FairFace-trained classifier, majority-vote per identity.

Tiered plan:
- **Tier A (gated, best)**: RFW — 4 groups x 6000 pairs, the field-standard bias benchmark.
  Apply day 1 via UNT email. Site currently unreachable -> may fail.
- **Tier B (ungated, solid)**: LFW (13,233 imgs / 1,680 subjects / 6,000 standard pairs,
  freely downloadable, sklearn fetch_lfw_pairs) + FairFace-classifier race/gender labels,
  majority vote per identity. PRECEDENT EXISTS in published work.
  Caveat: LFW is demographically skewed (mostly White male) -> small minority subgroups.
  That skew is itself the long-tail condition the hypothesis predicts gets hurt most.
- **Tier C**: DemogPairs (10.8K imgs, balanced Asian/Black/White x M/F, FG 2019) — check access.
- DiveFace: DEAD (Megaface decommissioned, download removed 2024). Do not plan on it.
- IJB-C: Creative Commons but NIST-style request process.

=> Project is FEASIBLE WITHOUT ANY GATED DATASET via Tier B. RFW is upside, not a dependency.

## GAP CONFIRMED — three independent confirmations
1. **"Review of Demographic Fairness in Face Recognition" (2502.02309, Feb 2026)** — the
   definitive survey of the fairness side. Does **NOT mention compression/quantization/pruning
   AT ALL**. Lists as open problem: "Fairness in emerging FR applications (mobile, EDGE DEVICES)".
2. **compression_bias_survey (Caldeira et al., authors of closest prior work 2308.11840)** —
   explicitly state "the need to direct compression research toward model fairness in future works."
3. **FER compression paper (2201.01709) future work** — "investigate ... quantization-aware
   training to mitigate bias during the optimization process."
=> The fairness community and the efficiency community are not citing each other. That IS the gap.

## FairCal (2106.03761, ICLR'22) — the perfect complement, NOT a competitor
- Post-hoc calibration: K-means clusters embeddings, per-cluster beta calibration.
- NO demographic labels needed at test time. NO compression involved (confirmed).
- Cuts FPR disparity 15X -> 1.2X on RFW/BFW w/ FaceNet + ArcFace.
- => Nobody has asked: **does FairCal still work after you quantize the model?**
  If compression breaks the cluster structure FairCal depends on, that's a finding.
  If FairCal repairs compression-induced bias for free, that's a BETTER finding (a mitigation).
  Either outcome is publishable. This is a rare "no-lose" experiment.

## Fairness metrics (standard, confirmed from survey)
- STD of per-subgroup accuracy (lower better)
- SER = max_error/min_error across groups (1.0 = fair)
- FDR(tau) = 1 - (a*A(tau) + (1-a)*B(tau)); A,B = max abs diff in FMR, FNMR
- GARBE = Gini-based; IR (Inequity Rate); d-prime; MAD; CEI
- Report FMR/FNMR per subgroup at fixed global threshold — this is the field convention.
