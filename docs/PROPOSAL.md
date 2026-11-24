# Who Pays for Efficiency? Demographic Calibration Bias in Quantized Face Recognition

**Anugya Khadka** — PhD application research project
Draft v1 · 22 November 2026

---

## 1. One-paragraph summary

Face recognition models are quantized to run on phones and edge devices. Post-training
quantization (PTQ) requires a *calibration set* — a few hundred images pushed through the
network to estimate activation ranges. The field treats this set as a technical afterthought.
This project asks a question nobody has asked: **does who appears in the calibration set
determine who the compressed model fails on?** We show that calibration-set demographic
composition is a controllable, causal lever on the fairness of the deployed model — and that
a large, unexplained result in the existing literature is probably an artifact of it.

---

## 2. Motivation: an unexplained result sitting in plain sight

The closest prior work, *Compressed Models Decompress Race Biases* (Neto et al., **BIOSIG 2023,
Best Paper**, arXiv:2308.11840), reports a genuinely strange finding: quantizing with
**synthetic** calibration data produces a **less racially biased** model than quantizing with
real data.

The authors offer no mechanism. Their stated explanation is, verbatim:

> "It **might be possible** that introducing variability and unseen data for the quantization
> increases the capability of the model to be robust for all ethnicities."

That is an admitted non-explanation. And reading their setup closely reveals something they
report but never test: **their synthetic calibration data is itself severely imbalanced —
365,889 Caucasian vs. 61,966 African images, a 5.9:1 skew.** They note the imbalance and move on.

So the field's headline result on compression and fairness was obtained with a 5.9:1 skewed
calibration set, and nobody has run the balanced control.

**This project runs that control.** If calibration demographics drive the effect, we supply the
missing mechanism for a best-paper result and hand practitioners a fix that costs nothing:
*change which images you calibrate on.*

---

## 3. The gap, confirmed from three independent directions

1. **The fairness side has not noticed compression.** *Review of Demographic Fairness in Face
   Recognition* (arXiv:2502.02309, Feb 2026) — the definitive survey — **does not mention
   compression, quantization, or pruning once.** It lists as an open problem: *"fairness in
   emerging FR applications (mobile, **edge devices**)."*

2. **The compression side admits it hasn't done fairness.** The survey *Model Compression
   Techniques in Biometrics* (Caldeira et al., *Information Fusion* 114:102657, 2025) — by the
   authors of the BIOSIG paper — calls for *"direct[ing] compression research toward model
   fairness in future works."*

3. **The specific question is open.** A dedicated novelty audit found no controlled experiment
   varying calibration-set demographics in face recognition. The nearest neighbour, **Fair-GPTQ**
   (TACL 2026), is LLM-only and modifies the quantization *objective*; it reports that
   demographically diverse calibration data improves group-bias metrics — supporting our
   hypothesis's plausibility without claiming it for vision.

**Two mature literatures, adjacent, not citing each other.** That is the gap.

---

## 4. Research questions

**RQ1 (primary).** Does the demographic composition of the PTQ calibration set causally control
per-subgroup accuracy degradation in face verification?
> *H1: Subgroups underrepresented in the calibration set suffer disproportionate degradation,
> and the effect grows as bit-width falls.*

**RQ2 (second axis).** How much post-compression unfairness is a **threshold artifact** (the
score distribution shifted, recoverable for free by re-thresholding) versus **genuine
discriminability loss** (information destroyed)?
> *Decomposition: report a threshold-dependent metric (FDR/SER) alongside a threshold-independent
> one (d′). If FDR degrades but d′ holds, the unfairness is free to fix. Nobody has run this
> decomposition on compressed face models.*

**RQ3 (mechanism).** Where does compression damage localize, and is drift demographically uneven?
> *PreFIQs (Kolf et al., **CVPR 2026 BIOM Workshop, Best Paper**) defines image quality as
> embedding stability under pruning — high-utility images live in "redundant, stable structures,"
> low-quality ones depend on "fragile, peripheral weights." It contains zero demographic analysis.
> Its own thesis predicts minority faces — the sparse tail of the training distribution — should
> drift more. We adopt their metric and test their claim on the axis they never examined.*

---

## 5. Method

### 5.1 Models
Pretrained QuantFace checkpoints (**all 20 publicly downloadable, verified**): ResNet-100/50/18
and MobileFaceNet, FP32 + W8A8/W6A6 (real and synthetic). Same models as the prior work →
**directly comparable**. We train nothing from scratch.

### 5.2 Quantization — and why this runs on a laptop
QuantFace uses **simulated ("fake") quantization** inherited from ZeroQ:
`linear_quantize → clamp → linear_dequantize`, entirely in float32 via `torch.round`.
No INT8 kernels, no fbgemm/qnnpack, no platform-specific code.

**Verified running on the target machine (M4 MacBook Air, 16 GB):**
```
cpu: OK emb=(8,512) finite=True t=0.23s
mps: OK emb=(8,512) finite=True t=0.40s
W8A8 / W6A6 / W4A4 → all finite
```
For a *fairness* study this is not a compromise: simulated quantization reproduces the exact
numerics of low-bit inference. We measure accuracy and bias, not wall-clock latency — and it is
precisely what the prior work did.

### 5.3 The independent variable (RQ1)
`QuantAct` buffers `x_min`/`x_max` while `running_stat=True`; `freeze_model()` locks them.
**Whatever images flow through during that window *is* the calibration set.** Swapping its
demographics is a dataloader change, not surgery:

```python
qmodel = quantize_model(backbone, wq=k, aq=k)
qmodel = unfreeze_model(qmodel)
for batch in CALIBRATION_SET:        # <-- the independent variable
    qmodel(batch)
qmodel = freeze_model(qmodel)
```

**Calibration conditions** (N≈512 images each, size held constant):
| Condition | Composition |
|---|---|
| `balanced` | equal per race × gender cell |
| `caucasian_only` | single-group |
| `african_only` | single-group |
| `asian_only` | single-group |
| `indian_only` | single-group |
| `skewed_5.9to1` | **replicates the prior work's synthetic skew** |
| `random` | uncontrolled baseline |

**Bit-widths: W8A8, W6A6, W4A4.** The prior work stopped at 6-bit. The LLM literature finds INT8
produces 4–6× fewer bias changes than INT4 — so an INT8-only study risks a null result.
Sweeping to 4-bit buys a **dose–response curve** instead of a single point. *This design choice
is what protects the project from a dead end.*

Each cell × 3 seeds (calibration images resampled) → report mean ± std.

### 5.4 Evaluation data — tiered, de-risked
- **Tier A (preferred):** RFW — 4 groups × 6,000 pairs, the field-standard bias benchmark; enables
  direct comparison to prior work. *Requires emailed license request; site currently unreachable.*
- **Tier B (ungated fallback, no permission needed):** LFW (13,233 images / 1,680 identities /
  standard 6,000 pairs) + demographic labels from a FairFace-trained classifier, majority-vote per
  identity. **Published precedent exists** (arXiv:2307.10011, 2405.15965). FairFace is CC BY 4.0.
- **Tier C:** DemogPairs (balanced Asian/Black/White × M/F).
- *DiveFace is dead* (MegaFace decommissioned; download removed 2024) — not planned on.

**The project completes even if every gated request is denied.** RFW is upside, not a dependency.

### 5.5 Metrics
- **Threshold-dependent:** per-subgroup FMR/FNMR, **STD**, **SER** (skewed error ratio),
  **FDR** (NIST-adopted since 2019)
- **Threshold-independent:** **d′** — *essential* for RQ2; the pairing is how you *prove* a shift
  is an artifact
- **Mechanism:** embedding drift ‖e_fp32 − e_quant‖₂ per subgroup (PreFIQs-style)

---

## 6. Why every outcome is publishable

| Outcome | Interpretation |
|---|---|
| Calibration demographics **matter** | Supplies the missing mechanism for a best-paper result; yields a free mitigation |
| Calibration demographics **don't matter** | Falsifies the leading explanation for the synthetic-data effect; redirects the field |
| **Partial / bit-width-dependent** | The most interesting case — locates the knee where fairness collapses |

For an application project this de-risking is the point: **there is no path that ends with
nothing to write about.**

---

## 7. Feasibility — all dependencies verified

| Dependency | Status |
|---|---|
| Quantization on Apple Silicon | ✅ **Tested live on this M4** — CPU + MPS, W8/W6/W4 |
| Python / PyTorch | ✅ Python **3.13** + `torch 2.15.0`, MPS available. No downgrade needed |
| Pretrained models | ✅ All 20 QuantFace checkpoints publicly downloadable |
| Calibration swappable | ✅ Confirmed by source inspection — one-line change |
| Arbitrary bit-width | ✅ `wq`/`aq` are plain ints; W4A4 verified |
| Evaluation data | ✅ Ungated Tier-B path requires zero permissions |
| Training compute | ✅ **None required** — forward passes only |

*Note: QuantFace's `requirement.txt` pins `mxnet==1.6.0` (won't build on arm64). It is needed only
for their MXNet `.rec` dataloader and eval harness — we write our own over image folders and skip
it entirely.*

---

## 8. Plan

**Phase 1 — Infrastructure (wks 1–3).** Env; download checkpoints; FairFace-classifier demographic
labelling of the identity set; verification-pair protocol; reproduce an FP32 baseline matching
published numbers. *Gate: baseline matches literature.*
**Phase 2 — RQ1 core (wks 4–7).** Calibration conditions × bit-widths × seeds; per-subgroup metrics.
*Gate: is there a dose–response signal?*
**Phase 3 — RQ2 threshold decomposition (wks 8–10).** Global vs. per-subgroup thresholds;
FDR/SER vs. d′; quantify the recoverable fraction.
**Phase 4 — RQ3 mechanism (wks 11–13).** Per-subgroup embedding drift; layer-wise localization.
**Phase 5 — Write-up (wks 14–16).** Paper draft, clean repo, reproducibility pack.

*Day 1, in parallel: email the RFW request from the UNT institutional address.*

---

## 9. Venues
- **IJCB 2027** — lists bias/fairness *and* efficient/compact models. Best topical fit.
- **BIOSIG 2027** — where the closest prior work won Best Paper. Receptive audience, realistic bar.
- **CVPR/WACV workshops** (BIOM, DVPBA, FRCSyn); **ACM FAccT**.

---

## 10. Fit to candidate background
- **Quantization** — compressed ResNet-50 by 75% at <2% accuracy loss (*Microplastic
  Classification*). Same technique, now the object of study rather than the tool.
- **Attention/embedding interpretability** — custom attention for essay-score attribution
  (*Automated Essay Scoring*). Here: where compression damages the embedding space.
- **Controlled empirical benchmarking** — 50+ configuration hyperparameter study (*NanoGPT*);
  comparative analysis of 6+ LLM architectures (Neelcamp). This project is that exact skill
  aimed at an open question.

Reads as escalation of an existing trajectory, not a pivot — and bridges efficiency +
interpretability methods with a vision application.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| RFW access denied/unreachable | Tier-B ungated path; **not a dependency** |
| Null result at INT8 | W4A4 included by design — where effects are largest |
| Prior work scooped RQ1 | **Checked full text: no demographic ablation exists.** Confirmed open |
| PreFIQs overlap | Different task (FIQA, no demographics); we adopt its metric, ask a new question |
| Predicted demographic labels are noisy | Majority-vote per identity; report classifier accuracy; sensitivity analysis |
| Ethics | Public research datasets under their licenses; bias *measurement*, not deployment; no new face data collected |

---

## 12. Honest limitations
- Predicted (not self-reported) demographic labels on Tier B. Race categories are socially
  constructed and dataset-imposed; we use the benchmark's taxonomy and say so plainly.
- Simulated quantization measures numerics, not latency — appropriate here, but we will not claim
  measured speedups.
- Verification only (1:1), not identification (1:N).
- Single-dataset evaluation unless RFW access is granted.
