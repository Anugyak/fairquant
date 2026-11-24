# fairquant

**Who pays for efficiency? Demographic calibration bias in quantized face recognition.**

Post-training quantization (PTQ) needs a *calibration set* — a few hundred images pushed
through the network to estimate activation ranges. The field treats it as plumbing. This
repo tests whether **who appears in that set determines who the compressed model fails on.**

## Why this question

The closest prior work — *Compressed Models Decompress Race Biases* (Neto et al.,
**BIOSIG 2023, Best Paper**) — found that quantizing with **synthetic** calibration data
produces a **less** racially biased model, and offered no mechanism:

> "It **might be possible** that introducing variability and unseen data for the
> quantization increases the capability of the model to be robust for all ethnicities."

Reading their setup closely: their synthetic calibration data is itself
**365,889 Caucasian vs. 61,966 African — a 5.9:1 skew**. They report the imbalance and
never test a balanced version. The `skewed_5p9to1` condition here reproduces that exact
ratio so it can be compared against a balanced control.

## Research questions

| RQ | Question | Status |
|----|----------|--------|
| **RQ1** | Does calibration-set demographic composition causally control per-subgroup degradation? | **Falsified** — see Findings |
| **RQ2** | Is post-compression unfairness a *threshold artifact* or genuine discriminability loss? | pending |
| **RQ3** | Is compression damage demographically uneven, and where? | partial |

## Findings so far

**The subgroup damage ordering is a fixed property of the model, not of the calibration set.**

Across 6 calibration conditions x 3 seeds (18 runs), the activation-clipping rate ordering
is identical every time — **African > Asian > Indian > Caucasian** — including when
calibrating *exclusively on African faces*. The max/min disparity ratio is essentially
constant at **1.1917 (sd 0.0036)**.

What the calibration set *does* control is the overall **level**: calibrating on African
faces (which have wider-tailed activations) produces a wider range that clips every group
less. It is a uniform shift, not a reweighting.

Two mitigations tested, both negative:
- re-balancing *who* is in the calibration set: no effect on the ordering
- giving each group its *own* calibration range: disparity got slightly worse
  (1.188 -> 1.243); it redistributes rather than reduces

This offers a mechanism for the BIOSIG 2023 synthetic-data result its authors could not
explain: synthetic faces likely widen the activation range, reducing clipping for
everyone. Their own synthetic set was 5.9:1 skewed yet still helped — consistent with a
range-*width* mechanism, not a composition one.

Full detail and caveats: `docs/08-MAIN-RESULT-h1-falsified.md`.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Verified on Python 3.13 + torch 2.15.0, Apple M4 (MPS available). No CUDA required;
every result in this repo was produced on a 16 GB MacBook Air.

Run the tests:

```bash
.venv/bin/python -m pytest tests/ -q      # 53 tests
```

Ten of those need the 174 MB ArcFace checkpoint and skip themselves when it is absent,
so a fresh clone can run the suite before downloading anything.

## Reproducing the results

**No data or model weights are committed** (see `.gitignore`); everything is fetched
from its original source. Expect roughly 1 GB of downloads and about 45 minutes of CPU
time for the full pipeline.

```bash
# 0. fetch LFW (235 MB: 13,233 images + the canonical 2,200-pair protocol)
mkdir -p data/raw
for f in pairs/test-00000-of-00001 data/train-00000-of-00001; do
  curl -L -o "data/raw/$(echo $f | tr '/' '_').parquet" \
    "https://huggingface.co/datasets/logasja/lfw/resolve/main/$f.parquet"
done

# 1. align faces + assign a demographic group per identity   (~25 min, CPU)
#    downloads insightface buffalo_l (341 MB) and the FairFace ViT on first run
PYTHONPATH=src .venv/bin/python scripts/01_label_demographics.py --device cpu

# 1b. build the balanced within-group verification protocol  (~1 min)
PYTHONPATH=src .venv/bin/python scripts/01b_build_pairs.py --per-group 2000

# 2. accuracy grid: calibration condition x bit-width x seed (slow; optional)
PYTHONPATH=src .venv/bin/python scripts/02_run_experiment.py
PYTHONPATH=src .venv/bin/python scripts/03_analyze.py

# 3. THE MAIN EXPERIMENT: per-subgroup activation clipping   (~20 min per model)
PYTHONPATH=src .venv/bin/python scripts/04_clipping_experiment.py \
    --model-tag arcface_r50
```

Use `--device cpu` for step 1. Running the FairFace ViT on MPS deadlocks in
`MTLCommandBuffer waitUntilCompleted` partway through a 13k-image loop.

To reproduce the model-invariance result, download the other two model packs and point
`--onnx` at them:

```bash
.venv/bin/python -c "from insightface.utils import storage; \
  [storage.ensure_available('models', n) for n in ('buffalo_s', 'antelopev2')]"

PYTHONPATH=src .venv/bin/python scripts/04_clipping_experiment.py \
    --onnx ~/.insightface/models/buffalo_s/w600k_mbf.onnx --model-tag mobilefacenet
PYTHONPATH=src .venv/bin/python scripts/04_clipping_experiment.py \
    --onnx ~/.insightface/models/antelopev2/antelopev2/glintr100.onnx --model-tag glint_r100
```

Committed result CSVs sit in `outputs/`, so the analysis can be re-run without
regenerating anything.

## Data and model

| Asset | Source | Access |
|---|---|---|
| LFW images + 2,200 standard pairs | `logasja/lfw` (HuggingFace parquet) | ungated |
| ArcFace R50 (512-d, WebFace600K) | insightface `buffalo_l` → `w600k_r50.onnx` | ungated, auto-download |
| Race labels | `NikhilJaddu/fairface-race-vit` (FairFace 7-class) | ungated |

LFW ships no demographic annotations, so they are predicted and reduced to one label per
identity by **majority vote** — published precedent: arXiv:2307.10011, arXiv:2405.15965.
FairFace's 7 classes are collapsed onto the RFW 4-group taxonomy (Caucasian / African /
Asian / Indian) for comparability with the prior work. *Middle Eastern* and
*Latino_Hispanic* have no clean RFW counterpart and are excluded rather than forced.

**Nothing here is licence-gated.** RFW would be preferable — it is the field-standard
bias benchmark and would let these results be compared directly against the prior work —
but it requires emailed approval from its maintainers. The project runs to completion
without it.

## Design decisions worth knowing

**Quantization is simulated, by design.** Round → clamp → dequantize, in float32 —
exactly QuantFace's scheme, verified bit-exact against its reference implementation
(`tests/test_quantize.py::test_matches_quantface_reference`). This runs unmodified on
Apple Silicon at arbitrary bit-width, reproduces the numerics of low-bit inference, and
matches what the prior work did. It measures accuracy and bias, **not** latency — no
speedup claims are made.

**Why ONNX rather than the PyTorch backbone.** insightface's ArcFace folds BatchNorm into
Conv and uses a different residual arrangement from QuantFace's `iresnet50`, so weights
cannot be transplanted soundly. Quantizing the ONNX graph in place keeps *real pretrained
weights*, which matters: fairness numbers from a randomly-initialised network would be
meaningless.

**Calibration size is held constant across conditions** (`tests/test_calibration.py`), so
composition is the only thing that varies — otherwise set size becomes a confound and the
causal claim collapses.

**Calibration and evaluation are disjoint.** Identities appearing in eval pairs are barred
from calibration.

**Pairs are assigned to a group only when both faces share it.** Cross-group pairs are a
different phenomenon and are excluded rather than attributed to one side.

**Weights are held at FP32 in the primary grid.** Measured: W4-weights-only gives cosine
0.199 vs FP32, while A4-activations-only gives 0.975 — weight quantization causes
essentially all the damage. Since weights are calibration-*independent*, quantizing them
leaves the calibration set controlling almost nothing, and the first version of this
experiment could not have detected its own hypothesis. Asserted in
`tests/test_pipeline.py::test_weight_quantization_dominates_activation_quantization`.

**Clipping, not rounding, is the damage mechanism.** Clipping ArcFace activations to a
calibration-derived range with *no quantization at all* drops cosine-vs-FP32 to 0.016.
Only ~0.2% of activations lie outside the p99.9 range, but they carry the identity
signal. `clip_to_calibration` therefore defaults to `False`, and per-subgroup **clipping
rate** is the primary dependent variable — it is the mechanism, and it is far more
sensitive than end-to-end accuracy.

**Activation bit-width is not monotonic, for a real reason.** ONNX `QuantizeLinear` with
an int8 zero-point stores to int8 regardless of the nominal bit-width. At `a_bits=8` the
int8 limit coincides with the calibrated range, so the quantizer also clips; at 6 or 4
bits the coarser scale leaves headroom and out-of-range values pass through. A8 therefore
scores *worse* than A6. Asserted in
`tests/test_pipeline.py::test_activation_bits_are_not_monotonic`.

**Multi-consumer tensors are skipped.** Four tensors feed both a `BatchNormalization` and
a `Conv`; rewriting only the Conv consumer desynchronised the residual path and silently
corrupted the network.

## Metrics

Following *Review of Demographic Fairness in Face Recognition* (arXiv:2502.02309):

- **threshold-dependent** — per-subgroup FMR/FNMR, STD of subgroup accuracy, SER (skewed
  error ratio), FDR (NIST-adopted)
- **threshold-independent** — d′

Reporting both is what lets RQ2 separate a threshold artifact from real information loss:
if FDR degrades while d′ holds, the disparity is recoverable by re-thresholding.

## Limitations

- Demographic labels are **predicted, not self-reported**. Race categories here are
  socially constructed and dataset-imposed; the benchmark's taxonomy is used as-is.
- LFW is demographically skewed (predominantly Caucasian), so minority subgroups have few
  pairs and correspondingly wide error bars. That skew is itself the long-tail condition
  the hypothesis concerns, but it limits statistical power.
- 1:1 verification only, not 1:N identification.
- Single evaluation dataset unless RFW access is granted.
- Single model (ArcFace R50). Whether the fixed subgroup ordering is model-invariant is
  the obvious next experiment.
- Clipping rate is a mechanism-level proxy; end-to-end accuracy under a survivable
  quantization regime should corroborate it.
- The per-group mitigation test used one seed and only 60 Indian eval images.

## Layout

```
src/fairquant/
  data.py           LFW loading, SCRFD alignment, pair construction
  demographics.py   FairFace race classifier, per-identity majority vote
  calibration.py    the independent variable: 7 calibration compositions
  onnx_quant.py     simulated low-bit quantization of the real ArcFace graph
  clipping.py       per-subgroup activation clipping (primary measurement)
  metrics.py        FMR/FNMR, STD, SER, FDR, d'
  quantize.py       QuantFace torch path (reference / future QAT work)
  backbones/           vendored from QuantFace (GPL-3.0 — see LICENSE)
  quantization_utils/  vendored from QuantFace / ZeroQ (GPL-3.0)
scripts/            00 convert · 01 label · 01b pairs · 02 experiment
                    · 03 analyze · 04 clipping experiment
tests/              53 tests
docs/               research notes 01–09, plus the full proposal
outputs/            committed result CSVs and run logs
```

## Further reading

| | |
|---|---|
| `docs/PROPOSAL.md` | the full research proposal |
| `docs/08-MAIN-RESULT-h1-falsified.md` | the main result and its caveats |
| `docs/09-model-invariance-REPLICATES.md` | replication across three models |
| `docs/07-activation-quant-debugging.md` | the bugs found, and what each one changed |
| `ETHICS.md` | intended use, uses not supported, interpretive limits |
