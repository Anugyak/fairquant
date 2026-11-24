# Toolchain — EMPIRICALLY VERIFIED on this M4 (Nov 22, 2026)

## Decision: stay with QuantFace simulated quantization as PRIMARY
Our RQ is about NUMERICS of low-bit inference + demographic bias, not latency.
QuantFace fake-quant runs on CPU AND MPS, arbitrary bit-width (W8/W6/W4 verified),
and matches the prior work exactly -> directly comparable. KEEP AS PRIMARY.
ONNX Runtime INT8 = OPTIONAL secondary "real deployment" validation, not required.

## insightface 2.1 — THE BIG UPDATE (supersedes old arm64 advice)
- insightface jumped 0.7.3 (2023) -> **2.1 (Oct 2026)**, now ships pure-Python
  py3-none-any.whl. **No Cython build, no Rosetta.** All old arm64 build-failure
  GitHub issues are OBSOLETE.
- buffalo_l = 341.3 MB total. w600k_r50.onnx = 174.4MB = **ArcFace R50, 512-d**.
  det_10g.onnx (SCRFD) 16.9MB for detection/alignment.
- => Gives us a REAL pretrained ArcFace without needing the QuantFace Google Drive.
  **Removes our dependency on a 2022 Drive folder.**

## facenet-pytorch — USE --no-deps
Plain install DOWNGRADES torch 2.15 -> 2.2.2 and numpy -> 1.26.4 (it pins torch<2.3).
`pip install --no-deps facenet-pytorch` works fine on torch 2.15 + MPS. VGGFace2 111.9MB.

## PyTorch native INT8 on arm64 — works but NOT needed by us
- supported_engines = ['qnnpack'] only (fbgemm is x86). **default qengine = 'none'**
  -> MUST set torch.backends.quantized.engine='qnnpack' explicitly. This is the cause
  of most "Could not run quantized::conv2d" reports.
- torch.ao.quantization DEPRECATED since 2.8, removal slipped to 2.16. torch 2.15 = safe. PIN IT.
- **PT2E / XNNPACKQuantizer: GONE from torch core in 2.15**; moved to torchao 0.18 which
  has NO XNNPACKQuantizer (only x86/arm/xpu inductor). ARM PT2E PR #146690 CLOSED UNMERGED.
  **Do not plan on PT2E.**
- **MPS quantization confirmed IMPOSSIBLE**:
    NotImplementedError: aten::empty_quantized ... 'QuantizedMPS' backend
    NotImplementedError: aten::quantize_per_tensor not implemented for MPS
  NOTE: .to('mps') on a quantized module SILENTLY SUCCEEDS, fails only at forward.

## ONNX Runtime path (optional secondary)
ResNet-50: 98.1MB -> 25.1MB, cosine 0.99986, 2.5-3x faster. CoreMLExecutionProvider available.
LANDMINE: w600k_r50.onnx is **opset 11**; per_channel=True needs opset 13+ ->
  INVALID_GRAPH "Unrecognized attribute: axis". Fix: per_channel=False, OR rewrite opset to 13.
  Always run quant_pre_process() first.
LANDMINE: **INT8 is SLOWER on CoreML EP** (23.2 ms/img) than FP32 (1.80) — QDQ nodes fall
  off the ANE. Use INT8+CPU or FP32+CoreML, never INT8+CoreML.

## *** CRITICAL ACCURACY CAVEAT — affects experimental design ***
On the REAL ArcFace model, INT8 cosine agreement was only **0.92-0.95**, NOT the 0.9999
seen on a generic CNN. The **25 PRelu ops quantize poorly**.
=> **MUST report verification accuracy (TAR@FAR on LFW/CFP-FP), NOT just cosine/embedding drift.**
=> Consider excluding PRelu / first+last layers from quantization as an ablation.
This is good news for the study: it means there IS real signal to measure at 8-bit,
reducing the null-result risk I was worried about.

## Throughput — MEASURED, 20k images @112x112
| path | ms/img | 20k total |
|---|---|---|
| CoreML W8 (ANE) | 0.61 | 0.2 min |
| PyTorch MPS bs32-128 | ~2.0 | 0.7 min |
| ORT CoreML EP | 1.80 | 0.6 min |
| ORT CPU INT8 (10 thr) | 14.6 | 4.9 min |
| PyTorch CPU bs64 | 28.8 | 9.6 min |
**Minutes, not hours, on every path.** MPS needs batching: bs=1 is 8.6ms (worse than CPU), bs>=32 is 2.0.

## Memory — not a constraint
R100 + ArcFace head full fwd/bwd/step on MPS: **bs=256 OK at 0.54 GB**. 16GB is plenty.
(But QAT fake-quant must run on CPU per above -> 15-30x slower than these MPS numbers.)

---
# RUNTIME ISSUES HIT DURING IMPLEMENTATION (Nov 22, 2026)

## *** MPS DEADLOCK in HF ViT inference — AVOID MPS for transformers ***
Running the FairFace ViT race classifier on MPS over 13,233 images **HUNG**.
Process sat at 0.0% CPU (was 497%), stack trace pinned at:
    at::mps::MPSStream::commitAndWait()
      -> -[_MTLCommandBuffer waitUntilCompleted]   <-- never returns
Not our code — an MPS/Metal driver stall on sustained ViT inference.
**FIX: run the race classifier on CPU.** ~17 img/s for align+classify; 13k imgs ~20 min.
Our own quantization/ArcFace path is ONNX Runtime CPU and is unaffected.
LESSON: MPS is fine for short bursts (our smoke tests passed) but is NOT reliable for
long unattended HF-transformer loops. Use CPU for batch jobs; keep MPS for interactive.

## ONNX ArcFace is NOT weight-compatible with QuantFace's iresnet50
Checked empirically:
   w600k_r50.onnx : conv=53 (ALL with bias), bn=26, prelu=25
   torch iresnet50: conv=53, bn=78, prelu=25, linear=1
ONNX has **BatchNorm FOLDED INTO Conv** and a different residual order
(ONNX: Conv->PRelu->Conv->Add->BN  vs  torch: BN->Conv->BN->PReLU->Conv->BN).
=> Weight transplant is NOT sound; BN-folding is not reliably invertible.
=> **SOLUTION: quantize the ONNX graph in place** (src/fairquant/onnx_quant.py).
   Keeps REAL pretrained weights. Evaluating a randomly-initialised net would have made
   every fairness number meaningless — this was the single most important correctness call.

## BUG FOUND & FIXED: zero-point sign error (would have invalidated everything)
First implementation had `zp = round(scale*x_min) - 2**(k-1)`; QuantFace uses `+`.
Symptom: EVERY weight collapsed to ONE value; cosine-vs-fp32 = -0.03 and IDENTICAL
across W8/W6/W4 (a dead giveaway — bit-width should change the result).
Now verified **bit-exact vs QuantFace's AsymmetricQuantFunction** (max diff 0.0 at W8/W6,
1.5e-8 at W4) in tests/test_quantize.py::test_matches_quantface_reference.
Post-fix weight-quant relative error: W8=0.008, W6=0.033, W4=0.139 (correct monotone).
Post-fix cosine vs FP32 on REAL ArcFace: W8=0.975, W6=0.661, W4=0.080.
=> Confirms the agent's warning that real ArcFace degrades FAR more than a generic CNN
   (0.9999). GOOD NEWS for the study: there IS real signal at 8-bit; null-result risk down.

## Dataset obtained — no gated access needed
logasja/lfw (HuggingFace parquet):
  data/train : 13,233 imgs, 5,749 identities   (= the real full LFW)
  pairs/test : 2,200 pairs, EXACTLY 1100 match / 1100 non-match, filenames carry identity
Model: insightface buffalo_l auto-downloaded, w600k_r50.onnx = 174.4MB real ArcFace R50.
Race labels: NikhilJaddu/fairface-race-vit, 7 FairFace classes -> collapsed to RFW 4-group.
