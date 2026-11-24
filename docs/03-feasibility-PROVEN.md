# Feasibility — PROVEN ON THIS MACHINE (Nov 22, 2026)

## THE BIG RESULT: Apple Silicon quantization risk is GONE
QuantFace (github.com/fdbtrs/QuantFace, ICPR'22, Boutros et al.) — the EXACT method used by
the closest prior work (2308.11840 BIOSIG Best Paper) — uses **SIMULATED ("fake") quantization**,
derived from ZeroQ. Confirmed by reading quantization_utils/quant_utils.py:
    linear_quantize() -> torch.round(scale*x - zp) -> clamp -> linear_dequantize()
All in **float32**. NO INT8 kernels. NO fbgemm. NO qnnpack. NO platform-specific code.
=> Runs on arm64 macOS unmodified, on CPU *and* MPS. The entire "no INT8 backend on Apple
   Silicon" problem is IRRELEVANT to this project.
=> For a FAIRNESS study this is not a compromise: simulated quantization reproduces the exact
   NUMERICS of low-bit inference. We measure accuracy/bias, not wall-clock latency. This is
   also precisely what the prior work did, so we are directly comparable to it.

## Live test run on THIS M4 MacBook Air (16GB)
    cpu: OK emb=(8,512) finite=True t=0.23s
    mps: OK emb=(8,512) finite=True t=0.40s
    W8A8 / W6A6 / W4A4 all produce finite embeddings
(std values huge only because weights were randomly initialised in the smoke test, not pretrained.)

## Environment — RESOLVED, simpler than expected
- Python **3.13** works. NO need to downgrade to 3.11. (3.14 still too new.)
- `torch 2.15.0`, MPS available = True. Plain `pip install torch`, no special index.
- requirement.txt lists mxnet==1.6.0 + cv2 + sklearn (stale names, mxnet won't build on arm64)
  -> ONLY needed for their .rec/MXNet training dataloader + their eval harness.
  We are NOT training. We write our own dataloader over image folders. **Skip mxnet entirely.**

## Calibration is a clean, swappable independent variable — EXACTLY what (A) needs
quantization_utils/quant_modules.py :: class QuantAct
  - register_buffer('x_min'), register_buffer('x_max')
  - while self.running_stat is True -> absorbs min/max of every batch it sees
  - fix() sets running_stat=False and FREEZES the ranges
API:  quantize_model(backbone, wq, aq) -> unfreeze_model(m) -> [push CALIB IMAGES] -> freeze_model(m)
=> **Whatever images you push through during the unfrozen window IS the calibration set.**
   Swapping calibration demographics = swapping the images in that loop. NO surgery required.
   The independent variable for experiment (A) is a one-line dataloader change.

## Bit-width is an arbitrary int
config.wq / config.aq are plain ints (repo ships 6). AsymmetricQuantFunction takes k.
=> W8/W6/W4 all work (verified). Prior work only did 8 and 6 -> **we extend the grid to 4-bit**,
   which is exactly where the LLM literature says bias effects get LARGE. Protects against a null.

## Pretrained checkpoints available (Google Drive, per README)
ResNet100 / ResNet50 / ResNet18 / MobileFaceNet, each as:
FP32 baseline, W8A8(real), W8A8(synthetic), W6A6(real), W6A6(synthetic)
=> We get the prior work's EXACT models for free -> direct comparability, no training.
TODO: confirm Drive links live + file sizes before relying on them.

## Remaining open item
Toolchain agent still running (ONNX/CoreML paths, face detection, embedding throughput).
Its findings are now NICE-TO-HAVE, not blocking — the simulated-quantization path above
already makes the whole project viable on this laptop.
