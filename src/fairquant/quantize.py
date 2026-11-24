"""Simulated low-bit quantization with a demographically-controlled calibration set.

QuantFace (ICPR'22) quantization is *simulated*: round -> clamp -> dequantize, all in
float32. No INT8 kernels, so it runs unmodified on Apple Silicon (CPU and MPS) and at
arbitrary bit-width. This matches what the prior work (BIOSIG'23) did, keeping results
directly comparable.

The calibration set is this project's independent variable. `QuantAct` modules absorb
activation min/max for every batch seen while `running_stat=True`; `freeze_model` locks
those ranges. So whatever images flow through `calibrate()` *is* the calibration set.
"""
from __future__ import annotations

import copy

import torch

from .backbones.iresnet import freeze_model, iresnet50, iresnet100, quantize_model, unfreeze_model

_BACKBONES = {"iresnet50": iresnet50, "iresnet100": iresnet100}


def build_fp32(arch: str = "iresnet50", weights: str | None = None) -> torch.nn.Module:
    model = _BACKBONES[arch](False)
    if weights:
        sd = torch.load(weights, map_location="cpu")
        sd = sd.get("state_dict", sd)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
    return model.eval()


def make_quantized(
    fp32_model: torch.nn.Module,
    w_bits: int,
    a_bits: int,
) -> torch.nn.Module:
    """Deep-copy then swap Conv/Linear/PReLU for their fake-quant equivalents."""
    q = quantize_model(copy.deepcopy(fp32_model), weight_bit=w_bits, act_bit=a_bits)
    return q.eval()


@torch.no_grad()
def calibrate(
    qmodel: torch.nn.Module,
    calib_batches,
    device: torch.device | str = "cpu",
) -> torch.nn.Module:
    """Estimate activation ranges from `calib_batches`, then freeze them.

    `calib_batches` is any iterable of float NCHW tensors. Its demographic
    composition is the experimental manipulation.
    """
    qmodel = qmodel.to(device)
    qmodel = unfreeze_model(qmodel)  # running_stat=True: absorb min/max
    qmodel.eval()
    n = 0
    for batch in calib_batches:
        qmodel(batch.to(device))
        n += batch.shape[0]
    qmodel = freeze_model(qmodel)  # lock ranges
    qmodel.n_calib = n
    return qmodel


@torch.no_grad()
def embed(
    model: torch.nn.Module,
    batches,
    device: torch.device | str = "cpu",
    l2_normalize: bool = True,
) -> torch.Tensor:
    """Run the model over batches and return stacked (optionally L2-normed) embeddings."""
    model = model.to(device).eval()
    outs = []
    for batch in batches:
        e = model(batch.to(device)).float().cpu()
        outs.append(e)
    emb = torch.cat(outs, dim=0)
    if l2_normalize:
        emb = torch.nn.functional.normalize(emb, dim=1)
    return emb


def pick_device(prefer: str = "auto") -> torch.device:
    """MPS is ~15x faster than CPU here, and simulated quant runs fine on it.

    (Native torch INT8 would be CPU-only -- aten::quantize_per_tensor is unimplemented
    on MPS -- but we never use native INT8.)
    """
    if prefer != "auto":
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
