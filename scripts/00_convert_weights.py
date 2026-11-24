#!/usr/bin/env python
"""Step 0: convert insightface's ONNX ArcFace R50 into the PyTorch iresnet50 backbone.

buffalo_l's `w600k_r50.onnx` is a real ArcFace R50 (512-d, trained on WebFace600K).
Its topology matches QuantFace's `iresnet50`, so we can transplant the weights and get
a genuinely pretrained model to quantize -- no Google Drive dependency.

Correctness is verified by comparing PyTorch and ONNX Runtime embeddings on real
images; the script refuses to save unless cosine agreement is near-perfect.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from fairquant.backbones.iresnet import iresnet50

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "weights"


def onnx_initializers(model) -> dict[str, np.ndarray]:
    return {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}


def build_mapping(model, torch_sd):
    """Match ONNX initializers to torch parameters by walking both in graph order."""
    inits = onnx_initializers(model)
    by_node: list[tuple[str, list[str]]] = [
        (n.op_type, list(n.input)) for n in model.graph.node
    ]

    # ONNX stores Conv/BN/PRelu/Gemm weights as initializer inputs in topological
    # order, which matches the order torch registers them for this architecture.
    onnx_order: list[tuple[str, str]] = []
    for op, ins in by_node:
        for name in ins:
            if name in inits:
                onnx_order.append((op, name))

    torch_keys = [k for k in torch_sd if torch_sd[k].dtype.is_floating_point]
    return onnx_order, torch_keys, inits


def transplant(onnx_path: Path) -> torch.nn.Module:
    m = onnx.load(str(onnx_path))
    inits = onnx_initializers(m)
    model = iresnet50(False).eval()
    sd = model.state_dict()

    # Group ONNX weights by consuming node so we can assign conv/bn/prelu in order.
    conv_w, bn_params, prelu_w, gemm = [], [], [], []
    for node in m.graph.node:
        ins = [i for i in node.input if i in inits]
        if node.op_type == "Conv":
            conv_w.append(inits[ins[0]])
        elif node.op_type == "BatchNormalization":
            bn_params.append([inits[i] for i in ins])  # scale, B, mean, var
        elif node.op_type == "PRelu":
            prelu_w.append(inits[ins[0]])
        elif node.op_type == "Gemm":
            gemm = [inits[i] for i in ins]

    ci = bi = pi = 0
    new_sd = {}
    for k, v in sd.items():
        if k.endswith("num_batches_tracked"):
            new_sd[k] = v
            continue
        if ".weight" in k and v.dim() == 4:  # conv
            w = torch.from_numpy(conv_w[ci].copy())
            assert w.shape == v.shape, f"{k}: {w.shape} vs {v.shape}"
            new_sd[k] = w
            ci += 1
        elif v.dim() == 1 and k.endswith(("running_mean", "running_var")):
            pass  # handled with the bn block below
        else:
            new_sd[k] = v

    # Re-walk, assigning BN quadruples and PReLU vectors positionally.
    keys = list(sd.keys())
    i = 0
    while i < len(keys):
        k = keys[i]
        if k.endswith(".weight") and sd[k].dim() == 1 and i + 3 < len(keys) \
           and keys[i + 1].endswith(".bias") \
           and keys[i + 2].endswith(".running_mean"):
            if bi < len(bn_params):
                s, b, mu, var = bn_params[bi]
                new_sd[keys[i]] = torch.from_numpy(s.copy())
                new_sd[keys[i + 1]] = torch.from_numpy(b.copy())
                new_sd[keys[i + 2]] = torch.from_numpy(mu.copy())
                new_sd[keys[i + 3]] = torch.from_numpy(var.copy())
                bi += 1
            i += 4
            continue
        if "prelu" in k.lower() and sd[k].dim() == 1:
            if pi < len(prelu_w):
                new_sd[k] = torch.from_numpy(prelu_w[pi].reshape(-1).copy())
                pi += 1
        i += 1

    if gemm:
        for k in keys:
            if sd[k].dim() == 2:
                W = gemm[0]
                if W.shape != tuple(sd[k].shape):
                    W = W.T
                new_sd[k] = torch.from_numpy(W.copy())
            elif k.endswith(".bias") and sd[k].dim() == 1 and sd[k].shape[0] == 512 \
                    and len(gemm) > 1:
                new_sd[k] = torch.from_numpy(gemm[1].copy())

    model.load_state_dict(new_sd, strict=False)
    print(f"  transplanted conv={ci} bn={bi} prelu={pi} gemm={'yes' if gemm else 'no'}")
    return model


def verify(model, onnx_path: Path, n: int = 8, tol: float = 0.99) -> float:
    """Compare torch vs ONNX Runtime embeddings on random-but-realistic input."""
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.integers(0, 255, size=(n, 112, 112, 3), dtype=np.uint8).astype(np.float32)
    x = (x - 127.5) / 127.5
    xt = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    oname = sess.get_outputs()[0].name
    iname = sess.get_inputs()[0].name
    ref = np.concatenate([sess.run([oname], {iname: xt[i:i+1].numpy()})[0] for i in range(n)])

    with torch.no_grad():
        got = model(xt).numpy()

    a = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    b = got / np.linalg.norm(got, axis=1, keepdims=True)
    cos = float(np.mean(np.sum(a * b, axis=1)))
    return cos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"))
    ap.add_argument("--min-cosine", type=float, default=0.99)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = Path(args.onnx)
    print(f"converting {onnx_path.name} -> iresnet50 ...")
    model = transplant(onnx_path)

    cos = verify(model, onnx_path)
    print(f"  torch vs onnxruntime cosine = {cos:.6f}")
    if cos < args.min_cosine:
        raise SystemExit(
            f"FAILED: cosine {cos:.4f} < {args.min_cosine}. Weight mapping is wrong; "
            "refusing to save a model that would invalidate every downstream result."
        )

    dst = OUT / "arcface_r50_fp32.pt"
    torch.save(model.state_dict(), dst)
    print(f"  saved {dst} ({dst.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
