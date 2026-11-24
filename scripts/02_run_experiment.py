#!/usr/bin/env python
"""Step 2: the core RQ1 experiment.

Grid: calibration condition x bit-width x seed.
Each cell quantizes a pretrained ArcFace, calibrates activation ranges on a
demographically-controlled image set, embeds the evaluation images, and reports
per-subgroup verification metrics under a single global threshold.

Uses the balanced within-group protocol from 01b_build_pairs.py by default. The
canonical 2,200-pair LFW list is available via --protocol canonical and is retained as a
pipeline-validation artifact (it reproduces published ArcFace accuracy) rather than as
the fairness measurement -- it yields only 5 African and 1 Indian impostor pairs, far too
few to estimate a subgroup FMR.

Writes outputs/results.csv and outputs/scores/*.npz (raw scores, so the RQ2 threshold
analysis can be redone without re-running any model).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fairquant.calibration import CalibrationSpec, build_indices, composition
from fairquant.demographics import UNKNOWN
from fairquant.metrics import best_threshold, cosine_scores, evaluate
from fairquant.onnx_quant import OnnxFakeQuantModel

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DEFAULT_ONNX = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"


def to_nchw(imgs: np.ndarray) -> np.ndarray:
    """uint8 NHWC -> float32 NCHW in [-1, 1] (ArcFace convention)."""
    x = imgs.astype(np.float32)
    x = (x - 127.5) / 127.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def batched(x: np.ndarray, bs: int):
    for i in range(0, x.shape[0], bs):
        yield x[i : i + bs]


def load_protocol(which: str, gal_imgs, gal_ids, ident2group):
    """Return (idx_a, idx_b, labels, groups) into the aligned gallery."""
    if which == "balanced":
        df = pd.read_csv(PROC / "balanced_pairs.csv")
        return (
            df["idx_a"].to_numpy(),
            df["idx_b"].to_numpy(),
            df["same"].to_numpy(),
            df["group"].to_numpy().astype(str),
        )

    # canonical: the standard 2,200 LFW pairs, aligned on the fly
    from fairquant.data import Aligner, load_pairs
    from fairquant.demographics import pair_group

    pairs = load_pairs(ROOT / "data/raw/pairs_test-00000-of-00001.parquet")
    aligner = Aligner()
    a = np.stack([aligner(p.img_a) for p in pairs])
    b = np.stack([aligner(p.img_b) for p in pairs])
    labels = np.array([p.same for p in pairs])
    groups = np.array([
        pair_group(ident2group.get(p.id_a, UNKNOWN), ident2group.get(p.id_b, UNKNOWN))
        for p in pairs
    ])
    return a, b, labels, groups  # images, not indices


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(DEFAULT_ONNX))
    ap.add_argument("--protocol", choices=["balanced", "canonical"], default="balanced")
    ap.add_argument("--conditions", nargs="+", default=[
        "balanced", "caucasian_only", "african_only", "skewed_5p9to1", "random",
    ])
    ap.add_argument("--bits", nargs="+", type=int, default=[8, 6, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--calib-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    (OUT / "scores").mkdir(exist_ok=True)
    results_path = Path(args.out) if args.out else OUT / "results.csv"
    t0 = time.time()

    # ---- gallery -----------------------------------------------------------
    gal = np.load(PROC / "aligned.npz", allow_pickle=True)
    gal_imgs, gal_ids = gal["images"], gal["identities"]
    gdf = pd.read_csv(PROC / "identity_groups.csv")
    ident2group = dict(zip(gdf["identity"], gdf["rfw_group"]))
    gal_groups = np.array([ident2group.get(i, UNKNOWN) for i in gal_ids])
    print(f"gallery: {len(gal_imgs)} imgs  groups={dict(pd.Series(gal_groups).value_counts())}",
          flush=True)

    ia, ib, labels, groups = load_protocol(args.protocol, gal_imgs, gal_ids, ident2group)
    print(f"protocol={args.protocol}  pairs={len(labels)}  "
          f"groups={dict(pd.Series(groups).value_counts())}", flush=True)

    # Only the images actually used in pairs need embedding -- dedupe them so each
    # unique image is passed through the model once per grid cell, not twice.
    if args.protocol == "balanced":
        used = np.unique(np.concatenate([ia, ib]))
        remap = {int(v): k for k, v in enumerate(used)}
        pa = np.array([remap[int(v)] for v in ia])
        pb = np.array([remap[int(v)] for v in ib])
        eval_x = to_nchw(gal_imgs[used])
        eval_identities = gal_ids[used]
    else:
        eval_x = to_nchw(np.concatenate([ia, ib]))
        n = len(labels)
        pa, pb = np.arange(n), np.arange(n, 2 * n)
        eval_identities = np.array([])
    print(f"  unique eval images: {len(eval_x)}", flush=True)

    # Identities under evaluation are barred from calibration (no leakage).
    eval_ids = set(eval_identities.tolist())
    excluded = {i for i, ident in enumerate(gal_ids) if ident in eval_ids}
    print(f"  calibration excludes {len(excluded)} gallery images (leakage guard)",
          flush=True)

    def score_with(model) -> tuple[np.ndarray, np.ndarray]:
        emb = model.embed(batched(eval_x, args.batch_size))
        return cosine_scores(emb[pa], emb[pb]), emb

    # ---- FP32 baseline -----------------------------------------------------
    print("\n=== FP32 baseline ===", flush=True)
    fp32 = OnnxFakeQuantModel(args.onnx)
    s_fp32, emb_fp32 = score_with(fp32)
    thr_fp32, acc_fp32 = best_threshold(s_fp32, labels)
    base = evaluate(s_fp32, labels, groups, threshold=thr_fp32)
    print(f"  acc={acc_fp32:.4f} thr={thr_fp32:.4f} d'={base.overall_d_prime:.3f} "
          f"STD={base.std_accuracy:.4f} SER={base.ser_error:.2f} FDR={base.fdr:.4f}",
          flush=True)
    for g in base.groups:
        print(f"    {g.group:12s} n={g.n_pairs:5d} acc={g.accuracy:.4f} "
              f"FMR={g.fmr:.4f} FNMR={g.fnmr:.4f} d'={g.d_prime:.3f}", flush=True)

    rows = [{"condition": "fp32_baseline", "bits": 32, "seed": -1, "calib_size": 0,
             **base.to_row(), "elapsed_s": round(time.time() - t0, 1)}]
    np.savez_compressed(OUT / "scores" / f"{args.protocol}__fp32_baseline.npz",
                        scores=s_fp32, labels=labels, groups=groups)

    # ---- grid --------------------------------------------------------------
    total = len(args.conditions) * len(args.bits) * len(args.seeds)
    n = 0
    for cond in args.conditions:
        for bits in args.bits:
            for seed in args.seeds:
                n += 1
                tag = f"{args.protocol}__{cond}_w{bits}a{bits}_s{seed}"
                try:
                    spec = CalibrationSpec(cond, args.calib_size, seed)
                    idx = build_indices(spec, gal_groups, exclude=excluded)
                    comp = composition(idx, gal_groups)
                    calib = to_nchw(gal_imgs[idx])

                    q = OnnxFakeQuantModel(args.onnx, w_bits=bits, a_bits=bits)
                    q.calibrate(batched(calib, args.batch_size))
                    s, emb = score_with(q)

                    thr, _ = best_threshold(s, labels)
                    rep = evaluate(s, labels, groups, threshold=thr)
                    drift = float(np.mean(np.linalg.norm(emb - emb_fp32, axis=1)))

                    # Per-group embedding drift: far better powered than pair metrics
                    # (it is per-image, so even small groups have usable n).
                    drift_by_group = {}
                    if args.protocol == "balanced":
                        gal_g_used = gal_groups[np.unique(np.concatenate([ia, ib]))]
                        per_img = np.linalg.norm(emb - emb_fp32, axis=1)
                        for g in sorted(set(gal_g_used.tolist())):
                            m = gal_g_used == g
                            if m.sum():
                                drift_by_group[f"drift__{g}"] = float(per_img[m].mean())

                    rows.append({
                        "condition": cond, "bits": bits, "seed": seed,
                        "calib_size": len(idx),
                        "calib_composition": json.dumps(comp),
                        "embedding_drift": drift, **drift_by_group,
                        **rep.to_row(),
                        "elapsed_s": round(time.time() - t0, 1),
                    })
                    np.savez_compressed(OUT / "scores" / f"{tag}.npz",
                                        scores=s, labels=labels, groups=groups)
                    print(f"[{n}/{total}] {cond:16s} W{bits} s{seed}  "
                          f"acc={rep.overall_accuracy:.4f} STD={rep.std_accuracy:.4f} "
                          f"SER={rep.ser_error:7.2f} FDR={rep.fdr:.4f} "
                          f"drift={drift:.3f}  ({time.time()-t0:.0f}s)", flush=True)
                except Exception as e:
                    print(f"[{n}/{total}] {tag} FAILED: {type(e).__name__}: {e}",
                          flush=True)
                    rows.append({"condition": cond, "bits": bits, "seed": seed,
                                 "error": f"{type(e).__name__}: {e}"})
                pd.DataFrame(rows).to_csv(results_path, index=False)

    pd.DataFrame(rows).to_csv(results_path, index=False)
    print(f"\nwrote {results_path} ({len(rows)} rows, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
