#!/usr/bin/env python
"""The direct mechanism test for H1.

For every calibration condition, estimate activation ranges from that condition's
images, then measure how often EACH demographic subgroup's activations fall outside
those ranges.

H1 predicts an interaction: calibrating on group A should clip group B more than it
clips group A. Equivalently, the diagonal of the condition x group matrix should be
lower than its off-diagonal entries.

This replaces end-to-end accuracy as the primary readout because clipping is (a) the
mechanism by which the calibration range actually damages a subgroup -- clipping alone,
with no quantization, drops cosine-vs-FP32 to 0.016 -- and (b) far more sensitive, since
it does not have to survive 54 layers of propagation before becoming visible.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fairquant.calibration import CalibrationSpec, build_indices, composition
from fairquant.clipping import clipping_disparity, measure_clipping
from fairquant.demographics import UNKNOWN
from fairquant.onnx_quant import OnnxFakeQuantModel

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DEFAULT_ONNX = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"


def to_nchw(imgs: np.ndarray) -> np.ndarray:
    x = imgs.astype(np.float32)
    x = (x - 127.5) / 127.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def batched(x: np.ndarray, bs: int):
    for i in range(0, x.shape[0], bs):
        yield x[i : i + bs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(DEFAULT_ONNX))
    ap.add_argument("--model-tag", default=None,
                    help="label for this model in the output (defaults to filename)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--conditions", nargs="+", default=[
        "balanced", "caucasian_only", "african_only", "asian_only",
        "skewed_5p9to1", "random",
    ])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--calib-size", type=int, default=512)
    ap.add_argument("--eval-per-group", type=int, default=256)
    ap.add_argument("--percentile", type=float, default=99.9)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--groups", nargs="+",
                    default=["Caucasian", "African", "Asian", "Indian"])
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    tag = args.model_tag or Path(args.onnx).stem
    out_path = Path(args.out) if args.out else OUT / f"clipping_{tag}.csv"
    t0 = time.time()
    print(f"model: {tag}  ({args.onnx})", flush=True)

    gal = np.load(PROC / "aligned.npz", allow_pickle=True)
    gal_imgs, gal_ids = gal["images"], gal["identities"]
    gdf = pd.read_csv(PROC / "identity_groups.csv")
    ident2group = dict(zip(gdf["identity"], gdf["rfw_group"]))
    gal_groups = np.array([ident2group.get(i, UNKNOWN) for i in gal_ids])
    print(f"gallery {len(gal_imgs)} imgs  {dict(pd.Series(gal_groups).value_counts())}",
          flush=True)

    # Held-out evaluation images per group, disjoint from any calibration set.
    rng = np.random.default_rng(12345)
    eval_idx: dict[str, np.ndarray] = {}
    for g in args.groups:
        pool = np.flatnonzero(gal_groups == g)
        if pool.size == 0:
            print(f"  WARNING: no images for group {g}; skipping")
            continue
        take = min(args.eval_per_group, pool.size)
        eval_idx[g] = rng.choice(pool, size=take, replace=False)
        print(f"  eval[{g}] = {take} images", flush=True)
    held_out = {int(i) for v in eval_idx.values() for i in v}

    rows = []
    for cond in args.conditions:
        for seed in args.seeds:
            try:
                spec = CalibrationSpec(cond, args.calib_size, seed)
                cidx = build_indices(spec, gal_groups, exclude=held_out)
                comp = composition(cidx, gal_groups)

                model = OnnxFakeQuantModel(
                    args.onnx, w_bits=None, a_bits=8,
                    act_percentile=args.percentile,
                )
                model.calibrate(batched(to_nchw(gal_imgs[cidx]), args.batch_size))

                results = []
                for g, idx in eval_idx.items():
                    r = measure_clipping(
                        model,
                        batched(to_nchw(gal_imgs[idx]), args.batch_size),
                        group=g, n_images=len(idx),
                    )
                    results.append(r)

                disp = clipping_disparity(results)
                row = {
                    "model": tag,
                    "condition": cond, "seed": seed,
                    "calib_size": len(cidx),
                    "calib_composition": json.dumps(comp),
                    "percentile": args.percentile,
                    "ratio_max_min": disp.get("ratio_max_min"),
                    "abs_gap": disp.get("abs_gap"),
                    "std_rate": disp.get("std"),
                    "max_group": disp.get("max_group"),
                    "min_group": disp.get("min_group"),
                    "elapsed_s": round(time.time() - t0, 1),
                }
                for r in results:
                    row[f"clip__{r.group}"] = r.overall_rate
                    row[f"above__{r.group}"] = r.above_rate
                    row[f"below__{r.group}"] = r.below_rate
                rows.append(row)

                pretty = "  ".join(
                    f"{r.group[:4]}={r.overall_rate*100:.3f}%" for r in results)
                print(f"  {cond:16s} s{seed}  {pretty}   "
                      f"ratio={disp.get('ratio_max_min', float('nan')):.2f}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"  {cond} s{seed} FAILED: {type(e).__name__}: {e}", flush=True)
                rows.append({"condition": cond, "seed": seed,
                             "error": f"{type(e).__name__}: {e}"})
            pd.DataFrame(rows).to_csv(out_path, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    # The H1 test: is the diagonal (calibrated on your own group) lower than the
    # off-diagonal (calibrated on someone else's)?
    ok = df[df.get("error").isna()] if "error" in df else df
    cols = [c for c in ok.columns if c.startswith("clip__")]
    if cols and not ok.empty:
        print("\n=== condition x group clipping rate (%), mean over seeds ===")
        mat = ok.groupby("condition")[cols].mean() * 100
        print(mat.round(4).to_string())

        own = {"caucasian_only": "clip__Caucasian",
               "african_only": "clip__African",
               "asian_only": "clip__Asian"}
        print("\n=== H1 test: own-group vs other-group clipping ===")
        for cond, own_col in own.items():
            if cond not in mat.index or own_col not in mat.columns:
                continue
            others = [c for c in cols if c != own_col]
            o = float(mat.loc[cond, own_col])
            m = float(mat.loc[cond, others].mean())
            verdict = "SUPPORTS H1" if o < m else "contradicts H1"
            print(f"  {cond:16s} own={o:.4f}%  others(mean)={m:.4f}%  -> {verdict}")

    print(f"\nwrote {out_path} ({len(df)} rows, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
