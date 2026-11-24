#!/usr/bin/env python
"""Step 1: align LFW faces and assign a demographic group to every identity.

Writes:
  data/processed/aligned.npz        112x112 aligned crops + identities
  data/processed/identity_groups.csv  identity -> RFW group (majority vote)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fairquant.data import Aligner, load_gallery
from fairquant.demographics import (
    RaceClassifier,
    majority_vote,
    summarize,
    to_rfw_groups,
)
from fairquant.quantize import pick_device

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "data_train-00000-of-00001.parquet"
OUT = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap images (for smoke tests)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"loading gallery from {RAW.name} ...")
    rows = load_gallery(RAW, limit=args.limit)
    idents = [r[0] for r in rows]
    raws = [r[1] for r in rows]
    print(f"  {len(raws)} images, {len(set(idents))} identities  ({time.time()-t0:.0f}s)", flush=True)

    print("aligning faces (SCRFD + ArcFace 5-point) ...", flush=True)
    aligner = Aligner()
    aligned = []
    for i, im in enumerate(raws):
        aligned.append(aligner(im))
        if (i + 1) % 500 == 0:
            print(f"  aligned {i+1}/{len(raws)}  fallbacks={aligner.n_fallback}  ({time.time()-t0:.0f}s)", flush=True)
    aligned_arr = np.stack(aligned)
    print(f"  aligned {aligned_arr.shape}, center-crop fallbacks={aligner.n_fallback}")

    device = pick_device(args.device)
    print(f"classifying race on {device} ...", flush=True)
    clf = RaceClassifier(device=device)
    preds, confs = [], []
    CH = 1000
    for i in range(0, len(aligned), CH):
        p_, c_ = clf.predict(aligned[i : i + CH], batch_size=args.batch_size)
        preds.extend(p_)
        confs.extend(c_)
        print(f"  classified {min(i+CH, len(aligned))}/{len(aligned)}  ({time.time()-t0:.0f}s)", flush=True)

    per_identity = majority_vote(idents, preds, confs)
    groups = to_rfw_groups(per_identity)

    np.savez_compressed(
        OUT / "aligned.npz",
        images=aligned_arr,
        identities=np.array(idents),
        race_pred=np.array(preds),
        race_conf=np.array(confs, dtype=np.float32),
    )

    with open(OUT / "identity_groups.csv", "w") as f:
        f.write("identity,fairface_class,rfw_group,n_images\n")
        counts = {}
        for i in idents:
            counts[i] = counts.get(i, 0) + 1
        for ident in sorted(groups):
            f.write(f"{ident},{per_identity[ident]},{groups[ident]},{counts[ident]}\n")

    stats = {
        "n_images": len(raws),
        "n_identities": len(groups),
        "align_fallbacks": aligner.n_fallback,
        "fairface_class_counts": summarize(per_identity),
        "rfw_group_counts": summarize(groups),
        "mean_confidence": float(np.mean(confs)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "labelling_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
