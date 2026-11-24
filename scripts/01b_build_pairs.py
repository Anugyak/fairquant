#!/usr/bin/env python
"""Step 1b: build a demographically-balanced within-group verification protocol.

Why this exists: the canonical 2,200-pair LFW protocol yields only 5 impostor pairs for
African and 1 for Indian after demographic labelling. FMR measured on 5 pairs has a
granularity of 0.2 -- far too coarse to detect a calibration effect, and it makes SER
explode on near-zero denominators.

LFW holds plenty of data; the canonical pair list is just small and skewed. We therefore
build our own protocol from the same images, sampling an equal number of pairs per group
with a fixed genuine/impostor ratio. This is standard practice -- RFW and BFW were
themselves constructed by re-pairing existing corpora -- and must be reported as a custom
protocol, never as the canonical LFW benchmark.

Impostor pairs are drawn WITHIN a group (two different African identities, etc.), which
is the correct construction for per-group FMR: a cross-group impostor pair is an easier
problem and would flatter minority groups.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def build(groups_of_interest, per_group, genuine_frac, seed, ids, grp):
    rng = np.random.default_rng(seed)
    by_group_ident = defaultdict(lambda: defaultdict(list))
    for i, (ident, g) in enumerate(zip(ids, grp)):
        by_group_ident[g][ident].append(i)

    rows = []
    stats = {}
    for g in groups_of_interest:
        idents = by_group_ident.get(g, {})
        multi = {k: v for k, v in idents.items() if len(v) >= 2}
        n_gen = int(per_group * genuine_frac)
        n_imp = per_group - n_gen

        # --- genuine: two distinct images of the same identity ---
        gen_pool = []
        for ident, idxs in multi.items():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    gen_pool.append((idxs[a], idxs[b], ident, ident))
        if not gen_pool:
            stats[g] = {"skipped": "no identity with >=2 images"}
            continue
        take = min(n_gen, len(gen_pool))
        sel = rng.choice(len(gen_pool), size=take, replace=False)
        for k in sel:
            a, b, ia, ib = gen_pool[k]
            rows.append((a, b, 1, g, ia, ib))

        # --- impostor: two different identities, same group ---
        ident_list = list(idents.keys())
        seen = set()
        tries = 0
        made = 0
        while made < n_imp and tries < n_imp * 50 and len(ident_list) >= 2:
            tries += 1
            i1, i2 = rng.choice(len(ident_list), size=2, replace=False)
            ia, ib = ident_list[i1], ident_list[i2]
            a = int(rng.choice(idents[ia]))
            b = int(rng.choice(idents[ib]))
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            rows.append((a, b, 0, g, ia, ib))
            made += 1

        stats[g] = {
            "identities": len(idents),
            "identities_multi_image": len(multi),
            "genuine_pairs": take,
            "genuine_available": len(gen_pool),
            "impostor_pairs": made,
            "impostor_requested": n_imp,
        }
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=2000,
                    help="target pairs per demographic group")
    ap.add_argument("--genuine-frac", type=float, default=0.5)
    ap.add_argument("--groups", nargs="+",
                    default=["Caucasian", "African", "Asian", "Indian"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(PROC / "aligned.npz", allow_pickle=True)
    ids = d["identities"]
    gdf = pd.read_csv(PROC / "identity_groups.csv")
    i2g = dict(zip(gdf["identity"], gdf["rfw_group"]))
    grp = np.array([i2g.get(i, "Unknown") for i in ids])

    rows, stats = build(args.groups, args.per_group, args.genuine_frac,
                        args.seed, ids, grp)
    df = pd.DataFrame(rows, columns=["idx_a", "idx_b", "same", "group",
                                     "ident_a", "ident_b"])
    df.to_csv(PROC / "balanced_pairs.csv", index=False)

    summary = {
        "total_pairs": len(df),
        "per_group_counts": {k: int(v) for k, v in
                             Counter(df["group"]).items()},
        "genuine_impostor": {k: int(v) for k, v in
                             Counter(df["same"]).items()},
        "per_group_detail": stats,
        "config": vars(args),
    }
    (PROC / "balanced_pairs_stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {PROC/'balanced_pairs.csv'} ({len(df)} pairs)")


if __name__ == "__main__":
    main()
