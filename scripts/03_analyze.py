#!/usr/bin/env python
"""Step 3: turn the results grid into the study's findings.

RQ1  Does calibration composition change per-subgroup degradation?
     -> compare fairness metrics across conditions at matched bit-width.
RQ2  Is post-compression unfairness a threshold artifact or real information loss?
     -> re-threshold per subgroup from the saved raw scores and measure what is
        recovered; cross-check against threshold-independent d'.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fairquant.metrics import accuracy_at, best_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def rq1(df: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std over seeds for each (condition, bits) cell."""
    metrics = [
        "overall_accuracy", "std_accuracy", "ser_error", "fdr",
        "min_group_accuracy", "max_group_gap", "overall_d_prime", "embedding_drift",
    ]
    have = [m for m in metrics if m in df.columns]
    g = df.groupby(["condition", "bits"])[have]
    summary = g.agg(["mean", "std"]).round(4)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return summary.reset_index()


def rq1_significance(df: pd.DataFrame) -> pd.DataFrame:
    """Is the condition effect larger than seed noise?

    With 3 seeds per cell a formal test is underpowered, so we report the effect
    alongside pooled within-condition variance and a permutation p-value, and let the
    reader judge. Reporting a p-value without the effect size would be misleading at
    this sample size.
    """
    rng = np.random.default_rng(0)
    out = []
    for bits in sorted(df["bits"].unique()):
        sub = df[df["bits"] == bits]
        if sub["condition"].nunique() < 2:
            continue
        for metric in ("std_accuracy", "max_group_gap", "overall_accuracy"):
            if metric not in sub.columns:
                continue
            vals = sub.groupby("condition")[metric].mean()
            observed = float(vals.max() - vals.min())
            pooled_sd = float(sub.groupby("condition")[metric].std().mean())

            # permutation: shuffle condition labels, recompute the spread
            arr = sub[[metric, "condition"]].dropna()
            y = arr[metric].to_numpy()
            labels = arr["condition"].to_numpy()
            null = []
            for _ in range(2000):
                perm = rng.permutation(labels)
                m = pd.Series(y).groupby(perm).mean()
                null.append(float(m.max() - m.min()))
            p = float(np.mean(np.array(null) >= observed))

            out.append({
                "bits": bits, "metric": metric,
                "effect_range": round(observed, 5),
                "seed_noise_sd": round(pooled_sd, 5) if pooled_sd == pooled_sd else None,
                "effect_over_noise": round(observed / pooled_sd, 2)
                if pooled_sd and pooled_sd == pooled_sd and pooled_sd > 0 else None,
                "perm_p": round(p, 4),
                "best_condition": vals.idxmin(),
                "worst_condition": vals.idxmax(),
            })
    return pd.DataFrame(out)


def rq2_threshold_recovery(scores_dir: Path) -> pd.DataFrame:
    """How much subgroup disparity is recoverable by per-group re-thresholding?

    A large recovery means the unfairness was a THRESHOLD ARTIFACT (score
    distributions shifted); a small one means genuine discriminability was lost.
    """
    rows = []
    for f in sorted(scores_dir.glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        s, y, g = d["scores"], d["labels"], d["groups"].astype(str)

        thr_global, _ = best_threshold(s, y)
        known = [x for x in sorted(set(g.tolist())) if x != "Unknown"]
        if len(known) < 2:
            continue

        acc_global, acc_oracle = {}, {}
        for grp in known:
            m = g == grp
            if m.sum() < 10 or len(set(y[m].tolist())) < 2:
                continue
            acc_global[grp] = accuracy_at(s[m], y[m], thr_global)
            _, acc_oracle[grp] = best_threshold(s[m], y[m])  # per-group oracle

        if len(acc_global) < 2:
            continue
        gap_global = max(acc_global.values()) - min(acc_global.values())
        gap_oracle = max(acc_oracle.values()) - min(acc_oracle.values())
        recovered = (gap_global - gap_oracle) / gap_global if gap_global > 0 else 0.0

        stem = f.stem
        rows.append({
            "run": stem,
            "gap_global_threshold": round(gap_global, 4),
            "gap_per_group_threshold": round(gap_oracle, 4),
            "fraction_recoverable": round(float(recovered), 4),
            **{f"acc_global__{k}": round(v, 4) for k, v in acc_global.items()},
            **{f"acc_oracle__{k}": round(v, 4) for k, v in acc_oracle.items()},
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(OUT / "results.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.results)
    if "error" in df.columns:
        failed = df["error"].notna().sum()
        if failed:
            print(f"WARNING: {failed} grid cells failed; excluded from analysis")
        df = df[df["error"].isna()] if "error" in df else df

    quant = df[df["condition"] != "fp32_baseline"]
    base = df[df["condition"] == "fp32_baseline"]

    print("=" * 78)
    print("FP32 BASELINE")
    print("=" * 78)
    if not base.empty:
        b = base.iloc[0]
        print(f"  accuracy={b['overall_accuracy']:.4f}  d'={b['overall_d_prime']:.3f}  "
              f"STD={b['std_accuracy']:.4f}  SER={b['ser_error']:.2f}  FDR={b['fdr']:.4f}")
        for c in sorted(c for c in base.columns if c.startswith("acc__")):
            grp = c.split("__", 1)[1]
            n = b.get(f"n__{grp}", float("nan"))
            print(f"    {grp:12s} acc={b[c]:.4f}  (n={n:.0f} pairs)")

    print()
    print("=" * 78)
    print("RQ1 -- effect of calibration-set composition (mean +/- std over seeds)")
    print("=" * 78)
    s = rq1(quant)
    if not s.empty:
        cols = ["condition", "bits", "overall_accuracy_mean", "std_accuracy_mean",
                "ser_error_mean", "fdr_mean", "max_group_gap_mean"]
        cols = [c for c in cols if c in s.columns]
        print(s[cols].to_string(index=False))
        s.to_csv(OUT / "rq1_summary.csv", index=False)

        print("\n  Does calibration composition move the metric more than seed noise?")
        sig = rq1_significance(quant)
        if not sig.empty:
            print(sig.to_string(index=False))
            sig.to_csv(OUT / "rq1_significance.csv", index=False)
            print("\n  Reading: effect_over_noise < 1 means the condition effect is")
            print("  smaller than run-to-run variation -- i.e. no detectable effect.")
            print("  With 3 seeds/cell these tests are underpowered; treat perm_p as")
            print("  indicative, and weight effect_over_noise more heavily.")

        print("\n  Per-group accuracy by condition (lower bit-widths first):")
        for bits in sorted(quant["bits"].unique()):
            sub = quant[quant["bits"] == bits]
            cols = sorted(c for c in sub.columns if c.startswith("acc__"))
            if not cols:
                continue
            print(f"\n    W{bits}:")
            print(sub.groupby("condition")[cols].mean().round(4).to_string())

        dcols = sorted(c for c in quant.columns if c.startswith("drift__"))
        if dcols:
            print("\n  RQ3 -- per-group embedding drift (is damage demographically uneven?)")
            for bits in sorted(quant["bits"].unique()):
                sub = quant[quant["bits"] == bits]
                m = sub.groupby("condition")[dcols].mean()
                spread = float(m.to_numpy().max() - m.to_numpy().min())
                print(f"\n    W{bits}  (max-min across groups/conditions = {spread:.4f}):")
                print(m.round(4).to_string())

    print()
    print("=" * 78)
    print("RQ2 -- threshold artifact vs genuine discriminability loss")
    print("=" * 78)
    rec = rq2_threshold_recovery(OUT / "scores")
    if not rec.empty:
        rec = rec.sort_values("run")
        print(rec[["run", "gap_global_threshold", "gap_per_group_threshold",
                   "fraction_recoverable"]].to_string(index=False))
        rec.to_csv(OUT / "rq2_threshold_recovery.csv", index=False)
        print(f"\n  mean recoverable fraction = {rec['fraction_recoverable'].mean():.3f}")
        print("  (high => disparity is a re-thresholding artifact, cheap to fix;")
        print("   low  => compression destroyed real discriminative information)")
    else:
        print("  no score files with >=2 known groups; skipped")

    print(f"\nwrote {OUT/'rq1_summary.csv'} and {OUT/'rq2_threshold_recovery.csv'}")


if __name__ == "__main__":
    main()
