"""Verification and demographic-fairness metrics.

Metric choices follow the conventions of the face-recognition fairness literature
(see "Review of Demographic Fairness in Face Recognition", arXiv:2502.02309):

  threshold-dependent   STD of per-subgroup error, SER, FDR
  threshold-independent d-prime

Reporting both kinds side by side is what lets RQ2 separate a *threshold artifact*
(score distributions shifted, recoverable by re-thresholding) from genuine
discriminability loss (information destroyed by compression).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def cosine_scores(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity. Assumes L2-normalised inputs."""
    return np.sum(emb_a * emb_b, axis=1)


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Accuracy-maximising threshold, scanning candidate midpoints."""
    order = np.argsort(scores)
    s = scores[order]
    cand = np.concatenate([[s[0] - 1e-6], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-6]])
    best_t, best_a = cand[0], -1.0
    for t in cand:
        acc = float(np.mean((scores >= t).astype(int) == labels))
        if acc > best_a:
            best_a, best_t = acc, float(t)
    return best_t, best_a


def accuracy_at(scores: np.ndarray, labels: np.ndarray, thr: float) -> float:
    return float(np.mean((scores >= thr).astype(int) == labels))


def fmr_fnmr(scores: np.ndarray, labels: np.ndarray, thr: float) -> tuple[float, float]:
    """False match rate (impostors accepted), false non-match rate (genuines rejected)."""
    imp = scores[labels == 0]
    gen = scores[labels == 1]
    fmr = float(np.mean(imp >= thr)) if imp.size else float("nan")
    fnmr = float(np.mean(gen < thr)) if gen.size else float("nan")
    return fmr, fnmr


def d_prime(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold-INDEPENDENT separation of genuine vs impostor score distributions.

    d' = (mu_gen - mu_imp) / sqrt((var_gen + var_imp) / 2)

    Central to RQ2: if FDR/SER degrade after compression but d' holds steady, the
    added unfairness is a threshold artifact and is recoverable for free.
    """
    gen = scores[labels == 1]
    imp = scores[labels == 0]
    if gen.size < 2 or imp.size < 2:
        return float("nan")
    denom = np.sqrt((gen.var(ddof=1) + imp.var(ddof=1)) / 2.0)
    if denom == 0:
        return float("nan")
    return float((gen.mean() - imp.mean()) / denom)


def ser(per_group_error: dict[str, float]) -> float:
    """Skewed Error Ratio = worst-group error / best-group error. 1.0 is fair."""
    vals = [v for v in per_group_error.values() if np.isfinite(v)]
    if len(vals) < 2:
        return float("nan")
    lo = min(vals)
    if lo <= 0:
        lo = 1e-6
    return float(max(vals) / lo)


def fdr(
    per_group_fmr: dict[str, float],
    per_group_fnmr: dict[str, float],
    alpha: float = 0.5,
) -> float:
    """Fairness Discrepancy Rate (NIST-adopted). 1.0 is perfectly fair.

    FDR = 1 - (alpha * max|FMR_i - FMR_j| + (1-alpha) * max|FNMR_i - FNMR_j|)
    """

    def _spread(d: dict[str, float]) -> float:
        v = [x for x in d.values() if np.isfinite(x)]
        return float(max(v) - min(v)) if len(v) >= 2 else 0.0

    return float(1.0 - (alpha * _spread(per_group_fmr) + (1 - alpha) * _spread(per_group_fnmr)))


@dataclass
class GroupResult:
    group: str
    n_pairs: int
    accuracy: float
    fmr: float
    fnmr: float
    d_prime: float


@dataclass
class FairnessReport:
    global_threshold: float
    overall_accuracy: float
    overall_d_prime: float
    groups: list[GroupResult] = field(default_factory=list)
    std_accuracy: float = float("nan")
    ser_error: float = float("nan")
    fdr: float = float("nan")
    min_group_accuracy: float = float("nan")
    max_group_gap: float = float("nan")

    def to_row(self) -> dict:
        row = {
            "global_threshold": self.global_threshold,
            "overall_accuracy": self.overall_accuracy,
            "overall_d_prime": self.overall_d_prime,
            "std_accuracy": self.std_accuracy,
            "ser_error": self.ser_error,
            "fdr": self.fdr,
            "min_group_accuracy": self.min_group_accuracy,
            "max_group_gap": self.max_group_gap,
        }
        for g in self.groups:
            row[f"acc__{g.group}"] = g.accuracy
            row[f"fmr__{g.group}"] = g.fmr
            row[f"fnmr__{g.group}"] = g.fnmr
            row[f"dprime__{g.group}"] = g.d_prime
            row[f"n__{g.group}"] = g.n_pairs
        return row


def evaluate(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    threshold: float | None = None,
) -> FairnessReport:
    """Per-subgroup verification metrics under a SINGLE global threshold.

    A shared threshold is the standard deployment assumption and the condition under
    which demographic disparity actually manifests in practice.
    """
    if threshold is None:
        threshold, _ = best_threshold(scores, labels)

    rep = FairnessReport(
        global_threshold=float(threshold),
        overall_accuracy=accuracy_at(scores, labels, threshold),
        overall_d_prime=d_prime(scores, labels),
    )

    accs, fmrs, fnmrs, errs = {}, {}, {}, {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        s, l = scores[m], labels[m]
        a = accuracy_at(s, l, threshold)
        f, fn = fmr_fnmr(s, l, threshold)
        rep.groups.append(
            GroupResult(
                group=str(g),
                n_pairs=int(m.sum()),
                accuracy=a,
                fmr=f,
                fnmr=fn,
                d_prime=d_prime(s, l),
            )
        )
        accs[str(g)], fmrs[str(g)], fnmrs[str(g)], errs[str(g)] = a, f, fn, 1.0 - a

    if accs:
        vals = np.array(list(accs.values()), dtype=float)
        rep.std_accuracy = float(vals.std(ddof=0))
        rep.min_group_accuracy = float(vals.min())
        rep.max_group_gap = float(vals.max() - vals.min())
        rep.ser_error = ser(errs)
        rep.fdr = fdr(fmrs, fnmrs)
    return rep
