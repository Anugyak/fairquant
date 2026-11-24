"""Construction of demographically-controlled calibration sets.

This is the independent variable for RQ1. Every condition holds the calibration set
SIZE constant and varies only its demographic composition, so any downstream effect is
attributable to composition rather than sample count.

`skewed_5p9to1` reproduces the 365,889:61,966 Caucasian:African ratio of the synthetic
calibration data used in Neto et al. (BIOSIG 2023) -- the untested confound that
motivates this study.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Condition name -> group weights. None means "uniform over whatever groups exist".
CONDITIONS: dict[str, dict[str, float] | None] = {
    "balanced": None,
    "random": None,  # uncontrolled baseline: ignores group labels entirely
    "caucasian_only": {"Caucasian": 1.0},
    "african_only": {"African": 1.0},
    "asian_only": {"Asian": 1.0},
    "indian_only": {"Indian": 1.0},
    "skewed_5p9to1": {"Caucasian": 365889 / 427855, "African": 61966 / 427855},
}


@dataclass
class CalibrationSpec:
    name: str
    size: int
    seed: int


def build_indices(
    spec: CalibrationSpec,
    groups: np.ndarray,
    exclude: set[int] | None = None,
) -> np.ndarray:
    """Pick calibration-image indices for one condition.

    Args:
        spec:    condition name, target size, RNG seed.
        groups:  per-image demographic label, aligned to the gallery.
        exclude: gallery indices to keep out (e.g. identities used in eval pairs),
                 preventing calibration/evaluation leakage.

    Sampling is WITH replacement only when a requested group is too small to fill its
    quota; this keeps the set size exactly `spec.size` across all conditions so size is
    never a confound.
    """
    rng = np.random.default_rng(spec.seed)
    n = len(groups)
    mask = np.ones(n, dtype=bool)
    if exclude:
        mask[list(exclude)] = False

    if spec.name not in CONDITIONS:
        raise KeyError(f"unknown calibration condition {spec.name!r}")
    weights = CONDITIONS[spec.name]

    pool = np.flatnonzero(mask)
    if pool.size == 0:
        raise ValueError("no eligible calibration images after exclusions")

    if spec.name == "random":
        idx = rng.choice(pool, size=spec.size, replace=pool.size < spec.size)
        return np.sort(idx)

    present = sorted({str(g) for g in groups[pool]})
    if weights is None:  # balanced: equal quota per present group
        weights = {g: 1.0 / len(present) for g in present}

    total_w = sum(weights.get(g, 0.0) for g in present)
    if total_w <= 0:
        raise ValueError(
            f"condition {spec.name!r} requests groups {sorted(weights)} "
            f"but gallery only has {present}"
        )

    chosen: list[np.ndarray] = []
    for g in present:
        w = weights.get(g, 0.0)
        if w <= 0:
            continue
        quota = int(round(spec.size * w / total_w))
        if quota == 0:
            continue
        gpool = pool[groups[pool] == g]
        if gpool.size == 0:
            continue
        replace = gpool.size < quota
        chosen.append(rng.choice(gpool, size=quota, replace=replace))

    idx = np.concatenate(chosen) if chosen else np.array([], dtype=int)

    # Rounding can leave us a few short/over; correct against the eligible pool.
    if idx.size < spec.size:
        extra_pool = pool
        if weights:
            want = {g for g, w in weights.items() if w > 0}
            sub = pool[np.isin(groups[pool].astype(str), list(want))]
            if sub.size:
                extra_pool = sub
        extra = rng.choice(extra_pool, size=spec.size - idx.size, replace=True)
        idx = np.concatenate([idx, extra])
    elif idx.size > spec.size:
        idx = rng.choice(idx, size=spec.size, replace=False)

    return np.sort(idx)


def composition(indices: np.ndarray, groups: np.ndarray) -> dict[str, int]:
    """Realised group counts, for logging alongside every result row."""
    vals, counts = np.unique(groups[indices].astype(str), return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, counts)}
