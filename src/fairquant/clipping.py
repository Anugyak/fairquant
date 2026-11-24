"""Per-subgroup activation clipping analysis.

This is the project's most direct test of H1, and it arose from a decisive empirical
finding: clipping ArcFace activations to a calibration-derived range destroys the model
(cosine 0.016 vs FP32 from clipping alone, with no quantization at all). Only ~0.2% of
activations lie outside the p99.9 range, yet removing them collapses verification --
ArcFace's identity signal lives in rare large activations.

That makes the calibration range a *clipping threshold*, and gives a clean mechanism:

    calibrate on group A -> the range fits A's activations
    -> group B's activations fall outside it more often
    -> B is clipped more -> B's identity signal is damaged more

Clipping rate is a far more sensitive dependent variable than end-to-end accuracy. It
needs one forward pass per subgroup, no quantization, and it isolates exactly the
pathway the calibration set controls.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClippingResult:
    group: str
    n_images: int
    overall_rate: float                 # fraction of activations outside the range
    per_layer: dict[str, float]         # tensor name -> clipping rate
    above_rate: float                   # clipped at the top of the range
    below_rate: float                   # clipped at the bottom


def measure_clipping(
    model,
    batches,
    group: str,
    n_images: int,
) -> ClippingResult:
    """Fraction of this group's activations falling outside `model.ranges`.

    `model` must already be calibrated: its ranges define the clipping thresholds.
    The batches supplied here are the *evaluation* group, which may differ
    demographically from whatever was used to calibrate.
    """
    if model.ranges is None or not model.ranges.mins:
        raise ValueError("model must be calibrated before measuring clipping")

    probe = model._with_internal_outputs()
    names = model._probe_names

    total = np.zeros(len(names), dtype=np.int64)
    above = np.zeros(len(names), dtype=np.int64)
    below = np.zeros(len(names), dtype=np.int64)

    for batch in batches:
        x = np.asarray(batch, dtype=np.float32)
        outs = probe.run(None, {model._iname: x})
        for i, (name, arr) in enumerate(zip(names, outs)):
            lo = model.ranges.mins.get(name)
            hi = model.ranges.maxs.get(name)
            if lo is None or hi is None:
                continue
            flat = arr.reshape(-1)
            # Subsample large tensors: a rate estimate does not need every element.
            if flat.size > 200_000:
                flat = flat[:: flat.size // 200_000 + 1]
            total[i] += flat.size
            above[i] += int(np.count_nonzero(flat > hi))
            below[i] += int(np.count_nonzero(flat < lo))

    per_layer = {
        name: float((above[i] + below[i]) / total[i]) if total[i] else 0.0
        for i, name in enumerate(names)
    }
    tot = int(total.sum())
    return ClippingResult(
        group=group,
        n_images=n_images,
        overall_rate=float((above.sum() + below.sum()) / tot) if tot else 0.0,
        per_layer=per_layer,
        above_rate=float(above.sum() / tot) if tot else 0.0,
        below_rate=float(below.sum() / tot) if tot else 0.0,
    )


def clipping_disparity(results: list[ClippingResult]) -> dict:
    """Summarise how unevenly clipping falls across subgroups.

    `ratio_max_min` is the headline: 1.0 means every group is clipped equally; >1 means
    some group's activations are being discarded more often than another's under the
    same calibration range.
    """
    rates = {r.group: r.overall_rate for r in results}
    vals = [v for v in rates.values() if np.isfinite(v)]
    if len(vals) < 2:
        return {"per_group_rate": rates}
    lo = min(vals) if min(vals) > 0 else 1e-9
    return {
        "per_group_rate": rates,
        "max_group": max(rates, key=rates.get),
        "min_group": min(rates, key=rates.get),
        "ratio_max_min": float(max(vals) / lo),
        "abs_gap": float(max(vals) - min(vals)),
        "std": float(np.std(vals)),
    }
