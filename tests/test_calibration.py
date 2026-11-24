"""Calibration-set construction tests.

Size must stay constant across conditions -- otherwise calibration SIZE becomes a
confound and RQ1's causal claim collapses.
"""
import numpy as np
import pytest

from fairquant.calibration import CalibrationSpec, build_indices, composition

GROUPS = np.array(
    ["Caucasian"] * 200 + ["African"] * 120 + ["Asian"] * 90 + ["Indian"] * 60
)


def _spec(name, size=64, seed=0):
    return CalibrationSpec(name=name, size=size, seed=seed)


@pytest.mark.parametrize(
    "cond",
    ["balanced", "random", "caucasian_only", "african_only", "skewed_5p9to1"],
)
def test_size_is_constant_across_conditions(cond):
    idx = build_indices(_spec(cond), GROUPS)
    assert len(idx) == 64, f"{cond} changed the calibration size"


def test_balanced_is_approximately_uniform():
    idx = build_indices(_spec("balanced", size=120), GROUPS)
    comp = composition(idx, GROUPS)
    assert set(comp) == {"Caucasian", "African", "Asian", "Indian"}
    assert max(comp.values()) - min(comp.values()) <= 1


def test_single_group_condition_is_pure():
    idx = build_indices(_spec("african_only"), GROUPS)
    comp = composition(idx, GROUPS)
    assert set(comp) == {"African"}


def test_skewed_reproduces_prior_work_ratio():
    """BIOSIG'23 synthetic set was 365,889 Caucasian : 61,966 African (~5.9:1)."""
    idx = build_indices(_spec("skewed_5p9to1", size=1000), GROUPS)
    comp = composition(idx, GROUPS)
    ratio = comp["Caucasian"] / comp["African"]
    assert ratio == pytest.approx(365889 / 61966, rel=0.05)


def test_seed_is_deterministic():
    a = build_indices(_spec("balanced", seed=3), GROUPS)
    b = build_indices(_spec("balanced", seed=3), GROUPS)
    assert np.array_equal(a, b)


def test_different_seeds_give_different_samples():
    a = build_indices(_spec("balanced", seed=1), GROUPS)
    b = build_indices(_spec("balanced", seed=2), GROUPS)
    assert not np.array_equal(a, b)


def test_exclude_prevents_calibration_eval_leakage():
    banned = set(range(0, 200))  # all Caucasian indices
    idx = build_indices(_spec("random", size=50), GROUPS, exclude=banned)
    assert not (set(idx.tolist()) & banned)


def test_oversampling_when_group_too_small():
    """Requesting more than a group holds must still return the exact size."""
    small = np.array(["African"] * 5 + ["Caucasian"] * 100)
    idx = build_indices(_spec("african_only", size=40), small)
    assert len(idx) == 40
    assert set(composition(idx, small)) == {"African"}


def test_unknown_condition_raises():
    with pytest.raises(KeyError):
        build_indices(_spec("not_a_condition"), GROUPS)


def test_requesting_absent_group_raises():
    only_white = np.array(["Caucasian"] * 50)
    with pytest.raises(ValueError):
        build_indices(_spec("african_only"), only_white)
