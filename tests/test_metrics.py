"""Metric correctness tests, using analytically-known cases."""
import numpy as np
import pytest

from fairquant.metrics import (
    accuracy_at,
    best_threshold,
    cosine_scores,
    d_prime,
    evaluate,
    fdr,
    fmr_fnmr,
    ser,
)


def test_cosine_scores_identical_vectors():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(cosine_scores(a, a), [1.0, 1.0])


def test_cosine_scores_orthogonal():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    assert np.allclose(cosine_scores(a, b), [0.0])


def test_perfect_separation_gives_perfect_accuracy():
    scores = np.array([0.9, 0.95, 0.1, 0.05])
    labels = np.array([1, 1, 0, 0])
    thr, acc = best_threshold(scores, labels)
    assert acc == 1.0
    assert 0.1 < thr <= 0.9


def test_fmr_fnmr_known_case():
    # threshold 0.5: impostor at 0.6 accepted (FMR .5), genuine at 0.4 rejected (FNMR .5)
    scores = np.array([0.4, 0.9, 0.6, 0.2])
    labels = np.array([1, 1, 0, 0])
    fmr, fnmr = fmr_fnmr(scores, labels, 0.5)
    assert fmr == pytest.approx(0.5)
    assert fnmr == pytest.approx(0.5)


def test_accuracy_at_threshold():
    scores = np.array([0.4, 0.9, 0.6, 0.2])
    labels = np.array([1, 1, 0, 0])
    assert accuracy_at(scores, labels, 0.5) == pytest.approx(0.5)


def test_d_prime_is_threshold_independent():
    """A monotone shift of ALL scores must not change d'."""
    rng = np.random.default_rng(0)
    gen = rng.normal(0.8, 0.1, 500)
    imp = rng.normal(0.2, 0.1, 500)
    scores = np.concatenate([gen, imp])
    labels = np.concatenate([np.ones(500), np.zeros(500)])
    d1 = d_prime(scores, labels)
    d2 = d_prime(scores + 0.37, labels)  # pure translation
    assert d1 == pytest.approx(d2, abs=1e-9)
    assert d1 > 3.0  # well separated


def test_d_prime_zero_when_indistinguishable():
    rng = np.random.default_rng(1)
    scores = rng.normal(0.5, 0.1, 1000)
    labels = np.array([1, 0] * 500)
    assert abs(d_prime(scores, labels)) < 0.3


def test_ser_is_one_when_equal():
    assert ser({"a": 0.1, "b": 0.1}) == pytest.approx(1.0)


def test_ser_reports_worst_over_best():
    assert ser({"a": 0.4, "b": 0.1}) == pytest.approx(4.0)


def test_fdr_is_one_when_perfectly_fair():
    assert fdr({"a": 0.1, "b": 0.1}, {"a": 0.2, "b": 0.2}) == pytest.approx(1.0)


def test_fdr_decreases_with_disparity():
    fair = fdr({"a": 0.1, "b": 0.1}, {"a": 0.2, "b": 0.2})
    unfair = fdr({"a": 0.3, "b": 0.0}, {"a": 0.2, "b": 0.2})
    assert unfair < fair


def test_evaluate_detects_injected_group_disparity():
    """Group B scores are deliberately degraded; metrics must notice."""
    rng = np.random.default_rng(42)
    n = 400
    # Group A: clean separation. Group B: heavy overlap.
    a_gen, a_imp = rng.normal(0.8, 0.05, n), rng.normal(0.2, 0.05, n)
    b_gen, b_imp = rng.normal(0.55, 0.20, n), rng.normal(0.45, 0.20, n)
    scores = np.concatenate([a_gen, a_imp, b_gen, b_imp])
    labels = np.concatenate([np.ones(n), np.zeros(n), np.ones(n), np.zeros(n)])
    groups = np.array(["A"] * (2 * n) + ["B"] * (2 * n))

    rep = evaluate(scores, labels, groups)
    acc = {g.group: g.accuracy for g in rep.groups}
    assert acc["A"] > acc["B"] + 0.2
    assert rep.std_accuracy > 0.05
    assert rep.ser_error > 2.0
    assert rep.fdr < 1.0
    assert rep.max_group_gap > 0.2
    # d' must also register the real discriminability loss (not just a shift)
    dp = {g.group: g.d_prime for g in rep.groups}
    assert dp["A"] > dp["B"]


def test_evaluate_threshold_artifact_vs_real_loss():
    """RQ2's core distinction: a pure SHIFT hurts accuracy but preserves d'."""
    rng = np.random.default_rng(7)
    n = 500
    a_gen, a_imp = rng.normal(0.8, 0.05, n), rng.normal(0.2, 0.05, n)
    # Group B: same separation, translated down -> a global threshold misfires.
    b_gen, b_imp = a_gen - 0.3, a_imp - 0.3
    scores = np.concatenate([a_gen, a_imp, b_gen, b_imp])
    labels = np.concatenate([np.ones(n), np.zeros(n), np.ones(n), np.zeros(n)])
    groups = np.array(["A"] * (2 * n) + ["B"] * (2 * n))

    rep = evaluate(scores, labels, groups)
    dp = {g.group: g.d_prime for g in rep.groups}
    # d' nearly identical => the disparity is a threshold artifact, recoverable.
    assert dp["A"] == pytest.approx(dp["B"], rel=0.05)


def test_evaluate_handles_single_group():
    scores = np.array([0.9, 0.8, 0.1, 0.2])
    labels = np.array([1, 1, 0, 0])
    groups = np.array(["A"] * 4)
    rep = evaluate(scores, labels, groups)
    assert len(rep.groups) == 1
    assert np.isnan(rep.ser_error)  # undefined with <2 groups
