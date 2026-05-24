"""Synthetic pairing + retrieval-evaluation tests."""

from __future__ import annotations

import numpy as np
import pytest

from morph2expr.data.pairing import (
    make_synthetic_paired,
    split_train_eval,
)
from morph2expr.eval.retrieval import (
    evaluate_both,
    evaluate_direction,
    raw_morphology_baseline,
)


class TestPairing:
    def test_deterministic(self) -> None:
        a = make_synthetic_paired(seed=7)
        b = make_synthetic_paired(seed=7)
        np.testing.assert_array_equal(a.morph, b.morph)
        np.testing.assert_array_equal(a.expr, b.expr)

    def test_dimensions(self) -> None:
        ds = make_synthetic_paired(n_perturbations=20, morph_dim=12, expr_dim=8)
        assert ds.n == 20
        assert ds.morph_dim == 12
        assert ds.expr_dim == 8

    def test_split_disjoint_ids(self) -> None:
        ds = make_synthetic_paired(n_perturbations=40)
        train, evl = split_train_eval(ds, eval_fraction=0.2, seed=1)
        assert train.n + evl.n == 40
        assert set(train.perturbation_ids).isdisjoint(set(evl.perturbation_ids))

    def test_split_rejects_bad_fraction(self) -> None:
        with pytest.raises(ValueError, match="eval_fraction"):
            split_train_eval(make_synthetic_paired(), eval_fraction=0.0)
        with pytest.raises(ValueError, match="eval_fraction"):
            split_train_eval(make_synthetic_paired(), eval_fraction=1.0)


class TestRetrieval:
    def test_perfect_alignment_top1_is_one(self) -> None:
        # If query and target are identical, the top-1 should be perfect.
        rng = np.random.default_rng(0)
        m = rng.normal(0, 1, (24, 16))
        report = evaluate_direction(m, m, direction="self", n_boot=50)
        assert report.top_k[1] == 1.0

    def test_random_baseline_top1_is_low(self) -> None:
        rng = np.random.default_rng(1)
        m = rng.normal(0, 1, (50, 16))
        e = rng.normal(0, 1, (50, 16))
        report = evaluate_direction(m, e, direction="random", n_boot=50)
        # Chance is 1/50 = 0.02; expect roughly that order of magnitude.
        assert report.top_k[1] < 0.15

    def test_evaluate_both_returns_two(self) -> None:
        ds = make_synthetic_paired(n_perturbations=32, noise_morph=0.05, noise_expr=0.05)
        m2e, e2m = evaluate_both(ds.morph.astype(np.float64), ds.expr.astype(np.float64), n_boot=50)
        assert m2e.direction == "morph2expr"
        assert e2m.direction == "expr2morph"
        # We deliberately do NOT assert raw morph<->expr cosine retrieval
        # is "good": raw morphology and raw expression features live in
        # different coordinate frames (separate random projection matrices
        # of the shared latent). Cross-modal alignment is exactly what the
        # contrastive encoders learn — the raw-feature baseline (ADR-0006)
        # is expected to be near chance, and that's the bar the trained
        # model must clear.
        for k in (1, 5, 10):
            assert 0.0 <= m2e.top_k[k] <= 1.0
            assert 0.0 <= e2m.top_k[k] <= 1.0
        assert m2e.n_queries == 32

    def test_ci_present_and_bounds_observed(self) -> None:
        ds = make_synthetic_paired(n_perturbations=24)
        report = evaluate_direction(
            ds.morph.astype(np.float64), ds.expr.astype(np.float64), direction="test", n_boot=200
        )
        for k, (lo, hi) in report.top_k_ci.items():
            assert lo <= report.top_k[k] <= hi

    def test_raw_morphology_baseline_runs(self) -> None:
        ds = make_synthetic_paired(n_perturbations=20, morph_dim=12, expr_dim=12)
        m2e, e2m = raw_morphology_baseline(
            ds.morph.astype(np.float64),
            ds.expr.astype(np.float64),
            n_boot=50,
        )
        # Smoke check: returns reports with the right direction labels.
        assert m2e.direction == "morph2expr"
        assert e2m.direction == "expr2morph"

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            evaluate_direction(np.zeros((10, 4)), np.zeros((8, 4)), direction="x", n_boot=10)
