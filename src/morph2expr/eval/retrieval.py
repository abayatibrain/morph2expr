"""Cross-modal retrieval evaluation per ADR-0004.

Given a paired embedding test set ``(z_morph, z_expr)``, compute:

* **Top-K accuracy** in both directions (morph -> expr and expr -> morph)
  with K in ``{1, 5, 10}``.
* **mAP** (mean average precision) in both directions.
* **Bootstrap 95% CI** on every metric (n_boot = 1000 default; ADR-0004
  commits to 1000 per Q4.2).

The retrieval scoring assumes L2-normalised embeddings, so the
similarity matrix is simply ``z_morph @ z_expr.T``.

A second entry-point :func:`raw_morphology_baseline` implements
ADR-0006's mandatory dumb baseline: use the raw morphology feature
vectors directly (no trained model) as the embedding. The trained
model must beat this baseline by more than CI overlap for the result
to count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray


@dataclass(frozen=True)
class RetrievalReport:
    """One-direction retrieval metrics + bootstrap CIs."""

    direction: str
    """``"morph2expr"`` or ``"expr2morph"``."""

    top_k: dict[int, float]
    """Mean top-K accuracy at each K."""

    top_k_ci: dict[int, tuple[float, float]]
    """95% CIs on each top-K."""

    mean_ap: float
    """mAP across queries."""

    mean_ap_ci: tuple[float, float]
    """95% CI on mAP."""

    n_queries: int


def _l2_normalize(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    return matrix / safe


def _top_k_hits(sims: NDArray[np.float64], k: int) -> NDArray[np.bool_]:
    """For each row (query), is the diagonal (true partner) in the top-k?"""
    n = sims.shape[0]
    # Top-k indices per row (descending).
    if k >= n:
        return np.ones(n, dtype=bool)
    top_k = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    diag_idx = np.arange(n)[:, None]
    return np.any(top_k == diag_idx, axis=1)


def _per_query_ap(sims: NDArray[np.float64]) -> NDArray[np.float64]:
    """Average precision per row, given a single positive (the diagonal)."""
    n = sims.shape[0]
    # Rank of the true positive (1-indexed).
    order = np.argsort(-sims, axis=1)
    diag = np.arange(n)
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == diag[i])[0][0]) + 1
    # With one positive, AP simplifies to 1 / rank_of_positive.
    return 1.0 / ranks.astype(np.float64)


def _bootstrap_ci(
    values: NDArray[np.float64], *, n_boot: int, rng: Generator
) -> tuple[float, float]:
    n = values.size
    if n == 0:
        return (float("nan"), float("nan"))
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(values[idx].mean())
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def evaluate_direction(
    queries: NDArray[np.float64],
    targets: NDArray[np.float64],
    *,
    direction: str,
    ks: tuple[int, ...] = (1, 5, 10),
    n_boot: int = 1000,
    seed: int = 0x4321,
) -> RetrievalReport:
    """Compute top-K and mAP from ``queries`` to ``targets`` (one direction).

    ``queries`` and ``targets`` must share the same row-axis ordering;
    row ``i`` of one is the true partner of row ``i`` of the other.
    """
    if queries.shape != targets.shape:
        raise ValueError(f"shape mismatch: queries {queries.shape} vs targets {targets.shape}")
    if queries.ndim != 2:
        raise ValueError(f"queries must be 2-D; got {queries.shape}")

    q = _l2_normalize(queries.astype(np.float64))
    t = _l2_normalize(targets.astype(np.float64))
    sims = q @ t.T

    rng = Generator(PCG64(seed))
    top_k = {}
    top_k_ci = {}
    for k in ks:
        hits = _top_k_hits(sims, k=k).astype(np.float64)
        top_k[k] = float(hits.mean())
        top_k_ci[k] = _bootstrap_ci(hits, n_boot=n_boot, rng=rng)

    ap = _per_query_ap(sims)
    return RetrievalReport(
        direction=direction,
        top_k=top_k,
        top_k_ci=top_k_ci,
        mean_ap=float(ap.mean()),
        mean_ap_ci=_bootstrap_ci(ap, n_boot=n_boot, rng=rng),
        n_queries=queries.shape[0],
    )


def evaluate_both(
    z_morph: NDArray[np.float64],
    z_expr: NDArray[np.float64],
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    n_boot: int = 1000,
    seed: int = 0x4321,
) -> tuple[RetrievalReport, RetrievalReport]:
    """Run both directions; return ``(morph2expr, expr2morph)``."""
    m2e = evaluate_direction(
        z_morph, z_expr, direction="morph2expr", ks=ks, n_boot=n_boot, seed=seed
    )
    e2m = evaluate_direction(
        z_expr, z_morph, direction="expr2morph", ks=ks, n_boot=n_boot, seed=seed + 1
    )
    return m2e, e2m


def raw_morphology_baseline(
    morph_features: NDArray[np.float64],
    expr_features: NDArray[np.float64],
    **kwargs: object,
) -> tuple[RetrievalReport, RetrievalReport]:
    """ADR-0006 mandatory baseline: use raw features, no trained model.

    The trained encoders' headline numbers must beat this baseline by
    more than CI overlap. If they don't, that's the negative-result
    section per ADR-0006.
    """
    # Same evaluation, just on the *raw* feature matrices. Note that
    # raw morphology features and raw expression features live in
    # different spaces, so cosine similarity between them is a weak
    # signal — but it's a real, honest dumb-baseline.
    return evaluate_both(morph_features, expr_features, **kwargs)  # type: ignore[arg-type]


__all__ = [
    "RetrievalReport",
    "evaluate_both",
    "evaluate_direction",
    "raw_morphology_baseline",
]
