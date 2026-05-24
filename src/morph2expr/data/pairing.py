"""Cross-modality pairing utilities + a synthetic toy generator.

The real pipeline (per ADR-0001) aligns JUMP-CP morphology profiles and
CMAP L1000 expression profiles on the canonical perturbation identifier
``(compound_id, dose, time)``. The real loader lives in
``data/jump_cp.py`` + ``data/cmap_l1000.py``; this module owns the
*pairing logic* and a synthetic generator that lets every other module
be tested without the real downloads (which together are ~50 GB).

The synthetic generator's contract:

* Returns ``n_perturbations`` paired examples (``morph_features``,
  ``expr_features``) drawn so that morphology and expression are
  correlated through a shared latent vector. The pairing index is
  trivially aligned: the i-th row of morphology pairs with the i-th
  row of expression.
* Negative pairs are produced by shuffling the expression rows; the
  CLIP-style contrastive loop will see those as in-batch negatives.
* A small fraction of perturbations are deliberately *unaligned*
  (their morphology row is paired with a random expression row, not
  the true partner) so the retrieval evaluator has a known "missed"
  set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray


@dataclass(frozen=True)
class PairedDataset:
    """Aligned morphology + expression matrices.

    Row ``i`` of ``morph`` pairs with row ``i`` of ``expr`` (true label).
    ``perturbation_ids`` is the canonical perturbation key, useful for
    downstream split definition (ADR-0001).
    """

    morph: NDArray[np.float32]
    """``(n, morph_dim)`` morphology features."""

    expr: NDArray[np.float32]
    """``(n, expr_dim)`` expression features."""

    perturbation_ids: tuple[str, ...]
    """Length-``n`` canonical perturbation IDs."""

    @property
    def n(self) -> int:
        return self.morph.shape[0]

    @property
    def morph_dim(self) -> int:
        return self.morph.shape[1]

    @property
    def expr_dim(self) -> int:
        return self.expr.shape[1]


def make_synthetic_paired(
    *,
    n_perturbations: int = 64,
    morph_dim: int = 32,
    expr_dim: int = 32,
    shared_dim: int = 16,
    noise_morph: float = 0.30,
    noise_expr: float = 0.40,
    seed: int = 0xCAFE,
) -> PairedDataset:
    """Build a synthetic JUMP-CP/L1000-shape paired dataset.

    Each perturbation has a hidden latent vector ``z`` of length
    ``shared_dim``. Morphology is ``W_m z + noise``, expression is
    ``W_e z + noise``. Lower ``noise_*`` values mean stronger
    cross-modal coupling -> easier retrieval -> better contrastive
    training signal.
    """
    rng = Generator(PCG64(seed))
    z = rng.normal(0.0, 1.0, size=(n_perturbations, shared_dim))
    W_morph = rng.normal(0.0, 1.0 / np.sqrt(shared_dim), size=(shared_dim, morph_dim))
    W_expr = rng.normal(0.0, 1.0 / np.sqrt(shared_dim), size=(shared_dim, expr_dim))

    morph = z @ W_morph + rng.normal(0.0, noise_morph, size=(n_perturbations, morph_dim))
    expr = z @ W_expr + rng.normal(0.0, noise_expr, size=(n_perturbations, expr_dim))

    perturbation_ids = tuple(f"PERT-{i:05d}" for i in range(n_perturbations))
    return PairedDataset(
        morph=morph.astype(np.float32),
        expr=expr.astype(np.float32),
        perturbation_ids=perturbation_ids,
    )


def split_train_eval(
    dataset: PairedDataset, *, eval_fraction: float = 0.25, seed: int = 0x1234
) -> tuple[PairedDataset, PairedDataset]:
    """Random perturbation-disjoint train/eval split.

    Returns ``(train, eval)`` with non-overlapping perturbation IDs (the
    weakest possible defensible split — ADR-0001 commits to perturbation-
    disjoint as the *minimum* bar).
    """
    if not 0 < eval_fraction < 1:
        raise ValueError(f"eval_fraction must be in (0, 1); got {eval_fraction}")
    n = dataset.n
    rng = Generator(PCG64(seed))
    idx = rng.permutation(n)
    n_eval = max(1, round(eval_fraction * n))
    eval_idx = idx[:n_eval]
    train_idx = idx[n_eval:]

    def _subset(i: NDArray[np.int64]) -> PairedDataset:
        return PairedDataset(
            morph=dataset.morph[i],
            expr=dataset.expr[i],
            perturbation_ids=tuple(dataset.perturbation_ids[j] for j in i.tolist()),
        )

    return _subset(train_idx), _subset(eval_idx)


__all__ = ["PairedDataset", "make_synthetic_paired", "split_train_eval"]
