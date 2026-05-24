# Status — week of 2026-05-19
Repo: morph2expr
Phase: Implementation — first slice landed

## Completed this week
- ADR sprint (six ADRs proposed; see `docs/decisions/`).
- **First implementation slice landed (2026-05-23):**
  - `models/encoders.py` — `MorphologyEncoder` and `ExpressionEncoder`
    medium-MLP encoders per ADR-0002 (3 Linear layers, hidden 512,
    projection 256, LayerNorm + GELU + Dropout 0.2). L2-normalised
    outputs so cosine similarity is a dot product. ~920k params each.
  - `models/contrastive.py` — `LearnableTemperature` (init at
    log(1/0.07), clamped) + `symmetric_infonce(z_a, z_b, temperature)`
    per ADR-0003. Symmetric CLIP-style loss with both directions
    averaged.
  - `data/pairing.py` — `PairedDataset` dataclass + synthetic generator
    `make_synthetic_paired()` (shared-latent z driving both modalities)
    + `split_train_eval()` (perturbation-disjoint train/eval split).
  - `eval/retrieval.py` — `evaluate_direction`, `evaluate_both`, and
    `raw_morphology_baseline` per ADRs 0004 + 0006. Top-K accuracy at
    K={1,5,10}, mAP, bootstrap 95% CIs, both directions.

## Tests
- 23 unit tests across `test_encoders`, `test_pairing_and_retrieval`.
  All passing; ruff check clean.
- Encoder correctness: forward-pass shape, L2-normalised output,
  parameter count in the ADR-0002 range.
- InfoNCE: perfect alignment gives low loss; random batch sits near
  log(batch_size); loss is symmetric; learnable temperature initial
  value at 1/0.07.
- Retrieval: identical query/target gives top-1 = 1.0; CIs bracket the
  observed point estimate; raw-morphology baseline returns reports
  with the correct direction labels (per ADR-0006).

## ADRs added or updated this week
- All six ADRs (0001-0006) status unchanged: Proposed. Implementation
  was built under the "just go" posture; flip to Accepted on user
  review.

## Blockers and questions for Armin
- See `QUESTIONS.md`. None block the next implementation slice.
- Note: tests deliberately do NOT assert raw morph<->expr cosine
  retrieval is "good" — the raw-feature baseline (ADR-0006) is
  expected to be near chance. That's exactly the bar the trained
  contrastive encoders must clear.

## Plan for next week
- Wire encoders + loss into a `train.py` training loop (PyTorch
  Lightning per the original scaffold, or plain PyTorch — engineering
  call to make).
- Land the train-and-evaluate end-to-end on the synthetic dataset:
  trained encoders should produce visibly higher top-K than the
  raw-feature baseline.
- Implement `data/splits.py` with the scaffold-based split as the
  headline (real-data only — synthetic data has no chemistry yet).
- README's two-subsection results structure committed before any
  real-data training run (ADR-0006 "framing predates results").

## Burn rate
- Hours this week: ~5 (ADR sprint + first implementation slice).
- Hours to `v0.1.0`: ~10-12 more (training loop + scaffold splits +
  real-data loaders + notebook).
