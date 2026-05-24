# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added — first implementation slice (2026-05-23)
- **`models/encoders.py`** — `MorphologyEncoder` and `ExpressionEncoder`
  medium-MLP encoders per ADR-0002 (3 Linear, hidden 512, projection
  256, LayerNorm + GELU + Dropout 0.2). L2-normalised outputs.
- **`models/contrastive.py`** — `LearnableTemperature` (init log(1/0.07),
  clamped) + `symmetric_infonce(z_a, z_b, temperature)` per ADR-0003.
- **`data/pairing.py`** — `PairedDataset` + `make_synthetic_paired()`
  shared-latent generator + `split_train_eval()` perturbation-disjoint
  splitter.
- **`eval/retrieval.py`** — top-K + mAP with bootstrap 95% CIs both
  directions (`evaluate_direction`, `evaluate_both`) per ADR-0004 +
  `raw_morphology_baseline()` for ADR-0006's mandatory dumb baseline.
- **23 unit tests** across `test_encoders`, `test_pairing_and_retrieval`.
  All passing; ruff check clean.

### Added — ADR sprint (2026-05-19)
- **ADR-0002** — Encoder size and architecture (proposed medium MLPs,
  3 layers / hidden 512 / projection 256, ~1.5M params per encoder).
- **ADR-0003** — InfoNCE loss + temperature (proposed symmetric +
  learnable τ initialised at log(1/0.07), CLIP's default).
- **ADR-0004** — Evaluation metrics (proposed top-5 + mAP + bootstrap
  95% CI; both directions; on held-out perturbations only).
- **ADR-0005** — Compute budget + reproducibility (proposed 12 GB
  GPU + 4-hour training ceiling + full PyTorch determinism flags).
- **ADR-0006** — Honest framing + negative-result posture (proposed
  methods-demonstration framing + two-section results with "did not
  show" before "did show" + explicit raw-morphology-distance
  baseline). Mirrors ADR-0005 of `scgpt-neurodegen-probe`.
- Decision-log index with dependency graph and reader-by-role guidance.
- QUESTIONS.md reorganized as a per-ADR Saturday-morning review queue.
- STATUS.md updated for the ADR-sprint phase.

### Notes
All six ADRs are in **Proposed — awaiting Armin sign-off**. The
README's two-subsection results structure and the
raw-morphology-distance baseline are committed *before* any training
run, per ADR-0006's "framing predates results" requirement.

### Added — scaffolding (pre-sprint)
- Initial repository scaffolding per the Cowork brief §2.1.
- CI workflow, docs workflow, release workflow.
- mkdocs-material site skeleton.
