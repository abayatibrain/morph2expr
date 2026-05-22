# Status — week of 2026-05-19
Repo: morph2expr
Phase: Reasoning — ADR sprint complete, awaiting Armin sign-off

## Completed this week
- **ADR sprint complete** for the §7.4 reasoning checkpoints. Six
  ADRs in `docs/decisions/`, all in **Proposed**:
  - ADR-0001 — Train/test split strategy (scaffold-based as headline).
  - ADR-0002 — Encoder size and architecture (medium MLPs, ~1.5M
    params per encoder).
  - ADR-0003 — InfoNCE loss + temperature (symmetric + learnable τ,
    CLIP's default).
  - ADR-0004 — Evaluation metrics (top-5 + mAP + bootstrap CI, both
    directions; on held-out only).
  - ADR-0005 — Compute budget + reproducibility (12 GB GPU, 4-hour
    ceiling, full determinism flags).
  - ADR-0006 — Honest framing + negative-result posture (methods-
    demonstration framing + two-section results, explicit
    raw-morphology-distance baseline).
- Decision-log index with dependency graph and reader-by-role guidance.
- QUESTIONS.md reorganized as a Saturday-morning review queue.

## Blockers and questions for Armin
- See `QUESTIONS.md` — sections Q1.x through Q6.x. The most
  portfolio-defensibility-critical item is Q6.1 (framing posture);
  the most methodology-critical is Q1.1 (scaffold split as headline).

## Plan for next week (post-sign-off)
- Implement `data/splits.py` with the scaffold-based split as
  default, plus the random-by-perturbation baseline.
- Implement the medium-MLP encoders + symmetric InfoNCE training loop.
- Commit the README's two-subsection results structure (per ADR-0006's
  "framing predates results" rule) before any training run.
- Implement the raw-morphology-distance baseline alongside the
  trained model so the first training run reports both numbers.

## Burn rate
- Hours this session: ~2 (ADR sprint only)
- Hours to `v0.1.0`: estimated 15-20 once ADRs are signed off
  (data ingest + splits + encoders + training loop + evaluation +
  the methods-demonstration README polish).
