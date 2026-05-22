# Open questions for Armin — morph2expr

This file is **append-only with respect to Armin's responses**. Cowork
never edits Armin's responses. New questions go at the bottom under
the next-empty heading.

When Armin replies inline, prefix with a timestamp:
`> Armin (2026-05-24): ...`

---

## How to use this file
The repository now has six ADRs in `docs/decisions/`. This file is
the rolled-up review queue. ADRs with no remaining open questions
move from **Proposed** to **Accepted**.

---

## ADR-0001 — Split strategy

**Q1.1** — Confirm scaffold-based as headline, random-by-perturbation
as weaker baseline, target-class as aggressive OOD on a subset.

> Armin: <reply>

**Q1.2** — Confirm target-class OOD is in scope for v1.0.0 or
deferred.

> Armin: <reply>

---

## ADR-0002 — Encoder size and architecture

**Q2.1** — Confirm Option B (medium MLPs, 3 layers, hidden 512,
projection 256, dropout 0.2, LayerNorm).

> Armin: <reply>

**Q2.2** — Should the pretrained-backbone variant (Option D) be in
scope for v1.0.0 or deferred?

> Armin: <reply>

---

## ADR-0003 — InfoNCE loss + temperature

**Q3.1** — Confirm symmetric InfoNCE + learnable τ initialised at
log(1/0.07), CLIP's default configuration.

> Armin: <reply>

**Q3.2** — Confirm batch size = 256 as default.

> Armin: <reply>

**Q3.3** — Should we report an ablation against fixed τ = 0.07 in
the README's robustness section?

> Armin: <reply>

---

## ADR-0004 — Evaluation metrics

**Q4.1** — Confirm Option A (top-5 + mAP + bootstrap CI; both
directions reported).

> Armin: <reply>

**Q4.2** — Confirm n_boot = 1000.

> Armin: <reply>

**Q4.3** — Should we also report median rank in the headline table?

> Armin: <reply>

---

## ADR-0005 — Compute budget and reproducibility

**Q5.1** — Confirm Option A (12 GB GPU, 4-hour training ceiling).

> Armin: <reply>

**Q5.2** — Confirm the PyTorch determinism flags as the
reproducibility minimum.

> Armin: <reply>

**Q5.3** — Should the GPU-marked training smoke test be run in CI
(via a self-hosted runner), or stay locally-only?

> Armin: <reply>

---

## ADR-0006 — Honest framing and negative-result posture

**Q6.1** — Confirm Option A (methods-demonstration framing + two
named subsections in results + explicit raw-morphology-distance
baseline).

> Armin: <reply>

**Q6.2** — Confirm the raw-morphology-distance baseline definition.
Alternative: SMILES Tanimoto (chemistry-only) baseline. Which is the
right "dumb baseline"?

> Armin: <reply>

**Q6.3** — Confirm the second-paragraph opening sentence wording, or
provide alternative phrasing.

> Armin: <reply>
