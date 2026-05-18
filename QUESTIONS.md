# Open questions for Armin — morph2expr

This file is **append-only**. Cowork never edits Armin's responses. Use
timestamps. New questions go at the bottom under the next-empty heading.

The default protocol when a question is open: Cowork **does not** make the
decision unilaterally. See §1.3 of the brief for the authority matrix.

---

## Q1 — Splits headline (ADR-0001) — *decision required*

Scaffold-based as headline; random-by-perturbation as weaker baseline;
target-class as aggressive OOD on a subset. Confirm or override.

> Armin: <reply>

## Q2 — Encoder size — *Cowork can decide*

Default proposal: 3-layer MLPs, hidden 512, projection 256. Parameter
count vs paired-sample count rationale documented in ADR-0002 (TBD).

> Armin: <reply (or "Cowork's call")>

## Q3 — Compute budget — *decision required*

Target: single 12 GB consumer GPU, ≤4 hours end-to-end training.
Reasonable, or different?

> Armin: <reply>

## Q4 — Negative-result framing — *decision required*

If the model performs at the level of "match perturbation pair by
morphology distance alone," that's a negative result and the README
will say so. Confirm this is the right posture.

> Armin: <reply>
