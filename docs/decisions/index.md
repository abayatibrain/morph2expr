# Decision log

Every non-trivial decision in this repo lives here as an Architecture
Decision Record (ADR). Reading these in order should let you
reconstruct every meaningful judgment call that shaped the code,
without reading the code itself.

The ADR template lives at [`templates/adr.md`](../templates/adr.md).

## Index — current ADRs

| ADR | Title | Status |
|-----|-----------------------------------------------------------|--------|
| [0001](0001.md) | Train/test split strategy (scaffold-based headline) | Proposed |
| [0002](0002.md) | Encoder size and architecture (medium MLPs) | Proposed |
| [0003](0003.md) | InfoNCE loss and temperature (symmetric + learnable τ) | Proposed |
| [0004](0004.md) | Evaluation metrics (top-5 + mAP + bootstrap CI) | Proposed |
| [0005](0005.md) | Compute budget and reproducibility (12 GB GPU, 4-hour ceiling) | Proposed |
| [0006](0006.md) | Honest framing and negative-result posture | Proposed |

All six ADRs are in **Proposed — awaiting Armin sign-off**.
Implementation work waits until the relevant ADR ratifies.

## Dependency graph

```
ADR-0001 (splits) — sets effective training-set size
   └── ADR-0002 (encoder size) — matched to that size
        └── ADR-0003 (loss + batch) — fits the encoder + budget
             └── ADR-0005 (compute budget) — validates the full stack
                  └── ADR-0004 (evaluation) — runs on the held-out
                       └── ADR-0006 (framing) — commits to honest reporting before any result
```

## How to read these ADRs

ADR-0006 (framing) is the most portfolio-defensibility-critical of
the six. A hiring panel scanning this repo for honesty will check
how negative results are reported.

ADR-0001 (splits) is the most consequential evaluation choice — a
random split would invalidate the whole comparison.

ADR-0002 (encoder size) is where to push back if you want the model
either smaller (safer against overfit) or bigger (more capacity for
non-linear structure).
