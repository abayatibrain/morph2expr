# morph2expr

*A CLIP-style contrastive model aligning Cell Painting morphology with L1000 transcriptomic signatures — a methods demonstration on public paired data, with honest evaluation under the hardest defensible split.*

[![CI](https://github.com/abayatibrain/morph2expr/actions/workflows/ci.yml/badge.svg)](https://github.com/abayatibrain/morph2expr/actions/workflows/ci.yml) ![License](https://img.shields.io/badge/License-MIT-blue.svg) ![Python](https://img.shields.io/badge/python-3.11+-blue.svg)

## What biological question this answers

Cells with similar morphology under high-content imaging often share
transcriptional programs. Can a contrastive model learn a shared
embedding space aligning Cell Painting morphological features with
L1000 transcriptomic signatures, such that querying with one modality
retrieves perturbations similar in the other — and what does this
tell us about how much expression information is recoverable from
morphology alone?

Plain language: high-content imaging (Cell Painting) is cheap; bulk
transcriptomics (L1000) is informative. If a model can learn how the
two relate, you can predict one from the other and design cheaper
screens. This repo is a methods demonstration — not a benchmark
submission — that builds and honestly evaluates such a model on
public paired data.

## Architecture

```mermaid
flowchart TB
    subgraph "Public paired data"
        J[(JUMP-CP Cell Painting)]
        L[(CMAP L1000 signatures)]
    end
    subgraph "Pairing"
        J --> P[Perturbation matching]
        L --> P
        P --> SP[Held-out split: by perturbation]
    end
    subgraph "Model"
        E1[Morphology MLP encoder] --> CL[InfoNCE contrastive loss]
        E2[Expression MLP encoder] --> CL
    end
    SP --> E1
    SP --> E2
    CL --> R[Top-k retrieval, mAP, ablations]
```

## Quickstart

```bash
git clone https://github.com/abayatibrain/morph2expr
cd morph2expr
uv sync
./scripts/download_data.sh
uv run morph2expr train --config configs/default.yaml
```

## Method

Two MLP encoders (one per modality) are trained with symmetric InfoNCE
on paired Cell Painting + L1000 perturbations. The split is by
perturbation, not by row, so the test set contains perturbations the
model never saw — random row splits would leak similar perturbations
across train and test and overstate performance (ADR-0001).

Evaluation: top-5 retrieval accuracy (both directions: morphology →
expression, expression → morphology) with bootstrap 95% CIs over the
query set, plus mean average precision. Ablations: zero out each
modality's encoder in turn and report the performance drop.

## Limitations and honest caveats

- This is a methods demonstration at modest scale. It is not aimed at
  SOTA on any leaderboard.
- The hardest defensible split is scaffold-based or target-class-based,
  not random-by-perturbation. ADR-0001 commits to scaffold-based as
  default; random-by-perturbation is reported as a weaker baseline.
- The model "encodes statistical similarity," not "understands biology."
  The README will not say otherwise.

## What's next
- v0.2.0: data loaders + pairing logic.
- v0.3.0: working training loop with InfoNCE on a 5%-sample subset.
- v1.0.0: held-out top-5 retrieval with CI, ablations, training-curve
  figure, reproducible training in ≤4 hours on a 12 GB consumer GPU.

## Citation
See `CITATION.cff`.

## License
MIT.

---
Built by Armin Bayati ([arminbayati.org](https://arminbayati.org)).
