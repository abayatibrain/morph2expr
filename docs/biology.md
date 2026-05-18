# Biology primer for morph2expr

Audience: ML / engineering readers who need the biological context to read
this repo's README confidently. Skip if you already know the territory.

## Cell Painting + L1000 in one paragraph
Cell Painting is a high-content imaging assay that stains six cellular
components (nucleus, ER, RNA, Golgi/membranes, mitochondria, actin) and
extracts hundreds to thousands of morphological features per cell.
L1000 measures ~1000 landmark transcripts as a low-cost proxy for the
full transcriptome (the CMAP project's design). For thousands of
perturbations, both assays have been run on overlapping perturbation
sets — that overlap is the paired data this repo trains on.

## Why contrastive
CLIP-style symmetric contrastive learning is the natural fit when you
have two modalities measuring the same underlying thing. The
perturbation is the bridge: morphology(perturbation) and
expression(perturbation) should embed near each other; perturbations
that are biologically different should embed apart. InfoNCE makes that
a tractable objective.

## Why splits matter
Random splits leak similar perturbations across train and test
(e.g., two compounds that hit the same target). Scaffold-based or
target-class-based splits force the model to generalize. The
*hardest defensible* split is the right one to report. ADR-0001 commits
to scaffold-based; random is reported as a weaker baseline.

## Authoritative sources
This primer was written from public, citable sources. Where a claim is made
about disease biology, the underlying source is one of:

- HGNC (https://www.genenames.org/) — gene symbols
- OpenTargets (https://platform.opentargets.org/) — target-disease associations
- Reactome (https://reactome.org/) — pathway definitions
- UniProt (https://www.uniprot.org/) — protein function
- Primary literature (cited in README §Method)

If you find a claim here that is not defensible from these sources, open
an issue — that is a defect.
