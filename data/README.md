# Data sources for morph2expr

## JUMP-CP (Cell Painting features)
- **Source**: JUMP Cell Painting consortium release on AWS Open Data
- **Citation**: Chandrasekaran et al. (2024), preprint and consortium
  releases. doi: TBD — confirm at download time
- **License**: per the consortium's release terms (consult the JUMP-CP
  page).

## CMAP L1000 (transcriptomic signatures)
- **Source**: clue.io / CMAP (https://clue.io/)
- **Citation**: Subramanian A. *et al.* (2017) *Cell* 171(6):1437-1452.
  doi:10.1016/j.cell.2017.10.049
- **License**: per the CMAP terms.

## Pairing
Perturbations are matched across modalities by canonical name and dose
where available. The pairing logic and its matched-pair count is
documented in `morph2expr.data.pairing`.

## Cache layout
Downloads land under `$XDG_CACHE_HOME/morph2expr/`.