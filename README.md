# AD atlas pitfalls

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25196724.svg)](https://doi.org/10.5281/zenodo.25196724)

Code for *Shared donors, transcript spillover and RNA yield can mislead analyses of multiregion and
spatial Alzheimer's disease atlases* (Besta, 2026), and the `adpitfalls` Python package.

The paper shows how three design features of open Alzheimer's atlases such as SEA-AD can produce
convincing but misleading results, and gives a check or fix for each:

| Pitfall | What goes wrong | Check or fix |
| --- | --- | --- |
| Transcript spillover | Apparent "cell A changes near cell B" effects in MERFISH/Xenium are B's transcripts leaking into A | Spill signature, decay with radius, strict marker filters |
| Shared donors | Meta-analysing regions that profile the same donors inflates disease-gene lists and apparent sharing across regions | Crossed donor effect, donor-level test or permutation calibration |
| RNA yield | Per-gene disease results depend on RNA molecules per nucleus | Report unadjusted, sample-wide and own-yield results |

## Repository layout

| Folder | Contents |
| --- | --- |
| `package/` | The `adpitfalls` package (`pip install -e package[test]`, then `pytest package`) |
| `scripts/` | SEA-AD MTG MERFISH pipeline: inputs, neighbourhoods, progression scores, proximity effects |
| `sim/` | Simulations (shared donors, spillover, yield) and the refit of the SEA-AD single-nucleus model |
| `snrna/` | SEA-AD multiregion single-nucleus pseudobulk analyses (method comparison, power, heterogeneity, yield) |
| `replication/` | Leng et al. 2021 (GSE147528), SEA-AD Xenium and Allen mouse MERFISH checks |
| `atac/` | SEA-AD single-nucleus ATAC checks |
| `figures/` | Figure scripts |
| `config/` | Analysis parameters and an example data-path file |

## Running

1. Python 3.10 or later; `pip install -r requirements.txt` and `pip install -e package`.
   Versions used for the paper: Python 3.14, NumPy 2.3.5, SciPy 1.15.3, pandas 3.0.3,
   statsmodels 0.14.6, scikit-learn 1.9.0, anndata 0.13.4, GPBoost 1.8.0.
2. Download the public data:
   SEA-AD (https://registry.opendata.aws/allen-sea-ad-atlas/), GEO GSE147528 and the
   Allen Brain Cell Atlas (https://alleninstitute.github.io/abc_atlas_access/).
3. Copy `config/paths.example.yaml` to `config/paths.yaml` and set `data_root`.
4. Run scripts in numbered order within each folder. Small result tables are written to `results/`;
   large intermediate files go under `data_root`.

The `.cmd` files in `sim/` are the Windows batch runs used for the permutation refits.

## Licence

MIT. See `LICENSE`.
