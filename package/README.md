# adpitfalls

Three checks for analyses of multi-region and spatial single-cell atlases such as SEA-AD.

| Check | Question | Function |
| --- | --- | --- |
| Spillover | Is a "cell A changes near cell B" effect really B's transcripts leaking into A? | `spillover_audit`, `spill_signature`, `strict_filter` |
| Shared donors | Do effects "shared across regions" survive when the same donors are profiled in every region? | `shared_donor_check`, `crossed_pooled_test` |
| RNA yield | Do per-gene disease results depend on RNA molecules per nucleus? | `yield_sensitivity` |

```python
from adpitfalls import shared_donor_check
out = shared_donor_check({"MTG": mtg_df, "DFC": dfc_df}, ps)   # donors x genes per region
print(out["null_shared_rate_median"], out["n_pooled_fdr05_naive"], out["n_pooled_fdr05_crossed"])
```

Install for development: `pip install -e .[test]`, then `pytest`.
