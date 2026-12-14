"""Spillover audit for spatial neighbour-effect results.

Input is a table of neighbour effects with one row per (A, B, radius, gene):
columns A, B, r, gene, effect, q. Marker information is a genes x cell-type table of log fold
changes (each type vs the rest).
"""
import numpy as np
import pandas as pd
from scipy import stats


def top_markers(lfc: pd.DataFrame, b: str, a: str, k: int = 10) -> list:
    """Top-k marker genes of B that are not among A's top-2k markers."""
    a_top = set(lfc[a].sort_values(ascending=False).index[: 2 * k])
    return [g for g in lfc[b].sort_values(ascending=False).index if g not in a_top][:k]


def spill_signature(effects: pd.DataFrame, lfc: pd.DataFrame) -> pd.DataFrame:
    """Per (A, B, r): Spearman correlation between the effect of B-proximity on A's genes and B's
    marker profile minus A's. Spillover predicts positive values that fall with radius."""
    rows = []
    for (a, b, r), d in effects.groupby(["A", "B", "r"]):
        diff = (lfc[b] - lfc[a]).reindex(d.gene).to_numpy()
        ok = np.isfinite(diff) & np.isfinite(d.effect.to_numpy())
        rho = stats.spearmanr(d.effect.to_numpy()[ok], diff[ok])[0] if ok.sum() > 5 else np.nan
        rows.append({"A": a, "B": b, "r": r, "spill_rho": rho})
    return pd.DataFrame(rows)


def strict_filter(effects: pd.DataFrame, lfc: pd.DataFrame, k: int = 10, radii=(30, 50),
                  q_max: float = 0.05, max_lfc_gap: float = 0.1) -> pd.DataFrame:
    """Keep effects that (1) are not top-k markers of B, (2) are significant with the same sign at
    every radius in `radii`, and (3) concern genes expressed similarly in A and B
    (|lfc_B - lfc_A| < max_lfc_gap), so leakage from B cannot shift them."""
    w = effects[effects.r.isin(radii)].pivot_table(index=["A", "B", "gene"], columns="r",
                                                    values=["effect", "q"])
    sig = np.logical_and.reduce([w["q"][r] < q_max for r in radii])
    same = np.logical_and.reduce([np.sign(w["effect"][r]) == np.sign(w["effect"][radii[0]]) for r in radii])
    keep = w[sig & same].reset_index()[["A", "B", "gene"]]
    out = []
    for (a, b), d in keep.groupby(["A", "B"]):
        mk = set(top_markers(lfc, b, a, k))
        gap = (lfc[b] - lfc[a]).abs().reindex(d.gene).to_numpy()
        out.append(d[(~d.gene.isin(mk)).to_numpy() & (gap < max_lfc_gap)])
    return pd.concat(out, ignore_index=True) if out else keep.iloc[:0]


def spillover_audit(effects: pd.DataFrame, lfc: pd.DataFrame, k: int = 10, q_max: float = 0.05) -> dict:
    """Summary: number of hits, share that are B markers, spill signature by radius and the number
    surviving the strict filter."""
    hits = effects[effects.q < q_max]
    mk = [g in set(top_markers(lfc, b, a, k)) for a, b, g in zip(hits.A, hits.B, hits.gene)]
    sig = spill_signature(effects, lfc)
    radii = sorted(effects.r.unique())
    strict = strict_filter(effects, lfc, k=k, radii=tuple(radii[-2:]) if len(radii) > 1 else tuple(radii), q_max=q_max)
    return {"n_tests": int(len(effects)), "n_hits": int(len(hits)),
            "frac_hits_B_markers": float(np.mean(mk)) if len(mk) else 0.0,
            "spill_rho_by_radius": sig.groupby("r").spill_rho.median().round(3).to_dict(),
            "n_strict": int(len(strict))}
