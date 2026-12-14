"""Semi-synthetic spillover simulation on real MERFISH tissue geometry (known truth).

1. Take one section per donor (27 sections), real cell positions, subclasses and depths.
2. NULL expression: each cell's counts are replaced by the counts of a random cell of the SAME
   subclass and similar depth (5 depth bins) drawn from ANOTHER donor. This keeps cell-type and
   layer structure but removes every true neighbour effect.
3. POSITIVE CONTROL: for A in {Astrocyte, L2/3 IT}, a non-marker gene gets +30% counts in A cells
   with a B (Microglia-PVM / Oligodendrocyte) within 30 um.
4. SPILLOVER: observed_i = (1-alpha) * clean_i + alpha * sum_j w_ij clean_j over neighbours within
   12 um, w ~ exp(-d/4 um) normalised (alpha = 0, 0.05, 0.10, 0.20). Counts rounded (Poisson).
5. Run the Stage-3 neighbour test (per-donor OLS near vs far with depth spline, density, library
   size; DerSimonian-Laird across donors; BH FDR) for 4 A x 23 B x 3 radii x 140 genes, "base" and
   "spill" models, plus the strict filter (non-marker genes, FDR<0.05 at 30 and 50 um, same sign).
Outputs results/sim/spillover_sim.csv / .json: false hits per model and alpha; spill signature;
positive-control recovery.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from patsy import dmatrix
from scipy import stats
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import data_path, load_config, local_results  # noqa: E402

import importlib.util
_spec = importlib.util.spec_from_file_location("prox", Path(__file__).resolve().parents[1] / "scripts" / "03_proximity.py")
prox = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(prox)

ALPHAS = [0.0, 0.05, 0.10, 0.20]
AS = ["Astrocyte", "L2/3 IT", "Oligodendrocyte", "Pvalb"]
PC = {("Astrocyte", "Microglia-PVM"), ("L2/3 IT", "Oligodendrocyte")}
RADII, FAR, SPILL_R, SPILL_L = [15, 30, 50], 100, 12.0, 4.0
SEED = 7


def build(paths):
    s0 = data_path(paths, "stage0")
    cells = pd.read_parquet(s0 / "cells.parquet", columns=["donor", "section", "subclass", "x", "y", "total_counts"])
    depth = pd.read_parquet(data_path(paths, "stage1") / "depth.parquet", columns=["depth_norm"])["depth_norm"].to_numpy()
    cells["depth"] = np.clip(depth, 0, 1.2)
    first = cells.groupby("donor").section.agg(lambda s: s.value_counts().index[0])
    cells = cells[cells.section.isin(first.values)].copy()
    cells["row"] = cells.index.to_numpy()
    counts = np.load(s0 / "counts.npy", mmap_mode="r")
    return cells.reset_index(drop=True), counts


def null_counts(cells, counts, rng):
    """Donor-swapped same-subclass, same-depth-bin counts."""
    dbin = np.digitize(cells.depth, [0.2, 0.4, 0.6, 0.8])
    key = cells.subclass.astype(str) + "|" + dbin.astype(str)
    src = np.empty(len(cells), np.int64)
    for k, idx in cells.groupby(key).groups.items():
        idx = np.asarray(idx)
        don = cells.donor.to_numpy()[idx]
        perm = rng.permutation(len(idx))
        same = don[perm] == don
        for _ in range(5):   # re-draw where same donor
            if not same.any():
                break
            perm[same] = rng.choice(len(idx), same.sum())
            same = don[perm] == don
        src[idx] = idx[perm]
    return np.asarray(counts[cells.row.to_numpy()[src]], dtype=np.float64)


def spill(cells, C, alpha):
    if alpha == 0:
        return C.copy()
    out = (1 - alpha) * C
    for sec, idx in cells.groupby("section").groups.items():
        idx = np.asarray(idx)
        xy = cells.loc[idx, ["x", "y"]].to_numpy()
        t = cKDTree(xy)
        pairs = t.query_pairs(SPILL_R, output_type="ndarray")
        if len(pairs) == 0:
            continue
        d = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        w = np.exp(-d / SPILL_L)
        i = np.concatenate([pairs[:, 0], pairs[:, 1]]); j = np.concatenate([pairs[:, 1], pairs[:, 0]]); ww = np.concatenate([w, w])
        wsum = np.bincount(i, ww, minlength=len(idx))
        contrib = np.zeros((len(idx), C.shape[1]))
        np.add.at(contrib, i, (ww / wsum[i])[:, None] * C[idx][j])
        has = wsum > 0
        out[idx[has]] += alpha * contrib[has]
        out[idx[~has]] = C[idx[~has]]
    return out


def neighbours(cells, subs):
    n = len(cells)
    cnt = np.zeros((n, len(RADII), len(subs)), np.int16)
    dist = np.full((n, len(subs)), 200.0, np.float32)
    dens = np.zeros(n, np.int16)
    code = {s: i for i, s in enumerate(subs)}
    sc = cells.subclass.map(code).to_numpy()
    for sec, idx in cells.groupby("section").groups.items():
        idx = np.asarray(idx)
        xy = cells.loc[idx, ["x", "y"]].to_numpy()
        t = cKDTree(xy)
        dens[idx] = np.array([len(v) - 1 for v in t.query_ball_point(xy, 50)])
        for b, bi in code.items():
            m = sc[idx] == bi
            if not m.any():
                continue
            tb = cKDTree(xy[m])
            dd, _ = tb.query(xy, k=2, distance_upper_bound=200)
            self_b = m
            dist[idx, bi] = np.where(self_b, dd[:, 1], dd[:, 0]).clip(max=200)
            for j, r in enumerate(RADII):
                c = tb.query_ball_point(xy, r, return_length=True)
                cnt[idx, j, bi] = c - self_b
    return cnt, dist, dens


def test_A(a, cells, E, cnt, dist, dens, subs, lfc, gm, gs, genes):
    gidx = {g: i for i, g in enumerate(genes)}
    rows = np.where(cells.subclass.to_numpy() == a)[0]
    dA = cells.donor.to_numpy()[rows]
    base = {}
    for d in np.unique(dA):
        r = rows[dA == d]
        spl = np.asarray(dmatrix("bs(x, df=4) - 1", {"x": cells.depth.to_numpy()[r]}))
        cov = np.column_stack([spl, np.log1p(dens[r]), np.log(np.maximum(E[1][r], 1))])
        base[d] = (r, cov, E[0][r])
    out = []
    for bi, b in enumerate(subs):
        if b == a:
            continue
        mk = prox.markers_for(lfc, b, a, 10)
        mki = [gidx[g] for g in mk]
        is_mk = np.isin(np.arange(len(genes)), mki)
        for j, rad in enumerate(RADII):
            res = {m: ([], []) for m in ("base", "spill")}
            for d, (r, cov, Y) in base.items():
                near = cnt[r, j, bi] > 0
                farm = dist[r, bi] >= FAR
                keep = near | farm
                if near.sum() < 20 or (farm & ~near).sum() < 20:
                    continue
                Xb = np.column_stack([np.ones(keep.sum()), near[keep].astype(float), cov[keep]])
                Yk = Y[keep]
                Z = (Yk[:, mki] - gm[mki]) / gs[mki]
                b1, s1 = prox.ols_many(Xb, Yk)
                b2, s2 = prox.ols_many(np.column_stack([Xb, Z.mean(1)]), Yk)
                for t, g in enumerate(mki):
                    bg, sg = prox.ols_many(np.column_stack([Xb, np.delete(Z, t, axis=1).mean(1)]), Yk[:, [g]])
                    b2[g], s2[g] = bg[0], sg[0]
                res["base"][0].append(b1); res["base"][1].append(s1)
                res["spill"][0].append(b2); res["spill"][1].append(s2)
            if len(res["base"][0]) < 8:
                continue
            for m, (bl, sl) in res.items():
                beta, se = np.array(bl), np.array(sl)
                pooled, pse, _, _ = prox.dersimonian_laird(beta, np.where(se > 0, se, np.nan))
                p = 2 * stats.norm.sf(np.abs(pooled / pse))
                out.append(pd.DataFrame({"A": a, "B": b, "r": rad, "model": m, "gene": genes,
                                         "is_B_marker": is_mk, "effect": pooled, "p": p,
                                         "lfc_B": lfc[b].to_numpy(), "lfc_A": lfc[a].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def main():
    paths, params = load_config()
    loc = local_results("sim")
    s3 = data_path(paths, "stage3")
    lfc = pd.read_csv(s3 / "marker_lfc.csv", index_col=0)
    genes = lfc.index.tolist()
    gm, gs = np.load(s3 / "gene_mean_sd.npy")
    cells, counts = build(paths)
    subs = sorted(cells.subclass.unique())
    print("cells", len(cells), "sections", cells.section.nunique(), flush=True)
    rng = np.random.default_rng(SEED)
    C0 = null_counts(cells, counts, rng)
    # positive control: +30% on one non-marker gene in A cells with B within 30 um
    cnt, dist, dens = neighbours(cells, subs)
    code = {s: i for i, s in enumerate(subs)}
    pc_genes = {}
    for a, b in PC:
        cand = [g for g in genes if g not in prox.markers_for(lfc, b, a, 20) and lfc[a][g] > -0.2 and lfc[b][g] < 0.2]
        g = sorted(cand, key=lambda g: -gm[genes.index(g)])[5]
        pc_genes[(a, b)] = g
        m = (cells.subclass.to_numpy() == a) & (cnt[:, 1, code[b]] > 0)
        C0[m, genes.index(g)] = rng.poisson(C0[m, genes.index(g)] * 1.3)
    summ, allres = {}, []
    for alpha in ALPHAS:
        C = rng.poisson(np.maximum(spill(cells, C0, alpha), 0)).astype(np.float64)
        tot = C.sum(1)
        E = (np.log1p(C / np.maximum(tot, 1)[:, None] * 1000), tot)
        res = Parallel(n_jobs=4)(delayed(test_A)(a, cells, E, cnt, dist, dens, subs, lfc, gm, gs, genes) for a in AS)
        df = pd.concat(res, ignore_index=True)
        df["alpha"] = alpha
        df["q"] = df.groupby("model").p.transform(lambda p: multipletests(p.fillna(1), method="fdr_bh")[1])
        pcmask = np.zeros(len(df), bool)
        for (a, b), g in pc_genes.items():
            pcmask |= (df.A == a).to_numpy() & (df.B == b).to_numpy() & (df.gene == g).to_numpy()
        df["is_pc"] = pcmask
        allres.append(df)
        st = {}
        for m in ("base", "spill"):
            d = df[(df.model == m) & ~df.is_pc]
            sig = d[d.q < 0.05]
            w = d.pivot_table(index=["A", "B", "gene"], columns="r", values=["q", "effect"])
            strict = ((w["q"][30] < 0.05) & (w["q"][50] < 0.05) & (np.sign(w["effect"][30]) == np.sign(w["effect"][50])))
            mk = d.drop_duplicates(["A", "B", "gene"]).set_index(["A", "B", "gene"]).is_B_marker.reindex(strict.index)
            sigsig = [stats.spearmanr(g.effect, g.lfc_B)[0] for _, g in d[d.r == 15].groupby(["A", "B"])]
            pc = df[(df.model == m) & df.is_pc & (df.r == 30)]
            st[m] = {"n_tests": int(len(d)), "false_hits_fdr05": int(len(sig)),
                     "false_hit_rate": float(len(sig) / len(d)),
                     "frac_false_hits_B_markers": float(sig.is_B_marker.mean()) if len(sig) else 0.0,
                     "strict_false_hits": int((strict & ~mk.astype(bool)).sum()),
                     "spill_signature_median_rho_15um": float(np.nanmedian(sigsig)),
                     "pos_control_q_30um": pc.q.tolist()}
        summ[str(alpha)] = st
        print(alpha, json.dumps(st), flush=True)
    pd.concat(allres).to_parquet(data_path(paths, "stage3") / "spillover_sim_all.parquet")
    (loc / "spillover_sim.json").write_text(json.dumps({"pos_control_genes": {f"{a}|{b}": g for (a, b), g in pc_genes.items()},
                                                         "by_alpha": summ}, indent=2))


if __name__ == "__main__":
    main()
