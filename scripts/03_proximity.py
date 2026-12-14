"""Stage 3 (no-clock fallback): proximity effects of neighbour type B on gene expression of type A.

The protocol's clock-based response (RP) is replaced, after the NO-GO gate, by the expression of
each of the 140 genes (log1p counts per 1,000).

For each scored subclass A, neighbour subclass B and radius r:
  near = at least one B cell within r um; far = no B cell within `far_um` (cells in between dropped).
  Within each donor:  expr_g ~ near + depth B-spline + log(density50 + 1) + log(total_counts) + section
  ("base" model), and the same plus a spillover score = mean standardised expression in the A cell
  of the top-k markers of B that are not markers of A ("spill" model).
  Per-gene donor estimates are combined by DerSimonian-Laird random-effects meta-analysis.
  Per-donor effects are regressed on donor CPS (inverse-variance weighted) to test growth with disease.
Outputs (stage3 data dir): effects_<A>.parquet (one row per B, r, model, gene) and
results/stage3/effects_summary.csv.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from patsy import dmatrix
from scipy import stats

from common import data_path, load_config, local_results

MIN_GROUP = 20


def safe(s):
    return s.replace("/", "-").replace(" ", "_")


# ---------------------------------------------------------------- preparation
def prepare(paths, params):
    """Concatenate per-section neighbour tables into memmap-able arrays; compute B markers."""
    s1 = data_path(paths, "stage1")
    s3 = data_path(paths, "stage3", mkdir=True)
    codes = pd.read_csv(s1 / "subclass_codes.csv")
    nsub = len(codes)
    radii = params["stage1"]["radii_um"]
    cells = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet")
    n = len(cells)
    cnt = np.zeros((n, len(radii), nsub), np.int16)
    dist = np.zeros((n, nsub), np.float32)
    dens = np.zeros(n, np.int16)
    for f in sorted(s1.glob("neighbours_*.parquet")):
        df = pd.read_parquet(f)
        r = df["row"].to_numpy()
        for j, rad in enumerate(radii):
            cnt[r, j, :] = df[[f"n{rad}_{b}" for b in range(nsub)]].to_numpy()
        dist[r] = df[[f"d_{b}" for b in range(nsub)]].to_numpy()
        dens[r] = df["density50"].to_numpy()
    np.save(s3 / "nbr_counts.npy", cnt)
    np.save(s3 / "nbr_dist.npy", dist)
    np.save(s3 / "density50.npy", dens)

    # markers: per subclass, genes ranked by mean log-expression difference vs all other cells
    expr = np.load(data_path(paths, "stage0") / "lognorm.npy", mmap_mode="r")
    genes = pd.read_csv(data_path(paths, "stage0") / "genes.csv")["gene"].tolist()
    rng = np.random.default_rng(params["seed"])
    sub = cells["subclass"].to_numpy()
    take = np.sort(rng.choice(n, min(n, 400000), replace=False))
    E = np.asarray(expr[take])
    s = sub[take]
    means = pd.DataFrame(E, columns=genes).groupby(s).mean()
    counts = pd.Series(s).value_counts()
    tot = (means.mul(counts, axis=0)).sum() / counts.sum()
    lfc = {}
    for b in means.index:
        rest = (tot * counts.sum() - means.loc[b] * counts[b]) / (counts.sum() - counts[b])
        lfc[b] = means.loc[b] - rest
    lfc = pd.DataFrame(lfc)  # genes x subclass
    lfc.to_csv(s3 / "marker_lfc.csv")
    gm = E.mean(0)
    gs = E.std(0)
    gs[gs == 0] = 1
    np.save(s3 / "gene_mean_sd.npy", np.vstack([gm, gs]))
    print("prepared neighbour arrays and markers")


def markers_for(lfc, b, a, k):
    """Top-k genes of B by lfc that are not among A's top-2k markers."""
    a_top = set(lfc[a].sort_values(ascending=False).index[: 2 * k])
    order = [g for g in lfc[b].sort_values(ascending=False).index if g not in a_top]
    return order[:k]


# ---------------------------------------------------------------- modelling
def ols_many(X, Y):
    """OLS of every column of Y on X; return coef and SE of column 1 (near)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ (X.T @ Y)
    resid = Y - X @ B
    dof = X.shape[0] - np.linalg.matrix_rank(X)
    s2 = (resid ** 2).sum(0) / max(dof, 1)
    se = np.sqrt(s2 * XtX_inv[1, 1])
    return B[1], se


def dersimonian_laird(beta, se):
    """beta, se: donors x genes (nan = missing). Return pooled, se, tau2, k."""
    good = np.isfinite(beta) & np.isfinite(se)
    w = np.where(good, 1 / np.where(good, se, 1) ** 2, 0)
    b = np.where(good, beta, 0)
    k = (w > 0).sum(0)
    sw = w.sum(0)
    fixed = (w * b).sum(0) / np.where(sw > 0, sw, np.nan)
    Q = (w * (b - fixed) ** 2).sum(0)
    c = sw - (w ** 2).sum(0) / np.where(sw > 0, sw, np.nan)
    tau2 = np.maximum(0, (Q - (k - 1)) / np.where(c > 0, c, np.nan))
    wr = np.where(w > 0, 1 / (1 / np.where(w > 0, w, 1) + tau2), 0)
    pooled = (wr * b).sum(0) / wr.sum(0)
    pse = np.sqrt(1 / wr.sum(0))
    return pooled, pse, tau2, k


def cps_trend(beta, se, cps):
    """Inverse-variance weighted slope of per-donor effect on CPS, per gene; plus Spearman."""
    out_s, out_p, out_rho = [], [], []
    for g in range(beta.shape[1]):
        ok = np.isfinite(beta[:, g]) & np.isfinite(se[:, g])
        if ok.sum() < 8:
            out_s.append(np.nan); out_p.append(np.nan); out_rho.append(np.nan)
            continue
        x, y, w = cps[ok], beta[ok, g], 1 / se[ok, g] ** 2
        X = np.column_stack([np.ones_like(x), x])
        W = np.diag(w)
        try:
            cov = np.linalg.pinv(X.T @ W @ X)
        except np.linalg.LinAlgError:
            out_s.append(np.nan); out_p.append(np.nan); out_rho.append(np.nan)
            continue
        bb = cov @ X.T @ W @ y
        res = y - X @ bb
        phi = (w * res ** 2).sum() / (len(y) - 2)  # over-dispersion (quasi)
        se_s = np.sqrt(cov[1, 1] * max(phi, 1))
        t = bb[1] / se_s
        out_s.append(bb[1]); out_p.append(2 * stats.t.sf(abs(t), len(y) - 2))
        out_rho.append(stats.spearmanr(x, y)[0])
    return np.array(out_s), np.array(out_p), np.array(out_rho)


def run_A(a, paths, params, sub_codes, donors_cps, only_B=None):
    t0 = time.time()
    s3 = data_path(paths, "stage3")
    cells = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet",
                            columns=["donor", "section", "subclass", "total_counts"])
    depth = pd.read_parquet(data_path(paths, "stage1") / "depth.parquet", columns=["depth_norm"])["depth_norm"].to_numpy()
    expr = np.load(data_path(paths, "stage0") / "lognorm.npy", mmap_mode="r")
    cnt = np.load(s3 / "nbr_counts.npy", mmap_mode="r")
    dist = np.load(s3 / "nbr_dist.npy", mmap_mode="r")
    dens = np.load(s3 / "density50.npy", mmap_mode="r")
    gm, gs = np.load(s3 / "gene_mean_sd.npy")
    lfc = pd.read_csv(s3 / "marker_lfc.csv", index_col=0)
    genes = lfc.index.tolist()
    gidx = {g: i for i, g in enumerate(genes)}
    radii = params["stage1"]["radii_um"]
    far = params["stage1"]["far_um"]
    k = params["stage3"]["spillover_top_markers"]
    df_spl = params["stage3"]["depth_spline_df"]
    excl = set(params["stage0"]["exclude_donors"])

    rowsA = np.where((cells["subclass"].to_numpy() == a) & ~cells["donor"].isin(excl).to_numpy())[0]
    dA = cells["donor"].to_numpy()[rowsA]
    donors = sorted(np.unique(dA))
    # per-donor base pieces
    base = {}
    for d in donors:
        r = rowsA[dA == d]
        sec = cells["section"].to_numpy()[r]
        dep = np.clip(depth[r], 0, 1.2)
        spl = np.asarray(dmatrix(f"bs(x, df={df_spl}) - 1", {"x": dep}))
        secd = pd.get_dummies(sec, drop_first=True).to_numpy(float)
        cov = np.column_stack([spl, np.log1p(dens[r]), np.log(cells["total_counts"].to_numpy()[r])] +
                              ([secd] if secd.size else []))
        base[d] = (r, cov, np.asarray(expr[r], dtype=np.float64))
    out = []
    Bs = only_B if only_B else list(sub_codes)
    for b in Bs:
        bc = sub_codes[b]
        mk = markers_for(lfc, b, a, k)
        mki = [gidx[g] for g in mk]
        is_mk = np.isin(np.arange(len(genes)), mki)
        for j, rad in enumerate(radii):
            res = {m: ([], []) for m in ("base", "spill")}
            used, nn, nf = [], [], []
            for d in donors:
                r, cov, Y = base[d]
                near = cnt[r, j, bc] > 0
                farm = dist[r, bc] >= far
                keep = near | farm
                if near.sum() < MIN_GROUP or (farm & ~near).sum() < MIN_GROUP:
                    continue
                Xb = np.column_stack([np.ones(keep.sum()), near[keep].astype(float), cov[keep]])
                Yk = Y[keep]
                Z = (Yk[:, mki] - gm[mki]) / gs[mki]
                spill = Z.mean(1)
                b1, s1 = ols_many(Xb, Yk)
                b2, s2 = ols_many(np.column_stack([Xb, spill]), Yk)
                # for B-marker genes, the spillover score must not contain the gene itself
                for t, g in enumerate(mki):
                    sp_g = np.delete(Z, t, axis=1).mean(1)
                    bg, sg = ols_many(np.column_stack([Xb, sp_g]), Yk[:, [g]])
                    b2[g], s2[g] = bg[0], sg[0]
                res["base"][0].append(b1); res["base"][1].append(s1)
                res["spill"][0].append(b2); res["spill"][1].append(s2)
                used.append(d); nn.append(int(near[keep].sum())); nf.append(int((~near[keep]).sum()))
            if len(used) < 8:
                continue
            cps = np.array([donors_cps[d] for d in used])
            for m, (bl, sl) in res.items():
                beta, se = np.array(bl), np.array(sl)
                se = np.where(se > 0, se, np.nan)
                pooled, pse, tau2, kk = dersimonian_laird(beta, se)
                z = pooled / pse
                p = 2 * stats.norm.sf(np.abs(z))
                slope, p_slope, rho = cps_trend(beta, se, cps)
                sign_agree = (np.sign(beta) == np.sign(pooled)).mean(0)
                out.append(pd.DataFrame({
                    "A": a, "B": b, "r": rad, "model": m, "gene": genes, "is_B_marker": is_mk,
                    "effect": pooled, "se": pse, "z": z, "p": p, "tau2": tau2, "k_donors": kk,
                    "frac_donors_same_sign": sign_agree, "cps_slope": slope, "cps_slope_p": p_slope,
                    "cps_spearman": rho, "median_n_near": np.median(nn), "median_n_far": np.median(nf)}))
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if not only_B:
        df.to_parquet(s3 / f"effects_{safe(a)}.parquet")
    return a, df, time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--A", nargs="*")
    p.add_argument("--B", nargs="*")
    args = p.parse_args()
    paths, params = load_config()
    s3 = data_path(paths, "stage3", mkdir=True)
    if args.prepare or not (s3 / "nbr_counts.npy").exists():
        prepare(paths, params)
    codes = pd.read_csv(data_path(paths, "stage1") / "subclass_codes.csv")
    sub_codes = dict(zip(codes["subclass"], codes["code"]))
    donors = pd.read_csv(data_path(paths, "stage0") / "donors.csv")
    donors_cps = dict(zip(donors["donor"], donors["cps"]))
    elig = pd.read_csv(data_path(paths, "stage0") / "eligible_subclasses.csv", index_col=0)
    As = args.A or elig.index[elig["eligible"]].tolist()
    if not args.B:
        As = [a for a in As if not (s3 / f"effects_{safe(a)}.parquet").exists()]

    if args.B:  # quick test mode, nothing written
        for a in As:
            _, df, dt = run_A(a, paths, params, sub_codes, donors_cps, only_B=args.B)
            print(f"{a}: {dt:.1f}s")
            print(df[df.model == "base"].sort_values("p").head(10)[["A", "B", "r", "gene", "is_B_marker", "effect", "p", "cps_spearman"]].to_string())
            print(df[df.model == "spill"].sort_values("p").head(10)[["A", "B", "r", "gene", "is_B_marker", "effect", "p", "cps_spearman"]].to_string())
        return

    res = Parallel(n_jobs=params["n_jobs"], verbose=5)(
        delayed(run_A)(a, paths, params, sub_codes, donors_cps) for a in As)
    print(json.dumps({a: round(dt) for a, _, dt in res}))


if __name__ == "__main__":
    main()

