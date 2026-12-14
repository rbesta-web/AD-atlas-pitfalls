"""Independent replication on Leng et al. 2021 (GSE147528): same 10 donors, EC and SFG, Braak 0/2/6.

1. Read raw 10x v2 h5 matrices; keep nuclei with >= 500 UMIs and >= 300 genes (and drop the top 1%
   UMI tail per sample as likely doublets). Label broad cell types by marker-score argmax.
2. Pseudobulk donor x region x cell type: log CPM of genes with CPM >= 10 in most samples.
3. Shared-donor test. For cell types present in both regions, per-gene t statistics for Braak.
   Null A ("same donors"): ONE permutation of Braak across donors applied in both regions.
   Null B ("independent"): separate permutations per region.
   The difference between A and B is what shared donors alone produce.
4. RNA yield: UMIs per nucleus vs Braak per region x cell type; number of nominal hits with and
   without the yield covariate.
Outputs results/replication/leng_*.csv / .json.
"""
import gzip
import itertools
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "package" / "src"))
from adpitfalls._stats import bh, ols_t  # noqa: E402

import yaml  # noqa: E402
_ROOT = Path(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "paths.yaml", encoding="utf-8"))["data_root"])
RAW = _ROOT / "data" / "raw" / "leng2021"
OUT = Path(__file__).resolve().parents[1] / "results" / "replication"
OUT.mkdir(parents=True, exist_ok=True)
MARKERS = {"Exc": ["SLC17A7", "SATB2", "RORB", "CAMK2A"], "Inh": ["GAD1", "GAD2", "SLC32A1"],
           "Astro": ["AQP4", "GFAP", "SLC1A2", "ALDH1L1"], "Oligo": ["MOBP", "PLP1", "MBP", "ST18"],
           "OPC": ["PDGFRA", "VCAN", "OLIG1"], "Micro": ["CSF1R", "P2RY12", "CX3CR1", "C3"],
           "Endo": ["CLDN5", "FLT1"]}
N_PERM, SEED = 2000, 11


def meta():
    rows = {}
    for l in gzip.open(RAW / "matrix.txt.gz", "rt"):
        if l.startswith("!Sample_title"):
            rows["title"] = [x.strip('"\n') for x in l.split("\t")[1:]]
        if l.startswith("!Sample_characteristics_ch1"):
            v = [x.strip('"\n') for x in l.split("\t")[1:]]
            rows[v[0].split(":")[0]] = [x.split(": ", 1)[1] for x in v]
    m = pd.DataFrame(rows)
    m["region"] = m.title.str.extract(r"^(EC|SFG)")[0]
    m["donor"] = m["donor id"].astype(int)
    m["braak"] = m[[c for c in m if c.startswith("braak")][0]].astype(int)
    m["age"] = m["age (years)"].astype(float)
    return m


def read10x(f):
    with h5py.File(f, "r") as h:
        g = h[list(h.keys())[0]]
        X = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
        genes = [x.decode() for x in g["gene_names"][:]]
    return X.T.tocsr(), genes  # cells x genes


def main():
    m = meta()
    files = {f.name.split("_")[1]: f for f in RAW.glob("GSM*_h5.h5")}
    pb, info, genes0 = {}, [], None
    for _, s in m.iterrows():
        X, genes = read10x(files[s.title])
        genes0 = genes0 or genes
        umi = np.asarray(X.sum(1)).ravel()
        ng = np.asarray((X > 0).sum(1)).ravel()
        keep = (umi >= 500) & (ng >= 300)
        keep &= umi <= np.quantile(umi[keep], 0.99)
        X = X[keep]; umi = umi[keep]
        gi = {g: i for i, g in enumerate(genes)}
        L = X.multiply(1e4 / umi[:, None]).log1p().tocsc()
        sc = np.column_stack([np.asarray(L[:, [gi[g] for g in v if g in gi]].mean(1)).ravel() for v in MARKERS.values()])
        sc = (sc - sc.mean(0)) / sc.std(0)
        lab = np.array(list(MARKERS))[sc.argmax(1)]
        for ct in MARKERS:
            w = lab == ct
            if w.sum() < 30:
                continue
            pb[(s.donor, s.region, ct)] = np.asarray(X[w].sum(0)).ravel()
            info.append({"donor": s.donor, "region": s.region, "celltype": ct, "braak": s.braak, "age": s.age,
                         "batch": s.batch, "n_nuclei": int(w.sum()), "umis": float(umi[w].sum())})
        print(s.title, keep.sum(), pd.Series(lab).value_counts().to_dict(), flush=True)
    info = pd.DataFrame(info)
    info["umi_per_nucleus"] = info.umis / info.n_nuclei
    info.to_csv(OUT / "leng_pseudobulk_samples.csv", index=False)

    rng = np.random.default_rng(SEED)
    donors = sorted(m.donor.unique())
    braak = m.drop_duplicates("donor").set_index("donor").braak.loc[donors].to_numpy(float)
    perms_same = [rng.permutation(len(donors)) for _ in range(N_PERM)]
    res, yres = [], []
    for ct in MARKERS:
        sub = info[info.celltype == ct]
        both = sorted(set(sub[sub.region == "EC"].donor) & set(sub[sub.region == "SFG"].donor))
        Ys = {}
        for r in ("EC", "SFG"):
            C = np.array([pb[(d, r, ct)] for d in both])
            cpm = C / C.sum(1, keepdims=True) * 1e6
            Ys[r] = cpm
        okg = ((Ys["EC"] >= 10).mean(0) > 0.7) & ((Ys["SFG"] >= 10).mean(0) > 0.7)
        Ys = {r: np.log2(v[:, okg] + 1) for r, v in Ys.items()}
        if len(both) < 8:
            continue
        x = pd.Series(braak, index=donors).loc[both].to_numpy()
        idx = [donors.index(d) for d in both]

        def stat(xe, xs):
            _, _, te, pe = ols_t(Ys["EC"], xe)
            _, _, ts, ps = ols_t(Ys["SFG"], xs)
            top = np.argsort(pe)[: max(1, int(0.01 * len(pe)))]
            share = np.mean((np.sign(ts[top]) == np.sign(te[top])) & (ps[top] < 0.05))
            return stats.spearmanr(te, ts)[0], share

        obs = stat(x, x)
        # restrict permutations to donors present
        nullA, nullB = [], []
        for p in perms_same[:N_PERM]:
            xp = braak[p][idx]
            nullA.append(stat(xp, xp))
            nullB.append(stat(xp, braak[rng.permutation(len(donors))][idx]))
        nA, nB = np.array(nullA), np.array(nullB)
        res.append({"celltype": ct, "n_donors": len(both), "n_genes": int(okg.sum()),
                    "obs_t_corr": obs[0], "obs_shared": obs[1],
                    "nullSame_t_corr_median": float(np.median(nA[:, 0])), "nullSame_t_corr_95": float(np.quantile(nA[:, 0], 0.95)),
                    "nullIndep_t_corr_median": float(np.median(nB[:, 0])), "nullIndep_t_corr_95": float(np.quantile(nB[:, 0], 0.95)),
                    "nullSame_shared_median": float(np.median(nA[:, 1])), "nullIndep_shared_median": float(np.median(nB[:, 1])),
                    "p_obs_vs_nullSame": float((nA[:, 0] >= obs[0]).mean()),
                    "p_obs_vs_nullIndep": float((nB[:, 0] >= obs[0]).mean())})
        # yield
        for r in ("EC", "SFG"):
            s2 = sub[(sub.region == r) & sub.donor.isin(both)].set_index("donor").loc[both]
            y = np.log(s2.umi_per_nucleus.to_numpy())
            p0 = ols_t(Ys[r], x)[3]; p1 = ols_t(Ys[r], x, y[:, None])[3]
            yres.append({"celltype": ct, "region": r, "rho_yield_braak": stats.spearmanr(y, x)[0],
                         "nominal_hits_unadj": int((p0 < 0.01).sum()), "nominal_hits_adj": int((p1 < 0.01).sum()),
                         "fdr_hits_unadj": int((bh(p0) < 0.05).sum()), "fdr_hits_adj": int((bh(p1) < 0.05).sum())})
    r = pd.DataFrame(res); y = pd.DataFrame(yres)
    r.to_csv(OUT / "leng_shared_donor.csv", index=False); y.to_csv(OUT / "leng_yield.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(r.round(3).to_string()); print(y.round(3).to_string())


if __name__ == "__main__":
    main()
