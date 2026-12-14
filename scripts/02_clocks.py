"""Stage 2: per-subclass progression clocks (elastic net on pseudo-cells, leave one donor out).

For each eligible subclass:
  pseudo-cells = mean log-normalised expression of `pseudocell_size` random cells of that
  subclass from one section, `pseudocell_draws` draws per section (sections with fewer
  cells than the pseudo-cell size are skipped).
  Leave-one-donor-out: ElasticNetCV (inner GroupKFold over training donors) predicts donor CPS.
  Accuracy: Spearman and MAE of each held-out donor's median predicted CPS vs true CPS.
  Null: `n_shuffles` permutations of donor CPS; to keep this CPU-feasible each shuffle
  refits plain ElasticNet with the (alpha, l1_ratio) chosen on the real data for that fold.
  Single cells of each held-out donor are scored with that fold's model; RP = score minus
  the donor's median score for that subclass.
Outputs: stage2/clock_accuracy.csv, stage2/donor_preds.csv, stage2/scores_<subclass>.parquet,
         stage2/coefs_<subclass>.csv
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import GroupKFold

from common import data_path, load_config, load_stage0, local_results

warnings.filterwarnings("ignore", category=ConvergenceWarning)
L1_RATIOS = [0.1, 0.5, 0.9]


def safe(s):
    return s.replace("/", "-").replace(" ", "_")


def make_pseudocells(rows_by_section, expr, size, draws, rng):
    Xs, secs = [], []
    for sec, rows in rows_by_section.items():
        if len(rows) < size:
            continue
        idx = np.stack([rng.choice(rows, size, replace=False) for _ in range(draws)])
        Xs.append(expr[idx.ravel()].reshape(draws, size, -1).mean(1))
        secs += [sec] * draws
    return np.vstack(Xs).astype(np.float32), np.array(secs)


def standardise(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others], (mu, sd)


def fit_fold(X, y, groups, test_donor, seed):
    tr = groups != test_donor
    (Xtr,), _ = standardise(X[tr])
    ntr = len(np.unique(groups[tr]))
    cv = list(GroupKFold(n_splits=min(5, ntr)).split(Xtr, y[tr], groups[tr]))
    m = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=40, cv=cv, max_iter=5000, n_jobs=1, random_state=seed)
    m.fit(Xtr, y[tr])
    return m.alpha_, m.l1_ratio_


def lodo_predict(X, y, groups, donors, hp, seed):
    """Fit one model per held-out donor with fixed hyper-parameters; return dict donor -> (model, mu, sd)."""
    models = {}
    for d in donors:
        tr = groups != d
        (Xtr,), (mu, sd) = standardise(X[tr])
        a, l1 = hp[d]
        m = ElasticNet(alpha=a, l1_ratio=l1, max_iter=5000, random_state=seed).fit(Xtr, y[tr])
        models[d] = (m, mu, sd)
    return models


def donor_medians(X, groups, models):
    out = {}
    for d, (m, mu, sd) in models.items():
        te = groups == d
        out[d] = float(np.median(m.predict((X[te] - mu) / sd)))
    return out


def accuracy(med, cps):
    ds = sorted(med)
    p = np.array([med[d] for d in ds])
    t = np.array([cps[d] for d in ds])
    return spearmanr(p, t)[0], float(np.mean(np.abs(p - t)))


def null_one(X, groups, donors, hp, cps, seed):
    rng = np.random.default_rng(seed)
    perm = dict(zip(donors, rng.permutation([cps[d] for d in donors])))
    y = np.array([perm[g] for g in groups])
    models = lodo_predict(X, y, groups, donors, hp, seed)
    med = donor_medians(X, groups, models)
    return accuracy(med, perm)[0]


def run_subclass(sub, cells, expr, cps, P2, seed, n_jobs, n_shuffles, out):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cs = cells[cells["subclass"] == sub]
    rows_by_section = cs.groupby("section").indices
    rows_by_section = {k: cs.index.to_numpy()[v] for k, v in rows_by_section.items()}
    X, secs = make_pseudocells(rows_by_section, expr, P2["pseudocell_size"], P2["pseudocell_draws"], rng)
    sec2donor = cells.drop_duplicates("section").set_index("section")["donor"]
    groups = sec2donor.loc[secs].to_numpy()
    y = np.array([cps[g] for g in groups])
    donors = sorted(np.unique(groups))

    hps = Parallel(n_jobs=n_jobs)(delayed(fit_fold)(X, y, groups, d, seed) for d in donors)
    hp = dict(zip(donors, hps))
    models = lodo_predict(X, y, groups, donors, hp, seed)
    med = donor_medians(X, groups, models)
    rho, mae = accuracy(med, cps)

    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(null_one)(X, groups, donors, hp, cps, seed + 1 + i) for i in range(n_shuffles)))
    p_null = float((1 + np.sum(null >= rho)) / (1 + len(null)))

    # score single cells of each held-out donor
    parts = []
    for d, (m, mu, sd) in models.items():
        r = cs.index.to_numpy()[cs["donor"].to_numpy() == d]
        if len(r) == 0:
            continue
        s = m.predict((np.asarray(expr[r]) - mu) / sd).astype(np.float32)
        parts.append(pd.DataFrame({"row": r, "donor": d, "score": s, "rp": s - np.median(s)}))
    sc = pd.concat(parts, ignore_index=True)
    sc.to_parquet(out / f"scores_{safe(sub)}.parquet")

    # full-data model coefficients (for interpretation)
    (Xs,), _ = standardise(X)
    a = np.median([h[0] for h in hps]); l1 = pd.Series([h[1] for h in hps]).mode()[0]
    full = ElasticNet(alpha=a, l1_ratio=l1, max_iter=5000).fit(Xs, y)

    dp = pd.DataFrame({"subclass": sub, "donor": list(med), "pred_median": list(med.values()),
                       "cps": [cps[d] for d in med]})
    row = {"subclass": sub, "n_cells": len(cs), "n_pseudocells": len(X), "n_donors": len(donors),
           "spearman": rho, "mae": mae, "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
           "p_shuffle": p_null, "n_nonzero_coef": int((full.coef_ != 0).sum()),
           "alpha_median": a, "l1_ratio_mode": l1, "seconds": time.time() - t0}
    row["passes"] = bool(rho >= P2["min_spearman"] and p_null < 0.05)
    return row, dp, full.coef_


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--subclasses", nargs="*", help="limit to these subclasses")
    p.add_argument("--n-shuffles", type=int, default=None)
    args = p.parse_args()
    paths, params = load_config()
    P2 = params["stage2"]
    out = data_path(paths, "stage2", mkdir=True)
    cells, expr, genes = load_stage0(paths)
    expr = np.asarray(expr)  # ~0.9 GB in memory
    excl = set(params["stage0"]["exclude_donors"])
    donors = pd.read_csv(data_path(paths, "stage0") / "donors.csv")
    cps = dict(zip(donors["donor"], donors["cps"]))
    elig = pd.read_csv(data_path(paths, "stage0") / "eligible_subclasses.csv", index_col=0)
    subs = args.subclasses or elig.index[elig["eligible"]].tolist()
    cells = cells[~cells["donor"].isin(excl)]
    n_sh = args.n_shuffles if args.n_shuffles is not None else P2["n_shuffles"]

    loc = local_results("stage2")
    acc_file = loc / "clock_accuracy.csv"
    prev = pd.read_csv(acc_file) if acc_file.exists() else pd.DataFrame()
    rows, dps, coefs = [], [], {}
    for sub in subs:
        row, dp, coef = run_subclass(sub, cells, expr, cps, P2, params["seed"], params["n_jobs"], n_sh, out)
        row["n_shuffles"] = n_sh
        print(json.dumps(row))
        rows.append(row); dps.append(dp); coefs[sub] = coef
        pd.DataFrame({"gene": genes, "coef": coef}).to_csv(out / f"coefs_{safe(sub)}.csv", index=False)
        acc = pd.concat([prev[~prev.get("subclass", pd.Series(dtype=str)).isin([r["subclass"] for r in rows])]
                         if len(prev) else prev, pd.DataFrame(rows)], ignore_index=True)
        acc.sort_values("spearman", ascending=False).to_csv(acc_file, index=False)
        dpf = loc / "donor_preds.csv"
        old = pd.read_csv(dpf) if dpf.exists() else pd.DataFrame(columns=["subclass"])
        pd.concat([old[old["subclass"] != sub], dp]).to_csv(dpf, index=False)
    pd.DataFrame(coefs, index=genes).to_csv(loc / f"coefs_{'_'.join(map(safe, subs)) if args.subclasses else 'all'}.csv")


if __name__ == "__main__":
    main()
