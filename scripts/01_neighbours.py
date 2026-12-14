"""Stage 1: per-section neighbour counts, nearest distances, local density, and cortical depth.

Outputs (data dir, stage1):
  neighbours_<section>.parquet : per cell, counts of each subclass within each radius
                                 (self excluded), nearest distance to each subclass (um,
                                 capped at 200), total density within 50 um.
  comp100.npy                  : 100 um neighbour composition (fractions) used for depth.
  depth.parquet                : observed + predicted layer and normalised depth per cell.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from common import data_path, load_config, local_results

DMAX = 200.0


def safe(s):
    return s.replace("/", "-").replace(" ", "_")


def section_features(sec, xy, sub_codes, n_sub, radii, ctx):
    t0 = time.time()
    n = len(xy)
    out = {}
    trees = {}
    for b in range(n_sub):
        m = sub_codes == b
        trees[b] = (cKDTree(xy[m]) if m.any() else None, m)
    comp = np.zeros((n, n_sub), np.float32)
    for b, (tb, m) in trees.items():
        for r in radii:
            if tb is None:
                c = np.zeros(n, np.int16)
            else:
                c = tb.query_ball_point(xy, r, return_length=True).astype(np.int16)
                c[m] -= 1  # remove self
            out[f"n{r}_{b}"] = c
        if tb is None:
            out[f"d_{b}"] = np.full(n, DMAX, np.float32)
            continue
        k = 2 if m.sum() > 1 else 1
        d, _ = tb.query(xy, k=k, distance_upper_bound=DMAX)
        if k == 2:
            dd = np.where(m, d[:, 1], d[:, 0])
        else:
            dd = np.where(m, np.inf, d)
        out[f"d_{b}"] = np.minimum(dd, DMAX).astype(np.float32)
        cc = tb.query_ball_point(xy, ctx, return_length=True).astype(np.float32)
        cc[m] -= 1
        comp[:, b] = cc
    tall = cKDTree(xy)
    out["density50"] = (tall.query_ball_point(xy, 50, return_length=True) - 1).astype(np.int16)
    tot = comp.sum(1, keepdims=True)
    compf = comp / np.maximum(tot, 1)
    return sec, pd.DataFrame(out), compf, tot[:, 0], time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--one", action="store_true", help="time one section only")
    args = p.parse_args()
    paths, params = load_config()
    P1 = params["stage1"]
    out = data_path(paths, "stage1", mkdir=True)
    cells = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet")
    subs = sorted(cells["subclass"].unique())
    code = {s: i for i, s in enumerate(subs)}
    sub_codes = cells["subclass"].map(code).to_numpy()
    xy = cells[["x", "y"]].to_numpy(np.float64)
    radii = P1["radii_um"]
    ctx = P1["depth_context_um"]
    pd.DataFrame({"code": range(len(subs)), "subclass": subs}).to_csv(out / "subclass_codes.csv", index=False)

    groups = cells.groupby("section").indices
    secs = list(groups)
    if args.one:
        s = max(secs, key=lambda k: len(groups[k]))
        i = groups[s]
        _, df, _, _, dt = section_features(s, xy[i], sub_codes[i], len(subs), radii, ctx)
        tr = cKDTree(xy[i])
        nn = tr.query(xy[i], k=2)[0][:, 1]
        print(f"{s}: {len(i)} cells, {dt:.1f}s; median NN distance {np.median(nn):.2f} (units of x/y)")
        return

    t0 = time.time()
    res = Parallel(n_jobs=params["n_jobs"])(
        delayed(section_features)(s, xy[groups[s]], sub_codes[groups[s]], len(subs), radii, ctx) for s in secs)
    comp = np.zeros((len(cells), len(subs)), np.float32)
    ctx_tot = np.zeros(len(cells), np.float32)
    timing = {}
    for s, df, compf, tot, dt in res:
        i = groups[s]
        df.insert(0, "row", i)
        df.to_parquet(out / f"neighbours_{safe(s)}.parquet")
        comp[i] = compf
        ctx_tot[i] = tot
        timing[s] = dt
    np.save(out / "comp100.npy", comp)
    print(f"neighbour features: {time.time()-t0:.0f}s total")

    # depth classifier from 100 um composition + context density
    F = np.column_stack([comp, ctx_tot])
    lab = cells["layer"].replace("", np.nan).to_numpy(dtype=object)
    has = pd.notna(lab)
    lab = np.where(has, lab, "NA").astype(str)
    dn = cells["depth_norm"].to_numpy()
    has &= np.isfinite(dn)
    donors = cells["donor"].to_numpy()
    rng = np.random.default_rng(params["seed"])
    lodo = []
    for dnr in np.unique(donors[has]):
        tr = has & (donors != dnr)
        te = has & (donors == dnr)
        tri = np.where(tr)[0]
        if len(tri) > 150000:
            tri = rng.choice(tri, 150000, replace=False)
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(F[tri], lab[tri])
        reg = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(F[tri], dn[tri])
        pl = clf.predict(F[te])
        pdn = reg.predict(F[te])
        lodo.append({"donor": dnr, "n": int(te.sum()), "layer_acc": float((pl == lab[te]).mean()),
                     "layer_within1": float(np.mean(np.abs(lay_num(pl) - lay_num(lab[te])) <= 1)),
                     "depth_mae": float(np.mean(np.abs(pdn - dn[te]))),
                     "depth_r": float(np.corrcoef(pdn, dn[te])[0, 1])})
        print(lodo[-1])
    lodo = pd.DataFrame(lodo)
    tri = np.where(has)[0]
    if len(tri) > 200000:
        tri = rng.choice(tri, 200000, replace=False)
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(F[tri], lab[tri])
    reg = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(F[tri], dn[tri])
    depth = pd.DataFrame({
        "layer_obs": lab, "layer_pred": clf.predict(F), "depth_norm_obs": dn,
        "depth_norm_pred": np.clip(reg.predict(F), 0, 1.2), "ctx100_n": ctx_tot})
    depth["layer"] = np.where(has, depth["layer_obs"], depth["layer_pred"])
    depth["depth_norm"] = np.where(np.isfinite(dn), dn, depth["depth_norm_pred"])
    depth.to_parquet(out / "depth.parquet")

    loc = local_results("stage1")
    lodo.to_csv(loc / "depth_lodo.csv", index=False)
    summ = {"layer_acc_mean": lodo["layer_acc"].mean(), "layer_within1_mean": lodo["layer_within1"].mean(),
            "depth_mae_mean": lodo["depth_mae"].mean(), "depth_r_mean": lodo["depth_r"].mean(),
            "section_seconds_max": max(timing.values()), "section_seconds_sum": sum(timing.values())}
    (loc / "stage1_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


ORDER = {"L1": 1, "L2/3": 2, "L4": 3, "L5": 4, "L6": 5, "WM": 6}


def lay_num(a):
    return np.array([ORDER.get(str(x), np.nan) for x in a], float)


if __name__ == "__main__":
    main()
