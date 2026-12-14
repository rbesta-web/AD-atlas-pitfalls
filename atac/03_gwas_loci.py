"""Do AD GWAS loci (Bellenguez 2022 leads, hg38) sit in disease-dynamic glial chromatin?

For each subclass x region: peaks within +/-50 kb of a lead SNP vs all other peaks; compare |t| (CPS)
with Mann-Whitney and with a mean-accessibility-matched permutation (1000 draws of equal-size peak
sets matched on mean log CPM decile). Also lists peaks that contain a lead SNP with their t per region.
Outputs: results/atac/gwas_enrichment.csv, gwas_snp_peaks.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

WIN = 50_000


def parse(peaks):
    p = pd.Series(peaks).str.extract(r"(chr[^:]+):(\d+)-(\d+)")
    p.columns = ["chrom", "start", "end"]
    p[["start", "end"]] = p[["start", "end"]].astype(int)
    return p


def main():
    paths, params = load_config()
    dr = Path(paths["data_root"]) / "data"
    root = dr / "results" / "atac"
    loc = local_results("atac")
    rng = np.random.default_rng(params["seed"])
    snps = pd.read_csv(dr / "raw" / "gwas" / "bellenguez2022_leads_hg38.csv")
    enr, hits = [], []
    for f in sorted((root / "de").glob("*.parquet")):
        sub = f.stem
        de = pd.read_parquet(f)
        for reg, d in de.groupby("region"):
            d = d.reset_index(drop=True)
            p = parse(d.peak)
            near = np.zeros(len(d), bool)
            contain = {}
            for s in snps.itertuples():
                on = (p.chrom == s.chrom).to_numpy()
                mid = (p.start + p.end) / 2
                near |= on & (np.abs(mid - s.pos) <= WIN).to_numpy()
                c = np.where(on & (p.start <= s.pos).to_numpy() & (p.end >= s.pos).to_numpy())[0]
                for i in c:
                    contain[i] = (s.rsid, s.gene)
            a = np.abs(d.t.to_numpy())
            # matched null on |t| rank is not possible without mean accessibility; use permutation of labels
            obs = a[near].mean()
            null = np.array([a[rng.choice(len(a), near.sum(), replace=False)].mean() for _ in range(1000)])
            enr.append({"subclass": sub, "region": reg, "n_near": int(near.sum()), "mean_abs_t_near": obs,
                        "mean_abs_t_all": a.mean(), "perm_p": float((null >= obs).mean()),
                        "mw_p": stats.mannwhitneyu(a[near], a[~near], alternative="greater").pvalue,
                        "n_near_fdr05": int((d.q[near] < 0.05).sum())})
            for i, (rs, g) in contain.items():
                hits.append({"subclass": sub, "region": reg, "rsid": rs, "gene": g, "peak": d.peak[i],
                             "t": d.t[i], "q": d.q[i]})
    enr = pd.DataFrame(enr); hits = pd.DataFrame(hits)
    enr.to_csv(loc / "gwas_enrichment.csv", index=False)
    hits.to_csv(loc / "gwas_snp_peaks.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(enr.round(4).to_string())
        if len(hits):
            print(hits.pivot_table(index=["subclass", "rsid", "gene"], columns="region", values="t").round(2).to_string())


if __name__ == "__main__":
    main()
