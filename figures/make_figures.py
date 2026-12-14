"""Publication figures for the rigour paper. Reads finished results only; rerun after new results.

Colour key used throughout: standard / uncorrected analysis = orange, corrected = blue,
expected-under-null reference = grey dashed line.
Outputs figures/fig1..fig4 as PNG (300 dpi) and PDF.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "figures"
STD, COR, REF, INK, INK2 = "#f47230", "#257de0", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans", "legend.frameon": False,
                     "pdf.fonttype": 42})


def tag(ax, s):
    ax._tag = s  # letter is merged into the title in save() so it never collides with the y-label


def save(fig, name):
    for ax in fig.axes:
        if getattr(ax, "_tag", None):
            ax.set_title(r"$\bf{" + ax._tag + "}$   " + ax.get_title("left"), loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def bars(ax, labels, a, b, la="Standard", lb="Corrected", ylabel="", ref=None, fmt="{:.0f}"):
    x = np.arange(len(labels)); w = 0.36
    ax.bar(x - w / 2 - 0.01, a, w, color=STD, label=la)
    ax.bar(x + w / 2 + 0.01, b, w, color=COR, label=lb)
    for xi, v in zip(x - w / 2, a):
        ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK)
    for xi, v in zip(x + w / 2, b):
        ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK)
    if ref is not None:
        ax.axhline(ref, color=REF, ls="--", lw=1)
    ax.set_xticks(x, labels); ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=7)


# ------------------------------------------------------------------ Fig 1: spillover
def fig1():
    sim = json.loads((R / "sim" / "spillover_sim.json").read_text())["by_alpha"]
    al = sorted(sim, key=float)
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.6))
    ax = axs[0]; tag(ax, "a")
    xa = [float(a) * 100 for a in al]
    ax.plot(xa, [sim[a]["base"]["false_hits_fdr05"] for a in al], "-o", color=STD, lw=2, ms=4, label="Standard model")
    ax.plot(xa, [sim[a]["spill"]["false_hits_fdr05"] for a in al], "-o", color=COR, lw=2, ms=4, label="+ spillover covariate")
    ax.set_xlabel("Transcript leakage between neighbours (%)"); ax.set_ylabel("False neighbour effects (FDR < 0.05)")
    ax.set_title("Simulation", loc="left"); ax.legend(fontsize=7, loc="upper left")
    ax = axs[1]; tag(ax, "b")
    ax.plot(xa, [sim[a]["base"]["spill_signature_median_rho_15um"] for a in al], "-o", color=INK2, lw=2, ms=4)
    ax.axhspan(0.42, 0.49, color=STD, alpha=0.15, lw=0)
    ax.text(7, 0.455, "observed, real MERFISH (0.46)", fontsize=7, color=INK, va="center")
    ax.set_xlabel("Transcript leakage (%)"); ax.set_ylabel("Spill signature (Spearman ρ, 15 µm)")
    ax.set_title("Leakage estimate", loc="left")
    ax = axs[2]; tag(ax, "c")
    for nm, ls in (("MEC", "-"), ("HPF", "--")):
        d = pd.read_csv(R / "replication" / f"xenium_spill_{nm}.csv")
        m = d[d.seg == "all"].groupby("r").spill_rho.median()
        ax.plot(m.index, m.values, ls, marker="o", color=COR, lw=2, ms=4)
        ax.text(m.index[-1] + 1.5, m.values[-1] + (0.025 if nm == "MEC" else -0.025),{"MEC": "Xenium entorhinal", "HPF": "Xenium hippocampus"}[nm], fontsize=7, va="center", color=INK)
    mm = pd.read_csv(R / "replication" / "mouse_merfish_spill.csv").groupby("r").spill_rho.median()
    ax.plot(mm.index, mm.values, ":", marker="s", color=INK2, lw=2, ms=4)
    ax.text(mm.index[-1] + 1.5, mm.values[-1], "Mouse MERFISH\n(independent)", fontsize=7, va="center", color=INK)
    ax.axhline(0, color=REF, lw=1, ls="--")
    ax.set_xlim(12, 80); ax.set_xticks([15, 30, 50]); ax.set_ylim(0, 0.6)
    ax.set_xlabel("Neighbour radius (µm)"); ax.set_ylabel("Spill signature (median ρ)")
    ax.set_title("Second platform", loc="left")
    fig.tight_layout(); save(fig, "fig1_spillover")


# ------------------------------------------------------------------ Fig 2: shared donors (sim + methods + Leng)
def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.7))
    s = pd.DataFrame(json.loads((R / "sim" / "shared_donor_sim.json").read_text()))
    s = s[s.scenario == "null"]
    ax = axs[0]; tag(ax, "a")
    ax.plot(s.s_u, s.meta_typeI_naive * 100, "-o", color=STD, lw=2, ms=4, label="Regions as independent")
    ax.plot(s.s_u, s.meta_typeI_crossed * 100, "-o", color=COR, lw=2, ms=4, label="Crossed donor effect")
    ax.axhline(5, color=REF, ls="--", lw=1); ax.text(0.3, 2.6, "expected 5%", fontsize=7, color=INK2)
    ax.set_xlabel("Donor effect shared across regions (SD)"); ax.set_ylabel("False positives, no true effect (%)")
    ax.set_title("Simulation", loc="left"); ax.legend(fontsize=7, loc="upper left"); ax.set_ylim(0, 26)
    ax = axs[1]; tag(ax, "b")
    m = pd.read_csv(R / "snrna" / "method_robustness.csv")
    cols = ["fe_meta", "re_meta", "limma_meta", "crossed", "donor_mean"]
    labs = ["Fixed-\neffect\nmeta", "Random-\neffects\nmeta*", "limma-\nstyle\nmeta", "Crossed", "Donor\nmean"]
    per = m.groupby("subclass")[cols].mean() * 100
    for i, c in enumerate(cols):
        col = STD if i < 3 else COR
        ax.bar(i, per[c].mean(), 0.62, color=col)
        ax.scatter(np.full(len(per), i) + np.linspace(-0.18, 0.18, len(per)), per[c], s=6, color=INK2, zorder=3, lw=0)
        ax.text(i, per[c].max() + 0.6, f"{per[c].mean():.1f}", ha="center", fontsize=7, color=INK)
    ax.axhline(5, color=REF, ls="--", lw=1)
    ax.set_xticks(range(5), labs, fontsize=6.5); ax.set_ylabel("False positives (%)")
    ax.set_title("SEA-AD: 5 methods", loc="left"); ax.set_ylim(0, 23.5)
    ax = axs[2]; tag(ax, "c")
    l = pd.read_csv(R / "replication" / "leng_shared_donor.csv")
    bars(ax, l.celltype.tolist(), l.nullSame_shared_median * 100, l.nullIndep_shared_median * 100,
         la="Same donors", lb="Different donors", ylabel="Falsely 'shared' top genes (%)", ref=None, fmt="{:.0f}")
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.0)); ax.set_ylim(0, 20); ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_title("Leng 2021 cohort", loc="left")
    fig.text(0.01, -0.03, "*the approach used in the SEA-AD multiregion analysis. Grey dashed line: 5% expected.", fontsize=6.5, color=INK2)
    fig.tight_layout(); save(fig, "fig2_shared_donors")


# ------------------------------------------------------------------ Fig 3: real-cell refit of the Allen model
def fig3():
    types = [("Sst", "Sst"), ("L6-CT", "L6 CT"), ("Astrocyte", "Astrocyte")]
    res = {}
    for f, lab in types:
        p = R / "sim" / f"refit_{f}_hard.json"
        if not p.exists():
            p = R / "sim" / f"refit_{f}.json"
        res[lab] = (json.loads(p.read_text()), "_hard" in p.name)
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.5))
    labs = list(res)
    def cr(d, k):
        return d.get(f"crossed_t_{k}", d["pooled_crossed_" + k]) if k == "fdr05" else d.get("pooled_crossed_t_nominal_p05", d["pooled_crossed_nominal_p05"])
    ax = axs[0]; tag(ax, "a")
    bars(ax, labs, [res[t][0]["null"]["meta_nested_nominal_p05"] * 100 for t in labs],
         [cr(res[t][0]["null"], "nominal") * 100 for t in labs], la="Allen model (nested donor)",
         lb="Crossed donor effect", ylabel="Genes p < 0.05, scrambled score (%)", ref=5, fmt="{:.1f}")
    ax.set_title("No true effect (permuted score)", loc="left"); ax.set_ylim(0, 30)
    ax = axs[1]; tag(ax, "b")
    bars(ax, labs, [res[t][0]["true"]["meta_nested_fdr05"] for t in labs],
         [cr(res[t][0]["true"], "fdr05") for t in labs], la="Allen model (nested donor)",
         lb="Crossed donor effect", ylabel="Disease genes (FDR < 0.05)")
    ax.set_title("Real pseudo-progression score", loc="left"); ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    n = ", ".join(f"{t}: {'500 genes, 10 permutations' if res[t][1] else '300 genes, 3 permutations'}" for t in labs)
    fig.text(0.01, -0.04, f"GPBoost cell-level refit on real SEA-AD nuclei, 10 regions. {n}.", fontsize=6.5, color=INK2)
    fig.tight_layout(); save(fig, "fig3_allen_refit")


# ------------------------------------------------------------------ Fig 4: RNA yield
def fig4():
    d = pd.read_csv(R / "snrna" / "depth_de_counts.csv")
    d = d[d.n_fdr05_before >= 300].sort_values("n_fdr05_before", ascending=True)
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]; tag(ax, "a")
    y = np.arange(len(d))
    for yi, (b, a) in enumerate(zip(d.n_fdr05_before, d.n_fdr05_after_umi)):
        ax.plot([a, b], [yi, yi], color=REF, lw=1.5, zorder=1)
    ax.scatter(d.n_fdr05_before, y, color=STD, s=22, zorder=2, label="Before yield adjustment")
    ax.scatter(d.n_fdr05_after_umi, y, color=COR, s=22, zorder=2, label="After")
    ax.set_yticks(y, [f"{s} {r}" for s, r in zip(d.subclass, d.region)], fontsize=6.5)
    ax.set_xlabel("Disease genes (FDR < 0.05)"); ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Adjusting for RNA yield", loc="left")
    ax = axs[1]; tag(ax, "b")
    p = pd.read_csv(R / "sim" / "yield_real_placement.csv")
    ax.scatter(-p.rho_yield_cps, p["frac_genes_r2_gt_0.1"] * 100, s=22, color=INK2)
    for _, r in p.iterrows():
        off, ha = {"L5-IT": ((-5, -10), "right"), "Lamp5-Lhx6": ((4, 5), "left")}.get(r.subclass, ((4, 2), "left"))
        ax.annotate(r.subclass, (-r.rho_yield_cps, r["frac_genes_r2_gt_0.1"] * 100), xytext=off, ha=ha,
                    textcoords="offset points", fontsize=6.5, color=INK)
    ax.set_xlabel("Yield falls with disease (−Spearman ρ, MTG)"); ax.set_ylabel("Genes with >10% variance from yield (%)")
    ax.set_title("Where yield confounds", loc="left")
    fig.tight_layout(); save(fig, "fig4_rna_yield")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f(); print("done", f.__name__)

