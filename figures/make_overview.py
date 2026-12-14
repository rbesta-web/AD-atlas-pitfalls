"""Graphical abstract: three pitfalls, the false signal each makes, and the fix (real numbers from results/)."""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np, pathlib

OUT = pathlib.Path(__file__).resolve().parent
STD, COR, INK, MUT = "#f47230", "#257de0", "#1f2933", "#6b7280"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9})

fig = plt.figure(figsize=(11, 3.5), dpi=300)
titles = ["1  Transcript spillover", "2  Shared donors across regions", "3  RNA yield tracks disease"]
tints = ["#fdeee5", "#e7f0fb", "#eaf6ef"]
for i in range(3):
    bg = fig.add_axes([0.01 + i * 0.33, 0.02, 0.315, 0.96]); bg.set_axis_off()
    bg.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=tints[i], ec="none", transform=bg.transAxes))
    bg.text(0.05, 0.92, titles[i], fontsize=12, fontweight="bold", color=INK, transform=bg.transAxes)

# ---- panel 1: schematic of leakage + bar of false hits vs leakage ----
s = fig.add_axes([0.03, 0.36, 0.12, 0.42]); s.set_aspect("equal"); s.set_axis_off()
s.set_xlim(0, 10); s.set_ylim(0, 10)
s.add_patch(Circle((3.3, 5), 2.6, fc="#fbd3bd", ec=STD, lw=1.5))
s.add_patch(Circle((7.4, 5), 2.2, fc="#cfe0f7", ec=COR, lw=1.5))
rng = np.random.default_rng(3)
for _ in range(14):
    a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, 1.8)
    s.plot(7.4 + r * np.cos(a), 5 + r * np.sin(a), "o", ms=2.6, color=COR)
for x, y in [(5.1, 5.6), (4.6, 4.3), (5.4, 4.9)]:
    s.plot(x, y, "o", ms=2.6, color=COR)
s.annotate("", (4.5, 5.0), (6.3, 5.0), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
s.text(5, 1.0, "neighbour's RNA\nleaks into cell A", ha="center", fontsize=7.5, color=MUT)
b = fig.add_axes([0.185, 0.40, 0.12, 0.34])
alpha = ["0%", "5%", "10%", "20%"]; hits = [383, 1570, 2499, 3776]
b.bar(alpha, hits, color=[COR] + [STD] * 3, width=0.62)
for k, v in enumerate(hits): b.text(k, v + 80, f"{v:,}", ha="center", fontsize=6.8, color=INK)
b.set_title("false neighbour effects\n(simulation, no disease term)",fontsize=8, color=MUT)
b.set_xlabel("leakage", fontsize=7.5, color=MUT); b.set_yticks([])
for sp in ["top", "right", "left"]: b.spines[sp].set_visible(False)
b.tick_params(labelsize=7.5)

# ---- panel 2: same donor in 3 regions + FPR bars ----
d = fig.add_axes([0.36, 0.36, 0.11, 0.42]); d.set_axis_off(); d.set_aspect("equal"); d.set_xlim(0, 10); d.set_ylim(0, 10)
d.add_patch(Circle((2, 5), 1.4, fc=INK)); d.text(2, 3.2, "one\ndonor", ha="center", va="top", fontsize=7.5, color=MUT)
for y, lab in [(8.3, "MTG"), (5, "DFC"), (1.7, "MEC")]:
    d.annotate("", (6.4, y), (3.5, 5), arrowprops=dict(arrowstyle="->", color=MUT, lw=1))
    d.add_patch(FancyBboxPatch((6.6, y - 0.9), 3, 1.8, boxstyle="round,pad=0.1", fc="white", ec=COR))
    d.text(8.1, y, lab, ha="center", va="center", fontsize=7.5)
f = fig.add_axes([0.505, 0.40, 0.12, 0.34])
f.bar(["regions as\nindependent", "crossed\ndonor"], [15.1, 5.0], color=[STD, COR], width=0.6)
f.axhline(5, ls="--", color="#9aa5b1", lw=0.8)
for k, v in enumerate([15.1, 5.0]): f.text(k, v + 0.5, f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold")
f.set_title("false positives at p<0.05", fontsize=8, color=MUT); f.set_yticks([]); f.set_ylim(0, 19)
for sp in ["top", "right", "left"]: f.spines[sp].set_visible(False)
f.tick_params(labelsize=7)

# ---- panel 3: gene counts before / after yield adjustment ----
g = fig.add_axes([0.715, 0.40, 0.245, 0.34])
cells = ["Pvalb", "L5/6 NP", "Lamp5", "Vip", "L6 CT"]
before = [1842, 1118, 919, 2095, 1648]; after = [1, 0, 45, 1817, 1834]
x = np.arange(len(cells)); w = 0.38
g.bar(x - w / 2, before, w, color=STD, label="unadjusted")
g.bar(x + w / 2, after, w, color=COR, label="own-yield adjusted")
g.set_xticks(x, cells, fontsize=7.5); g.set_yticks([]); g.set_ylim(0, 2400)
for k in range(3): g.text(x[k] + w / 2, after[k] + 50, str(after[k]), ha="center", fontsize=7, fontweight="bold", color=COR)
g.set_title("disease genes (FDR<0.05), MTG", fontsize=8, color=MUT)
g.legend(fontsize=7, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17))
for ax in (b, f, g): ax.set_facecolor("none")
for sp in ["top", "right", "left"]: g.spines[sp].set_visible(False)
g.axvspan(-0.5, 2.5, color="#d7efe0", zorder=-1)

# ---- fix lines ----
fixes = ["Check: spill signature + radius decay and\nmarker filters before neighbourhood claims",
         "Fix: crossed donor effect, donor-level test\nor permutation calibration (5%)",
         "Report: unadjusted, sample-wide and own-yield\nresults; yield alone cannot tell artefact from biology"]
for i, t in enumerate(fixes):
    fig.text(0.03 + i * 0.33, 0.11, t, fontsize=8.6, color=INK, va="center",
             bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#c9d3dd"))
fig.savefig(OUT / "fig0_overview.png", dpi=300)
fig.savefig(OUT / "fig0_overview.pdf")
print("ok")
