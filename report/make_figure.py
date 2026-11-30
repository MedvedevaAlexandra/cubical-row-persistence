"""Figure for the README and the two-page summary.

Usage: python report/make_figure.py [results_dir] [output]
"""
import sys, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
R = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "report" / "figure.pdf"
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3dd"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # validated categorical slots 1-4 (light)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.45), gridspec_kw={"width_ratios": [1, 1.15]})

# (a) |H_DR(M) - H_DR(M^T)|; DC difference is exactly 0 for every image
sem = pd.read_csv(R / "e05_transposition/sem.csv")
grf = pd.read_csv(R / "e05_transposition/grf.csv")
names = {"1D-30X.jpg": "SEM: fibres", "2D-30X.jpg": "SEM: grains", "2D convex-30X-1.jpg": "SEM: bumps"}
labels = [names[x] for x in sem.label] + [l.replace("GRF σ=", "GRF, σ = ") for l in grf.label]
vals = list(sem.delta_DR) + list(grf.delta_DR)
y = np.arange(len(vals))[::-1]
a.barh(y, vals, height=0.55, color=C[0])
for yi, v in zip(y, vals):
    a.text(v + 0.04, yi, f"{v:.2f}", va="center", color=INK, fontsize=8)
a.set_yticks(y, labels); a.tick_params(axis="y", length=0)
a.set_xlim(0, 2.7); a.set_xlabel("change of DR entropy under transposition")
a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
a.set_title("(a)", fontsize=9, color=INK, loc="left", fontweight="bold")

# (b) longest DR H1 bar vs noise, mean over periods L = 8, 16, 32
A = pd.read_csv(R / "e04_periodicity/sweep.csv")
m = A.groupby(["kind", "noise"]).rows_h1_1.mean().unstack(0)
order = [("travelling", "travelling wave"), ("quasi", "two waves (torus)"), ("aperiodic", "aperiodic field"), ("standing", "standing wave")]
marks = ["o", "s", "^", "D"]
for (k, lab), c, mk in zip(order, C, marks):
    b.plot(m.index, m[k], color=c, lw=2, marker=mk, ms=4.5, label=lab)
    b.annotate(lab, (m.index[0], m[k].iloc[0]), xytext=(-6, 0), textcoords="offset points",
               ha="right", va="center", fontsize=7.5, color=INK)
b.set_xlim(-1.4, 2.15); b.set_xticks([0, 0.5, 1, 2])
b.set_xlabel("noise level (std, signal std = 1)"); b.set_ylabel("longest $H_1$ bar of DR")
b.yaxis.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True)
b.legend(frameon=False, fontsize=7, loc="upper right")
b.set_title("(b)", fontsize=9, color=INK, loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig(out, bbox_inches="tight")
print("saved", out)
