import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"PCA": "#257de0", "RP-PCA": "#f47230", "Tensor": "#00b894", "RP-Tensor": "#f2a600"}
MK = {"PCA": "o", "RP-PCA": "s", "Tensor": "^", "RP-Tensor": "D"}
LAB = {"PCA": "PCA", "RP-PCA": "RP-PCA (Lettau–Pelger)", "Tensor": "Tensor (variance only)",
       "RP-Tensor": "RP-Tensor (proposed)"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
                     "axes.titlesize": 10.5})


def panel(ax, res, metric, xlab, title, truth=False, logx=False):
    xs = [float(k) for k in res]
    keys = list(res.keys())
    for m in ["PCA", "RP-PCA", "Tensor", "RP-Tensor"]:
        y = [res[k][m][metric + "_mean"] for k in keys]
        e = [2 * res[k][m][metric + "_se"] for k in keys]
        ax.errorbar(xs, y, yerr=e, color=COL[m], marker=MK[m], ms=6, lw=2, capsize=2,
                    label=LAB[m], markeredgecolor="white", markeredgewidth=1)
    if truth:
        y = [res[k]["True factors"][metric + "_mean"] for k in keys]
        ax.plot(xs, y, color=INK2, ls="--", lw=1.5, label="Infeasible: true factors")
    ax.set_xlabel(xlab); ax.set_title(title, loc="left")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if logx:
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(int(x)) for x in xs])
        ax.minorticks_off()


R = {k: json.load(open(f"res_{k}.json")) for k in ["SR", "T", "SR_corr"] if os.path.exists(f"res_{k}.json")}
n = len(R) + (1 if "SR" in R else 0)
fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4))
i = 0
if "SR" in R:
    panel(axes[i], R["SR"], "detect", "Monthly Sharpe ratio of the weak factor",
          "A. Is the weak factor recovered?")
    axes[i].set_ylabel("Corr(true weak factor, estimated factor space)"); axes[i].set_ylim(0, 1); i += 1
    panel(axes[i], R["SR"], "sr", "Monthly Sharpe ratio of the weak factor",
          "B. Out-of-sample Sharpe of the factors", truth=True)
    axes[i].set_ylabel("OOS monthly Sharpe ratio (tangency portfolio)"); i += 1
if "T" in R:
    panel(axes[i], R["T"], "detect", "Sample length T (months, log scale)",
          "C. How many months are needed? (SR = 0.5)", logx=True)
    axes[i].set_ylabel("Corr(true weak factor, estimated factor space)"); axes[i].set_ylim(0, 1); i += 1
if "SR_corr" in R:
    panel(axes[i], R["SR_corr"], "detect", "Monthly Sharpe ratio of the weak factor",
          "D. Same as A, noise correlated across deciles (ρ = 0.5)")
    axes[i].set_ylabel("Corr(true weak factor, estimated factor space)"); axes[i].set_ylim(0, 1)
h, l = axes[1].get_legend_handles_labels() if n > 1 else axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Weak, high-Sharpe factor on a 10 deciles × 37 characteristics grid "
             "(σ₂ = 0.3%/month, 5 of 37 characteristics load, γ = 10, T = 600; 40 reps (C, D: 30), bars = ±2 s.e.)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig("rp_tensor_simulation.png", dpi=170, bbox_inches="tight")
print("saved")
