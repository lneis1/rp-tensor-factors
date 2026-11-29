"""Figures for Phase 1, from results.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = Path(__file__).parent
R = json.loads((HERE / "results.json").read_text())
META = R["meta"]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.edgecolor": INK2,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
SAMPLE = (
    f"{META['C']} OSAP value-weighted signals × 10 deciles, monthly excess returns "
    f"{META['sample'][0]} to {META['sample'][1]}"
)


def style(ax, title):
    ax.set_title(title, loc="left")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_oos():
    series = [
        ("-1", "PCA (γ = −1)", BLUE, "o"),
        ("0", "RP-PCA γ = 0", ORANGE, "s"),
        ("10", "RP-PCA γ = 10", AQUA, "^"),
        ("20", "RP-PCA γ = 20", YELLOW, "D"),
    ]
    metrics = [
        ("sr", 1, "Sharpe ratio (monthly)", "Tangency Sharpe ratio"),
        ("rms_alpha", 100, "RMS alpha (% per month)", "Pricing error (lower is better)"),
        ("r2_xs", 1, "R²_xs (unitless)", "Cross-sectional R² (higher is better)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True)
    Ks = np.arange(1, 7)
    for col, (m, scale, ylab, title) in enumerate(metrics):
        for row, suffix in enumerate(["", "_diff"]):
            ax = axes[row, col]
            for j, (g, label, colour, marker) in enumerate(series):
                if row == 1 and g == "-1":
                    continue
                cells = [R["oos"][g][str(K)] for K in Ks]
                ax.errorbar(
                    Ks + 0.09 * (j - 1.5),
                    [scale * c[m + suffix] for c in cells],
                    yerr=[2 * scale * c[f"{m}{suffix}_se"] for c in cells],
                    color=colour, marker=marker, ms=5.5, lw=1.6, capsize=2, label=label,
                    markeredgecolor="white", markeredgewidth=0.8,
                )  # fmt: skip
        style(axes[0, col], f"{'ABC'[col]}. {title}")
        style(axes[1, col], f"{'DEF'[col]}. Change relative to PCA")
        axes[0, col].set_ylabel(ylab)
        axes[1, col].set_ylabel("Difference: " + ylab)
        axes[1, col].axhline(0, color=BLUE, lw=1.6, ls="--", label="PCA (zero difference)")
        axes[1, col].set_xlabel("Number of factors K")
    for K_x, y, label in [(5 - 0.135, 0.17, "PCA"), (5 + 0.045, 0.45, "RP-PCA")]:
        axes[0, 0].plot(
            K_x, y, marker="*", ms=13, ls="none", mfc="white", mec=INK,
            label=f"docs/plan.md target at K = 5: {label} {y}",
        )  # fmt: skip
    handles, labels = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    handles.append(h2[l2.index("PCA (zero difference)")])
    labels.append("PCA (zero difference)")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        f"Rolling out-of-sample: {META['window']}-month windows, OOS {META['oos'][0]} to "
        f"{META['oos'][1]} ({META['n_oos']} months). {SAMPLE}.\nBars = ±2 block-bootstrap s.e. "
        f"over OOS months (block {META['bootstrap']['block']}, loadings and weights held fixed); "
        "D–F use paired resamples.",
        x=0.01, ha="left", fontsize=10,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    save(fig, "fig1_oos.png")


FITS = [
    ("PCA", "PCA", BLUE, "o"),
    ("RP-PCA", "RP-PCA γ = 10", AQUA, "^"),
    ("RP-Tensor", "CP RP-Tensor γ = 10 (30 iterations)", YELLOW, "D"),
]


def fig_residual():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    res = R["residual"]
    C, se = np.array(res["RP-PCA"]["corr"]), np.array(res["RP-PCA"]["se"]["corr"])
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#ececec", "#ec4647"])
    off_max = np.abs(C - np.eye(10)).max()
    im = ax.imshow(C, cmap=cmap, norm=TwoSlopeNorm(0, -off_max, off_max))
    for i in range(10):
        for j in range(10):
            text = "1" if i == j else f"{C[i, j]:.2f}\n±{2 * se[i, j]:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=6.3, color=INK)
    ax.set_xticks(range(10), range(1, 11))
    ax.set_yticks(range(10), range(1, 11))
    ax.set_xlabel("Decile")
    ax.set_ylabel("Decile")
    ax.set_title("A. Which deciles co-move? (RP-PCA residuals)", loc="left")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend="max")
    bar.set_label("Correlation (diagonal = 1, off scale)")

    h = np.arange(1, 10)
    ax = axes[1]
    for j, (key, label, colour, marker) in enumerate(FITS):
        ax.errorbar(
            h + 0.1 * (j - 1), res[key]["corr_by_lag"],
            yerr=2 * np.array(res[key]["se"]["corr_by_lag"]), color=colour, marker=marker,
            ms=5.5, lw=1.6, capsize=2, label=label,
        )  # fmt: skip
    ax.plot(h, 0.5**h, color=INK2, ls="--", lw=1.4, label="Exp 00 failure case: AR(1), ρ = 0.5")
    ax.axhline(0, color=INK, lw=1, ls=":", label="Zero: uncorrelated deciles")
    ax.set_xlabel("Distance between deciles |i − j|")
    ax.set_ylabel("Average residual correlation")
    style(ax, "B. How does correlation decay with distance?")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    rank = np.arange(1, 11)
    for j, (key, label, colour, marker) in enumerate(FITS):
        o = res[key]
        ax.errorbar(
            rank + 0.1 * (j - 1), o["eig_corr"], yerr=2 * np.array(o["se"]["eig_corr"]),
            color=colour, marker=marker, ms=5.5, lw=1.6, capsize=2,
            label=f"{label}: λmax/mean λ = {o['eig_ratio_corr']:.2f} "
            f"± {2 * o['se']['eig_ratio_corr']:.2f}",
        )  # fmt: skip
    ax.axhline(1, color=INK, lw=1, ls=":", label="Reference: identity correlation (all = 1)")
    ax.set_xlabel("Eigenvalue rank")
    ax.set_ylabel("Eigenvalue of residual correlation (mean = 1)")
    style(ax, "C. How far from isotropic across deciles?")
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Decile-mode residual correlation after K = 5 factors, from Ĉ = (1/TC) Σ ÊₜÊₜ′ "
        f"(full sample, T = {META['T']}). {SAMPLE}.\n± and bars = 2 block-bootstrap s.e. over "
        "months (block 12, fitted loadings held fixed).",
        x=0.01, ha="left", fontsize=10.5,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig2_residual_corr.png")


def fig_mean():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    panels = [
        ("raw", 10, "A. Raw mean matrix: is it more than a common level?"),
        ("decile_demeaned", 9, "B. Each signal's decile average removed: how many components?"),
    ]
    for ax, (key, n, title) in zip(axes, panels):
        o = R["mean_matrix"][key]
        rank = np.arange(1, n + 1)
        ax.fill_between(
            rank, 0, 100 * np.array(o["noise_sv_q95"][:n]), color=GRID,
            label="Sampling noise: up to 95th percentile, same rank",
        )  # fmt: skip
        ax.plot(rank, 100 * np.array(o["noise_sv_mean"][:n]), color=INK2, lw=1.4,
                label="Sampling noise: average, same rank")  # fmt: skip
        ax.axhline(100 * o["noise_sv1_q95"], color=ORANGE, ls="--", lw=1.6,
                   label="Conservative bar: 95th pct of largest noise value")  # fmt: skip
        ax.plot(rank, 100 * np.array(o["sv"][:n]), color=BLUE, marker="o", ms=6, lw=1.8,
                label="Observed mean matrix")  # fmt: skip
        for k in range(3):
            ax.annotate(
                f"{100 * o['cum_share'][k]:.1f}% cum.", (k + 1, 100 * o["sv"][k]),
                textcoords="offset points", xytext=(7, 5), fontsize=8, color=INK,
            )  # fmt: skip
        ax.set_yscale("log")
        ticks = [0.5, 1, 2, 5, 10, 20] if key == "raw" else [0.5, 1, 2, 3, 4, 5]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(rank)
        ax.set_xlabel("Singular value rank")
        ax.set_ylabel("Singular value (% per month, log scale)")
        style(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(
        f"Singular values of the 10 × {META['C']} matrix of mean excess returns. {SAMPLE}.\n"
        "Noise = block-bootstrap mean matrix minus sample mean matrix (block 12). "
        "'cum.' = cumulative share of squared observed values (includes noise).",
        x=0.01, ha="left", fontsize=10,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    save(fig, "fig3_mean_spectrum.png")


if __name__ == "__main__":
    fig_oos()
    fig_residual()
    fig_mean()
    print("saved 3 figures")
