"""Redraw the validation figure with NumPy and Matplotlib, without GPU data."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

D = Path(__file__).resolve().parent
with np.load(D / "differences.npz") as z:
    ids = z["ids"]
    y = z["y"]
    n = z["max_abs_N"] * 1e4
    s = z["max_rel_S"] * 100
    d = z["signed_rel_DIS"] * 100
ink = "#162942"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "ytick.color": ink,
        "xtick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B1C1D1",
        "pdf.fonttype": 42,
    }
)
fig, axs = plt.subplots(3, 1, figsize=(10, 10))
fig.subplots_adjust(left=0.114, bottom=0.072, top=0.82, right=0.971, hspace=0.57)
fig.text(
    0.07,
    0.943,
    "BK and shared DIS across nine initial conditions",
    fontsize=19,
    weight="bold",
)
fig.text(
    0.071,
    0.903,
    "RK2(3) vs. RK2   /   500,000 points per parent dipole   /   571 radial nodes   /   3,942 DIS predictions",
    fontsize=11,
)
titles = [
    "Dipole amplitude   |   Maximum absolute difference over r",
    "Fourier spectrum   |   Maximum relative difference over k = 0.01–10 GeV",
    "Shared DIS   |   Signed relative difference with paired Sobol points",
]
palette = [
    "#4486AC",
    "#277359",
    "#7D579F",
    "#CC7943",
    "#BB3F22",
    "#DEAC23",
    "#00898B",
    "#314D82",
    "#98576C",
]
for j, ax in enumerate(axs):
    ax.set_title(titles[j], loc="left", fontsize=13, pad=10, weight="bold", color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE5EB", linewidth=0.7)
    if j < 2:
        ax.set_xlim(0, 12)
        ax.set_xticks(range(13))
        ax.set_ylim(0, [1.7, 0.535][j])
        ax.set_xlabel("Rapidity Y")
        for x, t in zip(np.log([100, 1000]), ["x = 0.01", "x = 0.001"]):
            ax.axvline(x, ls="--", lw=0.9, c="#8E9FB3")
            ax.text(
                x + 0.1,
                0.93,
                t,
                transform=ax.get_xaxis_transform(),
                va="top",
                c="#455F78",
                fontsize=9,
            )
for i, rid in enumerate(ids):
    style = dict(lw=1.6 if rid != 3116 else 2.2, c=palette[i], alpha=0.95)
    axs[0].plot(y, n[i], label=str(rid), **style)
    axs[1].plot(y, s[i], **style)
    axs[2].scatter(range(438), d[i], color=palette[i], s=5.2, alpha=0.65, edgecolors="none")
axs[0].set_ylabel("Max. |ΔN| (×10⁻⁴)")
axs[1].set_ylabel("Max. |ΔS/S| (%)")
axs[2].set_ylabel("Δσ/σ (%)")
axs[2].set_xlabel("Cross-section column index")
axs[2].set_xlim(-4, 441)
axs[2].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
axs[2].axhline(0, lw=0.9, c="#96ACC0")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="center",
    bbox_to_anchor=(0.53, 0.87),
    ncol=9,
    fontsize=10,
    frameon=False,
    columnspacing=1,
    handletextpad=0.43,
    handlelength=1.7,
)
for ext in ("pdf", "png"):
    fig.savefig(D / ("comparison." + ext), dpi=170)
plt.close(fig)
