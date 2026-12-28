"""Plot phase bounds, volume defects and the Algorithm 1 residual for Example 1."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


OUTPUT = Path(__file__).resolve().parent / "output"
STYLES = {
    "algorithm1": ("Proposed", "#0072B2", "-"),
    "unbordered": ("Unbordered", "#D55E00", "--"),
    "unprojected": ("Unprojected", "#7b3294", "-."),
}


def read_history(path):
    h = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    if not len(h) or not np.array_equal(h["k"], np.arange(len(h))):
        raise ValueError(f"{path}: expected consecutive iterations starting at 0")
    if any(not np.isfinite(h[key]).all() for key in h.dtype.names):
        raise ValueError(f"{path}: nonfinite history value")
    if np.any(np.diff(h["elapsed_s"]) < 0) or np.any(h["residual"] <= 0):
        raise ValueError(f"{path}: expected nondecreasing time and positive residuals")
    return h


def constraints(histories):
    # Match the panel widths and the spacing of the integral label in Figure 2.
    fig = plt.figure(figsize=(10.2, 3.35))
    axes = [fig.add_axes([x / 734.4, 48.22625 / 241.2, 163.94667 / 734.4, 169.8 / 241.2])
            for x in (61.76, 295.22666, 564.69338)]
    panels = [
        ("phi_min", 0, r"$\phi_{\min}^k$"),
        ("phi_max", 1, r"$\phi_{\max}^k-1$"),
        ("volume_defect", 0, r"$\int_\Omega\phi_h^k\,\mathrm{d}x-\beta|\Omega|$"),
    ]
    last = max(1, max(len(h) - 1 for h in histories.values()))
    for ax, (field, offset, ylabel) in zip(axes, panels):
        for method, h in histories.items():
            name, color, style = STYLES[method]
            ax.plot(h["k"], h[field] - offset, color=color, ls=style, lw=1.65, label=name)
        ax.set(xlim=(0, last), xticks=sorted({0, last // 2, last}))
        ax.set_xlabel(r"$k$", labelpad=1.5)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        ax.grid(alpha=.12)
        ax.axhline(0, ls=":", color=".4", lw=.8)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
    if len(histories) > 1:
        axes[1].legend(loc="best", fontsize=14.15336,
                       handlelength=1.4, handletextpad=.35, borderpad=.25, edgecolor=".7")
    return fig


def residuals(h):
    width, height = 650.1331176757812, 245.33599853515625  # PDF points
    fig = plt.figure(figsize=(width / 72, height / 72))
    axes = [fig.add_axes([x / width, 1 - 199.29 / height, 269.6 / width, 194.25 / height])
            for x in (65.5, 375.45)]
    for ax, field in zip(axes, ("k", "elapsed_s")):
        ax.semilogy(h[field], h["residual"], color="#0d47a1", lw=2, marker="o", ms=3)
    low = min(1e-9, h["residual"].min() / 2)
    high = max(1e6, h["residual"].max() * 2)
    for ax, xlabel, tag in zip(axes, (r"$k$", "Elapsed time (s)"), ("(a)", "(b)")):
        ax.axhline(1e-6, color="#777777", lw=1.2, ls="--")
        ax.grid(axis="y", alpha=.14)
        ax.set_ylim(low, high)
        ax.set_yticks(10. ** np.arange(np.ceil(np.log10(low)), np.log10(high), 3))
        ax.set_xlabel(xlabel, fontsize=18.324)
        ax.tick_params(labelsize=15.27)
        ax.text(.02, .03, tag, ha="left", va="bottom", fontsize=14, transform=ax.transAxes)
    axes[0].set_ylabel(r"$R^k$", fontsize=18.32)
    axes[0].xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes[1].xaxis.set_major_locator(MaxNLocator(5))
    axes[1].tick_params(labelleft=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=int, default=128, help="mesh subdivisions per side")
    parser.add_argument("--algorithm-only", action="store_true", help="omit the two ablations")
    args = parser.parse_args()
    n = args.mesh
    methods = ["algorithm1"] if args.algorithm_only else STYLES
    histories = {}
    for method in methods:
        path = OUTPUT / f"{method}_N{n}.csv"
        if not path.is_file():
            target = "run" if args.algorithm_only else "reproduce"
            parser.error(f"Missing {path.name}. Run 'make {target} N={n}' first.")
        histories[method] = read_history(path)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "axes.linewidth": .8, "path.simplify": False, "pdf.fonttype": 42})
    with plt.rc_context({"font.size": 15.8667, "axes.labelsize": 19.04}):
        bounds = constraints(histories)
    with plt.rc_context({"font.size": 11, "axes.labelpad": 2.5, "xtick.major.pad": 3,
                         "ytick.major.pad": 3}):
        convergence = residuals(histories["algorithm1"])

    name = "constraints_algorithm1" if args.algorithm_only else "constraints"
    for title, fig in [(name, bounds), ("residuals", convergence)]:
        stem = OUTPUT / f"{title}_N{n}"
        fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
