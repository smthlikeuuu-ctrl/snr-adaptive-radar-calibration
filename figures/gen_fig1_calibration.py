"""Draw the hybrid calibration method and the frozen independent comparison."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from paper_plot_style import BLUE, INK, MUTED, ORANGE, save_figure
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

FIGURES_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIGURES_DIR.parent


def method_diagram(ax) -> None:
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))

    def arrow(start, end, linestyle="-") -> None:
        ax.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "->", "color": MUTED, "lw": 0.9, "linestyle": linestyle,
            "shrinkA": 0, "shrinkB": 0,
        }, annotation_clip=False)

    def box(x, y, width, height, label, color=INK) -> None:
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0.003,rounding_size=0.014",
            linewidth=0.85, edgecolor=color, facecolor="white", zorder=3,
        ))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.3, color=INK, zorder=4)

    nodes = [(0.10, 0.89), (0.27, 0.89), (0.10, 0.77), (0.27, 0.77)]
    for first, second in combinations(nodes, 2):
        ax.plot([first[0], second[0]], [first[1], second[1]], color=MUTED, linewidth=0.8)
    ax.scatter(*zip(*nodes), s=80, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=3)
    for number, (x, y) in enumerate(nodes, start=1):
        ax.text(x, y, str(number), ha="center", va="center", fontsize=7.6, color=INK, zorder=4)
    arrow((0.31, 0.83), (0.40, 0.83))
    box(0.66, 0.83, 0.50, 0.128, "Calibration\nobservations")

    branch_x = (0.166, 0.50, 0.834)
    ax.plot([0.66, 0.66], [0.765, 0.709], color=MUTED, linewidth=0.9)
    ax.plot([branch_x[0], branch_x[-1]], [0.709, 0.709], color=MUTED, linewidth=0.9)
    for x in branch_x:
        arrow((x, 0.709), (x, 0.654))
    box(branch_x[0], 0.579, 0.30, 0.142, "Handcrafted\n" r"weights $\bar{\mathbf{w}}_{\mathrm{H}}$", BLUE)
    box(branch_x[1], 0.579, 0.30, 0.142, "Learned\n" r"weights $\bar{\mathbf{w}}_{\mathrm{L}}$")
    box(branch_x[2], 0.579, 0.30, 0.142, "Observed SNR\n" r"gate $g(q)$")

    for x in branch_x:
        ax.plot([x, x], [0.505, 0.454], color=MUTED, linewidth=0.9)
    ax.plot([branch_x[0], branch_x[-1]], [0.454, 0.454], color=MUTED, linewidth=0.9)
    arrow((0.50, 0.454), (0.50, 0.400))
    box(0.50, 0.32, 0.77, 0.154,
        "Blend normalized weights\n"
        r"$\mathbf{w}=(1-g)\bar{\mathbf{w}}_{\mathrm{H}} + g\bar{\mathbf{w}}_{\mathrm{L}}$")
    arrow((0.50, 0.241), (0.50, 0.183))
    box(0.50, 0.106, 0.77, 0.148, "Spectral phase solver\nRelative phase estimates")
    ax.plot([0.913, 1.025, 1.025], [0.83, 0.83, 0.106], color=MUTED, linewidth=0.8,
            linestyle="--", clip_on=False)
    arrow((1.025, 0.106), (0.888, 0.106), linestyle="--")
    ax.text(1.041, 0.464, "Edge phases", ha="left", va="center", rotation=90,
            fontsize=7.5, color=MUTED, clip_on=False)


def error_comparison(ax, points, low_snr) -> None:
    snr = [point["nominal_snr_db"] for point in points]
    ax.axhline(0, linewidth=0.8, color=MUTED, linestyle=(0, (3, 2)))
    lowest = 0.0
    highest = 0.0
    for reference, label, color, marker, linestyle in (
        ("handcrafted", "Fixed handcrafted", BLUE, "o", "-"),
        ("rule_adaptive", "Rule-only adaptive", ORANGE, "s", "--"),
    ):
        items = [point["learned_adaptive_minus_reference"][reference] for point in points]
        difference = np.array([item["mean_delta_deg"] for item in items])
        intervals = np.array([item["ci95_deg"] for item in items]).T
        if not np.all((intervals[0] <= difference) & (difference <= intervals[1])):
            raise ValueError(f"Inconsistent confidence intervals for {reference}")
        lowest = min(lowest, intervals[0].min())
        highest = max(highest, intervals[1].max())
        ax.errorbar(
            snr, difference, yerr=[difference - intervals[0], intervals[1] - difference],
            color=color, linewidth=1.25, marker=marker, markerfacecolor="white", markersize=4.2,
            linestyle=linestyle, capsize=2, label=label,
        )

    lower, upper = min(-5.75, lowest - 0.9), max(0.65, highest + 0.35)
    ax.set(xlim=(min(snr) - 1.1, max(snr) + 1.1), ylim=(lower, upper))
    ax.set_xticks(snr, [f"{value:g}".replace("-", "\N{MINUS SIGN}") for value in snr])
    ax.set_yticks([-5, -4, -3, -2, -1, 0])
    ax.set_xlabel("Nominal calibration SNR (dB)", labelpad=3)
    ax.set_ylabel("Hybrid minus reference error (deg)", labelpad=4)
    ax.tick_params(length=2.5, width=0.65, pad=2)
    ax.grid(axis="y", linewidth=0.45, color="#dfe3e7")
    ax.set_axisbelow(True)
    bracket_y = lower + 0.43
    ax.plot([min(low_snr), min(low_snr), max(low_snr), max(low_snr)],
            [bracket_y + 0.16, bracket_y, bracket_y, bracket_y + 0.16],
            linewidth=0.7, color=MUTED)
    ax.text(np.mean([min(low_snr), max(low_snr)]), bracket_y - 0.09, "Low-SNR group",
            ha="center", va="top", fontsize=7.9, color=MUTED)
    ax.legend(loc="lower right", frameon=False, borderaxespad=0.4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=REPO_ROOT / "refine-logs/R010C")
    parser.add_argument("--output", type=Path, default=FIGURES_DIR / "fig1_calibration")
    args = parser.parse_args()
    result = json.loads((args.experiment / "results.json").read_text(encoding="utf-8"))
    config = json.loads((args.experiment / "config.json").read_text(encoding="utf-8"))
    points = result["multipath"]["by_snr"]
    expected = sorted({row[0] for row in config["multipath_conditions"]})
    if [point["nominal_snr_db"] for point in points] != expected:
        raise ValueError("R010c result points and configured SNR levels differ")
    low_snr = [value for value in expected if value < 0]
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.62), gridspec_kw={"width_ratios": [1, 1.08]})
    fig.subplots_adjust(left=0.016, right=0.984, bottom=0.174, top=0.913, wspace=0.27)
    for ax, label in zip(axes, ("(a)", "(b)")):
        ax.text(0, 1.075, label, transform=ax.transAxes, ha="left", va="top",
                fontsize=9.5, fontweight="bold", color=INK)
    method_diagram(axes[0])
    error_comparison(axes[1], points, low_snr)
    save_figure(fig, args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
