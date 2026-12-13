"""Rebuild Figure 2 from the saved independent multipath test."""

import json
from pathlib import Path

from paper_plot_style import BLUE, INK, MUTED, ORANGE, save_figure
from matplotlib import pyplot as plt


ASSETS = Path(__file__).resolve().parent
RESULTS = ASSETS.parent / "refine-logs" / "R010C"


def main() -> None:
    config = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    results = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    conditions = results["multipath"]["conditions"]
    quantiles = {}
    for row in conditions:
        key = row["nominal_snr_db"], row["reflections_per_edge"], row["affected_edges"]
        lower, median, upper = row["gate_quantiles"]["learned_adaptive"]
        if key in quantiles or not 0 <= lower <= median <= upper <= 1:
            raise ValueError(f"Invalid or duplicated gate quantiles for {key}")
        quantiles[key] = lower, median, upper
    if set(quantiles) != {tuple(condition) for condition in config["multipath_conditions"]}:
        raise ValueError("The saved data do not cover the configured multipath conditions")
    if config["quantile_levels"] != [0.1, 0.5, 0.9] or config["test_snapshots_per_condition"] != 2000:
        raise ValueError("Update the caption to match the test configuration")

    snrs = sorted({key[0] for key in quantiles})
    figure, axes = plt.subplots(1, 2, figsize=(6.95, 2.43), sharey=True)
    series = [
        (1, BLUE, "o", "-", "1 reflected path per link"),
        (2, ORANGE, "s", "--", "2 reflected paths per link"),
    ]
    for affected, axis in enumerate(axes, start=1):
        for reflections, color, marker, line_style, label in series:
            lower, median, upper = zip(*(quantiles[snr, reflections, affected] for snr in snrs))
            axis.fill_between(snrs, lower, upper, color=color, alpha=0.12, linewidth=0)
            axis.plot(snrs, lower, color=color, linestyle=line_style, linewidth=0.6, alpha=0.65)
            axis.plot(snrs, upper, color=color, linestyle=line_style, linewidth=0.6, alpha=0.65)
            axis.plot(
                snrs, median, color=color, linestyle=line_style, marker=marker,
                markersize=3.2, linewidth=1.35, label=label,
            )
        axis.text(0.02, 1.035, ("(a)", "(b)")[affected - 1], transform=axis.transAxes,
                  color=INK, fontweight="bold")
        axis.set_xticks(snrs, [f"{snr:g}".replace("-", "−") for snr in snrs])
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
        axis.set_ylim(-0.025, 1.025)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#d9dee2", linewidth=0.6)
        axis.tick_params(colors=MUTED, length=2.5)
    axes[0].set_ylabel(r"Learned-branch fraction $g(q)$")
    figure.supxlabel("Nominal calibration SNR (dB)", x=0.536, y=0.173, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.536, 0.012),
                  ncol=2, frameon=False)
    figure.subplots_adjust(left=0.106, right=0.982, bottom=0.32, top=0.89, wspace=0.14)
    save_figure(figure, ASSETS / "fig2_gate_distribution")
    plt.close(figure)


if __name__ == "__main__":
    main()
