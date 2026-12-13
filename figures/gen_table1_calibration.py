"""Generate manuscript Table 1 directly from the frozen R010c report."""

import argparse
import json
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIGURES_DIR.parent
METHODS = (
    ("handcrafted", "Fixed handcrafted"),
    ("rule_adaptive", "Rule-only adaptive"),
    ("mlp", "Fixed MLP"),
    ("mlp_sharpened", "Sharpened fixed MLP"),
    ("learned_adaptive", "SNR-adaptive hybrid"),
)
BANDS = ("low", "mid_high")
REFERENCES = METHODS[:2]


def make_table(result: dict, config: dict) -> str:
    report = result["multipath"]
    conditions = config["multipath_conditions"]
    low_levels = sorted({snr for snr, _, _ in conditions if snr < 0})
    high_levels = sorted({snr for snr, _, _ in conditions if snr >= 0})
    low_snr = "$" + r",\, ".join(f"{value:g}" for value in low_levels) + "$"
    high_snr = "$" + r",\, ".join(f"{value:g}" for value in high_levels) + "$"
    n_low = sum(snr < 0 for snr, _, _ in conditions) * config["test_snapshots_per_condition"]
    n_high = len(conditions) * config["test_snapshots_per_condition"] - n_low
    columns = [(band, statistic) for band in BANDS for statistic in ("mean_deg", "p90_deg")]
    if any(
        report[band]["methods"]["constant_mixture"][statistic] != report[band]["methods"]["handcrafted"][statistic]
        for band, statistic in columns
    ):
        raise ValueError("Caption assumes the selected constant mixture equals fixed handcrafted")
    best = {
        (band, statistic): min(report[band]["methods"][method][statistic] for method, _ in METHODS)
        for band, statistic in columns
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (r"\caption{Relative-phase errors on the independent four-node multipath test. "
         rf"Low SNR covers {low_snr} dB ({n_low:,} snapshots). "
         rf"Moderate-to-high SNR covers {high_snr} dB ({n_high:,} snapshots). "
         r"Snapshot error is the mean wrapped absolute phase error across six receiver pairs. "
         r"Means weight conditions equally. P90 is the pooled 90th percentile of snapshot errors. "
         r"Learned-method errors are first averaged across three frozen training seeds per snapshot. "
         r"Paired differences are hybrid minus reference, with 95\% stratified bootstrap intervals "
         r"conditional on these seeds. The selected constant mixture coincides with fixed handcrafted weighting. "
         r"The fixed MLP rows are descriptive controls.}"),
        r"\label{tab:independent-calibration}",
        r"\small",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Low SNR} & \multicolumn{2}{c}{Moderate-to-high SNR} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & Mean ($^\circ$) & P90 ($^\circ$) & Mean ($^\circ$) & P90 ($^\circ$) \\",
        r"\midrule",
    ]
    for method, label in METHODS:
        cells = []
        for band, statistic in columns:
            value = report[band]["methods"][method][statistic]
            decimals = 3 if band == "mid_high" else 2
            cell = f"{value:.{decimals}f}"
            cells.append(r"\textbf{" + cell + "}" if value == best[band, statistic] else cell)
        lines.append(" & ".join([label, *cells]) + r" \\")

    lines.extend([
        r"\midrule",
        r"Hybrid minus reference & \multicolumn{2}{c}{Mean difference and 95\% CI ($^\circ$)}"
        r" & \multicolumn{2}{c}{Mean difference and 95\% CI ($^\circ$)} \\",
    ])
    for method, label in REFERENCES:
        cells = []
        for band in BANDS:
            item = report[band]["learned_adaptive_minus_reference"][method]
            decimals = 3 if band == "mid_high" else 2
            delta = f"{item['mean_delta_deg']:+.{decimals}f}"
            low, high = (f"{value:+.{decimals}f}" for value in item["ci95_deg"])
            cells.append(r"\multicolumn{2}{c}{$" + delta + r"\;[" + low + r",\, " + high + "]$}")
        lines.append(" & ".join(["vs. " + label, *cells]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=REPO_ROOT / "refine-logs/R010C")
    parser.add_argument("--output", type=Path, default=FIGURES_DIR / "TABLE_1_calibration.tex")
    args = parser.parse_args()
    result = json.loads((args.experiment / "results.json").read_text(encoding="utf-8"))
    config = json.loads((args.experiment / "config.json").read_text(encoding="utf-8"))
    args.output.write_text(make_table(result, config), encoding="utf-8")


if __name__ == "__main__":
    main()
