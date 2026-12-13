"""Rebuild Table 2 from the aligned static-weight development studies."""

import json
from pathlib import Path


ASSETS = Path(__file__).resolve().parent
RESULTS = ASSETS.parent / "refine-logs"
METRICS = ("mean_deg", "p90_deg")
BASELINES = {
    "equal": "Equal",
    "snr": "SNR",
    "handcrafted": "Handcrafted",
    "cemp": "CEMP",
    "mlp": "MLP",
    "mlp_sharpened": "Sharpened MLP",
}
INPUTS = {
    "full": "All features",
    "snr_only": "SNR only",
    "without_frequency": "Without freq. dispersion",
    "without_triangle": "Without triangle closure",
    "snr_and_frequency": "SNR + freq. dispersion",
}


def metrics(scores: dict) -> tuple:
    return tuple(scores[key] for key in METRICS)


def table_row(label: str, *values: float) -> str:
    return " & ".join([label, *(f"{value:.2f}" for value in values)]) + r" \\"


def main() -> None:
    baseline = json.loads((RESULTS / "R005" / "results.json").read_text(encoding="utf-8"))
    ablation = json.loads((RESULTS / "R006" / "results.json").read_text(encoding="utf-8"))
    affected = baseline["affected"]
    learned = ablation["affected"]["learned"]
    affected_conditions = {
        (row["nominal_calibration_snr_db"], row["multipath_edges"])
        for row in baseline["conditions"] if row["multipath_edges"]
    }
    expected = {(snr, edges) for snr in (-5, 0, 5, 10, 15) for edges in (1, 2)}
    if affected_conditions != expected or baseline["snapshot_count_per_condition"] != 2000:
        raise ValueError("Update the caption to match the development protocol")
    if not ablation["r005_test_alignment_verified"] or ablation["sharpening_exponent"] != 32:
        raise ValueError("Unexpected ablation protocol")
    for variant, method in (("original", "mlp"), ("sharpened", "mlp_sharpened")):
        if metrics(learned["full"][variant]) != metrics(affected[method]):
            raise ValueError(f"The full-feature {variant} control does not match the baseline")
    if metrics(ablation["affected"]["handcrafted"]) != metrics(affected["handcrafted"]):
        raise ValueError("The handcrafted reference does not match across studies")

    left = "\n".join(table_row(label, *metrics(affected[key])) for key, label in BASELINES.items())
    right = "\n".join(
        table_row(label, *metrics(learned[key]["original"]), *metrics(learned[key]["sharpened"]))
        for key, label in INPUTS.items()
    )
    template = r"""% Generated from the saved R005 and R006 results.
\begin{table*}[t]
    \centering
    \caption{Static weighting and feature ablations in the development-stage single-reflection study. Both panels use the same 20,000 affected evaluation snapshots, with one or two affected links at nominal SNRs of $-5$, 0, 5, 10, and 15\,dB. The metric is the mean wrapped absolute phase error over six receiver pairs per snapshot. For learned variants, errors are averaged across three training seeds within each snapshot before computing the mean and 90th percentile (P90) in degrees. Lower is better. Sharpening uses exponent 32.}
    \label{tab:static-ablation}
    \small
    \begin{minipage}[t]{0.37\textwidth}
        \centering
        \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}
            \toprule
            \multicolumn{3}{@{}l}{\textbf{(a) Static weighting}} \\
            \midrule
            Weighting & Mean & P90 \\
            \midrule
LEFT_ROWS
            \bottomrule
        \end{tabular*}
    \end{minipage}
    \hfill
    \begin{minipage}[t]{0.59\textwidth}
        \centering
        \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
            \toprule
            \multicolumn{5}{@{}l}{\textbf{(b) MLP feature ablation}} \\
            \midrule
            & \multicolumn{2}{c}{Original} & \multicolumn{2}{c@{}}{Sharpened} \\
            \cmidrule(lr){2-3}\cmidrule(l){4-5}
            MLP input & Mean & P90 & Mean & P90 \\
            \midrule
RIGHT_ROWS
            \bottomrule
        \end{tabular*}
    \end{minipage}
\end{table*}
"""
    (ASSETS / "TABLE_2_ablation.tex").write_text(
        template.replace("LEFT_ROWS", left).replace("RIGHT_ROWS", right), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
