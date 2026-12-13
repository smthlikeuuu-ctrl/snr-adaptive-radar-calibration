"""Generate Appendix C's static-weight and feature-ablation tables."""

import json
import math
from pathlib import Path

from gen_appendix_b_tables import metric_pair, row, table as render_table
from gen_table2_ablation import BASELINES, INPUTS


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "refine-logs"
OUTPUT = ROOT / "paper" / "figures" / "appendix_c_static_tables.tex"
CONDITION_KEYS = ("nominal_calibration_snr_db", "multipath_edges")
CONDITION_HEADER = ["Nominal SNR", "Links"]
STATIC_LABELS = ["Equal", "SNR", "Handcrafted", "CEMP", "Fixed MLP", "Sharpened MLP"]
LEARNED_BASELINES = ("mlp", "mlp_sharpened")
VARIANT_LABELS = {
    "full": "All features",
    "snr_only": "SNR only",
    "without_frequency": "No freq. dispersion",
    "without_triangle": "No triangle closure",
    "snr_and_frequency": "SNR + freq. disp.",
}


def entries(report):
    yield ["Multipath", "--"], report["affected"]
    yield ["No multipath", "--"], report["clean"]
    yield None, None
    for record in report["conditions"]:
        snr, links = (record[key] for key in CONDITION_KEYS)
        yield ["$%g$" % snr, str(links)], record


def format_interval(estimate, interval, *, exponent=0) -> str:
    values = [value / 10**exponent for value in (estimate, *interval)]
    decimals = 3 if exponent or any(0 < abs(value) < 0.005 for value in values) else 2
    mean, lower, upper = (f"{value:.{decimals}f}" for value in values)
    return "$" + rf"{mean}\;[{lower},\,{upper}]$"


def data_rows(report, cells):
    for labels, record in entries(report):
        yield r"\midrule" if labels is None else row(labels + cells(record))


def table(*args, **kwargs) -> str:
    return "\n".join([
        r"\par\addvspace{6pt}",
        r"\noindent\begin{minipage}{\textwidth}",
        render_table(*args, **kwargs),
        r"\end{minipage}\par",
    ])


def static_scores(record):
    methods = record.get("methods", record)
    return [metric_pair(methods[key]) for key in BASELINES]


def static_contrasts(record):
    methods = record.get("methods", record)
    return [
        format_interval(methods[key]["paired_delta_vs_reference_deg"], methods[key]["paired_ci95_deg"])
        for key in LEARNED_BASELINES
    ]


def ablation_scores(report, mode):
    return table(
        f"ablation-{mode}-scores",
        f"{mode.capitalize()} MLP weights in the development feature ablation. "
        "Entries give mean/P90 relative-phase error in degrees after averaging errors across seeds per snapshot.",
        "lrrrrrr", [row(CONDITION_HEADER + list(VARIANT_LABELS.values()))],
        data_rows(report, lambda record: [metric_pair(record["learned"][key][mode]) for key in INPUTS]),
    )


def ablation_contrasts(report, mode, reference, reference_label):
    masked = [key for key in INPUTS if key != "full"]

    def compare(record):
        scores = [record["learned"][key][mode] for key in masked]
        estimates = [(item[f"delta_vs_{reference}_deg"], item[f"ci95_vs_{reference}_deg"])
                     for item in scores]
        magnitudes = [abs(value) for mean, interval in estimates for value in (mean, *interval)]
        exponent = math.floor(math.log10(max(magnitudes))) if any(
            0 < value < 0.0005 for value in magnitudes
        ) else 0
        scale = r"$10^{" + str(exponent) + "}$" if exponent else "1"
        return [scale, *[format_interval(mean, interval, exponent=exponent)
                         for mean, interval in estimates]]

    return table(
        f"ablation-{mode}-vs-{reference}",
        f"{mode.capitalize()} MLP weights minus {reference_label}, in degrees. "
        r"Each entry gives the paired mean difference and pointwise 95\% bootstrap interval. "
        r"Multiply estimates and interval limits by the row's scale factor.",
        "lrrrrrr", [row(CONDITION_HEADER + ["Scale", *[VARIANT_LABELS[key] for key in masked]])],
        data_rows(report, compare),
        compact=True,
    )


def ablation_seeds(report, mode, variants, seeds, part):
    by_variant = [
        rf"\multicolumn{{{len(seeds)}}}{{c}}{{{VARIANT_LABELS[key]}}}" for key in variants
    ]
    width = len(variants) * len(seeds) + len(CONDITION_HEADER)
    rules = "".join(
        rf"\cmidrule(lr){{{start}-{start + len(seeds) - 1}}}"
        for start in range(len(CONDITION_HEADER) + 1, width + 1, len(seeds))
    )
    headings = [
        row(["", ""] + by_variant), rules,
        row(["SNR", "Links"] + [str(seed) for _ in variants for seed in seeds]),
    ]
    return table(
        f"ablation-{mode}-seeds-{part}",
        f"{mode.capitalize()} MLP weights by frozen training seed, part {part}. "
        "Entries give mean/P90 relative-phase error in degrees.",
        "l" + "r" * (width - 1), headings,
        data_rows(report, lambda record: [
            metric_pair(record["learned"][key][mode]["per_training_seed"][str(seed)])
            for key in variants for seed in seeds
        ]),
        compact=True,
    )


def check_alignment(baseline, ablation):
    if baseline["selected_reference"] != "handcrafted" or not ablation["r005_test_alignment_verified"]:
        raise ValueError("The appendix assumes aligned snapshots and a fixed handcrafted reference")
    for (static_label, static_row), (ablation_label, ablation_row) in zip(
        entries(baseline), entries(ablation), strict=True,
    ):
        if static_label != ablation_label:
            raise ValueError("The experiment condition orders differ")
        if static_label is None:
            continue
        static = static_row.get("methods", static_row)
        if static["handcrafted"] != ablation_row["handcrafted"]:
            raise ValueError("The handcrafted controls differ")
        for method, mode in zip(LEARNED_BASELINES, ("original", "sharpened"), strict=True):
            scores = static[method]
            matched = ablation_row["learned"]["full"][mode]
            keys = ("mean_deg", "p90_deg", "per_training_seed")
            if (any(scores[key] != matched[key] for key in keys)
                    or scores["paired_delta_vs_reference_deg"] != matched["delta_vs_handcrafted_deg"]
                    or scores["paired_ci95_deg"] != matched["ci95_vs_handcrafted_deg"]):
                raise ValueError(f"Full-feature ablation no longer matches {method}")


def make_tables(baseline, ablation, seeds) -> str:
    check_alignment(baseline, ablation)
    tables = [
        "% Generated by figures/gen_appendix_c_static_tables.py from R005 and R006.",
        table(
            "development-static",
            "Static weights in the single-reflection development evaluation. "
            f"Each condition uses {baseline['snapshot_count_per_condition']:,} snapshots. "
            "Entries give mean/P90 relative-phase error in degrees.",
            "lrrrrrrr", [row(CONDITION_HEADER + STATIC_LABELS)], data_rows(baseline, static_scores),
            compact=True,
        ),
        table(
            "development-static-contrasts",
            r"Static learned methods minus the validation-selected fixed handcrafted rule. "
            r"Entries give paired means and pointwise 95\% bootstrap intervals in degrees.",
            "lrrr", [row(CONDITION_HEADER + STATIC_LABELS[-2:])], data_rows(baseline, static_contrasts),
            compact=True,
        ),
        r"\newpage",
        *(ablation_scores(ablation, mode) for mode in ("original", "sharpened")),
    ]
    for mode in ("original", "sharpened"):
        tables.extend([
            r"\newpage",
            ablation_contrasts(ablation, mode, "full", "the full-feature model with the same weighting mode"),
            ablation_contrasts(ablation, mode, "handcrafted", "the fixed handcrafted rule"),
        ])
    variants = list(INPUTS)
    for mode in ("original", "sharpened"):
        tables.extend([
            r"\newpage",
            ablation_seeds(ablation, mode, variants[:3], seeds, 1),
            ablation_seeds(ablation, mode, variants[3:], seeds, 2),
        ])
    return "\n\n".join(tables) + "\n"


if __name__ == "__main__":
    static = json.loads((EXPERIMENTS / "R005" / "results.json").read_text(encoding="utf-8"))
    ablations = json.loads((EXPERIMENTS / "R006" / "results.json").read_text(encoding="utf-8"))
    frozen = json.loads((EXPERIMENTS / "R005" / "validation.json").read_text(encoding="utf-8"))
    OUTPUT.write_text(make_tables(static, ablations, frozen["model_seeds"]), encoding="utf-8")
