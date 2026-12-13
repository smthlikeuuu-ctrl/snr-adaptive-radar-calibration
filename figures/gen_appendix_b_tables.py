"""Generate the independent-test tables from the frozen R010C report."""

import json
from pathlib import Path

from gen_table1_calibration import METHODS, REFERENCES


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "refine-logs" / "R010C"
OUTPUT = ROOT / "paper" / "figures" / "appendix_b_tables.tex"
STATISTICS = ("mean_deg", "p90_deg")
LEARNED = (METHODS[4], METHODS[2], METHODS[3])
BANDS = (("Low", "low"), ("Moderate-to-high", "mid_high"))


def row(cells) -> str:
    return " & ".join(cells) + r" \\"


def metric_pair(scores) -> str:
    return "/".join(f"{scores[key]:.2f}" for key in STATISTICS)


def contrast_number(value: float) -> str:
    if 0 < abs(value) < 0.00005:
        mantissa, exponent = f"{value:.2e}".split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"
    return f"{value:.4f}"


def contrast(scores) -> str:
    estimate = contrast_number(scores["mean_delta_deg"])
    lower, upper = (contrast_number(value) for value in scores["ci95_deg"])
    return "$" + rf"{estimate}\;[{lower},\,{upper}]$"


def table(label, caption, columns, headings, rows, *, compact=False) -> str:
    size = r"\footnotesize" if compact else r"\small"
    spacing = 2 if compact else 3
    return "\n".join([
        r"\begin{center}",
        r"\captionsetup{hypcap=false}",
        rf"\captionof{{table}}{{{caption}}}",
        rf"\label{{tab:{label}}}",
        size,
        rf"\setlength{{\tabcolsep}}{{{spacing}pt}}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + columns + r"@{}}",
        r"\toprule",
        *headings,
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{center}",
    ])


def cases(report, *, pooled=False, by_snr=False, clean=False):
    """Yield row labels in table order, with a rule separating aggregate rows."""
    if pooled:
        for name, key in BANDS:
            yield [name] if clean else [name, "--", "--"], report[key]
        yield None, None
    if by_snr:
        for item in report["by_snr"]:
            yield ["$%g$" % item["nominal_snr_db"], "All", "All"], item
        yield None, None
    for item in report["conditions"]:
        labels = ["$%g$" % item["nominal_snr_db"]]
        if not clean:
            labels += [str(item["reflections_per_edge"]), str(item["affected_edges"])]
        yield labels, item


def error_rows(entries):
    for labels, item in entries:
        if labels is None:
            yield r"\midrule"
        else:
            yield row(labels + [metric_pair(item["methods"][key]) for key, _ in METHODS])


def difference_rows(entries):
    for labels, item in entries:
        if labels is None:
            yield r"\midrule"
        else:
            estimates = item["learned_adaptive_minus_reference"]
            yield row(labels + [contrast(estimates[key]) for key, _ in REFERENCES])


def seed_table(report, seeds, label, caption, *, clean=False):
    condition_columns = 1 if clean else 3
    columns = "l" + "r" * (condition_columns - 1 + len(LEARNED) * len(seeds))
    headings = [
        row([""] * condition_columns + [
            rf"\multicolumn{{{len(seeds)}}}{{c}}{{{name}}}" for _, name in LEARNED
        ]),
        "".join(
            rf"\cmidrule(lr){{{start}-{start + len(seeds) - 1}}}"
            for start in range(condition_columns + 1, len(columns) + 1, len(seeds))
        ),
        row((["SNR"] if clean else ["SNR", "Paths", "Links"])
            + [str(seed) for _, _ in LEARNED for seed in seeds]),
    ]
    rows = []
    for labels, item in cases(report, pooled=True, clean=clean):
        if labels is None:
            rows.append(r"\midrule")
        else:
            rows.append(row(labels + [
                metric_pair(item["methods"][key]["per_training_seed"][str(seed)])
                for key, _ in LEARNED for seed in seeds
            ]))
    return table(label, caption, columns, headings, rows, compact=True)


def check_report(results, config):
    condition_keys = ("nominal_snr_db", "reflections_per_edge", "affected_edges")
    for section, configured in (("multipath", "multipath_conditions"), ("clean", "clean_conditions")):
        report = results[section]
        actual = [[item[key] for key in condition_keys] for item in report["conditions"]]
        if actual != config[configured]:
            raise ValueError(f"Unexpected condition order in {section}")
        rows = [report[key] for _, key in BANDS] + report["by_snr"] + report["conditions"]
        for item in rows:
            methods = item["methods"]
            estimates = item["learned_adaptive_minus_reference"]
            if (any(methods["constant_mixture"][key] != methods["handcrafted"][key]
                    for key in STATISTICS)
                    or estimates["constant_mixture"] != estimates["handcrafted"]):
                raise ValueError("The constant mixture no longer duplicates fixed handcrafted weights")


def make_tables(results, config) -> str:
    check_report(results, config)
    multipath, clean = (results[key] for key in ("multipath", "clean"))
    seeds = config["model_seeds"]
    counts = {
        "multipath": config["test_snapshots_per_condition"],
        "clean": config["clean_snapshots_per_condition"],
    }
    conditions = ["Nominal SNR", "Paths", "Links"]
    compact_methods = ["Handcrafted", "Rule-only", "Fixed MLP", "Sharpened MLP", "Hybrid"]
    comparisons = [f"vs. {name.lower()}" for _, name in REFERENCES]
    return "\n\n".join([
        "% Generated by figures/gen_appendix_b_tables.py from the frozen R010C report.",
        table(
            "multipath-conditions",
            f"Independent multipath test by condition. Each row uses {counts['multipath']:,} shared "
            r"snapshots. Each entry gives mean/P90 relative-phase error in degrees. For learned "
            r"methods, errors are averaged across training seeds within each snapshot.",
            "l" + "r" * 7, [row(conditions + compact_methods)], error_rows(cases(multipath)),
        ),
        r"\newpage",
        table(
            "multipath-contrasts",
            r"Paired contrasts on the independent multipath test in degrees. Each entry gives "
            r"hybrid-minus-reference mean error and its pointwise 95\% paired bootstrap interval. "
            r"Negative values favor the hybrid. The first two rows pool the prespecified SNR groups. "
            r"Rows marked All pool the four multipath conditions at a nominal SNR.",
            "lrrrr", [row(conditions + comparisons)], difference_rows(
                cases(multipath, pooled=True, by_snr=True)
            ),
        ),
        r"\newpage",
        table(
            "direct-path-errors",
            f"Direct-path-plus-noise control. Each SNR uses {counts['clean']:,} snapshots "
            r"with no affected links. Entries give mean/P90 relative-phase error in degrees, "
            r"with learned errors averaged across seeds per snapshot.",
            "lrrrrr", [row(["Nominal SNR"] + compact_methods)],
            error_rows(cases(clean, pooled=True, clean=True)),
        ),
        table(
            "direct-path-contrasts",
            r"Hybrid-minus-reference mean errors and pointwise 95\% paired bootstrap intervals "
            r"for the direct-path-plus-noise control, in degrees. Negative values favor the hybrid.",
            "lrr", [row(["Nominal SNR"] + comparisons)], difference_rows(
                cases(clean, pooled=True, clean=True)
            ),
        ),
        seed_table(
            clean, seeds, "direct-path-seeds",
            r"Mean/P90 relative-phase error in degrees for each frozen training seed "
            r"in the direct-path-plus-noise control.",
            clean=True,
        ),
        r"\newpage",
        seed_table(
            multipath, seeds, "multipath-seeds",
            r"Mean/P90 relative-phase error in degrees for each frozen training seed in the "
            r"independent multipath test. The first two rows pool the prespecified SNR groups.",
        ),
        "",
    ])


if __name__ == "__main__":
    report = json.loads((EXPERIMENT / "results.json").read_text(encoding="utf-8"))
    settings = json.loads((EXPERIMENT / "config.json").read_text(encoding="utf-8"))
    OUTPUT.write_text(make_tables(report, settings), encoding="utf-8")
