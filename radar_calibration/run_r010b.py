"""Select adaptive spectral-calibration parameters using only the R010b validation data."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .adaptive import AdaptiveCalibrator, AdaptiveInputs, RULE_BRANCH_NAMES, mix_edge_weights, snr_gate
from .learning import sharpen_edge_weights
from .model import CalibrationBatch, simulate_calibration
from .run_r005 import evaluate_weights, sha256_file, write_json

LOW_SNR_DB = (-10, -7.5, -5)
MID_HIGH_SNR_DB = (0, 5, 10, 15)
CONDITIONS = tuple(product(LOW_SNR_DB + MID_HIGH_SNR_DB, (1, 2), (1, 2)))
LOW_CASE_COUNT = sum(snr in LOW_SNR_DB for snr, _, _ in CONDITIONS)
VALIDATION_SEED = 106
SNAPSHOTS_PER_CONDITION = 500
GATE_CENTERS_DB = (-8, -5, -2, 1, 4)
GATE_WIDTHS_DB = (0.5, 1, 2)
CONSTANT_FRACTIONS = (0, 0.25, 0.5, 0.75, 1)
MARGIN_DEG = 0.25


@dataclass(frozen=True)
class Mixture:
    low_branch: str
    fraction: float | None = None
    center_db: float | None = None
    width_db: float | None = None

    def gate(self, snr_db: np.ndarray) -> np.ndarray:
        if self.fraction is not None:
            return np.full_like(snr_db, self.fraction, dtype=float)
        return snr_gate(snr_db, self.center_db, self.width_db)

    def weights(self, inputs: AdaptiveInputs) -> np.ndarray:
        low = inputs.learned if self.low_branch == "learned" else inputs.rule_branches[self.low_branch]
        return mix_edge_weights(low, inputs.handcrafted, self.gate(inputs.snr_db))


def calibration_cases(seed: int | np.random.SeedSequence, conditions: tuple, size: int):
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    for (snr, reflections, edges), stream in zip(conditions, root.spawn(len(conditions))):
        batch = simulate_calibration(
            np.random.default_rng(stream), size, snr, edges, reflections_per_edge=reflections
        )
        yield (snr, reflections, edges), batch


def candidate_grid() -> dict[str, list[Mixture]]:
    adaptive = {}
    for family, branches in (("learned_adaptive", ("learned",)), ("rule_adaptive", RULE_BRANCH_NAMES)):
        adaptive[family] = [Mixture(branches[0], fraction=0)]
        adaptive[family].extend(
            Mixture(branch, center_db=center, width_db=width)
            for branch, center, width in product(branches, GATE_CENTERS_DB, GATE_WIDTHS_DB)
        )
    adaptive["constant_mixture"] = [
        Mixture("learned", fraction=fraction) for fraction in CONSTANT_FRACTIONS
    ]
    return adaptive


def mean_phase_error(inputs: AdaptiveInputs, batch: CalibrationBatch, weights) -> float:
    errors = evaluate_weights(inputs.edge_phases, batch.node_phases, weights)
    if not np.isfinite(errors).all():
        raise AssertionError("Validation phase errors must be finite")
    return float(errors.mean())


def score_means(values: np.ndarray) -> dict:
    return {
        "low_deg": float(values[:LOW_CASE_COUNT].mean()),
        "mid_high_deg": float(values[LOW_CASE_COUNT:].mean()),
    }


def select_candidate(mixtures: list[Mixture], scores: np.ndarray, hand_mid_high: float) -> tuple[int, list[dict]]:
    table = []
    for mixture, case_errors in zip(mixtures, scores.T):
        summary = score_means(case_errors)
        summary["eligible"] = summary["mid_high_deg"] - hand_mid_high <= MARGIN_DEG
        table.append({"mixture": asdict(mixture), **summary})
    selected = min(
        (index for index, row in enumerate(table) if row["eligible"]),
        key=lambda index: (table[index]["low_deg"], table[index]["mid_high_deg"], index),
    )
    return selected, table


def validation(calibrator: AdaptiveCalibrator) -> dict:
    grid = candidate_grid()
    score_rows = {name: [] for name in grid}
    fixed_rows = {name: [] for name in ("handcrafted", "mlp", "mlp_sharpened")}
    observed_snr = []
    for condition, batch in calibration_cases(VALIDATION_SEED, CONDITIONS, SNAPSHOTS_PER_CONDITION):
        inputs = calibrator.prepare(batch.observations)
        observed_snr.append(inputs.snr_db)
        fixed_weights = {
            "handcrafted": inputs.handcrafted,
            "mlp": inputs.learned,
            "mlp_sharpened": sharpen_edge_weights(inputs.learned, calibrator.sharpening_exponent),
        }
        for name, weights in fixed_weights.items():
            fixed_rows[name].append(mean_phase_error(inputs, batch, weights))
        for family, mixtures in grid.items():
            score_rows[family].append([
                mean_phase_error(inputs, batch, mixture.weights(inputs)) for mixture in mixtures
            ])
        snr, reflections, edges = condition
        print(f"Validation: {snr:g} dB, {reflections} reflection(s), {edges} affected edges", flush=True)

    fixed = {name: score_means(np.array(rows)) for name, rows in fixed_rows.items()}
    selected = {}
    candidate_scores = {}
    condition_rows = []
    for family, rows in score_rows.items():
        index, table = select_candidate(grid[family], np.array(rows), fixed["handcrafted"]["mid_high_deg"])
        candidate_scores[family] = table
        selected[family] = {"candidate_index": index, **table[index]}

    for index, (snr, reflections, edges) in enumerate(CONDITIONS):
        q = observed_snr[index]
        condition_rows.append({
            "nominal_snr_db": snr,
            "reflections_per_edge": reflections,
            "affected_edges": edges,
            "observed_snr_quantiles_db": np.quantile(q, [0.1, 0.5, 0.9]).tolist(),
            "baseline_error_deg": {name: rows[index] for name, rows in fixed_rows.items()},
            "selected": {
                family: {
                    "mean_error_deg": score_rows[family][index][choice["candidate_index"]],
                    "gate_quantiles": np.quantile(
                        grid[family][choice["candidate_index"]].gate(q), [0.1, 0.5, 0.9]
                    ).tolist(),
                }
                for family, choice in selected.items()
            },
        })

    learned = selected["learned_adaptive"]
    comparisons = {}
    for name, reference in (
        ("handcrafted", fixed["handcrafted"]),
        ("rule_adaptive", selected["rule_adaptive"]),
        ("constant_mixture", selected["constant_mixture"]),
    ):
        comparisons[name] = {
            "low_delta_deg": learned["low_deg"] - reference["low_deg"],
            "mid_high_delta_deg": learned["mid_high_deg"] - reference["mid_high_deg"],
        }
    decision = all(
        comparisons[reference]["low_delta_deg"] < -MARGIN_DEG
        and comparisons[reference]["mid_high_delta_deg"] <= MARGIN_DEG
        for reference in ("handcrafted", "rule_adaptive")
    )
    return {
        "baselines": fixed,
        "selected": selected,
        "candidate_scores": candidate_scores,
        "selected_learned_minus_reference_deg": comparisons,
        "validation_point_estimates_meet_both_margins": decision,
        "conditions": condition_rows,
    }


def run(output: Path, reference: Path) -> None:
    start = perf_counter()
    calibrator = AdaptiveCalibrator(reference)
    output.mkdir(parents=True, exist_ok=False)
    result = validation(calibrator)
    validation_path = output / "validation.json"
    write_json(validation_path, {
        "status": "completed",
        "device": "cpu",
        "seed": VALIDATION_SEED,
        "model_seeds": calibrator.seeds,
        "case_count": len(CONDITIONS),
        "snapshots_per_case": SNAPSHOTS_PER_CONDITION,
        "reference_config_sha256": sha256_file(reference / "validation.json"),
        "margin_deg": MARGIN_DEG,
        "quantile_levels": [0.1, 0.5, 0.9],
        **result,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })
    write_json(output / "frozen.json", {
        "status": "frozen_on_validation_only",
        "validation_sha256": sha256_file(validation_path),
        "reference_config_sha256": sha256_file(reference / "validation.json"),
        "selected": {name: choice["mixture"] for name, choice in result["selected"].items()},
        "model_seeds": calibrator.seeds,
        "margin_deg": MARGIN_DEG,
        "validation_point_estimates_meet_both_margins": result["validation_point_estimates_meet_both_margins"],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("refine-logs/R005"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.reference)


if __name__ == "__main__":
    main()
