"""Evaluate the frozen adaptive calibrator on the independent R010c test."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .adaptive import AdaptiveCalibrator
from .learning import sharpen_edge_weights
from .run_r005 import BOOTSTRAP_REPEATS, bootstrap_paired_means, evaluate_weights, metrics
from .run_r005 import sha256_file, write_json
from .run_r010b import (
    CONDITIONS,
    LOW_SNR_DB,
    MARGIN_DEG,
    MID_HIGH_SNR_DB,
    VALIDATION_SEED,
    Mixture,
    calibration_cases,
)

TEST_SEED = 107
TEST_PER_CONDITION = 2000
CLEAN_PER_CONDITION = 1000
CLEAN_BRANCH = len(CONDITIONS)
CLEAN_CONDITIONS = tuple((snr, 1, 0) for snr in LOW_SNR_DB + MID_HIGH_SNR_DB)
TEST_BOOTSTRAP_SEED = 313
CLEAN_BOOTSTRAP_SEED = 314
PRIMARY_REFERENCES = ("handcrafted", "rule_adaptive")
ALL_REFERENCES = (*PRIMARY_REFERENCES, "constant_mixture")
MIXTURE_NAMES = ("learned_adaptive", "rule_adaptive", "constant_mixture")


def load_frozen(selection: Path, reference: Path, seeds: list[int]) -> dict[str, Mixture]:
    frozen = json.loads((selection / "frozen.json").read_text(encoding="utf-8"))
    validation_path = selection / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if frozen["status"] != "frozen_on_validation_only" or validation["seed"] != VALIDATION_SEED:
        raise ValueError("R010c requires settings selected on R010b validation data")
    if frozen["validation_sha256"] != sha256_file(validation_path):
        raise ValueError("The frozen settings do not match the validation report")
    if frozen["reference_config_sha256"] != sha256_file(reference / "validation.json"):
        raise ValueError("The R005 reference configuration changed after selection")
    if seeds != frozen["model_seeds"] or frozen["margin_deg"] != MARGIN_DEG:
        raise ValueError("The frozen seeds or claim margin do not match the test protocol")
    selected = {name: validation["selected"][name]["mixture"] for name in MIXTURE_NAMES}
    if selected != frozen["selected"]:
        raise ValueError("The frozen mixtures differ from the validation selections")
    return {name: Mixture(**parameters) for name, parameters in selected.items()}


def score_cases(
    calibrator: AdaptiveCalibrator,
    mixtures: dict[str, Mixture],
    seed: int | np.random.SeedSequence,
    conditions: tuple,
    size: int,
) -> tuple[dict, list]:
    error_rows = {}
    diagnostic_rows = []
    for (snr, reflections, edges), batch in calibration_cases(seed, conditions, size):
        inputs = calibrator.prepare(batch.observations)
        weights = {
            "handcrafted": inputs.handcrafted,
            "mlp": inputs.learned,
            "mlp_sharpened": sharpen_edge_weights(inputs.learned, calibrator.sharpening_exponent),
            **{name: mixture.weights(inputs) for name, mixture in mixtures.items()},
        }
        for name, values in weights.items():
            errors = np.atleast_2d(evaluate_weights(inputs.edge_phases, batch.node_phases, values))
            if errors.shape[-1] != size or not np.isfinite(errors).all():
                raise AssertionError(f"Incomplete test scores for {name}")
            error_rows.setdefault(name, []).append(errors)
        quantiles = [0.1, 0.5, 0.9]
        diagnostic_rows.append({
            "nominal_snr_db": snr,
            "reflections_per_edge": reflections,
            "affected_edges": edges,
            "observed_snr_quantiles_db": np.quantile(inputs.snr_db, quantiles).tolist(),
            "gate_quantiles": {
                name: np.quantile(mixture.gate(inputs.snr_db), quantiles).tolist()
                for name, mixture in mixtures.items()
            },
        })
    return {name: np.stack(rows) for name, rows in error_rows.items()}, diagnostic_rows


def summarize(errors: dict, rows: list, seeds: list[int], bootstrap_seed: int) -> dict:
    per_snapshot = {name: values.mean(axis=1) for name, values in errors.items()}
    candidate = per_snapshot["learned_adaptive"]
    paired = np.stack([candidate - per_snapshot[name] for name in ALL_REFERENCES], axis=1)
    resamples = bootstrap_paired_means(paired, seed=bootstrap_seed)

    def section(indices: list[int]) -> dict:
        methods = {}
        for name, values in per_snapshot.items():
            summary = metrics(values[indices])
            if errors[name].shape[1] > 1:
                summary["per_training_seed"] = {
                    str(seed): metrics(errors[name][indices, index])
                    for index, seed in enumerate(seeds)
                }
            methods[name] = summary
        differences = {}
        for index, name in enumerate(ALL_REFERENCES):
            draws = resamples[indices, index].mean(axis=0)
            differences[name] = {
                "mean_delta_deg": float(paired[indices, index].mean()),
                "ci95_deg": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        return {"methods": methods, "learned_adaptive_minus_reference": differences}

    low_indices = [index for index, row in enumerate(rows) if row["nominal_snr_db"] in LOW_SNR_DB]
    mid_high_indices = [index for index, row in enumerate(rows) if row["nominal_snr_db"] in MID_HIGH_SNR_DB]
    return {
        "low": section(low_indices),
        "mid_high": section(mid_high_indices),
        "by_snr": [
            {
                "nominal_snr_db": snr,
                **section([index for index, row in enumerate(rows) if row["nominal_snr_db"] == snr]),
            }
            for snr in LOW_SNR_DB + MID_HIGH_SNR_DB
        ],
        "conditions": [{**row, **section([index])} for index, row in enumerate(rows)],
    }


def claim_decision(study: dict) -> dict:
    low = study["low"]["learned_adaptive_minus_reference"]
    high = study["mid_high"]["learned_adaptive_minus_reference"]
    checks = {
        reference: {
            "low_superiority": low[reference]["ci95_deg"][1] < -MARGIN_DEG,
            "mid_high_noninferiority": high[reference]["ci95_deg"][1] <= MARGIN_DEG,
        }
        for reference in PRIMARY_REFERENCES
    }
    return {"checks": checks, "all_prespecified_checks_passed": all(all(v.values()) for v in checks.values())}


def run(output: Path, reference: Path, selection: Path) -> None:
    start = perf_counter()
    calibrator = AdaptiveCalibrator(reference)
    mixtures = load_frozen(selection, reference, calibrator.seeds)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "config.json"
    write_json(config_path, {
        "device": "cpu",
        "test_seed": TEST_SEED,
        "multipath_conditions": CONDITIONS,
        "test_snapshots_per_condition": TEST_PER_CONDITION,
        "clean_conditions": CLEAN_CONDITIONS,
        "clean_snapshots_per_condition": CLEAN_PER_CONDITION,
        "clean_substream": [CLEAN_BRANCH],
        "frozen_sha256": sha256_file(selection / "frozen.json"),
        "reference_sha256": sha256_file(reference / "validation.json"),
        "model_seeds": calibrator.seeds,
        "margin_deg": MARGIN_DEG,
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seeds": {"multipath": TEST_BOOTSTRAP_SEED, "clean": CLEAN_BOOTSTRAP_SEED},
        "quantile_levels": [0.1, 0.5, 0.9],
    })

    test_errors, test_rows = score_cases(calibrator, mixtures, TEST_SEED, CONDITIONS, TEST_PER_CONDITION)
    print("Scored 56,000 shared snapshots with multipath.", flush=True)
    clean_root = np.random.SeedSequence(TEST_SEED, spawn_key=(CLEAN_BRANCH,))
    clean_errors, clean_rows = score_cases(
        calibrator, mixtures, clean_root, CLEAN_CONDITIONS, CLEAN_PER_CONDITION
    )
    multipath = summarize(test_errors, test_rows, calibrator.seeds, TEST_BOOTSTRAP_SEED)
    clean = summarize(clean_errors, clean_rows, calibrator.seeds, CLEAN_BOOTSTRAP_SEED)
    decision = claim_decision(multipath)
    np.savez_compressed(
        output / "paired_errors.npz",
        multipath_conditions=np.array(CONDITIONS),
        clean_conditions=np.array(CLEAN_CONDITIONS),
        model_seeds=np.array(calibrator.seeds),
        **{f"multipath_{name}": values for name, values in test_errors.items()},
        **{f"clean_{name}": values for name, values in clean_errors.items()},
    )
    write_json(output / "results.json", {
        "status": "completed",
        "config_sha256": sha256_file(config_path),
        "multipath": multipath,
        "clean": clean,
        "decision": decision,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })
    print(f"Completed independent test. Prespecified checks passed: {decision['all_prespecified_checks_passed']}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("refine-logs/R005"))
    parser.add_argument("--selection", type=Path, default=Path("refine-logs/R010B"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.reference, args.selection)


if __name__ == "__main__":
    main()
