"""Measure the robustness of frozen calibrators to two reflected paths per edge."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .frozen_calibration import FrozenCalibrators, INPUT_MATCHED_METHOD
from .model import (
    DOUBLE_REFLECTION_AMPLITUDE,
    SINGLE_REFLECTION_AMPLITUDE,
    phase_error_degrees,
    simulate_calibration,
)
from .run_r005 import (
    BOOTSTRAP_REPEATS,
    BOOTSTRAP_SEED,
    TEST_CONDITIONS,
    TEST_SIZE_PER_CONDITION,
    bootstrap_paired_means,
    metrics,
    sha256_file,
    write_json,
)

STRESS_SEED = 104
MULTIPATH_EDGES = 2
SNR_LEVELS = tuple(snr for snr, count in TEST_CONDITIONS if count == MULTIPATH_EDGES)
DOMAINS = ("single_reflection", "double_reflection")


def check_paired_noise() -> None:
    def sample(reflections: int, snr: int | None):
        return simulate_calibration(
            np.random.default_rng(304), 32, snr, MULTIPATH_EDGES, reflections_per_edge=reflections
        )

    single = sample(1, 5).observations - sample(1, None).observations
    double = sample(2, 5).observations - sample(2, None).observations
    np.testing.assert_allclose(single, double, rtol=0, atol=1e-14)


def paired_errors(calibrators: FrozenCalibrators) -> dict[str, np.ndarray]:
    streams = np.random.SeedSequence(STRESS_SEED).spawn(len(SNR_LEVELS))
    all_errors = {}
    for snr, seed in zip(SNR_LEVELS, streams):
        single, double = [
            simulate_calibration(
                np.random.default_rng(seed), TEST_SIZE_PER_CONDITION,
                snr, MULTIPATH_EDGES, reflections_per_edge=reflections
            )
            for reflections in (1, 2)
        ]
        np.testing.assert_array_equal(single.node_phases, double.node_phases)
        np.testing.assert_array_equal(single.multipath_edges, double.multipath_edges)
        np.testing.assert_array_equal(single.noise_power, double.noise_power)
        clean_edges = ~single.multipath_edges
        np.testing.assert_array_equal(single.observations[clean_edges], double.observations[clean_edges])
        if np.array_equal(single.observations[~clean_edges], double.observations[~clean_edges]):
            raise AssertionError("The double-reflection model did not alter the affected observations")

        domain_errors = [
            {
                name: np.atleast_2d(phase_error_degrees(estimates, batch.node_phases))
                for name, estimates in calibrators.estimate(batch).items()
            }
            for batch in (single, double)
        ]
        for name in domain_errors[0]:
            pair = np.stack([errors[name] for errors in domain_errors])
            if pair.shape[-1] != TEST_SIZE_PER_CONDITION or not np.isfinite(pair).all():
                raise AssertionError(f"Incomplete or nonfinite stress-test results for {name}")
            all_errors.setdefault(name, []).append(pair)
        print(f"Evaluated paired single and double reflections at {snr} dB.", flush=True)
    return {name: np.stack(rows) for name, rows in all_errors.items()}


def summarize(errors: dict[str, np.ndarray], seeds: list[int]) -> dict:
    methods = tuple(errors)
    averages = np.stack([errors[name].mean(axis=2) for name in methods], axis=1)
    domain_shift = averages[:, :, 1] - averages[:, :, 0]
    handcrafted_double = averages[:, methods.index("handcrafted"), 1]
    against_handcrafted = averages[:, :, 1] - handcrafted_double[:, None, :]
    contrasts = np.concatenate((domain_shift, against_handcrafted), axis=1)
    bootstraps = bootstrap_paired_means(contrasts)

    def summary_slice(indices: list[int]) -> dict:
        summary = {}
        for index, name in enumerate(methods):
            report = {
                domain: metrics(averages[indices, index, domain_index])
                for domain_index, domain in enumerate(DOMAINS)
            }
            for offset, contrast in enumerate(("double_minus_single", "double_minus_handcrafted")):
                contrast_index = index + offset * len(methods)
                delta = contrasts[indices, contrast_index].mean()
                draws = bootstraps[indices, contrast_index].mean(axis=0)
                report[contrast] = {
                    "mean_delta_deg": float(delta),
                    "ci95_deg": np.quantile(draws, [0.025, 0.975]).tolist(),
                }
            if errors[name].shape[2] > 1:
                report["per_training_seed"] = {
                    str(seed): {
                        domain: metrics(errors[name][indices, domain_index, seed_index])
                        for domain_index, domain in enumerate(DOMAINS)
                    }
                    for seed_index, seed in enumerate(seeds)
                }
            summary[name] = report
        return summary

    return {
        "aggregate": summary_slice(list(range(len(SNR_LEVELS)))),
        "conditions": [
            {"calibration_snr_db": snr, "spawn_key": [index], "methods": summary_slice([index])}
            for index, snr in enumerate(SNR_LEVELS)
        ],
    }


def run(output: Path, reference: Path, ablation: Path) -> None:
    start = perf_counter()
    check_paired_noise()
    calibrators = FrozenCalibrators(reference, ablation)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "config.json"
    write_json(config_path, {
        "device": "cpu",
        "r005_validation_sha256": sha256_file(reference / "validation.json"),
        "r006_validation_sha256": sha256_file(ablation / "validation.json"),
        "model_seeds": calibrators.seeds,
        "sharpening_exponent": calibrators.exponent,
        "exploratory_method": INPUT_MATCHED_METHOD,
        "simulation_seed": STRESS_SEED,
        "snr_levels_db": SNR_LEVELS,
        "paired_trials_per_snr": TEST_SIZE_PER_CONDITION,
        "multipath_edges": MULTIPATH_EDGES,
        "single_reflection_amplitude_range": SINGLE_REFLECTION_AMPLITUDE,
        "double_reflection_amplitude_range_per_path": DOUBLE_REFLECTION_AMPLITUDE,
        "pairing": "shared node phases, affected edges, and additive noise",
        "intervals": "paired snapshot bootstrap stratified by calibration SNR",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
    })
    errors = paired_errors(calibrators)
    report = summarize(errors, calibrators.seeds)
    np.savez_compressed(
        output / "paired_errors.npz",
        calibration_snr_db=np.array(SNR_LEVELS),
        domains=np.array(DOMAINS),
        model_seeds=np.array(calibrators.seeds),
        **errors,
    )
    write_json(output / "results.json", {
        "status": "completed",
        "config_sha256": sha256_file(config_path),
        **report,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("refine-logs/R005"))
    parser.add_argument("--ablation", type=Path, default=Path("refine-logs/R006"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.reference, args.ablation)


if __name__ == "__main__":
    main()
