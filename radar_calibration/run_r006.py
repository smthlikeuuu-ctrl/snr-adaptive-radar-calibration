"""Train and evaluate paired observation-feature ablations for R006."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .baselines import FEATURE_NAMES, handcrafted_weights, observation_features
from .learning import fit_reliability_model, reliability_targets
from .run_r005 import (
    METHODS,
    TEST_CONDITIONS,
    TEST_SIZE_PER_CONDITION,
    bootstrap_paired_means,
    development_data,
    evaluate_weights,
    learned_errors,
    load_models,
    metrics,
    restore_models,
    sha256_file,
    test_batches,
    write_json,
)

ACTIVE_FEATURES = {
    "snr_only": ("bounded_snr",),
    "without_frequency": ("bounded_snr", "repeat_dispersion", "triangle_discrepancy"),
    "without_triangle": ("bounded_snr", "frequency_dispersion", "repeat_dispersion"),
    "snr_and_frequency": ("bounded_snr", "frequency_dispersion"),
}
VARIANTS = ("full", *ACTIVE_FEATURES)
WEIGHT_MODES = ("original", "sharpened")


def mask_features(features: np.ndarray, variant: str) -> np.ndarray:
    """Retain the input layer and initialization while zeroing inactive features."""
    active = [name in ACTIVE_FEATURES[variant] for name in FEATURE_NAMES]
    return np.where(active, features, 0.0)


def read_reference(reference: Path) -> tuple[dict, dict]:
    validation_path = reference / "validation.json"
    config = json.loads(validation_path.read_text(encoding="utf-8"))
    results = json.loads((reference / "results.json").read_text(encoding="utf-8"))
    if results["validation_sha256"] != sha256_file(validation_path):
        raise ValueError("R005 results and validation settings are inconsistent")
    if config["frozen_models_sha256"] != sha256_file(reference / "frozen_models.pt"):
        raise ValueError("R005 frozen models do not match validation settings")
    return config, results


def train(output: Path, reference: Path) -> None:
    start = perf_counter()
    config, _ = read_reference(reference)
    output.mkdir(parents=True, exist_ok=False)
    _, training, validation = development_data()
    phases, features, truth, _ = training
    val_phases, val_features, val_truth, val_groups = validation
    targets = reliability_targets(phases, truth)
    states = {}
    logs = {}
    for variant in ACTIVE_FEATURES:
        masked_training = mask_features(features, variant)
        masked_validation = (val_phases, mask_features(val_features, variant), val_truth, val_groups)
        states[variant], logs[variant] = {}, {}
        for seed in config["model_seeds"]:
            model, history, best_epoch = fit_reliability_model(
                masked_training, targets, masked_validation, seed=seed
            )
            states[variant][seed] = model.state_dict()
            logs[variant][str(seed)] = {
                "best_epoch": best_epoch,
                "epoch_metrics": [asdict(epoch) for epoch in history],
            }
        best = [entry["best_epoch"] for entry in logs[variant].values()]
        print(f"{variant}: selected epochs {best}", flush=True)

    checkpoint = output / "frozen_ablation_models.pt"
    torch.save(states, checkpoint)
    write_json(output / "validation.json", {
        "r005_validation_sha256": sha256_file(reference / "validation.json"),
        "r005_paired_errors_sha256": sha256_file(reference / "paired_errors.npz"),
        "checkpoint_sha256": sha256_file(checkpoint),
        "active_features": ACTIVE_FEATURES,
        "model_seeds": config["model_seeds"],
        "sharpening_exponent": config["sharpening_exponent"],
        "training": logs,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })


def evaluate_paired_errors(reference: Path, config: dict, models: dict) -> tuple[np.ndarray, np.ndarray]:
    with np.load(reference / "paired_errors.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["conditions"], TEST_CONDITIONS)
        np.testing.assert_array_equal(raw["methods"], METHODS)
        np.testing.assert_array_equal(raw["model_seeds"], config["model_seeds"])
        full_errors = raw["learned_seed_errors_deg"]
        handcrafted = raw["errors_deg"][:, METHODS.index("handcrafted"), :]
    full_models = load_models(reference / "frozen_models.pt", config["model_seeds"])
    penalties = config["baseline_settings"]["handcrafted_penalties"]
    exponent = config["sharpening_exponent"]
    errors = []
    for index, batch in enumerate(test_batches()):
        phases, features = observation_features(batch.observations)
        truth = batch.node_phases
        hand_errors = evaluate_weights(phases, truth, handcrafted_weights(features, penalties))
        np.testing.assert_allclose(hand_errors, handcrafted[index], rtol=0, atol=1e-10)
        full = learned_errors(phases, features, truth, full_models, exponent)
        np.testing.assert_allclose(full, full_errors[index], rtol=0, atol=1e-10)
        variants = [full]
        for variant, variant_models in models.items():
            inputs = mask_features(features, variant)
            variants.append(learned_errors(phases, inputs, truth, variant_models, exponent))
        errors.append(np.stack(variants))
    return np.stack(errors), handcrafted


def summarize(seed_errors: np.ndarray, handcrafted: np.ndarray, seeds: list[int]) -> dict:
    means = seed_errors.mean(axis=3)
    delta_full = means - means[:, :1]
    delta_hand = means - handcrafted[:, None, None, :]
    differences = np.stack((delta_full, delta_hand), axis=1)
    resamples = bootstrap_paired_means(differences.reshape(len(TEST_CONDITIONS), -1, TEST_SIZE_PER_CONDITION))
    resamples = resamples.reshape(*differences.shape[:-1], resamples.shape[-1])

    def aggregate(indices):
        result = {}
        for variant, name in enumerate(VARIANTS):
            result[name] = {}
            for mode, weight_mode in enumerate(WEIGHT_MODES):
                summary = metrics(means[indices, variant, mode])
                for baseline, reference in enumerate(("full", "handcrafted")):
                    paired = differences[indices, baseline, variant, mode]
                    bootstrap = resamples[indices, baseline, variant, mode].mean(axis=0)
                    summary[f"delta_vs_{reference}_deg"] = float(paired.mean())
                    summary[f"ci95_vs_{reference}_deg"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
                summary["per_training_seed"] = {
                    str(seed): metrics(seed_errors[indices, variant, mode, seed_index])
                    for seed_index, seed in enumerate(seeds)
                }
                result[name][weight_mode] = summary
        return {"handcrafted": metrics(handcrafted[indices]), "learned": result}

    affected = [index for index, (_, count) in enumerate(TEST_CONDITIONS) if count]
    clean = [index for index, (_, count) in enumerate(TEST_CONDITIONS) if count == 0]
    return {
        "affected": aggregate(affected),
        "clean": aggregate(clean),
        "conditions": [
            {
                "nominal_calibration_snr_db": snr,
                "multipath_edges": count,
                **aggregate([index]),
            }
            for index, (snr, count) in enumerate(TEST_CONDITIONS)
        ],
    }


def evaluate(output: Path, reference: Path) -> None:
    start = perf_counter()
    config, _ = read_reference(reference)
    validation_path = output / "validation.json"
    frozen = json.loads(validation_path.read_text(encoding="utf-8"))
    checkpoint = output / "frozen_ablation_models.pt"
    if frozen["r005_validation_sha256"] != sha256_file(reference / "validation.json"):
        raise ValueError("R005 configuration changed after freezing R006")
    if frozen["r005_paired_errors_sha256"] != sha256_file(reference / "paired_errors.npz"):
        raise ValueError("R005 paired errors changed after freezing R006")
    if frozen["checkpoint_sha256"] != sha256_file(checkpoint):
        raise ValueError("R006 model bundle does not match frozen settings")
    if frozen["active_features"] != {key: list(value) for key, value in ACTIVE_FEATURES.items()}:
        raise ValueError("R006 feature mask changed after training")

    states = torch.load(checkpoint, map_location="cpu", weights_only=True)
    seeds = config["model_seeds"]
    models = {name: restore_models(states[name], seeds) for name in ACTIVE_FEATURES}
    seed_errors, handcrafted = evaluate_paired_errors(reference, config, models)
    expected = (len(TEST_CONDITIONS), len(VARIANTS), len(WEIGHT_MODES), len(seeds), TEST_SIZE_PER_CONDITION)
    if seed_errors.shape != expected or not np.isfinite(seed_errors).all():
        raise AssertionError("Incomplete or nonfinite ablation results")
    report = summarize(seed_errors, handcrafted, seeds)
    np.savez_compressed(
        output / "paired_errors.npz",
        conditions=np.array(TEST_CONDITIONS),
        variants=np.array(VARIANTS),
        modes=np.array(WEIGHT_MODES),
        model_seeds=np.array(seeds),
        learned_seed_errors_deg=seed_errors,
        handcrafted_errors_deg=handcrafted,
    )
    write_json(output / "results.json", {
        "status": "completed",
        "validation_sha256": sha256_file(validation_path),
        "r005_test_alignment_verified": True,
        "sharpening_exponent": config["sharpening_exponent"],
        **report,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })
    print(f"Evaluated {len(VARIANTS)} model variants on all {len(TEST_CONDITIONS)} R005 conditions.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("refine-logs/R005"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "train":
        train(args.output, args.reference)
    else:
        evaluate(args.output, args.reference)


if __name__ == "__main__":
    main()
