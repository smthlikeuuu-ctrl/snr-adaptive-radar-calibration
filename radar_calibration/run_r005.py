"""Train and freeze R005 settings, or evaluate the frozen settings on the main test."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .baselines import (
    FEATURE_NAMES,
    cemp_weights,
    handcrafted_weights,
    observation_features,
    snr_weights,
    triangle_distances,
)
from .dataset import sample_calibration_dataset
from .learning import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    EdgeReliabilityMLP,
    fit_reliability_model,
    reliability_targets,
    sharpen_edge_weights,
)
from .model import phase_error_degrees, simulate_calibration, synchronize_spectral

MODEL_SEEDS = (11, 22, 33)
TRAINING_SIZE = 20_000
VALIDATION_SIZES = (900, 300, 300, 600, 600, 600, 700)
TEST_SIZE_PER_CONDITION = 2_000
TEST_CONDITIONS = tuple(product((-5, 0, 5, 10, 15), (0, 1, 2)))
SHARPENING_EXPONENT = 32
HANDCRAFTED_GRID = (0, 2, 4, 8, 16, 32)
CEMP_BETA_GRID = (2, 4, 8, 16, 32, 64)
CEMP_SCHEDULE = tuple(1.2**iteration for iteration in range(21))
BOOTSTRAP_SEED = 311
BOOTSTRAP_REPEATS = 5000
REFERENCE_METHODS = ("equal", "snr", "handcrafted", "cemp")
LEARNED_METHODS = ("mlp", "mlp_sharpened")
METHODS = REFERENCE_METHODS + LEARNED_METHODS


@dataclass(frozen=True)
class BaselineSettings:
    handcrafted_penalties: tuple[float, float, float]
    cemp_final_beta: float

    def weights(self, phases, features) -> dict:
        return {
            "equal": 1.0,
            "snr": snr_weights(features),
            "handcrafted": handcrafted_weights(features, self.handcrafted_penalties),
            "cemp": cemp_weights(triangle_distances(phases), CEMP_SCHEDULE, self.cemp_final_beta),
        }


def evaluate_weights(phases, truth, weights) -> np.ndarray:
    return phase_error_degrees(synchronize_spectral(phases, weights), truth)


def fit_baselines(validation: tuple) -> tuple[BaselineSettings, dict]:
    phases, features, truth, multipath = validation
    affected = multipath > 0
    phases, features, truth = phases[affected], features[affected], truth[affected]
    distances = triangle_distances(phases)
    penalties = min(
        product(HANDCRAFTED_GRID, repeat=3),
        key=lambda values: evaluate_weights(
            phases, truth, handcrafted_weights(features, values)
        ).mean(),
    )
    cemp_beta = min(
        CEMP_BETA_GRID,
        key=lambda beta: evaluate_weights(
            phases, truth, cemp_weights(distances, CEMP_SCHEDULE, beta)
        ).mean(),
    )
    settings = BaselineSettings(penalties, cemp_beta)
    scores = {
        method: float(evaluate_weights(phases, truth, weights).mean())
        for method, weights in settings.weights(phases, features).items()
    }
    return settings, scores


def write_json(path: Path, contents: dict) -> None:
    text = json.dumps(contents, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def development_data() -> tuple:
    training_seed = np.random.SeedSequence(101, spawn_key=(1,))
    validation_splits = [
        sample_calibration_dataset(np.random.SeedSequence(102, spawn_key=(stream,)), size)
        for stream, size in enumerate(VALIDATION_SIZES)
    ]
    validation = tuple(np.concatenate(batches, axis=0) for batches in zip(*validation_splits))
    training = sample_calibration_dataset(training_seed, TRAINING_SIZE)
    return training_seed, training, validation


def train(output: Path) -> None:
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    training_seed, training, validation = development_data()
    train_phases, train_features, train_truth, _ = training
    train_targets = reliability_targets(train_phases, train_truth)
    settings, reference_scores = fit_baselines(validation)
    selected_reference = min(reference_scores, key=reference_scores.__getitem__)
    print(f"Selected validation reference: {selected_reference}", flush=True)

    learned_states = {}
    training_logs = {}
    for seed in MODEL_SEEDS:
        model, history, best_epoch = fit_reliability_model(
            train_features, train_targets, validation, seed=seed
        )
        metrics = [asdict(epoch) for epoch in history]
        if not np.isfinite(np.array([list(row.values()) for row in metrics])).all():
            raise AssertionError(f"Seed {seed} produced nonfinite training metrics")
        learned_states[seed] = model.state_dict()
        training_logs[str(seed)] = {"best_epoch": best_epoch, "epoch_metrics": metrics}
        print(f"Model seed {seed}: selected epoch {best_epoch}", flush=True)

    checkpoint = output / "frozen_models.pt"
    torch.save(learned_states, checkpoint)
    write_json(output / "validation.json", {
        "stage": "frozen_before_test",
        "device": "cpu",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": str(torch.__version__),
        "feature_names": FEATURE_NAMES,
        "training_seed": training_seed.entropy,
        "training_spawn_key": training_seed.spawn_key,
        "training_size": TRAINING_SIZE,
        "validation_seed": 102,
        "validation_stream_sizes": VALIDATION_SIZES,
        "model_seeds": MODEL_SEEDS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "sharpening_exponent": SHARPENING_EXPONENT,
        "handcrafted_grid": HANDCRAFTED_GRID,
        "cemp_beta_grid": CEMP_BETA_GRID,
        "cemp_schedule": CEMP_SCHEDULE,
        "baseline_settings": asdict(settings),
        "reference_validation_mean_affected_deg": reference_scores,
        "selected_reference": selected_reference,
        "frozen_models_sha256": sha256_file(checkpoint),
        "training": training_logs,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })


def restore_models(states: dict, seed_order: list[int]) -> list[EdgeReliabilityMLP]:
    models = []
    for seed in seed_order:
        state = states[seed]
        model = EdgeReliabilityMLP(state["feature_mean"], state["feature_scale"])
        model.load_state_dict(state)
        models.append(model.eval())
    return models


def load_models(path: Path, seed_order: list[int]) -> list[EdgeReliabilityMLP]:
    return restore_models(torch.load(path, map_location="cpu", weights_only=True), seed_order)


def test_batches():
    test_streams = np.random.SeedSequence(103).spawn(len(TEST_CONDITIONS))
    for (snr, multipath_count), seed in zip(TEST_CONDITIONS, test_streams):
        yield simulate_calibration(
            np.random.default_rng(seed), TEST_SIZE_PER_CONDITION, snr, multipath_count
        )


def learned_errors(phases, features, truth, models, exponent: int) -> np.ndarray:
    tensor_features = torch.as_tensor(features, dtype=torch.float32)
    per_seed_weights = np.stack([model.edge_weights(tensor_features) for model in models])
    weights = np.stack((per_seed_weights, sharpen_edge_weights(per_seed_weights, exponent)))
    return evaluate_weights(phases, truth, weights)


def evaluate_conditions(settings: BaselineSettings, models: list[EdgeReliabilityMLP], exponent: int):
    error_rows = []
    learned_rows = []
    for batch in test_batches():
        phases, features = observation_features(batch.observations)
        reference_errors = [
            evaluate_weights(phases, batch.node_phases, values)
            for values in settings.weights(phases, features).values()
        ]
        estimates = learned_errors(phases, features, batch.node_phases, models, exponent)
        learned_rows.append(estimates)
        error_rows.append(np.concatenate((np.stack(reference_errors), estimates.mean(axis=1))))
    return np.stack(error_rows), np.stack(learned_rows)


def metrics(errors: np.ndarray) -> dict:
    return {"mean_deg": float(errors.mean()), "p90_deg": float(np.quantile(errors, 0.9))}


def bootstrap_paired_means(differences: np.ndarray, *, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Draw shared paired resamples independently within each test condition."""
    streams = np.random.SeedSequence(seed).spawn(len(differences))
    reps = np.empty((*differences.shape[:2], BOOTSTRAP_REPEATS))
    for condition, (values, seed) in enumerate(zip(differences, streams)):
        rng = np.random.default_rng(seed)
        sample_size = values.shape[-1]
        for start in range(0, BOOTSTRAP_REPEATS, 250):
            end = min(start + 250, BOOTSTRAP_REPEATS)
            indices = rng.integers(sample_size, size=(end - start, sample_size))
            reps[condition, :, start:end] = values[:, indices].mean(axis=-1)
    return reps


def summarize(errors, per_seed, reference: str, seeds: list[int]) -> dict:
    reference_errors = errors[:, METHODS.index(reference)]
    paired = errors[:, -len(LEARNED_METHODS):, :] - reference_errors[:, None, :]
    resamples = bootstrap_paired_means(paired)

    def summarize_slice(indices):
        methods = {
            method: metrics(errors[indices, index, :])
            for index, method in enumerate(METHODS)
        }
        for index, method in enumerate(LEARNED_METHODS):
            draws = resamples[indices, index, :].mean(axis=0)
            methods[method]["paired_delta_vs_reference_deg"] = float(paired[indices, index, :].mean())
            methods[method]["paired_ci95_deg"] = np.quantile(draws, [0.025, 0.975]).tolist()
            methods[method]["per_training_seed"] = {
                str(seed): metrics(per_seed[indices, index, seed_index, :])
                for seed_index, seed in enumerate(seeds)
            }
        return methods

    condition_rows = [
        {
            "nominal_calibration_snr_db": snr,
            "multipath_edges": count,
            "spawn_key": [index],
            "methods": summarize_slice([index]),
        }
        for index, (snr, count) in enumerate(TEST_CONDITIONS)
    ]
    affected = [index for index, (_, count) in enumerate(TEST_CONDITIONS) if count > 0]
    clean = [index for index, (_, count) in enumerate(TEST_CONDITIONS) if count == 0]
    aggregate = summarize_slice(affected)
    return {
        "affected": aggregate,
        "clean": summarize_slice(clean),
        "conditions": condition_rows,
        "primary_claim_supported": aggregate["mlp"]["paired_ci95_deg"][1] < 0,
    }


def evaluate(output: Path) -> None:
    start = perf_counter()
    freeze_path = output / "validation.json"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    checkpoint = output / "frozen_models.pt"
    if frozen["stage"] != "frozen_before_test" or sha256_file(checkpoint) != frozen["frozen_models_sha256"]:
        raise ValueError("The model bundle must match the settings frozen before testing")
    if frozen["cemp_schedule"] != list(CEMP_SCHEDULE) or frozen["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("The evaluation code does not match the frozen configuration")
    seeds = frozen["model_seeds"]
    reference = frozen["selected_reference"]
    settings = BaselineSettings(**frozen["baseline_settings"])
    models = load_models(checkpoint, seeds)
    errors, per_seed = evaluate_conditions(settings, models, frozen["sharpening_exponent"])
    expected_shape = (len(TEST_CONDITIONS), len(METHODS), TEST_SIZE_PER_CONDITION)
    if errors.shape != expected_shape or not np.isfinite(errors).all() or not np.isfinite(per_seed).all():
        raise AssertionError("Incomplete or nonfinite test results")
    report = summarize(errors, per_seed, reference, seeds)
    np.savez_compressed(
        output / "paired_errors.npz",
        conditions=np.array(TEST_CONDITIONS),
        methods=np.array(METHODS),
        learned_methods=np.array(LEARNED_METHODS),
        model_seeds=np.array(seeds),
        errors_deg=errors,
        learned_seed_errors_deg=per_seed,
    )
    write_json(output / "results.json", {
        "status": "completed",
        "validation_sha256": sha256_file(freeze_path),
        "selected_reference": reference,
        "test_seed": 103,
        "snapshot_count_per_condition": TEST_SIZE_PER_CONDITION,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        **report,
        "elapsed_seconds": round(perf_counter() - start, 6),
    })
    print(f"Evaluated {len(TEST_CONDITIONS) * TEST_SIZE_PER_CONDITION} paired test snapshots.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "train":
        train(args.output)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
