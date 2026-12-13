"""Load the frozen R005 calibrators and the exploratory input-matched variant."""

import json
from pathlib import Path

import numpy as np
import torch

from .baselines import observation_features
from .learning import sharpen_edge_weights
from .model import CalibrationBatch, synchronize_spectral
from .run_r005 import BaselineSettings, load_models, restore_models, sha256_file
from .run_r006 import mask_features, read_reference

EXPLORATORY_VARIANT = "snr_and_frequency"
INPUT_MATCHED_METHOD = "mlp_snr_frequency_sharpened"


class FrozenCalibrators:
    def __init__(self, reference: Path, ablation: Path) -> None:
        config, _ = read_reference(reference)
        self.exponent = config["sharpening_exponent"]
        self.settings = BaselineSettings(**config["baseline_settings"])
        self.seeds = config["model_seeds"]
        self.models = load_models(reference / "frozen_models.pt", self.seeds)

        ablation_config = json.loads((ablation / "validation.json").read_text(encoding="utf-8"))
        if ablation_config["r005_validation_sha256"] != sha256_file(reference / "validation.json"):
            raise ValueError("R006 model was not trained against the supplied R005 settings")
        if ablation_config["model_seeds"] != self.seeds or ablation_config["sharpening_exponent"] != self.exponent:
            raise ValueError("R005 and R006 use different seeds or weight transformations")
        checkpoint = ablation / "frozen_ablation_models.pt"
        if sha256_file(checkpoint) != ablation_config["checkpoint_sha256"]:
            raise ValueError("The exploratory R006 checkpoint does not match frozen settings")
        states = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.input_matched_models = restore_models(states[EXPLORATORY_VARIANT], self.seeds)

    def estimate(self, batch: CalibrationBatch) -> dict[str, np.ndarray]:
        phases, features = observation_features(batch.observations)
        weights = self.settings.weights(phases, features)
        tensor = torch.as_tensor(features, dtype=torch.float32)
        learned = np.stack([model.edge_weights(tensor) for model in self.models])
        matched = torch.as_tensor(mask_features(features, EXPLORATORY_VARIANT), dtype=torch.float32)
        matched_weights = np.stack([model.edge_weights(matched) for model in self.input_matched_models])
        weights.update({
            "mlp": learned,
            "mlp_sharpened": sharpen_edge_weights(learned, self.exponent),
            INPUT_MATCHED_METHOD: sharpen_edge_weights(matched_weights, self.exponent),
        })
        return {
            name: synchronize_spectral(phases, edge_weights)
            for name, edge_weights in weights.items()
        }
