"""Observation-based mixing of spectral calibration weights."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

from .baselines import handcrafted_weights, normalize_edge_weights, observation_features
from .model import estimate_center_snr
from .run_r005 import BaselineSettings, load_models
from .run_r006 import read_reference

RULE_PENALTIES = (2, 4, 8)
RULE_BRANCH_NAMES = ("equal", "snr", "cemp") + tuple(
    f"handcrafted_{penalty}" for penalty in RULE_PENALTIES
)


def observed_snr_db(observations: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]:
    """Take the median of the linear link SNR estimates before converting to dB."""
    median_snr = np.median(estimate_center_snr(observations), axis=-1)
    # A noiseless link can have infinite estimated SNR. Keep q finite for the gate.
    return 10 * np.log10(np.clip(median_snr, 1e-6, np.finfo(np.float64).max))


def snr_gate(snr_db: npt.ArrayLike, center_db: float, width_db: float) -> npt.NDArray[np.float64]:
    """Return the low-SNR branch fraction with a stable logistic calculation."""
    if not np.isfinite(center_db) or not np.isfinite(width_db) or width_db <= 0:
        raise ValueError("The gate requires a finite center and a positive finite width")
    offset = (np.asarray(snr_db, dtype=float) - center_db) / width_db
    return np.exp(-np.logaddexp(0, offset))


def mix_edge_weights(
    low_snr_weights: npt.ArrayLike,
    high_snr_weights: npt.ArrayLike,
    low_snr_fraction: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Blend two weight vectors using a per-snapshot fraction or a constant."""
    fraction = np.asarray(low_snr_fraction, dtype=float)[..., None]
    if not ((fraction >= 0) & (fraction <= 1)).all():
        raise ValueError("The low-SNR fraction must be in [0, 1]")
    return fraction * np.asarray(low_snr_weights) + (1 - fraction) * np.asarray(high_snr_weights)


@dataclass(frozen=True)
class AdaptiveInputs:
    """Common phase observations and weights reusable across gate choices."""

    edge_phases: npt.NDArray[np.float64]
    snr_db: npt.NDArray[np.float64]
    handcrafted: npt.NDArray[np.float64]
    learned: npt.NDArray[np.float64]
    rule_branches: dict[str, float | npt.NDArray[np.float64]]


class AdaptiveCalibrator:
    def __init__(self, reference: Path) -> None:
        config, _ = read_reference(reference)
        self.seeds = config["model_seeds"]
        self.models = load_models(reference / "frozen_models.pt", self.seeds)
        self.settings = BaselineSettings(**config["baseline_settings"])
        self.sharpening_exponent = config["sharpening_exponent"]

    def prepare(self, observations: npt.NDArray[np.complex128]) -> AdaptiveInputs:
        phases, features = observation_features(observations)
        reference = self.settings.weights(phases, features)
        tensor = torch.as_tensor(features, dtype=torch.float32)
        learned = np.stack([model.edge_weights(tensor) for model in self.models])
        rule_branches = {name: reference[name] for name in ("equal", "snr", "cemp")}
        for penalty in RULE_PENALTIES:
            rule_branches[f"handcrafted_{penalty}"] = handcrafted_weights(features, (penalty, 0, 0))
        return AdaptiveInputs(
            edge_phases=phases,
            snr_db=observed_snr_db(observations),
            handcrafted=reference["handcrafted"],
            learned=normalize_edge_weights(learned),
            rule_branches=rule_branches,
        )
