"""Fit a shared edge reliability model while keeping the spectral solver fixed."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from .baselines import MIN_EDGE_WEIGHT
from .model import phase_error_degrees, relative_phases, synchronize_spectral

LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 30


def sharpen_edge_weights(
    weights: npt.NDArray[np.float64], exponent: float
) -> npt.NDArray[np.float64]:
    """Increase relative weight contrast while preserving the spectral weight floor."""
    relative_weights = weights / weights.max(axis=-1, keepdims=True)
    return np.clip(relative_weights**exponent, MIN_EDGE_WEIGHT, 1)


def reliability_targets(edge_phases, true_node_phases) -> npt.NDArray[np.float64]:
    residual = edge_phases - relative_phases(true_node_phases)
    return (1 + np.cos(residual)) / 2


class EdgeReliabilityMLP(nn.Module):
    def __init__(self, feature_mean: torch.Tensor, feature_scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.network = nn.Sequential(
            nn.Linear(feature_mean.numel(), 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        standardized = (features - self.feature_mean) / self.feature_scale
        return self.network(standardized).squeeze(-1)

    @torch.inference_mode()
    def edge_weights(self, features: torch.Tensor) -> npt.NDArray[np.float64]:
        scores = self(features).cpu().numpy().astype(np.float64)
        return scores.clip(MIN_EDGE_WEIGHT, 1)


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_mse: float
    validation_error_deg: float
    affected_validation_error_deg: float


def fit_reliability_model(
    training_features: npt.NDArray[np.float64],
    training_targets: npt.NDArray[np.float64],
    validation: tuple,
    *,
    seed: int,
) -> tuple[EdgeReliabilityMLP, list[EpochMetrics], int]:
    """Train on simulated labels and pick the epoch by affected validation error."""
    val_phases, val_features, val_truth, val_multipath_counts = validation
    x_train = torch.as_tensor(training_features, dtype=torch.float32)
    y_train = torch.as_tensor(training_targets, dtype=torch.float32)
    x_validation = torch.as_tensor(val_features, dtype=torch.float32)
    affected = val_multipath_counts > 0

    flattened = x_train.reshape(-1, x_train.shape[-1])
    feature_mean = flattened.mean(dim=0)
    feature_scale = flattened.std(dim=0, unbiased=False).clamp_min(1e-6)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = EdgeReliabilityMLP(feature_mean, feature_scale)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    @torch.inference_mode()
    def evaluate(epoch: int) -> EpochMetrics:
        model.eval()
        loss = criterion(model(x_train), y_train).item()
        val_estimate = synchronize_spectral(val_phases, model.edge_weights(x_validation))
        errors = phase_error_degrees(val_estimate, val_truth)
        return EpochMetrics(epoch, loss, float(errors.mean()), float(errors[affected].mean()))

    history = [evaluate(0)]
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for indices in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()
        metrics = evaluate(epoch)
        history.append(metrics)
        if metrics.affected_validation_error_deg < history[best_epoch].affected_validation_error_deg:
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model.eval(), history, best_epoch
