"""Balanced synthetic calibration data for training and validation."""

import numpy as np
import numpy.typing as npt

from .baselines import FEATURE_NAMES, observation_features
from .model import EDGE_COUNT, simulate_calibration


def sample_calibration_dataset(
    seed: np.random.SeedSequence, size: int
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
]:
    """Return observed phases, features, true node phases, and multipath counts."""
    if size < 3:
        raise ValueError("At least three snapshots are required to balance the conditions")
    rng = np.random.default_rng(seed)
    feature_batches, phase_batches, truth_batches = [], [], []
    group_sizes = np.full(3, size // 3)
    group_sizes[:size % 3] += 1
    groups = np.repeat(np.arange(3), group_sizes)
    for multipath_edges, subset_size in enumerate(group_sizes):
        nominal_snr = rng.uniform(-5, 15, subset_size)
        batch = simulate_calibration(rng, subset_size, nominal_snr, multipath_edges)
        edge_phases, features = observation_features(batch.observations)
        np.testing.assert_array_equal(edge_phases.shape, (subset_size, EDGE_COUNT))
        np.testing.assert_array_equal(features.shape, (subset_size, EDGE_COUNT, len(FEATURE_NAMES)))
        if not np.isfinite(features).all() or not ((features >= 0) & (features <= 1)).all():
            raise AssertionError("Observation features must be finite and bounded")
        effective_offsets = -10 * np.log10(batch.noise_power) - nominal_snr[:, None]
        if np.max(np.abs(effective_offsets)) > 3 + 1e-12:
            raise AssertionError("Per-edge noise power does not match the assigned nominal SNR")
        phase_batches.append(edge_phases)
        feature_batches.append(features)
        truth_batches.append(batch.node_phases)
    return (
        np.concatenate(phase_batches),
        np.concatenate(feature_batches),
        np.concatenate(truth_batches),
        groups,
    )
