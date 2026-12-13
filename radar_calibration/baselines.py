"""Observation-only features and conventional spectral edge weights."""

import numpy as np
import numpy.typing as npt

from .model import (
    EDGE_COUNT,
    EDGE_END,
    EDGE_START,
    NODE_COUNT,
    center_observations,
    estimate_center_snr,
    observed_edge_phases,
)

FEATURE_NAMES = ("bounded_snr", "frequency_dispersion", "repeat_dispersion", "triangle_discrepancy")
MIN_EDGE_WEIGHT = 0.02
OTHER_NODES = np.array([
    [node for node in range(NODE_COUNT) if node not in (i, j)]
    for i, j in zip(EDGE_START, EDGE_END)
])
EDGE_INDEX = np.full((NODE_COUNT, NODE_COUNT), -1, dtype=int)
EDGE_INDEX[EDGE_START, EDGE_END] = EDGE_INDEX[EDGE_END, EDGE_START] = np.arange(EDGE_COUNT)
LEFT_EDGES = EDGE_INDEX[EDGE_START[:, None], OTHER_NODES]
RIGHT_EDGES = EDGE_INDEX[EDGE_END[:, None], OTHER_NODES]


def triangle_distances(edge_phases: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the normalized circular distance for both triangles around each edge."""
    phases = np.zeros((*edge_phases.shape[:-1], NODE_COUNT, NODE_COUNT))
    phases[..., EDGE_START, EDGE_END] = edge_phases
    phases[..., EDGE_END, EDGE_START] = -edge_phases
    residual = (
        edge_phases[..., None]
        + phases[..., EDGE_END[:, None], OTHER_NODES]
        - phases[..., EDGE_START[:, None], OTHER_NODES]
    )
    return np.abs(np.angle(np.exp(1j * residual))) / np.pi


def observation_features(
    observations: npt.NDArray[np.complex128],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return shared edge phases and the four calibration features in FEATURE_NAMES order."""
    phases = observed_edge_phases(observations)
    snr = estimate_center_snr(observations)
    bounded_snr = 1 - 1 / (1 + snr)
    frequency_phasors = np.exp(1j * np.angle(observations.mean(axis=-1)))
    repeat_phasors = np.exp(1j * np.angle(center_observations(observations)))
    frequency_dispersion = np.clip(1 - np.abs(frequency_phasors.mean(axis=-1)), 0, 1)
    repeat_dispersion = np.clip(1 - np.abs(repeat_phasors.mean(axis=-1)), 0, 1)
    triangle_discrepancy = triangle_distances(phases).mean(axis=-1)
    return phases, np.stack(
        (bounded_snr, frequency_dispersion, repeat_dispersion, triangle_discrepancy), axis=-1
    )


def normalize_edge_weights(scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Scale the best weight to one and use equal weights if all scores vanish."""
    maximum = scores.max(axis=-1, keepdims=True)
    relative = np.divide(scores, maximum, out=np.ones_like(scores), where=maximum > 0)
    return np.maximum(relative, MIN_EDGE_WEIGHT)


def snr_weights(features: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return normalize_edge_weights(features[..., 0])


def handcrafted_weights(
    features: npt.NDArray[np.float64],
    penalties: tuple[float, float, float],
) -> npt.NDArray[np.float64]:
    discrepancy = features[..., 1:] @ np.asarray(penalties, dtype=float)
    return normalize_edge_weights(features[..., 0] * np.exp(-discrepancy))


def cemp_weights(
    distances: npt.NDArray[np.float64],
    beta_schedule: tuple[float, ...],
    weight_beta: float,
) -> npt.NDArray[np.float64]:
    """Estimate corruption by CEMP-B and return positive spectral edge weights.

    See Lerman and Shi, doi:10.1007/s10208-021-09532-w, Eq. 37.
    """
    corruption = distances.mean(axis=-1)
    for beta in beta_schedule:
        neighbor_corruption = corruption[..., LEFT_EDGES] + corruption[..., RIGHT_EDGES]
        relative = neighbor_corruption - neighbor_corruption.min(axis=-1, keepdims=True)
        reliability = np.exp(-beta * relative)
        corruption = (reliability * distances).sum(axis=-1) / reliability.sum(axis=-1)

    relative_corruption = corruption - corruption.min(axis=-1, keepdims=True)
    return normalize_edge_weights(np.exp(-weight_beta * relative_corruption))
