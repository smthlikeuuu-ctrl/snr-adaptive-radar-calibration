"""Complex calibration snapshots and spectral synchronization."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

NODE_COUNT = 4
EDGE_START, EDGE_END = np.triu_indices(NODE_COUNT, k=1)
EDGE_COUNT = len(EDGE_START)
FREQUENCIES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
CENTER_FREQUENCY = len(FREQUENCIES) // 2
REPEAT_COUNT = 8
SINGLE_REFLECTION_AMPLITUDE = (0.5, 1.5)
DOUBLE_REFLECTION_AMPLITUDE = (0.35, 1.0)


@dataclass(frozen=True)
class CalibrationBatch:
    """Observations are indexed by snapshot, edge, frequency, and repeat."""

    node_phases: npt.NDArray[np.float64]
    observations: npt.NDArray[np.complex128]
    noise_power: npt.NDArray[np.float64]
    multipath_edges: npt.NDArray[np.bool_]


def simulate_calibration(
    rng: np.random.Generator,
    snapshot_count: int,
    nominal_snr_db: float | npt.NDArray[np.float64] | None,
    multipath_edge_count: int = 0,
    *,
    reflections_per_edge: int = 1,
) -> CalibrationBatch:
    """Draw snapshots with one or two reflections per selected edge.

    Pass a scalar or one nominal SNR per snapshot. None disables additive noise.
    """
    if snapshot_count < 1:
        raise ValueError("snapshot_count must be positive")
    if not 0 <= multipath_edge_count <= EDGE_COUNT:
        raise ValueError(f"multipath_edge_count must be between 0 and {EDGE_COUNT}")
    if reflections_per_edge not in (1, 2):
        raise ValueError("reflections_per_edge must be one or two")

    edge_shape = (snapshot_count, EDGE_COUNT)
    node_phases = rng.uniform(-np.pi, np.pi, (snapshot_count, NODE_COUNT))
    edge_order = rng.random(edge_shape).argsort(axis=-1)
    multipath_edges = np.zeros(edge_shape, dtype=bool)
    np.put_along_axis(
        multipath_edges, edge_order[:, :multipath_edge_count], True, axis=-1
    )
    amplitude_range = (
        SINGLE_REFLECTION_AMPLITUDE if reflections_per_edge == 1 else DOUBLE_REFLECTION_AMPLITUDE
    )
    reflection = sample_reflection(rng, multipath_edges, amplitude_range)

    snr_offset_db = rng.uniform(-3, 3, edge_shape)
    noise_power = np.zeros(edge_shape)
    if nominal_snr_db is not None:
        nominal_snr = np.broadcast_to(nominal_snr_db, (snapshot_count,))
        noise_power = np.power(10.0, -(nominal_snr[:, None] + snr_offset_db) / 10)
    shape = (*edge_shape, len(FREQUENCIES), REPEAT_COUNT)
    normal_noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    noise = normal_noise * np.sqrt(noise_power[..., None, None] / 2)
    # Sample the extra reflection after the noise so seeded single- and
    # double-reflection trials can share the same phase, edge, and noise draws.
    if reflections_per_edge == 2:
        reflection += sample_reflection(rng, multipath_edges, amplitude_range)
    direct_path = np.exp(1j * relative_phases(node_phases))
    response = direct_path[..., None] * (1 + reflection)
    return CalibrationBatch(node_phases, response[..., None] + noise, noise_power, multipath_edges)


def sample_reflection(
    rng: np.random.Generator,
    multipath_edges: npt.NDArray[np.bool_],
    amplitude_range: tuple[float, float],
) -> npt.NDArray[np.complex128]:
    edge_shape = multipath_edges.shape
    amplitude = rng.uniform(*amplitude_range, size=edge_shape) * multipath_edges
    phase = rng.uniform(-np.pi, np.pi, edge_shape)
    delay = rng.uniform(0.2, 0.6, edge_shape)
    return amplitude[..., None] * np.exp(
        1j * (phase[..., None] - 2 * np.pi * delay[..., None] * FREQUENCIES)
    )


def center_observations(observations: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
    return observations[..., CENTER_FREQUENCY, :]


def observed_edge_phases(observations: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]:
    return np.angle(center_observations(observations).mean(axis=-1))


def estimate_center_snr(observations: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]:
    """Estimate the center-frequency signal-to-noise ratio in linear units."""
    center = center_observations(observations)
    noise_power = np.var(center, axis=-1, ddof=1)
    signal_power = np.maximum(np.abs(center.mean(axis=-1)) ** 2 - noise_power / REPEAT_COUNT, 0)
    snr = np.full_like(signal_power, np.inf)
    return np.divide(signal_power, noise_power, out=snr, where=noise_power > 0)


def relative_phases(node_phases: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return node_phases[..., EDGE_START] - node_phases[..., EDGE_END]


def synchronize_equal_weight(edge_phases: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return synchronize_spectral(edge_phases, 1.0)


def synchronize_spectral(
    edge_phases: npt.NDArray[np.float64],
    edge_weights: float | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Recover node phases up to a common offset using Hermitian eigendecomposition."""
    phasors = edge_weights * np.exp(1j * edge_phases)
    matrix = np.zeros((*phasors.shape[:-1], NODE_COUNT, NODE_COUNT), dtype=np.complex128)
    matrix[..., EDGE_START, EDGE_END] = phasors
    matrix[..., EDGE_END, EDGE_START] = phasors.conj()
    _, eigenvectors = np.linalg.eigh(matrix)
    return np.angle(eigenvectors[..., :, -1])


def phase_error_degrees(
    estimated_phases: npt.NDArray[np.float64],
    true_phases: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the mean wrapped absolute pairwise error per snapshot, in degrees."""
    error = relative_phases(estimated_phases) - relative_phases(true_phases)
    wrapped_error = np.angle(np.exp(1j * error))
    return np.rad2deg(np.abs(wrapped_error)).mean(axis=-1)
