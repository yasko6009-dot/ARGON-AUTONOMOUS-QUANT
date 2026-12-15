import numpy as np


def exponential_half_life_weights(times):
    timestamps = np.asarray(times, dtype=np.float64)
    if (
        timestamps.ndim != 1
        or timestamps.size == 0
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) < 0)
    ):
        raise ValueError("timestamps must be a non-empty, ordered finite vector")

    span = timestamps[-1] - timestamps[0]
    if span <= 0:
        return np.ones(timestamps.size, dtype=np.float64)

    half_life = span / 2.0
    return np.exp2((timestamps - timestamps[-1]) / half_life)


def fit_weighted_ridge(design, target, weights, alpha):
    matrix = np.asarray(design, dtype=np.float64)
    values = np.asarray(target, dtype=np.float64)
    sample_weights = np.asarray(weights, dtype=np.float64)
    if (
        matrix.ndim != 2
        or values.ndim != 1
        or sample_weights.ndim != 1
        or matrix.shape[0] != values.size
        or values.size != sample_weights.size
        or values.size == 0
        or not np.isfinite(matrix).all()
        or not np.isfinite(values).all()
        or not np.isfinite(sample_weights).all()
        or np.any(sample_weights <= 0)
        or not np.isfinite(alpha)
        or alpha < 0
    ):
        raise ValueError("invalid weighted ridge inputs")

    sample_weights = sample_weights * (
        sample_weights.size / sample_weights.sum()
    )
    root_weights = np.sqrt(sample_weights)
    weighted_matrix = matrix * root_weights[:, None]
    weighted_values = values * root_weights

    regularizer = alpha * np.eye(matrix.shape[1])
    regularizer[0, 0] = 1e-8

    return np.linalg.solve(
        weighted_matrix.T @ weighted_matrix + regularizer,
        weighted_matrix.T @ weighted_values,
    )


def fit_recency_weighted_ridge(design, target, times, training_mask, alpha):
    matrix = np.asarray(design, dtype=np.float64)
    values = np.asarray(target, dtype=np.float64)
    timestamps = np.asarray(times, dtype=np.float64)
    mask = np.asarray(training_mask, dtype=bool)
    if (
        matrix.ndim != 2
        or values.ndim != 1
        or timestamps.ndim != 1
        or mask.ndim != 1
        or matrix.shape[0] != values.size
        or values.size != timestamps.size
        or timestamps.size != mask.size
        or not mask.any()
    ):
        raise ValueError("invalid temporal training inputs")

    selected_times = timestamps[mask]
    weights = exponential_half_life_weights(selected_times)
    return fit_weighted_ridge(
        matrix[mask], values[mask], weights, alpha
    )
