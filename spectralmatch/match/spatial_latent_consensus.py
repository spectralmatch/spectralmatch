"""Fit a common radiometric scale using stable overlap quantiles."""

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr


def _weighted_quantiles(samples, weights, percentiles):
    positive = weights > 0
    samples, weights = samples[positive], weights[positive]
    quantiles = []
    for band in samples.T:
        order = np.argsort(band, kind='stable')
        ordered_weights = weights[order]
        positions = (np.cumsum(ordered_weights) - ordered_weights / 2) / ordered_weights.sum()
        quantiles.append(np.interp(percentiles, positions, band[order]))
    return np.asarray(quantiles)


def _edge_weights(scenes, support, scene_count):
    """Scale support so each component has unit mean incident weight per scene."""
    graph = coo_matrix(
        (np.ones(len(scenes)), (scenes[:, 0], scenes[:, 1])),
        shape=(scene_count, scene_count),
    ).tocsr()
    _, component = connected_components(graph, directed=False)
    incident = np.bincount(scenes.ravel(), weights=np.repeat(support, 2))
    mean_incident = np.bincount(component, weights=incident) / np.bincount(component)
    return support / mean_incident[component[scenes[:, 0]]]


def _regularization(knot_counts, starts, identity_weight):
    identity = diags(np.repeat(np.sqrt(identity_weight / knot_counts), knot_counts))
    columns, scales = [], []
    for start, count in zip(starts, knot_counts):
        if count > 2:
            columns.extend(np.arange(start, start + count - 2))
            scales.extend(np.full(count - 2, np.sqrt(0.01 / (count - 2))))
    columns = np.asarray(columns, dtype=np.intp)
    scales = np.asarray(scales)
    smoothness = coo_matrix(
        (
            (scales[:, None] * [1, -2, 1]).ravel(),
            (np.repeat(np.arange(len(columns)), 3), (columns[:, None] + [0, 1, 2]).ravel()),
        ),
        shape=(len(columns), identity.shape[1]),
    )
    return vstack((identity, smoothness), format="csr")


def _fit_band(values, scene_positions, row_weight, identity_weight):
    """Solve for curve displacements, so zero is the original radiometry."""
    knots = []
    for position in scene_positions:
        samples = values[position]
        low, high = samples.min(), samples.max()
        knots.append(np.linspace(low, high, 33) if high > low else np.array([low]))
    knot_counts = np.array([len(x) for x in knots])
    starts = np.r_[0, np.cumsum(knot_counts[:-1])]

    lower = np.empty(values.shape, dtype=np.intp)
    fraction = np.zeros_like(values)
    for position, levels, start in zip(scene_positions, knots, starts):
        if len(levels) == 1:
            lower[position] = start
            continue
        samples = values[position]
        interval = (np.searchsorted(levels, samples, side="right") - 1).clip(0, len(levels) - 2)
        lower[position] = start + interval
        fraction[position] = (samples - levels[interval]) / (levels[interval + 1] - levels[interval])

    upper = lower.copy()
    for position, count in zip(scene_positions, knot_counts):
        upper[position] += count > 1
    columns = np.stack((lower[:, 0], upper[:, 0], lower[:, 1], upper[:, 1]), axis=-1)
    weights = np.stack((1 - fraction[:, 0], fraction[:, 0], 1 - fraction[:, 1], fraction[:, 1]),
                       axis=-1) * row_weight[..., None]
    row_count = values.shape[0] * values.shape[2]
    row_indices = np.repeat(np.arange(row_count), 4)
    column_count = knot_counts.sum()
    observations = coo_matrix(
        ((weights * [1, 1, -1, -1]).ravel(), (row_indices, columns.ravel())),
        shape=(row_count, column_count),
    )
    # Protect the original midpoint's contrast. Its level can shift freely as the chain is
    # reconciled. A difference-only objective can reduce residuals by flattening both curves.
    median = values.shape[2] // 2
    contrast = coo_matrix(
        (
            np.r_[weights.ravel(),
                  -np.broadcast_to(weights[:, median:median + 1], weights.shape).ravel()],
            (np.tile(row_indices, 2),
             np.r_[columns.ravel(),
                   np.broadcast_to(columns[:, median:median + 1], columns.shape).ravel()]),
        ),
        shape=(row_count, column_count),
    )
    regularization = _regularization(knot_counts, starts, identity_weight)
    system = vstack((observations, contrast, regularization), format="csr")
    difference = (values[:, 1] - values[:, 0]) * row_weight
    rhs = np.r_[difference.ravel(), np.zeros(row_count + regularization.shape[0])]
    displacement = lsmr(system, rhs, atol=1e-7, btol=1e-7)[0]

    curves = []
    for levels, start in zip(knots, starts):
        fitted_knots = levels + displacement[start:start + len(levels)]
        if len(levels) > 1:
            # Preserve contrast in sparsely constrained parts of a band.
            floor = .25 * (levels - levels[0])
            fitted_knots = floor + isotonic_regression(fitted_knots - floor).x
        curves.append((levels, fitted_knots))
    return curves


def joint_curves(pairs, identity_weight):
    """Fit one monotone per-band curve per scene to all stable overlap quantiles."""
    if not pairs:
        return {}
    scenes = np.asarray([(first, second) for first, second, _, _ in pairs], dtype=np.intp)
    scene_ids, inverse = np.unique(scenes, return_inverse=True)
    scenes = inverse.reshape(scenes.shape)
    scene_positions = [np.where(scenes == scene) for scene in range(len(scene_ids))]
    support = np.asarray([weight for _, _, weight, _ in pairs], dtype=float)
    quantiles = np.asarray([values for _, _, _, values in pairs], dtype=float)
    edge_weight = _edge_weights(scenes, support, len(scene_ids))
    row_weight = np.sqrt(edge_weight / quantiles.shape[-1])[:, None]
    curves = [_fit_band(quantiles[:, :, band], scene_positions, row_weight, identity_weight)
              for band in range(quantiles.shape[2])]
    return {i: list(scene_curves) for i, scene_curves in zip(scene_ids, zip(*curves))}
