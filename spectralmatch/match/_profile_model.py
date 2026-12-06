"""Full-spectrum scene and window models for latent-change normalization."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .hm_mog_integer import _fit_integer_lookup


SPATIAL_TAPER = ((0, 1), (187.5, .8), (375, .5), (750, .2), (1125, .1), (1500, 0))
SPECTRAL_TAPER = ((0, 1), (.75, .88), (1.5, .64), (3, .30), (5, .12), (8, 0))
HIDDEN = 12
HUBER_THRESHOLD = .12
MIN_STABLE_MASS = 40.
MIN_EFFECTIVE_COUNT = 48.
CONFIDENCE_MASS = 64.
RIDGE = .015
ROBUST_ITERATIONS = 5
STRENGTH_NAMES = ('scene_strength', 'local_strength', 'spatial_strength', 'spectral_strength', 'support_strength')


def taper_knots(points, name):
    """Validate a nonincreasing piecewise-linear taper with flat endpoints."""
    try:
        knots = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must contain (distance, weight) pairs') from error
    if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
            or not np.isfinite(knots).all() or knots[0, 0] < 0
            or np.any(np.diff(knots[:, 0]) <= 0) or np.any(np.diff(knots[:, 1]) > 0)
            or np.any((knots[:, 1] < 0) | (knots[:, 1] > 1))):
        raise ValueError(f'{name} needs increasing nonnegative distances and nonincreasing weights in [0, 1]')
    return knots


def _taper(distances, knots):
    return np.interp(distances, knots[:, 0], knots[:, 1]).astype(np.float32)


def _weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values, axis=0)
    ordered = np.take_along_axis(values, order, axis=0)
    mass = np.cumsum(weights[order], axis=0, dtype=np.float64)
    mass /= mass[-1]
    return np.asarray([
        np.interp(quantiles, mass[:, band], ordered[:, band])
        for band in range(values.shape[1])
    ]).T


@dataclass(frozen=True)
class SceneProfile:
    center: np.ndarray
    scale: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    hidden_weights: np.ndarray
    hidden_intercept: np.ndarray
    output_weights: np.ndarray
    output_intercept: np.ndarray
    bounds: np.ndarray

    def features(self, raw):
        normalized = (np.arcsinh(raw / 100.) - self.center) / self.scale
        supported = np.clip(normalized, self.lower, self.upper)
        excursion = np.max(np.abs(normalized - supported), axis=1)
        hidden = np.maximum(supported @ self.hidden_weights + self.hidden_intercept, 0)
        return normalized, hidden, 1 / (1 + excursion**2)

    def correction(self, raw, hidden, fade):
        change = np.clip(hidden @ self.output_weights + self.output_intercept, *self.bounds)
        return raw + change * fade[:, None]

    def predict(self, raw, xy=None):
        _, hidden, fade = self.features(raw)
        return self.correction(raw, hidden, fade)


def _fit_scene(raw, target, posterior, seed, identity_weight, max_iterations=260):
    band_count = raw.shape[1]
    features = np.arcsinh(raw.astype(np.float64) / 100.)
    low, q20, center, q80, high = np.quantile(features, [.005, .20, .50, .80, .995], axis=0)
    scale = np.maximum(q80 - q20, .08)
    normalized = (features - center) / scale
    lower, upper = (low - center) / scale, (high - center) / scale
    supported = np.clip(normalized, lower, upper)
    excursion = np.max(np.abs(normalized - supported), axis=1, keepdims=True)
    influence = 1 / (1 + excursion**2)
    output_scale = np.maximum(25., np.diff(np.quantile(target, [.15, .85], axis=0), axis=0)[0])
    original, expected = raw / output_scale, target / output_scale
    low, high = np.quantile(target - raw, [.015, .985], axis=0)
    bounds = np.stack((np.minimum(low, 0), np.maximum(high, 0)))
    scaled_bounds = bounds / output_scale
    mass = posterior.astype(np.float64)[:, None]
    mass /= mass.sum() * band_count
    regularization = .0002

    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, .27, (band_count, HIDDEN))
    b1 = rng.normal(0, .2, HIDDEN)
    w2 = np.zeros((HIDDEN, band_count))
    b2 = np.median(expected - original, axis=0)
    cuts = np.cumsum([w1.size, b1.size, w2.size])

    def unpack(parameters):
        hidden_weights, hidden_bias, output_weights, output_bias = np.split(parameters, cuts)
        return (hidden_weights.reshape(band_count, HIDDEN), hidden_bias,
                output_weights.reshape(HIDDEN, band_count), output_bias)

    def evaluate(parameters):
        first, hidden_bias, last, output_bias = unpack(parameters)
        hidden = np.maximum(supported @ first + hidden_bias, 0)
        correction = hidden @ last + output_bias
        change = np.clip(correction, *scaled_bounds) * influence
        error = original + change - expected
        central = np.clip(error, -HUBER_THRESHOLD, HUBER_THRESHOLD)
        loss = central * (error - .5 * central)
        loss = np.sum(mass * (loss + .5 * identity_weight * change**2))
        loss += .5 * regularization * (np.sum(first**2) + np.sum(last**2))
        derivative = mass * (central + identity_weight * change) * influence
        derivative *= (correction >= scaled_bounds[0]) & (correction <= scaled_bounds[1])
        grad_last = hidden.T @ derivative + regularization * last
        dz = (derivative @ last.T) * (hidden > 0)
        grad_first = supported.T @ dz + regularization * first
        return loss, np.concatenate((grad_first.ravel(), dz.sum(axis=0), grad_last.ravel(),
                                     derivative.sum(axis=0)))

    initial = np.concatenate((w1.ravel(), b1.ravel(), w2.ravel(), b2.ravel()))
    solution = minimize(evaluate, initial, jac=True, method='L-BFGS-B',
                        options={'maxiter': max_iterations, 'ftol': 5e-10, 'gtol': 2e-6})
    if not np.isfinite(solution.fun):
        raise RuntimeError('Nonfinite spectral profile fit')
    w1, b1, w2, b2 = unpack(solution.x)
    return SceneProfile(*(np.ascontiguousarray(value, dtype=raw.dtype) for value in (
        center, scale, lower, upper, w1, b1, w2 * output_scale, b2 * output_scale, bounds,
    ))), {'iterations': int(solution.nit), 'loss': float(solution.fun), 'stop': str(solution.message)}


@dataclass(frozen=True)
class SpatialProfile:
    scene: SceneProfile
    origin: np.ndarray
    spacing: float
    index: np.ndarray
    center: np.ndarray
    inverse_scale: np.ndarray
    center_xy: np.ndarray
    support: np.ndarray
    weights: np.ndarray
    intercepts: np.ndarray
    bounds: np.ndarray
    spatial_taper: np.ndarray
    spectral_taper: np.ndarray
    strengths: tuple[float, float, float, float, float] = (1., 1., 1., 1., 1.)

    def with_strengths(self, strengths):
        return replace(self, strengths=tuple(strengths[name] for name in STRENGTH_NAMES))

    def _local_components(self, features, hidden, fade, xy, *, use_spatial=True, use_spectral=True):
        if not len(self.weights):
            return

        relative = np.asarray(xy, dtype=np.float64) - self.origin
        positions = relative / self.spacing
        cell = np.floor(positions).astype(np.int64)
        fraction = (positions - cell).astype(np.float32)
        height, width = self.index.shape
        for corner, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            x, y = cell[:, 0] + dx, cell[:, 1] + dy
            ids = np.flatnonzero((x >= 0) & (x < width) & (y >= 0) & (y < height))
            anchor_ids = self.index[y[ids], x[ids]]
            for anchor in np.unique(anchor_ids[anchor_ids >= 0]):
                keep = ids[anchor_ids == anchor]
                xw = fraction[keep, 0] if dx else 1 - fraction[keep, 0]
                yw = fraction[keep, 1] if dy else 1 - fraction[keep, 1]
                change = hidden[keep] @ self.weights[anchor] + self.intercepts[anchor]
                local = np.clip(change, *self.bounds[anchor]) * (xw * yw * fade[keep])[:, None]
                location = 1.
                if use_spatial:
                    spatial = relative[keep].astype(np.float32) - self.center_xy[anchor]
                    location = _taper(np.sqrt(np.sum(spatial**2, axis=1)), self.spatial_taper)
                similarity = 1.
                if use_spectral:
                    spectral = (features[keep] - self.center[anchor]) * self.inverse_scale[anchor]
                    similarity = _taper(np.sqrt(np.mean(spectral**2, axis=1)), self.spectral_taper)
                yield corner, keep, local, location, similarity, self.support[anchor]

    def components(self, raw, xy):
        """Expose the correction factors for fitting application strengths on samples."""
        features, hidden, fade = self.scene.features(raw)
        scene = self.scene.correction(raw, hidden, fade) - raw
        local = np.zeros((len(raw), 4, raw.shape[1]), dtype=scene.dtype)
        spatial, spectral, support = (np.ones((len(raw), 4), dtype=scene.dtype) for _ in range(3))
        for corner, keep, change, location, similarity, confidence in self._local_components(
                features, hidden, fade, xy):
            local[keep, corner] = change
            spatial[keep, corner] = location
            spectral[keep, corner] = similarity
            support[keep, corner] = confidence
        return scene, local, spatial, spectral, support

    def predict(self, raw, xy):
        scene_strength, local_strength, spatial_strength, spectral_strength, support_strength = self.strengths
        if scene_strength == local_strength == 0:
            return raw.copy()
        features, hidden, fade = self.scene.features(raw)
        scene = self.scene.correction(raw, hidden, fade)
        baseline = scene if scene_strength == 1 else raw + scene_strength * (scene - raw)
        if local_strength:
            for _, keep, change, location, similarity, confidence in self._local_components(
                    features, hidden, fade, xy, use_spatial=bool(spatial_strength),
                    use_spectral=bool(spectral_strength)):
                influence = (local_strength * (1 - spatial_strength * (1 - location))
                             * (1 - spectral_strength * (1 - similarity))
                             * (1 - support_strength * (1 - confidence)))
                baseline[keep] += np.expand_dims(influence, -1) * change
        return baseline


def _fit_head(design, target, posterior, scale):
    """Fit a Huber ridge residual head using the shared hidden activations."""
    weights = posterior / posterior.sum()
    residuals = target / scale
    ridge = np.eye(design.shape[1]) * RIDGE
    ridge[-1, -1] *= .25
    robust = np.broadcast_to(weights, residuals.T.shape)
    for _ in range(ROBUST_ITERATIONS):
        weighted = robust[:, :, None] * design
        normal = design.T @ weighted + ridge
        response = np.einsum('bni,nb->bi', weighted, residuals, optimize=False)
        fit = np.linalg.solve(normal, response[:, :, None])[:, :, 0].T
        error = np.abs(design @ fit - residuals).T
        robust = weights * np.minimum(1, HUBER_THRESHOLD / np.maximum(error, 1e-12))
    return fit[:-1] * scale, fit[-1] * scale


def _fit_spatial(scene, raw, target, posterior, xy, residual, spacing, radius, spatial_taper, spectral_taper):
    features, hidden, _ = scene.features(raw)
    scale = np.maximum(25., np.diff(_weighted_quantiles(target, posterior, [.15, .85]), axis=0)[0])
    design = np.column_stack((hidden, np.ones(len(hidden))))
    lower = np.floor((xy.min(axis=0) - radius) / spacing).astype(np.int64)
    upper = np.ceil((xy.max(axis=0) + radius) / spacing).astype(np.int64)
    width, height = upper - lower + 1
    origin = lower * spacing
    index = np.full((height, width), -1, dtype=np.int32)
    search = cKDTree(xy)
    centers, scales, centers_xy, supports, weights, intercepts, bounds = [], [], [], [], [], [], []
    # Query one grid row at a time to bound the candidate-window memory.
    for row in range(height):
        anchors = np.column_stack((np.arange(width), np.full(width, row))) * spacing + origin
        neighborhoods = search.query_ball_point(anchors, radius, return_sorted=True)
        for col, neighborhood in enumerate(neighborhoods):
            if len(neighborhood) < MIN_EFFECTIVE_COUNT:
                continue
            ids = np.asarray(neighborhood, dtype=np.intp)
            p = posterior[ids]
            mass = float(p.sum())
            if mass < MIN_STABLE_MASS or mass**2 < MIN_EFFECTIVE_COUNT * float(np.sum(p**2)):
                continue
            q20, center, q80 = _weighted_quantiles(features[ids], p, [.20, .50, .80])
            local_scale = np.maximum((q80 - q20) / 1.68324, .125)
            w, b = _fit_head(design[ids], residual[ids], p, scale)
            low, high = _weighted_quantiles(residual[ids], p, [.025, .975])
            index[row, col] = len(weights)
            centers.append(center)
            scales.append(1 / local_scale)
            centers_xy.append((p / mass).astype(np.float64) @ (xy[ids] - origin))
            supports.append(mass / (mass + CONFIDENCE_MASS))
            weights.append(w)
            intercepts.append(b)
            bounds.append(np.stack((np.minimum(low, 0), np.maximum(high, 0))))
    bands = raw.shape[1]
    shapes = ((bands,), (bands,), (2,), (), (HIDDEN, bands), (bands,), (2, bands))
    arrays = tuple(np.ascontiguousarray(values, dtype=raw.dtype).reshape((-1, *shape))
                   for values, shape in zip((centers, scales, centers_xy, supports, weights,
                                             intercepts, bounds), shapes))
    return SpatialProfile(scene, origin, spacing, index, *arrays, spatial_taper, spectral_taper)


def stability_probabilities(left, right, iterations):
    """Evaluate HM-MoG stability; retain unrounded means for profile fitting."""
    left, right = np.rint(left.astype(np.float64)), np.rint(right.astype(np.float64))
    _, forward = _fit_integer_lookup(left, right, iterations, return_weights=True)
    _, reverse = _fit_integer_lookup(right, left, iterations, return_weights=True)
    return np.sqrt(forward * reverse).astype(np.float32)


def _local_predictions(deployed, raw, target, weights, xy, seed, identity_weight):
    blocks = np.floor(xy / 600.).astype(np.int64)
    assigned = (7 * blocks[:, 0] + 11 * blocks[:, 1]) % 3
    for group in range(3):
        if (weights[assigned == group].sum() < MIN_STABLE_MASS
                or weights[assigned != group].sum() < 4 * MIN_STABLE_MASS):
            return deployed.predict(raw), 1
    predicted = np.empty_like(target)
    for group in range(3):
        predict = assigned == group
        train = ~predict
        model, _ = _fit_scene(raw[train], target[train], weights[train], seed, identity_weight)
        predicted[predict] = model.predict(raw[predict])
    return predicted, 3


def fit_profiles(overlaps, scene_count, *, grid_spacing=500., window_radius=750.,
                 spatial_taper=None, spectral_taper=None, identity_weight=.01,
                 latent_iterations=50, workers=1, calculation_dtype='float32', scene_cache=None):
    """Fit independent scene models and symmetric overlap-window residuals."""
    spatial_taper = taper_knots(SPATIAL_TAPER if spatial_taper is None else spatial_taper,
                              'spatial_taper')
    spectral_taper = taper_knots(SPECTRAL_TAPER if spectral_taper is None else spectral_taper,
                               'spectral_taper')
    for name, value in (('spatial_grid_spacing', grid_spacing), ('spatial_window_radius', window_radius)):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a finite positive distance')
    if isinstance(identity_weight, bool) or not isinstance(identity_weight, (float, int)) \
            or not math.isfinite(identity_weight) or identity_weight < 0:
        raise ValueError('joint_identity_weight must be finite and nonnegative')

    def weight_pair(pair):
        left, right = pair['raw_left'], pair['raw_right']
        valid = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
        valid &= np.isfinite(pair['xy']).all(axis=1)
        if valid.sum() < 2:
            return None
        left, right, xy = left[valid], right[valid], pair['xy'][valid]
        posterior = stability_probabilities(left, right, latent_iterations)
        if not np.isfinite(posterior).all() or posterior.sum() <= 0:
            return None
        left, right = left.astype(calculation_dtype), right.astype(calculation_dtype)
        return (pair['i'], pair['j'], left, right, xy, posterior, .5 * (left + right))

    def train_scene(job):
        index, (raw, target, posterior, xy) = job
        scene, details = _fit_scene(raw, target, posterior, 381 + index, identity_weight)
        predicted, folds = _local_predictions(scene, raw, target, posterior, xy, 381 + index, identity_weight)
        return index, (scene, predicted, dict(scene=index, rows=len(raw), local_training_folds=folds, **details))

    def train_spatial(job):
        index, (raw, target, posterior, xy) = job
        scene, _, details = fitted[index]
        local = _fit_spatial(scene, raw, target, posterior, xy, residuals[index],
                             grid_spacing, window_radius, spatial_taper, spectral_taper)
        return index, local, dict(**details, windows=len(local.support))

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        # Small dense solves still work without the optional BLAS controller.
        threadpool_limits = None
    blas = threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()

    def prepare(pool):
        buckets = [[] for _ in range(scene_count)]
        offsets = [0] * scene_count
        alignments, pair_report = [], []
        for pair in pool.map(weight_pair, overlaps):
            if pair is None:
                continue
            i, j, left, right, xy, posterior, midpoint = pair
            spans = []
            for index, raw in ((i, left), (j, right)):
                spans.append((index, slice(offsets[index], offsets[index] + len(raw))))
                offsets[index] += len(raw)
                buckets[index].append((raw, midpoint, posterior, xy))
            alignments.append(spans)
            pair_report.append(dict(i=i, j=j, rows=len(left), stable_mass=float(posterior.sum())))
        data = {i: tuple(np.concatenate(values) for values in zip(*items))
                for i, items in enumerate(buckets) if items}
        fitted = dict(pool.map(train_scene, data.items()))
        residuals = {i: np.empty_like(items[1]) for i, items in data.items()}
        for (i, i_rows), (j, j_rows) in alignments:
            residual = .5 * (fitted[j][1][j_rows] - fitted[i][1][i_rows])
            residuals[i][i_rows], residuals[j][j_rows] = residual, -residual
        return data, fitted, residuals, pair_report

    with blas, ThreadPoolExecutor(max_workers=workers if threadpool_limits is not None else 1) as pool:
        cached = None if scene_cache is None else scene_cache.get('scene_fit')
        if cached is None:
            cached = prepare(pool)
            if scene_cache is not None:
                scene_cache['scene_fit'] = cached
        data, fitted, residuals, pair_report = cached
        spatial = list(pool.map(train_spatial, data.items()))
    return ({i: value[0] for i, value in fitted.items()},
            {i: model for i, model, _ in spatial},
            dict(per_pair=pair_report, per_scene=[report for _, _, report in spatial]))
