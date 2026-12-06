"""Select spectral profiles on independent native overlap observations."""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
from scipy.spatial import cKDTree


STRENGTHS = ("scene_strength", "local_strength", "spatial_strength", "spectral_strength", "support_strength")


def _block_hash(blocks, seed):
    """Pseudorandom and reproducible ordering of signed integer CRS block coordinates."""
    blocks = blocks.astype(np.uint64)
    code = blocks[:, 0] * np.uint64(0x9E3779B97F4A7C15)
    code ^= blocks[:, 1] * np.uint64(0x85EBCA77C2B2AE63)
    code ^= np.uint64(seed)
    code = (code ^ (code >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    code = (code ^ (code >> 27)) * np.uint64(0x94D049BB133111EB)
    return code ^ (code >> 31)


def _seed_value(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("Auto selection seed must be a nonnegative 64-bit integer.")
    return int(seed)


def _row_subset(pair, xy, indices):
    result = dict(pair, xy=xy[indices])
    for key in ("raw_left", "raw_right", "row_index"):
        if key in pair:
            result[key] = np.asarray(pair[key])[indices]
    return result


def partition_overlap_sites(overlaps, *, fraction=.2, block_size=600., guard=20., max_samples=None, seed=381):
    """Hold out common CRS-aligned geographic blocks across all overlapping pairs.

    The guard excludes training sites in a square buffer around withheld blocks.
    A validation cap subsamples withheld observations across all overlaps and
    leaves the original training exclusion intact. Input pairs may contain only
    coordinates if sampling spectra is deferred until after the split.
    """
    seed = _seed_value(seed)
    for name, value, predicate in (
        ("fraction", fraction, lambda x: 0 < x < 1),
        ("block_size", block_size, lambda x: x > 0),
        ("guard", guard, lambda x: x >= 0),
    ):
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or not predicate(value)):
            raise ValueError(f"Invalid geographic validation {name}: {value!r}.")
    if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, Integral)
                                    or max_samples < 1):
        raise ValueError("Validation max_samples must be a positive integer.")

    overlaps = list(overlaps)
    coordinates, valid_indices = [], []
    for pair in overlaps:
        xy = np.asarray(pair["xy"], dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("Overlap coordinates must have shape (N, 2).")
        coordinates.append(xy)
        valid_indices.append(np.flatnonzero(np.isfinite(xy).all(axis=1)))
    if not coordinates:
        return [], [], dict(blocks=0, validation_blocks=0, training_sites=0, validation_sites=0,
                            withheld_sites=0, guarded_sites=0)

    xy = np.concatenate([points[indices] for points, indices in zip(coordinates, valid_indices)])
    blocks, inverse = np.unique(np.floor(xy / block_size).astype(np.int64), axis=0, return_inverse=True)
    withheld_count = max(1, min(len(blocks) - 1, round(len(blocks) * fraction))) if len(blocks) > 1 else 0
    withheld = np.zeros(len(blocks), dtype=bool)
    withheld[np.argsort(_block_hash(blocks, seed), kind="stable")[:withheld_count]] = True
    withheld_rows = withheld[inverse]
    training_rows = ~withheld_rows
    if guard > 0 and withheld_count:
        protected = cKDTree((blocks[withheld] + .5) * block_size)
        limit = block_size / 2 + guard
        distances, _ = protected.query(xy[training_rows], p=np.inf,
                                       distance_upper_bound=np.nextafter(limit, np.inf))
        training_rows[training_rows] = distances > limit

    heldout = np.flatnonzero(withheld_rows)
    validate_rows = withheld_rows.copy()
    if max_samples is not None and len(heldout) > max_samples:
        chosen = np.random.default_rng(seed).choice(heldout, size=max_samples, replace=False)
        validate_rows[:] = False
        validate_rows[chosen] = True

    train, validation = [], []
    start = 0
    for pair, points, indices in zip(overlaps, coordinates, valid_indices):
        span = slice(start, start + len(indices))
        start = span.stop
        for keep, collection in ((training_rows, train), (validate_rows, validation)):
            selected = indices[keep[span]]
            if len(selected):
                collection.append(_row_subset(pair, points, selected))
    return train, validation, dict(
        blocks=len(blocks), validation_blocks=withheld_count,
        training_sites=int(training_rows.sum()), validation_sites=int(validate_rows.sum()),
        withheld_sites=len(heldout), guarded_sites=len(xy) - len(heldout) - int(training_rows.sum()),
    )


@dataclass(frozen=True)
class _Observation:
    i: int
    j: int
    xy: np.ndarray
    left: np.ndarray
    right: np.ndarray
    raw_difference: np.ndarray


@dataclass(frozen=True)
class _PairPrediction:
    raw_difference: np.ndarray
    scene_difference: np.ndarray
    left_local: tuple | None
    right_local: tuple | None

    def difference(self, strengths):
        scene_strength, local_strength, spatial_strength, spectral_strength, support_strength = strengths
        difference = self.raw_difference + scene_strength * self.scene_difference
        if local_strength:
            for model, direction in ((self.left_local, 1), (self.right_local, -1)):
                if model is None:
                    continue
                delta, spatial, spectral, support = model
                influence = 1 - spatial_strength * (1 - spatial)
                influence *= 1 - spectral_strength * (1 - spectral)
                influence *= 1 - support_strength * (1 - support)
                correction = np.einsum("nkb,nk->nb", delta, influence, optimize=False)
                difference += (local_strength * direction) * correction
        return difference


def _observations(validation):
    for pair in validation:
        left, right = np.asarray(pair["raw_left"]), np.asarray(pair["raw_right"])
        xy = np.asarray(pair["xy"], dtype=np.float64)
        if (left.ndim != 2 or left.shape != right.shape or not left.shape[1]
                or xy.shape != (len(left), 2)):
            raise ValueError("Validation pairs require matching all-band spectra and (N, 2) coordinates.")
        keep = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1) & np.isfinite(xy).all(axis=1)
        if np.any(keep):
            dtype = np.result_type(left.dtype, right.dtype, np.float32)
            left, right = left[keep].astype(dtype, copy=False), right[keep].astype(dtype, copy=False)
            yield _Observation(pair["i"], pair["j"], xy[keep], left, right, left - right)


def _components(model, raw, xy):
    if model is None:
        return None, None
    scene, local, spatial, spectral, support = model.components(raw, xy)
    if (scene.shape != raw.shape or local.ndim != 3 or local.shape[0] != len(raw)
            or local.shape[2] != raw.shape[1] or local.shape[1] > 4
            or not np.isfinite(scene).all() or not np.isfinite(local).all()
            or any(part.shape != local.shape[:2] or not np.isfinite(part).all()
                   for part in (spatial, spectral, support))):
        raise ValueError("Spectral profile returned invalid selection components.")
    return scene, (local, spatial, spectral, support) if local.shape[1] else None


def _pair_prediction(pair, models):
    left_scene, left_local = _components(models.get(pair.i), pair.left, pair.xy)
    right_scene, right_local = _components(models.get(pair.j), pair.right, pair.xy)
    scene_difference = np.zeros_like(pair.raw_difference)
    if left_scene is not None:
        scene_difference += left_scene
    if right_scene is not None:
        scene_difference -= right_scene
    return _PairPrediction(pair.raw_difference, scene_difference, left_local, right_local)


def _sum_absolute(values):
    return float(np.abs(values).sum(dtype=np.float64))


def _loss(predictions, strengths):
    return sum(_sum_absolute(pair.difference(strengths)) for pair in predictions)


def _line_losses(predictions, strengths, coordinate, grid):
    # With other controls fixed, a strength is affine in the paired DN
    # difference. Only two full model-component sums are needed for the grid.
    near = strengths.copy()
    far = strengths.copy()
    near[coordinate], far[coordinate] = 0., 1.
    costs = np.zeros(len(grid), dtype=np.float64)
    for pair in predictions:
        offset = pair.difference(near)
        slope = pair.difference(far) - offset
        for index, value in enumerate(grid):
            costs[index] += _sum_absolute(offset + value * slope)
    return costs


def _optimize(predictions, initial, auto, strength_steps, band_values, alternate_order):
    grid = np.linspace(0., 1., strength_steps)
    best = initial
    best_loss = _loss(predictions, best)
    if not len(auto) or best_loss == 0:
        return best, best_loss
    alternative = initial.copy()
    alternative[auto] = grid[(len(grid) - 1) // 2]
    # Preserve the supplied strengths on ties so unsupported controls are stable.
    tolerance = band_values * 1e-6
    for start, order in ((initial.copy(), auto), (alternative, alternate_order)):
        strengths = start
        for _ in range(8):
            previous = strengths.copy()
            for coordinate in order:
                candidates = np.r_[strengths[coordinate], grid]
                losses = _line_losses(predictions, strengths, coordinate, candidates)
                winner = int(np.argmin(losses))
                if losses[0] - losses[winner] > tolerance:
                    strengths[coordinate] = candidates[winner]
            if np.array_equal(strengths, previous):
                break
        loss = _loss(predictions, strengths)
        if best_loss - loss > tolerance:
            best, best_loss = strengths, loss
    return best, best_loss


def _control_values(controls):
    controls = {} if controls is None else controls
    unknown = controls.keys() - set(STRENGTHS)
    if unknown:
        raise ValueError(f"Unknown profile strength controls: {sorted(unknown)!r}.")
    strengths, auto = np.ones(len(STRENGTHS)), []
    for index, key in enumerate(STRENGTHS):
        value = controls.get(key, 1.)
        if isinstance(value, str) and value == "auto":
            auto.append(index)
        elif isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{key} must lie in [0, 1] or be 'auto'.")
        else:
            strengths[index] = value
    return strengths, np.asarray(auto, dtype=np.int64)


def select_profile(choices, validation, *, controls=None, strength_steps=5, seed=381):
    """Train structural choices lazily and select native all-band overlap MAE.

    Each choice is a (label, models, fit_report) triple. Models provide scene
    and local components for each valid native spectrum in the same geographic
    validation set. Number-valued strengths stay fixed; 'auto' strengths are
    optimized jointly on a reproducible coordinate grid. The return value is
    (chosen label, models, strengths, report).
    """
    seed = _seed_value(seed)
    if isinstance(strength_steps, bool) or not isinstance(strength_steps, Integral) or strength_steps < 2:
        raise ValueError("strength_steps must be an integer of at least 2.")
    initial, auto = _control_values(controls)
    alternate_order = np.random.default_rng(seed).permutation(auto)
    observations = list(_observations(validation))
    band_values = sum(pair.raw_difference.size for pair in observations)
    if not band_values:
        raise ValueError("Auto selection requires at least one valid native validation site.")
    raw_mae = sum(_sum_absolute(pair.raw_difference) for pair in observations) / band_values
    selected, best_mae = None, math.inf
    trials = []
    for label, models, fit_report in choices:
        predictions = [_pair_prediction(pair, models) for pair in observations]
        default_mae = _loss(predictions, initial) / band_values
        values, loss = _optimize(predictions, initial, auto, strength_steps, band_values, alternate_order)
        mae = loss / band_values
        strengths = dict(zip(STRENGTHS, map(float, values)))
        by_overlap = [dict(i=pair.i, j=pair.j, sites=len(pair.xy),
                           mae=_sum_absolute(predicted.difference(values)) / pair.raw_difference.size)
                      for pair, predicted in zip(observations, predictions)]
        trials.append(dict(label=label, native_mae=mae, default_native_mae=default_mae,
                           strengths=strengths, overlaps=by_overlap, fit=fit_report))
        if best_mae - mae > 1e-6:
            selected, best_mae = (label, models, strengths), mae
        del predictions
    if selected is None:
        raise ValueError("Auto selection requires at least one profile candidate.")
    return (*selected, dict(
        objective="mean_absolute_native_overlap_dn", raw_native_mae=raw_mae, selected_mae_dn=best_mae,
        sites=sum(len(pair.xy) for pair in observations), band_values=band_values,
        overlaps=len(observations), strength_steps=strength_steps,
        tuned=[STRENGTHS[index] for index in auto], winner=selected[0], trials=trials,
    ))
