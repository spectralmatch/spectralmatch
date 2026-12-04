"""Native integer histograms for the two-component HM-MoG model."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class _Histogram:
    levels: np.ndarray
    inverse: np.ndarray

    @classmethod
    def from_samples(cls, samples):
        levels, inverse = np.unique(samples, return_inverse=True)
        return cls(levels, inverse)

    def cumulative(self, weights):
        counts = np.bincount(self.inverse, weights=weights, minlength=self.levels.size)
        mass = np.cumsum(counts)[-1]
        # The reference initializes CDF[0] to zero while including that bin in the mass.
        jumps = (self.levels > 0) & (counts > 0)
        return np.r_[0, self.levels[jumps]], np.r_[0., np.cumsum(counts[jumps] / mass)]


def _match_histograms(source, target, weight, source_limit, target_limit):
    x, source_cdf = source.cumulative(weight)
    y, target_cdf = target.cumulative(weight)
    right = np.searchsorted(target_cdf, source_cdf, side='left')
    upper = np.minimum(right, len(y) - 1)
    lower = np.maximum(upper - 1, 0)
    nearer_left = source_cdf - target_cdf[lower] <= target_cdf[upper] - source_cdf
    # With an empty stretch of target bins, the lower bracket is the DN immediately
    # before the next nonempty bin, rather than the last nonempty bin.
    mapped = np.where(nearer_left, np.maximum(y[upper] - 1, 0), y[upper])
    mapped[right == 0] = 0
    mapped[right == len(y)] = target_limit

    # Retain both integer neighbors at each step so the GDAL VRT's interpolation
    # reproduces the dense lookup at every integer, including unused DNs.
    transitions = np.flatnonzero(mapped[1:] != mapped[:-1]) + 1
    knots = np.unique(np.r_[0, x[transitions] - 1, x[transitions], source_limit])
    values = mapped[np.searchsorted(x, knots, side='right') - 1]
    samples = mapped[np.searchsorted(x, source.levels, side='right') - 1][source.inverse]
    return (knots, values), samples


def _posterior(residuals, priors, sigma):
    variance = sigma**2
    constant = np.sqrt(2 * np.pi) * sigma
    likelihood = np.broadcast_to(priors, (len(residuals), len(priors))).copy()
    squared = residuals.astype(float)**2
    for band, errors in enumerate(squared.T):
        likelihood *= np.exp(-errors[:, None] / (2 * variance[band])) / constant[band]
    total = likelihood.sum(axis=1)
    finite = np.isfinite(total) & (total > 0)
    probabilities = np.empty_like(likelihood)
    probabilities[finite] = likelihood[finite] / total[finite, None]
    log_likelihood = np.empty(len(total))
    log_likelihood[finite] = np.log(total[finite])
    if not finite.all():
        log_likelihoods = np.log(priors) - (
            squared[~finite, :, None] / (2 * variance) + np.log(constant)
        ).sum(axis=1)
        best = log_likelihoods.max(axis=1, keepdims=True)
        log_normalizer = logsumexp(log_likelihoods - best, axis=1)
        log_likelihood[~finite] = best[:, 0] + log_normalizer
        probabilities[~finite] = np.exp(log_likelihoods - best - log_normalizer[:, None])
    return probabilities, np.cumsum(log_likelihood)[-1]


def _fit_integer_lookup(source, target, max_iterations, *, return_weights=False):
    """Fit a pair at native integer DNs and return compact per-band lookup knots.

    Use a shared offset for signed samples. The source lookup clamps outside its
    table endpoints, including values the reference implementation cannot index.
    """
    minimum = min(source.min(), target.min())
    maximum = max(source.max(), target.max())
    if (np.any(source != np.trunc(source)) or np.any(target != np.trunc(target))
            or minimum <= -2**52 or maximum >= 2**52):
        raise ValueError('Integer HM-MoG requires whole-number DN samples with magnitude below 2**52')
    origin = min(0, int(minimum))
    source = source.astype(np.int64) - origin
    target = target.astype(np.int64) - origin
    source_histograms = [_Histogram.from_samples(b) for b in source.T]
    target_histograms = [_Histogram.from_samples(b) for b in target.T]

    stable_weights = np.ones(len(source))
    fits = [
        _match_histograms(x, y, stable_weights, x.levels[-1], y.levels[-1])
        for x, y in zip(source_histograms, target_histograms)
    ]
    residuals = target - np.column_stack([values for _, values in fits])
    priors = np.array([.5, .5])
    sigma_floor = np.finfo(float).eps
    sigma = np.broadcast_to(
        np.maximum(np.array([10., 90.]) * (target.max() / 255), sigma_floor),
        (source.shape[1], 2),
    )
    probabilities, previous_likelihood = _posterior(residuals, priors, sigma)
    source_limit = source.max()
    target_limit = max(source_limit, target.max())
    for _ in range(max_iterations):
        mass = np.cumsum(probabilities, axis=0)[-1]
        if np.any(mass <= np.finfo(float).tiny) or not np.isfinite(mass).all():
            break
        priors = mass / len(source)
        squared = residuals.astype(float)**2
        variance = np.column_stack([
            np.cumsum(squared * weight[:, None], axis=0)[-1] / count
            for weight, count in zip(probabilities.T, mass)
        ])
        sigma = np.maximum(np.sqrt(variance), sigma_floor)
        stable_weights = probabilities[:, 0]
        fits = [
            _match_histograms(x, y, stable_weights / spread**2, source_limit, target_limit)
            for x, y, spread in zip(source_histograms, target_histograms, sigma[:, 0])
        ]
        residuals = target - np.column_stack([values for _, values in fits])
        probabilities, likelihood = _posterior(residuals, priors, sigma)
        if likelihood < previous_likelihood:
            break
        previous_likelihood = likelihood
    curves = [(knots + origin, values + origin) for (knots, values), _ in fits]
    return (curves, stable_weights) if return_weights else curves
