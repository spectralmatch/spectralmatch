"""Bound pixel work before reading; retain only symmetric per-edge pair costs."""

import math
import numpy as np


def all_term_costs(candidates, paths, segments, terms, crs, visibility, memory_mb):
    """Share sample reads across terms within each bounded batch, including long edges."""
    from .markov_triangles import _shared_samples, _reduce, _LAPLACIAN_VARIABLES

    nlabels = len(candidates)
    pairs = [(lo, hi) for hi in range(nlabels) for lo in range(hi)]
    results = [np.zeros((len(segments), len(pairs))) for _ in terms]
    if not len(segments) or not pairs or not terms:
        return results
    spacings = sorted({min(term[3]) for term in terms})
    # Allow for coordinate unions, five-point stencils, samples and temporary copies.
    # The estimate is deliberately conservative; cached costs/geometry are separate.
    bytes_per_sample = max(1024, 256 * nlabels * len(spacings)
                           * sum(len(term[3])*len(term[5]) for term in terms))
    capacity = max(1, min(262144, int(memory_mb * 1024**2 / bytes_per_sample)))
    magnitudes = [np.zeros((len(segments), nlabels)) if t[0] == 'laplacian_magnitude' else None for t in terms]
    external = [np.zeros(len(segments)) if t[0] not in _LAPLACIAN_VARIABLES else None for t in terms]
    pieces, used = [], 0

    def consume(pieces):
        indexes = np.asarray([piece[0] for piece in pieces], dtype=int)
        plans, targets = {}, {}
        for spacing in spacings:
            coordinates, sizes, local_ids, actual_ids = [], [], [], []
            for local, (edge, start, stop, total) in enumerate(pieces):
                number = max(1, math.ceil(segments[edge].length / spacing))
                # Partition each term's original sample indexes, never resample subedges.
                first = (start * number + total - 1) // total
                last = (stop * number + total - 1) // total
                if last <= first:
                    continue
                ends = np.asarray(segments[edge].coords)[[0, -1]]
                coordinates.append(ends[0] + ((np.arange(first, last)+.5)/number)[:, None]*(ends[1]-ends[0]))
                sizes.append(last-first)
                local_ids.append(local)
                actual_ids.append(edge)
            if coordinates:
                starts = np.r_[0, np.cumsum(sizes)[:-1]]
                plans[spacing] = (starts, np.repeat(local_ids, sizes), np.concatenate(coordinates))
                targets[spacing] = np.asarray(actual_ids, dtype=int)
        active = [term for term in terms if min(term[3]) in plans]
        groups = _shared_samples(candidates, paths, plans, active, crs,
                                 None if visibility is None else visibility[indexes])
        for index, term in enumerate(terms):
            variable, _, scale_reducer, scales, band_reducer, bands = term
            spacing = min(scales)
            if spacing not in plans:
                continue
            starts = plans[spacing][0]
            target = targets[spacing]
            source = None if variable in _LAPLACIAN_VARIABLES else variable
            values = np.asarray([
                groups[source, gsd]['values'][..., groups[source, gsd]['indices'][spacing][:, None],
                                              [groups[source, gsd]['bands'][band] for band in bands]]
                for gsd in scales])
            if variable == 'laplacian_difference':
                for column, (lo, hi) in enumerate(pairs):
                    difference = np.abs(values[:, lo] - values[:, hi])
                    reduced = _reduce(_reduce(difference, band_reducer, axis=2), scale_reducer, axis=0)
                    np.maximum.at(results[index][:, column], target, np.maximum.reduceat(reduced, starts))
            elif variable == 'laplacian_magnitude':
                reduced = _reduce(_reduce(np.abs(values), band_reducer, axis=3), scale_reducer, axis=0)
                for label in range(nlabels):
                    np.maximum.at(magnitudes[index][:, label], target, np.maximum.reduceat(reduced[label], starts))
            else:
                reduced = _reduce(_reduce(values, band_reducer, axis=2), scale_reducer, axis=0)
                np.maximum.at(external[index], target, np.maximum.reduceat(reduced, starts))
        # All raw groups, coordinates, stencils and temporary arrays die here.

    for edge, segment in enumerate(segments):
        total = max(1, math.ceil(segment.length / spacings[0]))
        start = 0
        while start < total:
            stop = min(total, start + capacity - used)
            pieces.append((edge, start, stop, total))
            used += stop-start
            start = stop
            if used == capacity:
                consume(pieces)
                pieces, used = [], 0
    if pieces:
        consume(pieces)
    for index in range(len(terms)):
        if magnitudes[index] is not None:
            for column, (lo, hi) in enumerate(pairs):
                results[index][:, column] = (magnitudes[index][:, lo] + magnitudes[index][:, hi])/2
        if external[index] is not None:
            results[index][:] = external[index][:, None]
    return results


def term_costs(candidates, paths, segments, term, crs, visibility, memory_mb):
    return all_term_costs(candidates, paths, segments, [term], crs, visibility, memory_mb)[0]


def expression_costs(candidates, paths, segments, terms, crs, visibility, expression, memory_mb):
    """Evaluate expressions after complete edges' scalar statistics have been reduced."""
    import shapely
    values = all_term_costs(candidates, paths, segments, terms, crs, visibility, memory_mb)
    npairs = len(candidates) * (len(candidates)-1)//2
    result = np.empty((len(segments), npairs))
    stats = {'edge_length': np.asarray(shapely.length(segments))}
    for pair in range(npairs):
        result[:, pair] = expression.evaluate(len(segments), stats=stats,
                                              raster_values=[value[:, pair] for value in values])
    return result
