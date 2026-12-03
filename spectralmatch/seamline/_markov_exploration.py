"""Geometry initialization, provisional route search and measured seam acceptance."""

import math
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def _graph(size, edges, weights=None):
    weights = np.ones(len(edges)) if weights is None else weights
    return coo_matrix((np.r_[weights, weights],
                       (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(size, size)).tocsr()


def initialize(faces, visible, coverages, edges, segments):
    """Grow from locally least-covered areas; clearance breaks ties, then input order.

    Distances are mesh-geodesic approximations. No path leaves a source's
    eligible faces. Identical/contained candidates remain eligible but need not
    own initial seeds. Missing distances get the best reachable distance as a
    neutral fallback for positive seed-distance costs; has_seed distinguishes it.
    """
    size, labels = visible.shape
    points = shapely.point_on_surface(faces)
    coordinates = shapely.get_coordinates(points)
    clearance = np.column_stack([shapely.distance(points, g.boundary) for g in coverages])
    clearance[~visible] = -np.inf
    active = np.ones(labels, dtype=bool)
    for i, coverage in enumerate(coverages):
        for j, other in enumerate(coverages):
            if i != j and other.covers(coverage) and (not coverage.covers(other) or j < i):
                active[i] = False
                break
    # A conservative mesh can remove a containing label from a face: preserve coverage.
    for index in np.flatnonzero(~visible[:, active].any(axis=1)):
        active[np.flatnonzero(visible[index])[0]] = True
    counts = visible[:, active].sum(axis=1)
    seed_options = np.zeros_like(visible)
    for label in np.flatnonzero(active):
        valid = visible[:, label]
        links = edges[valid[edges].all(axis=1)]
        _, parts = connected_components(_graph(size, links), directed=False)
        for part in np.unique(parts[valid]):
            member = valid & (parts == part)
            seed_options[:, label] |= member & (counts == counts[member].min())
    # np.argmax retains the FIRST comparison on an exact tie. Never sort IDs.
    seed_owner = np.where(seed_options, clearance, -np.inf).argmax(axis=1)
    seeded = seed_options.any(axis=1)
    seeds = np.zeros_like(visible)
    seeds[np.flatnonzero(seeded), seed_owner[seeded]] = True
    midpoints = shapely.get_coordinates(shapely.line_interpolate_point(segments, 0.5, normalized=True)) if len(edges) else np.empty((0, 2))
    left_distance = np.linalg.norm(coordinates[edges[:, 0]] - midpoints, axis=1)
    right_distance = np.linalg.norm(coordinates[edges[:, 1]] - midpoints, axis=1)
    distances = np.full(visible.shape, np.inf)

    def grow(label):
        starts = np.flatnonzero(seeds[:, label])
        if not len(starts):
            return
        valid = visible[:, label]
        keep = valid[edges].all(axis=1)
        # Seed polygons represent whole regions: measure inward from their boundary.
        weights = (left_distance * ~seeds[edges[:, 0], label]
                   + right_distance * ~seeds[edges[:, 1], label])
        distances[:, label] = dijkstra(_graph(size, edges[keep], weights[keep]),
                                       directed=False, indices=starts, min_only=True)
        distances[~valid, label] = np.inf

    for label in range(labels):
        grow(label)
    missing = ~np.isfinite(distances).any(axis=1)
    if missing.any():
        # Unreachable islands need their own seeds, even when another component is seeded.
        owners = np.where(visible & active, clearance, -np.inf).argmax(axis=1)
        seeds[np.flatnonzero(missing), owners[missing]] = True
        for label in np.unique(owners[missing]):
            grow(label)
    best = distances.min(axis=1)
    if not np.isfinite(best).all():
        raise ValueError("Cannot initialize complete valid coverage")
    tolerance = 64 * np.spacing(np.maximum(1., np.max(np.abs(coordinates), axis=1)))
    ties = np.abs(distances - best[:, None]) <= tolerance[:, None]
    initial = np.where(ties, clearance, -np.inf).argmax(axis=1)
    has_seed = np.isfinite(distances)
    distances = np.where(has_seed, distances, best[:, None])
    return initial, distances, has_seed, clearance


def explore(visible, edges, segments, initial, unary, fraction, evaluate, metric=True, iterations=50,
            progress=None, length_power=0):
    """Propose a seam using nearby measurements and verify its actual cost."""
    from .markov_triangles import _alpha_expansion
    count, nlabels = visible.shape
    npairs = nlabels * (nlabels - 1) // 2
    measured = np.zeros(len(edges), dtype=bool)
    rows = np.full(len(edges), -1, dtype=np.int64)
    cached = np.empty((0, npairs))
    labels = initial.copy()
    lengths = np.asarray(shapely.length(segments))
    midpoints = shapely.get_coordinates(shapely.line_interpolate_point(segments, .5, normalized=True))
    eligibility = visible[edges[:, 0]] | visible[edges[:, 1]]
    pairs = [(lo, hi) for hi in range(nlabels) for lo in range(hi)]
    power = 0 if length_power is None else length_power

    def measure(indexes):
        nonlocal cached
        indexes = np.asarray(indexes, dtype=np.int64)
        if not len(indexes):
            return
        values = evaluate(indexes)
        existing = rows[indexes] >= 0
        cached[rows[indexes[existing]]] = values[existing]
        new = indexes[~existing]
        rows[new] = np.arange(len(cached),len(cached)+len(new))
        cached = np.concatenate((cached,values[~existing]))
        measured[indexes] = True

    def estimates():
        nonlocal cached
        # Only actual measurements seed estimates: stale values never propagate
        # recursively. Keep a single table for the current graph.
        unknown = rows < 0
        indexes = np.flatnonzero(unknown)
        if len(indexes):
            rows[indexes] = np.arange(len(cached), len(cached) + len(indexes))
            cached = np.concatenate((cached, np.full((len(indexes), npairs), np.nan)))
        for pair, (lo, hi) in enumerate(pairs):
            eligible = eligibility[:, lo] & eligibility[:, hi]
            sources = np.flatnonzero(measured & eligible)
            targets = np.flatnonzero(~measured & eligible)
            if not len(sources) or not len(targets):
                continue
            tree = cKDTree(midpoints[sources])
            # Bound query temporaries for large graphs, as for raster sampling.
            for start in range(0, len(targets), 65536):
                selected = targets[start:start+65536]
                nearest = sources[tree.query(midpoints[selected])[1]]
                with np.errstate(over="ignore", invalid="ignore"):
                    values = cached[rows[nearest], pair] * (lengths[selected]/lengths[nearest])**power
                cached[rows[selected], pair] = np.where(np.isfinite(values), values, np.nan)
        available = np.ones(len(edges), dtype=bool)
        for pair, (lo, hi) in enumerate(pairs):
            required = ((visible[edges[:, 0], lo] & visible[edges[:, 1], hi])
                        | (visible[edges[:, 0], hi] & visible[edges[:, 1], lo]))
            available &= ~required | np.isfinite(cached[rows, pair])
        return available

    def propose():
        available = estimates()
        group_count, groups = connected_components(_graph(count, edges[~available]), directed=False)
        allowed = np.ones((group_count, nlabels), dtype=bool)
        np.logical_and.at(allowed, groups, visible)
        penalties = np.zeros(allowed.shape)
        np.add.at(penalties, groups, unary)
        seeds = np.zeros(group_count, dtype=int)
        seeds[groups] = labels
        keep = available & (groups[edges[:, 0]] != groups[edges[:, 1]])
        selected = np.flatnonzero(keep)
        links = groups[edges[selected]]
        table = np.nan_to_num(cached[rows[selected]], nan=0.)  # Ineligible pairs only.

        def cost(a, b):
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            result = np.zeros(len(a))
            different = lo != hi
            result[different] = table[np.flatnonzero(different),
                                      (hi * (hi - 1) // 2 + lo)[different]]
            return result

        bound = table.max(axis=1).sum() if len(table) and npairs else 0.
        # Estimates for different pairs may come from different places and need
        # not obey the triangle inequality, even when the measured function does.
        has_estimates = np.any(~measured[selected])
        result = _alpha_expansion(allowed, links, cost, bound, iterations,
                                  unary=penalties, swap=has_estimates or not metric, initial_labels=seeds)
        return result[groups]

    def energy(assignment):
        cut = np.flatnonzero(assignment[edges[:, 0]] != assignment[edges[:, 1]])
        lo, hi = np.sort(assignment[edges[cut]], axis=1).T
        return (unary[np.arange(count), assignment].sum()
                + cached[rows[cut], hi*(hi-1)//2+lo].sum())

    initial_edges = np.flatnonzero(labels[edges[:, 0]] != labels[edges[:, 1]])
    measure(initial_edges)
    remaining = np.flatnonzero(~measured)
    budget = int(math.ceil(fraction * len(remaining)))
    if fraction == 0 or not len(edges):
        return labels, measured
    if budget == len(remaining):
        measure(remaining)
        budget = 0
    else:
        # Sample the search area once, reserving capacity to validate one
        # complete alternative route. Include boundaries of unused candidates.
        probes = np.zeros(len(edges), dtype=bool)
        for label in np.setdiff1d(np.arange(nlabels), np.unique(labels)):
            trial = np.where(visible[:,label], label, labels)
            probes |= trial[edges[:,0]] != trial[edges[:,1]]
        sample_count = budget // 2
        seam_nodes = np.unique(edges[initial_edges])
        priority = lengths.copy()
        if len(seam_nodes):
            distances = dijkstra(_graph(count,edges,lengths), directed=False, indices=seam_nodes, min_only=True)
            priority = distances[edges].min(axis=1) + lengths/2
        ranked = np.lexsort((remaining,priority[remaining],~probes[remaining]))
        samples = remaining[ranked[:sample_count]]
        measure(samples)
        budget -= len(samples)
    candidate = propose()
    candidate_edges = np.flatnonzero(candidate[edges[:,0]] != candidate[edges[:,1]])
    unverified = candidate_edges[~measured[candidate_edges]]
    if len(unverified) <= budget:
        measure(unverified)
        if energy(candidate) < energy(initial):
            labels = candidate
    if progress:
        progress(f"one label solve; {measured.sum()}/{len(edges)} edges measured")
    return labels, measured
