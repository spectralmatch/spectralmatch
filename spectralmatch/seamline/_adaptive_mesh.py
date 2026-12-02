"""Distance-sized meshes with exact source eligibility and no angle refinement."""

import numpy as np
import shapely
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .footprints import _polygon_parts


DEFAULT_EDGE_LENGTH_CURVE = ((0, 20), (100, 20), (400, 200), (500, 200))


def validate_edge_curve(value):
    """Validate distance/edge-length knots for a nondecreasing piecewise line."""
    if value is None:
        value = DEFAULT_EDGE_LENGTH_CURVE
    message = (
        "mesh_max_edge_length_curve must contain one or more [distance, edge length] points: "
        "finite numbers, nonnegative strictly increasing distances, and positive "
        "nondecreasing edge lengths."
    )
    try:
        if any(not isinstance(v, (int, float, np.integer, np.floating))
               or isinstance(v, (bool, np.bool_)) for point in value for v in point):
            raise ValueError(message)
        points = np.asarray(value, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) == 0
            or not np.isfinite(points).all()
            or points[0, 0] < 0
            or np.any(np.diff(points[:, 0]) <= 0)
            or np.any(points[:, 1] <= 0)
            or np.any(np.diff(points[:, 1]) < 0)
        ):
            raise ValueError(message)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    return points


def curve_edge_lengths(distances, curve):
    """Join the supplied knots with straight lines; hold both endpoints constant."""
    points = np.asarray(curve, dtype=float)
    return np.interp(distances, points[:, 0], points[:, 1])


def _polygonal(geometry):
    parts = [part for part in _polygon_parts(geometry) if part.area > 0]
    return unary_union(parts) if parts else None


def _coverage_regions(coverages):
    """Partition coverage into disjoint regions with constant eligible sources."""
    regions = []
    for index, coverage in enumerate(coverages):
        if coverage.is_empty:
            continue
        if not regions:
            regions = [(coverage, (index,))]
            continue
        geometries = [region[0] for region in regions]
        hits = set(STRtree(geometries).query(coverage, predicate="intersects"))
        existing = unary_union([geometries[i] for i in sorted(hits)])
        remaining = _polygonal(coverage.difference(existing))
        following = []
        for i, (region, owners) in enumerate(regions):
            if i not in hits:
                following.append((region, owners))
                continue
            intersection = _polygonal(region.intersection(coverage))
            difference = _polygonal(region.difference(coverage))
            if intersection is not None:
                following.append((intersection, owners + (index,)))
            if difference is not None:
                following.append((difference, owners))
        if remaining is not None:
            following.append((remaining, (index,)))
        regions = following
    return regions


def _lines(geometry):
    if geometry.geom_type in {"LineString", "LinearRing"}:
        yield geometry
    else:
        for part in getattr(geometry, "geoms", ()):
            yield from _lines(part)


def _distance_tree(boundaries, tolerance):
    # Simplification is ONLY for distance queries. Exact coverage geometries
    # remain untouched, including holes and narrow overlap corridors.
    segments = []
    for boundary in boundaries:
        for line in _lines(boundary.simplify(tolerance, preserve_topology=True)):
            coordinates = np.asarray(line.coords)
            pairs = np.stack((coordinates[:-1], coordinates[1:]), axis=1)
            pairs = pairs[np.any(pairs[:, 0] != pairs[:, 1], axis=1)]
            segments.extend(shapely.linestrings(pairs))
    return STRtree(segments)


def _adaptive_squares(shared, boundary_tree, curve, limit):
    """Yield square batches whose diagonal meets the local edge-size target."""
    tree = STRtree(shared)
    bounds = shapely.total_bounds(shared)
    span = max(bounds[2]-bounds[0], bounds[3]-bounds[1])
    # Anchor the dyadic levels to the requested boundary spacing. Anchoring to
    # a one-unit grid could turn a 20 m target into 11.3 m diagonals, needlessly
    # tripling the triangle count along every boundary.
    base = curve[0, 1]/np.sqrt(2)
    cells = 2**int(np.ceil(np.log2(max(span, base)/base)))
    pending = np.array([[0, 0, cells]], dtype=np.int64)
    while len(pending):
        if len(pending) > 2*limit:
            raise ValueError("Adaptive mesh exceeds the cell budget; increase mesh_max_edge_length_curve edge lengths.")
        ix, iy, step = pending.T
        x, y = bounds[0]+ix*base, bounds[1]+iy*base
        right, top = bounds[0]+(ix+step)*base, bounds[1]+(iy+step)*base
        squares = shapely.box(x, y, right, top)
        si, ri = tree.query(squares)
        intersects = shapely.intersects(shared[ri], squares[si])
        keep = np.unique(si[intersects])
        pending = pending[keep]
        if not len(pending):
            break
        ix, iy, step = pending.T
        x, y = bounds[0]+ix*base, bounds[1]+iy*base
        right, top = bounds[0]+(ix+step)*base, bounds[1]+(iy+step)*base
        size = step*base
        indexes, nearest_distances = boundary_tree.query_nearest(
            shapely.points(x+size/2, y+size/2), return_distance=True, all_matches=False,
        )
        distances = np.empty(len(pending))
        distances[indexes[0]] = nearest_distances
        # Distance is 1-Lipschitz. This lower bound makes the target conservative
        # over the ENTIRE cell, not just its center.
        nearest = np.maximum(0, distances - size/np.sqrt(2) - curve[0, 1]/20)
        target = curve_edge_lengths(nearest, curve)
        finished = size*np.sqrt(2) <= target*(1+1e-10)
        if np.any(finished):
            # Integer lattice indices make shared coordinates identical across
            # refinement levels, including at large projected offsets.
            yield np.column_stack((x, y, right, top))[finished]
        split = pending[~finished]
        if not len(split):
            break
        half = split[:, 2]//2
        if np.any(half == 0):
            raise ValueError("mesh_max_edge_length_curve is below coordinate precision.")
        pending = np.concatenate([
            np.column_stack((split[:, 0]+dx*half, split[:, 1]+dy*half, half))
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))
        ])


def adaptive_mesh(coverages, curve, precision, limit, boundary_reference=None, progress=None):
    """Keep forced regions whole; triangulate exact overlapping regions by size.

    Returned forced faces may be polygons with holes. Their labels are fixed;
    they need no interior triangles. Shared faces are triangles. Exact overlays
    preserve every eligible source, even in strips narrower than a grid cell.
    """
    curve = validate_edge_curve(curve)
    coverages = [shapely.set_precision(g, precision) for g in coverages]
    regions = _coverage_regions(coverages)
    if progress:
        progress(f"partitioned coverage into {len(regions)} source-eligibility regions")
    faces, visibility = [], []
    shared, shared_owners = [], []

    def append(face, owners):
        if face.is_empty or face.area <= 0:
            return
        if len(faces) >= limit:
            raise ValueError("Adaptive mesh exceeds the face budget; increase mesh_max_edge_length_curve edge lengths.")
        visible = np.zeros(len(coverages), dtype=bool)
        visible[list(owners)] = True
        faces.append(face)
        visibility.append(visible)

    for region, owners in regions:
        for part in _polygon_parts(region):
            if len(owners) == 1:
                append(part, owners)
            else:
                shared.append(part)
                shared_owners.append(owners)
    if not shared:
        return faces, np.asarray(visibility, dtype=bool)

    boundaries = [g.boundary for g in coverages]
    if boundary_reference is not None:
        boundaries.extend(boundary_reference)
    distance_tree = _distance_tree(boundaries, curve[0, 1]/20)
    shared = np.asarray(shared, dtype=object)
    shapely.prepare(shared)
    shared_tree = STRtree(shared)
    reported = len(faces)
    for squares in _adaptive_squares(shared, distance_tree, curve, limit):
        for offset in range(0, len(squares), 2048):
            x, y, right, top = squares[offset:offset+2048].T
            p00 = np.column_stack((x, y))
            p10 = np.column_stack((right, y))
            p01 = np.column_stack((x, top))
            p11 = np.column_stack((right, top))
            coordinates = np.concatenate((np.stack((p00, p10, p11), axis=1),
                                          np.stack((p00, p11, p01), axis=1)))
            triangles = shapely.set_precision(shapely.polygons(coordinates), precision)
            ti, ri = shared_tree.query(triangles)
            intersects = shapely.intersects(shared[ri], triangles[ti])
            ti, ri = ti[intersects], ri[intersects]
            inside = shapely.covers(shared[ri], triangles[ti])
            clipped = triangles[ti].copy()
            clipped[~inside] = shapely.intersection(triangles[ti[~inside]], shared[ri[~inside]])
            for geometry, region_index in zip(clipped, ri):
                owners = shared_owners[region_index]
                for part in _polygon_parts(geometry):
                    # No angle/area refinement: exact boundary vertices cannot
                    # trigger recursive quality refinement across the mosaic.
                    if part.area <= 0:
                        continue
                    if not part.interiors and len(part.exterior.coords) == 4:
                        append(part, owners)
                    else:
                        for face in shapely.constrained_delaunay_triangles(part).geoms:
                            append(shapely.set_precision(face, precision), owners)
        if progress and len(faces)-reported >= 100000:
            progress(f"built {len(faces)} adaptive faces")
            reported = len(faces)
    return faces, np.asarray(visibility, dtype=bool)
