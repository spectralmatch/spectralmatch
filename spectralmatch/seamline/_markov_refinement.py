"""Validate fixed-grid levels and refine a multi-image ownership map."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import shapely
from shapely.geometry import box
from shapely.strtree import STRtree

from .footprints import _polygon_parts
from .markov_triangles import _geometry_roundoff


@dataclass(frozen=True)
class GridLevel:
    mesh_max_edge: float
    corridor_half_width: float | None
    sample_spacing: float
    sample_size: float
    sampling_method: str
    idw_power: float
    idw_radius: float


def _distance(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
        threshold = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {threshold} number")
    return float(value)


def parse_grid_levels(seam_grid_levels, initial_seam):
    """Validate scales together so cached coordinates belong to every finer grid."""
    if initial_seam is not None and initial_seam != "coverage_growth":
        raise ValueError("initial_seam must be null or coverage_growth")
    if seam_grid_levels is None:
        seam_grid_levels = [{"mesh_max_edge": 200, "corridor_half_width": None, "sample_spacing": 20}]
    if not isinstance(seam_grid_levels, (list, tuple)) or not seam_grid_levels:
        raise ValueError("seam_grid_levels must be a nonempty list of level mappings")
    required = {"mesh_max_edge", "corridor_half_width", "sample_spacing"}
    optional = {"sample_size", "sampling_method", "idw_power", "idw_radius"}
    result = []
    for index, specification in enumerate(seam_grid_levels):
        name = f"seam_grid_levels[{index}]"
        if not isinstance(specification, Mapping):
            raise ValueError(f"{name} must be a mapping")
        missing = required.difference(specification)
        unknown = specification.keys() - required - optional
        if missing:
            raise ValueError(f"{name} is missing {', '.join(sorted(missing))}")
        if unknown:
            raise ValueError(f"{name} has unsupported keys: {', '.join(sorted(map(str, unknown)))}")
        mesh_max_edge = _distance(specification["mesh_max_edge"], f"{name}.mesh_max_edge")
        radius = specification["corridor_half_width"]
        if index == 0 and initial_seam is None and radius is not None:
            raise ValueError(f"{name}.corridor_half_width must be null when initial_seam is null")
        if radius is not None:
            radius = _distance(radius, f"{name}.corridor_half_width", allow_zero=True)
        spacing = _distance(specification["sample_spacing"], f"{name}.sample_spacing")
        size = _distance(specification.get("sample_size", 0), f"{name}.sample_size", allow_zero=True)
        method = specification.get("sampling_method", "bilinear")
        if method not in ("nearest", "bilinear", "average"):
            raise ValueError(f"{name}.sampling_method must be nearest, bilinear, or average")
        if method == "average" and not size:
            raise ValueError(f"{name}.sample_size must be positive for average sampling")
        power = _distance(specification.get("idw_power", 2), f"{name}.idw_power", allow_zero=True)
        idw_radius = _distance(specification.get("idw_radius", 2 * spacing), f"{name}.idw_radius")
        if result:
            ratio = result[-1].sample_spacing / spacing
            if (not math.isfinite(ratio) or ratio < 1
                    or abs(ratio - round(ratio)) > 16 * math.ulp(ratio)):
                raise ValueError(
                    f"The preceding sample_spacing must be an integer multiple of {name}.sample_spacing"
                )
        result.append(GridLevel(mesh_max_edge, radius, spacing, size, method, power, idw_radius))
    return tuple(result)


def split_by_ownership(faces, visible, ownership, coverages, precision):
    """Keep the incumbent cut as an admissible set of edges in the new mesh."""
    faces = np.asarray(faces, dtype=object)
    ownership = shapely.set_precision(ownership, precision)
    shapely.prepare(ownership)
    index = STRtree(ownership)
    initial = np.full(len(faces), -1, dtype=int)
    # Check coverage against prepared owner polygons in bounded batches. A
    # complete corridor can enclose thousands of existing boundary vertices.
    for start in range(0, len(faces), 16384):
        local, owners = index.query(faces[start:start + 16384])
        candidates = start + local
        covered = shapely.covers(ownership[owners], faces[candidates])
        initial[candidates[covered]] = owners[covered]
    contained = np.flatnonzero(initial >= 0)
    crossing = np.flatnonzero(initial == -1)
    new_faces = list(faces[contained])
    parents = list(contained)
    labels = list(initial[contained])
    local, neighbors = index.query(faces[crossing])
    cut_faces = crossing[local]
    intersects = shapely.intersects(ownership[neighbors], faces[cut_faces])
    cut_faces, neighbors = cut_faces[intersects], neighbors[intersects]
    pieces = shapely.intersection(ownership[neighbors], faces[cut_faces])
    for face, label, piece in zip(cut_faces, neighbors, pieces):
        for polygon in _polygon_parts(piece):
            if polygon.area > 0:
                new_faces.append(polygon)
                parents.append(face)
                labels.append(label)
    labels = np.asarray(labels, dtype=int)
    allowed = visible[parents]
    covered = np.zeros(len(faces))
    np.add.at(covered, parents, shapely.area(new_faces))
    if not len(labels):
        raise ValueError("Cannot preserve incumbent ownership on the refinement mesh")
    missing = np.flatnonzero(~allowed[np.arange(len(labels)), labels])
    if len(missing):
        # A clipped child can fit its incumbent's footprint even when the
        # unsplit parent triangle was only eligible for another source.
        pieces = np.asarray(new_faces, dtype=object)[missing]
        sources = np.asarray(coverages, dtype=object)[labels[missing]]
        outside = shapely.area(shapely.difference(pieces, sources))
        if np.any(outside > 8 * precision * shapely.length(pieces)):
            raise ValueError("Cannot preserve incumbent ownership outside eligible coverage")
        allowed[missing, labels[missing]] = True
    if np.any(np.abs(covered - shapely.area(faces)) > 16 * precision * shapely.length(faces)):
        raise ValueError("Cannot preserve incumbent ownership across the refinement mesh")
    return new_faces, allowed, labels


def _editable_corridor(ownership, radius):
    """Buffer the current shared seams, including every coupled junction."""
    polygons = np.asarray(list(ownership.values()), dtype=object)
    xmin, ymin, xmax, ymax = shapely.total_bounds(polygons)
    precision = 4 * _geometry_roundoff(box(xmin, ymin, xmax, ymax))
    polygons = shapely.set_precision(polygons, precision)
    left, right = STRtree(polygons).query(polygons, predicate="intersects")
    unique = left < right
    boundaries = shapely.boundary(polygons)
    shared = shapely.intersection(boundaries[left[unique]], boundaries[right[unique]])
    # Node shared ownership boundaries first, then join degree-two segments.
    # Buffering each tiny edge separately creates many redundant polygon joins.
    lines = shapely.line_merge(shared[shapely.length(shared) > 0])
    return shapely.union_all(shapely.buffer(lines, radius, quad_segs=2))


def _polygonal(geometry):
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    return shapely.union_all(_polygon_parts(geometry))


def _solve_grid_component(solve, args, prior, sampling, level, grid_sampler):
    stats = {}
    try:
        updated = solve(*args, initial_ownership=prior, sampling_candidates=sampling,
                        diagnostics=stats, grid_level=level, grid_sampler=grid_sampler)
    except ValueError as error:
        # Preserve a valid incumbent if coordinate-precision slivers prevent remeshing.
        if not str(error).startswith(("Delaunay size refinement stalled",
                                      "Delaunay size refinement did not converge",
                                      "Cannot preserve incumbent ownership")):
            raise
        return None, stats
    return updated, stats


def refine_grid_level(ownership, candidates, paths, terms, foreground, triangle_context,
                      edge_expression, crs, max_iterations, level, fraction, memory_mb,
                      solve, *, grid_sampler=None, progress=None, dispatch=None):
    """Solve all eligible labels together within each connected editable corridor.

    Each component is coupled internally, including where three or more seams meet.
    Its boundary halo owns fixed labels from the previous solution. No arbitrary
    spatial split can pin part of an editable route.
    """
    radius = level.corridor_half_width
    if not ownership or radius == 0 or (radius is not None and len(ownership) < 2):
        return ownership

    originals = {name: footprint for candidate in candidates for name, footprint in candidate.items()}
    names = list(originals)
    source_shapes = np.asarray(list(originals.values()), dtype=object)
    empty = shapely.Polygon()
    owner_shapes = np.asarray([ownership.get(name, empty) for name in names], dtype=object)
    mesh_profile = {0: level.mesh_max_edge}
    if radius is None:
        active = [{name: originals[name]} for name in names]
        return solve(active, paths, terms, foreground, triangle_context, edge_expression,
                     crs, max_iterations, bool(progress), mesh_profile, fraction, memory_mb,
                     initial_ownership=owner_shapes, grid_level=level, grid_sampler=grid_sampler)

    corridor = _editable_corridor(ownership, radius)
    if corridor.is_empty:
        return ownership

    source_index = STRtree(source_shapes)
    owner_index = STRtree(owner_shapes)
    jobs, domains = [], []
    for editable in _polygon_parts(corridor):
        domain = editable.buffer(2 * level.mesh_max_edge, quad_segs=2)
        # Query sources independently from old owners so a previously unused
        # image that covers the corridor can still be selected by the cut.
        indices = np.union1d(source_index.query(editable, predicate="intersects"),
                             owner_index.query(domain, predicate="intersects"))
        prior = [_polygonal(geometry) for geometry in shapely.intersection(owner_shapes[indices], domain)]
        movable = shapely.intersection(source_shapes[indices], editable)
        pinned = shapely.difference(prior, editable)
        allowed = [_polygonal(geometry) for geometry in shapely.union(movable, pinned)]
        keep = [index for index, geometry in enumerate(allowed) if geometry.area > 0]
        if len(keep) < 2:
            continue

        sources = tuple(names[indices[index]] for index in keep)
        active = [{name: allowed[index]} for name, index in zip(sources, keep)]
        sampling = [{name: originals[name]} for name in sources]
        local_paths = {name: paths[name] for name in sources if name in paths}
        args = (active, local_paths, terms, foreground.intersection(domain),
                triangle_context, edge_expression, crs, max_iterations, False,
                mesh_profile, fraction, memory_mb)
        jobs.append((solve, args, [prior[index] for index in keep], sampling, level, grid_sampler))
        domains.append((editable, sources))

    if progress:
        progress(f"grid level ±{radius:g} at {level.mesh_max_edge:g}: {len(jobs)} connected corridors")

    results = (dispatch(_solve_grid_component, jobs) if dispatch and len(jobs) > 1
               else (_solve_grid_component(*job) for job in jobs))
    updates, removed = defaultdict(list), defaultdict(list)
    faces = measured = changed = skipped = 0
    for (editable, sources), (refined, stats) in zip(domains, results):
        if refined is None:
            skipped += 1
            continue
        faces += stats.get("faces", 0)
        measured += stats.get("measured_edges", 0)
        if stats.get("changed", False):
            changed += 1
            for name in sources:
                removed[name].append(editable)
                if name in refined:
                    updates[name].extend(_polygon_parts(refined[name].intersection(editable)))

    result = dict(ownership)
    if removed:
        xmin, ymin, xmax, ymax = shapely.total_bounds(list(ownership.values()))
        precision = 4 * _geometry_roundoff(box(xmin, ymin, xmax, ymax))
        for name, domains in removed.items():
            outside = result.get(name, empty).difference(shapely.union_all(domains))
            result[name] = shapely.set_precision(shapely.union_all([outside, *updates[name]]), precision)
    if progress:
        progress(f"grid level ±{radius:g} at {level.mesh_max_edge:g} finished "
                 f"{changed} updated, {skipped} retained after geometry checks, "
                 f"{faces} faces, {measured} measured edges")
    return {name: geometry for name, geometry in result.items() if geometry.area > 0}
