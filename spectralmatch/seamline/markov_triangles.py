"""Triangle meshes, sampled raster costs and hierarchical Markov optimization."""

import math
import warnings
from collections import OrderedDict
from itertools import combinations
from time import perf_counter

import numpy as np
import shapely
from osgeo import gdal
from pyproj import CRS
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely import (
    contains_xy,
    intersects_xy,
    set_precision,
)
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

try:
    import maxflow
except ImportError:
    maxflow = None

from .footprints import _polygon_parts
from ..utils_logging import _print_line

_LAPLACIAN_VARIABLES = {"laplacian_difference", "laplacian_magnitude"}
_SHEN_VARIABLES = {"brightness_difference", "edge_mismatch", "local_texture"}
_IMAGE_VARIABLES = _LAPLACIAN_VARIABLES | _SHEN_VARIABLES


# Bound mesh size independently of pixel-sampling batches.
_MAX_MESH_FACES = 3_000_000


def _geometry_roundoff(geometry):
    """Coordinate-scale tolerance for floating-point overlay, not pixel simplification."""
    return 32 * np.spacing(max(1.0, *map(abs, geometry.bounds)))


def _mesh(coverages, edge_length=20, progress=None):
    """One uniform Delaunay pass, used by geometry tests and diagnostics."""
    from ._delaunay_mesh import DelaunayMesh
    precision = _geometry_roundoff(unary_union(coverages))
    mesh = DelaunayMesh(coverages, precision, _MAX_MESH_FACES)
    return mesh.build(edge_length, progress=progress)


def _adjacency(faces):
    """Find full or partial shared edges, excluding point-only contacts."""
    faces = np.asarray(faces, dtype=object)
    tree = STRtree(faces)
    pairs = tree.query(faces, predicate="intersects").T
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    shared = shapely.intersection(faces[pairs[:, 0]], faces[pairs[:, 1]])
    kinds = shapely.get_type_id(shared)
    # Most mesh faces have one shared segment. Batch that case and unwrap
    # collections only where a clipped edge has more than one part.
    indexes = np.flatnonzero((kinds == 1) & (shapely.length(shared) > 0))
    segments = list(shared[indexes])
    edges = indexes.tolist()
    for index in np.flatnonzero(np.isin(kinds, (5, 7))):
        pending = [shared[index]]
        while pending:
            part = pending.pop()
            if part.geom_type == "LineString" and part.length > 0:
                edges.append(index)
                segments.append(part)
            elif part.geom_type in {"MultiLineString", "GeometryCollection"}:
                pending.extend(part.geoms)
    order = np.argsort(edges, kind="stable")
    return pairs[np.asarray(edges, dtype=int)[order]], [segments[i] for i in order]


def _clip_candidates(candidates, bounds):
    region = box(*bounds)
    result = []
    for candidate in candidates:
        clipped = {
            name: unary_union(_polygon_parts(geometry.intersection(region)))
            for name, geometry in candidate.items()
            if geometry.intersects(region)
        }
        clipped = {
            name: geometry
            for name, geometry in clipped.items()
            if not geometry.is_empty
        }
        if clipped:
            result.append(clipped)
    return result


def _quadtree(candidates, max_images, overlap, max_depth):
    """Plan overlapping nodes; stop when subdivision cannot reduce label count."""
    bounds = unary_union([g for c in candidates for g in c.values()]).bounds
    levels = [[("root", bounds, candidates)]]
    children = {}
    for _ in range(max_depth):
        following = []
        for key, (xmin, ymin, xmax, ymax), source in levels[-1]:
            if len(source) <= max_images:
                continue
            xm, ym = (xmin + xmax) / 2, (ymin + ymax) / 2
            dx, dy = (xmax - xmin) * overlap / 2, (ymax - ymin) * overlap / 2
            boxes = [
                (xmin, ymin, xm + dx, ym + dy),
                (xm - dx, ymin, xmax, ym + dy),
                (xmin, ym - dy, xm + dx, ymax),
                (xm - dx, ym - dy, xmax, ymax),
            ]
            nodes = [
                (f"{key}.{i}", bounds, _clip_candidates(source, bounds))
                for i, bounds in enumerate(boxes)
            ]
            nodes = [node for node in nodes if node[2]]
            if len(nodes) < 2 or all(len(node[2]) == len(source) for node in nodes):
                continue
            children[key] = [node[0] for node in nodes]
            following.extend(nodes)
        if not following:
            break
        levels.append(following)
    return levels, children


def _reduce(values, reducer, axis=0):
    """Select a single band or scale directly, or aggregate multiple values with the requested reducer."""
    if reducer is None:
        return np.take(values, 0, axis=axis)
    return {"average": np.mean, "largest": np.max, "smallest": np.min}[reducer](
        values, axis=axis
    )


def _variables(specification):
    """Validate weighted terms without modifying the specification or opening disabled rasters."""
    if not isinstance(specification, (list, tuple)):
        raise ValueError(
            "Raster cost selections must be a list of four-item terms."
        )
    terms = []
    for term in specification:
        if not isinstance(term, (list, tuple)) or len(term) != 4:
            raise ValueError(
                "Each variable requires [name_or_path, weight, GSD selection, band selection]."
            )
        variable, weight, scales, channels = term
        if not isinstance(variable, str) or not variable.strip():
            raise ValueError(
                "Raster cost variable must be a built-in feature or a raster path."
            )
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("Variable weights must be finite and nonnegative.")
        selections = []
        for selection, kind in [(scales, "GSDs"), (channels, "bands")]:
            if isinstance(selection, dict):
                if len(selection) != 1 or next(iter(selection)) not in {
                    "average",
                    "largest",
                    "smallest",
                }:
                    raise ValueError(
                        f"{kind} require one reducer: average, largest or smallest."
                    )
                reducer, values = next(iter(selection.items()))
            else:
                reducer, values = None, selection
            if not isinstance(values, (tuple, list)) or not values:
                raise ValueError(f"{kind} must be a nonempty list.")
            if reducer is None and len(values) > 1 and kind == "bands" and variable in _SHEN_VARIABLES:
                reducer = "average"
            if reducer is not None and len(values) < 2:
                raise ValueError(
                    f"{kind} aggregation requires at least two values; use a plain one-item list for a single value."
                )
            if reducer is None and len(values) != 1:
                raise ValueError(
                    f"Multiple {kind} require an average, largest or smallest reducer."
                )
            for value in values:
                if not (
                    (type(value) is int and value > 0)
                    or (kind == "GSDs" and isinstance(value, str) and value == "native")
                ):
                    raise ValueError(
                        f"{kind} must contain positive integers{' or native' if kind == 'GSDs' else ''}."
                    )
            if len(set(values)) != len(values):
                raise ValueError(f"{kind} must not contain duplicates.")
            selections.extend([reducer, tuple(values)])
        if weight:
            terms.append((variable, float(weight), *selections))
    return terms


def _native_resolution(dataset, crs):
    """Return the smallest pixel-axis length in the working CRS, using GDAL's suggested grid when reprojection is needed."""
    if CRS(dataset.GetProjection()) != crs:
        dataset = gdal.AutoCreateWarpedVRT(dataset, None, crs.to_wkt())
    transform = dataset.GetGeoTransform()
    resolution = min(
        math.hypot(transform[1], transform[4]), math.hypot(transform[2], transform[5])
    )
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Raster requires a finite positive native resolution.")
    return resolution


def _sources(frame, image_field_name, specification):
    """Validate source footprints, projected georeferencing, selected bands and external cost rasters."""
    if not frame.crs.is_projected:
        raise ValueError(
            "Triangle seamlines require a projected CRS; reproject inputs first."
        )
    paths = dict(zip(frame[image_field_name], frame.image_path))
    band_counts, resolutions = [], []
    for name, path in paths.items():
        try:
            with gdal.Open(path) as dataset:
                if (
                    not dataset.GetProjection()
                    or CRS(dataset.GetProjection()) != frame.crs
                ):
                    raise ValueError(
                        f"Raster and footprints must have the same CRS: {path}"
                    )
                transform = dataset.GetGeoTransform(can_return_null=True)
                if transform is None or gdal.InvGeoTransform(transform) is None:
                    raise ValueError(
                        f"Raster requires an invertible geotransform: {path}"
                    )
                extent = Polygon(
                    [
                        gdal.ApplyGeoTransform(transform, col, row)
                        for col, row in [
                            (0, 0),
                            (dataset.RasterXSize, 0),
                            (dataset.RasterXSize, dataset.RasterYSize),
                            (0, dataset.RasterYSize),
                        ]
                    ]
                )
                geometry = frame.loc[frame[image_field_name] == name].geometry.iloc[0]
                if geometry.difference(extent).area > 1e-9 * max(1, geometry.area):
                    raise ValueError(f"Footprint extends outside its raster: {path}")
                band_counts.append(dataset.RasterCount)
                resolutions.append(_native_resolution(dataset, frame.crs))
        except RuntimeError as exc:
            raise ValueError(f"Cannot read raster {path}: {exc}") from exc
    terms, external = [], {}
    for variable, weight, scale_reducer, scales, band_reducer, bands in _variables(
        specification
    ):
        if variable in _IMAGE_VARIABLES:
            count = min(band_counts)
            resolution = min(resolutions)
        else:
            if variable not in external:
                try:
                    with gdal.Open(variable) as dataset:
                        if (
                            not dataset.GetProjection()
                            or dataset.GetGeoTransform(can_return_null=True) is None
                            or gdal.InvGeoTransform(dataset.GetGeoTransform()) is None
                        ):
                            raise ValueError(
                                f"External cost raster requires a CRS and invertible geotransform: {variable}"
                            )
                        external[variable] = (
                            dataset.RasterCount,
                            _native_resolution(dataset, frame.crs),
                        )
                except RuntimeError as exc:
                    raise ValueError(
                        f"Cannot read cost raster {variable}: {exc}"
                    ) from exc
            count, resolution = external[variable]
        if max(bands) > count:
            raise ValueError(f"Selected bands are unavailable for {variable}.")
        terms.append(
            (
                variable,
                weight,
                scale_reducer,
                tuple(resolution if gsd == "native" else gsd for gsd in scales),
                band_reducer,
                bands,
            )
        )
    return (
        [{row[image_field_name]: row.geometry} for _, row in frame.iterrows()],
        paths,
        terms,
    )


def _pixel_coordinates(transform, coordinates):
    """Invert the affine transform after removing its large map-space origin.

    Applying the inverse offset to absolute map coordinates can round a point
    just inside a valid pixel onto the adjacent NoData pixel at its boundary.
    """
    inverse = gdal.InvGeoTransform(transform)
    if inverse is None:
        raise ValueError("Raster requires an invertible geotransform.")
    x = coordinates[:, 0] - transform[0]
    y = coordinates[:, 1] - transform[3]
    return inverse[1] * x + inverse[2] * y, inverse[4] * x + inverse[5] * y


class _RasterSampler:
    """Cache GDAL average-resampled VRTs and bounded pixel windows for one optimization node."""

    def __init__(self, crs):
        self.crs = crs
        self.datasets = {}
        self.tiles = OrderedDict()
        self._window_size = 256

    def close(self):
        """Release cached windows and GDAL datasets before a worker returns."""
        self.tiles.clear()
        self.datasets.clear()

    def sample(self, path, coordinates, bands, gsd, native_fallback=False):
        """Read values and validity masks in 256-pixel windows on a map-aligned GSD grid."""
        key = (path, gsd)
        if key not in self.datasets:
            self.datasets[key] = (
                gdal.Open(path)
                if gsd is None
                else gdal.Warp(
                    "",
                    path,
                    format="VRT",
                    dstSRS=self.crs,
                    xRes=gsd,
                    yRes=gsd,
                    targetAlignedPixels=True,
                    resampleAlg="average",
                    outputType=gdal.GDT_Float64,
                    dstNodata=float("nan"),
                )
            )
        dataset = self.datasets[key]
        col, row = _pixel_coordinates(dataset.GetGeoTransform(), coordinates)
        for values, size in [(col, dataset.RasterXSize), (row, dataset.RasterYSize)]:
            values[np.isclose(values, size, rtol=0, atol=1e-7)] = size - 1e-7
            values[np.isclose(values, 0, rtol=0, atol=1e-7)] = 0
        cols, rows = np.floor(col).astype(int), np.floor(row).astype(int)
        inside = np.flatnonzero(
            (cols >= 0)
            & (cols < dataset.RasterXSize)
            & (rows >= 0)
            & (rows < dataset.RasterYSize)
        )
        result = np.full((len(coordinates), len(bands)), np.nan)
        size = self._window_size
        unique, groups = np.unique(
            np.column_stack((cols[inside] // size, rows[inside] // size)),
            axis=0,
            return_inverse=True,
        )
        order = np.argsort(groups, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(groups, minlength=len(unique)))]
        for tile, (tx, ty) in enumerate(unique):
            selected = inside[order[starts[tile] : starts[tile + 1]]]
            xoff, yoff = int(tx * size), int(ty * size)
            width = min(size, dataset.RasterXSize - xoff)
            height = min(size, dataset.RasterYSize - yoff)
            for channel, number in enumerate(bands):
                tile_key = (path, gsd, number, int(tx), int(ty))
                if tile_key not in self.tiles:
                    band = dataset.GetRasterBand(number)
                    data = band.ReadAsArray(xoff, yoff, width, height)
                    valid = (
                        band.GetMaskBand().ReadAsArray(xoff, yoff, width, height) != 0
                    )
                    self.tiles[tile_key] = np.where(valid, data, np.nan)
                    if len(self.tiles) > 64:
                        self.tiles.popitem(last=False)
                self.tiles.move_to_end(tile_key)
                result[selected, channel] = self.tiles[tile_key][
                    rows[selected] - yoff, cols[selected] - xoff
                ]
        # Warped cells centered outside rotated rasters can omit valid edge
        # slivers; use the original pixel only where the VRT has no value.
        missing = ~np.isfinite(result).all(axis=1)
        if native_fallback and missing.any():
            native = self.sample(path, coordinates[missing], bands, None)
            result[missing] = np.where(
                np.isfinite(result[missing]), result[missing], native
            )
        return result


def _laplacian(candidate, paths, coordinates, bands, gsd, sampler):
    """Evaluate a five-point map-space Laplacian of an image or child mosaic, extending missing neighbors by the center."""
    offsets = np.array([(0, 0), (gsd, 0), (-gsd, 0), (0, gsd), (0, -gsd)])
    stencil = (coordinates[:, None, :] + offsets).reshape(-1, 2)
    pixels = np.full((len(stencil), len(bands)), np.nan)
    covered = np.zeros(len(stencil), dtype=bool)
    for name, geometry in candidate.items():
        selected = intersects_xy(geometry, *stencil.T) & ~covered
        if not selected.any():
            continue
        points = stencil[selected]
        values = sampler.sample(paths[name], points, bands, gsd, native_fallback=True)
        # Overlay and pixel-coordinate roundoff can put a boundary point a few
        # ulps inside the polygon. Retry only invalid samples within that tiny
        # tolerance; real interior NoData must still fail, and valid bands stay
        # unchanged. Do not scale this tolerance with the sampling GSD.
        tolerance = 8 * _geometry_roundoff(geometry)
        invalid = np.flatnonzero(~np.isfinite(values).all(axis=1))
        boundary = np.zeros(len(points), dtype=bool)
        if len(invalid):
            boundary[invalid] = shapely.dwithin(
                shapely.points(points[invalid]), geometry.boundary, tolerance
            )
        for dx, dy in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]:
            missing = boundary & ~np.isfinite(values).all(axis=1)
            if not missing.any():
                break
            inward = points[missing] + np.array([dx, dy]) * (2 * tolerance)
            inside = contains_xy(geometry, *inward.T)
            indices = np.flatnonzero(missing)[inside]
            values[indices] = np.where(
                np.isfinite(values[indices]),
                values[indices],
                sampler.sample(
                    paths[name], inward[inside], bands, gsd, native_fallback=True
                ),
            )
        pixels[selected] = values
        covered[selected] = True
    pixels = pixels.reshape(len(coordinates), 5, len(bands))
    centers = pixels[:, 0]
    invalid = np.flatnonzero(covered[::5] & ~np.isfinite(centers).all(axis=1))
    if len(invalid):
        x, y = map(float, coordinates[invalid[0]])
        source = next(
            paths[name] for name, geometry in candidate.items()
            if geometry.intersects(shapely.Point(x, y))
        )
        raise ValueError(
            "A footprint includes nodata or nonfinite raster samples: "
            f"input={source}, x={x!r}, y={y!r}, bands={list(bands)}, gsd={gsd!r}. "
            "Check valid-data footprints for the selected bands."
        )
    centers = np.nan_to_num(centers, nan=0)
    neighbors = np.where(np.isfinite(pixels[:, 1:]), pixels[:, 1:], centers[:, None])
    return (neighbors.sum(axis=1) - 4 * centers) / gsd**2


def _edge_samples(segments, spacing):
    """Place evenly spaced midpoint samples on every edge and retain their edge indices."""
    sizes = np.array([max(1, math.ceil(line.length / spacing)) for line in segments])
    coordinates = np.concatenate(
        [
            np.asarray(line.coords)[0]
            + ((np.arange(size) + 0.5) / size)[:, None]
            * (np.asarray(line.coords)[-1] - np.asarray(line.coords)[0])
            for line, size in zip(segments, sizes)
        ]
    )
    return (
        np.r_[0, sizes.cumsum()[:-1]],
        np.repeat(np.arange(len(segments)), sizes),
        coordinates,
    )


# Earlier raster stages can initialize a GDAL thread pool before node workers fork.
# Keep reads and warps serial inside each node; independent nodes still run in parallel.
@gdal.config_option("GDAL_NUM_THREADS", "1")
def _shared_samples(candidates, paths, plans, terms, crs, edge_visibility=None,
                    *, minimum_spacing=0, sampler=None):
    """Batch all requested bands and coordinates per raster/GSD, sharing built-in Laplacians and repeated external reads."""
    groups = {}
    for variable, _, _, scales, _, bands in terms:
        source = None if variable in _LAPLACIAN_VARIABLES else variable
        for gsd in scales:
            group = groups.setdefault(
                (source, gsd), {"bands": set(), "spacings": set()}
            )
            group["bands"].update(bands)
            group["spacings"].add(max(min(scales), minimum_spacing))
    owns_sampler = sampler is None
    if owns_sampler:
        sampler = _RasterSampler(crs)
    try:
        for (source, gsd), group in groups.items():
            bands = tuple(sorted(group["bands"]))
            spacings = sorted(group.pop("spacings"))
            # Different terms keep their own sample locations and reducers.
            # Deduplicate their union, then restore each term's order by index.
            coordinates, inverse = np.unique(
                np.concatenate([plans[spacing][2] for spacing in spacings]),
                axis=0,
                return_inverse=True,
            )
            offsets = np.r_[
                0, np.cumsum([len(plans[spacing][2]) for spacing in spacings])
            ]
            group["indices"] = {
                spacing: inverse[offsets[i] : offsets[i + 1]]
                for i, spacing in enumerate(spacings)
            }
            group["bands"] = {band: i for i, band in enumerate(bands)}
            if source is None:
                needed = np.ones((len(candidates), len(coordinates)), dtype=bool)
                if edge_visibility is not None:
                    needed[:] = False
                    for spacing in spacings:
                        indices = group["indices"][spacing]
                        sample_edges = plans[spacing][1]
                        for label in range(len(candidates)):
                            np.logical_or.at(
                                needed[label], indices, edge_visibility[sample_edges, label]
                            )
                values = np.zeros((len(candidates), len(coordinates), len(bands)))
                for label, candidate in enumerate(candidates):
                    selected = needed[label]
                    if selected.any():
                        values[label, selected] = _laplacian(
                            candidate, paths, coordinates[selected], bands, gsd, sampler
                        )
                group["values"] = values
            else:
                values = sampler.sample(source, coordinates, bands, gsd)
                if not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError(
                        f"External cost raster must provide finite nonnegative values at every seam sample: {source}"
                    )
                group["values"] = values
    finally:
        if owns_sampler:
            sampler.close()
    return groups


def _edge_costs(candidates, paths, segments, terms, crs, edge_visibility=None, memory_mb=256):
    """Reduce samples in bounded batches; closures retain scalar pair costs only."""
    from ._markov_sampling import all_term_costs
    pair_count = len(candidates) * (len(candidates) - 1) // 2
    table = np.zeros((len(segments), pair_count))
    values = all_term_costs(candidates, paths, segments, terms, crs, edge_visibility, memory_mb)
    for term, value in zip(terms, values):
        table += term[1] * value
    def cost(left, right):
        lo, hi = np.minimum(left, right), np.maximum(left, right)
        result = np.zeros(len(segments))
        different = lo != hi
        result[different] = table[np.flatnonzero(different), (hi*(hi-1)//2+lo)[different]]
        return result
    nonmetric = any(v == "laplacian_difference" and "smallest" in (sr, br)
                    for v, _, sr, _, br, _ in terms)
    return cost, table.max(axis=1).sum() if pair_count else 0., nonmetric


def _binary_cut(unary, edges, weights):
    """Solve a submodular binary energy and return the nodes assigned to its second state."""
    unary = unary - unary.min(axis=1, keepdims=True)
    graph = maxflow.Graph[float](len(unary), len(edges))
    nodes = graph.add_nodes(len(unary))
    graph.add_grid_tedges(nodes, unary[:, 1], unary[:, 0])
    graph.add_edges(edges[:, 0], edges[:, 1], weights, weights)
    graph.maxflow()
    return graph.get_grid_segments(nodes)


def _alpha_expansion(
    visible, edges, cost, upper_bound, max_iterations, unary=None, swap=False, initial_labels=None
):
    """Minimize assignment and pair costs by alpha expansion, or alpha-beta swaps for nonmetric reducers; convergence is move-local."""
    if not visible.any(axis=1).all():
        raise ValueError("No image covers a mesh face or foreground component.")
    unary = np.zeros(visible.shape) if unary is None else unary
    labels = (np.where(visible, unary, np.inf).argmin(axis=1) if initial_labels is None
              else np.asarray(initial_labels, dtype=int).copy())
    if not visible[np.arange(len(labels)), labels].all():
        raise ValueError("Initial labels violate source coverage")
    nodes = np.arange(len(labels))
    left, right = edges.T
    energy = float(unary[nodes, labels].sum() + cost(labels[left], labels[right]).sum())
    hard = 4 * (upper_bound + unary.max(axis=1).sum()) + 1
    if not np.isfinite(hard):
        raise ValueError(
            "Graph capacities overflow; reduce weights or rescale raster costs."
        )
    for _ in range(max_iterations):
        changed = False
        moves = (
            combinations(range(visible.shape[1]), 2)
            if swap
            else ((a, None) for a in range(visible.shape[1]))
        )
        for alpha, beta in moves:
            if swap:
                active = (labels == alpha) | (labels == beta)
                first = np.where(active, alpha, labels)
                second = np.where(active, beta, labels)
            else:
                first, second = labels, np.full(len(labels), alpha)
            e00 = cost(first[left], first[right])
            e01 = cost(first[left], second[right])
            e10 = cost(second[left], first[right])
            e11 = cost(second[left], second[right])
            weights = (e01 + e10 - e00 - e11) / 2
            if np.any(weights < -1e-8 * max(1, upper_bound)):
                raise ValueError(
                    "Alpha expansion requires metric costs; use swap moves for minimum reducers."
                )
            weights = np.maximum(weights, 0)
            terminals = np.column_stack((unary[nodes, first], unary[nodes, second]))
            np.add.at(terminals[:, 1], left, e10 - e00 - weights)
            np.add.at(terminals[:, 1], right, e01 - e00 - weights)
            terminals[~visible[nodes, first], 0] += hard
            terminals[~visible[nodes, second], 1] += hard
            proposal = np.where(_binary_cut(terminals, edges, weights), second, first)
            if not visible[nodes, proposal].all():
                raise RuntimeError("Graph cut violated an image visibility constraint.")
            candidate = float(
                unary[nodes, proposal].sum()
                + cost(proposal[left], proposal[right]).sum()
            )
            if candidate < energy - 1e-12 * max(1, abs(energy)):
                labels, energy, changed = proposal, candidate, True
        if not changed:
            return labels
    warnings.warn(
        "Graph optimization reached solver_max_iterations; increase it to reach convergence.",
        RuntimeWarning,
        stacklevel=2,
    )
    return labels


def _triangle_centroids(faces):
    """Use vertex means for triangles, avoiding cancellation in overlay slivers."""
    coordinates = shapely.get_coordinates(faces)
    if len(coordinates) != 4 * len(faces):
        result = shapely.get_coordinates(shapely.centroid(faces))
        triangles = shapely.get_num_coordinates(faces) == 4
        vertices = shapely.get_coordinates(np.asarray(faces, dtype=object)[triangles]).reshape(-1, 4, 2)[:, :3]
        origin = vertices[:, 0]
        result[triangles] = origin + ((vertices[:, 1]-origin) + (vertices[:, 2]-origin))/3
        return result
    vertices = coordinates.reshape(-1, 4, 2)[:, :3]
    origin = vertices[:, 0]
    return origin + ((vertices[:, 1] - origin) + (vertices[:, 2] - origin)) / 3


def _triangle_sources(candidate, coordinates, precision=None):
    """Resolve original mosaic sources in one spatial query, including roundoff slivers."""
    names = list(candidate)
    geometries = [candidate[name] for name in names]
    points = shapely.points(coordinates)
    tree = STRtree(geometries)
    pairs = tree.query(points, predicate="intersects")
    owners = np.full(len(points), len(names), dtype=int)
    np.minimum.at(owners, pairs[0], pairs[1])
    missing = np.flatnonzero(owners == len(names))
    if len(missing):
        # Overlay preserves coordinate-roundoff slivers. Their centroids may sit
        # a few ulps outside source polygons; never bridge a genuine coverage gap.
        pairs, distances = tree.query_nearest(points[missing], return_distance=True)
        np.minimum.at(owners, missing[pairs[0]], pairs[1])
        nearest = np.full(len(missing), np.inf)
        np.minimum.at(nearest, pairs[0], distances)
        precision = (max(_geometry_roundoff(geometry) for geometry in geometries)
                     if precision is None else precision)
        if np.any(nearest > 8 * precision):
            raise ValueError("Cannot identify a source image at a triangle centroid.")
    return names, owners


def _triangle_unaries(faces, visible, candidates, components, allowed, context,
                      distances, has_seed, clearance):
    from ._markov_cost import CostExpression
    expression = CostExpression(context["expression"], "triangle")
    unary = np.zeros(allowed.shape)
    if not (expression.fields or expression.stats or expression.summaries):
        expression.evaluate(1)  # Validate even a constant expression.
        return unary  # Any constant contributes equally to every feasible assignment.
    coordinates = _triangle_centroids(faces)
    outside = ~shapely.covers(faces, shapely.points(coordinates))
    if outside.any():
        coordinates[outside] = shapely.get_coordinates(shapely.point_on_surface(np.asarray(faces, dtype=object)[outside]))
    areas = shapely.area(faces)
    for label, candidate in enumerate(candidates):
        eligible = np.flatnonzero(visible[:, label] & allowed[components, label])
        if not len(eligible):
            continue
        names, owners = (_triangle_sources(candidate, coordinates[eligible])
                         if len(candidate) > 1 else (list(candidate), np.zeros(len(eligible), dtype=int)))
        for owner, name in enumerate(names):
            indices = eligible[owners == owner]
            if not len(indices):
                continue
            stats = {
                "triangle_area": areas[indices],
                "polygon_area": context["areas"][name],
                "center_distance": np.linalg.norm(coordinates[indices] - context["centers"][name], axis=1),
                "seed_distance": distances[components[indices], label],
                "has_seed": has_seed[components[indices], label],
                "boundary_clearance": clearance[components[indices], label],
                "coverage_count": visible[indices].sum(axis=1),
            }
            values = expression.evaluate(len(indices), attributes=context["attributes"][name],
                                         stats=stats, summaries=context["summaries"])
            np.add.at(unary[:, label], components[indices], values)
    unary -= np.where(allowed, unary, np.inf).min(axis=1, keepdims=True)
    unary[~allowed] = 0
    return unary


def _solve_node(candidates, paths, terms, foreground, triangle_context, edge_expression,
                crs, max_iterations, debug_logs, mesh_max_edge_length_by_seam_distance=None,
                seam_exploration_fraction=.1, sampling_batch_memory_mb=256, *,
                initial_ownership=None, sampling_candidates=None, diagnostics=None,
                grid_level=None, grid_sampler=None, initialize_only=False):
    """Solve a coarse node or a pinned refinement patch."""
    from ._delaunay_mesh import DelaunayMesh, DEFAULT_CURVE
    from ._markov_cost import CostExpression
    from ._markov_exploration import initialize, explore
    if len(candidates) == 1:
        return candidates[0]
    started = perf_counter()
    def progress(message):
        if debug_logs:
            _print_line(f"Triangle MRF: {message} | elapsed={perf_counter()-started:.1f}s")
    coverages = [unary_union(list(candidate.values())) for candidate in candidates]
    precision = _geometry_roundoff(unary_union(coverages))
    mesh = DelaunayMesh(coverages, precision, _MAX_MESH_FACES)
    expression = CostExpression(edge_expression, "edge")
    curve = DEFAULT_CURVE if mesh_max_edge_length_by_seam_distance is None else mesh_max_edge_length_by_seam_distance
    edge_length = max(curve.values())
    progress(f"building mesh for {len(candidates)} candidates at edge length {edge_length:g}")
    faces, visible = mesh.build(edge_length, progress=progress)
    if initial_ownership is not None:
        from ._markov_refinement import split_by_ownership
        faces, visible, incumbent_labels = split_by_ownership(
            faces, visible, initial_ownership, coverages, precision)
    if diagnostics is not None:
        diagnostics["faces"] = len(faces)
    progress("finding shared edges")
    edges, segments = _adjacency(faces)
    blocked = np.array([not foreground.is_empty and segment.intersection(foreground).length > 0
                        for segment in segments], dtype=bool)
    links = edges[blocked]
    graph = coo_matrix((np.ones(len(links)), (links[:,0],links[:,1])),
                       shape=(len(faces),len(faces))).tocsr()
    count, components = connected_components(graph,directed=False)
    allowed = np.ones((count,len(candidates)),dtype=bool)
    np.logical_and.at(allowed,components,visible)
    if not allowed.any(axis=1).all():
        if initial_ownership is not None:
            raise ValueError("Cannot preserve incumbent ownership under refinement constraints")
        raise ValueError("Foreground constraints are infeasible: no single image covers a protected region")
    keep = components[edges[:,0]] != components[edges[:,1]]
    edges = components[edges[keep]]
    segments = [segment for segment,retain in zip(segments,keep) if retain]
    triangle = CostExpression(triangle_context["expression"], "triangle")
    constant = not (triangle.fields or triangle.stats or triangle.summaries)
    if initial_ownership is not None:
        initial = np.empty(count, dtype=int)
        initial[components] = incumbent_labels
        if (not np.array_equal(initial[components], incumbent_labels)
                or not allowed[np.arange(count), initial].all()):
            raise ValueError("Cannot preserve incumbent ownership under refinement constraints")
    if initial_ownership is not None and constant and not initialize_only:
        triangle.evaluate(1)
        unary = np.zeros(allowed.shape)
    if initialize_only or initial_ownership is None or not constant:
        grouped_faces = faces if count == len(faces) else [
            unary_union([faces[i] for i in np.flatnonzero(components == group)])
            for group in range(count)]
        grown, distances, has_seed, clearance = initialize(grouped_faces, allowed, coverages, edges, segments)
        if initial_ownership is None:
            initial = grown
        if not initialize_only:
            unary = _triangle_unaries(faces, visible, candidates, components, allowed, triangle_context,
                                      distances, has_seed, clearance)
        del distances, has_seed, clearance, grouped_faces
    del graph
    can_cut = (np.any(allowed[edges[:,0]] != allowed[edges[:,1]],axis=1)
               | (allowed[edges[:,0]].sum(axis=1)>1))
    edges = edges[can_cut]
    segments = [segment for segment,retain in zip(segments,can_cut) if retain]
    eligibility = allowed[edges[:,0]] | allowed[edges[:,1]]
    progress(f"{len(edges)} candidate edges")
    sources = candidates if sampling_candidates is None else sampling_candidates
    measured_count = 0
    if initialize_only:
        labels = initial
    else:
        from ._markov_grid import GridSampler
        from ._markov_refinement import GridLevel

        if grid_level is None:
            grid_level = GridLevel(edge_length, None, edge_length / 10, 0, "bilinear", 2, edge_length / 5)
        sampler = grid_sampler or GridSampler(
            crs, memory_mb=sampling_batch_memory_mb, base_spacing=grid_level.sample_spacing,
        )
        progress(f"sampling raster costs on a {grid_level.sample_spacing:g}-unit grid")

        def evaluate(indexes):
            return sampler.expression_costs(
                sources, paths, [segments[i] for i in indexes], terms, eligibility[indexes],
                expression, level=grid_level,
            )

        progress("optimizing labels with measured costs")
        try:
            labels, measured = explore(
                allowed, edges, segments, initial, unary, seam_exploration_fraction,
                evaluate, expression.metric, max_iterations, progress,
                length_power=expression.length_power,
            )
        finally:
            if grid_sampler is None:
                sampler.close()
        cut = labels[edges[:, 0]] != labels[edges[:, 1]]
        if not measured[cut].all():
            raise RuntimeError("The selected seam has unmeasured edges")
        measured_count = int(measured.sum())
    if diagnostics is not None:
        diagnostics["changed"] = not np.array_equal(labels, initial)
        diagnostics["measured_edges"] = measured_count
    labels = labels[components]
    progress(f"{measured_count} measured edges; selected seams validated")
    incumbent = [shapely.set_precision(unary_union([face for face,owner in zip(faces,labels) if owner==label]),precision)
                 for label in range(len(candidates))]
    progress("merging labeled triangles into image polygons")
    pieces = {}
    for candidate,selected in zip(candidates,incumbent):
        for name,geometry in candidate.items():
            part = selected.intersection(geometry)
            if part.area > 0:
                pieces.setdefault(name,[]).extend(_polygon_parts(part))
    result = {name:shapely.set_precision(unary_union(parts),0) for name,parts in pieces.items()}
    progress(f"completed {len(result)} image polygons")
    return result
