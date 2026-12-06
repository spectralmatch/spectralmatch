"""Uniform Delaunay meshing with exact valid-coverage clipping."""

from collections.abc import Mapping
import math
import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely.ops import unary_union
from shapely.strtree import STRtree
from .footprints import _polygon_parts

DEFAULT_CURVE = {0: 200}


def validate_curve(value):
    name = "mesh_max_edge_length_by_seam_distance"
    if isinstance(value, Mapping):
        entries = value.items()
    elif isinstance(value, (list, tuple)) and all(
            isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in value):
        entries = value
    else:
        raise ValueError(f"{name} requires a mapping or a list of distance-to-length pairs")
    if not value:
        raise ValueError(f"{name} requires at least one distance-to-length pair")
    points = []
    for distance, length in entries:
        if isinstance(distance, (bool, np.bool_)) or isinstance(length, (bool, np.bool_)):
            raise ValueError(f"{name} requires numeric distances and lengths")
        try:
            distance, length = float(distance), float(length)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} requires numeric distances and lengths") from error
        if not math.isfinite(distance) or not math.isfinite(length) or distance < 0 or length <= 0:
            raise ValueError(f"{name} requires finite nonnegative distances and positive lengths")
        points.append((distance, length))
    points.sort()
    if points[0][0] != 0 or len({d for d, _ in points}) != len(points):
        raise ValueError(f"{name} must start at zero and contain distinct distances")
    if any(a[1] > b[1] for a, b in zip(points, points[1:])):
        raise ValueError(f"{name} lengths must not decrease with distance from the seam")
    return dict(points)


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


class DelaunayMesh:
    """Build a reproducible Delaunay mesh clipped to valid source coverage."""

    def __init__(self, coverages, precision, limit):
        self.precision, self.limit = precision, limit
        self.coverages = shapely.set_precision(coverages, precision)
        shapely.prepare(self.coverages)
        self.regions = _coverage_regions(self.coverages)
        self.source_tree = STRtree(self.coverages)
        self.region_tree = STRtree([r[0] for r in self.regions])
        self.forced = [(part, owners) for g, owners in self.regions if len(owners) == 1
                       for part in _polygon_parts(g)]
        shared = unary_union([g for g, owners in self.regions if len(owners) > 1])
        self.shared = np.asarray(_polygon_parts(shared), dtype=object)
        shapely.prepare(self.shared)
        self.shared_tree = STRtree(self.shared)
        self.vertices = np.empty((0, 2))
        self.origin = np.asarray(shared.bounds[:2]) if len(self.shared) else np.zeros(2)
        if len(self.shared):
            self._add_vertices(shapely.get_coordinates(shared.boundary))

    def _add_vertices(self, points):
        before = len(self.vertices)
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = np.round((points-self.origin)/self.precision)*self.precision+self.origin
        self.vertices = np.unique(np.concatenate((self.vertices, points)), axis=0)
        if len(self.vertices) > self.limit:
            raise ValueError("Delaunay mesh exceeds vertex budget; use larger curve sizes")
        return len(self.vertices) - before

    def _intersecting_shared(self, geometries):
        """Use prepared region polygons for predicates against many small shapes."""
        local, regions = self.shared_tree.query(geometries)
        keep = shapely.intersects(self.shared[regions], geometries[local])
        return local[keep], regions[keep]

    def _seed_points(self, edge_length):
        """Place irregular points only in intersecting cells at the requested scale."""
        xmin, ymin = self.origin
        bounds = shapely.total_bounds(self.shared)
        width = edge_length * 2**int(np.ceil(np.log2(max(bounds[2]-xmin, bounds[3]-ymin, edge_length)/edge_length)))
        cells = np.array([[xmin, ymin, width]])
        rng = np.random.default_rng(62137)  # Stable geometry; never tie-break by source IDs.
        points = []
        old = cKDTree(self.vertices) if len(self.vertices) else None
        while len(cells):
            if len(cells) > self.limit:
                raise ValueError("Delaunay mesh exceeds cell budget; use larger curve sizes")
            squares = shapely.box(cells[:,0],cells[:,1],cells[:,0]+cells[:,2],cells[:,1]+cells[:,2])
            hits, _ = self._intersecting_shared(squares)
            keep = np.unique(hits)
            cells, squares = cells[keep], squares[keep]
            # Start near the requested spacing; the edge check below refines
            # exceptional long connections instead of oversampling every cell.
            terminal = cells[:,2] <= edge_length*.8
            final_cells = cells[terminal]
            if len(final_cells):
                seeds = final_cells[:, :2] + final_cells[:, 2, None] * rng.uniform(
                    .12, .88, (len(final_cells), 2)
                )
                hits, _ = self._intersecting_shared(shapely.points(seeds))
                inside = np.zeros(len(seeds), dtype=bool)
                inside[hits] = True
                outside = np.flatnonzero(~inside)
                for index, square in zip(outside, squares[terminal][outside]):
                    # Narrow components still need seeds; ignore zero-area touching cells.
                    fragments = [self.shared[i].intersection(square) for i in self.shared_tree.query(square)]
                    fragment = unary_union(fragments)
                    if fragment.area > self.precision**2:
                        seeds[index] = np.asarray(fragment.representative_point().coords)[0]
                        inside[index] = True
                seeds = seeds[inside]
                if old is not None and len(seeds):
                    seeds = seeds[old.query(seeds)[0] > edge_length*.18]
                if len(seeds):
                    points.append(seeds)
            remaining = cells[~terminal]
            half = remaining[:,2]/2
            cells = np.concatenate([np.column_stack((remaining[:,0]+dx*half,remaining[:,1]+dy*half,half))
                                    for dx,dy in ((0,0),(1,0),(0,1),(1,1))])
        if points:
            self._add_vertices(np.concatenate(points))

    def _faces(self):
        faces, visible = [], []

        def append_batch(polygons, allowed):
            if len(faces) + len(polygons) > self.limit:
                raise ValueError("Delaunay mesh exceeds face budget; use larger curve sizes")
            if len(polygons):
                faces.extend(polygons)
                visible.append(allowed)

        def append(face, owners):
            if face.area > 0:
                mask = np.zeros((1, len(self.coverages)), dtype=bool)
                mask[0, list(owners)] = True
                append_batch([face], mask)

        def append_complex(geometry):
            for polygon in _polygon_parts(geometry):
                if polygon.area <= 0:
                    continue
                triangles = ([polygon] if not polygon.interiors and len(polygon.exterior.coords)==4
                             else shapely.constrained_delaunay_triangles(polygon).geoms)
                for face in triangles:
                    owners = self.source_tree.query(face)
                    owners = owners[shapely.covers(self.coverages[owners], face)]
                    if len(owners):
                        append(face, owners)
                    else:
                        for index in self.region_tree.query(face, predicate='intersects'):
                            region, owners = self.regions[index]
                            for part in _polygon_parts(face.intersection(region)):
                                if part.area > 0:
                                    for triangle in shapely.constrained_delaunay_triangles(part).geoms:
                                        append(shapely.set_precision(triangle, self.precision), owners)

        for geometry, owners in self.forced:
            append(geometry, owners)
        if len(self.shared):
            # Remove large map origins before Qhull to preserve small boundary details.
            triangulation = Delaunay(self.vertices-self.origin)
            for offset in range(0, len(triangulation.simplices), 2048):
                triangles = shapely.set_precision(shapely.polygons(
                    self.vertices[triangulation.simplices[offset:offset+2048]]), self.precision)
                ti, ri = self._intersecting_shared(triangles)
                clipped = triangles[ti]
                crossing = ~shapely.covers(self.shared[ri], clipped)
                clipped[crossing] = shapely.intersection(clipped[crossing], self.shared[ri[crossing]])
                clipped = clipped[shapely.area(clipped) > 0]
                simple = np.flatnonzero(
                    (shapely.get_type_id(clipped) == shapely.GeometryType.POLYGON)
                    & (shapely.get_num_coordinates(clipped) == 4)
                )
                face_ids, owners = self.source_tree.query(clipped[simple])
                covered = shapely.covers(self.coverages[owners], clipped[simple[face_ids]])
                face_ids, owners = face_ids[covered], owners[covered]
                allowed = np.zeros((len(clipped), len(self.coverages)), dtype=bool)
                allowed[simple[face_ids], owners] = True
                # Retain input order across the ordinary triangles and clipped boundary pieces.
                start = 0
                for index in np.flatnonzero(~allowed.any(axis=1)):
                    append_batch(clipped[start:index], allowed[start:index])
                    append_complex(clipped[index])
                    start = index + 1
                append_batch(clipped[start:], allowed[start:])
        return faces, np.concatenate(visible) if visible else np.array([], dtype=bool)

    def _long_edges(self, faces, edge_length):
        """Check the meshed overlap, excluding whole single-source regions."""
        shared = faces[len(self.forced):]
        if not shared:
            return np.empty((0, 3), dtype=bool), np.empty((0, 3, 2))
        coordinates = shapely.get_coordinates(shapely.get_exterior_ring(shared))
        coordinates = coordinates.reshape(-1, 4, 2)[:, :3]
        following = np.roll(coordinates, -1, axis=1)
        lengths = np.linalg.norm(following-coordinates, axis=2)
        too_long = lengths > edge_length*(1+1e-8)+self.precision*8
        return too_long, (coordinates+following)/2

    def build(self, edge_length, progress=None):
        if edge_length <= self.precision*4:
            raise ValueError("Requested Delaunay size is below coordinate precision")
        if len(self.shared):
            self._seed_points(edge_length)
        # Enforce the initial mesh size before assigning any image labels.
        for _ in range(32):
            faces, visible = self._faces()
            too_long, midpoints = self._long_edges(faces, edge_length)
            if not too_long.any():
                break
            if not self._add_vertices(midpoints[too_long]):
                shared = np.asarray(faces[len(self.forced):], dtype=object)
                slivers = shared[too_long.any(axis=1)]
                # A clipped triangle can straddle a retained vertex within one
                # precision interval. Keep its coverage without remeshing the
                # patch when all remaining excess edges belong to such slivers.
                if np.all(shapely.area(slivers) <= self.precision * shapely.length(slivers)):
                    break
                raise ValueError("Delaunay size refinement stalled at coordinate precision")
        else:
            raise ValueError("Delaunay size refinement did not converge; inspect the input geometry")
        if progress:
            progress(f"built {len(faces)} Delaunay faces ({len(self.vertices)} retained vertices)")
        return faces, visible
