"""Sample a nested map-space lattice once and integrate its costs along mesh edges."""

from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from multiprocessing import get_context

import numpy as np
from osgeo import gdal
from pyproj import CRS, Transformer
import shapely


FEATURES = {
    "brightness_difference", "local_texture", "edge_mismatch",
    "laplacian_difference", "laplacian_magnitude",
}
_STENCIL = np.array([
    [0, 0], [-1, 0], [0, 1], [1, 0], [0, -1],
    [-1, 1], [1, 1], [1, -1], [-1, -1],
], dtype=float)
_RING = [5, 2, 6, 3, 7, 4, 8, 1]
_SOBEL = np.stack([np.roll([-1, 0, 1, 2, 1, 0, -1, -2], shift) for shift in range(4)])
_GAUSS_NODES = np.array([-np.sqrt(0.6), 0, np.sqrt(0.6)]) / 2
_GAUSS_WEIGHTS = np.array([5, 8, 5]) / 18
_GAUSS_OFFSETS = np.stack(np.meshgrid(_GAUSS_NODES, _GAUSS_NODES), axis=-1).reshape(-1, 2)
_GAUSS_WEIGHTS = np.outer(_GAUSS_WEIGHTS, _GAUSS_WEIGHTS).ravel()


class _ArrayCache:
    """A byte-bounded LRU for raster blocks, integrals and computed grid samples."""

    def __init__(self, limit):
        self.limit = limit
        self.size = 0
        self.values = OrderedDict()

    def get(self, key):
        value = self.values.get(key)
        if value is not None:
            self.values.move_to_end(key)
            return value[0]
        return None

    def put(self, key, value, size):
        old = self.values.pop(key, None)
        if old is not None:
            self.size -= old[1]
        while self.values and self.size + size > self.limit:
            _, (_, released) = self.values.popitem(last=False)
            self.size -= released
        if size <= self.limit:
            self.values[key] = (value, size)
            self.size += size

    def clear(self):
        self.values.clear()
        self.size = 0


def _groups(keys):
    """Return all indices belonging to each block, in disk order."""
    order = np.argsort(keys, kind="stable")
    changes = np.flatnonzero(np.diff(keys[order])) + 1
    for selected in np.split(order, changes):
        if len(selected):
            yield int(keys[selected[0]]), selected


def _fractional_integral(array, x, y):
    """Evaluate the integral of piecewise-constant pixels at fractional corners."""
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    ii, jj = np.minimum(i + 1, array.shape[1] - 1), np.minimum(j + 1, array.shape[0] - 1)
    dx, dy = (x - i)[:, None], (y - j)[:, None]
    low = array[j, i] + dx * (array[j, ii] - array[j, i])
    high = array[jj, i] + dx * (array[jj, ii] - array[jj, i])
    return low + dy * (high - low)


class _Raster:
    """Read source blocks with a private GDAL handle and a shared bounded cache."""

    def __init__(self, path, crs, cache):
        self.path, self.crs, self.cache = path, crs, cache
        self.source = gdal.Open(path)
        if self.source is None:
            raise ValueError(f"Cannot open seam cost raster: {path}")
        dataset = self.source
        self.width, self.height = dataset.RasterXSize, dataset.RasterYSize
        self.transform = dataset.GetGeoTransform()
        self.inverse = gdal.InvGeoTransform(self.transform)
        source_crs = CRS.from_wkt(dataset.GetProjection())
        self.to_source = (
            None if crs.equals(source_crs, ignore_axis_order=True)
            else Transformer.from_crs(crs, source_crs, always_xy=True)
        )
        self.rectangular = self.to_source is None and self.transform[2] == self.transform[4] == 0
        self.block_width, self.block_height = dataset.GetRasterBand(1).GetBlockSize()
        # Very large strips or blocks can exceed a worker's working target.
        self.block_width = min(self.block_width, 1024)
        self.block_height = min(self.block_height, 512)
        self.tiles_across = ceil(self.width / self.block_width)

    def _pixel_coordinates(self, points):
        x, y = points.T
        if self.to_source is not None:
            x, y = self.to_source.transform(x, y)
        x, y = x - self.transform[0], y - self.transform[3]
        return (x * self.inverse[1] + y * self.inverse[2],
                x * self.inverse[4] + y * self.inverse[5])

    def _block(self, key, bands):
        cache_key = (self.path, bands, key, False)
        hit = self.cache.get(cache_key)
        if hit is not None:
            return hit
        y, x = divmod(key, self.tiles_across)
        x *= self.block_width
        y *= self.block_height
        width, height = min(self.block_width, self.width-x), min(self.block_height, self.height-y)
        values = self.source.ReadAsArray(x, y, width, height, band_list=list(bands),
                                         buf_type=gdal.GDT_Float32)
        values = np.moveaxis(values, 0, -1) if values.ndim == 3 else values[..., None]
        shared_mask = None
        for i, number in enumerate(bands):
            band = self.source.GetRasterBand(number)
            flags = band.GetMaskFlags()
            if flags & gdal.GMF_ALL_VALID:
                continue
            if flags == gdal.GMF_NODATA:
                values[..., i][values[..., i] == band.GetNoDataValue()] = np.nan
                continue
            if flags & gdal.GMF_PER_DATASET:
                if shared_mask is None:
                    shared_mask = band.GetMaskBand().ReadAsArray(x, y, width, height) == 0
                mask = shared_mask
            else:
                mask = band.GetMaskBand().ReadAsArray(x, y, width, height) == 0
            values[..., i][mask] = np.nan
        result = (x, y, values)
        self.cache.put(cache_key, result, values.nbytes)
        return result

    def _pixels(self, cols, rows, bands):
        result = np.full((len(cols), len(bands)), np.nan, dtype=np.float32)
        inside = np.flatnonzero(
            (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height))
        keys = rows[inside]//self.block_height*self.tiles_across + cols[inside]//self.block_width
        for key, local in _groups(keys):
            selected = inside[local]
            x, y, values = self._block(key, bands)
            result[selected] = values[rows[selected]-y, cols[selected]-x]
        return result

    def _interpolate(self, points, bands, method):
        x, y = self._pixel_coordinates(points)
        finite = np.isfinite(x) & np.isfinite(y)
        # Intersection coordinates can lie on the outermost pixel face.
        x[np.abs(x) < 1e-7] = 0
        y[np.abs(y) < 1e-7] = 0
        x[np.abs(x-self.width) < 1e-7] = self.width-1e-7
        y[np.abs(y-self.height) < 1e-7] = self.height-1e-7
        inside = finite & (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        result = np.full((len(points), len(bands)), np.nan, dtype=np.float32)
        x, y = x[inside], y[inside]
        if method == "nearest":
            result[inside] = self._pixels(np.floor(x).astype(int), np.floor(y).astype(int), bands)
            return result
        x, y = x - 0.5, y - 0.5
        c, r = np.floor(x).astype(int), np.floor(y).astype(int)
        dx, dy = x-c, y-r
        offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        cols = (c[:, None] + offsets[:, 0]).ravel()
        rows = (r[:, None] + offsets[:, 1]).ravel()
        pixels = self._pixels(cols, rows, bands).reshape(-1, 4, len(bands))
        weights = np.stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy], axis=1)
        observed = np.isfinite(pixels)
        den = np.sum(weights[..., None] * observed, axis=1)
        result[inside] = np.divide(
            np.sum(weights[..., None]*np.where(observed, pixels, 0), axis=1),
            den, where=den > 0, out=np.full(den.shape, np.nan))
        return result

    def _integral(self, key, bands):
        cache_key = (self.path, bands, key, True)
        hit = self.cache.get(cache_key)
        if hit is not None:
            return hit
        x, y, data = self._block(key, bands)
        valid = np.isfinite(data)
        both = np.concatenate([np.where(valid, data, 0), valid], axis=2)
        integral = np.pad(both.cumsum(axis=0, dtype=np.float64).cumsum(axis=1),
                          ((1, 0), (1, 0), (0, 0)))
        result = (x, y, integral)
        self.cache.put(cache_key, result, integral.nbytes)
        return result

    def _area_average(self, points, bands, size):
        if not self.rectangular:
            result = np.full((len(points), len(bands)), np.nan, dtype=np.float32)
            for index, (x, y) in enumerate(points):
                radius = size / 2
                chip = gdal.Warp(
                    "", self.source, format="MEM", dstSRS=self.crs.to_wkt(),
                    outputBounds=(x-radius, y-radius, x+radius, y+radius), width=1, height=1,
                    srcBands=list(bands), resampleAlg="average", outputType=gdal.GDT_Float32,
                    dstNodata=float("nan"), warpMemoryLimit=32,
                )
                if chip is not None:
                    result[index] = chip.ReadAsArray().ravel()
            return result
        x, y = self._pixel_coordinates(points)
        hx, hy = abs(self.inverse[1]) * size / 2, abs(self.inverse[5]) * size / 2
        left, right = np.clip(x-hx, 0, self.width), np.clip(x+hx, 0, self.width)
        top, bottom = np.clip(y-hy, 0, self.height), np.clip(y+hy, 0, self.height)
        bx, by = self.block_width, self.block_height
        total = np.zeros((len(points), 2*len(bands)), dtype=np.float64)
        present = np.flatnonzero((right > left) & (bottom > top))
        if not len(present):
            return np.full((len(points), len(bands)), np.nan, dtype=np.float32)
        x0, x1 = (left[present]//bx).astype(int), (np.nextafter(right[present], -np.inf)//bx).astype(int)
        y0, y1 = (top[present]//by).astype(int), (np.nextafter(bottom[present], -np.inf)//by).astype(int)
        for dy in range(int((y1-y0).max())+1):
            for dx in range(int((x1-x0).max())+1):
                works = (x0+dx <= x1) & (y0+dy <= y1)
                selected = present[works]
                keys = (y0[works]+dy)*self.tiles_across + x0[works]+dx
                for key, local in _groups(keys):
                    keep = selected[local]
                    ox, oy, integral = self._integral(key, bands)
                    xl = np.maximum(left[keep]-ox, 0)
                    yt = np.maximum(top[keep]-oy, 0)
                    xr = np.minimum(right[keep]-ox, integral.shape[1]-1)
                    yb = np.minimum(bottom[keep]-oy, integral.shape[0]-1)
                    total[keep] += (
                        _fractional_integral(integral, xr, yb)
                        - _fractional_integral(integral, xl, yb)
                        - _fractional_integral(integral, xr, yt)
                        + _fractional_integral(integral, xl, yt)
                    )
        sums, counts = np.split(total, 2, axis=1)
        return np.divide(sums, counts, where=counts > 1e-10,
                         out=np.full(sums.shape, np.nan)).astype(np.float32)

    def sample(self, points, bands, method, size):
        if method == "average":
            return self._area_average(points, bands, size)
        if size == 0:
            return self._interpolate(points, bands, method)
        probes = (points[:, None] + size*_GAUSS_OFFSETS).reshape(-1, 2)
        values = self._interpolate(probes, bands, method).reshape(-1, 9, len(bands))
        valid = np.isfinite(values)
        weights = _GAUSS_WEIGHTS[None, :, None]
        den = (valid*weights).sum(axis=1)
        num = (np.where(valid, values, 0)*weights).sum(axis=1)
        return np.divide(num, den, where=den > 0, out=np.full(den.shape, np.nan)).astype(np.float32)


class _Readers:
    def __init__(self, crs, capacity):
        self.crs = CRS.from_user_input(crs)
        self.cache = _ArrayCache(capacity)
        self.rasters = OrderedDict()

    def sample(self, path, points, bands, gsd, full, method, size):
        raster = self.rasters.get(path)
        if raster is None:
            if len(self.rasters) >= 16:
                self.rasters.popitem(last=False)
            raster = self.rasters[path] = _Raster(path, self.crs, self.cache)
        self.rasters.move_to_end(path)
        offsets = _STENCIL if full else _STENCIL[:1]
        centers = (points[:, None, :] + offsets*gsd).reshape(-1, 2)
        return raster.sample(centers, bands, method, size).reshape(len(points), len(offsets), len(bands))


_worker_readers = None


def _initialize_reader(crs, capacity):
    global _worker_readers
    _worker_readers = _Readers(crs, capacity)
    gdal.SetConfigOption("GDAL_NUM_THREADS", "1")


def _read_source(*args):
    return _worker_readers.sample(*args)


def _reduce(values, reducer, axis):
    if reducer is None:
        return np.take(values, 0, axis=axis)
    return {"average": np.mean, "smallest": np.min, "largest": np.max}[reducer](values, axis=axis)


class GridSampler:
    """A bounded, source-parallel cache on one lattice shared by every mesh level."""

    def __init__(self, crs, memory_mb=256, sampling_workers=1, base_spacing=None):
        self.crs = CRS.from_user_input(crs).to_wkt()
        self.base_spacing = base_spacing
        self.capacity = int(memory_mb * 1024**2)
        self.sampling_workers = sampling_workers
        self.cache = _ArrayCache(self.capacity // 2)
        self.reader = _Readers(self.crs, self.capacity // 2)
        self.executors = {}
        self.worker_sources = {}
        self.hits = self.misses = 0

    def close(self):
        for executor in self.executors.values():
            executor.shutdown()
        self.executors.clear()
        self.worker_sources.clear()
        self.cache.clear()
        self.reader.cache.clear()
        self.reader.rasters.clear()

    def _executor(self, path):
        index = self.worker_sources.setdefault(path, len(self.worker_sources) % self.sampling_workers)
        if index not in self.executors:
            self.executors[index] = ProcessPoolExecutor(
                max_workers=1, mp_context=get_context("spawn"), initializer=_initialize_reader,
                initargs=(self.crs, max(1, self.capacity // (2*self.sampling_workers))),
            )
        return self.executors[index]

    def _submit(self, path, points, bands, gsd, full, level):
        args = (path, points, bands, gsd, full, level.sampling_method, level.sample_size)
        if self.sampling_workers == 1:
            return self.reader.sample(*args)
        return self._executor(path).submit(_read_source, *args)

    def _source_work(self, path, stations, bands, gsd, full, level):
        """Fetch the requested cached coordinates and schedule only missing measurements."""
        n = len(stations)
        size = 64
        result = np.empty((n, 9 if full else 1, len(bands)), dtype=np.float32)
        tiles, groups = np.unique(stations//size, axis=0, return_inverse=True)
        pending = []
        for index, selected in _groups(groups):
            tile = tiles[index]
            offset = stations[selected] - tile*size
            ids = (offset[:, 1]*size + offset[:, 0]).astype(np.uint16)
            key = (path, bands, gsd if full else None, full, level.sampling_method,
                   level.sample_size, *tile)
            cached = self.cache.get(key)
            absent = np.ones(len(selected), dtype=bool)
            if cached is not None:
                old_ids, old_values = cached
                found = np.minimum(np.searchsorted(old_ids, ids), len(old_ids)-1)
                absent = old_ids[found] != ids
                result[selected[~absent]] = old_values[found[~absent]]
            if absent.any():
                pending.append((key, ids[absent], selected[absent], cached))
        if not pending:
            self.hits += n
            return result, None
        unknown = np.concatenate([item[2] for item in pending])
        self.hits += n-len(unknown)
        self.misses += len(unknown)
        work = self._submit(path, stations[unknown]*self.base_spacing, bands, gsd, full, level)
        return result, (work, unknown, pending)

    def _finish(self, result, task):
        if task is not None:
            work, unknown, pending = task
            values = work if isinstance(work, np.ndarray) else work.result()
            result[unknown] = values
            for key, ids, rows, previous in pending:
                new_values = result[rows]
                if previous is not None:
                    ids = np.concatenate((previous[0], ids))
                    new_values = np.concatenate((previous[1], new_values))
                order = np.argsort(ids)
                self.cache.put(key, (ids[order], new_values[order]), ids.nbytes+new_values.nbytes)
        return result

    def _values(self, candidates, paths, nodes, gsd, bands, full, level, needed, *, direct=False):
        """Read eligible source pixels once, then assemble values for the child mosaics."""
        coords = nodes if direct else nodes*self.base_spacing
        requests = defaultdict(list)
        responses = np.full((len(candidates), len(nodes), 9 if full else 1, len(bands)),
                            np.nan, dtype=np.float32)
        for label, candidate in enumerate(candidates):
            remaining = needed[label].copy()
            for image, coverage in candidate.items():
                tested = np.flatnonzero(remaining)
                if not len(tested):
                    break
                inside = shapely.intersects_xy(coverage, *coords[tested].T)
                if direct and (~inside).any():
                    # The fitted mesh and source polygons can differ by a few
                    # floating-point units along a valid footprint boundary.
                    outside = np.flatnonzero(~inside)
                    tolerance = 32*np.spacing(max(1.0, *map(abs, coverage.bounds)))
                    inside[outside] = shapely.dwithin(
                        shapely.points(coords[tested[outside]]), coverage, tolerance,
                    )
                selected = tested[inside]
                if len(selected):
                    requests[paths[image]].append((label, selected, coverage))
                    remaining[selected] = False

        work = {}
        for path, consumers in requests.items():
            union = np.unique(np.concatenate([selected for _, selected, _ in consumers]))
            job = (
                self._submit(path, coords[union], bands, gsd, full, level)
                if direct else self._source_work(path, nodes[union], bands, gsd, full, level)
            )
            work[path] = union, job
        for path, consumers in requests.items():
            union, job = work[path]
            if direct:
                data = job if isinstance(job, np.ndarray) else job.result()
            else:
                data = self._finish(*job)
            for label, selected, coverage in consumers:
                measured = data[np.searchsorted(union, selected)]
                if direct and not np.isfinite(measured[:, 0]).all(axis=1).any():
                    # A touching boundary can have no shared raster support.
                    # An entirely missing area well inside supplied coverage
                    # signals a stale footprint or unavailable raster data.
                    interior = shapely.contains_xy(coverage, *coords[selected].T)
                    if interior.any() and np.any(~shapely.dwithin(
                        shapely.points(coords[selected[interior]]), coverage.boundary, gsd/2,
                    )):
                        raise ValueError(f"Seam sample is nodata inside the valid footprint: {path}")
                responses[label, selected] = measured
        return responses

    @staticmethod
    def _neighbors(stations, level, stride):
        """Evaluate IDW weights for all lattice points within the search radius."""
        spacing = level.sample_spacing
        ratio = level.idw_radius / spacing if level.idw_radius is not None else 2.0
        k = ceil(ratio)
        start = np.floor(stations / spacing).astype(np.int64)
        offset = np.arange(-k, k+1)
        dx, dy = np.meshgrid(offset, offset)
        offsets = np.column_stack((dx.ravel(), dy.ravel()))
        distances = np.hypot(*(stations[:, None]/spacing-start[:, None]-offsets).transpose(2, 0, 1))
        within = distances <= ratio + 1e-12
        station, neighbor = np.nonzero(within)
        nodes, inverse = np.unique((start[station]+offsets[neighbor])*stride, axis=0, return_inverse=True)
        distance = distances[station, neighbor]
        exact = distance < 1e-10
        minimum = np.full(len(stations), np.inf)
        np.minimum.at(minimum, station[~exact], distance[~exact])
        weights = np.divide(minimum[station], distance, out=np.ones_like(distance), where=~exact)
        return nodes, inverse, station, weights**level.idw_power, exact

    @staticmethod
    def _pair_values(variable, values, lo, hi, band_reducer):
        if variable not in FEATURES:
            return _reduce(values[:, 0], band_reducer, axis=1)
        a, b = values[lo], values[hi]
        center_a, center_b = a[:, 0], b[:, 0]
        valid = np.isfinite(center_a).all(axis=1) & np.isfinite(center_b).all(axis=1)
        if variable == "brightness_difference":
            result = np.abs(_reduce(center_a, band_reducer, axis=1)
                            - _reduce(center_b, band_reducer, axis=1))
        else:
            da = np.where(np.isfinite(a[:, 1:]), a[:, 1:] - center_a[:, None], 0)
            db = np.where(np.isfinite(b[:, 1:]), b[:, 1:] - center_b[:, None], 0)
            if variable == "local_texture":
                matches = np.minimum(np.abs(da[:, :4]), np.abs(db[:, :4]))
                result = _reduce(matches, band_reducer, axis=2).sum(axis=1)
            elif variable == "edge_mismatch":
                differences = (da-db)[:, np.asarray(_RING)-1]
                response = np.einsum("dk,nkb->ndb", _SOBEL, differences, optimize=False)
                result = 2*_reduce(np.abs(response), band_reducer, axis=2).sum(axis=1)
            else:
                la, lb = da[:, :4].sum(axis=1), db[:, :4].sum(axis=1)
                value = np.abs(la-lb) if variable == "laplacian_difference" else (np.abs(la)+np.abs(lb))/2
                result = _reduce(value, band_reducer, axis=1)
        return np.where(valid, result, np.nan)

    def _measure(self, candidates, paths, terms, nodes, level, needed, *, direct=False):
        requests = defaultdict(set)
        full = set()
        for variable, _, _, scales, _, bands in terms:
            source = None if variable in FEATURES else variable
            for gsd in scales:
                requests[source, gsd].update(bands)
                if variable in FEATURES and variable != "brightness_difference":
                    full.add((source, gsd))
        measures = {}
        for (source, gsd), selection in requests.items():
            bands = tuple(sorted(selection))
            if source is None:
                values = self._values(
                    candidates, paths, nodes, gsd, bands, (source, gsd) in full, level, needed,
                    direct=direct,
                )
            elif direct:
                job = self._submit(source, nodes, bands, gsd, False, level)
                values = job if isinstance(job, np.ndarray) else job.result()
            else:
                values = self._finish(*self._source_work(source, nodes, bands, gsd, False, level))
            if source is not None and np.any(values[np.isfinite(values)] < 0):
                raise ValueError(f"External seam cost raster must have nonnegative samples: {source}")
            measures[source, gsd] = bands, values
        return measures

    def _pair_cost(self, term, measures, lo, hi):
        variable, _, scale_reducer, scales, band_reducer, bands = term
        values = []
        for gsd in scales:
            have, measurements = measures[None if variable in FEATURES else variable, gsd]
            if bands != have:
                channels = [have.index(band) for band in bands]
                measurements = np.take(measurements, channels, axis=-1)
            values.append(self._pair_values(variable, measurements, lo, hi, band_reducer))
        return values[0] if len(values) == 1 else _reduce(np.stack(values), scale_reducer, axis=0)

    def _batch(self, candidates, paths, terms, visibility, stations, level, stride):
        nodes, inverse, station, weights, exact = self._neighbors(stations, level, stride)
        needed = np.zeros((len(candidates), len(nodes)), dtype=bool)
        for label, selected in enumerate(visibility.T):
            needed[label, inverse[selected[station]]] = True
        measures = self._measure(candidates, paths, terms, nodes, level, needed)

        k = len(stations)
        unobserved = np.zeros((len(candidates), k), dtype=bool)
        retry = []
        for hi in range(1, len(candidates)):
            for lo in range(hi):
                eligible = visibility[:, lo] & visibility[:, hi]
                if not eligible.any():
                    continue
                pair = hi*(hi-1)//2+lo
                for index, term in enumerate(terms):
                    samples = self._pair_cost(term, measures, lo, hi)[inverse]
                    valid = np.isfinite(samples)
                    # Exact measured nodes take precedence. Missing grid nodes
                    # are excluded and valid neighbors keep relative weights.
                    finite_exact = np.bincount(station, valid & exact, minlength=k) > 0
                    w = weights * valid * np.where(finite_exact[station], exact, ~exact)
                    denominator = np.bincount(station, w, minlength=k)
                    numerator = np.bincount(station, w*np.where(valid, samples, 0), minlength=k)
                    valid = (denominator > 0) & eligible
                    output = np.divide(numerator, denominator, out=np.zeros(k), where=valid)
                    missing = np.flatnonzero(eligible & ~valid)
                    if not len(missing):
                        yield index, pair, output, valid
                        continue
                    unobserved[lo, missing] = unobserved[hi, missing] = True
                    retry.append((index, lo, hi, pair, output, valid, missing))

        if retry:
            # A mesh edge can cross a common-data sliver narrower than the
            # lattice, or the caller can request a radius smaller than one cell.
            # Read the exact ground coordinate only for those missing estimates.
            pending = np.flatnonzero(unobserved.any(axis=0))
            direct = self._measure(
                candidates, paths, terms, stations[pending], level, unobserved[:, pending], direct=True,
            )
            for index, lo, hi, pair, output, valid, missing in retry:
                fallback = self._pair_cost(terms[index], direct, lo, hi)[np.searchsorted(pending, missing)]
                found = np.isfinite(fallback)
                valid[missing[found]] = True
                output[missing[found]] = fallback[found]
                if terms[index][0] not in FEATURES and not np.all(found):
                    raise ValueError(
                        "External seam cost raster must provide finite data at every eligible seam edge: "
                        f"{terms[index][0]}"
                    )
                yield index, pair, output, valid

    def expression_costs(self, candidates, paths, segments, terms, visibility, expression, *, level):
        """Integrate grid-interpolated feature values along each candidate edge."""
        count = len(segments)
        pair_count = len(candidates)*(len(candidates)-1)//2
        result = np.empty((count, pair_count))
        if not count or not pair_count:
            return result
        if self.base_spacing is None:
            self.base_spacing = level.sample_spacing
        stride = round(level.sample_spacing/self.base_spacing)
        if stride < 1 or not np.isclose(stride*self.base_spacing, level.sample_spacing, rtol=1e-9, atol=0):
            raise ValueError("Edge grid spacing must be a multiple of the finest spacing.")
        lengths = shapely.length(segments)
        stats = {"edge_length": lengths}
        totals = np.zeros((len(terms), count, pair_count))
        if terms:
            measured = np.zeros(totals.shape, dtype=np.int32)
            visibility = np.asarray(visibility, dtype=bool)
            starts = shapely.get_coordinates(shapely.get_point(segments, 0))
            ends = shapely.get_coordinates(shapely.get_point(segments, -1))
            sample_counts = np.maximum(1, np.ceil(lengths/level.sample_spacing).astype(np.int64))
            breaks = np.r_[0, np.cumsum(sample_counts)]
            radius = 2 if level.idw_radius is None else level.idw_radius/level.sample_spacing
            if not np.isfinite(radius):
                raise ValueError("The IDW radius is too large for this sample spacing.")
            neighbors = (2*ceil(radius)+1)**2
            # Account for stencil copies, masks, IDW nodes and source band arrays.
            max_bands = len({band for term in terms for band in term[-1]})
            scales = len({(term[0] if term[0] not in FEATURES else None, scale)
                          for term in terms for scale in term[3]})
            bytes_per_station = neighbors * (128 + 128*len(candidates)*max_bands*scales)
            if bytes_per_station > self.capacity//2:
                raise ValueError(
                    "The IDW search neighborhood exceeds the sampling memory budget. "
                    "Reduce idw_radius or increase sampling_batch_memory_mb."
                )
            batch = max(1, min(16384, self.capacity//(2*bytes_per_station)))
            for start in range(0, int(breaks[-1]), batch):
                positions = np.arange(start, min(start+batch, breaks[-1]))
                edge = np.searchsorted(breaks, positions, side="right")-1
                fraction = ((positions-breaks[edge]+0.5)/sample_counts[edge])[:, None]
                stations = starts[edge]+fraction*(ends[edge]-starts[edge])
                # Adjacency edges are usually straight. Preserve path length on
                # longer shape boundaries that have internal vertices.
                curved = lengths[edge] > np.linalg.norm(ends[edge]-starts[edge], axis=1)+1e-8
                if curved.any():
                    stations[curved] = shapely.get_coordinates(
                        shapely.line_interpolate_point(np.asarray(segments)[edge[curved]],
                                                       fraction[curved, 0], normalized=True))
                first, last = edge[0], edge[-1]+1
                for term, pair, values, valid in self._batch(
                    candidates, paths, terms, visibility[edge], stations, level, stride,
                ):
                    totals[term, first:last, pair] += np.bincount(edge-first, values, minlength=last-first)
                    measured[term, first:last, pair] += np.bincount(edge-first, valid, minlength=last-first).astype(np.int32)
            np.divide(totals, measured, where=measured > 0, out=totals)
        for pair in range(pair_count):
            result[:, pair] = expression.evaluate(
                count, stats=stats, raster_values=[values[:, pair] for values in totals],
            )
        return result
