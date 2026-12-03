"""Spatial histogram normalization with a two-component latent change model."""
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from osgeo import gdal, gdal_array
from scipy.spatial import cKDTree
from shapely import STRtree, box, from_wkb, intersects_xy, union_all

from ..footprint_reads import load_footprints
from ..types_and_validation import Match as MatchValidation, Universal
from ..utils import _get_gdal_bounds, _resolve_window_size, compute_resolution
from ..utils_compression import uses_compression
from ..utils_logging import _print_step_start
from ..utils_multiprocessing import _run_image_tasks, uses_executor
from ..utils_output import uses_writing_postfix
from ..utils_progress import reports_progress
from ..utils_thread_balance import current_tile_threads
from .hm_mog import _fit_lookup, _sample_windows, _sampling_view, _setup_histogram_match, _write_image
from .local_block_adjustment import _resolve_block_grid, _compute_mosaic_coefficient_of_variation


@dataclass(frozen=True)
class _Grid:
    left: float
    top: float
    dx: float
    dy: float
    rows: int
    cols: int

    def coordinates(self, x, y):
        row = np.clip((self.top-y)/self.dy - .5, 0, self.rows-1)
        col = np.clip((x-self.left)/self.dx - .5, 0, self.cols-1)
        return row, col

    def cells(self, geometry):
        if geometry.geom_type in ('MultiPolygon', 'GeometryCollection'):
            seen = set()
            for part in geometry.geoms:
                if part.area == 0:
                    continue
                for row, col, _ in self.cells(part):
                    if (row, col) not in seen:
                        seen.add((row, col))
                        x, y = self.left+col*self.dx, self.top-row*self.dy
                        yield row, col, geometry.intersection(box(x, y-self.dy, x+self.dx, y)).wkb
            return
        left, bottom, right, top = geometry.bounds
        for row in range(max(0, math.floor((self.top-top)/self.dy)),
                         min(self.rows, math.ceil((self.top-bottom)/self.dy))):
            y = self.top-row*self.dy
            for col in range(max(0, math.floor((left-self.left)/self.dx)),
                             min(self.cols, math.ceil((right-self.left)/self.dx))):
                x = self.left+col*self.dx
                piece = geometry.intersection(box(x, y-self.dy, x+self.dx, y))
                if piece.area > 0:
                    yield row, col, piece.wkb


def _tail_slopes(q, curves):
    lo = max(1, int(.15 * (len(q)-1)))
    hi = min(len(q)-2, int(.85 * (len(q)-1)))
    limit = 3 * (curves[..., -1]-curves[..., 0]) / (q[-1]-q[0])
    return (np.clip((curves[..., lo]-curves[..., 0])/(q[lo]-q[0]), 0, limit),
            np.clip((curves[..., -1]-curves[..., hi])/(q[-1]-q[hi]), 0, limit))


def _evaluate(q, knots, values):
    mapped = np.interp(q, knots, values)
    if len(knots) > 1:
        lo, hi = _tail_slopes(knots, values)
        mapped += lo*np.minimum(0, q-knots[0]) + hi*np.maximum(0, q-knots[-1])
    return mapped


class _SpatialModel:
    """Sparse fitted cells on a common per-band intensity axis."""
    def __init__(self, model_path):
        with np.load(model_path, allow_pickle=False) as saved:
            self.tree = cKDTree(saved['centers'])
            self.reliability = np.minimum(1, np.sqrt(saved['counts']/512))
            self.bands = [(saved[f'q{i}'], saved[f'curves{i}']) for i in range(int(saved['bands']))]

    def apply(self, values, x, y, grid, pool=None):
        row, col = grid.coordinates(x, y)
        r, c = row.astype(np.int64), col.astype(np.int64)
        ty, tx = row-r, col-c
        factors = ((1-ty)*(1-tx), (1-ty)*tx, ty*(1-tx), ty*tx)

        if self.tree.n > 1:
            nodes, corners = self._grid_nodes(r, c, grid)
            points = np.column_stack(np.divmod(nodes, grid.cols))
            count = min(4, self.tree.n)
            distance, near = self.tree.query(points, k=list(range(1, count+1)))
            weights = self.reliability[near]/(.12+distance**2)
            weights /= weights.sum(axis=1, keepdims=True)

        def band_transfer(b):
            q, curves = self.bands[b]
            v = values[:, b]
            if self.tree.n == 1:
                # All corners use the same curve. Retain the bilinear sum's rounding
                # because the result can become a reference for another scene.
                mapped = _transfer_values(v, q, curves[0])
                return sum(weight*mapped for weight in factors)

            table = np.zeros((len(nodes), len(q)))
            for k in range(count):
                table += curves[near[:, k]]*weights[:, k, None]
            if len(q) == 1:
                return sum(weight*table[node, 0] for node, weight in zip(corners, factors))

            lo, hi, fraction, below, above = _intensity_positions(v, q)
            low_tail, high_tail = _tail_slopes(q, table)
            out = np.zeros(len(v))
            for node, weight in zip(corners, factors):
                left = table[node, lo]
                mapped = left + fraction*(table[node, hi]-left)
                mapped += low_tail[node]*below + high_tail[node]*above
                out += weight*mapped
            return out

        bands = range(len(self.bands))
        return np.column_stack(list(pool.map(band_transfer, bands)) if pool else
                               [band_transfer(b) for b in bands])

    @staticmethod
    def _grid_nodes(r, c, grid):
        r1, c1 = np.minimum(r+1, grid.rows-1), np.minimum(c+1, grid.cols-1)
        if r.size:
            top, left = r.min(), c.min()
            height, width = r1.max()-top+1, c1.max()-left+1
            # Tile-sized windows usually touch only a few nodes. Index that rectangle
            # directly. Bound its size for sparse samples and unusually fine grids.
            if int(width)*int(height) <= min(256, 4*r.size):
                rows, cols = np.divmod(np.arange(height*width), width)
                nodes = (rows+top)*grid.cols + cols+left
                corners = tuple((rr-top)*width+(cc-left) for rr in (r,r1) for cc in (c,c1))
                return nodes, corners
        ids = np.stack([rr*grid.cols+cc for rr in (r,r1) for cc in (c,c1)])
        nodes, inverse = np.unique(ids, return_inverse=True)
        return nodes, inverse.reshape(ids.shape)


def _intensity_positions(v, q):
    hi = np.searchsorted(q, v, side='right').clip(1, len(q)-1)
    lo = hi-1
    fraction = np.clip((v-q[lo])/(q[hi]-q[lo]), 0, 1)
    return lo, hi, fraction, np.minimum(v-q[0], 0), np.maximum(v-q[-1], 0)


def _transfer_values(v, q, curve):
    if len(q) == 1:
        return curve[0]
    lo, hi, fraction, below, above = _intensity_positions(v, q)
    left = curve[lo]
    low_tail, high_tail = _tail_slopes(q, curve)
    mapped = left + fraction*(curve[hi]-left)
    mapped += low_tail*below + high_tail*above
    return mapped


def _read_samples(view, window, valid, nodata):
    if not valid.any():
        return None
    dataset, exclusion = view
    a = dataset.ReadAsArray(*window).reshape(dataset.RasterCount, window[3], window[2])
    valid &= np.all(np.isfinite(a) & (a != nodata), axis=0)
    if exclusion is not None:
        valid &= exclusion.GetRasterBand(exclusion.RasterCount).ReadAsArray(*window) == 0
    return (a, valid) if valid.any() else None


def _collect_cell(cell, views, grid, budget, nodata):
    geom = from_wkb(cell)
    ds = views[0][0][0]
    gt = ds.GetGeoTransform()
    left, bottom, right, top = geom.bounds
    # Snap to subject pixel edges. Every reference VRT shares these same pixel centers.
    x0 = max(0, math.floor((left-gt[0])/gt[1]))
    y0 = max(0, math.floor((top-gt[3])/gt[5]))
    x1 = min(ds.RasterXSize, math.ceil((right-gt[0])/gt[1]))
    y1 = min(ds.RasterYSize, math.ceil((bottom-gt[3])/gt[5]))
    if x1 <= x0 or y1 <= y0:
        return None
    local = (gt[0]+x0*gt[1], gt[1], 0, gt[3]+y0*gt[5], 0, gt[5])
    sources, targets = [], []
    center_sum = np.zeros(2)
    for dx, dy, w, h in _sample_windows(x1-x0, y1-y0, budget, geom, local):
        window = x0+dx, y0+dy, w, h
        xs = gt[0]+(window[0]+np.arange(w)+.5)*gt[1]
        ys = gt[3]+(window[1]+np.arange(h)+.5)*gt[5]
        inside = intersects_xy(geom, xs[None, :], ys[:, None])
        samples = _read_samples(views[0][0], window, inside, nodata)
        if samples is None:
            continue
        source, valid = samples
        target = np.zeros_like(source, dtype=np.float64)
        support = np.zeros((h,w), dtype=np.int32)
        for view, footprint, model in views[1:]:
            inside = valid & intersects_xy(footprint, xs[None, :], ys[:, None])
            samples = _read_samples(view, window, inside, nodata)
            if samples is None:
                continue
            a, mask = samples
            iy, ix = np.nonzero(mask)
            vals = a[:, iy, ix].T
            if model is not None:
                vals = model.apply(vals, xs[ix], ys[iy], grid)
            target[:, iy, ix] += vals.T
            support[iy, ix] += 1
        iy, ix = np.nonzero(support)
        if len(ix):
            sources.append(source[:, iy, ix].T)
            targets.append(target[:, iy, ix].T/support[iy, ix, None])
            center_sum += [ys[iy].sum(), xs[ix].sum()]
    if sources:
        return np.concatenate(sources), np.concatenate(targets), center_sum
    return None


def _fit_summary(source, target, center, iterations, uniform_share):
    curves = _fit_lookup(source.astype(float), target.astype(float), iterations, uniform_share)
    # A bounded intensity sketch preserves detail in the densely populated part of each band's range.
    quantiles = np.quantile(source, np.linspace(0, 1, 129), axis=0)
    return center, len(source), curves, quantiles


def _fit_batch(specs, cells, grid, budget, nodata, dtype, vector_mask, iterations, uniform_share, pooled):
    with gdal.Open(specs[0][0]) as ds:
        projection = ds.GetProjection()
        w, h = ds.RasterXSize, ds.RasterYSize
    bounds = _get_gdal_bounds(specs[0][0])
    covered = union_all([from_wkb(piece) for _, _, piece in cells])
    views = []
    for path, footprint, model in specs:
        geometry = from_wkb(footprint)
        if geometry.intersects(covered):
            view = _sampling_view(path, bounds, projection, w, h, dtype, vector_mask, block_size=64)
            views.append((view, geometry, _SpatialModel(model) if model else None))
    results = []
    for r, c, piece in cells:
        pairs = _collect_cell(piece, views, grid, budget, nodata)
        if pairs is None:
            continue
        source, target, center_sum = pairs
        if len(source) < (2 if pooled else 128):
            continue
        center = (r,c)
        if pooled:
            y, x = center_sum/len(source)
            center = grid.coordinates(x,y)
        results.append(_fit_summary(source, target, center, iterations, uniform_share))
    return results


def _save_model(path, fits):
    centers, counts, all_curves, sketches = zip(*fits)
    bands = len(all_curves[0])
    fields = dict(centers=centers, counts=counts, bands=bands)
    sketches = np.asarray(sketches)
    for b in range(bands):
        sketch = sketches[:, :, b]
        q = np.unique(np.r_[np.linspace(sketch.min(), sketch.max(), 257),
                            np.quantile(sketch, np.linspace(0,1,129))])
        fields[f'q{b}'] = q
        fields[f'curves{b}'] = np.stack([_evaluate(q, *curve[b]) for curve in all_curves])
    np.savez(path, **fields)


def _fit_scene(subject, parents, paths, shapes, models, grid, model_path, options, pool):
    overlap = shapes[subject].intersection(union_all([shapes[i] for i in parents]))
    specs = [(paths[i], shapes[i].wkb, models.get(i)) for i in [subject, *parents]]
    jobs = []
    batch = []
    for cell in grid.cells(overlap):
        batch.append(cell)
        if len(batch) == 8:
            jobs.append(batch)
            batch = []
    if batch:
        jobs.append(batch)
    # Each process opens its own GDAL handles. Keep dispatch coarse enough to reuse its VRTs.
    def run(batches, pooled):
        args = [(specs, cells, grid, *options, pooled) for cells in batches]
        results = _run_image_tasks(_fit_batch, args, input_paths=[paths[subject]]*len(args),
                                   output_paths=[None]*len(args), unit='block batches', **pool)
        return [item for group in results for item in group]
    fits = run(jobs, False) if jobs else []
    if not fits:
        fits = run([[(0, 0, overlap.wkb)]], True)
    if fits:
        _save_model(model_path, fits)
    return bool(fits)


def _output_validity_masks(bands, nodata):
    # Dataset.ReadAsArray preserves the native type for homogeneous bands.
    # A generated integer NoData mask then repeats the comparison on the tile.
    dtype = np.dtype(gdal_array.GDALTypeCodeToNumericTypeCode(bands[0].DataType))
    exact_integer = (dtype.kind in 'iu' and dtype.itemsize <= 4 and
                     np.iinfo(dtype).min <= nodata <= np.iinfo(dtype).max and
                     int(nodata) == nodata and all(b.DataType == bands[0].DataType for b in bands))
    masks = []
    for i, band in enumerate(bands):
        flags = band.GetMaskFlags()
        if flags == gdal.GMF_ALL_VALID:
            continue
        if flags == gdal.GMF_NODATA and exact_integer and band.GetNoDataValue() == nodata:
            continue
        masks.append((i, band.GetMaskBand()))
    return masks


def _write_spatial(path, output, model_path, grid, dtype, nodata, window_size, save_as_cog,
                   scales, tile_thread_on, tile_thread_workers, debug_logs):
    from ..joint_coregistration.joint_coregistration import _output_creation_options
    from ..utils import _process_image_overview
    from ..utils_compression import raster_creation_options
    from ..utils_output import writing_outputs

    if not model_path:
        return _write_image(path, output, None, dtype, nodata, window_size, save_as_cog,
                            scales, tile_thread_on, tile_thread_workers, debug_logs)
    model = _SpatialModel(model_path)
    size = _resolve_window_size(window_size, path, debug_logs) or 256
    block = max(16, math.ceil(size/16)*16)
    workers = current_tile_threads(tile_thread_workers) if tile_thread_on else 1
    with ExitStack() as stack:
        source = stack.enter_context(gdal.Open(path))
        work, = stack.enter_context(writing_outputs(output))
        Path(work).parent.mkdir(parents=True, exist_ok=True)
        folder = stack.enter_context(tempfile.TemporaryDirectory(dir=Path(work).parent))
        dataset_path = str(Path(folder)/'matched.tif') if save_as_cog else work
        _, options = _output_creation_options(False, block, tile_thread_on, workers)
        w, h, bands = source.RasterXSize, source.RasterYSize, source.RasterCount
        pool = (stack.enter_context(ThreadPoolExecutor(max_workers=min(bands, workers)))
                if workers > 1 and bands > 1 else None)
        gt = source.GetGeoTransform()
        source_bands = [source.GetRasterBand(b+1) for b in range(bands)]
        masks = _output_validity_masks(source_bands, nodata)
        with gdal.GetDriverByName('GTiff').Create(dataset_path, w, h, bands, gdal.GetDataTypeByName(dtype),
                                                   options=raster_creation_options(options)) as dst:
            dst.SetGeoTransform(gt)
            dst.SetProjection(source.GetProjection())
            dst.SetMetadata(source.GetMetadata())
            for b, band in enumerate(source_bands, 1):
                out = dst.GetRasterBand(b)
                out.SetDescription(band.GetDescription())
                out.SetUnitType(band.GetUnitType())
                out.SetColorInterpretation(band.GetColorInterpretation())
                out.SetNoDataValue(nodata)
            for y in range(0, h, size):
                for x in range(0, w, size):
                    win = x, y, min(size, w-x), min(size, h-y)
                    data = source.ReadAsArray(*win).reshape(bands, win[3], win[2])
                    valid = np.isfinite(data) & (data != nodata)
                    for b, mask in masks:
                        valid[b] &= mask.ReadAsArray(*win) != 0
                    iy, ix = np.nonzero(valid.any(axis=0))
                    if not len(ix):
                        # A fresh GeoTIFF returns the declared NoData value for unwritten tiles.
                        continue
                    result = np.full(data.shape, nodata, dtype=np.float64)
                    # Bound intermediate lattice size even for unusually dense spatial grids.
                    capacity = 1024 if min(grid.dx/gt[1], grid.dy/-gt[5]) < 8 else 65536
                    for start in range(0, len(ix), capacity):
                        jj, ii = iy[start:start+capacity], ix[start:start+capacity]
                        east = gt[0]+(x+ii+.5)*gt[1]
                        north = gt[3]+(y+jj+.5)*gt[5]
                        vals = np.where(valid[:, jj, ii], data[:, jj, ii], 0)
                        result[:, jj, ii] = model.apply(vals.T, east, north, grid, pool).T
                    result[~valid] = nodata
                    dst.WriteArray(result[0] if bands == 1 else result, xoff=x, yoff=y)
        if scales:
            _process_image_overview(dataset_path, scales, tile_thread_on, workers, debug_logs)
        if save_as_cog:
            driver, options = _output_creation_options(True, block, tile_thread_on, workers)
            with gdal.Translate(work, dataset_path, format=driver,
                                creationOptions=raster_creation_options(options, driver)):
                pass


@reports_progress(worker_progress=True)
@uses_executor
@uses_writing_postfix
@uses_compression
def spatial_latent_change(
    input_images: Universal.SearchFolderOrListFiles,
    output_images: Universal.CreateInFolderOrListFiles,
    *,
    reference_index: int = 1,
    number_of_blocks: str | int | tuple[int, int] = '500crs',
    max_samples: int = 8192,
    min_overlap_area: float = 0.0,
    max_iterations: int = 10,
    uniform_share: float = 0.0,
    calculation_dtype: Universal.CalculationDtype = 'float32',
    output_dtype: Universal.CustomOutputDtype = None,
    vector_mask: Universal.VectorMask = None,
    input_footprints: str | list[str] | None = None,
    debug_logs: Universal.DebugLogs = False,
    custom_nodata_value: Universal.CustomNodataValue = None,
    cache: Universal.Cache = None,
    image_threads: Universal.Threads = None,
    io_threads: Universal.Threads = None,
    tile_threads: Universal.Threads = None,
    concurrent_processing_backend: Universal.ConcurrentProcessingBackend = 'process_pool',
    dask_scheduler: Universal.DaskScheduler = None,
    window_size: Universal.WindowSize = None,
    save_as_cog: Universal.SaveAsCog = False,
    build_overviews: bool = False,
    window_scales: tuple[int, ...] | None = (2, 4, 8, 16, 32),
    resume_from_outputs: Literal['no', 'yes', 'validate'] = 'no',
    executor=None,
    validity_writing_postfix: str | None = None,
    compression: bool = True,
) -> list[str]:
    """Match registered, north-up scenes using spatially interpolated latent-change histogram curves.

    reference_index is one-based. Add scenes in descending order of overlap area with previously
    calibrated coverage. Each supported cell fits against the mean corrected value of all available
    references per sampled ground location. A two-component Gaussian mixture downweights changed
    pixels across bands. uniform_share blends ordinary histogram weights into the last fit (0 to 1).
    Each band has its own nonlinear curve. Up to four nearby supported cells supply each grid node
    using distance and sample support; bilinear interpolation extends the correction over each scene.

    number_of_blocks accepts the local matcher's count, CRS side length or row/column grid.
    max_samples bounds candidate pixel pairs per cell, or across the combined overlap if all cells
    have fewer than 128 usable samples. Fitting and writing are windowed. image_threads controls
    overlap-block batches and final image jobs, tile_threads controls band workers and native
    output tiling. Workers must share the inputs and output directory. Disjoint geographic
    components have separate anchors. min_overlap_area is the minimum pairwise overlap area
    in squared CRS units. The default of zero accepts any positive intersection. A scene
    disconnected by this threshold can still appear in the output, as a separate anchor
    if it has no other matching neighbors. A qualifying overlap with insufficient usable data raises.
    """
    if not isinstance(uniform_share, (float,int)) or not 0 <= uniform_share <= 1:
        raise ValueError('uniform_share must be between zero and one')
    if (isinstance(min_overlap_area, bool) or not isinstance(min_overlap_area, (int, float))
            or not math.isfinite(min_overlap_area) or min_overlap_area < 0):
        raise ValueError('min_overlap_area must be a finite nonnegative area in squared CRS units')
    mode, target = MatchValidation.parse_block_target(number_of_blocks)
    setup, paths, outputs, pending = _setup_histogram_match(
        'spatial_latent_change', '$_SpatialLatentChange.tif', input_images, output_images, reference_index,
        max_samples, max_iterations, calculation_dtype, output_dtype, vector_mask, debug_logs, custom_nodata_value,
        cache, image_threads, io_threads, tile_threads, window_size, save_as_cog, concurrent_processing_backend,
        dask_scheduler, window_scales, resume_from_outputs)
    if not pending:
        return outputs
    output_type = np.dtype(gdal_array.GDALTypeCodeToNumericTypeCode(gdal.GetDataTypeByName(setup['output_dtype'])))
    if np.issubdtype(output_type, np.integer):
        limits = np.iinfo(output_type)
        nodata = setup['nodata_val']
        if not limits.min <= nodata <= limits.max or int(nodata) != nodata:
            raise ValueError(f'NoData {nodata} cannot be represented by {output_type}')
    for path in paths:
        with gdal.Open(path) as ds:
            gt = ds.GetGeoTransform()
            if gt[2] or gt[4] or gt[1] <= 0 or gt[5] >= 0:
                raise ValueError(f'spatial_latent_change requires a north-up raster: {path}')
    footprints = load_footprints(input_footprints, paths)
    extents = [box(*_get_gdal_bounds(path)) for path in paths]
    shapes = [extent.intersection(from_wkb(footprints[p])) if p in footprints else extent
              for extent, p in zip(extents, paths)]
    neighbors = [set() for _ in shapes]
    for i, j in STRtree(shapes).query(shapes, predicate='intersects').T:
        if i >= j:
            continue
        area = shapes[i].intersection(shapes[j]).area
        if area > 0 and area >= min_overlap_area:
            neighbors[i].add(j)
            neighbors[j].add(i)
    left,bottom,right,top = bounds = union_all(extents).bounds
    if mode == 'coefficient_of_variation':
        rows,cols = _compute_mosaic_coefficient_of_variation(paths, setup['nodata_val'], debug_logs=debug_logs)
    else:
        rows,cols = _resolve_block_grid(mode, target, len(paths), bounds, compute_resolution(paths,'highest'))
    grid = _Grid(left, top, (right-left)/cols, (top-bottom)/rows, rows, cols)
    pool = dict(parallel=setup['image_threads_on'], workers=setup['image_thread_workers'], backend='process',
                concurrent_processing_backend=concurrent_processing_backend, dask_scheduler=dask_scheduler)
    fit_options = (max_samples, setup['nodata_val'], calculation_dtype, vector_mask, max_iterations, uniform_share)
    parent = Path(outputs[pending[0]]).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.spatial_latent_change-', dir=parent) as temp:
        models = {reference_index-1: None}
        remaining = [i for i in range(len(paths)) if i not in models]
        while remaining:
            parents_by_scene = {i: [j for j in models if j in neighbors[i]] for i in remaining}
            areas = {i: shapes[i].intersection(union_all([shapes[j] for j in parents])).area
                     for i, parents in parents_by_scene.items() if parents}
            candidates = sorted(areas, key=areas.get, reverse=True)
            if not candidates:
                models[remaining.pop(0)] = None
                continue
            for i in candidates:
                parents = parents_by_scene[i]
                model_path = str(Path(temp)/f'{i}.npz')
                _print_step_start(f'spatial_latent_change fit {Path(paths[i]).stem}')
                if _fit_scene(i, parents, paths, shapes, models, grid, model_path, fit_options, pool):
                    models[i] = model_path
                    remaining.remove(i)
                    break
            else:
                raise ValueError('Insufficient valid overlap samples to connect: ' +
                                 ', '.join(paths[i] for i in candidates) + '. Check footprints and masks or increase max_samples.')
        _print_step_start('spatial_latent_change write matched images')
        jobs = [(paths[i], outputs[i], models[i], grid, setup['output_dtype'], setup['nodata_val'],
                 window_size, save_as_cog, window_scales if build_overviews else None,
                 setup['tile_thread_on'], setup['tile_thread_workers'], debug_logs) for i in pending]
        _run_image_tasks(_write_spatial, jobs, input_paths=[j[0] for j in jobs],
                         output_paths=[j[1] for j in jobs], **pool)
    return outputs
