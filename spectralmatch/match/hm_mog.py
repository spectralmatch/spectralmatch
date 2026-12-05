"""Histogram matching with latent Gaussian change noise (Liu et al., Algorithm 3)."""
from contextlib import ExitStack
import heapq
import math
from pathlib import Path
import tempfile
from typing import Literal
from xml.etree import ElementTree as ET

import numpy as np
from osgeo import gdal, gdal_array
from shapely import STRtree, box, from_wkb, intersects_xy

from ..footprint_reads import load_footprints
from ..handlers import _resolve_reusable_output_paths
from ..joint_coregistration.joint_coregistration import _output_creation_options
from ..types_and_validation import Universal
from ..utils import (_get_gdal_bounds, _resolve_cutline_options, _resolve_window_size,
                     _process_image_overview)
from ..utils_compression import uses_compression, raster_creation_options
from ..utils_logging import _print_step_start, _report_image_result
from ..utils_multiprocessing import _run_image_tasks, uses_executor
from ..utils_output import current_output_context, uses_writing_postfix, writing_outputs
from ..utils_progress import reports_progress, gdal_progress
from .hm_mog_integer import _fit_integer_lookup
from .spatial_latent_blocks import OverlapSamples, fit_spatial_blocks, write_spatial_image
from .spatial_latent_consensus import _weighted_quantiles, joint_curves


def _overlap_tree(geometries, reference, min_overlap_area=0.0):
    """Largest-overlap-first spanning forest. Parents precede children."""
    tree = STRtree(geometries)
    visited = set()
    edges = []
    for anchor in [reference, *range(len(geometries))]:
        if anchor in visited:
            continue
        candidates = [(0, anchor, anchor)]
        while candidates:
            _, parent, child = heapq.heappop(candidates)
            if child in visited:
                continue
            visited.add(child)
            if parent != child:
                edges.append((parent, child))
            for other in tree.query(geometries[child], predicate='intersects'):
                if other not in visited:
                    area = geometries[child].intersection(geometries[other]).area
                    if area > 0 and area >= min_overlap_area:
                        heapq.heappush(candidates, (-area, child, int(other)))
    return edges


def _sample_windows(width, height, maximum, polygon, transform):
    """Read at most maximum native pixels in spatially distributed contiguous windows."""
    if width * height <= maximum:
        yield 0, 0, width, height
        return
    # Bound remote raster IO as well as sample memory. Spread up to 64 windows
    # across the overlap, taking one interior patch from each occupied stratum.
    count = min(64, max(1, maximum // 256))
    nx = min(width, count, max(1, round(math.sqrt(count * width / height))))
    ny = min(height, max(1, count // nx))
    budget = maximum // (nx * ny)
    dx, dy = transform[1], -transform[5]
    for row in range(ny):
        for col in range(nx):
            left, right = col * width // nx, (col + 1) * width // nx
            top, bottom = row * height // ny, (row + 1) * height // ny
            cell = box(transform[0]+left*dx, transform[3]-bottom*dy,
                       transform[0]+right*dx, transform[3]-top*dy)
            valid_area = polygon.intersection(cell)
            if valid_area.area <= 0:
                continue
            center = valid_area.representative_point()
            cw, ch = right-left, bottom-top
            w = min(cw, budget, max(1, round(math.sqrt(budget * cw / ch))))
            h = min(ch, max(1, budget // w))
            x = min(right-w, max(left, round((center.x-transform[0])/dx - w/2)))
            y = min(bottom-h, max(top, round((transform[3]-center.y)/dy - h/2)))
            yield x, y, w, h


def _sampling_view(path, bounds, projection, width, height, calculation_dtype, vector_mask, *, block_size=None):
    mode, cutline = _resolve_cutline_options(vector_mask, Path(path).stem)
    # Rasterize an excluded cutline as an inclusion mask and invert its
    # alpha below. GDAL's warp API only supports inclusion cutlines.
    options = dict(format='VRT', dstSRS=projection, outputBounds=bounds,
                   width=width, height=height, resampleAlg='near', overviewLevel='NONE',
                   outputType=gdal.GDT_Float64 if calculation_dtype == 'float64' else gdal.GDT_Float32,
                   dstNodata=float('nan'), warpOptions=['UNIFIED_SRC_NODATA=NO'])
    if block_size is not None:
        # Sampling reads scattered small patches. Limit the surrounding pixels warped per read.
        options['creationOptions'] = [f'BLOCKXSIZE={block_size}', f'BLOCKYSIZE={block_size}']
    data = gdal.Warp('', path, **options, **(cutline if mode == 'include' else {}))
    exclusion = gdal.Warp('', path, **options, **cutline,
                          dstAlpha=True) if mode == 'exclude' else None
    return data, exclusion


def _fit_pair(subject, reference, geometry_wkb, max_samples, iterations,
              calculation_dtype, vector_mask, nodata, lookup_mode, target_mode,
              keep_coordinates=False):
    if lookup_mode != 'integer':
        raise ValueError('HM-MoG supports lookup_mode="integer"')
    polygon = from_wkb(geometry_wkb)
    left, bottom, right, top = polygon.bounds
    with gdal.Open(reference) as ref:
        gt = ref.GetGeoTransform()
        bands = ref.RasterCount
        projection = ref.GetProjection()
    dx, dy = math.hypot(gt[1], gt[4]), math.hypot(gt[2], gt[5])
    width, height = max(1, round((right-left)/dx)), max(1, round((top-bottom)/dy))
    block_size = 64 if target_mode == 'joint' else None
    views = [_sampling_view(path, polygon.bounds, projection, width, height, calculation_dtype,
                            vector_mask, block_size=block_size)
             for path in (subject, reference)]
    transform = views[0][0].GetGeoTransform()
    band_numbers = list(range(1, bands+1))
    chunks = [[], []]
    coordinates = []
    for win in _sample_windows(width, height, max_samples, polygon, transform):
        x, y, w, h = win
        xs = transform[0] + (x + np.arange(w) + 0.5) * transform[1]
        ys = transform[3] + (y + np.arange(h) + 0.5) * transform[5]
        valid = intersects_xy(polygon, xs[None, :], ys[:, None])
        arrays = []
        for data, exclusion in views:
            a = data.ReadAsArray(*win, band_list=band_numbers).reshape(bands, h, w)
            valid &= np.all(np.isfinite(a) & (a != nodata), axis=0)
            if exclusion is not None:
                valid &= exclusion.GetRasterBand(exclusion.RasterCount).ReadAsArray(*win) == 0
            arrays.append(a)
        if valid.any():
            if keep_coordinates:
                rows, columns = np.nonzero(valid)
                coordinates.append(np.column_stack((xs[columns], ys[rows])))
            for parts, a in zip(chunks, arrays):
                parts.append(a[:, valid].T)
    if not chunks[0] or sum(len(a) for a in chunks[0]) < 2:
        if target_mode == 'joint':
            return None
        raise ValueError(f'Insufficient valid overlap samples for {subject} and {reference}. '
                         'Check the masks and footprints, or increase max_samples.')
    source, target = (np.concatenate(parts).astype(np.float64, copy=False) for parts in chunks)
    _report_image_result('Paired samples', len(source))
    if target_mode == 'joint':
        _, forward = _fit_integer_lookup(source, target, iterations, return_weights=True)
        _, reverse = _fit_integer_lookup(target, source, iterations, return_weights=True)
        stable = np.sqrt(forward * reverse)
        support = stable.sum()
        if support < 2:
            return None
        ranks = np.linspace(.01, .99, 65)
        quantiles = np.stack([_weighted_quantiles(pixels, stable, ranks)
                              for pixels in (source, target)])
        if keep_coordinates:
            samples = OverlapSamples(np.concatenate(coordinates), (source, target), stable)
            return support, quantiles, samples
        return support, quantiles
    return _fit_integer_lookup(source, target, iterations)


def _prepare_analysis_raster(path, output, resolution, nodata, tile_thread_workers):
    """Average native pixels onto an aligned grid and keep integer DNs for HM-MoG."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with gdal.Open(path) as source:
        dtype = source.GetRasterBand(1).DataType
        if not np.issubdtype(gdal_array.GDALTypeCodeToNumericTypeCode(dtype), np.integer):
            raise ValueError('analysis_resolution requires integer input rasters')
        with gdal.Warp(
            output, source, format='GTiff', xRes=resolution, yRes=resolution,
            targetAlignedPixels=True, resampleAlg='average', outputType=dtype,
            overviewLevel='NONE', srcNodata=nodata, dstNodata=nodata,
            warpOptions=['UNIFIED_SRC_NODATA=NO', f'NUM_THREADS={tile_thread_workers or 1}'],
            creationOptions=raster_creation_options(['TILED=YES', 'BIGTIFF=IF_SAFER']),
            callback=gdal_progress('Averaging pixels for latent-change fitting'),
        ):
            pass


def _extend_offsets(knots, values, band):
    """Continue each tail with a constant adjustment across the stored DN range."""
    dtype = np.dtype(gdal_array.GDALTypeCodeToNumericTypeCode(band.DataType))
    limit = 2**52
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        low, high = max(info.min, -limit), min(info.max, limit)
    else:
        low, high = -limit, limit
    x, y = knots, values
    if low < knots[0]:
        x = np.r_[low, x]
        y = np.r_[low + (values[0] - knots[0]), y]
    if high > knots[-1]:
        x = np.r_[x, high]
        y = np.r_[y, high + (values[-1] - knots[-1])]
    return x, y


def _write_image(path, output, curves, dtype, nodata, window_size, save_as_cog,
                 scales, tile_thread_on, tile_thread_workers, debug_logs, extend_offsets=False,
                 spatial=None):
    """Write a native-grid raster using the fitted radiometric lookups."""
    if spatial is not None:
        block_size, blocks = spatial
        return write_spatial_image(path, output, curves, blocks, block_size, dtype, nodata,
                                   window_size, save_as_cog, scales, tile_thread_on,
                                   tile_thread_workers, debug_logs)
    size = _resolve_window_size(window_size, path, debug_logs) or 256
    size = max(16, math.ceil(size/16)*16)
    with tempfile.TemporaryDirectory() as tmp, writing_outputs(output) as (work,):
        with gdal.Open(path) as ds:
            root = ET.Element('VRTDataset', rasterXSize=str(
                ds.RasterXSize), rasterYSize=str(ds.RasterYSize))
            ET.SubElement(root, 'SRS').text = ds.GetProjection()
            ET.SubElement(root, 'GeoTransform').text = ','.join(map(str, ds.GetGeoTransform()))
            source_path = str(Path(path).resolve())
            # Materialize only VRT metadata if a custom sentinel needs to coexist
            # with an intrinsic dataset mask. The outer LUT can then skip both.
            if any(ds.GetRasterBand(b).GetNoDataValue() != nodata
                   for b in range(1, ds.RasterCount+1)):
                source_path = str(Path(tmp)/'masked.vrt')
                masked = ET.Element('VRTDataset', root.attrib)
                for b in range(1, ds.RasterCount+1):
                    band = ET.SubElement(masked, 'VRTRasterBand', band=str(b), dataType='Float64')
                    ET.SubElement(band, 'NoDataValue').text = str(nodata)
                    source = ET.SubElement(band, 'ComplexSource')
                    ET.SubElement(source, 'SourceFilename', relativeToVRT='0').text = str(
                        Path(path).resolve())
                    ET.SubElement(source, 'SourceBand').text = str(b)
                    ET.SubElement(source, 'UseMaskBand').text = 'true'
                ET.ElementTree(masked).write(source_path, encoding='utf-8')
            for i in range(ds.RasterCount):
                original = ds.GetRasterBand(i+1)
                band = ET.SubElement(root, 'VRTRasterBand', band=str(i+1), dataType='Float64')
                ET.SubElement(band, 'Description').text = original.GetDescription()
                ET.SubElement(band, 'ColorInterp').text = gdal.GetColorInterpretationName(
                    original.GetColorInterpretation())
                ET.SubElement(band, 'NoDataValue').text = str(nodata)
                ET.SubElement(band, 'UnitType').text = original.GetUnitType()
                source = ET.SubElement(band, 'ComplexSource')
                ET.SubElement(source, 'SourceFilename', relativeToVRT='0').text = source_path
                ET.SubElement(source, 'SourceBand').text = str(i+1)
                ET.SubElement(source, 'UseMaskBand').text = 'true'
                if curves is not None:
                    knots, values = curves[i]
                    if extend_offsets:
                        knots, values = _extend_offsets(knots, values, original)
                    ET.SubElement(source, 'LUT').text = ','.join(
                        f'{x}:{y}' for x, y in zip(knots, values))
        vrt = str(Path(tmp)/'transfer.vrt')
        ET.ElementTree(root).write(vrt, encoding='utf-8')
        driver, options = _output_creation_options(
            save_as_cog, size, tile_thread_on, tile_thread_workers)
        # Explicit overview levels must be built before the final COG translation.
        source = vrt
        if scales and save_as_cog:
            source = str(Path(tmp)/'pyramid.tif')
            with gdal.Translate(source, vrt, format='GTiff', outputType=gdal.GetDataTypeByName(dtype),
                                creationOptions=raster_creation_options(['TILED=YES', 'BIGTIFF=IF_SAFER'])):
                pass
            _process_image_overview(source, scales, tile_thread_on, tile_thread_workers, debug_logs)
        Path(work).parent.mkdir(parents=True, exist_ok=True)
        with gdal.Translate(work, source, format=driver, outputType=gdal.GetDataTypeByName(dtype),
                            creationOptions=raster_creation_options(options, driver),
                            callback=gdal_progress('Writing matched raster')):
            pass
        if scales and not save_as_cog:
            _process_image_overview(work, scales, tile_thread_on, tile_thread_workers, debug_logs)


def _setup_histogram_match(step_name, pattern, input_images, output_images, reference_index,
                           max_samples, max_iterations, calculation_dtype, output_dtype, vector_mask,
                           debug_logs, custom_nodata_value, cache, image_threads, io_threads,
                           tile_threads, window_size, save_as_cog, concurrent_processing_backend,
                           dask_scheduler, window_scales, resume_from_outputs):
    from .match import Match

    for name, value, minimum in [('reference_index', reference_index, 1),
                                 ('max_samples', max_samples, 2),
                                 ('max_iterations', max_iterations, 1)]:
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if calculation_dtype not in ('float32', 'float64'):
        raise ValueError('calculation_dtype must be float32 or float64')
    if resume_from_outputs not in ('no', 'yes', 'validate'):
        raise ValueError('resume_from_outputs must be no, yes or validate')
    Universal._validate(window_scales=window_scales)
    _print_step_start(step_name)
    setup = Match._setup_images(input_images=input_images, output_images=output_images,
                                default_output_pattern=pattern, calculation_dtype=calculation_dtype,
                                output_dtype=output_dtype, vector_mask=vector_mask, debug_logs=debug_logs,
                                custom_nodata_value=custom_nodata_value, cache=cache, image_threads=image_threads,
                                io_threads=io_threads, tile_threads=tile_threads, window_size=window_size,
                                save_as_cog=save_as_cog, concurrent_processing_backend=concurrent_processing_backend,
                                dask_scheduler=dask_scheduler)
    paths, outputs = setup['input_image_paths'], setup['output_image_paths']
    if gdal.GetDataTypeByName(setup['output_dtype']) == gdal.GDT_Unknown:
        raise ValueError(f"Invalid GDAL output dtype {setup['output_dtype']!r}")
    if reference_index > len(paths):
        raise ValueError('reference_index exceeds the number of input images')
    sources = {Path(p).resolve() for p in paths}
    finals = {Path(p).resolve() for p in outputs}
    if len(paths) != len(outputs) or len(finals) != len(paths) or sources & finals:
        raise ValueError('Each input needs a unique output path separate from every input')
    postfix, _ = current_output_context()
    reserved = sources | finals
    if postfix and any(p.with_stem(p.stem+postfix) in reserved for p in finals):
        raise ValueError('Writing filenames collide with input or output paths')
    reusable = _resolve_reusable_output_paths(outputs, resume_mode=resume_from_outputs,
                                              debug_logs=debug_logs, step_name=step_name)
    pending = [i for i, path in enumerate(outputs) if path not in reusable]
    return setup, paths, outputs, pending


@reports_progress(worker_progress=True)
@uses_executor
@uses_writing_postfix
@uses_compression
def hm_mog(
    input_images: Universal.SearchFolderOrListFiles,
    output_images: Universal.CreateInFolderOrListFiles,
    *,
    reference_index: int = 1,
    max_samples: int = 65536,
    min_overlap_area: float = 0.0,
    max_iterations: int = 10,
    lookup_mode: Literal['integer'] = 'integer',
    target_mode: Literal['reference', 'joint'] = 'reference',
    joint_identity_weight: float = 0.01,
    spatial_block_size: float | None = None,
    analysis_resolution: float | None = None,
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
    """Match registered overlapping scenes with the HM-RRN-MoG model (arXiv:2111.12406).

    Reference mode builds a largest-overlap spanning tree rooted at the one-based
    reference_index and composes its transfers toward that image. Joint mode
    uses integer-DN latent-change weights on every overlapping pair. It fits one
    whole-image curve per scene and band, weighting proximity to each scene's
    original radiometry with joint_identity_weight. Each connected component
    finds its own common scale. Scenes without usable overlaps pass through.

    min_overlap_area sets the pairwise cutoff in squared CRS units.
    max_samples bounds candidate pixel pairs per overlap. Small overlaps use
    every pixel; larger overlaps use distributed windows.
    Only jointly valid pixels in every band enter the two-component diagonal
    Gaussian fit. max_iterations limits the weighted histogram updates.
    Fitting uses the upstream HM-MoG integer-DN model in double precision and
    stops after the first likelihood decrease, subject to max_iterations.
    Input samples must have integer values.
    Reference lookups clamp outside their fitted range. Joint lookups apply the
    nearest fitted adjustment to out-of-range intensities, preserving their contrast.
    With spatial_block_size, joint mode reuses the same stable overlap weights
    near centers spaced by that distance in the projected CRS. It interpolates
    the local adjustments and falls back to the whole-scene curves where nearby
    support is weak.
    analysis_resolution sets the pixel size in projected CRS units for a grid
    of averaged pixels used for fitting. Outputs keep their native grid. This
    option requires integer rasters, with averages quantized to the input dtype.

    The shared input/output, masking, compression, reuse, overviews, progress
    and execution parameters follow the other Match functions. Input rasters
    must use the same CRS and corresponding spectral bands, in the same order.
    """
    if lookup_mode != 'integer':
        raise ValueError('HM-MoG supports lookup_mode="integer"')
    if target_mode not in ('reference', 'joint'):
        raise ValueError('target_mode must be reference or joint')
    if (isinstance(min_overlap_area, bool) or not isinstance(min_overlap_area, (int, float))
            or not math.isfinite(min_overlap_area) or min_overlap_area < 0):
        raise ValueError('min_overlap_area must be a finite nonnegative area in squared CRS units')
    if target_mode == 'joint':
        if (isinstance(joint_identity_weight, bool) or not isinstance(joint_identity_weight, (int, float))
                or not math.isfinite(joint_identity_weight) or joint_identity_weight <= 0):
            raise ValueError('joint_identity_weight must be a finite positive number')
    for name, distance in [('spatial_block_size', spatial_block_size),
                           ('analysis_resolution', analysis_resolution)]:
        if distance is None:
            continue
        if (isinstance(distance, bool) or not isinstance(distance, (int, float))
                or not math.isfinite(distance) or distance <= 0):
            raise ValueError(f'{name} must be a finite positive distance')
        if target_mode != 'joint':
            raise ValueError(f'{name} requires joint consensus matching')
    anchor = reference_index if target_mode == 'reference' else 1
    setup, paths, outputs, pending = _setup_histogram_match(
        'hm_mog', '$_HM_MoG.tif', input_images, output_images, anchor, max_samples,
        max_iterations, calculation_dtype, output_dtype, vector_mask, debug_logs, custom_nodata_value,
        cache, image_threads, io_threads, tile_threads, window_size, save_as_cog,
        concurrent_processing_backend, dask_scheduler, window_scales, resume_from_outputs)
    if not pending:
        return outputs
    if spatial_block_size is not None or analysis_resolution is not None:
        for path in paths:
            with gdal.Open(path) as raster:
                crs = raster.GetSpatialRef()
                if crs is None or not crs.IsProjected():
                    raise ValueError('Spatial or resampled fitting requires a projected raster CRS')
    footprints = load_footprints(input_footprints, paths)
    shapes = [box(*_get_gdal_bounds(p)) for p in paths]
    for i, p in enumerate(paths):
        if p in footprints:
            shapes[i] = shapes[i].intersection(from_wkb(footprints[p]))
    if target_mode == 'joint':
        # Sort by path to keep sampling on the same grid when callers reorder inputs.
        candidates = STRtree(shapes).query(shapes, predicate='intersects').T
        edges = sorted(((i, j) for i, j in candidates if paths[i] < paths[j]),
                       key=lambda edge: (paths[edge[0]], paths[edge[1]]))
        edges = [(i, j, shapes[i].intersection(shapes[j])) for i, j in edges]
        edges = [(i, j, region) for i, j, region in edges if region.area > 0 and region.area >= min_overlap_area]
    else:
        needed = set(pending)
        edges = []
        for parent, child in reversed(_overlap_tree(shapes, anchor-1, min_overlap_area)):
            if child in needed:
                edges.append((parent, child, shapes[child].intersection(shapes[parent])))
                needed.add(parent)
        edges.reverse()
    pool = dict(parallel=setup['image_threads_on'], workers=setup['image_thread_workers'],
                backend='process', concurrent_processing_backend=concurrent_processing_backend,
                dask_scheduler=dask_scheduler)
    with ExitStack() as stack:
        analysis_paths = list(paths)
        if analysis_resolution is not None and edges:
            _print_step_start('hm_mog prepare analysis rasters')
            # Output storage is also visible to distributed workers.
            output_directory = Path(outputs[0]).resolve().parent
            output_directory.mkdir(parents=True, exist_ok=True)
            directory = Path(stack.enter_context(
                tempfile.TemporaryDirectory(prefix='.hm-mog-analysis-', dir=output_directory)
            ))
            needed = sorted({i for parent, child, _ in edges for i in (parent, child)})
            for i in needed:
                analysis_paths[i] = str(directory / str(i) / Path(paths[i]).name)
            prep_jobs = [(paths[i], analysis_paths[i], analysis_resolution, setup['nodata_val'],
                          setup['tile_thread_workers'] if setup['tile_thread_on'] else 1)
                         for i in needed]
            _run_image_tasks(_prepare_analysis_raster, prep_jobs,
                             input_paths=[paths[i] for i in needed],
                             output_paths=[analysis_paths[i] for i in needed], **pool)
            # GDAL can trim empty margins from the aligned grid.
            analysis_bounds = {i: box(*_get_gdal_bounds(analysis_paths[i])) for i in needed}
            edges = [(p, c, region.intersection(analysis_bounds[p]).intersection(analysis_bounds[c]))
                     for p, c, region in edges]
            edges = [(p, c, region) for p, c, region in edges
                     if region.area > 0 and region.area >= min_overlap_area]
        _print_step_start('hm_mog fit overlaps')
        # Float64 preserves integer DNs during GDAL reads, including values above 2**24.
        pair_args = [(analysis_paths[c], analysis_paths[p], region.wkb, max_samples,
                      max_iterations, 'float64', vector_mask, setup['nodata_val'], lookup_mode,
                      target_mode, spatial_block_size is not None) for p, c, region in edges]
        models = _run_image_tasks(_fit_pair, pair_args,
                                  input_paths=[(paths[c], paths[p]) for p, c, _ in edges],
                                  output_paths=[None]*len(edges), **pool) if edges else []
    spatial = {}
    if target_mode == 'joint':
        fitted = [(child, parent, model)
                  for (parent, child, _), model in zip(edges, models) if model is not None]
        pairs = [(child, parent, *model[:2]) for child, parent, model in fitted]
        _report_image_result('Joint overlaps', len(pairs))
        transfers = joint_curves(pairs, joint_identity_weight)
        if spatial_block_size is not None:
            spatial = fit_spatial_blocks(
                [(child, parent, model[2]) for child, parent, model in fitted],
                spatial_block_size, max_samples, joint_identity_weight,
            )
            _report_image_result('Spatial lookup blocks', sum(map(len, spatial.values())))
    else:
        transfers = {}
        for (parent, child, _), curves in zip(edges, models):
            if parent in transfers:
                curves = [(x, np.interp(y, px, py)) for (x, y), (px, py) in zip(curves, transfers[parent])]
            transfers[child] = curves
    _print_step_start('hm_mog apply transfers')
    jobs = [(paths[i], outputs[i], transfers.get(i), setup['output_dtype'], setup['nodata_val'],
             window_size, save_as_cog, window_scales if build_overviews else None,
             setup['tile_thread_on'], setup['tile_thread_workers'], debug_logs, target_mode == 'joint',
             (spatial_block_size, spatial[i]) if i in spatial else None)
            for i in pending]
    _run_image_tasks(_write_image, jobs, input_paths=[j[0] for j in jobs],
                     output_paths=[j[1] for j in jobs], **pool)
    return outputs
