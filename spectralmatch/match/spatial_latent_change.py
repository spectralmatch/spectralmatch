"""Full-spectrum normalization using latent stability and native sample windows."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np
from osgeo import gdal, ogr
from shapely import STRtree, box, from_wkb, intersects_xy, union_all

from ..footprint_reads import load_footprints
from ..types_and_validation import Universal
from ..utils import _resolve_cutline_options
from ..utils_compression import uses_compression
from ..utils_logging import _print_step_start, _report_image_result
from ..utils_multiprocessing import _run_image_tasks, uses_executor
from ..utils_output import uses_writing_postfix
from ..utils_progress import reports_progress
from ._profile_model import SPECTRAL_TAPER, SPATIAL_TAPER, taper_knots
from ._profile_tuning import configure_tuning, fit_selected_profiles
from ._profile_write import write_profile_image
from .hm_mog import _sample_windows, _setup_histogram_match
from .native_window_sampling import parse_sample_window_size, sample_windows, validate_common_crs


def _sampling_mask(vector_mask, path, srs, bounds):
    mode, options = _resolve_cutline_options(vector_mask, Path(path).stem)
    if not options:
        return None
    with ogr.Open(options['cutlineDSName']) as vector:
        layer = vector.GetLayer(0)
        if 'cutlineWhere' in options and layer.SetAttributeFilter(options['cutlineWhere']) != 0:
            raise ValueError(f'Could not filter vector_mask for {path}')
        cutline_crs = layer.GetSpatialRef()
        if cutline_crs is None:
            raise ValueError('vector_mask must have a coordinate reference system')
        geometries = [feature.GetGeometryRef().ExportToWkb()
                      for feature in layer if feature.GetGeometryRef() is not None]
        if not cutline_crs.IsSame(srs):
            from geopandas import GeoSeries
            series = GeoSeries.from_wkb([bytes(wkb) for wkb in geometries], crs=cutline_crs.ExportToWkt())
            cutline = union_all(series.to_crs(srs.ExportToWkt()).values)
        else:
            cutline = union_all(from_wkb([bytes(wkb) for wkb in geometries]))
    return bounds.intersection(cutline) if mode == 'include' else bounds.difference(cutline)


def _source_layout(paths, footprints, vector_mask):
    shapes, spacings, pixel_widths, masks = [], [], [], []
    with gdal.Open(paths[0]) as reference:
        for path in paths:
            with gdal.Open(path) as dataset:
                validate_common_crs(reference, dataset)
                x, dx, _, y, _, dy = dataset.GetGeoTransform()
                bounds = box(x, y + dy * dataset.RasterYSize, x + dx * dataset.RasterXSize, y)
                shape = bounds.intersection(from_wkb(footprints[path])) if path in footprints else bounds
                mask = _sampling_mask(vector_mask, path, dataset.GetSpatialRef(), bounds)
                shapes.append(shape if mask is None else shape.intersection(mask))
                spacings.append(min(dx, -dy))
                pixel_widths.append(max(dx, -dy))
                masks.append(None if mask is None else mask.wkb)
    return shapes, spacings, pixel_widths, masks


def _overlap_coordinates(region, max_samples, sample_spacing, native_spacing):
    left, bottom, right, top = region.bounds
    dx, dy = right - left, top - bottom
    # Thin or small overlaps use a denser grid so the routine can still
    # collect pairs from narrow shared strips.
    default = min(sample_spacing, math.sqrt(region.area / min(48, max_samples)), min(dx, dy) / 2)
    spacing = min(sample_spacing, max(native_spacing, default))
    width, height = max(1, math.ceil(dx / spacing)), max(1, math.ceil(dy / spacing))
    tx, ty = dx / width, dy / height
    transform = (left, tx, 0, top, 0, -ty)
    points = []
    for x, y, w, h in _sample_windows(width, height, max_samples, region, transform):
        xs = left + (x + np.arange(w) + .5) * tx
        ys = top - (y + np.arange(h) + .5) * ty
        rows, cols = np.nonzero(intersects_xy(region, xs[None, :], ys[:, None]))
        if len(cols):
            points.append(np.column_stack((xs[cols], ys[rows])))
    if points:
        return np.concatenate(points)
    return np.empty((0, 2), dtype=np.float64)


def _sample_scene(path, coordinates, sample_widths, nodata, mask):
    with gdal.Open(path) as dataset:
        values = sample_windows(dataset, coordinates, sample_widths, nodata=nodata,
                                geometry=None if mask is None else from_wkb(mask))
    _report_image_result('Sampled locations', len(coordinates))
    return values


def _sample_overlaps(paths, shapes, spacings, masks, sample_widths,
                     sample_spacing, max_samples, min_overlap_area, nodata, pool):
    tree = STRtree(shapes)
    candidates = tree.query(shapes, predicate='intersects').T
    ordered = sorted(((int(i), int(j)) for i, j in candidates if paths[i] < paths[j]),
                     key=lambda pair: (paths[pair[0]], paths[pair[1]]))
    requests = [[] for _ in paths]
    offsets = [0] * len(paths)
    pairs = []
    for i, j in ordered:
        region = shapes[i].intersection(shapes[j])
        if region.area <= 0 or region.area < min_overlap_area:
            continue
        xy = _overlap_coordinates(region, max_samples, sample_spacing, min(spacings[i], spacings[j]))
        if len(xy) < 2:
            continue
        spans = []
        for index in (i, j):
            requests[index].append(xy)
            spans.append(slice(offsets[index], offsets[index] + len(xy)))
            offsets[index] += len(xy)
        pairs.append((i, j, xy, *spans))

    active = [i for i, locations in enumerate(requests) if locations]
    if not active:
        return {width: [] for width in sample_widths}
    parsed_widths = [parse_sample_window_size(width) for width in sample_widths]
    jobs = [(paths[i], np.concatenate(requests[i]), parsed_widths, nodata, masks[i]) for i in active]
    results = _run_image_tasks(_sample_scene, jobs, input_paths=[paths[i] for i in active],
                              output_paths=[None] * len(jobs), **pool)
    samples = dict(zip(active, results))
    return {width: [dict(i=i, j=j, xy=xy, raw_left=samples[i][k, left], raw_right=samples[j][k, right])
                    for i, j, xy, left, right in pairs] for k, width in enumerate(sample_widths)}


def _write_tuning_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', suffix='.json', dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _positive_distance(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero)):
        qualifier = 'nonnegative' if allow_zero else 'positive'
        raise ValueError(f'{name} must be a finite {qualifier} number in projected CRS units')


@reports_progress(worker_progress=True)
@uses_executor
@uses_writing_postfix
@uses_compression
def spatial_latent_change(
    input_images: Universal.SearchFolderOrListFiles,
    output_images: Universal.CreateInFolderOrListFiles,
    *,
    sample_window_size: str = '10crs',
    sample_spacing: float = 10.,
    spatial_grid_spacing: float | Literal['auto'] = 500.,
    spatial_window_radius: float | Literal['auto'] = 750.,
    spatial_taper: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
    spectral_taper: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
    max_samples: int = 65536,
    min_overlap_area: float = 0.,
    max_iterations: int = 50,
    joint_identity_weight: float | Literal['auto'] = .01,
    scene_strength: float | str = 1.,
    local_strength: float | str = 1.,
    spatial_strength: float | str = 1.,
    spectral_strength: float | str = 1.,
    support_strength: float | str = 1.,
    auto_options: dict | None = None,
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
    """Normalize full spectra on the original grids using stable overlap pairs.

    sample_window_size defines the side of an averaging window. '10crs' uses
    ten projected CRS units on both sources. '10px' uses ten rows and ten
    columns on each source's own raster grid. '1px' and a subpixel CRS width
    use the nearest original pixel. Only pixels valid in every band contribute.
    sample_spacing is the nominal spacing between paired locations in CRS
    units. It is independent of window size, with denser sampling for small
    or narrow overlaps. max_samples limits sampled locations per overlap.
    min_overlap_area is in squared CRS units.

    The bidirectional latent stability probability weights each overlap pair.
    A scene model learns toward paired midpoints with a robust Huber loss.
    joint_identity_weight penalizes departures from original values. Local
    models fit remaining scene differences in windows of spatial_window_radius
    on a grid of spatial_grid_spacing, both in CRS units. Each valid native
    pixel uses all its bands. The local contribution decays with projected
    distance and full-spectrum similarity and fades to the scene model where
    evidence is weak. The two tapers are (distance, weight) knots, interpolated
    linearly and constant outside their endpoints. Spectral distance is
    standardized full-band RMS. Scenes without usable pairs pass through.

    scene_strength and local_strength scale the two corrections independently.
    spatial_strength, spectral_strength, and support_strength scale how strongly
    the corresponding evidence gates the local correction. A strength of zero
    turns off its effect and one applies it at full strength. Strengths accept a
    fraction, percentage string, or 'auto'. The window size, grid spacing, local
    radius, and identity weight also accept 'auto'. Auto selects settings by
    minimizing all-band absolute mismatch at geographically reserved native
    sites, before fitting the selected profile and writing the outputs.
    auto_options can specify validation_fraction, validation_block_size,
    validation_guard, max_validation_samples, seed, max_candidates,
    strength_steps, candidate lists, and an optional report_path.
    """
    parameters, strengths, options, widths = configure_tuning(
        dict(sample_window_size=sample_window_size, grid_spacing=spatial_grid_spacing,
             window_radius=spatial_window_radius, identity_weight=joint_identity_weight),
        dict(scene_strength=scene_strength, local_strength=local_strength, spatial_strength=spatial_strength,
             spectral_strength=spectral_strength, support_strength=support_strength), auto_options,
    )
    _positive_distance(sample_spacing, 'sample_spacing')
    _positive_distance(min_overlap_area, 'min_overlap_area', allow_zero=True)
    distance_taper = taper_knots(SPATIAL_TAPER if spatial_taper is None else spatial_taper, 'spatial_taper')
    profile_taper = taper_knots(SPECTRAL_TAPER if spectral_taper is None else spectral_taper, 'spectral_taper')
    setup, paths, outputs, pending = _setup_histogram_match(
        'spatial_latent_change', '$_SpatialLatentChange.tif', input_images, output_images, 1,
        max_samples, max_iterations, calculation_dtype, output_dtype, vector_mask, debug_logs,
        custom_nodata_value, cache, image_threads, io_threads, tile_threads, window_size, save_as_cog,
        concurrent_processing_backend, dask_scheduler, window_scales, resume_from_outputs,
    )
    if not pending:
        return outputs
    report_path = Path(options['report_path']).resolve() if options and options['report_path'] else None
    if report_path is not None and report_path in {Path(path).resolve() for path in (*paths, *outputs)}:
        raise ValueError('The tuning report must use a separate path from all rasters')
    footprints = load_footprints(input_footprints, paths)
    shapes, spacings, pixel_widths, masks = _source_layout(paths, footprints, vector_mask)
    if options is not None:
        largest_pixel = max(pixel_widths)
        half_width = max(size * (largest_pixel if unit == 'px' else 1.) / 2
                         for size, unit in map(parse_sample_window_size, widths))
        options['validation_guard'] = max(options['validation_guard'], half_width + largest_pixel)
    pool = dict(parallel=setup['image_threads_on'], workers=setup['image_thread_workers'],
                backend='process', concurrent_processing_backend=concurrent_processing_backend,
                dask_scheduler=dask_scheduler)
    _print_step_start('spatial_latent_change sample overlaps')
    pairs = _sample_overlaps(paths, shapes, spacings, masks, widths, sample_spacing,
                             max_samples, min_overlap_area, setup['nodata_val'], pool)
    _print_step_start('spatial_latent_change fit spectral profiles')
    _, models, report = fit_selected_profiles(
        pairs, len(paths), parameters=parameters, controls=strengths, options=options,
        spatial_taper=distance_taper, spectral_taper=profile_taper,
        latent_iterations=max_iterations, workers=setup['image_thread_workers'] or 1,
        calculation_dtype=calculation_dtype,
    )
    _report_image_result('Usable overlaps', len(report['fit']['per_pair']))
    _report_image_result('Local spectral profiles', sum(len(model.support) for model in models.values()))
    if options:
        _report_image_result('Selected profile settings', str(report['parameters']))
        _report_image_result('Selected strengths', str(report['strengths']))
        if report_path is not None:
            _write_tuning_report(report, report_path)
    _print_step_start('spatial_latent_change apply profiles')
    jobs = [(paths[i], outputs[i], models.get(i), setup['output_dtype'], setup['nodata_val'],
             window_size, save_as_cog, window_scales if build_overviews else None,
             setup['tile_thread_on'], setup['tile_thread_workers'], debug_logs) for i in pending]
    _run_image_tasks(write_profile_image, jobs, input_paths=[args[0] for args in jobs],
                     output_paths=[args[1] for args in jobs], **pool)
    return outputs
