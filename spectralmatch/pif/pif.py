from spectralmatch.utils_compression import uses_compression, raster_creation_options
from spectralmatch.utils_multiprocessing import uses_executor
from .mask_windows import seed_mask, sample_mask
from ..utils_progress import gdal_progress
from ..utils_progress import reports_progress
import os
import tempfile
from typing import Literal
from html import escape

import numpy as np
from osgeo import gdal

from ..utils_logging import _print_step_start, _report_image_result, _print_line

from ..joint_coregistration.joint_coregistration import _coregister_overlap, _prepare_overlap_alignment, _drop_duplicate_point_pairs, _load_ties
from ..handlers import _check_raster_requirements, _resolve_nodata_value, _resolve_paths, _resolve_optional_load_path
from ..match.global_regression import _solve_pif_global_model
from ..types_and_validation import Universal, JointCoregistration
from ..overlap_sampling import InsufficientTieSamples
from ..overlap_windows import _reference_overlap_window
from ..utils import _get_gdal_bounds, _set_gdal_cache, _set_gdal_workers
from ..utils_multiprocessing import _run_image_tasks, _get_executor, _resolve_parallel_config


class Pif:
    """Utilities for deriving radiometric adjustment parameters from PIF statistics."""

    @staticmethod
    @reports_progress(worker_progress=True)
    @uses_executor
    @uses_compression
    def flood_from_match_points(
        input_images: Universal.SearchFolderOrListFiles,
        *,
        input_footprints: str | list[str] | None = None,
        input_image_names: list[str] | None = None,
        included_names: list[str] | None = None,
        overlapping_pairs: tuple[tuple[str, str], ...] | None = None,
        calculation_dtype: Universal.CalculationDtype = "float32",
        custom_nodata_value: Universal.CustomNodataValue = None,
        red_band_index: int | None = None,
        nir_band_index: int | None = None,
        vegetation_threshold: float = 0.2,
        inz_threshold: float = 0.25,
        region_radius: int = 5,
        max_samples: int | None = 1000,
        min_samples: int | None = 10,
        skip_overlap_when_not_enough_matches: bool = True,
        custom_mean_factor: float = 1.0,
        custom_std_factor: float = 1.0,
        feature_method: Literal["orb"] = "orb",
        load_ties: str | None = None,
        stats_scope: Literal["overlap", "matched_windows"] = "overlap",
        coregister: bool = False,
        window_size: int = 257,
        estimate_stats: bool = True,
        tie_sampling_method: Literal["grid", "overlap_spread"] = "overlap_spread",
        tie_max_samples: int | str = "500crs",
        tie_min_samples: int | str = "1000crs",
        tie_max_attempts: int | None = None,
        tie_grid_spacing: float = 500.0,
        tie_search_radius: str = "128px",
        tie_orb_max_features: int = 100,
        tie_max_matches_per_window: int | None = 1,
        tie_maximum_displacement: float | None = None,
        tie_ransac_reprojection_threshold: float | None = None,
        _return_statistics: bool = False,
        cache: Universal.Cache = None,
        image_threads: Universal.Threads = None,
        io_threads: Universal.Threads = None,
        tile_threads: Universal.Threads = None,
        concurrent_processing_backend: Universal.ConcurrentProcessingBackend = "process_pool",
        dask_scheduler: Universal.DaskScheduler = None,
        save_inz: str | None = None,
        debug_logs: Universal.DebugLogs = False,
        executor=None,
        compression: bool = True,
    ) -> np.ndarray:
        """
        Generate correction parameters using PIFs flooded from matched points.

        Use matched points as seeds, remove vegetation-sensitive areas, identify stable pixels with an integrated normalized Z-score, grow PIF regions, and fit per-band linear radiometric corrections.

        Args:
            input_footprints: Optional exact valid-data vector file(s); None keeps existing reads. Uses image IDs, including later processing suffixes.
            input_images: Folder, raster glob, or list[str] of raster paths sharing a CRS, band count, and NoData value.
            input_image_names: list[str] matching input order; None uses extension-free basenames.
            included_names: list[str] of names contributing to the model; None includes all images.
            overlapping_pairs: tuple of (name_i, name_j) tuples; None calculates overlapping pairs.
            calculation_dtype: NumPy dtype name for statistics; default 'float32'.
            custom_nodata_value: Numeric NoData override or None to use the input value.
            red_band_index: One-based red-band index or None to disable NDVI filtering.
            nir_band_index: One-based NIR-band index or None to disable NDVI filtering.
            vegetation_threshold: Numeric NDVI cutoff for vegetation removal; default 0.2.
            inz_threshold: Numeric integrated normalized Z-score cutoff; default 0.25.
            region_radius: Integer PIF seed-growth radius in pixels; default 5.
            max_samples: Positive int maximum sampled PIF pixels or None for all; default 1000.
            min_samples: Positive int required PIF pixels or None to disable the minimum; default 10.
            skip_overlap_when_not_enough_matches: bool, default True; warn and drop only pairs with fewer than three usable ties or insufficient selected PIF samples. Other errors still raise.
            custom_mean_factor: Numeric mean-constraint weight; default 1.0.
            custom_std_factor: Numeric standard-deviation-constraint weight; default 1.0.
            feature_method: 'orb', currently the only feature matcher.
            load_ties: str path to joint_coregistration selected-point JSON or None; basenames and original pixel grids must match; existing files require at least three usable points per processed pair; a missing file warns and uses normal feature detection.
            coregister: bool, default False. Enable temporary fixed-reference translation and regularized local alignment before PIF statistics. False keeps existing alignment; seed matching still runs.
            stats_scope: 'overlap' (default) uses the whole valid overlap for difference statistics;
                'matched_windows' warps only bounded matched windows and pools their difference statistics.
            window_size: Positive odd window side length in overlap pixels; default 257.
                In matched_windows mode, seed regions are clipped at each window boundary.
            estimate_stats: Use GDAL approximate (True) or exact (False) mean/std throughout.
            tie_sampling_method: 'overlap_spread' places centers in shared valid pixels by largest-area subdivision; 'grid' uses tie_grid_spacing.
            tie_max_samples: Accepted matched-pair goal for overlap_spread; positive integer, count string (e.g. 1cnt), or density, default '500crs' (one pair per 500 x 500 square CRS units).
            tie_min_samples: Required accepted matched pairs for overlap_spread, default '1000crs'; PIF extraction always needs at least three ties. These are separate from stable PIF pixel limits.
            tie_max_attempts: Maximum search centers for overlap_spread; None uses max(100, 10 * resolved tie_max_samples). Exhaustion succeeds only if the minimum was met.
            tie_grid_spacing: Search spacing in CRS units for grid only; default 500.
            tie_search_radius: Search window half-width, e.g. '128px'; same as joint_coregistration.
            tie_orb_max_features: ORB features per search window; default 100.
            tie_max_matches_per_window: Selected inliers per window; default 1, None keeps all.
            tie_maximum_displacement: Maximum tie displacement in CRS units or None.
            tie_ransac_reprojection_threshold: RANSAC threshold in CRS units or None for three pixels.
            _return_statistics: Internal integration flag; also return overlap and anchor statistics.
            cache: GDAL cache size in GB or None to retain the current setting.
            image_threads: Positive int pair-worker count, 'cpu', or None for serial execution.
            io_threads: Positive int GDAL I/O worker count, 'cpu', or None for its default.
            tile_threads: Positive int tile-worker count, 'cpu', or None for serial execution.
            concurrent_processing_backend: 'process_pool' or 'dask' for an existing cluster.
            dask_scheduler: ('file', scheduler_json_path), ('address', 'tcp://host:port'), or None.
            save_inz: Output raster path or None; matched_windows diagnostics use packed-window coordinates;
                 for multiple pairs, use two '$' placeholders for sensed and reference basenames.
            debug_logs: bool, default False; print processing details.

        Returns:
            np.ndarray: Shape (num_bands, 2 * num_images, 1); each image has scale then offset, with corrected = scale * image + offset.
        """
        _print_step_start("flood_from_match_points")
        if not isinstance(coregister, bool):
            raise ValueError("coregister must be a bool.")
        if not isinstance(skip_overlap_when_not_enough_matches, bool):
            raise ValueError("skip_overlap_when_not_enough_matches must be a bool.")
        input_image_paths = _resolve_paths(
            "search",
            input_images,
            kwargs={"default_file_pattern": "*.tif"},
        )
        if not input_image_paths:
            raise ValueError("No input images found for flood_from_match_points.")
        if load_ties is not None and not isinstance(load_ties, str):
            raise ValueError("load_ties must be a string or None.")
        if stats_scope not in {"overlap", "matched_windows"}:
            raise ValueError("stats_scope must be 'overlap' or 'matched_windows'.")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 3 or window_size % 2 != 1:
            raise ValueError("window_size must be an odd integer >= 3.")
        if not isinstance(estimate_stats, bool):
            raise ValueError("estimate_stats must be a bool.")
        tie_options = dict(
            tie_sampling_method=tie_sampling_method,
            tie_max_samples=tie_max_samples, tie_min_samples=tie_min_samples,
            tie_max_attempts=tie_max_attempts,
            tie_grid_spacing=tie_grid_spacing, tie_search_radius=tie_search_radius,
            tie_orb_max_features=tie_orb_max_features,
            tie_max_matches_per_window=tie_max_matches_per_window,
            tie_maximum_displacement=tie_maximum_displacement,
            tie_ransac_reprojection_threshold=tie_ransac_reprojection_threshold,
        )
        from inspect import signature
        from ..joint_coregistration.joint_coregistration import joint_coregistration
        defaults = signature(joint_coregistration).parameters
        JointCoregistration._validate(**{
            name: tie_options.get(name, defaults[name].default)
            for name in signature(JointCoregistration._validate).parameters
        })
        Universal._validate(
            image_threads=image_threads,
            io_threads=io_threads,
            tile_threads=tile_threads,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler,
        )

        _check_raster_requirements(
            input_image_paths,
            debug_logs,
            check_geotransform=True,
            check_crs=True,
            check_bands=True,
            check_nodata=True,
        )

        if input_image_names is None:
            input_image_names = _resolve_paths("name", input_image_paths)
        if included_names is None:
            included_names = list(input_image_names)

        load_ties = _resolve_optional_load_path(load_ties, "load_ties")
        loaded_ties = _load_ties(load_ties) if load_ties else {}

        _set_gdal_cache(cache, debug_logs)
        _set_gdal_workers(io_threads, debug_logs)
        image_backend = "thread"
        image_threads_on, image_thread_workers = _resolve_parallel_config(
            image_threads, concurrent_processing_backend, dask_scheduler
        )

        nodata_value = _resolve_nodata_value(input_image_paths[0], custom_nodata_value)
        first_ds = gdal.Open(input_image_paths[0], gdal.GA_ReadOnly)
        num_bands = first_ds.RasterCount
        first_ds = None

        image_path_pairs = dict(zip(input_image_names, input_image_paths))
        if overlapping_pairs is None:
            bounds = {
                name: _get_gdal_bounds(path)
                for name, path in image_path_pairs.items()
            }
            overlapping_pairs = _find_overlaps(bounds)
        from ..footprint_reads import load_footprints, footprint_pairs
        footprints = load_footprints(input_footprints, input_image_paths)
        overlapping_pairs = footprint_pairs(overlapping_pairs, image_path_pairs, footprints)
        if debug_logs and load_ties:
            current_pairs = {tuple(sorted(pair)) for pair in overlapping_pairs}
            print(
                "Loaded tie-point pairs matching PIF overlaps: "
                f"{len(current_pairs & set(loaded_ties))}/{len(current_pairs)}"
            )

        all_overlap_stats = {}
        all_whole_stats = {}
        parallel_args = []
        for pair_index, (name_i, name_j) in enumerate(overlapping_pairs):
            if name_i not in image_path_pairs or name_j not in image_path_pairs:
                continue
            if name_i not in included_names and name_j not in included_names:
                continue
            source_ties = _loaded_points_for_pair(loaded_ties, name_i, name_j)
            if load_ties and source_ties is None:
                raise ValueError(
                    f"Loaded tie-point JSON is missing overlap pair: {name_i} <-> {name_j}."
                )
            if load_ties and len(source_ties) < 3 and tie_sampling_method != "overlap_spread":
                _insufficient_pair_result(
                    f"Loaded tie-point pair {name_i} <-> {name_j} must contain at least 3 points.",
                    skip_overlap_when_not_enough_matches,
                )
                continue
            parallel_args.append(
                (
                    image_path_pairs[name_i],
                    image_path_pairs[name_j],
                    name_i,
                    name_j,
                    num_bands,
                    nodata_value,
                    calculation_dtype,
                    red_band_index,
                    nir_band_index,
                    vegetation_threshold,
                    inz_threshold,
                    region_radius,
                    max_samples,
                    min_samples,
                    feature_method,
                    source_ties,
                    cache,
                    io_threads,
                    tile_threads,
                    _resolve_pair_output_path(save_inz, name_j, name_i, pair_index, len(overlapping_pairs)),
                    debug_logs,
                    stats_scope,
                    window_size,
                    estimate_stats,
                    tie_options,
                    skip_overlap_when_not_enough_matches,
                    (footprints.get(image_path_pairs[name_i]), footprints.get(image_path_pairs[name_j])),
                    coregister,
                )
            )

        pair_results = _run_image_tasks(
            _calculate_pair_pif_stats, parallel_args,
            input_paths=[(arg[0], arg[1]) for arg in parallel_args], output_paths=[arg[19] for arg in parallel_args],
            parallel=image_threads_on, backend=image_backend, workers=image_thread_workers,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler, executor_factory=_get_executor,
        )
        for pair_stats, whole_updates in pair_results:
            for outer, inner in pair_stats.items():
                all_overlap_stats.setdefault(outer, {}).update(inner)
            _merge_whole_stat_updates(all_whole_stats, whole_updates)

        # Only successful pairs may constrain the model, including in saved statistics.
        overlapping_pairs = tuple(
            (i, j) for i, j in overlapping_pairs
            if j in all_overlap_stats.get(i, {})
        )
        parameters = _solve_pif_global_model(
            num_bands=num_bands,
            all_image_names=input_image_names,
            included_names=included_names,
            all_overlap_stats=all_overlap_stats,
            all_whole_stats=all_whole_stats,
            custom_mean_factor=custom_mean_factor,
            custom_std_factor=custom_std_factor,
            overlapping_pairs=overlapping_pairs,
            debug_logs=debug_logs,
        )
        # Empty valid overlaps are skipped regardless of the insufficient-match
        # policy. Preserve images disconnected by either kind of skipped pair.
        matched_names = {name for pair in overlapping_pairs for name in pair}
        for index, name in enumerate(input_image_names):
            if name not in matched_names:
                parameters[:, 2 * index, 0] = 1.0
                parameters[:, 2 * index + 1, 0] = 0.0
        if _return_statistics:
            from ..match.global_regression import _finalize_pif_whole_stats
            whole_stats = _finalize_pif_whole_stats(all_whole_stats)
            for name in input_image_names:
                whole_stats.setdefault(name, {
                    band: {"mean": 0.0, "std": 0.0, "size": 0}
                    for band in range(num_bands)
                })
            return parameters, all_overlap_stats, whole_stats
        return parameters

def _resolve_pair_output_path(
    base_path: str | None,
    main_name: str,
    reference_name: str,
    pair_index: int,
    total_pairs: int,
) -> str | None:
    if not base_path:
        return None
    placeholder_count = base_path.count("$")
    if placeholder_count >= 2:
        resolved_path = base_path.replace("$", main_name, 1)
        resolved_path = resolved_path.replace("$", reference_name, 1)
        output_dir = os.path.dirname(resolved_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        return resolved_path
    if total_pairs == 1:
        return base_path
    root, ext = os.path.splitext(base_path)
    safe_main = main_name.replace(os.sep, "_")
    safe_reference = reference_name.replace(os.sep, "_")
    resolved_path = f"{root}_{pair_index:03d}_{safe_main}__{safe_reference}{ext or '.tif'}"
    output_dir = os.path.dirname(resolved_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    return resolved_path


def _find_overlaps(
    image_bounds_dict: dict[str, tuple[float, float, float, float]],
) -> tuple[tuple[str, str], ...]:
    overlaps = []
    keys = sorted(image_bounds_dict)
    for idx, name_i in enumerate(keys):
        minx_i, miny_i, maxx_i, maxy_i = image_bounds_dict[name_i]
        for name_j in keys[idx + 1:]:
            minx_j, miny_j, maxx_j, maxy_j = image_bounds_dict[name_j]
            if minx_i < maxx_j and maxx_i > minx_j and miny_i < maxy_j and maxy_i > miny_j:
                overlaps.append((name_i, name_j))
    return tuple(overlaps)


def _loaded_points_for_pair(loaded, name_i: str, name_j: str):
    pair = tuple(sorted((name_i, name_j)))
    points = loaded.get(pair)
    if points is None or pair == (name_i, name_j):
        return points
    return points[:, [2, 3, 0, 1]]


def _merge_whole_stat_updates(
    all_whole_stats: dict,
    updates: dict[str, dict[int, dict[str, float | int]]],
) -> None:
    for name, band_values in updates.items():
        all_whole_stats.setdefault(name, {})
        for band_index, stats in band_values.items():
            all_whole_stats[name].setdefault(band_index, [])
            all_whole_stats[name][band_index].append(stats)


def _source_ties_to_overlap_pairs(
    source_ties,
    reference_path,
    sensed_path,
    reference_overlap_path,
    sensed_overlap_path,
    valid_mask_path,
):
    if source_ties is None:
        return []
    points = np.asarray(source_ties, dtype=float)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("Loaded tie points must contain finite pixel-coordinate quadruples.")
    reference_grid = _raster_grid(reference_path)
    sensed_grid = _raster_grid(sensed_path)
    reference_overlap_grid = _raster_grid(reference_overlap_path)
    sensed_overlap_grid = _raster_grid(sensed_overlap_path)
    reference_inverse = gdal.InvGeoTransform(reference_overlap_grid[0])
    sensed_inverse = gdal.InvGeoTransform(sensed_overlap_grid[0])
    valid_mask = _read_mask(valid_mask_path) if valid_mask_path else None
    converted = []
    for ref_col, ref_row, sensed_col, sensed_row in points:
        if not _pixel_is_inside(ref_col, ref_row, reference_grid[1:]):
            continue
        if not _pixel_is_inside(sensed_col, sensed_row, sensed_grid[1:]):
            continue
        out_ref_row, out_ref_col = _pixel_between_grids(
            reference_grid[0], reference_inverse, ref_col, ref_row
        )
        out_sensed_row, out_sensed_col = _pixel_between_grids(
            sensed_grid[0], sensed_inverse, sensed_col, sensed_row
        )
        if not _pixel_is_inside(out_ref_col, out_ref_row, reference_overlap_grid[1:]):
            continue
        if not _pixel_is_inside(out_sensed_col, out_sensed_row, sensed_overlap_grid[1:]):
            continue
        if valid_mask is None or (valid_mask[out_ref_row, out_ref_col] and valid_mask[out_sensed_row, out_sensed_col]):
            converted.append((out_ref_row, out_ref_col, out_sensed_row, out_sensed_col))
    return converted


def _raster_grid(path):
    dataset = gdal.Open(path, gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Could not open raster for tie-point conversion: {path}")
    grid = (tuple(dataset.GetGeoTransform()), dataset.RasterXSize, dataset.RasterYSize)
    dataset = None
    return grid


def _pixel_between_grids(source_transform, destination_inverse, column, row):
    x, y = gdal.ApplyGeoTransform(source_transform, column + 0.5, row + 0.5)
    destination_column, destination_row = gdal.ApplyGeoTransform(destination_inverse, x, y)
    return int(round(destination_row - 0.5)), int(round(destination_column - 0.5))


def _pixel_is_inside(column, row, size):
    return 0 <= column < size[0] and 0 <= row < size[1]


def _insufficient_pair_result(message, skip):
    """Skip a known match/sample shortage, without catching unrelated failures."""
    if not skip:
        raise ValueError(message)
    _print_line(f"WARNING: Skipping overlap: {message}")
    return {}, {}


def _calculate_pair_pif_stats(
    reference_path: str,
    sensed_path: str,
    reference_name: str,
    sensed_name: str,
    num_bands: int,
    nodata_value,
    calculation_dtype: str,
    red_band_index: int | None,
    nir_band_index: int | None,
    vegetation_threshold: float,
    inz_threshold: float,
    region_radius: int,
    max_samples: int | None,
    min_samples: int | None,
    feature_method: str,
    source_ties: np.ndarray | None,
    cache,
    io_threads,
    tile_threads,
    save_inz_path: str | None,
    debug_logs: bool,
    stats_scope: str = "overlap",
    window_size: int = 257,
    estimate_stats: bool = True,
    tie_options: dict | None = None,
    skip_overlap_when_not_enough_matches: bool = True,
    footprints=None,
    coregister: bool = False,
) -> tuple[dict, dict[str, dict[int, dict[str, float | int]]]]:
    with tempfile.TemporaryDirectory(prefix="spectralmatch_pif_") as tmpdir:
        from ..footprint_reads import sparse_footprint_vrt
        reference_footprint, sensed_footprint = footprints or (None, None)
        # Internal views preserve the full pixel grid and original identifiers.
        reference_view = sparse_footprint_vrt(reference_path, reference_footprint, os.path.join(tmpdir, "reference_source.vrt"))
        sensed_view = sparse_footprint_vrt(sensed_path, sensed_footprint, os.path.join(tmpdir, "sensed_source.vrt"))
        overlap = _build_overlap_vrts(
            reference_view,
            sensed_view,
            tmpdir,
        )
        if overlap is None:
            _print_line(f"Skipping overlap {reference_name} <-> {sensed_name}: no shared extent or usable reference pixels.")
            return {}, {}
        ref_vrt, sensed_vrt, width, height, gt, projection = overlap

        options = tie_options or {}
        sampling_method = options.get("tie_sampling_method", "grid")
        if source_ties is None or sampling_method == "overlap_spread":
            from ..joint_coregistration.joint_coregistration import _read_image_info, _extract_pair_ties
            cached = source_ties
            if cached is not None and reference_name > sensed_name:
                cached = cached[:, [2, 3, 0, 1]]
            try:
                _, source_ties, _ = _extract_pair_ties(
                    _read_image_info(reference_name, reference_path, **({"footprint": reference_footprint} if reference_footprint is not None else {})),
                    _read_image_info(sensed_name, sensed_path, **({"footprint": sensed_footprint} if sensed_footprint is not None else {})), feature_method,
                    options.get("tie_maximum_displacement"), options.get("tie_ransac_reprojection_threshold"),
                    debug_logs, grid_spacing=options.get("tie_grid_spacing", 500.0),
                    search_radius=options.get("tie_search_radius", "128px"),
                    tie_orb_max_features=options.get("tie_orb_max_features", 100),
                    tie_max_matches_per_window=options.get("tie_max_matches_per_window", 1),
                    sampling_method=sampling_method,
                    max_samples=options.get("tie_max_samples", "500crs"),
                    min_samples=options.get("tie_min_samples", "1000crs"),
                    max_attempts=options.get("tie_max_attempts"), required_ties=3,
                    source_ties=cached,
                )
            except InsufficientTieSamples as error:
                return _insufficient_pair_result(str(error), skip_overlap_when_not_enough_matches)
            if source_ties is None:  # Pair has no shared valid pixels.
                return {}, {}
            # _extract_pair_ties returns canonical pixel coordinates.
            if reference_name > sensed_name:
                source_ties = source_ties[:, [2, 3, 0, 1]]
        point_pairs = _source_ties_to_overlap_pairs(
            source_ties, reference_path, sensed_path, ref_vrt, sensed_vrt, None,
        )
        # Conversion to the overlap grid can collapse distinct subpixel ties.
        # Apply the warp's uniqueness rule before deciding whether to skip this pair.
        point_pairs = _drop_duplicate_point_pairs(point_pairs)
        if len(point_pairs) < 3:
            return _insufficient_pair_result(
                f"Tie-point pair {reference_name} <-> {sensed_name} has fewer than "
                f"3 usable points after overlap validation and duplicate removal "
                f"({len(point_pairs)} remain).",
                skip_overlap_when_not_enough_matches,
            )
        seed_mask_override = None
        if stats_scope == "matched_windows":
            ref_vrt, corrected_sensed_path, width, height, gt, projection, seed_mask_override = _build_matched_window_stack(
                ref_vrt, sensed_vrt, point_pairs, num_bands, window_size, tmpdir, region_radius=region_radius, coregister=coregister,
                cache=cache, io_threads=io_threads, tile_threads=tile_threads, debug_logs=debug_logs,
            )
        elif coregister:
            corrected_sensed_path, point_pairs = _coregister_overlap(
                ref_vrt, sensed_vrt, os.path.join(tmpdir, "sensed_overlap_corrected.tif"),
                tie_pairs=point_pairs, feature_method=feature_method, sparse_output=True,
                cache=cache, io_threads=io_threads, tile_threads=tile_threads, debug_logs=debug_logs,
            )

        else:
            corrected_sensed_path = sensed_vrt

        corrected_valid_mask_path = _build_valid_mask_raster(
            ref_vrt,
            corrected_sensed_path,
            width,
            height,
            gt,
            projection,
            tmpdir,
            materialize=False,
        )
        # The reference is cropped without resampling, so its exact validity
        # footprint safely rules out empty mask blocks. The other side MUST use
        # the actual corrected raster/alpha, not its pre-warp footprint.
        corrected_valid_mask_path = sparse_footprint_vrt(
            corrected_valid_mask_path, reference_footprint,
            os.path.join(tmpdir, "valid_mask_sparse.vrt"),
        )
        seed_points = _reference_seed_points_from_pairs(point_pairs, height, width)
        seed_mask_path = seed_mask_override or _build_seed_mask_raster(
            seed_points,
            width,
            height,
            gt,
            projection,
            region_radius,
            tmpdir,
        )
        pif_mask_path, pif_count = _seed_pif_mask(
            ref_vrt, corrected_sensed_path, corrected_valid_mask_path, seed_mask_path,
            width, height, gt, projection, num_bands, red_band_index, nir_band_index,
            vegetation_threshold, inz_threshold, tmpdir, estimate_stats, save_inz_path,
        )
        if max_samples is not None and pif_count > max_samples:
            pif_mask_path = _sample_mask_raster(
                pif_mask_path,
                max_samples,
                width,
                height,
                gt,
                projection,
                tmpdir,
                count=pif_count,
            )
            pif_count = max_samples
        if debug_logs:
            _report_image_result("PIF pixels", pif_count)
        if min_samples is not None and pif_count < min_samples:
            return _insufficient_pair_result(
                f"Not enough flood_from_match_points PIF samples between {reference_path} and "
                f"{sensed_path}: {pif_count} found, {min_samples} required.",
                skip_overlap_when_not_enough_matches,
            )

        pair_stats = {reference_name: {sensed_name: {}}, sensed_name: {reference_name: {}}}
        whole_updates = {reference_name: {}, sensed_name: {}}
        statistics = _selected_pair_statistics(ref_vrt, corrected_sensed_path,
                                               pif_mask_path, num_bands, pif_count, estimate_stats)
        for band_index in range(num_bands):
            ref_stats = statistics[band_index]
            sensed_stats = statistics[num_bands + band_index]
            if min_samples is not None and ref_stats["size"] < min_samples:
                return _insufficient_pair_result(
                    f"Band {band_index + 1} has {ref_stats['size']} flood_from_match_points PIF "
                    f"samples between {reference_name} and {sensed_name}; "
                    f"{min_samples} required.",
                    skip_overlap_when_not_enough_matches,
                )
            pair_stats[reference_name][sensed_name][band_index] = ref_stats
            pair_stats[sensed_name][reference_name][band_index] = sensed_stats
            whole_updates[reference_name][band_index] = ref_stats
            whole_updates[sensed_name][band_index] = sensed_stats

    return pair_stats, whole_updates


def _build_matched_window_stack(
    ref_vrt, sensed_vrt, point_pairs, num_bands, window_size, tmpdir, *, region_radius=5, coregister=False, **warp_options,
):
    """Warp bounded windows, mask duplicate source pixels, and pack lazy VRTs.

    The packed grid gives GDAL one pooled sample population, including between-
    window variance. A masked separator row prevents seed regions from crossing
    between unrelated windows. Original overlap coordinates stay in rectangles.
    """
    reference = gdal.Open(ref_vrt)
    width, height = reference.RasterXSize, reference.RasterYSize
    projection = reference.GetProjectionRef()
    transform = reference.GetGeoTransform()
    reference = None
    radius = window_size // 2
    region_radius = max(0, int(region_radius))
    windows, seed_windows, rectangles = [], [], []
    alignment = (_prepare_overlap_alignment(ref_vrt, sensed_vrt, point_pairs,
                 os.path.join(tmpdir, "alignment"), warp_options.get("debug_logs", False))
                 if coregister else None)
    for index, (rr, rc, _, _) in enumerate(point_pairs):
        rr, rc = int(round(rr)), int(round(rc))
        xoff, yoff = max(0, rc - radius), max(0, rr - radius)
        w, h = min(width, rc + radius + 1) - xoff, min(height, rr + radius + 1) - yoff
        folder = os.path.join(tmpdir, f"window_{index}")
        os.makedirs(folder)
        ref_patch = os.path.join(folder, "reference.vrt")
        patch = gdal.Translate(ref_patch, ref_vrt, format="VRT", srcWin=[xoff, yoff, w, h])
        patch_gt = patch.GetGeoTransform()
        patch = None
        if coregister:
            sensed_patch, _ = _coregister_overlap(
                ref_vrt, sensed_vrt, os.path.join(folder, "sensed.tif"),
                tie_pairs=point_pairs, output_window=(xoff, yoff, w, h),
                _alignment_source=alignment, **warp_options,
            )
        else:
            sensed_patch = os.path.join(folder, "sensed.vrt")
            patch = gdal.Translate(sensed_patch, sensed_vrt, format="VRT", srcWin=[xoff, yoff, w, h])
            patch = None
        mask_path = _build_valid_mask_raster(ref_patch, sensed_patch, w, h, patch_gt, projection, folder)
        mask_ds = gdal.Open(mask_path, gdal.GA_Update)
        mask = mask_ds.GetRasterBand(1).ReadAsArray()
        # A reference pixel contributes once even when matched windows intersect.
        for px, py, pw, ph in rectangles:
            left, top = max(xoff, px), max(yoff, py)
            right, bottom = min(xoff + w, px + pw), min(yoff + h, py + ph)
            if left < right and top < bottom:
                mask[top-yoff:bottom-yoff, left-xoff:right-xoff] = 0
        if mask.any():
            mask_ds.GetRasterBand(1).WriteArray(mask)
            offset = len(windows) * (window_size + 1)
            windows.append((ref_patch, sensed_patch, mask_path, w, h, offset))
            # Every nearby tie can seed the owned pixels, including ties whose
            # own window overlaps this one. Build the same square dilation as
            # _build_seed_mask_raster, clipped in original overlap coordinates.
            seed_mask = np.zeros((h, w), dtype=np.uint8)
            for seed_row, seed_col, _, _ in point_pairs:
                seed_row, seed_col = int(round(seed_row)), int(round(seed_col))
                left, right = max(0, seed_col-xoff-region_radius), min(w, seed_col-xoff+region_radius+1)
                top, bottom = max(0, seed_row-yoff-region_radius), min(h, seed_row-yoff+region_radius+1)
                if left < right and top < bottom:
                    seed_mask[top:bottom, left:right] = 1
            seed_path = os.path.join(folder, "seeds.tif")
            seed_ds = gdal.GetDriverByName("GTiff").Create(seed_path, w, h, 1, gdal.GDT_Byte, options=raster_creation_options(["TILED=YES"]))
            seed_ds.GetRasterBand(1).WriteArray(seed_mask)
            seed_ds = None
            seed_windows.append((seed_path, None, None, w, h, offset))
            rectangles.append((xoff, yoff, w, h))
        mask_ds = None
    if not windows:
        raise ValueError("No valid pixels in matched PIF windows.")
    packed_width, packed_height = window_size, len(windows) * (window_size + 1)
    # Coordinates describe the packed diagnostic layout, not a geographic mosaic.
    packed_gt = (0, abs(transform[1]), 0, 0, 0, -abs(transform[5]))
    paths = []
    for source_index, name in enumerate(("reference_windows", "sensed_windows")):
        bands = []
        for band in range(1, num_bands + 1):
            sources = "".join(_window_vrt_source(window[source_index], band, window) for window in windows)
            bands.append(f'<VRTRasterBand dataType="Float32" band="{band}">{sources}</VRTRasterBand>')
        masks = "".join(_window_vrt_source(window[2], 1, window) for window in windows)
        path = os.path.join(tmpdir, f"{name}.vrt")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(
                f'<VRTDataset rasterXSize="{packed_width}" rasterYSize="{packed_height}">'
                f'<GeoTransform>{", ".join(map(str, packed_gt))}</GeoTransform>'
                + "".join(bands)
                + f'<MaskBand><VRTRasterBand dataType="Byte">{masks}</VRTRasterBand></MaskBand></VRTDataset>'
            )
        paths.append(path)
    seed_path = os.path.join(tmpdir, "window_seeds.vrt")
    sources = "".join(_window_vrt_source(window[0], 1, window) for window in seed_windows)
    with open(seed_path, "w", encoding="utf-8") as stream:
        stream.write(
            f'<VRTDataset rasterXSize="{packed_width}" rasterYSize="{packed_height}">'
            f'<GeoTransform>{", ".join(map(str, packed_gt))}</GeoTransform>'
            f'<VRTRasterBand dataType="Byte" band="1">{sources}</VRTRasterBand></VRTDataset>'
        )
    return *paths, packed_width, packed_height, packed_gt, "", seed_path


def _window_vrt_source(path, band, window):
    _, _, _, width, height, offset = window
    return (
        f'<SimpleSource><SourceFilename relativeToVRT="0">{escape(path)}</SourceFilename>'
        f'<SourceBand>{band}</SourceBand><SrcRect xOff="0" yOff="0" xSize="{width}" ySize="{height}"/>'
        f'<DstRect xOff="0" yOff="{offset}" xSize="{width}" ySize="{height}"/></SimpleSource>'
    )


def _build_overlap_vrts(
    reference_path: str,
    sensed_path: str,
    tmpdir: str,
) -> tuple[str, str, int, int, tuple, str] | None:
    ref_bounds = _get_gdal_bounds(reference_path)
    sensed_bounds = _get_gdal_bounds(sensed_path)
    x_min = max(ref_bounds[0], sensed_bounds[0])
    y_min = max(ref_bounds[1], sensed_bounds[1])
    x_max = min(ref_bounds[2], sensed_bounds[2])
    y_max = min(ref_bounds[3], sensed_bounds[3])
    if x_min >= x_max or y_min >= y_max:
        return None

    ref_ds = gdal.Open(reference_path, gdal.GA_ReadOnly)
    projection = ref_ds.GetProjectionRef()
    window = _reference_overlap_window(ref_ds, (x_min, y_min, x_max, y_max))
    ref_ds = None
    if window is None:
        return None

    ref_vrt = os.path.join(tmpdir, "reference_overlap.vrt")
    sensed_vrt = os.path.join(tmpdir, "sensed_overlap.vrt")
    ref_crop = gdal.Translate(
        ref_vrt,
        reference_path,
        options=gdal.TranslateOptions(
            format="VRT",
            srcWin=window,
            callback=gdal_progress("Writing raster"),
        ),
    )
    if ref_crop is None:
        raise RuntimeError("Failed to crop reference image for PIF extraction.")
    width, height = ref_crop.RasterXSize, ref_crop.RasterYSize
    gt = ref_crop.GetGeoTransform()
    ref_crop = None
    if width <= 0 or height <= 0:
        return None
    right, bottom = gdal.ApplyGeoTransform(gt, width, height)

    sensed_warp = gdal.Warp(
        sensed_vrt,
        sensed_path,
        options=gdal.WarpOptions(
            format="VRT",
            dstSRS=projection or None,
            outputBounds=(gt[0], bottom, right, gt[3]),
            width=width,
            height=height,
            resampleAlg=gdal.GRIORA_Bilinear,
            dstAlpha=True,
            warpOptions=["SKIP_NOSOURCE=YES", "UNIFIED_SRC_NODATA=YES"],
            callback=gdal_progress("Warping raster"),
        ),
    )
    if sensed_warp is None:
        raise RuntimeError("Failed to warp sensed image for PIF extraction.")
    sensed_warp = None

    ref_overlap = gdal.Open(ref_vrt, gdal.GA_ReadOnly)
    sensed_overlap = gdal.Open(sensed_vrt, gdal.GA_ReadOnly)
    width = min(ref_overlap.RasterXSize, sensed_overlap.RasterXSize)
    height = min(ref_overlap.RasterYSize, sensed_overlap.RasterYSize)
    gt = ref_overlap.GetGeoTransform()
    ref_overlap = None
    sensed_overlap = None
    if width <= 0 or height <= 0:
        return None
    return ref_vrt, sensed_vrt, width, height, gt, projection


def _write_expression_vrt(
    output_path: str,
    sources: dict[str, tuple[str, str | int]],
    expression: str,
    width: int,
    height: int,
    gt,
    projection: str,
    data_type: str = "Float32",
    nodata_value: float | int | None = None,
) -> None:
    source_xml = []
    for name, (source_path, source_band) in sources.items():
        source_xml.append(
            f"""    <SimpleSource name="{escape(name)}">
      <SourceFilename relativeToVRT="0">{escape(source_path)}</SourceFilename>
      <SourceBand>{source_band}</SourceBand>
      <SrcRect xOff="0" yOff="0" xSize="{width}" ySize="{height}"/>
      <DstRect xOff="0" yOff="0" xSize="{width}" ySize="{height}"/>
    </SimpleSource>"""
        )
    vrt_xml = f"""<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS>{escape(projection or "")}</SRS>
  <GeoTransform>{", ".join(str(v) for v in gt)}</GeoTransform>
  <VRTRasterBand dataType="{data_type}" band="1" subClass="VRTDerivedRasterBand">
    {f"<NoDataValue>{nodata_value}</NoDataValue>" if nodata_value is not None else ""}
    <PixelFunctionType>expression</PixelFunctionType>
    <PixelFunctionArguments dialect="muparser" expression="{escape(expression)}"/>
{os.linesep.join(source_xml)}
  </VRTRasterBand>
</VRTDataset>
"""
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(vrt_xml)


def _translate_vrt_to_raster(
    vrt_path: str,
    output_path: str,
    output_type,
    nodata_value: float | int | None = None,
) -> None:
    ds = gdal.Translate(
        output_path,
        vrt_path,
        options=gdal.TranslateOptions(
            format="GTiff",
            outputType=output_type,
            noData=nodata_value,
            creationOptions=raster_creation_options(["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"], "GTiff"),
            callback=gdal_progress("Writing raster"),
        ),
    )
    if ds is None:
        raise RuntimeError(f"Failed to materialize raster: {output_path}")
    ds = None


def _build_valid_mask_raster(
    ref_vrt: str,
    sensed_vrt: str,
    width: int,
    height: int,
    gt,
    projection: str,
    tmpdir: str,
    *, materialize: bool = True,
) -> str:
    valid_vrt = os.path.join(tmpdir, "valid_mask.vrt")
    valid_tif = os.path.join(tmpdir, "valid_mask.tif")
    sources = {"rm": (ref_vrt, "mask,1"), "sm": (sensed_vrt, "mask,1")}
    conditions = ["rm > 0", "sm > 0"]
    # Signed/non-byte alpha bands are not always exposed through GetMaskBand.
    for prefix, path in (("r", ref_vrt), ("s", sensed_vrt)):
        dataset = gdal.Open(path, gdal.GA_ReadOnly)
        for index in range(1, dataset.RasterCount + 1):
            if dataset.GetRasterBand(index).GetColorInterpretation() == gdal.GCI_AlphaBand:
                name = f"{prefix}alpha{index}"
                sources[name] = (path, index)
                conditions.append(f"{name} > 0")
        dataset = None
    _write_expression_vrt(
        valid_vrt,
        sources,
        "(" + " && ".join(conditions) + ") ? 1 : 0",
        width,
        height,
        gt,
        projection,
        data_type="Byte",
        nodata_value=0,
    )
    if not materialize:
        return valid_vrt
    _translate_vrt_to_raster(valid_vrt, valid_tif, gdal.GDT_Byte, 0)
    return valid_tif


def _build_inz_stable_mask_raster(
    *,
    ref_vrt: str,
    sensed_vrt: str,
    valid_mask_path: str,
    width: int,
    height: int,
    gt,
    projection: str,
    num_bands: int,
    red_band_index: int | None,
    nir_band_index: int | None,
    vegetation_threshold: float,
    inz_threshold: float,
    tmpdir: str,
    save_inz_path: str | None = None,
    estimate_stats: bool = True,
) -> str:
    sources = {"m": (valid_mask_path, 1)}
    z_terms = []
    for band_index in range(1, num_bands + 1):
        sources[f"r{band_index}"] = (ref_vrt, band_index)
        sources[f"s{band_index}"] = (sensed_vrt, band_index)
        diff_vrt = os.path.join(tmpdir, f"diff_b{band_index}.vrt")
        _write_expression_vrt(
            diff_vrt,
            {
                "r": (ref_vrt, band_index),
                "s": (sensed_vrt, band_index),
                "m": (valid_mask_path, 1),
            },
            "m == 0 ? -999999999 : (s - r)",
            width,
            height,
            gt,
            projection,
            data_type="Float32",
            nodata_value=-999999999,
        )
        diff_ds = gdal.Open(diff_vrt, gdal.GA_ReadOnly)
        try:
            _, _, mean, std = _statistics_with_sparse_retry(diff_ds.GetRasterBand(1), estimate_stats)
        finally:
            diff_ds = None
        if std == 0:
            std = 1.0
        z_terms.append(f"abs(((s{band_index} - r{band_index}) - {mean}) / {std})")

    inz_expr = f"(({ ' + '.join(z_terms) }) / {num_bands})"
    inz_vrt = os.path.join(tmpdir, "inz_score.vrt")
    inz_tif = os.path.join(tmpdir, "inz_score.tif")
    _write_expression_vrt(
        inz_vrt,
        sources,
        f"m > 0 ? ({inz_expr}) : -999999999",
        width,
        height,
        gt,
        projection,
        data_type="Float32",
        nodata_value=-999999999,
    )
    _translate_vrt_to_raster(inz_vrt, inz_tif, gdal.GDT_Float32, -999999999)
    if save_inz_path:
        save_dir = os.path.dirname(save_inz_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        saved = gdal.Translate(
            save_inz_path,
            inz_tif,
            options=gdal.TranslateOptions(
                format="GTiff",
                outputType=gdal.GDT_Float32,
                noData=-999999999,
                creationOptions=raster_creation_options(["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"], "GTiff"),
                callback=gdal_progress("Writing raster"),
            ),
        )
        if saved is None:
            raise RuntimeError(f"Failed to save INZ raster: {save_inz_path}")
        saved = None

    vegetation_expr = "1"
    if red_band_index is not None and nir_band_index is not None:
        if (
            red_band_index < 1
            or nir_band_index < 1
            or red_band_index > num_bands
            or nir_band_index > num_bands
        ):
            raise ValueError("red_band_index and nir_band_index must be valid 1-based band indices.")
        ref_ndvi = (
            f"((r{nir_band_index} + r{red_band_index}) != 0 ? "
            f"((r{nir_band_index} - r{red_band_index}) / "
            f"(r{nir_band_index} + r{red_band_index})) : 0)"
        )
        sensed_ndvi = (
            f"((s{nir_band_index} + s{red_band_index}) != 0 ? "
            f"((s{nir_band_index} - s{red_band_index}) / "
            f"(s{nir_band_index} + s{red_band_index})) : 0)"
        )
        vegetation_expr = (
            f"(({ref_ndvi}) <= {vegetation_threshold} && "
            f"({sensed_ndvi}) <= {vegetation_threshold})"
        )

    stable_vrt = os.path.join(tmpdir, "stable_mask.vrt")
    stable_tif = os.path.join(tmpdir, "stable_mask.tif")
    _write_expression_vrt(
        stable_vrt,
        {
            **sources,
            "inz": (inz_tif, 1),
        },
        f"(m > 0 && ({vegetation_expr}) && inz <= {inz_threshold}) ? 1 : 0",
        width,
        height,
        gt,
        projection,
        data_type="Byte",
        nodata_value=0,
    )
    _translate_vrt_to_raster(stable_vrt, stable_tif, gdal.GDT_Byte, 0)
    return stable_tif


def _reference_seed_points_from_pairs(
    point_pairs: list[tuple[int, int, int, int]],
    height: int,
    width: int,
) -> np.ndarray:
    if not point_pairs:
        return np.empty((0, 2), dtype=int)
    seed_points = np.asarray([(ref_row, ref_col) for ref_row, ref_col, _, _ in point_pairs], dtype=int)
    valid_rows = (seed_points[:, 0] >= 0) & (seed_points[:, 0] < height)
    valid_cols = (seed_points[:, 1] >= 0) & (seed_points[:, 1] < width)
    return seed_points[valid_rows & valid_cols]


def _read_mask(mask_path: str) -> np.ndarray:
    ds = gdal.Open(mask_path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Could not open mask raster: {mask_path}")
    mask = ds.GetRasterBand(1).ReadAsArray().astype(bool)
    ds = None
    return mask


def _build_seed_mask_raster(
    seed_points: np.ndarray,
    width: int,
    height: int,
    gt,
    projection: str,
    radius: int,
    tmpdir: str,
) -> str:
    if seed_points.size == 0:
        raise ValueError("No conjugate seed points available for PIF extraction.")
    return seed_mask(
        seed_points, width, height, gt, projection, radius,
        os.path.join(tmpdir, "seed_windows.json"), os.path.join(tmpdir, "seed_mask.tif"),
    )


def _combine_masks_raster(
    stable_mask_path: str,
    seed_mask_path: str,
    width: int,
    height: int,
    gt,
    projection: str,
    tmpdir: str,
) -> str:
    pif_vrt = os.path.join(tmpdir, "pif_mask.vrt")
    pif_tif = os.path.join(tmpdir, "pif_mask.tif")
    _write_expression_vrt(
        pif_vrt,
        {
            "stable": (stable_mask_path, 1),
            "seed": (seed_mask_path, 1),
        },
        "(stable > 0 && seed > 0) ? 1 : 0",
        width,
        height,
        gt,
        projection,
        data_type="Byte",
    )
    _translate_vrt_to_raster(pif_vrt, pif_tif, gdal.GDT_Byte)
    return pif_tif


def _count_mask_pixels(mask_path: str) -> int:
    dataset = gdal.Open(mask_path, gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Could not open mask raster: {mask_path}")
    histogram = dataset.GetRasterBand(1).GetHistogram(
        min=-0.5,
        max=1.5,
        buckets=2,
        include_out_of_range=0,
        approx_ok=0,
    )
    dataset = None
    if histogram is None:
        raise RuntimeError(f"Could not count mask pixels: {mask_path}")
    return int(histogram[1])


def _sample_mask_raster(
    mask_path: str,
    max_samples: int,
    width: int,
    height: int,
    gt,
    projection: str,
    tmpdir: str,
    *,
    count: int | None = None,
) -> str:
    return sample_mask(
        mask_path, max_samples, os.path.join(tmpdir, "sampled_pif_windows.json"),
        os.path.join(tmpdir, "sampled_pif_mask.tif"), count=count,
    )


def _statistics_with_sparse_retry(band, estimate_stats):
    """Approximate reads can miss a small valid island; retry only that case."""
    try:
        return band.GetStatistics(int(estimate_stats), 1)
    except RuntimeError as error:
        if not estimate_stats or "no valid pixels found in sampling" not in str(error).lower():
            raise
        return band.GetStatistics(0, 1)


def _masked_band_stats(
    raster_path: str,
    band_index: int,
    mask_path: str,
    mask_pixel_count: int | None = None,
    *,
    estimate_stats: bool = True,
) -> dict[str, float | int]:
    raster_ds = gdal.Open(raster_path, gdal.GA_ReadOnly)
    mask_ds = gdal.Open(mask_path, gdal.GA_ReadOnly)
    if raster_ds is None:
        raise RuntimeError(f"Could not open raster for masked statistics: {raster_path}")
    if mask_ds is None:
        raise RuntimeError(f"Could not open mask for masked statistics: {mask_path}")

    width = min(raster_ds.RasterXSize, mask_ds.RasterXSize)
    height = min(raster_ds.RasterYSize, mask_ds.RasterYSize)
    stats_vrt = os.path.join(
        os.path.dirname(mask_path),
        f"stats_{os.path.basename(raster_path)}_b{band_index}.vrt",
    )
    projection = raster_ds.GetProjectionRef()
    gt = raster_ds.GetGeoTransform()
    raster_ds = None
    mask_ds = None

    _write_expression_vrt(
        stats_vrt,
        {"b": (raster_path, band_index), "m": (mask_path, 1)},
        "m > 0 ? b : -999999999",
        width,
        height,
        gt,
        projection,
        data_type="Float32",
        nodata_value=-999999999,
    )
    stats_ds = gdal.Open(stats_vrt, gdal.GA_ReadOnly)
    if stats_ds is None:
        raise RuntimeError(f"Could not open masked statistics VRT: {stats_vrt}")
    band = stats_ds.GetRasterBand(1)
    try:
        _, _, mean, std = _statistics_with_sparse_retry(band, estimate_stats)
    finally:
        band = None
        stats_ds = None
    return {
        "mean": float(mean),
        "std": float(std),
        "size": (
            int(mask_pixel_count)
            if mask_pixel_count is not None
            else _count_mask_pixels(mask_path)
        ),
    }

def _seed_pif_mask(ref_path, sensed_path, valid_path, seed_path, width, height, gt, projection,
                   num_bands, red_band_index, nir_band_index, vegetation_threshold,
                   inz_threshold, tmpdir, estimate_stats, save_inz_path=None):
    """Normalize on the overlap; evaluate eligibility only in seed-containing tiles."""
    from .window_statistics import difference_statistics, read_bands
    from .mask_windows import _records
    reference, sensed, valid_ds, seed_ds = [gdal.Open(p) for p in (ref_path, sensed_path, valid_path, seed_path)]
    means, stds = difference_statistics(reference, sensed, valid_ds, num_bands, width, height, estimate_stats)
    stds[stds == 0] = 1
    if red_band_index is not None and nir_band_index is not None:
        if not (1 <= red_band_index <= num_bands and 1 <= nir_band_index <= num_bands):
            raise ValueError('red_band_index and nir_band_index must be valid 1-based band indices.')
    output = os.path.join(tmpdir, 'pif_mask.tif')
    driver = gdal.GetDriverByName('GTiff')
    mask_ds = driver.Create(output, width, height, 1, gdal.GDT_Byte,
                           options=raster_creation_options(['TILED=YES', 'COMPRESS=DEFLATE', 'SPARSE_OK=YES', 'BIGTIFF=IF_SAFER'], "GTiff"))
    mask_ds.SetGeoTransform(gt); mask_ds.SetProjection(projection)
    score_ds = None
    if save_inz_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_inz_path)), exist_ok=True)
        score_ds = driver.Create(save_inz_path, width, height, 1, gdal.GDT_Float32,
                                options=raster_creation_options(['TILED=YES', 'COMPRESS=DEFLATE', 'BIGTIFF=IF_SAFER'], "GTiff"))
        score_ds.SetGeoTransform(gt); score_ds.SetProjection(projection)
        score_ds.GetRasterBand(1).SetNoDataValue(-999999999)
    count = 0

    def store_score(score, vegetation, evaluate, seeds, shape, x, y):
        if score_ds is not None:
            saved = np.full(shape, np.float32(-999999999), dtype=np.float32)
            saved[evaluate] = score
            score_ds.GetRasterBand(1).WriteArray(saved, x, y)
        selected = np.zeros(shape, dtype=bool)
        selected[evaluate] = (score <= inz_threshold) & vegetation
        selected &= seeds
        n = int(np.count_nonzero(selected))
        if n:
            mask_ds.GetRasterBand(1).WriteArray(selected.astype(np.uint8), x, y)
        return n

    # Ordinary overlap mode already stores seed rectangles. Avoid even scanning
    # empty seed-mask tiles; packed matched-window VRTs retain the bounded scan.
    seed_json = os.path.join(tmpdir, 'seed_windows.json')
    tiles = None
    if score_ds is None and os.path.basename(seed_path) == 'seed_mask.tif' and os.path.exists(seed_json):
        tiles = set()
        records = _records(seed_json)
        try:
            next(records)
            for record in records:
                x, y, w, h = (record[k] for k in ('x_offset','y_offset','width','height'))
                for ty in range(y//256, (y+h-1)//256+1):
                    for tx in range(x//256, (x+w-1)//256+1):
                        tiles.add((ty*256, tx*256))
        finally:
            records.close()
    windows = sorted(tiles) if tiles is not None else (
        (y,x) for y in range(0,height,256) for x in range(0,width,256))
    try:
        for y, x in windows:
            window = (x, y, min(256, width-x), min(256, height-y))
            seeds = seed_ds.GetRasterBand(1).ReadAsArray(*window) > 0
            if not seeds.any() and score_ds is None:
                continue
            valid = valid_ds.GetRasterBand(1).ReadAsArray(*window) > 0
            if not valid.any():
                if score_ds is not None:
                    score_ds.GetRasterBand(1).WriteArray(np.full((window[3], window[2]), -999999999, dtype=np.float32), x, y)
                continue
            ref = read_bands(reference, list(range(1,num_bands+1)), window)
            sen = read_bands(sensed, list(range(1,num_bands+1)), window)
            evaluate = valid if score_ds is not None else valid & seeds
            ref, sen = ref[:, evaluate], sen[:, evaluate]
            score = np.zeros(int(np.count_nonzero(evaluate)), dtype=np.float64)
            for b in range(num_bands):
                score += np.abs(((sen[b].astype(np.float64)-ref[b])-means[b])/stds[b])
            score = (score/num_bands).astype(np.float32)
            vegetation = np.ones(len(score), dtype=bool)
            if red_band_index is not None and nir_band_index is not None:
                for values in (ref, sen):
                    red, nir = values[red_band_index-1].astype(np.float64), values[nir_band_index-1].astype(np.float64)
                    denominator = nir+red
                    ndvi = np.divide(nir-red, denominator, out=np.zeros_like(red), where=denominator!=0)
                    vegetation &= ndvi <= vegetation_threshold
            count += store_score(score, vegetation, evaluate, seeds, valid.shape, x, y)
    finally:
        mask_ds = score_ds = reference = sensed = valid_ds = seed_ds = None
    return output, count


def _selected_pair_statistics(ref_path, sensed_path, mask_path, num_bands, count, estimate_stats):
    from .window_statistics import selected_statistics
    reference, sensed, mask = [gdal.Open(p) for p in (ref_path, sensed_path, mask_path)]
    try:
        means, stds = selected_statistics(reference, sensed, mask, num_bands,
                                         mask.RasterXSize, mask.RasterYSize, estimate_stats)
        return [dict(mean=float(mean), std=float(std), size=int(count)) for mean,std in zip(means,stds)]
    finally:
        reference = sensed = mask = None
