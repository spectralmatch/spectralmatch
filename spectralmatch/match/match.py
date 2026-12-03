from spectralmatch.utils_compression import uses_compression
from ..utils_output import uses_writing_postfix, writing_outputs
from spectralmatch.utils_multiprocessing import uses_executor
from ..utils_progress import reports_progress
import json

import numpy as np
from osgeo import gdal
from typing import Literal, Tuple, List

from ..utils_multiprocessing import _run_image_tasks
from ..utils_logging import _print_step_start

from ..handlers import (
    _resolve_paths,
    _resolve_nodata_value,
    _check_raster_requirements,
    _existing_outputs_are_reusable,
    _resolve_reusable_output_paths,
    _resolve_optional_load_path,
)
from ..pif.pif import Pif
from ..types_and_validation import Universal, Match as MatchValidation
from ..utils import (
    _set_gdal_cache,
    _set_gdal_workers,
    _resolve_gdal_dtype,
    compute_overviews,
    compute_resolution,
    _get_gdal_bounds,
    _gdal_dtype_str_to_enum,
)
from ..utils_multiprocessing import _resolve_parallel_config, _get_executor
from .global_regression import (
    _solve_global_model,
    _apply_adjustments_process_image,
    _save_adjustments,
    _validate_adjustment_model_structure,
    _find_overlaps,
    _overlap_stats_process_image,
    _whole_stats_process_image,
)
from .local_block_adjustment import (
    _get_pre_computed_block_maps,
    _get_bounding_rectangle,
    _compute_mosaic_coefficient_of_variation,
    _calculate_block_process_image,
    _compute_reference_blocks,
    _download_block_map,
    _apply_adjustment_process_image as _apply_local_adjustment_process_image,
    _resolve_block_grid,
)


from .hm_mog import hm_mog
from .spatial_latent_change import spatial_latent_change


class Match:
    hm_mog = staticmethod(hm_mog)
    spatial_latent_change = staticmethod(spatial_latent_change)

    @staticmethod
    def _setup_images(
        *,
        input_images,
        output_images,
        default_output_pattern: str,
        calculation_dtype,
        output_dtype,
        vector_mask,
        debug_logs,
        custom_nodata_value,
        cache,
        image_threads,
        io_threads,
        tile_threads,
        window_size,
        save_as_cog,
        concurrent_processing_backend,
        dask_scheduler,
        estimate_stats=None,
    ) -> dict:
        validate_kwargs = {
            "input_images": input_images,
            "output_images": output_images,
            "save_as_cog": save_as_cog,
            "debug_logs": debug_logs,
            "vector_mask": vector_mask,
            "window_size": window_size,
            "custom_nodata_value": custom_nodata_value,
            "calculation_dtype": calculation_dtype,
            "output_dtype": output_dtype,
            "cache": cache,
            "image_threads": image_threads,
            "io_threads": io_threads,
            "tile_threads": tile_threads,
            "concurrent_processing_backend": concurrent_processing_backend,
            "dask_scheduler": dask_scheduler,
        }
        if estimate_stats is not None:
            validate_kwargs["estimate_stats"] = estimate_stats
        Universal._validate(**validate_kwargs)

        _set_gdal_cache(cache, debug_logs)
        _set_gdal_workers(io_threads, debug_logs)

        input_image_paths = _resolve_paths(
            "search", input_images, kwargs={"default_file_pattern": "*.tif"}
        )
        output_image_paths = _resolve_paths(
            "create",
            output_images,
            kwargs={
                "paths_or_bases": input_image_paths,
                "default_file_pattern": default_output_pattern,
            },
        )
        input_image_names = _resolve_paths("name", input_image_paths)

        input_image_path_pairs = dict(zip(input_image_names, input_image_paths))
        output_image_path_pairs = dict(zip(input_image_names, output_image_paths))
        if debug_logs:
            print(f"Input images: {input_image_paths}")
            print(f"Output images: {output_image_paths}")

        _check_raster_requirements(
            input_image_paths,
            debug_logs,
            check_geotransform=True,
            check_crs=True,
            check_bands=True,
            check_nodata=True,
        )

        resolved_output_dtype = _resolve_gdal_dtype(
            output_dtype,
            input_image_paths[0],
            debug_logs,
        )
        nodata_val = _resolve_nodata_value(input_image_paths[0], custom_nodata_value)
        image_backend = "thread"
        image_threads_on, image_thread_workers = _resolve_parallel_config(
            image_threads, concurrent_processing_backend, dask_scheduler
        )
        tile_thread_on, tile_thread_workers = _resolve_parallel_config(tile_threads)

        return {
            "input_image_paths": input_image_paths,
            "output_image_paths": output_image_paths,
            "input_image_names": input_image_names,
            "input_image_path_pairs": input_image_path_pairs,
            "output_image_path_pairs": output_image_path_pairs,
            "output_dtype": resolved_output_dtype,
            "nodata_val": nodata_val,
            "image_backend": image_backend,
            "image_threads_on": image_threads_on,
            "image_thread_workers": image_thread_workers,
            "tile_thread_on": tile_thread_on,
            "tile_thread_workers": tile_thread_workers,
        }

    @staticmethod
    @reports_progress(worker_progress=True)
    @uses_executor
    @uses_writing_postfix
    @uses_compression
    def global_regression(
        input_images: Universal.SearchFolderOrListFiles,
        output_images: Universal.CreateInFolderOrListFiles,
        *,
        calculation_dtype: Universal.CalculationDtype = "float32",
        output_dtype: Universal.CustomOutputDtype = None,
        vector_mask: Universal.VectorMask = None,
        input_footprints: str | list[str] | None = None,
        debug_logs: Universal.DebugLogs = False,
        custom_nodata_value: Universal.CustomNodataValue = None,
        cache: Universal.Cache = None,
        image_threads: Universal.Threads = None,
        io_threads: Universal.Threads = None,
        tile_threads: Universal.Threads = None,
        concurrent_processing_backend: Universal.ConcurrentProcessingBackend = "process_pool",
        dask_scheduler: Universal.DaskScheduler = None,
        window_size: Universal.WindowSize = None,
        save_as_cog: Universal.SaveAsCog = False,
        estimate_stats: bool = True,
        specify_model_images: MatchValidation.SpecifyModelImages = None,
        custom_mean_factor: float = 1.0,
        custom_std_factor: float = 1.0,
        save_adjustments: str | None = None,
        load_adjustments: str | None = None,
        pif_method: Literal["entire", "flood_from_match_points"] = "flood_from_match_points",
        pif_red_band_index: int | None = None,
        pif_nir_band_index: int | None = None,
        pif_vegetation_threshold: float = 0.2,
        pif_inz_threshold: float = 0.25,
        pif_region_radius: int = 5,
        pif_max_samples: int | None = 10000,
        pif_min_samples: int | None = 10,
        skip_overlap_when_not_enough_matches: bool = True,
        pif_feature_method: Literal["orb"] = "orb",
        pif_load_ties: str | None = None,
        pif_stats_scope: Literal["overlap", "matched_windows"] = "overlap",
        pif_coregister: bool = False,
        pif_window_size: int = 257,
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
        pif_save_inz: str | None = None,
        build_overviews: bool = False,
        window_scales: tuple[int, ...] | None = (2, 4, 8, 16, 32),
        resume_from_outputs: Literal["no", "yes", "validate"] = "no",
        executor=None,
        validity_writing_postfix: str | None = None,
        compression: bool = True,
    ) -> list:
        """Performs global radiometric normalization across overlapping images using least squares regression.

Args:
    input_images (str | List[str], required): Defines input files from a glob path, folder, or list of paths. Specify like: "/input/files/*.tif", "/input/folder" (assumes *.tif), ["/input/one.tif", "/input/two.tif"].
    output_images (str | List[str], required): Defines output files from a template path, folder, or list of paths (with the same length as the input). Specify like: "/input/files/$.tif", "/input/folder" (assumes $_Global.tif), ["/input/one.tif", "/input/two.tif"].
    calculation_dtype (str, optional): Precision for internal calculations. Defaults to "float32".
    output_dtype (str | None, optional): Data type for output rasters. Defaults to input image dtype.
    input_footprints: Optional exact valid-data vector file(s) with image IDs. None keeps existing reads; regenerate after geometric changes.
    vector_mask (Tuple[Literal["include", "exclude"], str, Optional[str]] | None): Mask to limit stats calculation to specific areas in the format of a tuple with two or three items: literal "include" or "exclude" the mask area, str path to the vector file, optional str of field name in vector file that *includes* (can be substring) input image name to filter geometry by. Loaded stats won't have this applied to them. The matching solution is still applied to these areas in the output. Defaults to None for no mask.
    debug_logs (bool, optional): If True, prints debug info and progress. Defaults to False.
    custom_nodata_value (float | int | None, optional): Overrides detected NoData value. Defaults to None.
    cache (float | None): Controls GDAL cache size in GB. Defaults to preset cache size. Applied via GDAL_CACHEMAX.
    image_threads (Literal["cpu"] | int | None): Parallelism for per-image operations. "cpu" to get number of cores, int to assign number, and None to disable image level parallelism.
    io_threads (Literal["cpu"] | int | None): Parallelism for IO operations. "cpu" to get number of cores, int to assign number, and None to disable io level parallelism.
    tile_threads (Literal["cpu"] | int | None): "cpu" to get number of cores, int to assign number, and None to disable tile level parallelism.
    concurrent_processing_backend: Use a local process pool or an existing Dask cluster.
    dask_scheduler: Existing Dask scheduler as ("file", path) or ("address", address).
    window_size (int | None): Output image tile size. Defaults to input image tile size.
    save_as_cog (bool): If True, saves output as a Cloud-Optimized GeoTIFF using proper band and block order.
    estimate_stats (bool): If True, use an estimate algorithm to calculate the mean and sd to increase processing speeds. If False, use the exact algorithm. Defaults to True.
    specify_model_images (Tuple[Literal["exclude", "include"], List[str]] | None ): First item in tuples sets weather to 'include' or 'exclude' the listed images from model building statistics. Second item is the list of image names (without their extension) to apply criteria to. For example, if this param is only set to 'include' one image, all other images will be matched to that one image. Defaults to no exclusion.
    custom_mean_factor (float, optional): Weight for mean constraints in regression. Defaults to 1.0.
    custom_std_factor (float, optional): Weight for standard deviation constraints in regression. Defaults to 1.0.
    save_adjustments (str | None): JSON output path for per-basename whole-image and overlap statistics, with per-band mean, std, and size; None disables saving.
    load_adjustments (str | None): Path to that statistics JSON; reuses matching records and computes missing statistics; a missing file warns and loads nothing; None disables loading.
    pif_method (Literal["entire", "flood_from_match_points"], optional): Method used to select overlap pixels for the matching solution. Defaults to "flood_from_match_points".
    pif_red_band_index (int | None, optional): Index of the red band used for NDVI-based vegetation filtering. Defaults to None.
    pif_nir_band_index (int | None, optional): Index of the NIR band used for NDVI-based vegetation filtering. Defaults to None.
    pif_vegetation_threshold (float, optional): Vegetation threshold used with NDVI filtering. Defaults to 0.2.
    pif_inz_threshold (float, optional): Integrated normalized Z-score threshold used for flood_from_match_points. Defaults to 0.25.
    pif_region_radius (int, optional): Radius used to expand matched points into PIF seed areas. Defaults to 5.
    pif_max_samples (int | None, optional): Maximum number of PIF samples to keep. Defaults to 10000.
    pif_min_samples (int | None, optional): Minimum number of PIF samples required. Defaults to 10.
    skip_overlap_when_not_enough_matches (bool, optional): Warn and omit PIF overlaps with insufficient ties or samples, retaining all images. Defaults to True; set False to raise on insufficient matches. Applies only to flood_from_match_points.
    pif_feature_method (Literal["orb"], optional): Feature matching method used for flood_from_match_points. Defaults to "orb".
    pif_load_ties (str | None): Path to joint_coregistration selected-point JSON with matching basenames and original pixel grids; requires pif_method='flood_from_match_points'; a missing file warns and detects matches normally; existing files require three usable points per processed pair.
    pif_coregister: bool, default False. Temporarily align each moving overlap using the fixed-reference joint model. False preserves existing alignment; PIF seed matching and radiometric correction still run.
    pif_stats_scope: 'overlap' (default) calculates difference mean/std over the whole valid overlap;
        'matched_windows' uses only bounded tie-point windows, including the PIF model statistics.
    pif_window_size: Odd window side length in overlap pixels; default 257. Applies to matched_windows.
    tie_sampling_method: 'overlap_spread' places centers in shared valid pixels by largest-area subdivision; 'grid' uses tie_grid_spacing.
    tie_max_samples: Accepted matched-pair goal for overlap_spread; positive integer, count string (e.g. 1cnt), or density, default '500crs' (one pair per 500 x 500 square CRS units).
    tie_min_samples: Required accepted matched pairs for overlap_spread, default '1000crs'; PIF extraction always needs at least three ties. These are separate from stable PIF pixel limits.
    tie_max_attempts: Maximum search centers for overlap_spread; None uses max(100, 10 * resolved tie_max_samples). Exhaustion succeeds only if the minimum was met.
    tie_grid_spacing: Grid-method search spacing in CRS units; default 500.
    tie_search_radius: Search window half-width; default '128px', as in joint_coregistration.
    tie_orb_max_features: ORB features per search window; default 100.
    tie_max_matches_per_window: Selected geometric inliers per window; default 1, None keeps all.
    tie_maximum_displacement: Maximum displacement in CRS units or None.
    tie_ransac_reprojection_threshold: CRS-unit RANSAC threshold or None for three pixels.
    pif_save_inz (str | None, optional): Output path to save the INZ raster (packed-window coordinates in matched_windows mode). If two "$" are given, the first is the main basename and the second is the reference basename. Defaults to None.
    build_overviews (bool, optional): If True, computes overviews. Defaults to False.
    window_scales: Overview decimation factors, default (2, 4, 8, 16, 32); None or an empty tuple disables overview creation.

Returns:
    List[str]: Paths to the globally adjusted output raster images."""
        _print_step_start("global_regression")
        Universal._validate(window_scales=window_scales)

        MatchValidation._validate_match(
            specify_model_images=specify_model_images,
        )
        MatchValidation._validate_global_regression(
            custom_mean_factor=custom_mean_factor,
            custom_std_factor=custom_std_factor,
            save_adjustments=save_adjustments,
            load_adjustments=load_adjustments,
            pif_method=pif_method,
            pif_feature_method=pif_feature_method,
            pif_load_ties=pif_load_ties,
            pif_stats_scope=pif_stats_scope,
            pif_coregister=pif_coregister,
            pif_window_size=pif_window_size,
            pif_save_inz=pif_save_inz,
            skip_overlap_when_not_enough_matches=skip_overlap_when_not_enough_matches,
        )

        setup = Match._setup_images(
            input_images=input_images,
            output_images=output_images,
            default_output_pattern="$_Global.tif",
            calculation_dtype=calculation_dtype,
            output_dtype=output_dtype,
            vector_mask=vector_mask,
            debug_logs=debug_logs,
            custom_nodata_value=custom_nodata_value,
            cache=cache,
            image_threads=image_threads,
            io_threads=io_threads,
            tile_threads=tile_threads,
            window_size=window_size,
            save_as_cog=save_as_cog,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler,
            estimate_stats=estimate_stats,
        )
        input_image_paths = setup["input_image_paths"]
        output_image_paths = setup["output_image_paths"]
        input_image_names = setup["input_image_names"]
        input_image_path_pairs = setup["input_image_path_pairs"]
        output_image_path_pairs = setup["output_image_path_pairs"]
        output_dtype = setup["output_dtype"]
        nodata_val = setup["nodata_val"]
        image_backend = setup["image_backend"]
        image_threads_on = setup["image_threads_on"]
        image_thread_workers = setup["image_thread_workers"]
        tile_thread_on = setup["tile_thread_on"]
        tile_thread_workers = setup["tile_thread_workers"]
        from ..footprint_reads import load_footprints, footprint_pairs
        footprints = load_footprints(input_footprints, input_image_paths)
        reusable_output_paths = _resolve_reusable_output_paths(
            output_image_paths,
            resume_mode=resume_from_outputs,
            debug_logs=debug_logs,
            step_name="global_regression",
        )
        if len(reusable_output_paths) == len(output_image_paths):
            if debug_logs:
                print("All output images already exist and are reusable. Skipping processing.")
            return output_image_paths

        loaded_model = {}
        load_adjustments = _resolve_optional_load_path(load_adjustments, "load_adjustments")
        if load_adjustments:
            with open(load_adjustments, "r") as f:
                loaded_model = json.load(f)
            _validate_adjustment_model_structure(loaded_model)
            loaded_names = set(loaded_model.keys())
            input_names = set(input_image_names)
        else:
            loaded_names = set([])
            input_names = set(input_image_names)

        matched = input_names & loaded_names
        only_loaded = loaded_names - input_names
        only_input = input_names - loaded_names
        if debug_logs:
            print(
                f"Total images: input images: {len(input_names)}, loaded images {len(loaded_names)}: "
            )
            print(f"    Matched adjustments (to override) ({len(matched)}):", sorted(matched))
            print(
                f"    Only in loaded adjustments (to add) ({len(only_loaded)}):",
                sorted(only_loaded),
            )
            print(f"    Only in input (to calculate) ({len(only_input)}):", sorted(only_input))

        included_names = list(matched | only_loaded | only_input)
        if specify_model_images:
            mode, names = specify_model_images
            name_set = set(names)
            if mode == "include":
                included_names = [n for n in input_image_names if n in name_set]
            elif mode == "exclude":
                included_names = [n for n in input_image_names if n not in name_set]
            excluded_names = [n for n in input_image_names if n not in included_names]
        if debug_logs:
            print("Images to influence the model:")
            print(f"    Included in model ({len(included_names)}): {sorted(included_names)}")
            if specify_model_images:
                print(f"    Excluded from model ({len(excluded_names)}): {sorted(excluded_names)}")
            else:
                print("    Excluded from model (0): []")

        if debug_logs:
            print("Calculating statistics")
        num_bands = gdal.Open(next(iter(input_image_path_pairs.values()))).RasterCount
        all_bounds = {name: _get_gdal_bounds(path) for name, path in input_image_path_pairs.items()}
        overlapping_pairs = footprint_pairs(_find_overlaps(all_bounds), input_image_path_pairs, footprints)

        uses_pif = pif_method == "flood_from_match_points"
        local_pif_statistics = uses_pif and pif_stats_scope == "matched_windows"
        # Whole-image statistics are only needed when exporting adjustment metadata.
        need_whole_statistics = bool(save_adjustments) and not local_pif_statistics
        all_overlap_stats = {}
        if load_adjustments:
            for name_i, model_entry in loaded_model.items():
                if name_i not in input_image_path_pairs:
                    continue
                for name_j, bands in model_entry.get("overlap_stats", {}).items():
                    if name_j not in input_image_path_pairs:
                        continue
                    all_overlap_stats.setdefault(name_i, {})[name_j] = {
                        int(k.split("_")[1]): {
                            "mean": bands[k]["mean"],
                            "std": bands[k]["std"],
                            "size": bands[k]["size"],
                        }
                        for k in bands
                    }

        parallel_args = [
            (
                tile_thread_on,
                tile_thread_workers,
                num_bands,
                input_image_path_pairs[name_i],
                input_image_path_pairs[name_j],
                name_i,
                name_j,
                all_bounds[name_i],
                all_bounds[name_j],
                estimate_stats,
                vector_mask,
                nodata_val,
                debug_logs,
                (footprints.get(input_image_path_pairs[name_i]), footprints.get(input_image_path_pairs[name_j])),
            )
            for name_i, name_j in overlapping_pairs
            if not uses_pif and (
                name_i not in loaded_model
                or name_j not in loaded_model.get(name_i, {}).get("overlap_stats", {})
            )
        ]
        if parallel_args:
            _print_step_start("global_regression overlap statistics")
        overlap_statistics = _run_image_tasks(
            _overlap_stats_process_image, parallel_args,
            input_paths=[(arg[3], arg[4]) for arg in parallel_args], output_paths=[None for arg in parallel_args],
            parallel=image_threads_on, backend=image_backend, workers=image_thread_workers,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler, executor_factory=_get_executor,
        )
        for stats in overlap_statistics:
            for outer, inner in stats.items():
                all_overlap_stats.setdefault(outer, {}).update(inner)

        all_whole_stats = {
            name: {
                int(k.split("_")[1]): {
                    "mean": loaded_model[name]["whole_stats"][k]["mean"],
                    "std": loaded_model[name]["whole_stats"][k]["std"],
                    "size": loaded_model[name]["whole_stats"][k]["size"],
                }
                for k in loaded_model[name]["whole_stats"]
            }
            for name in input_image_path_pairs
            if name in loaded_model
        }

        parallel_args = [
            (
                tile_thread_on,
                tile_thread_workers,
                image_path,
                num_bands,
                image_name,
                estimate_stats,
                vector_mask,
                nodata_val,
                debug_logs,
                footprints.get(image_path),
            )
            for image_name, image_path in input_image_path_pairs.items()
            if need_whole_statistics and image_name not in loaded_model
        ]
        if parallel_args:
            _print_step_start("global_regression image statistics")
        whole_statistics = _run_image_tasks(
            _whole_stats_process_image, parallel_args,
            input_paths=[arg[2] for arg in parallel_args], output_paths=[None for arg in parallel_args],
            parallel=image_threads_on, backend=image_backend, workers=image_thread_workers,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler, executor_factory=_get_executor,
        )
        for stats in whole_statistics:
            all_whole_stats.update(stats)

        all_image_names = list(dict.fromkeys(input_image_names + list(loaded_model.keys())))
        num_total = len(all_image_names)
        if debug_logs:
            print(
                f"\nCreating model for {len(all_image_names)} total images from {len(included_names)} included:"
            )
            print(f"    {'ID':<4}\t{'Source':<6}\t{'Inclusion':<8}\tName")
            for i, name in enumerate(all_image_names):
                source = "load" if name in (matched | only_loaded) else "calc"
                included = "incl" if name in included_names else "excl"
                print(f"    {i:<4}\t{source:<6}\t{included:<8}\t{name}")

        if pif_method == "flood_from_match_points":
            if debug_logs:
                print("Using flood_from_match_points PIF adjustment parameters")
            all_params = Pif.flood_from_match_points(
                input_images=input_image_paths,
                input_footprints=input_footprints,
                input_image_names=input_image_names,
                included_names=included_names,
                overlapping_pairs=overlapping_pairs,
                calculation_dtype=calculation_dtype,
                custom_nodata_value=custom_nodata_value,
                red_band_index=pif_red_band_index,
                nir_band_index=pif_nir_band_index,
                vegetation_threshold=pif_vegetation_threshold,
                inz_threshold=pif_inz_threshold,
                region_radius=pif_region_radius,
                max_samples=pif_max_samples,
                min_samples=pif_min_samples,
                skip_overlap_when_not_enough_matches=skip_overlap_when_not_enough_matches,
                feature_method=pif_feature_method,
                load_ties=pif_load_ties,
                stats_scope=pif_stats_scope,
                coregister=pif_coregister,
                window_size=pif_window_size,
                estimate_stats=estimate_stats,
                tie_sampling_method=tie_sampling_method,
                tie_max_samples=tie_max_samples, tie_min_samples=tie_min_samples,
                tie_max_attempts=tie_max_attempts,
                tie_grid_spacing=tie_grid_spacing,
                tie_search_radius=tie_search_radius,
                tie_orb_max_features=tie_orb_max_features,
                tie_max_matches_per_window=tie_max_matches_per_window,
                tie_maximum_displacement=tie_maximum_displacement,
                tie_ransac_reprojection_threshold=tie_ransac_reprojection_threshold,
                _return_statistics=True,
                custom_mean_factor=custom_mean_factor,
                custom_std_factor=custom_std_factor,
                debug_logs=debug_logs,
                cache=cache,
                image_threads=image_threads,
                io_threads=io_threads,
                tile_threads=tile_threads,
                save_inz=pif_save_inz,
                concurrent_processing_backend=concurrent_processing_backend,
                dask_scheduler=dask_scheduler,
            )
            # Always use the successfully sampled pairs, including automatic
            # omission of pairs with no shared valid pixels.
            all_params, all_overlap_stats, pif_whole_stats = all_params
            if local_pif_statistics:
                all_whole_stats = pif_whole_stats
            overlapping_pairs = tuple(
                (i, j) for i, j in overlapping_pairs
                if j in all_overlap_stats.get(i, {})
            )
        else:
            all_params = _solve_global_model(
                num_bands,
                num_total,
                all_image_names,
                included_names,
                input_image_names,
                all_overlap_stats,
                all_whole_stats,
                custom_mean_factor,
                custom_std_factor,
                overlapping_pairs,
                debug_logs,
            )

        if save_adjustments:
            _save_adjustments(
                save_path=save_adjustments,
                input_image_names=list(input_image_path_pairs.keys()),
                all_params=all_params,
                all_whole_stats=all_whole_stats,
                all_overlap_stats=all_overlap_stats,
                num_bands=num_bands,
                calculation_dtype=calculation_dtype,
            )

        _print_step_start("global_regression apply adjustments")
        parallel_args = [
            (
                tile_thread_on,
                tile_thread_workers,
                name,
                img_path,
                output_image_path_pairs[name],
                np.array([all_params[b, 2 * idx, 0] for b in range(num_bands)]),
                np.array([all_params[b, 2 * idx + 1, 0] for b in range(num_bands)]),
                num_bands,
                nodata_val,
                window_size,
                output_dtype,
                calculation_dtype,
                save_as_cog,
                debug_logs,
                resume_from_outputs,
                footprints.get(img_path),
            )
            for idx, (name, img_path) in enumerate(input_image_path_pairs.items())
        ]
        _run_image_tasks(
            _apply_adjustments_process_image, parallel_args,
            input_paths=[arg[3] for arg in parallel_args],
            output_paths=[arg[4] for arg in parallel_args],
            parallel=image_threads_on,
            backend=image_backend, workers=image_thread_workers,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler, executor_factory=_get_executor,
        )

        if build_overviews and window_scales:
            compute_overviews(
                input_images_paths=output_image_paths,
                window_scales=window_scales,
                cache=cache,
                io_threads=io_threads,
                image_threads=image_threads,
                tile_threads=tile_threads,
                concurrent_processing_backend=concurrent_processing_backend,
                dask_scheduler=dask_scheduler,
                debug_logs=debug_logs,
            )
        return output_image_paths


    @staticmethod
    @reports_progress(worker_progress=True)
    @uses_executor
    @uses_writing_postfix
    @uses_compression
    def local_block_adjustment(
        input_images: Universal.SearchFolderOrListFiles,
        output_images: Universal.CreateInFolderOrListFiles,
        *,
        calculation_dtype: Universal.CalculationDtype = "float32",
        output_dtype: Universal.CustomOutputDtype = None,
        vector_mask: Universal.VectorMask = None,
        input_footprints: str | list[str] | None = None,
        debug_logs: Universal.DebugLogs = False,
        custom_nodata_value: Universal.CustomNodataValue = None,
        cache: Universal.Cache = None,
        image_threads: Universal.Threads = None,
        io_threads: Universal.Threads = None,
        tile_threads: Universal.Threads = None,
        concurrent_processing_backend: Universal.ConcurrentProcessingBackend = "process_pool",
        dask_scheduler: Universal.DaskScheduler = None,
        window_size: Universal.WindowSize = None,
        save_as_cog: Universal.SaveAsCog = False,
        number_of_blocks: int | Tuple[int, int] | str = 100,
        alpha: float = 1.0,
        correction_method: Literal["gamma", "linear", "offset"] = "offset",
        save_block_maps: Tuple[str, str] | None = None,
        load_block_maps: (
            Tuple[str, List[str]] | Tuple[str, None] | Tuple[None, List[str]] | None
        ) = None,
        override_bounds_canvas_coords: Tuple[float, float, float, float] | None = None,
        build_overviews: bool = False,
        window_scales: tuple[int, ...] | None = (2, 4, 8, 16, 32),
        resume_from_outputs: Literal["no", "yes", "validate"] = "no",
        executor=None,
        validity_writing_postfix: str | None = None,
        compression: bool = True,
    ) -> list:
        """Performs local radiometric adjustment on a set of raster images using block-based statistics.

Args:
    input_images (str | List[str], required): Defines input files from a glob path, folder, or list of paths. Specify like: "/input/files/*.tif", "/input/folder" (assumes *.tif), ["/input/one.tif", "/input/two.tif"].
    output_images (str | List[str], required): Defines output files from a template path, folder, or list of paths (with the same length as the input). Specify like: "/input/files/$.tif", "/input/folder" (assumes $_Global.tif), ["/input/one.tif", "/input/two.tif"].
    calculation_dtype (str, optional): Precision for internal calculations. Defaults to "float32".
    output_dtype (str | None, optional): Data type for output rasters. Defaults to input image dtype.
    input_footprints: Optional exact valid-data vector file(s) with image IDs. None keeps existing reads; regenerate after geometric changes.
    vector_mask (Tuple[Literal["include", "exclude"], str, Optional[str]] | None): Mask to limit stats calculation to specific areas in the format of a tuple with two or three items: literal "include" or "exclude" the mask area, str path to the vector file, optional str of field name in vector file that *includes* (can be substring) input image name to filter geometry by. Loaded stats won't have this applied to them. The matching solution is still applied to these areas in the output. Defaults to None for no mask.
    debug_logs (bool, optional): If True, prints debug info and progress. Defaults to False.
    custom_nodata_value (float | int | None, optional): Overrides detected NoData value. Defaults to None.
    cache (float | None): Controls GDAL cache size in GB. Defaults to preset cache size. Applied via GDAL_CACHEMAX.
    image_threads (Literal["cpu"] | int | None): Parallelism for per-image operations. "cpu" to get number of cores, int to assign number, and None to disable image level parallelism.
    io_threads (Literal["cpu"] | int | None): Parallelism for IO operations. "cpu" to get number of cores, int to assign number, and None to disable io level parallelism.
    tile_threads (Literal["cpu"] | int | None): "cpu" to get number of cores, int to assign number, and None to disable tile level parallelism.
    concurrent_processing_backend: Use a local process pool or an existing Dask cluster.
    dask_scheduler: Existing Dask scheduler as ("file", path) or ("address", address).
    window_size (int | None): Output image tile size. Defaults to input image tile size.
    save_as_cog (bool): If True, saves output as a Cloud-Optimized GeoTIFF using proper band and block order.
    number_of_blocks: Target grid, e.g. "3cnt" (blocks per input image), "100crs" (cell side in CRS units), or "[3,3]grd" (rows, columns over the canvas). Positive integers, (rows, columns) and "coefficient_of_variation" are also supported. Loaded block maps retain their grid.
    alpha (float, optional): Blending factor between reference and local means. Defaults to 1.0.
    correction_method (Literal["gamma", "linear", "offset"], optional): Local correction method. Defaults to "gamma". Offset is commended for images with negative values.
    save_block_maps (tuple[str, str] | None): (reference_tif, local_tif_template), e.g. ('reference.tif', 'blocks/$.tif'); '$' becomes the image basename; None disables saving.
    load_block_maps (tuple[str | None, list[str] | None] | None): (reference_tif, local_tifs), e.g. ('reference.tif', ['blocks/a.tif', 'blocks/b.tif']); either part can be None; missing files warn and missing maps are computed; existing maps must share dimensions and extent; local filenames must contain their input basename.
    override_bounds_canvas_coords (Tuple[float, float, float, float] | None): Manually set (min_x, min_y, max_x, max_y) bounds to override the computed/loaded canvas extent. If you wish to have a larger extent than the current images, you can manually set this, along with setting a fixed number of blocks, to anticipate images will expand beyond the current extent.
    build_overviews (bool, optional): If True, computes overviews. Defaults to False.
    window_scales: Overview decimation factors, default (2, 4, 8, 16, 32); None or an empty tuple disables overview creation.

Returns:
    List[str]: Paths to the locally adjusted output raster images."""
        _print_step_start("local_block_adjustment")
        Universal._validate(window_scales=window_scales)

        MatchValidation._validate_local_block_adjustment(
            number_of_blocks=number_of_blocks,
            alpha=alpha,
            correction_method=correction_method,
            save_block_maps=save_block_maps,
            load_block_maps=load_block_maps,
            override_bounds_canvas_coords=override_bounds_canvas_coords,
        )

        setup = Match._setup_images(
            input_images=input_images,
            output_images=output_images,
            default_output_pattern="$_Local.tif",
            calculation_dtype=calculation_dtype,
            output_dtype=output_dtype,
            vector_mask=vector_mask,
            debug_logs=debug_logs,
            custom_nodata_value=custom_nodata_value,
            cache=cache,
            image_threads=image_threads,
            io_threads=io_threads,
            tile_threads=tile_threads,
            window_size=window_size,
            save_as_cog=save_as_cog,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler,
        )
        input_image_paths = setup["input_image_paths"]
        output_image_paths = setup["output_image_paths"]
        input_image_names = setup["input_image_names"]
        input_image_path_pairs = setup["input_image_path_pairs"]
        output_image_path_pairs = setup["output_image_path_pairs"]
        output_dtype = setup["output_dtype"]
        nodata_val = setup["nodata_val"]
        image_backend = setup["image_backend"]
        image_threads_on = setup["image_threads_on"]
        image_thread_workers = setup["image_thread_workers"]
        tile_thread_on = setup["tile_thread_on"]
        tile_thread_workers = setup["tile_thread_workers"]
        from ..footprint_reads import load_footprints, footprint_pairs
        footprints = load_footprints(input_footprints, input_image_paths)
        reusable_output_paths = _resolve_reusable_output_paths(
            output_image_paths,
            resume_mode=resume_from_outputs,
            debug_logs=debug_logs,
            step_name="local_block_adjustment",
        )
        if len(reusable_output_paths) == len(output_image_paths):
            if debug_logs:
                print("All output images already exist and are reusable. Skipping processing.")
            return output_image_paths

        if debug_logs:
            print(f"Global nodata value: {nodata_val}")
        num_bands = gdal.Open(next(iter(input_image_path_pairs.values()))).RasterCount

        loaded_names = []
        if load_block_maps:
            (
                loaded_block_local_means,
                loaded_block_reference_mean,
                loaded_num_row,
                loaded_num_col,
                loaded_bounds_canvas_coords,
            ) = _get_pre_computed_block_maps(
                load_block_maps,
                calculation_dtype,
                debug_logs,
            )
            if loaded_num_row is None:
                load_block_maps = None
        if load_block_maps:
            loaded_names = list(loaded_block_local_means.keys())
            block_reference_mean = loaded_block_reference_mean
            matched = list(
                (
                    soft_matches := {
                        input_name: loaded_name
                        for input_name in input_image_names
                        for loaded_name in loaded_names
                        if loaded_name in input_name
                    }
                ).keys()
            )
            only_loaded = [l for l in loaded_names if not any(l in n for n in input_image_names)]
            only_input = [n for n in input_image_names if not any(l in n for l in loaded_names)]
        else:
            only_input = input_image_names
            matched = []
            only_loaded = []
            block_reference_mean = None

        if debug_logs:
            print(
                f"Total images: input images: {len(input_image_names)}, loaded local block maps: {len(loaded_names) if load_block_maps else 0}:"
            )
            print(f"    Matched local block maps (to override) ({len(matched)}):", sorted(matched))
            print(
                f"    Only in loaded local block maps (to use) ({len(only_loaded)}):",
                sorted(only_loaded),
            )
            print(f"    Only in input (to compute) ({len(only_input)}):", sorted(only_input))

        if save_block_maps:
            reference_map_path, local_map_path = save_block_maps

        if not override_bounds_canvas_coords:
            if not load_block_maps:
                bounds_canvas_coords = _get_bounding_rectangle(input_image_paths)
            else:
                bounds_canvas_coords = loaded_bounds_canvas_coords
        else:
            bounds_canvas_coords = override_bounds_canvas_coords
            if load_block_maps and bounds_canvas_coords != loaded_bounds_canvas_coords:
                raise ValueError(
                    "Override bounds canvas coordinates do not match loaded block maps bounds"
                )

        if not load_block_maps:
            mode, target = MatchValidation.parse_block_target(number_of_blocks)
            if mode == "coefficient_of_variation":
                num_row, num_col = _compute_mosaic_coefficient_of_variation(
                    input_image_paths, nodata_val, debug_logs
                )
            else:
                num_row, num_col = _resolve_block_grid(
                    mode, target, len(input_image_paths), bounds_canvas_coords,
                    compute_resolution(input_image_paths, "highest"),
                )
        else:
            num_row, num_col = loaded_num_row, loaded_num_col

        _print_step_start("local_block_adjustment block maps")
        local_blocks_to_calculate = {
            k: v for k, v in input_image_path_pairs.items() if k in only_input
        }
        local_blocks_to_load = {
            **{k: loaded_block_local_means[soft_matches[k]] for k in matched},
            **{k: loaded_block_local_means[k] for k in only_loaded},
        }
        if local_blocks_to_calculate:
            args = [
                (
                    name,
                    path,
                    bounds_canvas_coords,
                    num_row,
                    num_col,
                    num_bands,
                    debug_logs,
                    nodata_val,
                    calculation_dtype,
                    tile_thread_on,
                    tile_thread_workers,
                    vector_mask,
                    footprints.get(path),
                )
                for name, path in local_blocks_to_calculate.items()
            ]
            results = _run_image_tasks(
                _calculate_block_process_image, args,
                input_paths=[arg[1] for arg in args],
                output_paths=[None for arg in args],
                parallel=image_threads_on,
                backend=image_backend, workers=image_thread_workers,
                concurrent_processing_backend=concurrent_processing_backend,
                dask_scheduler=dask_scheduler, executor_factory=_get_executor,
            )
            block_local_means = {name: mean for name, mean in results}
            overlap = set(block_local_means) & set(local_blocks_to_load)
            if overlap:
                raise ValueError(f"Duplicate keys when merging loaded and computed blocks: {overlap}")
            block_local_means = {**block_local_means, **local_blocks_to_load}
        else:
            block_local_means = local_blocks_to_load

        if debug_logs:
            print("Computing reference block map")
        if block_reference_mean is None:
            block_reference_mean = _compute_reference_blocks(
                block_local_means,
                calculation_dtype,
            )

        if save_block_maps:
            srs = gdal.Open(input_image_paths[0], gdal.GA_ReadOnly).GetProjection()
            _download_block_map(
                np.nan_to_num(block_reference_mean, nan=nodata_val)
                if nodata_val is not None
                else block_reference_mean,
                bounds_canvas_coords,
                reference_map_path,
                srs,
                calculation_dtype,
                nodata_val,
                num_col,
                num_row,
            )
            for name, block_local_mean in block_local_means.items():
                _download_block_map(
                    np.nan_to_num(block_local_mean, nan=nodata_val)
                    if nodata_val is not None
                    else block_local_mean,
                    bounds_canvas_coords,
                    local_map_path.replace("$", name),
                    srs,
                    calculation_dtype,
                    nodata_val,
                    num_col,
                    num_row,
                )

        _print_step_start("local_block_adjustment apply adjustments")
        args = [
            (
                name,
                input_image_path_pairs[name],
                output_image_path_pairs[name],
                num_bands,
                block_reference_mean,
                block_local_means[name],
                bounds_canvas_coords,
                window_size,
                num_row,
                num_col,
                nodata_val,
                alpha,
                correction_method,
                calculation_dtype,
                _gdal_dtype_str_to_enum(output_dtype),
                debug_logs,
                tile_thread_on,
                tile_thread_workers,
                save_as_cog,
                resume_from_outputs,
                False,
                footprints.get(input_image_path_pairs[name]),
            )
            for name in input_image_path_pairs
        ]
        _run_image_tasks(
            _apply_local_adjustment_process_image, args,
            input_paths=[arg[1] for arg in args],
            output_paths=[arg[2] for arg in args],
            parallel=image_threads_on,
            backend=image_backend, workers=image_thread_workers,
            concurrent_processing_backend=concurrent_processing_backend,
            dask_scheduler=dask_scheduler, executor_factory=_get_executor,
        )

        if build_overviews and window_scales:
            compute_overviews(
                input_images_paths=output_image_paths,
                window_scales=window_scales,
                cache=cache,
                io_threads=io_threads,
                image_threads=image_threads,
                tile_threads=tile_threads,
                concurrent_processing_backend=concurrent_processing_backend,
                dask_scheduler=dask_scheduler,
                debug_logs=debug_logs,
            )
        return output_image_paths
