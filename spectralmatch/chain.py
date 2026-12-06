from .utils_progress import reports_progress
import os
import shutil
import tempfile
import math
import time

from datetime import datetime

from typing import Any, List, Literal, Tuple

from .utils_logging import _print_step_start

from .handlers import _resolve_paths
from .joint_coregistration import joint_coregistration
from .match.match import Match
from .seamline.seamline import Seamline
from .types_and_validation import Universal, Match as MatchValidation, Pipeline as PipelineValidation, Utils as UtilsValidation
from .utils import align_rasters, mask_rasters, merge_rasters

AutoCache = Universal.Cache | Literal["auto"]
AutoThreads = Universal.Threads | Literal["auto"]
PipelineStep = Literal[
    "joint_coregistration",
    "global_regression",
    "local_block_adjustment",
    "hm_mog",
    "spatial_latent_change",
    "align",
    "create_footprints",
    "postprocess_footprints",
    "voronoi_center_seamline",
    "weighted_seamline",
    "markov_seamline",
    "mask",
    "merge",
]
PIPELINE_STEP_ORDER: tuple[PipelineStep, ...] = (
    "joint_coregistration",
    "align",
    "global_regression",
    "local_block_adjustment",
    "hm_mog",
    "spatial_latent_change",
    "create_footprints",
    "postprocess_footprints",
    "voronoi_center_seamline",
    "weighted_seamline",
    "markov_seamline",
    "mask",
    "merge",
)

MULTI_RASTER_STEPS = {
    "joint_coregistration",
    "global_regression",
    "local_block_adjustment",
    "hm_mog",
    "spatial_latent_change",
    "align",
    "mask",
}
SEAMLINE_STEPS = {"voronoi_center_seamline", "weighted_seamline", "markov_seamline"}
FOOTPRINT_STEPS = {"create_footprints", "postprocess_footprints"}
DEFAULT_PIPELINE_STEPS: tuple[PipelineStep, ...] = (
    "joint_coregistration",
    "global_regression",
    "local_block_adjustment",
    "voronoi_center_seamline",
    "mask",
    "merge",
)
STEP_TEMP_OUTPUTS = {
    "joint_coregistration": os.path.join("coregistered"),
    "global_regression": os.path.join("global"),
    "local_block_adjustment": os.path.join("local"),
    "hm_mog": "hm_mog",
    "spatial_latent_change": "spatial_latent_change",
    "align": os.path.join("aligned"),
    "mask": os.path.join("clip"),
    "create_footprints": os.path.join("seamline", "Footprints.gpkg"),
    "postprocess_footprints": os.path.join("seamline", "ProcessedFootprints.gpkg"),
    "voronoi_center_seamline": os.path.join("seamline", "ImageMasks.gpkg"),
    "weighted_seamline": os.path.join("seamline", "ImageMasks.gpkg"),
    "markov_seamline": os.path.join("seamline", "ImageMasks.gpkg"),
}


@reports_progress(worker_progress=True)
def pipeline(
    shared_input_images: Universal.SearchFolderOrListFiles,
    shared_output_image_path: Universal.CreateInFolderOrListFiles,
    *,
    shared_temp_dir: str | None = None,
    delete_temp_dir: bool = True,
    delete_previous_step: bool = False,
    shared_resume_from_steps: Literal["no", "yes", "validate"] = "no",
    shared_debug_logs: Universal.DebugLogs = False,
    shared_cache: AutoCache = "auto",
    shared_custom_nodata_value: Universal.CustomNodataValue = None,
    shared_window_size: Universal.WindowSize = 1024,
    shared_window_scales: tuple[int, ...] | None = (2, 4, 8, 16, 32),
    shared_image_threads: AutoThreads = "auto",
    shared_io_threads: AutoThreads = "auto",
    shared_tile_threads: AutoThreads = "auto",
    shared_concurrent_processing_backend: Universal.ConcurrentProcessingBackend = "process_pool",
    shared_dask_scheduler: Universal.DaskScheduler = None,
    shared_calculation_dtype: Universal.CalculationDtype = "float32",
    shared_output_dtype: Universal.CustomOutputDtype = None,
    shared_save_as_cog: Universal.SaveAsCog = False,
    steps: list[PipelineStep] | tuple[PipelineStep, ...] = DEFAULT_PIPELINE_STEPS,
    joint_coregistration_moving_tie_method: Literal["orb", "elastix"] = "orb",
    joint_coregistration_fixed_images: list[str] | None = None,
    joint_coregistration_input_images_bands: list[int] = [1],
    joint_coregistration_fixed_images_bands: list[int] = [1],
    joint_coregistration_fixed_on_no_or_partial_overlap: Literal["error", "no_influence", "partial_influence"] = "partial_influence",
    joint_coregistration_fixed_tie_method: Literal["orb", "elastix"] = "elastix",
    joint_coregistration_tie_sampling_method: Literal["grid", "overlap_spread"] = "overlap_spread",
    joint_coregistration_tie_max_samples: int | str = "500crs",
    joint_coregistration_tie_min_samples: int | str = "1000crs",
    joint_coregistration_tie_max_attempts: int | None = None,
    joint_coregistration_tie_grid_spacing: float = 500.0,
    joint_coregistration_tie_search_radius: str = "128px",
    joint_coregistration_tie_orb_max_features: int = 100,
    joint_coregistration_tie_max_matches_per_window: int | None = 1,
    joint_coregistration_tie_maximum_displacement: float | None = None,
    joint_coregistration_tie_ransac_reprojection_threshold: float | None = None,
    joint_coregistration_tie_robust_loss: Literal["none", "huber", "soft_l1", "cauchy"] = "huber",
    joint_coregistration_tie_robust_loss_scale: float | None = None,
    joint_coregistration_tie_save_path: str | None = None,
    joint_coregistration_tie_save_crs_path: str | None = None,
    joint_coregistration_tie_load_path: str | None = None,
    joint_coregistration_global_model: Literal["none", "translation", "similarity", "affine"] = "translation",
    joint_coregistration_global_image_movement_penalty_weights: dict[str, float] | None = None,
    joint_coregistration_global_tie_alignment_strength: float | str = 1.0,
    joint_coregistration_local_model: Literal["none", "bilinear", "piecewise_affine"] = "piecewise_affine",
    joint_coregistration_local_image_movement_penalty_weights: dict[str, float] | None = None,
    joint_coregistration_local_tie_alignment_strength: float | str = 1.0,
    joint_coregistration_local_grid_spacing: float = 500.0,
    joint_coregistration_local_smoothness_weight: float = 1.0,
    joint_coregistration_local_bending_weight: float = 1.0,
    joint_coregistration_local_anchor_falloff_distance: float = 500.0,
    joint_coregistration_resampling_method: Literal["nearest", "bilinear", "cubic", "lanczos"] = "bilinear",
    joint_coregistration_tap: bool = False,
    joint_coregistration_resolution: Universal.Resolution = None,
    joint_coregistration_build_overviews: bool = False,
    align_rasters_resampling_method: Literal["nearest", "bilinear", "cubic"] = "bilinear",
    align_rasters_tap: bool = False,
    align_rasters_resolution: Universal.Resolution = None,
    global_regression_vector_mask: Universal.VectorMask = None,
    global_regression_estimate_stats: bool = True,
    global_regression_specify_model_images: MatchValidation.SpecifyModelImages = None,
    global_regression_custom_mean_factor: float = 1.0,
    global_regression_custom_std_factor: float = 1.0,
    global_regression_save_adjustments: str | None = None,
    global_regression_load_adjustments: str | None = None,
    global_regression_tie_sampling_method: Literal["grid", "overlap_spread"] = "overlap_spread",
    global_regression_tie_max_samples: int | str = "500crs",
    global_regression_tie_min_samples: int | str = "1000crs",
    global_regression_tie_max_attempts: int | None = None,
    global_regression_pif_method: Literal["entire", "flood_from_match_points"] = "flood_from_match_points",
    global_regression_pif_coregister: bool = False,
    global_regression_pif_red_band_index: int | None = None,
    global_regression_pif_nir_band_index: int | None = None,
    global_regression_pif_vegetation_threshold: float = 0.2,
    global_regression_pif_inz_threshold: float = 0.25,
    global_regression_pif_region_radius: int = 5,
    global_regression_pif_max_samples: int | None = 10000,
    global_regression_pif_min_samples: int | None = 10,
    global_regression_pif_feature_method: Literal["orb"] = "orb",
    global_regression_pif_load_ties: str | None = None,
    global_regression_pif_save_inz: str | None = None,
    global_regression_build_overviews: bool = False,
    spatial_latent_change_sample_window_size: str = "10crs",
    spatial_latent_change_sample_spacing: float = 10.0,
    spatial_latent_change_spatial_grid_spacing: float | Literal["auto"] = 500.0,
    spatial_latent_change_spatial_window_radius: float | Literal["auto"] = 750.0,
    spatial_latent_change_spatial_taper: list[tuple[float, float]] | None = None,
    spatial_latent_change_spectral_taper: list[tuple[float, float]] | None = None,
    spatial_latent_change_max_samples: int = 65536,
    spatial_latent_change_min_overlap_area: float = 0.0,
    spatial_latent_change_max_iterations: int = 50,
    spatial_latent_change_joint_identity_weight: float | Literal["auto"] = 0.01,
    spatial_latent_change_scene_strength: float | str = 1.0,
    spatial_latent_change_local_strength: float | str = 1.0,
    spatial_latent_change_spatial_strength: float | str = 1.0,
    spatial_latent_change_spectral_strength: float | str = 1.0,
    spatial_latent_change_support_strength: float | str = 1.0,
    spatial_latent_change_auto_options: dict | None = None,
    spatial_latent_change_input_footprints: str | list[str] | None = None,
    spatial_latent_change_vector_mask: Universal.VectorMask = None,
    spatial_latent_change_build_overviews: bool = False,
    hm_mog_reference_index: int = 1,
    hm_mog_max_samples: int = 65536,
    hm_mog_min_overlap_area: float = 0.0,
    hm_mog_max_iterations: int = 10,
    hm_mog_lookup_mode: Literal["integer"] = "integer",
    hm_mog_target_mode: Literal["reference", "joint"] = "reference",
    hm_mog_joint_identity_weight: float = 0.01,
    hm_mog_vector_mask: Universal.VectorMask = None,
    hm_mog_build_overviews: bool = False,
    local_block_adjustment_vector_mask: Universal.VectorMask = None,
    local_block_adjustment_number_of_blocks: int | Tuple[int, int] | Literal["coefficient_of_variation"] = 100,
    local_block_adjustment_alpha: float = 1.0,
    local_block_adjustment_correction_method: Literal["gamma", "linear", "offset"] = "offset",
    local_block_adjustment_save_block_maps: Tuple[str, str] | None = None,
    local_block_adjustment_load_block_maps: Tuple[str, List[str]] | Tuple[str, None] | Tuple[None, List[str]] | None = None,
    local_block_adjustment_override_bounds_canvas_coords: Tuple[float, float, float, float] | None = None,
    local_block_adjustment_build_overviews: bool = False,
    create_footprints_metadata_csv: str | None = None,
    create_footprints_metadata_image_field_name: str = "image",
    create_footprints_image_field_name: str = "image",
    create_footprints_output_layer: str = "footprints",
    create_footprints_band: int = 1,
    create_footprints_eight_connected: bool = True,
    postprocess_footprints_input_polygons: str | None = None,
    postprocess_footprints_input_layer: str | None = "footprints",
    postprocess_footprints_output_layer: str = "footprints",
    postprocess_footprints_hole_edge_distance: float = 800,
    postprocess_footprints_hole_to_hole_distance: float = 800,
    postprocess_footprints_hole_relative_edge_distance: float | None = None,
    postprocess_footprints_hole_cut_width: int | Literal["hole_size", "maximum_inscribed_circle"] = "maximum_inscribed_circle",
    postprocess_footprints_hole_cut_method: Literal["corridor", "buffer"] = "corridor",
    postprocess_footprints_simplify_smoothing_radius: float = 240,
    postprocess_footprints_simplify_tolerance: float = 120,
    postprocess_footprints_simplify_area_weight: float = 0.5,
    postprocess_footprints_filter_area_size: float | None = None,
    postprocess_footprints_filter_area_rank: int | None = 1,
    voronoi_center_seamline_aoi_path: str | None = None,
    voronoi_center_seamline_input_images: Universal.SearchFolderOrListFiles | None = None,
    voronoi_center_seamline_input_polygons: str | None = None,
    voronoi_center_seamline_input_layer: str | None = "footprints",
    voronoi_center_seamline_output_layer: str = "seamlines",
    voronoi_center_seamline_image_field_name: str = "image",
    voronoi_center_seamline_min_point_spacing: float = 10,
    voronoi_center_seamline_min_cut_length: float = 0,
    voronoi_center_seamline_debug_vectors_path: str | None = None,
    weighted_seamline_input_images: Universal.SearchFolderOrListFiles | None = None,
    weighted_seamline_input_polygons: str | None = None,
    weighted_seamline_rank_function: str | None = None,
    weighted_seamline_image_field_name: str = "image",
    weighted_seamline_input_layer: str | None = "footprints",
    weighted_seamline_output_layer: str = "seamlines",
    weighted_seamline_rank_descending: bool = True,
    markov_seamline_input_images: Universal.SearchFolderOrListFiles | None = None,
    markov_seamline_input_footprints: str | None = None,
    markov_seamline_input_layer: str | None = "footprints",
    markov_seamline_output_layer: str = "seamlines",
    markov_seamline_image_field_name: str = "image",
    markov_seamline_triangle_cost: str = "0",
    markov_seamline_edge_cost: str = ('{stat:edge_length} * (laplacian_difference(gsds=["native"], bands=[1]) + '
                                     '0.25 * laplacian_magnitude(gsds=[100], bands=[1]))'),
    markov_seamline_foreground_path: str | None = None,
    markov_seamline_foreground_layer: str | None = None,
    markov_seamline_initial_seam: str | None = None,
    markov_seamline_seam_grid_levels: list | None = None,
    markov_seamline_mesh_max_edge_length_by_seam_distance: dict | list | None = None,
    markov_seamline_seam_exploration_fraction: float = 0.1,
    markov_seamline_sampling_batch_memory_mb: float = 256,
    markov_seamline_sampling_workers: int = 1,
    markov_seamline_quadtree_max_images_per_leaf: int = 16,
    markov_seamline_quadtree_overlap: float = 0.1,
    markov_seamline_quadtree_max_depth: int = 8,
    markov_seamline_solver_max_iterations: int = 50,
    mask_rasters_vector_mask: Universal.VectorMask = None,
    mask_rasters_include_touched_pixels: bool = True,
    merge_rasters_output_tiles: bool = False,
    merge_rasters_resolution: Literal["highest", "average", "lowest"] | int | float = "highest",
    merge_rasters_overlap: int = 0,
    merge_rasters_build_overviews: bool = False,
    merge_rasters_resampling_method: Literal["nearest", "near", "bilinear", "cubic", "cubicspline", "lanczos"] = "nearest",
    merge_rasters_custom_tiles_csv: str | None = None,
    merge_rasters_create_vrts: str = "MergedImage.vrt",
) -> dict[str, Any]:
    """
    Run the spectral matching workflow as an ordered pipeline.

    ``steps`` defines the exact step order. Intermediate outputs are written inside the pipeline temp directory. The final step writes to ``shared_output_image_path``:

    - If the final step writes multiple rasters, ``shared_output_image_path`` must be a folder, a template containing ``$``, or a list of paths.
    - If the final step is merge with merge_rasters_output_tiles=True, ``shared_output_image_path`` must be a folder without ``$``; the result's output is that folder.
    - If the final step writes a single raster or vector, it must be a single file path without ``$``.

    Seamline masking defaults to ``mask_rasters_include_touched_pixels=True`` to retain edge pixels across differing input grids and prevent sparse NoData cracks after merging. Set False for strict pixel-center cutlines. Original raster NoData remains excluded.

    Other step-specific options use the underlying function's types and defaults. Shared cache and worker settings additionally support "auto" and default to it; shared_window_size defaults to 1024. Required inputs for optional steps are required only when selecting those steps.

    Select ``create_footprints`` followed by ``postprocess_footprints`` before any seamline step to prepare its polygons. Markov seamlines require registered, color-corrected rasters in a common projected CRS. These steps retain the current rasters for later masking and merging. Polygon paths and layer names flow between steps unless an explicit input overrides them. Postprocessing is opt-in because its distances require a suitable projected CRS and tuning for the imagery.

    Args:
        shared_window_scales: Overview factors shared by all steps with build_overviews enabled, default (2, 4, 8, 16, 32); None or an empty tuple disables overview creation for those steps.
        shared_window_size: Processing window size; for tiled merge, also the output tile width and height in pixels, default 1024.
        shared_image_threads: Workers across images in other steps and across output tiles in tiled merge; single-file merge does not use this setting.
        shared_concurrent_processing_backend: Shared process_pool or dask backend; forwarded to merge only with merge_rasters_output_tiles=True.
        shared_dask_scheduler: Shared Dask scheduler; forwarded to merge only with merge_rasters_output_tiles=True.
        shared_resume_from_steps: Shared resume mode: "no" overwrites, "yes" skips existing outputs, and "validate" checks existing outputs before reuse; tiled merge applies this to existing tiles in the output folder.
        global_regression_pif_coregister: Enable residual pair alignment before PIF statistics; default False for already aligned imagery.
        global_regression_pif_method: PIF selection method, default "flood_from_match_points", matching Match.global_regression.
        global_regression_pif_max_samples: Maximum number of PIF samples, default 10000; None disables the cap.
        global_regression_pif_min_samples: Minimum number of PIF samples, default 10.
        create_footprints_metadata_csv: Optional CSV with image-level ranking attributes; every image must match exactly one row, default None.
        create_footprints_metadata_image_field_name: CSV column containing the image basename as a case-insensitive literal substring, default "image".
        create_footprints_image_field_name: Image identifier field for generated footprints, default "image"; use the same field name in the seamline step.
        create_footprints_output_layer: Output GeoPackage layer for generated footprints, default "footprints".
        create_footprints_band: One-based raster band whose validity mask defines the footprints, default 1.
        create_footprints_eight_connected: Use eight-connected polygonization, default True; False uses four-connected polygonization.
        postprocess_footprints_input_polygons: Explicit input polygon path; None uses the preceding footprint step's output.
        postprocess_footprints_input_layer: Defaults to "footprints" for explicit polygons; None selects their first layer; either inherits the preceding footprint step's layer when using its polygons.
        postprocess_footprints_output_layer: Output GeoPackage layer for processed footprints, default "footprints".
        postprocess_footprints_hole_edge_distance: Maximum hole-to-edge distance in projected CRS units, default 800; 0 disables only edge cuts.
        postprocess_footprints_hole_to_hole_distance: Maximum distance between original holes in the same polygon component, default 800; 0 disables only hole-pair cuts.
        postprocess_footprints_hole_relative_edge_distance: Optional edge-only limit on distance divided by sqrt(hole_area / pi), default None.
        postprocess_footprints_hole_cut_width: Positive integer width, "hole_size" for the largest diameter, or "maximum_inscribed_circle" (default) for the inscribed diameter. Applies to both cut types; pairs use the smaller width.
        postprocess_footprints_hole_cut_method: Hole cutting method, "corridor" (default) or "buffer".
        postprocess_footprints_simplify_smoothing_radius: Inward smoothing radius in projected CRS units, default 240; 0 disables smoothing.
        postprocess_footprints_simplify_tolerance: Maximum inward simplification deviation in projected CRS units, default 120; 0 disables simplification.
        postprocess_footprints_simplify_area_weight: Area retention weight in [0, 1], default 0.5.
        postprocess_footprints_filter_area_size: Optional minimum component area in squared CRS units, default None.
        postprocess_footprints_filter_area_rank: Keep the largest N components for positive N or smallest abs(N) for negative N; 0 or None keeps all; default 1.
        voronoi_center_seamline_input_images: Optional raster folder, glob or paths for substring footprint matching; None infers names from the polygon field.
        voronoi_center_seamline_input_polygons: Explicit input polygon path; None uses the preceding footprint step's output or creates footprints from the current images if no footprint step has run.
        voronoi_center_seamline_input_layer: Defaults to "footprints" for explicit polygons; None selects their first layer; either inherits the preceding footprint step's layer when using its polygons.
        voronoi_center_seamline_output_layer: Output GeoPackage layer name for Voronoi seamlines; default "seamlines".
        weighted_seamline_input_images: Optional raster folder, glob or paths for substring footprint matching; None infers names from the polygon field.
        weighted_seamline_input_polygons: Explicit input polygon path; None uses the preceding footprint step's output. One of these sources is required for weighted_seamline.
        weighted_seamline_input_layer: Defaults to "footprints" for explicit polygons; None selects their first layer; either inherits the preceding footprint step's layer when using its polygons.
        weighted_seamline_rank_function: Ranking expression, required when steps includes weighted_seamline.
        markov_seamline_input_images: Optional raster folder, glob or paths; None uses the current pipeline rasters.
        markov_seamline_input_footprints: Explicit footprint path; None uses preceding footprint steps, or polygonizes current raster valid-data masks if no footprints have been generated.
        markov_seamline_input_layer: Defaults to "footprints" for explicit footprints; None selects their first layer. When using preceding footprints, the default or None inherits their layer name.
        markov_seamline_output_layer: Output polygon layer name; defaults to "seamlines".
        markov_seamline_image_field_name: Footprint field containing each input basename without extension as a substring; matching pieces are dissolved using first-match attributes; defaults to "image".
        markov_seamline_triangle_cost: Raw per-face/image expression; lower is better, default "0".
        markov_seamline_edge_cost: Raw per-cut-edge expression; defaults to native Laplacian difference plus 0.25 times magnitude at 100 CRS units.
        markov_seamline_foreground_path: Optional polygon mask forbidding seams through protected interiors; infeasible coverage raises ValueError.
        markov_seamline_foreground_layer: Optional layer in foreground_path; None reads the default layer.
        markov_seamline_initial_seam: Optional coverage_growth initializer for the first grid level.
        markov_seamline_seam_grid_levels: Ordered mesh, corridor, sampling and IDW settings in projected CRS units.
        markov_seamline_mesh_max_edge_length_by_seam_distance: Legacy distance-to-size mesh profile.
        markov_seamline_seam_exploration_fraction: Additional fresh-edge fraction per mesh pass (0.1).
        markov_seamline_sampling_batch_memory_mb: Temporary sample-buffer target per worker (256).
        markov_seamline_sampling_workers: Dedicated source sampling processes for the root and refinement levels.
        markov_seamline_quadtree_max_images_per_leaf: Positive label-count target for quadtree leaves; defaults to 16.
        markov_seamline_quadtree_overlap: Child-block overlap fraction in (0, 0.5); defaults to 0.1.
        markov_seamline_quadtree_max_depth: Nonnegative quadtree subdivision limit; defaults to 8.
        markov_seamline_solver_max_iterations: Positive graph-cut sweep limit per solve; defaults to 50; reaching the limit warns.
        merge_rasters_output_tiles: Create GeoTIFF tiles with gdal_retile in shared_output_image_path instead of a single GeoTIFF, default False.
        joint_coregistration_resolution: Shared pixel size strategy (highest, average, lowest), positive int or float pixel size in CRS units, or None to preserve native resolution.
        joint_coregistration_moving_tie_method: Matcher between non-fixed inputs: 'orb' (default) or 'elastix'.
        joint_coregistration_fixed_tie_method: Matcher involving fixed_images: 'elastix' (default) or 'orb'; unused without fixed images.
        joint_coregistration_fixed_images: Read-only reference raster paths supplied separately from moving inputs.
        joint_coregistration_input_images_bands: One-based moving-image matching bands; default [1]. Multiple bands are averaged into grayscale.
        joint_coregistration_fixed_images_bands: One-based reference matching bands; default [1]. Multiple bands are averaged into grayscale.
        joint_coregistration_fixed_on_no_or_partial_overlap: Valid-data coverage policy: partial_influence (default), no_influence, or error.
        joint_coregistration_tie_sampling_method: Search placement, default 'overlap_spread'; 'grid' or 'overlap_spread'.
        joint_coregistration_tie_max_samples: Accepted matched-pair goal for overlap_spread; default '500crs' (one per 500 x 500 square CRS units).
        joint_coregistration_tie_min_samples: Required accepted matched pairs for overlap_spread; default '1000crs'.
        joint_coregistration_tie_max_attempts: Search-center limit; None uses max(100, 10 * resolved goal).
        global_regression_tie_sampling_method: Search placement, default 'overlap_spread'; 'grid' or 'overlap_spread'.
        global_regression_tie_max_samples: Accepted matched-pair goal for overlap_spread; default '500crs' (one per 500 x 500 square CRS units).
        global_regression_tie_min_samples: Required accepted matched pairs for overlap_spread; default '1000crs'.
        global_regression_tie_max_attempts: Search-center limit; None uses max(100, 10 * resolved goal).
        joint_coregistration_tie_grid_spacing: Positive CRS-unit distance between ORB search centers; default 500.0; independent of joint_coregistration_local_grid_spacing.
        joint_coregistration_tie_search_radius: Square ORB read-window half-width as a positive number followed by 'crs' or 'px'. Default '128px' uses the coarser input resolution, giving approximately 256-by-256-pixel windows before overlap clipping.
        joint_coregistration_tie_orb_max_features: Positive int ORB detection cap per image per window; default 100.
        joint_coregistration_tie_max_matches_per_window: Positive int selected-match cap per search window per image pair; default 1; None keeps all surviving matches.
        joint_coregistration_tie_maximum_displacement: Positive CRS-unit distance limiting detected match displacement; None disables the limit.
        joint_coregistration_tie_ransac_reprojection_threshold: Positive CRS-unit inlier threshold; None uses three pixels at the coarser input resolution.
        joint_coregistration_tie_robust_loss: 'none', 'huber' (default), 'soft_l1', or 'cauchy'; downweights inconsistent ties in both alignment stages.
        joint_coregistration_tie_robust_loss_scale: Positive CRS-unit distance for both alignment stages; None uses the median pair RANSAC threshold, or 1.0 without pairs.
        joint_coregistration_tie_save_path: str output path for selected tie-point JSON in original zero-based pixel coordinates; None disables saving.
        joint_coregistration_tie_save_crs_path: str vector output path such as 'ties.gpkg' or 'ties.geojson', or None; saves both selected points per tie in the original input CRS, linked by tie_id.
        joint_coregistration_tie_load_path: str selected tie-point JSON path or None; reuses saved pairs directly; a missing file warns and loads nothing.
        joint_coregistration_global_image_movement_penalty_weights: Ordered dict[str, positive float] of wcmatch.glob basename patterns; first match wins; unmatched images and None use 1; larger weights resist global movement.
        joint_coregistration_global_tie_alignment_strength: Number in [0, 1] for all images or JSON object string such as '{"base": 0, "*": 1}'; first matching basename rule wins; unmatched images use 1; scales solved global corrections.
        joint_coregistration_local_image_movement_penalty_weights: Ordered dict[str, positive float] of wcmatch.glob basename patterns; first match wins; unmatched images and None use 1; larger weights resist local deformation.
        joint_coregistration_local_tie_alignment_strength: Number in [0, 1] for all images or JSON object string such as '{"base": 0, "*": 1}'; first matching basename rule wins; unmatched images use 1; scales solved local displacements.
        global_regression_load_adjustments: str statistics JSON path or None; a missing file warns and computes fresh statistics.
        global_regression_pif_load_ties: str selected tie-point JSON path or None; a missing file warns and detects PIF seed matches normally.
        local_block_adjustment_load_block_maps: (reference_tif_or_None, list_of_local_tifs_or_None) or None; missing files warn and their maps are computed.
        align_rasters_resolution: Shared pixel size strategy (highest, average, lowest), positive int or float pixel size in CRS units, or None to preserve native resolution.
        merge_rasters_resolution: Merge resolution strategy (highest, average, lowest) or a positive int or float specifying square output pixels in CRS units for either merge mode; default highest.
        merge_rasters_overlap: Overlap in pixels between output tiles, default 0; nonzero values require tiled merge and must be smaller than shared_window_size.
        merge_rasters_build_overviews: Build overviews using shared_window_scales, default False; tiled merge writes GDAL external .vrt.ovr overviews of the complete mosaic.
        merge_rasters_resampling_method: Resampling for both merge modes: nearest (or near), bilinear, cubic, cubicspline, or lanczos, default nearest.
        merge_rasters_custom_tiles_csv: Optional .csv filename within the tile folder; GDAL writes a headerless, semicolon-delimited index with columns tilename;minx;maxx;miny;maxy in the output CRS; requires tiled merge.
        merge_rasters_create_vrts: VRT filename within the tile folder, default "MergedImage.vrt"; builds external .vrt.ovr overviews when requested; a custom name requires tiled merge.
    """
    _print_step_start("pipeline")
    Universal._validate(window_scales=shared_window_scales)
    resolved_steps = _validate_pipeline_steps(steps)
    last_step = resolved_steps[-1] if resolved_steps else None
    _validate_shared_output_for_last_step(
        shared_output_image_path=shared_output_image_path,
        last_step=last_step,
        merge_rasters_output_tiles=merge_rasters_output_tiles,
    )
    if "merge" in resolved_steps:
        UtilsValidation._validate_merge_rasters(
            output_tiles=merge_rasters_output_tiles,
            output_image_path=shared_output_image_path,
            resolution=merge_rasters_resolution,
            overlap=merge_rasters_overlap,
            window_size=shared_window_size,
            window_scales=shared_window_scales,
            build_overviews=merge_rasters_build_overviews,
            resampling_method=merge_rasters_resampling_method,
            custom_tiles_csv=merge_rasters_custom_tiles_csv,
            create_vrts=merge_rasters_create_vrts,
            resume_from_outputs=shared_resume_from_steps,
        )
    temp_dir = shared_temp_dir or tempfile.mkdtemp(prefix="spectralmatch_pipeline_")
    if delete_temp_dir and os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    input_image_paths = _resolve_paths(
        "search", shared_input_images, kwargs={"default_file_pattern": "*.tif"}
    )
    shared_cache, shared_image_threads, shared_io_threads, shared_tile_threads = (
        _resolve_auto_shared_settings(
            shared_input_images=shared_input_images,
            shared_cache=shared_cache,
            shared_image_threads=shared_image_threads,
            shared_io_threads=shared_io_threads,
            shared_tile_threads=shared_tile_threads,
            shared_debug_logs=shared_debug_logs,
        )
    )
    PipelineValidation._validate_shared_pipeline(
        shared_output_image_path=shared_output_image_path,
        shared_temp_dir=shared_temp_dir,
        delete_temp_dir=delete_temp_dir,
        delete_previous_step=delete_previous_step,
        shared_resume_from_steps=shared_resume_from_steps,
    )
    Universal._validate(
        input_images=shared_input_images,
        debug_logs=shared_debug_logs,
        window_size=shared_window_size,
        custom_nodata_value=shared_custom_nodata_value,
        calculation_dtype=shared_calculation_dtype,
        output_dtype=shared_output_dtype,
        cache=shared_cache,
        image_threads=shared_image_threads,
        io_threads=shared_io_threads,
        tile_threads=shared_tile_threads,
        save_as_cog=shared_save_as_cog,
        concurrent_processing_backend=shared_concurrent_processing_backend,
        dask_scheduler=shared_dask_scheduler,
    )

    start_dt = datetime.now()
    start_perf = time.perf_counter()
    print(f"Pipeline start: {start_dt.isoformat(timespec='seconds')}")
    print(f"Pipeline temp dir: {temp_dir}")
    print(f"Number of input images: {len(input_image_paths)}")

    current_images: Universal.SearchFolderOrListFiles = shared_input_images
    current_polygons: str | None = None
    current_polygon_layer: str | None = None
    seamline_mask_path: str | None = None
    seamline_mask_image_field_name: str | None = None
    previous_cleanup_paths: list[str] = []

    results: dict[str, Any] = {
        "temp_dir": temp_dir,
        "input_images": shared_input_images,
        "resolved_shared_cache": shared_cache,
        "resolved_shared_image_threads": shared_image_threads,
        "resolved_shared_io_threads": shared_io_threads,
        "resolved_shared_tile_threads": shared_tile_threads,
        "shared_concurrent_processing_backend": shared_concurrent_processing_backend,
        "shared_dask_scheduler": shared_dask_scheduler,
        "num_input_images": len(input_image_paths),
        "start_time": start_dt.isoformat(timespec="seconds"),
        "steps": resolved_steps,
        "shared_resume_from_steps": shared_resume_from_steps,
    }

    try:
        for step_index, step_name in enumerate(resolved_steps):
            is_last_step = step_index == len(resolved_steps) - 1
            step_cleanup_paths: list[str] = []

            if step_name == "joint_coregistration":
                output_images = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_images = joint_coregistration(
                    input_images=current_images,
                    output_images=output_images,
                    moving_tie_method=joint_coregistration_moving_tie_method,
                    fixed_images=joint_coregistration_fixed_images,
                    input_images_bands=joint_coregistration_input_images_bands,
                    fixed_images_bands=joint_coregistration_fixed_images_bands,
                    fixed_on_no_or_partial_overlap=joint_coregistration_fixed_on_no_or_partial_overlap,
                    fixed_tie_method=joint_coregistration_fixed_tie_method,
                    tie_sampling_method=joint_coregistration_tie_sampling_method,
                    tie_max_samples=joint_coregistration_tie_max_samples,
                    tie_min_samples=joint_coregistration_tie_min_samples,
                    tie_max_attempts=joint_coregistration_tie_max_attempts,
                    tie_grid_spacing=joint_coregistration_tie_grid_spacing,
                    tie_search_radius=joint_coregistration_tie_search_radius,
                    tie_orb_max_features=joint_coregistration_tie_orb_max_features,
                    tie_max_matches_per_window=joint_coregistration_tie_max_matches_per_window,
                    tie_maximum_displacement=joint_coregistration_tie_maximum_displacement,
                    tie_ransac_reprojection_threshold=joint_coregistration_tie_ransac_reprojection_threshold,
                    tie_robust_loss=joint_coregistration_tie_robust_loss,
                    tie_robust_loss_scale=joint_coregistration_tie_robust_loss_scale,
                    tie_save_path=joint_coregistration_tie_save_path,
                    tie_save_crs_path=joint_coregistration_tie_save_crs_path,
                    tie_load_path=joint_coregistration_tie_load_path,
                    global_model=joint_coregistration_global_model,
                    global_image_movement_penalty_weights=joint_coregistration_global_image_movement_penalty_weights,
                    global_tie_alignment_strength=joint_coregistration_global_tie_alignment_strength,
                    local_model=joint_coregistration_local_model,
                    local_image_movement_penalty_weights=joint_coregistration_local_image_movement_penalty_weights,
                    local_tie_alignment_strength=joint_coregistration_local_tie_alignment_strength,
                    local_grid_spacing=joint_coregistration_local_grid_spacing,
                    local_smoothness_weight=joint_coregistration_local_smoothness_weight,
                    local_bending_weight=joint_coregistration_local_bending_weight,
                    local_anchor_falloff_distance=joint_coregistration_local_anchor_falloff_distance,
                    resampling_method=joint_coregistration_resampling_method,
                    tap=joint_coregistration_tap,
                    resolution=joint_coregistration_resolution,
                    output_dtype=shared_output_dtype,
                    custom_nodata_value=shared_custom_nodata_value,
                    window_size=shared_window_size,
                    save_as_cog=shared_save_as_cog,
                    build_overviews=joint_coregistration_build_overviews,
                    window_scales=shared_window_scales,
                    cache=shared_cache,
                    image_threads=shared_image_threads,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    debug_logs=shared_debug_logs,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["joint_coregistration"] = current_images
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_images, temp_dir
                )

            elif step_name == "global_regression":
                output_images = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_images = Match.global_regression(
                    input_images=current_images,
                    output_images=output_images,
                    calculation_dtype=shared_calculation_dtype,
                    output_dtype=shared_output_dtype,
                    vector_mask=global_regression_vector_mask,
                    debug_logs=shared_debug_logs,
                    custom_nodata_value=shared_custom_nodata_value,
                    cache=shared_cache,
                    image_threads=shared_image_threads,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    window_size=shared_window_size,
                    save_as_cog=shared_save_as_cog,
                    estimate_stats=global_regression_estimate_stats,
                    specify_model_images=global_regression_specify_model_images,
                    custom_mean_factor=global_regression_custom_mean_factor,
                    custom_std_factor=global_regression_custom_std_factor,
                    save_adjustments=global_regression_save_adjustments,
                    load_adjustments=global_regression_load_adjustments,
                    tie_sampling_method=global_regression_tie_sampling_method,
                    tie_max_samples=global_regression_tie_max_samples,
                    tie_min_samples=global_regression_tie_min_samples,
                    tie_max_attempts=global_regression_tie_max_attempts,
                    pif_method=global_regression_pif_method,
                    pif_coregister=global_regression_pif_coregister,
                    pif_red_band_index=global_regression_pif_red_band_index,
                    pif_nir_band_index=global_regression_pif_nir_band_index,
                    pif_vegetation_threshold=global_regression_pif_vegetation_threshold,
                    pif_inz_threshold=global_regression_pif_inz_threshold,
                    pif_region_radius=global_regression_pif_region_radius,
                    pif_max_samples=global_regression_pif_max_samples,
                    pif_min_samples=global_regression_pif_min_samples,
                    pif_feature_method=global_regression_pif_feature_method,
                    pif_load_ties=global_regression_pif_load_ties,
                    pif_save_inz=global_regression_pif_save_inz,
                    build_overviews=global_regression_build_overviews,
                    window_scales=shared_window_scales,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["global_regression"] = current_images
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_images, temp_dir
                )

            elif step_name == "local_block_adjustment":
                output_images = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_images = Match.local_block_adjustment(
                    input_images=current_images,
                    output_images=output_images,
                    calculation_dtype=shared_calculation_dtype,
                    output_dtype=shared_output_dtype,
                    vector_mask=local_block_adjustment_vector_mask,
                    debug_logs=shared_debug_logs,
                    custom_nodata_value=shared_custom_nodata_value,
                    cache=shared_cache,
                    image_threads=shared_image_threads,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    window_size=shared_window_size,
                    save_as_cog=shared_save_as_cog,
                    number_of_blocks=local_block_adjustment_number_of_blocks,
                    alpha=local_block_adjustment_alpha,
                    correction_method=local_block_adjustment_correction_method,
                    save_block_maps=local_block_adjustment_save_block_maps,
                    load_block_maps=local_block_adjustment_load_block_maps,
                    override_bounds_canvas_coords=local_block_adjustment_override_bounds_canvas_coords,
                    build_overviews=local_block_adjustment_build_overviews,
                    window_scales=shared_window_scales,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["local_block_adjustment"] = current_images
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_images, temp_dir
                )

            elif step_name in {"hm_mog", "spatial_latent_change"}:
                if step_name == "spatial_latent_change":
                    matcher = Match.spatial_latent_change
                    matching = dict(sample_window_size=spatial_latent_change_sample_window_size,
                                    sample_spacing=spatial_latent_change_sample_spacing,
                                    spatial_grid_spacing=spatial_latent_change_spatial_grid_spacing,
                                    spatial_window_radius=spatial_latent_change_spatial_window_radius,
                                    spatial_taper=spatial_latent_change_spatial_taper,
                                    spectral_taper=spatial_latent_change_spectral_taper,
                                    max_samples=spatial_latent_change_max_samples,
                                    min_overlap_area=spatial_latent_change_min_overlap_area,
                                    max_iterations=spatial_latent_change_max_iterations,
                                    joint_identity_weight=spatial_latent_change_joint_identity_weight,
                                    scene_strength=spatial_latent_change_scene_strength,
                                    local_strength=spatial_latent_change_local_strength,
                                    spatial_strength=spatial_latent_change_spatial_strength,
                                    spectral_strength=spatial_latent_change_spectral_strength,
                                    support_strength=spatial_latent_change_support_strength,
                                    auto_options=spatial_latent_change_auto_options,
                                    vector_mask=spatial_latent_change_vector_mask,
                                    input_footprints=spatial_latent_change_input_footprints,
                                    build_overviews=spatial_latent_change_build_overviews)
                else:
                    matcher = Match.hm_mog
                    matching = dict(reference_index=hm_mog_reference_index, max_samples=hm_mog_max_samples,
                                    min_overlap_area=hm_mog_min_overlap_area,
                                    max_iterations=hm_mog_max_iterations, lookup_mode=hm_mog_lookup_mode,
                                    target_mode=hm_mog_target_mode,
                                    joint_identity_weight=hm_mog_joint_identity_weight,
                                    vector_mask=hm_mog_vector_mask,
                                    build_overviews=hm_mog_build_overviews)
                output_images = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_images = matcher(
                    input_images=current_images,
                    output_images=output_images,
                    calculation_dtype=shared_calculation_dtype,
                    output_dtype=shared_output_dtype,
                    debug_logs=shared_debug_logs,
                    custom_nodata_value=shared_custom_nodata_value,
                    cache=shared_cache,
                    image_threads=shared_image_threads,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    window_size=shared_window_size,
                    save_as_cog=shared_save_as_cog,
                    **matching,
                    window_scales=shared_window_scales,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results[step_name] = current_images
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_images, temp_dir
                )

            elif step_name == "align":
                output_images = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_images = align_rasters(
                    input_images=current_images,
                    output_images=output_images,
                    resampling_method=align_rasters_resampling_method,
                    tap=align_rasters_tap,
                    resolution=align_rasters_resolution,
                    window_size=shared_window_size,
                    debug_logs=shared_debug_logs,
                    cache=shared_cache,
                    image_threads=shared_image_threads,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["align"] = current_images
                results["align_rasters"] = current_images
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_images, temp_dir
                )

            elif step_name == "create_footprints":
                output_polygons = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_polygons = Seamline.create_footprints(
                    input_images=current_images,
                    output_polygons=output_polygons,
                    metadata_csv=create_footprints_metadata_csv,
                    metadata_image_field_name=create_footprints_metadata_image_field_name,
                    image_field_name=create_footprints_image_field_name,
                    output_layer=create_footprints_output_layer,
                    band=create_footprints_band,
                    eight_connected=create_footprints_eight_connected,
                    image_threads=shared_image_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    debug_logs=shared_debug_logs,
                    resume_from_outputs=shared_resume_from_steps,
                )
                current_polygon_layer = create_footprints_output_layer
                results[step_name] = current_polygons
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_polygons, temp_dir
                )

            elif step_name == "postprocess_footprints":
                input_polygons = postprocess_footprints_input_polygons
                input_layer = postprocess_footprints_input_layer
                if input_polygons is None:
                    input_polygons = current_polygons
                    if input_layer in (None, "footprints"):
                        input_layer = current_polygon_layer
                if input_polygons is None:
                    raise ValueError(
                        "postprocess_footprints requires input polygons. Set "
                        "postprocess_footprints_input_polygons or run create_footprints earlier in the pipeline."
                    )
                output_polygons = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                current_polygons = Seamline.postprocess_footprints(
                    input_polygons=input_polygons,
                    output_polygons=output_polygons,
                    input_layer=input_layer,
                    output_layer=postprocess_footprints_output_layer,
                    hole_edge_distance=postprocess_footprints_hole_edge_distance,
                    hole_to_hole_distance=postprocess_footprints_hole_to_hole_distance,
                    hole_relative_edge_distance=postprocess_footprints_hole_relative_edge_distance,
                    hole_cut_width=postprocess_footprints_hole_cut_width,
                    hole_cut_method=postprocess_footprints_hole_cut_method,
                    simplify_smoothing_radius=postprocess_footprints_simplify_smoothing_radius,
                    simplify_tolerance=postprocess_footprints_simplify_tolerance,
                    simplify_area_weight=postprocess_footprints_simplify_area_weight,
                    filter_area_size=postprocess_footprints_filter_area_size,
                    filter_area_rank=postprocess_footprints_filter_area_rank,
                    image_threads=shared_image_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    debug_logs=shared_debug_logs,
                    resume_from_outputs=shared_resume_from_steps,
                )
                current_polygon_layer = postprocess_footprints_output_layer
                results[step_name] = current_polygons
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_polygons, temp_dir
                )

            elif step_name == "voronoi_center_seamline":
                seamline_mask_path = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                if not isinstance(seamline_mask_path, str):
                    raise ValueError(
                        "shared_output_image_path must be a single file path when the final step is a seamline."
                    )
                seamline_mask_image_field_name = voronoi_center_seamline_image_field_name
                input_polygons = voronoi_center_seamline_input_polygons
                input_layer = voronoi_center_seamline_input_layer
                if input_polygons is None:
                    input_polygons = current_polygons
                    if input_layer in (None, "footprints"):
                        input_layer = current_polygon_layer
                if input_polygons is None:
                    input_layer = input_layer or create_footprints_output_layer
                    input_polygons = Seamline.create_footprints(
                        input_images=current_images,
                        output_polygons=_step_temp_output("create_footprints", temp_dir),
                        metadata_csv=create_footprints_metadata_csv,
                        metadata_image_field_name=create_footprints_metadata_image_field_name,
                        image_field_name=(
                            voronoi_center_seamline_image_field_name
                            if create_footprints_image_field_name == "image"
                            else create_footprints_image_field_name
                        ),
                        output_layer=input_layer,
                        band=create_footprints_band,
                        eight_connected=create_footprints_eight_connected,
                        image_threads=shared_image_threads,
                        concurrent_processing_backend=shared_concurrent_processing_backend,
                        dask_scheduler=shared_dask_scheduler,
                        debug_logs=shared_debug_logs,
                        resume_from_outputs=shared_resume_from_steps,
                    )
                    current_polygons = input_polygons
                    current_polygon_layer = input_layer
                    results["create_footprints"] = input_polygons
                    previous_cleanup_paths.extend(
                        _collect_step_cleanup_paths("create_footprints", input_polygons, temp_dir)
                    )
                Seamline.voronoi(
                    input_images=voronoi_center_seamline_input_images,
                    input_polygons=input_polygons,
                    output_mask=seamline_mask_path,
                    aoi_path=voronoi_center_seamline_aoi_path,
                    input_layer=input_layer,
                    output_layer=voronoi_center_seamline_output_layer,
                    image_field_name=voronoi_center_seamline_image_field_name,
                    min_point_spacing=voronoi_center_seamline_min_point_spacing,
                    min_cut_length=voronoi_center_seamline_min_cut_length,
                    debug_logs=shared_debug_logs,
                    debug_vectors_path=voronoi_center_seamline_debug_vectors_path,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["voronoi_center_seamline"] = seamline_mask_path
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, seamline_mask_path, temp_dir
                )

            elif step_name == "weighted_seamline":
                seamline_mask_path = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                if not isinstance(seamline_mask_path, str):
                    raise ValueError(
                        "shared_output_image_path must be a single file path when the final step is a seamline."
                    )
                seamline_mask_image_field_name = weighted_seamline_image_field_name
                input_polygons = weighted_seamline_input_polygons
                input_layer = weighted_seamline_input_layer
                if input_polygons is None:
                    input_polygons = current_polygons
                    if input_layer in (None, "footprints"):
                        input_layer = current_polygon_layer
                if input_polygons is None:
                    raise ValueError(
                        "weighted_seamline requires input polygons. Set "
                        "weighted_seamline_input_polygons or run a footprint step earlier in the pipeline."
                    )
                Seamline.weighted(
                    input_images=weighted_seamline_input_images,
                    input_polygons=input_polygons,
                    output_mask=seamline_mask_path,
                    rank_function=weighted_seamline_rank_function,
                    image_field_name=weighted_seamline_image_field_name,
                    input_layer=input_layer,
                    output_layer=weighted_seamline_output_layer,
                    rank_descending=weighted_seamline_rank_descending,
                    debug_logs=shared_debug_logs,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["weighted_seamline"] = seamline_mask_path
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, seamline_mask_path, temp_dir
                )

            elif step_name == "markov_seamline":
                seamline_mask_path = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                if not isinstance(seamline_mask_path, str):
                    raise ValueError(
                        "shared_output_image_path must be a single file path when the final step is a seamline."
                    )
                seamline_mask_image_field_name = markov_seamline_image_field_name
                input_footprints = markov_seamline_input_footprints
                input_layer = markov_seamline_input_layer
                if input_footprints is None and current_polygons is not None:
                    input_footprints = current_polygons
                    if input_layer in (None, "footprints"):
                        input_layer = current_polygon_layer
                Seamline.markov_triangles(
                    input_images=(
                        current_images
                        if markov_seamline_input_images is None
                        else markov_seamline_input_images
                    ),
                    output_mask=seamline_mask_path,
                    input_footprints=input_footprints,
                    input_layer=input_layer,
                    output_layer=markov_seamline_output_layer,
                    image_field_name=markov_seamline_image_field_name,
                    triangle_cost=markov_seamline_triangle_cost,
                    edge_cost=markov_seamline_edge_cost,
                    foreground_path=markov_seamline_foreground_path,
                    foreground_layer=markov_seamline_foreground_layer,
                    initial_seam=markov_seamline_initial_seam,
                    seam_grid_levels=markov_seamline_seam_grid_levels,
                    mesh_max_edge_length_by_seam_distance=markov_seamline_mesh_max_edge_length_by_seam_distance,
                    seam_exploration_fraction=markov_seamline_seam_exploration_fraction,
                    sampling_batch_memory_mb=markov_seamline_sampling_batch_memory_mb,
                    sampling_workers=markov_seamline_sampling_workers,
                    quadtree_max_images_per_leaf=markov_seamline_quadtree_max_images_per_leaf,
                    quadtree_overlap=markov_seamline_quadtree_overlap,
                    quadtree_max_depth=markov_seamline_quadtree_max_depth,
                    solver_max_iterations=markov_seamline_solver_max_iterations,
                    image_threads=shared_image_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    debug_logs=shared_debug_logs,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results[step_name] = seamline_mask_path
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, seamline_mask_path, temp_dir
                )

            elif step_name == "mask":
                output_images = (
                    shared_output_image_path
                    if is_last_step
                    else _step_temp_output(step_name, temp_dir)
                )
                clip_vector_mask = mask_rasters_vector_mask
                if clip_vector_mask is None and seamline_mask_path is not None:
                    clip_vector_mask = (
                        "include",
                        seamline_mask_path,
                        seamline_mask_image_field_name,
                    )
                if clip_vector_mask is None:
                    raise ValueError(
                        "mask_rasters requires a vector mask. Set mask_rasters_vector_mask "
                        "or run a seamline step earlier in the pipeline."
                    )

                current_images = mask_rasters(
                    input_images=current_images,
                    output_images=output_images,
                    vector_mask=clip_vector_mask,
                    window_size=shared_window_size,
                    debug_logs=shared_debug_logs,
                    cache=shared_cache,
                    image_threads=shared_image_threads,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    concurrent_processing_backend=shared_concurrent_processing_backend,
                    dask_scheduler=shared_dask_scheduler,
                    include_touched_pixels=mask_rasters_include_touched_pixels,
                    custom_nodata_value=shared_custom_nodata_value,
                    resume_from_outputs=shared_resume_from_steps,
                )
                results["mask"] = current_images
                results["mask_rasters"] = current_images
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, current_images, temp_dir
                )

            elif step_name == "merge":
                if not isinstance(shared_output_image_path, str):
                    raise ValueError(
                        "shared_output_image_path must be a path string for merge (a folder when merge_rasters_output_tiles=True)."
                    )
                merged_output = merge_rasters(
                    input_images=current_images,
                    output_image_path=shared_output_image_path,
                    output_tiles=merge_rasters_output_tiles,
                    cache=shared_cache,
                    image_threads=shared_image_threads if merge_rasters_output_tiles else None,
                    concurrent_processing_backend=shared_concurrent_processing_backend if merge_rasters_output_tiles else None,
                    dask_scheduler=shared_dask_scheduler if merge_rasters_output_tiles else None,
                    io_threads=shared_io_threads,
                    tile_threads=shared_tile_threads,
                    debug_logs=shared_debug_logs,
                    output_dtype=shared_output_dtype,
                    custom_nodata_value=shared_custom_nodata_value,
                    resolution=merge_rasters_resolution,
                    overlap=merge_rasters_overlap,
                    resampling_method=merge_rasters_resampling_method,
                    custom_tiles_csv=merge_rasters_custom_tiles_csv,
                    create_vrts=merge_rasters_create_vrts,
                    window_size=shared_window_size,
                    build_overviews=merge_rasters_build_overviews,
                    window_scales=shared_window_scales,
                    resume_from_outputs=shared_resume_from_steps,
                )
                current_images = merged_output
                results["merge"] = merged_output
                results["merge_rasters"] = merged_output
                step_cleanup_paths = _collect_step_cleanup_paths(
                    step_name, merged_output, temp_dir
                )

            else:
                raise ValueError(f"Unsupported pipeline step: {step_name}")

            previous_cleanup_paths.extend(step_cleanup_paths)
            if delete_previous_step and previous_cleanup_paths:
                # Rasters remain active through vector steps. Keep polygons until
                # their last consumer, including consumers after intervening steps.
                polygons_are_active = (
                    (is_last_step and step_name in FOOTPRINT_STEPS)
                    or any(
                        upcoming in SEAMLINE_STEPS | {"postprocess_footprints"}
                        for upcoming in resolved_steps[step_index + 1 :]
                    )
                )
                previous_cleanup_paths = _delete_step_outputs_if_inactive(
                    previous_cleanup_paths=previous_cleanup_paths,
                    current_images=current_images,
                    seamline_mask_path=seamline_mask_path,
                    current_polygons=current_polygons if polygons_are_active else None,
                    temp_dir=temp_dir,
                    debug_logs=shared_debug_logs,
                )

        if not resolved_steps:
            results["output"] = current_images
        elif last_step in SEAMLINE_STEPS:
            results["output"] = seamline_mask_path
        elif last_step in FOOTPRINT_STEPS:
            results["output"] = current_polygons
        else:
            results["output"] = current_images

        end_dt = datetime.now()
        duration_seconds = round(time.perf_counter() - start_perf, 2)

        final_results = {
            "output": results["output"],
            "temp_dir": temp_dir,
            "num_input_images": len(input_image_paths),
            "start_time": start_dt.isoformat(timespec="seconds"),
            "end_time": end_dt.isoformat(timespec="seconds"),
            "duration_seconds": duration_seconds,
            "resolved_shared_cache": shared_cache,
            "resolved_shared_image_threads": shared_image_threads,
            "resolved_shared_io_threads": shared_io_threads,
            "resolved_shared_tile_threads": shared_tile_threads,
        }
        for key, value in results.items():
            if key not in final_results and value is not None:
                final_results[key] = value
        return final_results
    finally:
        if delete_temp_dir and os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


def _validate_pipeline_steps(
    steps: list[PipelineStep] | tuple[PipelineStep, ...],
) -> list[PipelineStep]:
    if not isinstance(steps, (list, tuple)):
        raise ValueError("steps must be a list or tuple of pipeline step names.")
    resolved_steps = list(steps)
    allowed_steps = set(PIPELINE_STEP_ORDER)
    for step_name in resolved_steps:
        if step_name not in allowed_steps:
            raise ValueError(f"Unsupported pipeline step: {step_name}")
    if len(set(resolved_steps)) != len(resolved_steps):
        raise ValueError("steps cannot contain duplicate values.")
    if len(SEAMLINE_STEPS.intersection(resolved_steps)) > 1:
        raise ValueError(
            "steps can include at most one seamline step: "
            "'voronoi_center_seamline', 'weighted_seamline' or 'markov_seamline'."
        )
    return resolved_steps


def _validate_shared_output_for_last_step(
    *,
    shared_output_image_path: Universal.CreateInFolderOrListFiles,
    last_step: PipelineStep | None,
    merge_rasters_output_tiles: bool = False,
) -> None:
    if last_step is None:
        return

    if last_step == "merge" and merge_rasters_output_tiles:
        UtilsValidation._validate_merge_rasters(
            output_tiles=merge_rasters_output_tiles,
            output_image_path=shared_output_image_path,
        )
        if "$" in shared_output_image_path:
            raise ValueError("shared_output_image_path must be a folder without '$' when merge_rasters_output_tiles=True.")
        return

    if last_step in MULTI_RASTER_STEPS:
        Universal._validate(output_images=shared_output_image_path)
        if isinstance(shared_output_image_path, str):
            basename = os.path.basename(shared_output_image_path)
            if basename.count(".") and "$" not in shared_output_image_path:
                raise ValueError(
                    "When the final pipeline step writes multiple rasters, "
                    "shared_output_image_path must be a folder, a template containing '$', "
                    "or a list of output paths."
                )
        return

    if not isinstance(shared_output_image_path, str):
        raise ValueError(
            "When the final pipeline step writes a single output, "
            "shared_output_image_path must be a single file path."
        )
    if "$" in shared_output_image_path:
        raise ValueError(
            "When the final pipeline step writes a single output, "
            "shared_output_image_path cannot contain '$'."
        )
    if not os.path.basename(shared_output_image_path).count("."):
        raise ValueError(
            "When the final pipeline step writes a single output, "
            "shared_output_image_path must be a file path, not a folder."
        )
def _step_temp_output(step_name: PipelineStep, temp_dir: str) -> str:
    return os.path.join(temp_dir, STEP_TEMP_OUTPUTS[step_name])


def _collect_step_cleanup_paths(
    step_name: str,
    step_output: Any,
    temp_dir: str,
) -> list[str]:
    if step_name in MULTI_RASTER_STEPS:
        if isinstance(step_output, list):
            dirs = {
                os.path.dirname(path)
                for path in step_output
                if _path_is_within(path, temp_dir)
            }
            return sorted(dirs) if dirs else []
        return []
    if isinstance(step_output, str) and _path_is_within(step_output, temp_dir):
        return [step_output]
    return []


def _delete_step_outputs_if_inactive(
    *,
    previous_cleanup_paths: list[str],
    current_images: Universal.SearchFolderOrListFiles,
    seamline_mask_path: str | None,
    current_polygons: str | None = None,
    temp_dir: str,
    debug_logs: bool,
) -> list[str]:
    active_paths = set()
    if isinstance(current_images, list):
        active_paths.update(current_images)
    elif isinstance(current_images, str):
        active_paths.add(current_images)
    if seamline_mask_path:
        active_paths.add(seamline_mask_path)
    if current_polygons:
        active_paths.add(current_polygons)

    retained_paths = []
    for path in previous_cleanup_paths:
        if not _path_is_within(path, temp_dir):
            continue
        if any(_paths_overlap(path, active_path) for active_path in active_paths):
            retained_paths.append(path)
            continue
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
            if debug_logs:
                print(f"Deleted previous step directory: {path}")
        elif os.path.exists(path):
            os.remove(path)
            if debug_logs:
                print(f"Deleted previous step file: {path}")
    return retained_paths


def _path_is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(root)]) == os.path.abspath(root)
    except ValueError:
        return False


def _paths_overlap(path_a: str, path_b: str) -> bool:
    abs_a = os.path.abspath(path_a)
    abs_b = os.path.abspath(path_b)
    if abs_a == abs_b:
        return True
    if os.path.isdir(abs_a):
        return os.path.commonpath([abs_a, abs_b]) == abs_a
    if os.path.isdir(abs_b):
        return os.path.commonpath([abs_a, abs_b]) == abs_b
    return False


def _resolve_auto_shared_settings(
    *,
    shared_input_images: Universal.SearchFolderOrListFiles,
    shared_cache: AutoCache,
    shared_image_threads: AutoThreads,
    shared_io_threads: AutoThreads,
    shared_tile_threads: AutoThreads,
    shared_debug_logs: bool,
) -> tuple[Universal.Cache, Universal.Threads, Universal.Threads, Universal.Threads]:
    input_image_paths = _resolve_paths(
        "search", shared_input_images, kwargs={"default_file_pattern": "*.tif"}
    )
    image_count = max(1, len(input_image_paths))
    cpu_count = max(1, os.cpu_count() or 1)
    auto_cache = _resolve_auto_cache_gb()
    auto_image_threads = min(image_count, max(1, math.ceil(cpu_count * 0.90)))
    auto_worker_threads = max(1, min(int(cpu_count / auto_image_threads), 4))

    resolved_cache = auto_cache if shared_cache == "auto" else shared_cache
    resolved_image_threads = (
        auto_image_threads if shared_image_threads == "auto" else shared_image_threads
    )
    resolved_io_threads = (
        auto_worker_threads if shared_io_threads == "auto" else shared_io_threads
    )
    resolved_tile_threads = (
        auto_worker_threads if shared_tile_threads == "auto" else shared_tile_threads
    )

    if shared_debug_logs:
        print(
            "Resolved shared settings:",
            {
                "cache": resolved_cache,
                "image_threads": resolved_image_threads,
                "io_threads": resolved_io_threads,
                "tile_threads": resolved_tile_threads,
            },
        )

    return (
        resolved_cache,
        resolved_image_threads,
        resolved_io_threads,
        resolved_tile_threads,
    )


def _resolve_auto_cache_gb() -> float:
    total_memory_bytes = _get_total_memory_bytes()
    if total_memory_bytes is None:
        return 4.0
    total_memory_gb = total_memory_bytes / (1024 ** 3)
    return max(1.0, total_memory_gb * 0.90)


def _get_total_memory_bytes() -> int | None:
    try:
        if hasattr(os, "sysconf"):
            if "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                page_size = os.sysconf("SC_PAGE_SIZE")
                phys_pages = os.sysconf("SC_PHYS_PAGES")
                if isinstance(page_size, int) and isinstance(phys_pages, int):
                    total_bytes = page_size * phys_pages
                    if total_bytes > 0:
                        return total_bytes
    except (ValueError, OSError, AttributeError):
        pass

    try:
        import ctypes

        libc = ctypes.CDLL("libc.dylib")
        size = ctypes.c_uint64()
        size_len = ctypes.c_size_t(ctypes.sizeof(size))
        if libc.sysctlbyname(
            b"hw.memsize",
            ctypes.byref(size),
            ctypes.byref(size_len),
            None,
            0,
        ) == 0:
            total_bytes = int(size.value)
            if total_bytes > 0:
                return total_bytes
    except Exception:
        pass

    return None
