"""Radiometric normalization using latent-change overlap weights."""

from typing import Literal

from ..handlers import _resolve_paths
from ..types_and_validation import Universal
from ..utils_progress import reports_progress
from .hm_mog import hm_mog


@reports_progress(worker_progress=True)
def spatial_latent_change(
    input_images: Universal.SearchFolderOrListFiles,
    output_images: Universal.CreateInFolderOrListFiles,
    *,
    target_mode: Literal['fixed_reference', 'consensus'] = 'consensus',
    reference_index: int = 1,
    max_samples: int = 65536,
    min_overlap_area: float = 0.0,
    max_iterations: int = 50,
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
    """Adjust scene radiometry using integer HM-MoG overlap fits.

    fixed_reference matches toward the one-based reference_index via the
    largest-overlap spanning tree. Values outside a lookup use its endpoint.

    consensus adjusts all scenes in each connected component to a shared scale.
    Stable sample support weights each overlap and joint_identity_weight keeps the
    scale near the original scenes. Outside the supported DN range, it applies
    the nearest fitted adjustment to preserve contrast.

    For consensus, spatial_block_size is an optional projected CRS distance
    between local lookup centers. The algorithm reuses the same stable overlap
    weights, bilinearly interpolates neighboring adjustments, and falls back to
    the global curves where local evidence is weak.
    analysis_resolution optionally averages native pixels to an aligned grid
    in projected CRS units for fitting. The correction is applied at native
    resolution. Both options require consensus mode.

    min_overlap_area is in squared CRS units. max_samples and max_iterations bound
    sampling and mixture updates per pair.
    """
    modes = {'fixed_reference': 'reference', 'consensus': 'joint'}
    if target_mode not in modes:
        raise ValueError('target_mode must be fixed_reference or consensus')
    if isinstance(output_images, str):
        input_images = _resolve_paths('search', input_images, kwargs={'default_file_pattern': '*.tif'})
        output_images = _resolve_paths(
            'create', output_images,
            kwargs={'paths_or_bases': input_images, 'default_file_pattern': '$_SpatialLatentChange.tif'},
        )
    return hm_mog(
        input_images, output_images,
        reference_index=reference_index, max_samples=max_samples, min_overlap_area=min_overlap_area,
        max_iterations=max_iterations, target_mode=modes[target_mode],
        joint_identity_weight=joint_identity_weight, spatial_block_size=spatial_block_size,
        analysis_resolution=analysis_resolution,
        calculation_dtype=calculation_dtype, output_dtype=output_dtype, vector_mask=vector_mask,
        input_footprints=input_footprints, debug_logs=debug_logs, custom_nodata_value=custom_nodata_value,
        cache=cache, image_threads=image_threads, io_threads=io_threads, tile_threads=tile_threads,
        concurrent_processing_backend=concurrent_processing_backend, dask_scheduler=dask_scheduler,
        window_size=window_size, save_as_cog=save_as_cog, build_overviews=build_overviews,
        window_scales=window_scales, resume_from_outputs=resume_from_outputs, executor=executor,
        validity_writing_postfix=validity_writing_postfix, compression=compression,
    )
