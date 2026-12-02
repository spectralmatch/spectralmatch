`mask_rasters` defaults to `include_touched_pixels=True`, matching the pipeline.
This retains pixels touched by cutline boundaries and helps prevent sparse gaps
when adjacent clipped images use different raster grids. Set
`include_touched_pixels=False` for strict pixel-center masking. Original source
NoData remains excluded.

Split coverage with `create_footprints(..., seperate_multipolygons=True)`.
The saved GeoPackage contains one polygon per connected component after final
coverage is dissolved per source. Stable image and scene IDs use
`<source>_coverage_1`, `<source>_coverage_2`, etc., sorted by bounds. Holes remain
masked. The rows retain the parent raster path, source input and parent scene ID.
Splitting saved vectors does not read raster pixels.

Pass each row's `image_path` as a masking input, its `scene_id` in `image_ids`,
and an explicit destination for that child. Inputs may repeat when children
share a raster. `image_ids` selects an exact unique row from the field in
`vector_mask`; missing or duplicate IDs raise an error. Masking produces one
output per input and `resume_from_outputs` checks those explicit files.

```python
import geopandas
from spectralmatch import create_footprints, mask_rasters

coverage = create_footprints(
    saved_vectors, "coverage.gpkg", footprint_source="vector_bounds",
    seperate_multipolygons=True,
)
rows = geopandas.read_file(coverage)
outputs = mask_rasters(
    rows.image_path.tolist(),
    [f"cropped/{scene_id}.tif" for scene_id in rows.scene_id],
    vector_mask=("include", coverage, "scene_id"),
    image_ids=rows.scene_id.tolist(),
    resume_from_outputs="validate",
)
```

The old `mask_rasters.seperate_multipolygons` and
`pipeline.mask_rasters_seperate_multipolygons` arguments have been removed.

::: spectralmatch.utils
