## Spatial latent change

`spatial_latent_change` fits a shared radiometric scale from paired spectra in
co-registered image overlaps. Each pair contributes its continuous
bidirectional HM-MoG stability probability to the fit.
[Liu et al., Algorithm 3](https://arxiv.org/abs/2111.12406)

```python
from spectralmatch import spatial_latent_change

outputs = spatial_latent_change(
    input_images=registered_paths,
    output_images="matched/",
    sample_window_size="10crs",
    sample_spacing=10,
    spatial_grid_spacing=500,
    spatial_window_radius=750,
    max_samples=65536,
    min_overlap_area=20,
    image_threads=4,
    tile_threads=2,
)
```

`sample_window_size="10crs"` averages valid pixel centers in a square ten
projected CRS units wide. `"10px"` uses ten rows and ten columns on each source
raster's own grid. `"1px"` and a CRS window smaller than one native pixel use the
nearest original pixel. Every contributing pixel must be valid in all bands.
The separate `sample_spacing` parameter sets the nominal distance between paired
locations in projected CRS units. Small or narrow overlaps can use denser
sampling. `min_overlap_area` is measured in squared CRS units.

A compact scene model uses all bands to fit raw overlap midpoints with a robust
Huber loss. `joint_identity_weight` penalizes changes from the original bands.
Local models fit the remaining differences and reuse the scene model's spectral
features. `spatial_grid_spacing` places the local model centers, and
`spatial_window_radius` sets their training radius. Both distances use projected
CRS units. Use north-up, co-registered rasters in the same projected CRS with
matching bands. Optional footprints limit the search to valid-data overlaps.

When applying the correction, each pixel uses its original spectrum and
projected location. Neighboring local models blend with bilinear weights and
separate distance and spectral tapers. A taper consists of increasing
`(distance, weight)` knots and is linearly interpolated between them, with flat
ends. Spatial distances use projected units. Spectral distance uses standardized
RMS across all bands. Weak local support favors the scene-wide model. A scene
without usable overlap pairs passes through.

Outputs use the original raster grids and the `_SpatialLatentChange.tif`
suffix. The standalone histogram matcher is available through `hm_mog`.

### Correction strength and automatic selection

`scene_strength` and `local_strength` scale the scene-wide and window
corrections independently. Set both to zero to keep the original values.
`spatial_strength`, `spectral_strength`, and `support_strength` control the
local attenuation from distance, spectral similarity, and sample support.
For an attenuation, zero disables that influence and one uses it fully.
All five strengths accept a fraction in `[0, 1]`, a percentage string such
as `"75%"`, or `"auto"`.

`sample_window_size`, `spatial_grid_spacing`, `spatial_window_radius`, and
`joint_identity_weight` also accept `"auto"`. A bounded search fits candidate
models on overlap samples and ranks them by mean absolute difference across
all bands at separate native-resolution validation locations. It refits the
selected model on the available fitting samples before writing any raster.

Use `auto_options` when at least one setting is automatic. Geometry settings
are `validation_fraction`, `validation_block_size`, `validation_guard`,
`max_validation_samples`, and `seed`. Search settings are `max_candidates`,
`strength_steps`, `sample_window_sizes`, `grid_spacings`, `window_radii`, and
`identity_weights`. `report_path` saves a JSON record of the split, scores,
selected settings, and final fit.

::: spectralmatch.match.Match
    options:
      filters: ["!^_", "!^hm_mog$"]
