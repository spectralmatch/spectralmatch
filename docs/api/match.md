## Histogram matching with latent Gaussian change noise

`hm_mog` estimates a transfer for each band using the joint probability that
an overlap pixel represents unchanged terrain. Supply scenes in reference-first
order, or set the one-based `reference_index`. Georeferencing and spectral band
order must correspond between scenes. [Liu et al., Algorithm 3](https://arxiv.org/abs/2111.12406)

```python
from spectralmatch import hm_mog

outputs = hm_mog(
    ["reference.tif", "subject.tif"], ["reference_copy.tif", "subject_matched.tif"],
    max_samples=65536, image_threads=2, window_size=512,
)
```

For larger overlaps, `max_samples` bounds fitting reads per pair. The method
uses distributed native-resolution windows and GDAL lookup tables for the
full-resolution output. With several scenes, transfers follow a largest-overlap
spanning tree to the reference. Each disconnected group has its own anchor.
Values beyond the sampled source range take the nearest fitted endpoint.

::: spectralmatch.match.Match

## Spatial latent change

`spatial_latent_change` fits a separate monotonic histogram transfer per band and supported
overlap block. A shared two-component Gaussian mixture gives more weight to pixels whose
multiband changes agree with the fitted transfer. Previously corrected neighbors contribute
equally at each sampled ground location. Distance and sample support determine the curves
used in gaps. The first input anchors its connected component by default.

```python
from spectralmatch import spatial_latent_change

outputs = spatial_latent_change(
    input_images=registered_paths,
    output_images="matched/",
    number_of_blocks="500crs",
    image_threads=4,
    tile_threads=2,
)
```

Use north-up, co-registered rasters in the same CRS and band order. The target block side
is expressed in raster CRS units. Other supported targets include `"3cnt"` per scene and
`"[3,3]grd"` for the mosaic. A block samples up to 8192 ground locations by default.
Supplying valid-data footprints improves scheduling for scenes with large NoData margins.
The default `uniform_share=0` uses the fitted stable-pixel weights. Increasing it toward 1
gives more influence to pixels with large differences. Each disconnected geographic
component has its own anchor. A connected chain can carry upstream errors into later scenes.
