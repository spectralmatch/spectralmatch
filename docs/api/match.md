## Spatial latent change

`spatial_latent_change` fits one integer-DN lookup per scene and band from
co-registered overlaps. It uses a two-component Gaussian mixture to weight
stable pixel pairs. [Liu et al., Algorithm 3](https://arxiv.org/abs/2111.12406)

```python
from spectralmatch import spatial_latent_change

outputs = spatial_latent_change(
    input_images=registered_paths,
    output_images="matched/",
    target_mode="consensus",
    max_samples=65536,
    min_overlap_area=20,
    image_threads=4,
    tile_threads=2,
)
```

- `target_mode="consensus"` fits a shared scale to all usable overlap pairs in
  each connected component. Every scene can move. `joint_identity_weight` keeps
  the shared scale centered on the source scenes.
- `target_mode="fixed_reference"` keeps the scene selected by the one-based
  `reference_index` fixed. It composes transfers along a largest-overlap
  spanning tree. Each disconnected component has its own anchor.

Use integer-valued rasters in the same CRS and band order. Valid-data footprints
limit sampling to supported overlaps. `min_overlap_area` gives the minimum
overlap in squared CRS units. `max_samples` bounds sampled locations per overlap,
and `max_iterations` bounds mixture updates per fit.

Each lookup applies across its whole scene. Outside the fitted range, consensus
keeps the nearest fitted adjustment as an offset. Fixed-reference mode uses the
nearest fitted endpoint. Folder outputs use the `_SpatialLatentChange.tif` suffix.

Existing `hm_mog` calls remain supported for compatibility. Its `reference` and
`joint` modes correspond to `fixed_reference` and `consensus`, respectively.

::: spectralmatch.match.Match
    options:
      filters: ["!^_", "!^hm_mog$"]
