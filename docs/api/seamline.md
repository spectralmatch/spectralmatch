Create footprints once, optionally postprocess them, then pass the resulting GeoPackage to a seamline method:

```python
from spectralmatch import (
    create_footprints, postprocess_footprints,
    voronoi_center_seamline, weighted_seamline,
)

footprints = create_footprints(
    "images/*.tif", "footprints.gpkg", image_threads=4,
    metadata_csv="image_metadata.csv", metadata_image_field_name="image",
)
cleaned = postprocess_footprints(
    footprints, "cleaned.gpkg",
    hole_edge_distance=800, hole_to_hole_distance=800,
    hole_cut_width="maximum_inscribed_circle", simplify_smoothing_radius=240,
    simplify_tolerance=120, filter_area_size=None, filter_area_rank=1, image_threads=4,
)
voronoi_center_seamline(cleaned, "voronoi.gpkg")

# CSV attributes remain available after postprocessing.
weighted_seamline(cleaned, "weighted.gpkg", rank_function="{quality_score} - {cloud_cover}")
```

These functions are also available as `Seamline.create_footprints`, `Seamline.postprocess_footprints`, `Seamline.voronoi`, and `Seamline.weighted`, and through the CLI. Voronoi and weighted retain their polygon-first APIs. Both accept optional `input_images` (folder, glob or paths) to match each image basename without extension as a substring of `image_field_name`, using the same field-value convention as `vector_mask`. With no raster list, image names are inferred from the field values. Stored source identifiers and raster paths also match processed basenames that retain the source stem, so aligned footprints remain usable after radiometric filename suffixes are added. Matching pieces are dissolved and first-match attributes supply ranking fields; an unmatched input image raises an error. Pipeline callers use `voronoi_center_seamline_input_polygons` and `voronoi_center_seamline_input_layer`. When no polygon input is supplied, the default pipeline explicitly calls `create_footprints` on its current images before invoking Voronoi.

`create_footprints` polygonizes the GDAL validity mask of `band` (default 1), including nodata, dataset masks, or alpha masks as provided by GDAL. It retains all islands and holes, with one feature per image and fields `image` (basename without extension) and `image_path`. Images must have unique basenames and the same CRS. A categorical cloud raster must first encode invalid pixels as nodata or a validity mask; its class values alone do not define validity. `eight_connected` controls diagonal connectivity. Polygonization explicitly supplies the raster georeferencing for mask bands through [GDAL's DATASET_FOR_GEOREF option](https://gdal.org/en/stable/api/gdal_alg.html).

Pass `metadata_csv` to attach image-level attributes during footprint creation. `metadata_image_field_name="image"` selects the CSV join column: its value must contain the full current image basename without extension, including any processing suffixes, using the same literal, case-insensitive substring matching as polygon identifiers. For example, `Worldview_20160922_Coregistered_Global_Local` or `Worldview_20160922_Coregistered_Global_Local.tif` matches that LocalMatch raster; `Worldview_20160922` alone does not. The field contains the image basename, as in local matching's `vector_mask` filter. Every input image must match exactly one CSV row; missing or ambiguous matches fail before polygonization. Unused rows are allowed. The join column is excluded from copied attributes; other columns retain inferred numeric or text types, and empty metadata cells become null. Column names must be nonempty and unique ignoring case, and attributes must not conflict with `image_field_name`, `image_path`, `geometry`, or the GeoPackage `fid`. The CSV is read once in the parent process. Its attributes survive postprocessing and can be referenced by `weighted_seamline(rank_function=...)` or `markov_triangles(triangle_cost=...)`. See [ImageMetadata.csv](../examples/data_worldview/Input/ImageMetadata.csv) for illustrative WorldView values; replace them with your own measurements. When joining new metadata into an existing output, use `resume_from_outputs="no"` to regenerate it.

The public functions consistently use `input_layer="footprints"` and `image_field_name="image"` where applicable. Creation and postprocessing write `output_layer="footprints"`; seamline methods write `output_layer="seamlines"`. Pass `input_layer=None` to read the first layer of an external vector file, or supply its actual layer name.

`create_footprints` also accepts `metadata_records`: an ordered list of one
dictionary per input image, mutually exclusive with `metadata_csv`. Scalar
attributes are copied, while `geometry` is a GeoJSON polygon input. With
`footprint_source="metadata"`, these geometries replace raster polygonization;
no input raster is opened. `metadata_crs="EPSG:4326"` describes their CRS, and
`epsg=None` preserves the source CRS. Set `epsg` to project raster, metadata or vector footprints. The default `footprint_source="calculate_bounds"` retains
all valid-data islands and holes from the raster masks.

Saved footprints can be reused with `footprint_source="vector_bounds"`, passing
vector paths directly through `input_images` (folder inputs search `*.gpkg`).
Each vector file must identify exactly one original image through the configured
`image_field_name` column and the fixed `image_path` column. The original raster
need not exist and is not opened. Multiple features in one file are combined,
preserving holes and disconnected components. Image IDs must be unique across
input files. `vector_layer=None` reads the first layer, or supply a common name.
Saved scalar attributes are retained; explicit `metadata_records` or matching CSV
values override them. CSV matching uses the original image ID, not the vector's
filename. `epsg` reprojects geometry; otherwise source CRSs must agree. Outputs
must differ from the input vector files. No separate `input_vectors` argument is
used by `create_footprints`.

Optional coverage controls share this same public function:

| Parameter | Default | Effect |
| --- | --- | --- |
| `outline_path` / `outline_layer` | `None` / `None` | Goal-area polygon file and layer; reprojected before clipping. Without a file, use all image coverage. |
| `image_rank_function` | `None` | Attribute expression using weighted-seamline syntax. Preferred images own overlaps; `None` retains overlaps. |
| `image_rank_descending` | `True` | Larger scores win, or smaller scores with `False`. Ties use image identifier order. |
| `min_polygon_area` | `1.0` | Remove individual owned polygon pieces smaller than this area in square metres before buffering. `None` disables filtering. Applies when outline, ranking or buffering is used; raw footprints are unchanged. |
| `extrude_distance` | `0.0` | Buffer owned areas in projected output CRS units, clipped to each original footprint. |

Ownership is assigned before buffering, so lower-ranked images retain overlap
beneath better imagery near their owned boundaries. The buffer can also extend
outside the outline, providing room for coregistration movement. Images with no
owned area are omitted, and an outline cannot create missing image coverage.
Ranking adds `weighted_score` and `weighted_rank` to the saved attributes.
Outline/ranking/buffering always recomputes the complete coverage, including when
`resume_from_outputs` requests reuse. The previous output is preserved on failure
and atomically replaced on success. Raw footprint streaming and resume behavior
are unchanged. The new options work through Python, `Seamline.create_footprints`,
and the CLI.

Ranking expressions use `{var:field}` for the current image's attribute and
`{summary:field}` for an image-level summary. For example,
`{mean:view_zenith}` and `{std:view_zenith}` are the mean and population
standard deviation of the candidate images' view angles. Supported summaries
are `mean`, `std`, `variance`, `min`, `max`, `median`, `sum`, `count`, and `range`.
`std` and `variance` use `ddof=0`; `count` is the number of candidate images, and
`range` is the maximum minus minimum. Referenced summary fields must have finite
numeric values for every candidate. Summaries are computed once per ranking,
with equal weight per image. For `create_footprints`, candidates are the images
intersecting the outline, before ranked ownership removes hidden images.
The same expression parser is used by weighted seamlines and Markov image quality.
Legacy `{field}` attribute references remain supported.

`{stat:polygon_area}` is a calculated geometry statistic, independent of all table
columns. For coverage and weighted seamlines it ranks each connected Polygon
separately, exploding MultiPolygons while retaining their original image IDs and
metadata. Its value is the component's area, minus holes, in squared native CRS
units. For initial coverage this is measured after outline clipping and before
ownership subtraction and buffering. No statistic column is required or injected;
`{var:polygon_area}` can still reference an arbitrary user-provided column. Existing
summary placeholders remain image-weighted and are computed before exploding.
Expressions without the area statistic retain image-level ranking.

For metre-based projected output, an area/angle tradeoff can be expressed as:

```text
5 * log(max({stat:polygon_area}, 1) / 1000000) / log(2)
- ({var:view_zenith} + {var:solar_zenith})
```

Doubling a connected component's area offsets five degrees of worse combined
angles. This scores pre-cut components; it does not reevaluate fragments after
subtracting earlier winners. Markov quality is one scalar per image, so it rejects
`stat:polygon_area` for multipart image footprints rather than silently selecting one
component's score. Attribute-only Markov expressions are unchanged.

For iterative gap filling, add `{stat:gap_coverage_fraction}` to
`create_footprints`'s `image_rank_function`:

```text
5 * log(max({stat:polygon_area}, 1) / 1000000) / log(2)
+ 200 * {stat:gap_coverage_fraction}
- ({var:view_zenith} + {var:solar_zenith})
```

The first owner uses a gap fraction of zero, retaining the initial area/quality
preference. After each selection, the largest connected gap in the remaining
available coverage is chosen. Each intersecting candidate is rescored with the
fraction of that gap it covers (intersection area / gap area, from 0 to 1).
The winner receives all its still-uncovered geometry, potentially filling other
gaps as well. Outline areas with no source coverage are not treated as fillable
gaps. Equal-area gaps use bounds order, and equal scores use image identifier
order. `image_rank_descending` still determines the preferred score direction.

With weight 200, 100% rather than 80% coverage adds 40 points, offsetting 40 degrees
of worse combined angles when the other terms are equal. `stat:polygon_area` stays
attached to the original clipped component, and summaries stay image-weighted
over the initial candidates. Ownership uses unbuffered geometry; margins never
affect the fractions. Scores saved as `weighted_score` reflect the selection's
gap, so they can increase with `weighted_rank`, which records selection order.
No statistic columns are injected, and `var:gap_coverage_fraction` remains an
ordinary input column. Existing expressions without this statistic retain their
one-time ranking. This weighted heuristic does not guarantee the minimum number
of images. Weighted seamlines and Markov image-quality ranking reject the gap
statistic because they lack iterative coverage context.

Higher expression values rank on top by default (`image_rank_descending=True`).
To prefer the lowest combined view and solar zenith, negate their raw sum.
Both angles are in degrees, so each degree contributes equally:

```python
angle_score = "-({var:view_zenith} + {var:solar_zenith})"
# Pass image_rank_function=angle_score and image_rank_descending=True when wanted.
```

The lowest combined angle gives the highest ranking value. Both angles at zero
produce the best score, zero; no reciprocal or division is needed. This expression
has no standardization or cloud-cover term and also handles single-image sets.
Summary placeholders and the other expression features remain available when a
different ranking policy needs them.
`image_rank_function=None` remains the default: ordinary `create_footprints`
calls retain the complete overlapping outlines and do not evaluate ranking math.

Postprocessing preserves attributes and requires a suitable projected CRS. Distances use that CRS's linear units. Both new functions accept `image_threads`, `concurrent_processing_backend`, `dask_scheduler`, `debug_logs`, and `resume_from_outputs`, following the package's existing execution conventions. Local raster polygonization uses threads, matching the existing raster-to-vector function; local geometry postprocessing uses processes. Dask dispatches both through the shared executor. Workers return geometries; the parent alone writes and flushes each feature as soon as it completes, before logging completion. Parallel outputs are stored in completion order, with attributes attached by input index. Completed features remain readable if another worker fails; an adjacent `.incomplete` marker prevents resume modes from mistaking a partial output for a completed one. Rerunning an incomplete output recomputes the layer.

| Postprocessing parameter | Effect |
| --- | --- |
| `hole_edge_distance=800` | Maximum distance from a hole to its original component's outer ring; zero disables only hole-to-edge cuts. |
| `hole_to_hole_distance=800` | Maximum boundary-to-boundary distance between original holes in the same polygon component. Connects every qualifying pair; zero disables only hole-to-hole cuts. |
| `hole_relative_edge_distance=None` | Optional additional limit on hole-to-edge distance divided by `sqrt(hole_area / pi)`. Does not restrict hole-to-hole cuts. |
| `hole_cut_width="maximum_inscribed_circle"` | Diameter of the largest circle fitting inside each hole, independent of cut direction. Also accepts `"hole_size"` for the largest vertex-to-vertex diameter or a positive integer for a fixed width. Applies to both cut types; hole pairs use the smaller of their two widths. |
| `hole_cut_method="corridor"` | Subtract a shortest connection buffered by half the cut width. With `"buffer"`, expand an edge-selected hole by `distance + width / 2`, or both holes in a pair by `(distance + width) / 2`. |
| `simplify_smoothing_radius=240` | Erode then dilate, intersecting with the cut geometry to prevent expansion or refilling cuts. |
| `simplify_tolerance=120` | Maximum deviation of removed vertices from each shortcut; zero disables simplification. |
| `simplify_area_weight=0.5` | Balance normalized area loss against perimeter reduction; larger values favor retaining area. |
| `filter_area_size=None` | Minimum polygon component area in squared CRS units; None disables the threshold. |
| `filter_area_rank=1` | Keep the largest N components per feature for positive N or smallest abs(N) for negative N; 0 or None keeps all. |

Area filtering runs after smoothing and simplification, first by threshold and then by rank, independently for each feature. Ranking does not remove interior holes from retained components.

Both distance limits use the original geometry, before any cuts or smoothing. Hole pairs are evaluated once, within each polygon component; separate components and features are never paired. A chain of qualifying hole pairs can connect a deep hole to an edge-selected hole, even when the deep hole itself exceeds `hole_edge_distance`. Newly cut boundaries do not make additional pairs or edge cuts eligible. Set both distance parameters to `0` to disable explicit cuts; smoothing can still connect holes by removing narrow strips.

The maximum inscribed circle width measures the hole's thickest interior region: a 1000-by-200 rectangle produces a width of approximately 200 at any rotation. The radius is approximated to a tolerance of `sqrt(hole_area) / 1000`; the width is twice that radius. For an irregular hole with a large lobe and a narrow neck, the large lobe determines the width. Other holes can still be reached by wide cuts, overlapping corridors, or smoothing. Holes are not filled. Empty processed features are omitted; removing every feature raises an error.

The simplifier is an **inward greedy adaptation** of the vertex-restricted shortcut idea in [Shortcut Hulls (Bonerath et al., 2021)](https://arxiv.org/abs/2106.13620). The paper's algorithm constructs outer hulls and optimizes globally; this implementation does neither. It uses a priority queue of vertex removals, cached area and coordinate arithmetic for shortcut costs and displacement, and a spatial index of boundary vertices for local inward-ear checks. It balances normalized area loss and perimeter savings and bounds cumulative shortcut displacement. A final validity and containment check retains the input if numerical degeneracies defeat the local checks. Exterior and hole rings retain at least three vertices. It therefore cannot expand the valid region or fill a cloud hole. It is a local heuristic, and may leave vertices that a global optimizer could remove. Geometry checks can still be costly for very detailed footprints. Smoothing may introduce vertices before simplification; shortcut endpoints come from the geometry entering the simplifier.

`markov_triangles` assigns valid mesh faces to images and minimizes the sum of two
explicit cost expressions. Inputs must be registered, color-corrected rasters in
a common projected CRS. Supplied valid-data footprints are never regenerated.

```python
from spectralmatch import markov_triangles

markov_triangles(
    input_images="images/*.tif",
    input_footprints="cleaned.gpkg",
    output_mask="seamlines.gpkg",
    triangle_cost="0",
    edge_cost=('{stat:edge_length} * (laplacian_difference(gsds=["native"], bands=[1]) + '
               '0.25 * laplacian_magnitude(gsds=[100], bands=[1]))'),
    initial_seam="coverage_growth",
    seam_grid_levels=[
        {"mesh_max_edge": 200, "corridor_half_width": None, "sample_spacing": 20},
        {"mesh_max_edge": 30, "corridor_half_width": 60, "sample_spacing": 10},
        {"mesh_max_edge": 4, "corridor_half_width": 20, "sample_spacing": 2},
    ],
    sampling_workers=4,
    seam_exploration_fraction=0.1,
    sampling_batch_memory_mb=256,
    image_threads=4,
)
```

Pipeline calls expose the same names with the `markov_seamline_` prefix.
Existing `mesh_max_edge_length_by_seam_distance` configurations are translated
to grid levels when supplied without `seam_grid_levels`.

### Cost expressions

The objective is the sum of `triangle_cost` for every chosen face/image assignment
plus `edge_cost` for every edge separating different images. Lower is better.
Same-image edges cost zero. There are no implicit weights, area multipliers, rank
reversals, or normalization. Weights and area dependence belong in the expressions.
Triangle costs must be finite; edge costs must be finite and nonnegative.

```python
triangle_cost = "{stat:triangle_area} * (1 - {var:quality})"  # quality already in [0,1]
edge_cost = ('laplacian_difference(gsds=["native"], bands=[1]) + '
             '0.01 * {stat:edge_length}')
# Optional persistent geometric preference:
triangle_cost = "0.001 * {stat:triangle_area} * {stat:seed_distance}"
```

Triangle expressions accept `{var:field}`, image-level summaries such as
`{mean:field}`, and the following statistics:

| Statistic | Meaning |
| --- | --- |
| `triangle_area` | Face area in squared projected units; forced faces may be polygons. |
| `polygon_area` | Original source footprint area. |
| `center_distance` | Distance to the original valid-footprint centroid, snapped onto valid coverage if necessary. |
| `seed_distance` | Mesh-geodesic distance to that candidate's local low-coverage starting regions. |
| `has_seed` | Whether a starting region is reachable for this candidate/component. |
| `boundary_clearance` | Distance from the face's interior representative point to the candidate's valid boundary. |
| `coverage_count` | Number of candidates fully eligible for the face. |

Candidates without reachable seeds use the best available candidate distance as a
finite fallback for `seed_distance`; `has_seed` distinguishes this case. This is
neutral for positive distance penalties, not a literal distance to an absent seed.
At parent levels seed/clearance statistics describe child mosaics or retained
unused candidates. Metadata and source centers still refer to original images.

Edge expressions accept `{stat:edge_length}` and these raster functions:

| Function | Reduced per-edge cost |
| --- | --- |
| `brightness_difference(bands=[7])` | Absolute difference in brightness between the two sources. |
| `edge_mismatch(bands=[7])` | Absolute directional Sobel differences between the two sources. |
| `local_texture(bands=[7])` | Sum of the smaller absolute directional gradients of the two sources. |
| `laplacian_difference(gsds=["native"], bands=[1])` | Absolute difference between the two Laplacians. |
| `laplacian_magnitude(gsds=[100], bands=[1])` | Mean of the absolute Laplacian magnitudes of the two sources. |
| `raster_cost("cost.tif", gsds=["native"], bands=[1])` | Nonnegative values from a cost raster. |

The solver interpolates each term from the common grid and averages measurements
along the candidate edge. Use `{stat:edge_length}` to integrate a cost per unit
length. A flat multi-band list in a Shen term uses an average. Other multi-value
selections use reducer dictionaries such as `gsds={"average": ["native", 4]}`
or `bands={"largest": [1,2,3]}`. Bands are one-based.
GSDs are positive integer CRS distances or `"native"`. Native built-in sampling
uses the finest input pixel-axis resolution; external rasters use their own
resolution in the working CRS. Expressions support arithmetic, comparisons,
conditionals, and the documented ranking math functions, compiled once for arrays.
Arbitrary Python, attribute access, imports, and dynamic raster paths are rejected.

### Initialization and exploration

Only overlap areas need triangles. Irregular, reproducible interior points are
connected with Delaunay triangulation. Coverage clipping and local constrained
triangulation preserve required boundaries; no minimum-angle refinement is used.
Single-source interiors remain whole polygons. A face needs at least one source
covering it completely.

Each level sets the mesh maximum edge length, corridor half-width, and sample
spacing in the projected CRS. The first corridor must be null when
`initial_seam` is null. Set `initial_seam="coverage_growth"` to use the geometry
initializer as the first level's incumbent. A null corridor covers the eligible
area, and a numeric corridor holds ownership outside its band fixed. Later
corridors follow the solved ownership from the preceding level.

An integer ratio between neighboring sample spacings keeps the grids nested.
Each level can specify `sampling_method` (`nearest`, `bilinear`, or `average`) and
`sample_size`, the square support's side length in CRS units. A zero size uses
point samples. Average sampling requires a positive size. The `idw_radius` and
`idw_power` set the interpolation neighborhood and distance decay.

Geometric initialization uses locally least-covered regions within each connected
candidate component. Distances grow along valid mesh adjacencies, never through
ineligible faces. Seeds measure inward from their interface with the overlap.
Equal distances prefer greater valid-footprint clearance, then the FIRST candidate
in comparison order; image IDs are not sorted to break ties. Contained/identical
images can start unused. Unreachable islands receive their own valid starting regions.

The initial seams are fully sampled. `seam_exploration_fraction` then permits
sampling that fraction of remaining unmeasured candidate edges per node,
rounded up. Zero preserves the initial assignment and one evaluates
all remaining edges. Intermediate budgets sample boundaries of unused images and
edges near the initial seam, reserving part of the budget to verify one proposed
route. An image may not be tried under a limited budget.
The solver estimates unmeasured edge costs from nearby measurements for the
same candidate pair and verifies every edge of the proposed seam before
accepting a lower-cost assignment. If verification exceeds the remaining
budget, it keeps the initial assignment.

The solver batches edge queries, reads eligible source tiles, and caches
measurements across levels. Cache reuse requires the same ground coordinates,
source, and sampling support. The sampling memory budget bounds the raster
cache and working batches. Graph and geometry storage are separate.

Graph cuts find move-local solutions. Fully measured positive sums of metric edge
terms use alpha expansion; provisional costs and other supported symmetric
nonnegative expressions use alpha-beta swaps. Spatial estimates need not satisfy
the triangle inequality. `solver_max_iterations=50` limits sweeps per exploration solve. Protected
foreground regions are contracted before initialization and optimization; infeasible
source coverage raises an error.

Quadtree defaults remain 16 images per leaf, 0.1 child overlap, and depth 8. Parents
combine child mosaics and retain omitted original images as eligible candidates.
The hierarchy still restricts some child decisions; this is not a global optimality
guarantee. Each node has a three-million-face safety budget. Parallel workers operate
on separate coarse nodes. The root and subsequent refinement solves can use
`sampling_workers` dedicated source readers. A connected refinement corridor
contains all eligible labels, including at junctions.

The existing coordinate-roundoff tolerance, output staging, and completed-output
reuse remain in effect.
`debug_logs=True` reports mesh and measured-edge counts. The parent writes the
GeoPackage; incomplete markers prevent reuse after failure. Reuse modes remain
`"no"`, `"yes"`, and `"validate"`.

::: spectralmatch.seamline.Seamline
