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

Pass `metadata_csv` to attach image-level attributes during footprint creation. `metadata_image_field_name="image"` selects the CSV join column: its value must contain the full current image basename without extension, including any processing suffixes, using the same literal, case-insensitive substring matching as polygon identifiers. For example, `Worldview_20160922_Coregistered_Global_Local` or `Worldview_20160922_Coregistered_Global_Local.tif` matches that LocalMatch raster; `Worldview_20160922` alone does not. The field contains the image basename, as in local matching's `vector_mask` filter. Every input image must match exactly one CSV row; missing or ambiguous matches fail before polygonization. Unused rows are allowed. The join column is excluded from copied attributes; other columns retain inferred numeric or text types, and empty metadata cells become null. Column names must be nonempty and unique ignoring case, and attributes must not conflict with `image_field_name`, `image_path`, `geometry`, or the GeoPackage `fid`. The CSV is read once in the parent process. Its attributes survive postprocessing and can be referenced by `weighted_seamline(rank_function=...)` or `markov_triangles(image_rank_function=...)`. See [ImageMetadata.csv](../examples/data_worldview/Input/ImageMetadata.csv) for illustrative WorldView values; replace them with your own measurements. When joining new metadata into an existing output, use `resume_from_outputs="no"` to regenerate it.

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

`markov_triangles` (also `Seamline.markov_triangles` and the `markov_triangles` CLI command) labels an adaptive overlap mesh using a Markov random field, then merges overlapping quadtree mosaics. Its dependencies are included in the standard `pip install spectralmatch` installation.

```python
from spectralmatch import markov_triangles

markov_triangles(
    input_images="images/*.tif",
    input_polygons="cleaned.gpkg",  # Optional; omission polygonizes band-1 validity masks.
    input_layer="footprints",
    output_mask="seamlines.gpkg",
    image_field_name="image",
    mesh_max_edge_length_curve=[[0, 20], [100, 20], [400, 200], [500, 200]],
    edge_variables_weights_gsds_bands=[
        ["laplacian_difference", 1.0, ["native"], [1]],
        ["laplacian_magnitude", 0.25, [100], [1]],
        # ["costs.tif", 0.5, {"largest": [2, 8]}, [1]],
    ],
    # image_rank_function="{quality} - {cloud_cover}",  # Optional footprint attributes.
    image_quality_weight=1.0,
    image_threads=4,
)
```

`input_images` determines raster paths; footprint `image_path` attributes are not used to locate imagery. Supplied footprints are never regenerated. Their identifier field must match every input basename without extension, as with the other seamline methods: either the stored value contains the current basename, or the current basename retains the stored source stem. Matching is case-insensitive and literal; for example `folder/scene_A.tif` matches `scene_A`. Repeated matching features are dissolved and first-match attributes are used for ranking. Choose distinct names carefully: a short name can match multiple field values. Inputs must be registered, color corrected and share a projected CRS. Footprints must lie inside their corresponding rasters.

Each term in `edge_variables_weights_gsds_bands` is `[name_or_path, weight, GSD selection, band selection]`. A single selection must be a plain one-item list, such as `["native"]`, `[100]`, or `[1]`. Two or more values require a reducer dictionary, such as `{"average": ["native", 4]}` or `{"largest": [1, 2, 3]}`. Reducers with only one value (for example `{"average": [1]}`) and multiple values without a reducer are rejected. Weights must be finite and nonnegative; **zero completely disables a term and its raster reads**. An empty list disables all raster costs. Reducers are `average`, `largest`, or `smallest`; band numbers start at 1. Each GSD must be a positive integer or `"native"`; floats and booleans are rejected. Integers are absolute pixel sizes in the projected CRS's linear units, not overview factors or fractions of raster dimensions. For example, `4` means four metres per pixel in a metre-based CRS. For the built-in Laplacian terms, `"native"` uses the smallest native pixel-axis length among all input images, giving the images a common comparison scale. For an external cost raster it uses that raster's own smallest pixel-axis length, or GDAL's suggested pixel size after reprojection to the working CRS. Resolved native sizes can be fractional. Selections such as `{"average": ["native", 4, 16]}` combine native and explicit scales. Repeating a variable in separate entries lets each scale receive its own weight.

| Variable | Cost when adjacent triangle labels differ |
| --- | --- |
| `laplacian_difference` | Absolute difference between the two image Laplacians, reduced over selected bands, then GSDs, then maximized along the shared edge. |
| `laplacian_magnitude` | Absolute Laplacian of each image, reduced over bands, then GSDs, then maximized along the edge; the two image costs are averaged. This penalizes texture even where the images agree. |
| Raster path | Direct raster values reduced over bands, then GSDs, then maximized along the edge. No derivatives or inter-image subtraction are applied. Samples must be finite and nonnegative. External costs may use a different CRS; GDAL reprojects them. |

Costs are summed after multiplication by their weights and are zero between equal labels. Values retain their original numeric units without automatic normalization; choose weights appropriate to the image and cost-raster ranges. The explicit default in the function signature uses difference weight `1` at `"native"` and magnitude weight `0.25` at GSD `100` in CRS units, both using band `1`. These single-value selections do not aggregate. These entries are literal defaults in the function signature; only `"native"` needs resolution metadata. Setting the magnitude weight to zero gives the difference-only objective. Resampling and discrete numerical choices need not reproduce another implementation's exact seam.

GDAL average-resampled VRTs provide a common map-aligned grid for each requested GSD. The five-point Laplacian is `(east + west + north + south - 4 * center) / GSD²`. NumPy computes this stencil and the reductions in compiled array operations. GDAL pixel functions work on raster grids; applying them to child mosaics would require rasterizing their polygon ownership and could change behavior at boundaries, so the shared stencils retain the exact polygon sampling rules. Edge samples are spaced no farther apart than the smallest GSD in that term; these scales do not change the mesh. Raster values and validity masks are read in bounded 256-pixel windows, with up to 64 band windows cached per node. Before reading, requests are grouped by resolved GSD and source. The two built-in variables share one batch of Laplacians per candidate/GSD using the union of requested bands and coordinates; repeated external-raster terms similarly share direct samples. This also handles overlapping band lists, reordered bands, differing scale lists and `"native"` aliases that resolve to an explicit GSD. Each term retains its original sample locations and reducers, so adding another term does not change its cost. Grouping avoids relying on the window cache to share reads between terms, even when their requests span more than 64 windows. Overlapping nodes may still reread the same raster areas. Missing stencil neighbors extend the center value; valid slivers omitted by resampling at rotated edges use the native pixel. Invalid center samples inside footprints raise an error. Edges forced to use the same image on both sides are excluded before raster sampling. Remaining edges are sampled only for candidate images eligible on either side; samples, bands and GSDs are shared across cost terms. The solver must evaluate candidate edges before choosing the final seam. Laplacian neighborhoods and raster storage blocks still require surrounding pixel reads. Only automatic footprint generation polygonizes full raster validity masks.

Parameters use `image_*` for image quality, `edge_*` for seam costs, `foreground_*` for protected polygons, `mesh_*` for triangles, `quadtree_*` for subdivision, and `solver_*` for optimization. Shared input/output, worker, logging and resume parameters retain their library names.

`image_rank_function` uses the same field-expression evaluator as `weighted()`. Raw scores are saved as `quality_score` (null without a ranking expression). Scores are min-max normalized across all inputs into penalties from 0 for best to 1 for worst; equal scores incur zero penalty. `image_rank_descending=True` favors larger scores, and False favors smaller ones. Assigning a triangle to an image adds `image_quality_weight * triangle_area * quality_penalty` to the objective, so better images are encouraged to occupy more area. Composite child mosaics retain the original images' area-weighted penalties. A zero `image_quality_weight` removes this preference while retaining saved scores. Quality affects area ownership, independently of seam texture costs. Ownership is limited to whole eligible triangles, so even the best image may not receive its entire overlap footprint.

For a spatial preference, explicitly add `{stat:center_distance}` to the Markov
expression. The default remains `image_rank_function=None`; existing expressions
without triangle statistics retain the image-level normalization described above.

```python
image_rank_function = "{var:quality} - 0.01 * {stat:center_distance}"

# Optional: weight the complete score by the triangle's area.
image_rank_function = (
    "{stat:triangle_area} * ({var:quality} - 0.01 * {stat:center_distance})"
)
```

`{var:quality}` reads the source image's attribute. `{stat:center_distance}` is
calculated for each eligible triangle–image pair, from the triangle's centroid
to the original source footprint's centroid. If the footprint centroid is outside
valid coverage or in a hole, it is snapped to the nearest point on the valid
footprint, including its boundary. Distances use the projected CRS's linear
units (metres in a metre-based CRS), without image-radius normalization. With
`image_rank_descending=True`, subtracting distance favors central portions of
each image; `0.01` deducts one quality point per 100 CRS units.

`{stat:triangle_area}` is the current mesh triangle's area in squared projected
CRS units. `{stat:polygon_area}` is the source polygon component's area, as used
by coverage and weighted ranking; it does not change from triangle to triangle.
The old `{stat:area_crs}` name is no longer supported.

Expressions containing `center_distance` or `triangle_area` use their raw scores
without min-max normalization or automatic area weighting. Multiply the entire
expression by `{stat:triangle_area}` to give triangles influence proportional to
the ground they cover. Omitting it gives each triangle one contribution, so
regions with more triangles can have more influence. The coefficient inside
the expression balances quality against distance, while `image_quality_weight`
multiplies the complete assignment cost relative to seam-edge costs. Zero weight
skips triangle-statistic evaluation.

Source centers, attributes and image-level summaries are fixed before quadtree
clipping. At parent nodes, each child mosaic uses the original source image at
the triangle centroid. Triangle centroids and distances are calculated in
batches, and the expression is evaluated on arrays instead of once per triangle
in Python. No statistic column is added to the input table. The output
`quality_score` is null for these spatial expressions because their score varies
across triangles. Coverage and weighted seamlines reject `center_distance` and
`triangle_area` because they lack triangle context.

Triangle size is controlled by a piecewise straight line:

```python
mesh_max_edge_length_curve=[[0, 20], [100, 20], [400, 200], [500, 200]],
```

Each point is `[distance from a footprint boundary, maximum triangle edge length]`
in projected CRS units. Every supplied point lies on the line. Adjacent points
are joined with straight segments, and the value stays constant before the first
and after the last point. Any number of points is accepted, including one for
constant sizing. Distances must be nonnegative and strictly increasing; edge
lengths must be positive and nondecreasing.

In a metre-based CRS this example uses 20 m edges through distance 100 m, grows
linearly to 200 m edges at distance 400 m, and stays at 200 m thereafter. `None`
uses this default profile. There is no curve fitting, cubic smoothing, or separate
area/angle control.

Graph cuts optimize the mesh edges, not every original pixel boundary. Alpha
expansion finds a move-local minimum, not necessarily a global minimum.
`smallest`-reduced differences can violate metric assumptions, so they use
alpha-beta swaps. `foreground_path` and optional `foreground_layer` forbid seams
through protected interiors by contracting intersecting edges; infeasible
protection raises an error.

Adaptive meshing partitions exact coverage into regions with constant eligible sources.
Single-source regions remain fixed polygonal faces, including their holes; they
need no interior triangulation. Overlapping regions use adaptive square subdivisions
and diagonals, with constrained triangulation of their exact boundary intersections.
Every source-eligibility boundary is retained, so thin overlaps are not lost through
centroid ownership tests. The curve gives an upper sizing bound, not a minimum
edge size: clipping may create much shorter edges. A conservative distance bound over each cell determines
its diagonal length; boundary clipping can create shorter edges and small angles.
There is no recursive angle refinement. Boundary simplification is used only to
accelerate distance queries, with its tolerance included in the conservative bound;
it never changes the actual coverage polygons. Parent sizing also references the
original footprints clipped to the node. This is spatial refinement by distance,
not iterative seam-convergence refinement, and it does not guarantee an optimal
seam. Graph cuts still optimize the available mesh edges.

Raster sampling subtracts the map-space origin before converting coordinates to
pixels. Invalid samples within 256 coordinate-scale floating-point steps of a
footprint boundary may be retried a tiny distance inside the same polygon. This
automatic tolerance is independent of mesh sizing and sampling GSD. Valid bands
are preserved; genuine interior NoData still raises an error identifying the
raster, coordinate, selected bands and sampling scale.

`solver_max_iterations=50` limits graph-cut sweeps per node and warns when reached. Quadtree defaults are `quadtree_max_images_per_leaf=16`, `quadtree_overlap=0.1`, and `quadtree_max_depth=8`; `quadtree_max_depth=0` optimizes one global mesh. Each completed child acts as a virtual image at its parent. Each node has a three-million-face safety budget. Exceeding it raises an error requesting larger edge lengths in the profile. `image_threads=None` runs serially, a positive integer or `"cpu"` selects local processes, and `concurrent_processing_backend="dask"` with `dask_scheduler` uses the shared Dask executor. Parallelism is across quadtree nodes; a single root node uses one worker. GDAL reads and warps use one thread within each node to avoid inheriting an unusable thread pool from earlier raster stages. With `debug_logs=True`, mesh construction, adjacency, raster sampling, graph cuts and polygon merging report progress and elapsed time. Files must be accessible to all workers. The parent alone writes the output, and `.incomplete` markers prevent reuse after failures. `resume_from_outputs` accepts `"no"`, `"yes"`, and `"validate"`.

::: spectralmatch.seamline.Seamline
