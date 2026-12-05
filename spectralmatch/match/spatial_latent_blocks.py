"""Fit and interpolate local consensus lookups on a shared CRS grid."""

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import numpy as np
from osgeo import gdal
from scipy.spatial import cKDTree

from ..joint_coregistration.joint_coregistration import _output_creation_options
from ..utils import _process_image_overview, _resolve_window_size
from ..utils_compression import raster_creation_options
from ..utils_output import writing_outputs
from ..utils_progress import gdal_progress
from .spatial_latent_consensus import _weighted_quantiles, joint_curves


@dataclass(frozen=True)
class OverlapSamples:
    coordinates: np.ndarray
    pixels: tuple[np.ndarray, np.ndarray]
    weights: np.ndarray


def fit_spatial_blocks(overlaps, block_size, max_samples, identity_weight):
    """Reuse the global PIF weights and fit consensus curves near each grid center."""
    ranks = np.linspace(.01, .99, 65)
    minimum = max(8, min(400, max_samples / 32))
    full_support = max(2 * minimum, min(2000, max_samples / 8))
    candidates = set()
    sources = []
    for first, second, samples in overlaps:
        keep = samples.weights > 0
        coordinates = samples.coordinates[keep]
        if not len(coordinates):
            continue
        cells = np.unique(np.floor(coordinates / block_size - .5).astype(np.int64), axis=0)
        for ix, iy in cells:
            candidates.update((int(ix) + dx, int(iy) + dy)
                              for dx in range(-3, 5) for dy in range(-3, 5))
        sources.append((first, second, cKDTree(coordinates),
                        tuple(pixels[keep] for pixels in samples.pixels), samples.weights[keep]))

    results = {}
    for key in sorted(candidates):
        center = (np.asarray(key) + .5) * block_size
        local_pairs = []
        incident = {}
        for first, second, tree, pixels, pif_weights in sources:
            selection = tree.query_ball_point(center, 3 * block_size, return_sorted=True)
            if len(selection) < 2:
                continue
            distance = (tree.data[selection] - center) / block_size
            weights = pif_weights[selection] * np.exp(-.5 * np.sum(distance**2, axis=1))
            support = weights.sum()
            if support < 2:
                continue
            quantiles = np.stack([_weighted_quantiles(scene[selection], weights, ranks)
                                  for scene in pixels])
            local_pairs.append((first, second, support, quantiles))
            for image in (first, second):
                incident[image] = incident.get(image, 0.) + support
        if any(support > minimum for support in incident.values()):
            for image, curves in joint_curves(local_pairs, identity_weight).items():
                fraction = min(1., (incident[image] - minimum) / (full_support - minimum))
                if fraction > 0:
                    results.setdefault(image, {})[key] = (fraction, curves)
    return results


def _block_weights(transform, window, coordinates, block_size):
    """Yield the nonzero bilinear basis weights for this raster window."""
    left, top, width, height = window
    columns = left + np.arange(width) + .5
    rows = top + np.arange(height) + .5
    x = (transform[0] + columns * transform[1]) / block_size - .5
    y = (transform[3] + rows * transform[5]) / block_size - .5
    if transform[2] == 0 and transform[4] == 0:
        for ix, iy in coordinates[
            (coordinates[:, 0] > x.min() - 1) & (coordinates[:, 0] < x.max() + 1)
            & (coordinates[:, 1] > y.min() - 1) & (coordinates[:, 1] < y.max() + 1)
        ]:
            px = np.flatnonzero(np.abs(x - ix) < 1)
            py = np.flatnonzero(np.abs(y - iy) < 1)
            if px.size and py.size:
                pixels = np.s_[py[0]:py[-1]+1, px[0]:px[-1]+1]
                yield (ix, iy), pixels, np.outer(1 - np.abs(y[py] - iy), 1 - np.abs(x[px] - ix))
    else:
        x = x[None, :] + rows[:, None] * (transform[2] / block_size)
        y = y[:, None] + columns[None, :] * (transform[4] / block_size)
        for ix, iy in coordinates[
            (coordinates[:, 0] > x.min() - 1) & (coordinates[:, 0] < x.max() + 1)
            & (coordinates[:, 1] > y.min() - 1) & (coordinates[:, 1] < y.max() + 1)
        ]:
            weight = np.maximum(0., 1 - np.abs(x - ix)) * np.maximum(0., 1 - np.abs(y - iy))
            pixels = weight > 0
            if pixels.any():
                yield (ix, iy), pixels, weight[pixels]


def _displacement(pixels, curve):
    # The curve has constant-displacement tails, as in whole-scene consensus.
    knots, adjusted = curve
    return np.interp(pixels, knots, adjusted - knots)


def _write_blocks(source, destination, global_curves, blocks, block_size, nodata, size):
    width, height = source.RasterXSize, source.RasterYSize
    transform = source.GetGeoTransform()
    coordinates = np.asarray(list(blocks), dtype=np.int64)
    readers = []
    for index in range(1, source.RasterCount + 1):
        input_band = source.GetRasterBand(index)
        output_band = destination.GetRasterBand(index)
        output_band.SetDescription(input_band.GetDescription())
        output_band.SetColorInterpretation(input_band.GetColorInterpretation())
        output_band.SetUnitType(input_band.GetUnitType())
        output_band.SetNoDataValue(nodata)
        flags = input_band.GetMaskFlags()
        mask = None
        if not (flags & gdal.GMF_ALL_VALID or
                flags == gdal.GMF_NODATA and input_band.GetNoDataValue() == nodata):
            mask = input_band.GetMaskBand()
        readers.append((flags, mask))
    destination.SetProjection(source.GetProjection())
    destination.SetGeoTransform(transform)

    progress = gdal_progress('Writing interpolated lookup raster')
    columns = range(0, width, size)
    rows = range(0, height, size)
    count = 0
    for top in rows:
        for left in columns:
            w, h = min(size, width-left), min(size, height-top)
            window = left, top, w, h
            pixels = source.ReadAsArray(*window).reshape(source.RasterCount, h, w)
            weights = list(_block_weights(transform, window, coordinates, block_size))
            valid_data_mask = None
            for index, (values, curve, (flags, mask)) in enumerate(zip(pixels, global_curves, readers)):
                displacement = _displacement(values, curve)
                output = values + displacement
                for key, region, weight in weights:
                    fraction, local = blocks[key]
                    adjustment = _displacement(values[region], local[index]) - displacement[region]
                    output[region] += (fraction * weight) * adjustment
                valid = np.isfinite(values) & (values != nodata)
                if mask is not None:
                    if flags & gdal.GMF_PER_DATASET:
                        if valid_data_mask is None:
                            valid_data_mask = mask.ReadAsArray(*window) != 0
                        valid &= valid_data_mask
                    else:
                        valid &= mask.ReadAsArray(*window) != 0
                output[~valid] = nodata
                destination.GetRasterBand(index+1).WriteArray(output, left, top)
            count += 1
            if progress is not None:
                progress(count / (len(columns)*len(rows)), '', None)


def write_spatial_image(path, output, global_curves, blocks, block_size, dtype, nodata,
                        window_size, save_as_cog, scales, tile_thread_on, tile_thread_workers,
                        debug_logs):
    size = _resolve_window_size(window_size, path, debug_logs) or 256
    size = max(16, math.ceil(size/16)*16)
    _, options = _output_creation_options(False, size, tile_thread_on, tile_thread_workers)
    with tempfile.TemporaryDirectory() as temp, writing_outputs(output) as (work,):
        Path(work).parent.mkdir(parents=True, exist_ok=True)
        target = str(Path(temp)/'interpolated.tif') if save_as_cog else work
        with gdal.Open(path) as source:
            info = (source.RasterXSize, source.RasterYSize, source.RasterCount,
                    gdal.GetDataTypeByName(dtype))
            with gdal.GetDriverByName('GTiff').Create(target, *info,
                                                      options=raster_creation_options(options)) as dest:
                _write_blocks(source, dest, global_curves, blocks, block_size, nodata, size)
        if scales:
            _process_image_overview(target, scales, tile_thread_on, tile_thread_workers, debug_logs)
        if save_as_cog:
            driver, options = _output_creation_options(True, size, tile_thread_on, tile_thread_workers)
            with gdal.Translate(work, target, format=driver,
                                creationOptions=raster_creation_options(options, driver)):
                pass
