"""Sample same-ground squares directly on original projected raster grids."""

import math
from numbers import Real
import re

import numpy as np


def parse_sample_window_size(value):
    """Parse a positive width such as '10px', '10crs', or '0.003crs'."""
    if not isinstance(value, str):
        raise ValueError("sample_window_size needs an explicit px or crs unit, such as 10crs.")
    match = re.fullmatch(r"([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(px|crs)",
                         value.strip(), re.IGNORECASE)
    if match is None:
        raise ValueError("sample_window_size needs a positive number followed by px or crs.")
    number, unit = float(match[1]), match[2].lower()
    if not math.isfinite(number) or number <= 0:
        raise ValueError("sample_window_size must be finite and positive.")
    if unit == "px" and not number.is_integer():
        raise ValueError("Pixel sample windows require a positive integer pixel count.")
    return (int(number) if unit == "px" else number), unit


def _window(value):
    if isinstance(value, str):
        return parse_sample_window_size(value)
    if isinstance(value, Real):
        value = (value, "crs")
    try:
        count, unit = value
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid native sample window size.") from exc
    if (unit not in ("px", "crs") or isinstance(count, bool) or not isinstance(count, Real)
            or not math.isfinite(count) or count <= 0):
        raise ValueError("Invalid native sample window size.")
    if unit == "px" and count != int(count):
        raise ValueError("Pixel sample windows require a positive integer pixel count.")
    return count, unit


def _transform(dataset):
    x, dx, rotate_x, y, rotate_y, dy = dataset.GetGeoTransform()
    if rotate_x != 0 or rotate_y != 0 or min(dx, -dy) <= 0:
        raise ValueError("Native window sampling requires a north-up raster.")
    if not all(math.isfinite(i) for i in (x, y, dx, dy)):
        raise ValueError("Native window sampling requires a finite raster geotransform.")
    return x, dx, y, -dy


def validate_common_crs(left, right):
    """Confirm that original ground coordinates mean the same in both inputs."""
    left_srs, right_srs = left.GetSpatialRef(), right.GetSpatialRef()
    if (not left_srs or not right_srs or not left_srs.IsProjected()
            or not right_srs.IsProjected() or not left_srs.IsSame(right_srs)):
        raise ValueError("Native sample windows require both rasters in the same projected CRS.")
    _transform(left)
    _transform(right)


def _pixel_ranges(dataset, xy, windows):
    """Convert half-open projected squares to original pixel-center rectangles."""
    x, dx, y, dy = _transform(dataset)
    shape = (len(windows), len(xy))
    c, r = np.full((2, len(xy)), np.nan)
    finite = np.isfinite(xy).all(axis=1)
    c[finite] = (xy[finite, 0] - x) / dx
    r[finite] = (y - xy[finite, 1]) / dy
    keep = np.flatnonzero(
        finite & (c >= 0) & (c < dataset.RasterXSize) & (r >= 0) & (r < dataset.RasterYSize)
    )
    c, r = c[keep][None, :], r[keep][None, :]
    size = np.asarray([count for count, _ in windows], dtype=np.float64)[:, None]
    pixel_window = np.asarray([unit == "px" for _, unit in windows])[:, None]
    radii_x, radii_y = size / (2 * dx), size / (2 * dy)
    nearest = size < max(dx, dy)
    left = np.where(nearest, np.floor(c), np.ceil(c - radii_x - 0.5))
    right = np.where(nearest, np.floor(c) + 1, np.ceil(c + radii_x - 0.5))
    top = np.where(nearest, np.floor(r), np.ceil(r - radii_y - 0.5))
    bottom = np.where(nearest, np.floor(r) + 1, np.ceil(r + radii_y - 0.5))
    # Nearest centered N×N pixel rectangle. If two centers are equally close,
    # use the rectangle with the larger column or row number.
    px_left, px_top = np.floor(c - size / 2 + 0.5), np.floor(r - size / 2 + 0.5)
    left = np.where(pixel_window, px_left, left)
    right = np.where(pixel_window, px_left + size, right)
    top = np.where(pixel_window, px_top, top)
    bottom = np.where(pixel_window, px_top + size, bottom)
    l, t, rr, b = (np.clip(a, 0, size).astype(np.int64).ravel()
                   for a, size in zip((left, top, right, bottom),
                                      (dataset.RasterXSize, dataset.RasterYSize,
                                       dataset.RasterXSize, dataset.RasterYSize)))
    output = (np.arange(len(windows))[:, None] * len(xy) + keep[None, :]).ravel()
    ok = (rr > l) & (b > t)
    return shape, output[ok], l[ok], t[ok], rr[ok], b[ok]


def _tile_groups(left, top, right, bottom, tw, th, across):
    """Group every request/tile intersection, including cross-tile windows."""
    x, y = left // tw, top // th
    cols = (right - 1) // tw - x + 1
    rows = (bottom - 1) // th - y + 1
    counts = cols * rows
    start = np.cumsum(counts) - counts
    request = np.repeat(np.arange(len(counts)), counts)
    local = np.arange(len(request)) - start[request]
    tile = (y[request] + local // cols[request]) * across + x[request] + local % cols[request]
    order = np.argsort(tile, kind="stable")
    tile, request = tile[order], request[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(tile)) + 1, len(tile)]
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        if last > first:
            yield int(tile[first]), request[first:last]


def _prefix_value(integral, bounds):
    left, top, right, bottom = bounds
    np.cumsum(integral, axis=1, out=integral)
    np.cumsum(integral, axis=0, out=integral)
    return integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]


def _raster_validity(dataset):
    from osgeo import gdal

    nodata, masks = [], []
    shared_mask = False
    for index in range(1, dataset.RasterCount + 1):
        band = dataset.GetRasterBand(index)
        nodata.append(band.GetNoDataValue())
        flags = band.GetMaskFlags()
        if flags & gdal.GMF_ALL_VALID or flags == gdal.GMF_NODATA:
            continue
        if flags & gdal.GMF_PER_DATASET:
            if shared_mask:
                continue
            shared_mask = True
        masks.append((index, band.GetMaskBand()))
    return nodata, masks


def _pixel_valid(validity, block, read, nodata, geometry, transform, emit):
    valid = np.isfinite(block).all(axis=0)
    if nodata is not None:
        valid &= (block != nodata).all(axis=0)
    nodata_values, masks = validity
    for values, metadata_nodata in zip(block, nodata_values):
        if metadata_nodata is not None:
            valid &= values != metadata_nodata
    for index, band in masks:
        mask = band.ReadAsArray(*read)
        if mask is None:
            raise RuntimeError(f"Could not read native raster mask {index} in window {read}.")
        valid &= mask != 0
        emit([index], mask.nbytes, "mask")
    if geometry is not None:
        from shapely import intersects_xy

        x0, dx, y0, dy = transform
        x, y, width, height = read
        xs = x0 + (x + np.arange(width) + 0.5) * dx
        ys = y0 - (y + np.arange(height) + 0.5) * dy
        valid &= intersects_xy(geometry, xs[None, :], ys[:, None])
    return valid


def sample_windows(dataset, xy, widths, *, nodata=None, geometry=None, audit=None):
    """Read original pixels once per touched tile and return all-band-valid means.

    Widths are numeric ground lengths, unit-bearing strings, or parsed
    (size, unit) tuples. Return shape is
    (number of widths, number of coordinates, number of source bands). Pixel
    centers inside the square contribute equally. Squares are clipped at
    the source boundary; a center outside the source is invalid. Widths below
    one native pixel on either axis take the nearest original pixel. A pixel
    window is an exact N×N window on each source grid before edge clipping,
    with center ties resolved toward increasing column or row. A pixel
    contributes only if every band is valid. Invalid samples are all NaN.

    An optional projected Shapely geometry restricts included pixel centers.
    The audit callback receives one event for each native array read.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("Coordinates must have shape (N, 2).")
    if (isinstance(widths, (str, Real)) or
            (isinstance(widths, (tuple, list)) and len(widths) == 2
             and isinstance(widths[0], Real) and widths[1] in ("px", "crs"))):
        widths = [widths]
    windows = [_window(value) for value in widths]
    if not windows:
        raise ValueError("Supply at least one native sample window size.")
    count = dataset.RasterCount
    if not count:
        raise ValueError("Cannot sample a raster without bands.")
    shape, output, left, top, right, bottom = _pixel_ranges(dataset, xy, windows)
    sums = np.zeros((math.prod(shape), count), dtype=np.float64)
    valid_counts = np.zeros(math.prod(shape), dtype=np.int64)
    tw, th = dataset.GetRasterBand(1).GetBlockSize()
    across = (dataset.RasterXSize + tw - 1) // tw
    bands = list(range(1, count + 1))
    validity = _raster_validity(dataset)
    transform = _transform(dataset) if geometry is not None else None
    for tile, group in _tile_groups(left, top, right, bottom, tw, th, across):
        tile_x, tile_y = (tile % across) * tw, (tile // across) * th
        l, t = np.maximum(left[group], tile_x), np.maximum(top[group], tile_y)
        r, b = np.minimum(right[group], tile_x + tw), np.minimum(bottom[group], tile_y + th)
        x, y = int(l.min()), int(t.min())
        read = (x, y, int(r.max()) - x, int(b.max()) - y)

        def emit(indices, array_bytes, kind):
            if audit is not None:
                audit({"path": dataset.GetDescription(), "tile": tile, "pixel_window": list(read),
                       "bands": indices, "returned_array_bytes": array_bytes,
                       "regions": len(group), "kind": kind})

        block = dataset.ReadAsArray(*read, band_list=bands)
        if block is None:
            raise RuntimeError(f"Could not read native raster window {read}.")
        if count == 1:
            block = block.reshape(1, read[3], read[2])
        emit(bands, block.nbytes, "data")
        valid = _pixel_valid(validity, block, read, nodata, geometry, transform, emit)
        ids = output[group]
        l, r, t, b = l - x, r - x, t - y, b - y
        if ((r - l == 1) & (b - t == 1)).all():
            present = valid[t, l]
            sums[ids[present]] += block[:, t[present], l[present]].T
            valid_counts[ids] += present
            continue

        bounds = (l, t, r, b)
        integral = np.zeros((read[3] + 1, read[2] + 1), dtype=np.int64)
        integral[1:, 1:] = valid
        valid_counts[ids] += _prefix_value(integral, bounds)
        if not np.issubdtype(block.dtype, np.integer) or block.dtype.itemsize >= 8:
            integral = integral.astype(np.float64)
        for band, values in enumerate(block):
            integral[1:, 1:] = np.where(valid, values, 0)
            sums[ids, band] += _prefix_value(integral, bounds)

    values = np.full_like(sums, np.nan)
    np.divide(sums, valid_counts[:, None], out=values, where=valid_counts[:, None] > 0)
    return values.reshape((*shape, count))
