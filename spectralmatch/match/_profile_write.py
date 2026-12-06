"""Apply a fitted spectral profile to the original raster in bounded windows."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from osgeo import gdal, gdal_array

from ..joint_coregistration.joint_coregistration import _output_creation_options
from ..utils import _process_image_overview, _resolve_window_size
from ..utils_compression import raster_creation_options
from ..utils_output import _companions, current_output_context, output_context, writing_outputs
from ..utils_progress import gdal_progress
from ..utils_thread_balance import current_tile_threads


_PREDICTION_BATCH = 32768
_QUEUED_RASTER_BYTES = 64 * 1024**2


def _output_type(dtype, nodata):
    code = gdal.GetDataTypeByName(dtype)
    numeric = gdal_array.GDALTypeCodeToNumericTypeCode(code)
    if numeric is None or np.dtype(numeric).kind not in "iuf":
        raise ValueError(f"Unsupported spectral profile output type {dtype!r}")
    numeric = np.dtype(numeric)
    if numeric.kind in "iu":
        limits = np.iinfo(numeric)
        if not math.isfinite(nodata) or int(nodata) != nodata or not limits.min <= nodata <= limits.max:
            raise ValueError(f"NoData {nodata!r} cannot be represented as {dtype}")
        nodata = numeric.type(nodata)
        adjacent = numeric.type(int(nodata) - 1 if nodata == limits.max else int(nodata) + 1)
    else:
        limits = np.finfo(numeric)
        if not math.isnan(nodata) and (not math.isfinite(nodata) or abs(nodata) > limits.max):
            raise ValueError(f"NoData {nodata!r} cannot be represented as {dtype}")
        nodata = numeric.type(nodata)
        adjacent = np.nextafter(nodata, numeric.type(-np.inf if nodata == limits.max else np.inf))
    return code, numeric, nodata, adjacent


def _convert(values, dtype):
    if values.dtype == dtype:
        return values.copy()
    if dtype.kind == "f":
        limits = np.finfo(dtype)
        return np.clip(values, -limits.max, limits.max).astype(dtype)
    limits = np.iinfo(dtype)
    if values.dtype.kind in "iu":
        bounds = np.iinfo(values.dtype)
        if bounds.min < limits.min or bounds.max > limits.max:
            values = np.clip(values, max(bounds.min, limits.min), min(bounds.max, limits.max))
        return values.astype(dtype)
    working_type = np.float64 if dtype.itemsize >= 4 else np.float32
    rounded = np.rint(np.where(np.isfinite(values), values, 0).astype(working_type, copy=False))
    low, high = float(limits.min), float(limits.max)
    if high > limits.max:
        safe_high = np.nextafter(high, -np.inf)
        clipped = np.clip(rounded, low, safe_high).astype(dtype)
        clipped[rounded >= high] = limits.max
        return clipped
    return np.clip(rounded, low, high).astype(dtype)


def _band_metadata(source, destination, nodata, code):
    destination.SetProjection(source.GetProjection())
    transform = source.GetGeoTransform(can_return_null=True)
    if transform is not None:
        destination.SetGeoTransform(transform)
    destination.SetMetadata({key: value for key, value in source.GetMetadata().items()
                             if key != "NODATA_VALUES"})
    masks, original_nodata, alpha_bands = [], [], []
    for number in range(1, source.RasterCount + 1):
        band = source.GetRasterBand(number)
        output = destination.GetRasterBand(number)
        output.SetDescription(band.GetDescription())
        output.SetUnitType(band.GetUnitType())
        output.SetColorInterpretation(band.GetColorInterpretation())
        output.SetMetadata({key: value for key, value in band.GetMetadata().items()
                            if not key.startswith("STATISTICS_")})
        if band.GetScale() is not None:
            output.SetScale(band.GetScale())
        if band.GetOffset() is not None:
            output.SetOffset(band.GetOffset())
        if band.GetColorInterpretation() == gdal.GCI_AlphaBand:
            alpha_bands.append(number - 1)
        table = band.GetColorTable()
        if table is not None and code in (gdal.GDT_Byte, gdal.GDT_UInt16):
            output.SetColorTable(table)
        if code == gdal.GDT_Int64:
            output.SetNoDataValueAsInt64(int(nodata))
        elif code == gdal.GDT_UInt64:
            output.SetNoDataValueAsUInt64(int(nodata))
        else:
            output.SetNoDataValue(float(nodata))
        original_nodata.append(band.GetNoDataValue())
        flags = band.GetMaskFlags()
        # NoData masks are already applied by the numeric comparisons below.
        mask = None if flags in (gdal.GMF_ALL_VALID, gdal.GMF_NODATA) else band.GetMaskBand()
        masks.append((flags, mask))
    return transform, masks, original_nodata, alpha_bands


def _read_tile(source, window, masks, original_nodata, requested_nodata):
    _, _, width, height = window
    raw = source.ReadAsArray(*window).reshape(source.RasterCount, height, width)
    if raw.dtype.kind not in "iuf":
        raise ValueError("Spectral profile writing requires real-valued source bands")
    valid = np.isfinite(raw) & (raw != requested_nodata)
    shared_mask = None
    for number, ((flags, mask), sentinel) in enumerate(zip(masks, original_nodata)):
        if sentinel is not None:
            valid[number] &= raw[number] != sentinel
        if mask is not None:
            if flags & gdal.GMF_PER_DATASET:
                if shared_mask is None:
                    shared_mask = mask.ReadAsArray(*window) != 0
                valid[number] &= shared_mask
            else:
                valid[number] &= mask.ReadAsArray(*window) != 0
    return raw, valid


def _adjust_tile(model, window, transform, raw, valid, dtype, nodata, adjacent, alpha_bands):
    result = _convert(raw, dtype)
    if model is not None:
        left, top, _, _ = window
        rows, cols = np.nonzero(valid.all(axis=0))
        input_dtype = np.result_type(raw.dtype, np.float32)
        x0, dx, rx, y0, ry, dy = transform
        for start in range(0, len(rows), _PREDICTION_BATCH):
            span = slice(start, start + _PREDICTION_BATCH)
            rr, cc = rows[span], cols[span]
            x, y = left + cc + 0.5, top + rr + 0.5
            xy = np.column_stack((x0 + dx * x + rx * y, y0 + ry * x + dy * y))
            spectra = np.ascontiguousarray(raw[:, rr, cc].T, dtype=input_dtype)
            corrected = np.asarray(model.predict(spectra, xy))
            if corrected.shape != spectra.shape or not np.isfinite(corrected).all():
                raise ValueError("Spectral profile produced invalid predictions")
            adjusted = _convert(corrected, dtype)
            for index in alpha_bands:
                adjusted[:, index] = result[index, rr, cc]
            result[:, rr, cc] = adjusted.T
    result[valid & (result == nodata)] = adjacent
    result[~valid] = nodata
    return result


def _write_tiles(source, destination, model, size, code, numeric, nodata, adjacent,
                 requested_nodata, workers):
    transform, masks, original_nodata, alpha_bands = _band_metadata(source, destination, nodata, code)
    if model is not None and transform is None:
        raise ValueError("Spectral profile application requires the original affine transform")
    progress = gdal_progress("Writing spectral profile raster")
    width, height = source.RasterXSize, source.RasterYSize
    side = min(size, 1024)
    total = math.ceil(width / side) * math.ceil(height / side)
    windows = ((left, top, min(side, width - left), min(side, height - top))
               for top in range(0, height, side) for left in range(0, width, side))
    # A reader and writer share each GDAL dataset on this thread. Only the
    # CPU calculation runs concurrently, with a fixed cap on buffered tiles.
    max_tile_pixels = min(side, width) * min(side, height)
    bytes_per_pixel = source.RasterCount * (9 + numeric.itemsize)
    in_flight = max(1, _QUEUED_RASTER_BYTES // (max_tile_pixels * bytes_per_pixel))
    in_flight = min(workers, total, in_flight) if model is not None else 1

    count = 0

    def write(window, result):
        nonlocal count
        if destination.WriteArray(result, window[0], window[1]) != gdal.CE_None:
            raise RuntimeError(f"Failed writing spectral profile window {window}")
        count += 1
        if progress is not None:
            progress(count / total, "", None)

    def arguments(window):
        raw, valid = _read_tile(source, window, masks, original_nodata, requested_nodata)
        return model, window, transform, raw, valid, numeric, nodata, adjacent, alpha_bands

    if in_flight == 1:
        for window in windows:
            write(window, _adjust_tile(*arguments(window)))
        return

    queue = deque()
    with ThreadPoolExecutor(max_workers=in_flight) as pool:
        for window in windows:
            if len(queue) == in_flight:
                previous, result = queue.popleft()
                write(previous, result.result())
            queue.append((window, pool.submit(_adjust_tile, *arguments(window))))
        for window, result in queue:
            write(window, result.result())


def write_profile_image(path, output, model, dtype, nodata, window_size, save_as_cog,
                        scales, tile_thread_on, tile_thread_workers, debug_logs):
    """Write a native-grid corrected image or copy the source where no model exists."""
    code, numeric, stored_nodata, adjacent = _output_type(dtype, nodata)
    size = _resolve_window_size(window_size, path, debug_logs) or 256
    size = max(16, math.ceil(size / 16) * 16)
    workers = current_tile_threads(tile_thread_workers) if tile_thread_on else 1
    _, creation = _output_creation_options(False, size, tile_thread_on, tile_thread_workers)
    output = str(output)
    parent = Path(output).parent
    parent.mkdir(parents=True, exist_ok=True)
    postfix, finalizer = current_output_context()
    scratch = TemporaryDirectory(prefix=".spectral-profile-", dir=parent) if save_as_cog else nullcontext()
    work = None
    try:
        with scratch as directory, output_context(postfix or ".profile-" + uuid4().hex, finalizer):
            with writing_outputs(output) as (work,):
                target = str(Path(directory) / "pixels.tif") if save_as_cog else work
                with gdal.Open(str(path), gdal.GA_ReadOnly) as source:
                    with gdal.GetDriverByName("GTiff").Create(
                        target, source.RasterXSize, source.RasterYSize, source.RasterCount, code,
                        options=raster_creation_options(creation),
                    ) as destination:
                        _write_tiles(source, destination, model, size, code, numeric, stored_nodata,
                                     adjacent, nodata, workers)
                if scales:
                    _process_image_overview(target, scales, tile_thread_on, tile_thread_workers, debug_logs)
                if save_as_cog:
                    driver, creation = _output_creation_options(True, max(128, size),
                                                                tile_thread_on, tile_thread_workers)
                    if tile_thread_on:
                        creation.append(f"NUM_THREADS={workers}")
                    with gdal.Translate(work, target, format=driver,
                                        creationOptions=raster_creation_options(creation, driver),
                                        callback=gdal_progress("Writing profile COG")):
                        pass
    finally:
        if work is not None and not postfix:
            for filename in (work, *_companions(work)):
                Path(filename).unlink(missing_ok=True)
