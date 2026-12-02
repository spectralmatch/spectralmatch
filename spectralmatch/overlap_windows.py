"""Check overlap windows before GDAL creates cropped or warped rasters."""

import math

from osgeo import gdal


def _reference_overlap_window(dataset, bounds):
    """Return a usable srcWin with GDAL's default nearest projWin rounding.

    Bounds are (xmin, ymin, xmax, ymax) in the dataset CRS. This mirrors
    gdal_translate_lib.cpp: offsets snap with a 0.001-pixel tolerance; GDAL
    3.11+ expands to the far edge, while older versions round the raw size.
    Returning this window for srcWin avoids rounding it a second time.
    Invalid/unsupported georeferencing is an error, not an empty overlap.
    """
    xmin, ymin, xmax, ymax = bounds
    if not all(math.isfinite(v) for v in bounds):
        raise ValueError("Overlap bounds must be finite.")
    if xmin >= xmax or ymin >= ymax:
        return None
    gt = dataset.GetGeoTransform(can_return_null=True)
    if gt is None or not all(math.isfinite(v) for v in gt):
        raise ValueError("Overlap cropping requires a finite geotransform.")
    if gt[2] != 0 or gt[4] != 0 or gt[1] <= 0 or gt[5] >= 0:
        raise ValueError("Projected overlap cropping requires an unrotated north-up geotransform.")
    xoff = math.floor((xmin - gt[0]) / gt[1] + 0.001)
    yoff = math.floor((ymax - gt[3]) / gt[5] + 0.001)
    if int(gdal.VersionInfo("VERSION_NUM")) >= 3110000:
        left = gt[0] + xoff * gt[1]
        top = gt[3] + yoff * gt[5]
        width = math.ceil((xmax - left) / gt[1] - 0.001)
        height = math.ceil((ymin - top) / gt[5] - 0.001)
    else:
        width = math.floor((xmax - xmin) / gt[1] + 0.5)
        height = math.floor((ymin - ymax) / gt[5] + 0.5)
    if width <= 0 or height <= 0:
        return None
    if (xoff >= dataset.RasterXSize or yoff >= dataset.RasterYSize
            or xoff + width <= 0 or yoff + height <= 0):
        return None
    return xoff, yoff, width, height

