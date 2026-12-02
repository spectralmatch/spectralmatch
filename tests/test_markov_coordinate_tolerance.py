"""Sampling remains stable at real map-coordinate scales and pixel boundaries."""

import importlib

import numpy as np
import pytest
from osgeo import gdal
from shapely.geometry import Point, box

module = importlib.import_module("spectralmatch.seamline.markov_triangles")

# The geotransform and sample that failed in root.3.0.3, band 1, GSD 100.
CRASH_TRANSFORM = (
    244575.92695420442, 0.37400000000000005, 0,
    2190356.9817425604, 0, -0.3740000000000044,
)
CRASH_POINT = np.array([[244583.69238247722, 2188291.7537425607]])


def test_crash_coordinate_stays_in_valid_pixel():
    inverse = gdal.InvGeoTransform(CRASH_TRANSFORM)
    # Demonstrate the cancellation that selected the adjacent NoData row.
    assert inverse[3] + inverse[5] * CRASH_POINT[0, 1] == 5522
    col, row = module._pixel_coordinates(CRASH_TRANSFORM, CRASH_POINT)
    assert int(np.floor(col[0])) == 20
    assert int(np.floor(row[0])) == 5521


@pytest.mark.parametrize("transform", [
    CRASH_TRANSFORM,
    (244575.92695420442, .374, .12, 2190356.9817425604, .08, -.374),
])
def test_pixel_coordinates_handle_rotation_and_empty_batches(transform):
    pixels = np.array([[.25, 1.75], [20.125, 5521.75]])
    points = np.array([gdal.ApplyGeoTransform(transform, *p) for p in pixels])
    col, row = module._pixel_coordinates(transform, points)
    np.testing.assert_allclose(np.column_stack((col, row)), pixels, rtol=0, atol=1e-8)
    col, row = module._pixel_coordinates(transform, np.empty((0, 2)))
    assert col.size == row.size == 0


@pytest.mark.parametrize("gsd", [.31, 100])
def test_nearly_inside_invalid_samples_retry_without_changing_valid_bands(gsd):
    bottom = 2_000_000.
    geometry = box(244500, bottom, 244700, bottom + 200)
    point = np.array([[244583., np.nextafter(bottom, np.inf)]])
    calls = []

    class Sampler:
        def sample(self, path, coordinates, bands, gsd, native_fallback=False):
            calls.append(coordinates.copy())
            # Model a boundary value lost to coordinate conversion. Band 1
            # must retain its original value when only band 2 needs recovery.
            y = coordinates[:, 1] - bottom
            return np.column_stack((y * 1e8, np.where(y > 1e-8, 165., np.nan)))

    assert geometry.contains(Point(point[0]))
    value = module._laplacian({"image": geometry}, {"image": "test.tif"},
                             point, (1, 2), gsd, Sampler())
    assert np.isfinite(value).all()
    assert len(calls) > 1  # Both coarse and fine GSDs take the recovery path.
    delta_y = calls[-1][:, 1] - point[0, 1]
    assert np.all(delta_y > 0)
    assert np.max(delta_y) <= 2 * 8 * module._geometry_roundoff(geometry)
    # Original center and valid upper neighbor are preserved in band 1.
    original_y = point[0, 1] - bottom
    upper_y = (point[0, 1] + gsd) - bottom
    assert value[0, 0] == pytest.approx((upper_y - original_y) * 1e8 / gsd**2)


def test_valid_near_boundary_samples_are_never_moved():
    geometry = box(244500, 2_000_000, 244700, 2_000_200)
    point = np.array([[244583., np.nextafter(2_000_000., np.inf)]])
    calls = []

    class Sampler:
        def sample(self, path, coordinates, bands, gsd, native_fallback=False):
            calls.append(coordinates.copy())
            return np.full((len(coordinates), 1), 165.)

    np.testing.assert_allclose(module._laplacian(
        {"image": geometry}, {"image": "test.tif"}, point, (1,), 100, Sampler()), 0)
    assert len(calls) == 1


def test_real_interior_nodata_is_not_recovered_and_error_identifies_sample():
    geometry = box(244500, 2_000_000, 244700, 2_000_200)
    point = np.array([[244583., 2_000_100.]])
    calls = []

    class Sampler:
        def sample(self, path, coordinates, bands, gsd, native_fallback=False):
            calls.append(coordinates.copy())
            return np.full((len(coordinates), 1), np.nan)

    with pytest.raises(ValueError, match="input=test.tif") as error:
        module._laplacian({"image": geometry}, {"image": "test.tif"},
                         point, (1,), 1, Sampler())
    assert "244583" in str(error.value) and "2000100" in str(error.value)
    assert "bands=[1]" in str(error.value)
    assert len(calls) == 1
