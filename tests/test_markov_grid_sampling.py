"""Regression coverage for world-grid seam costs and source sampling reuse."""

import numpy as np
from osgeo import gdal, osr
from pyproj import CRS
import pytest
import shapely

from spectralmatch.seamline._markov_grid import GridSampler, _ArrayCache, _Raster
from spectralmatch.seamline._markov_refinement import GridLevel


def _raster(path, values, resolution=1):
    height, width = values.shape
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, 1, gdal.GDT_Float32,
        options=["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16"],
    )
    reference = osr.SpatialReference()
    reference.ImportFromEPSG(6635)
    dataset.SetSpatialRef(reference)
    dataset.SetGeoTransform((0, resolution, 0, height*resolution, 0, -resolution))
    dataset.GetRasterBand(1).SetNoDataValue(-9999)
    dataset.GetRasterBand(1).WriteArray(values)
    dataset = None
    return str(path)


class _Expression:
    def evaluate(self, count, *, stats, raster_values):
        return np.sum(raster_values, axis=0)


def _terms(*features):
    return [(feature, 1, None, (1.,), None, (1,)) for feature in features]


def test_point_modes_and_area_average_across_masked_blocks(tmp_path):
    row, col = np.indices((32, 32))
    path = _raster(tmp_path/"ramp.tif", row+col)
    raster = _Raster(path, CRS.from_epsg(6635), _ArrayCache(4*1024**2))
    xy = np.array([[16, 16], [16.5, 16.5]])
    np.testing.assert_allclose(raster.sample(xy, (1,), "nearest", 0).ravel(), [32, 31])
    np.testing.assert_allclose(raster.sample(xy, (1,), "bilinear", 0).ravel(), 31)
    np.testing.assert_allclose(raster.sample(xy, (1,), "average", 2.25).ravel(), 31)
    values = np.full((32, 32), 7)
    values[15, 16] = -9999
    path = _raster(tmp_path/"masked.tif", values)
    masked = _Raster(path, CRS.from_epsg(6635), _ArrayCache(4*1024**2))
    np.testing.assert_allclose(masked.sample(xy, (1,), "average", 2.25).ravel(), 7)


@pytest.mark.parametrize("workers", [1, 2])
def test_nested_grid_reuses_same_ground_measurements_with_mixed_native_resolution(tmp_path, workers):
    rows, cols = np.indices((24, 24))
    first = _raster(tmp_path/"first.tif", rows+cols+1)
    rows, cols = np.indices((12, 12))
    second = _raster(tmp_path/"second.tif", 2*(rows+cols+1)+9, resolution=2)
    area = shapely.box(0, 0, 24, 24)
    candidates = [{"first": area}, {"second": area}]
    paths = {"first": first, "second": second}
    edges = [shapely.LineString([(6, 12), (18, 12)])]
    visible = np.ones((1, 2), dtype=bool)
    sampler = GridSampler(6635, 16, sampling_workers=workers, base_spacing=1)
    try:
        for spacing in (2, 1):
            level = GridLevel(4, None, spacing, 0, "bilinear", 2, 2*spacing)
            value = sampler.expression_costs(
                candidates, paths, edges, _terms("brightness_difference", "edge_mismatch"), visible,
                _Expression(), level=level,
            )
            np.testing.assert_allclose(value, [[9]], atol=1e-6)
        assert sampler.hits > 0
        assert sampler.misses > sampler.hits
    finally:
        sampler.close()


def test_exact_sample_preserves_cost_on_overlap_narrower_than_grid(tmp_path):
    first = _raster(tmp_path/"first.tif", np.full((24, 24), 10))
    values = np.full((24, 24), -9999)
    values[:, 6] = 30
    second = _raster(tmp_path/"second.tif", values)
    candidates = [
        {"first": shapely.box(0, 0, 24, 24)},
        {"second": shapely.box(6, 0, 7, 24)},
    ]
    edges = [shapely.LineString([(6.5, 8), (6.5, 16)])]
    paths = {"first": first, "second": second}
    visible = np.ones((1, 2), dtype=bool)
    sampler = GridSampler(6635, 16)
    try:
        value = sampler.expression_costs(
            candidates, paths, edges, _terms("brightness_difference"), visible, _Expression(),
            level=GridLevel(20, None, 4, 0, "nearest", 2, 6),
        )
        np.testing.assert_allclose(value, [[20]])
        with pytest.raises(ValueError, match="sampling memory budget"):
            sampler.expression_costs(
                candidates, paths, edges, _terms("brightness_difference"), visible, _Expression(),
                level=GridLevel(20, None, 4, 0, "nearest", 2, 100_000),
            )
    finally:
        sampler.close()
