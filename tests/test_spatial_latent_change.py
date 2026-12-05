from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

from spectralmatch import hm_mog, spatial_latent_change


def _write(path, values, east, pixel_size=1):
    bands, height, width = values.shape
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32604)
    with gdal.GetDriverByName("GTiff").Create(str(path), width, height, bands, gdal.GDT_Int16) as dataset:
        dataset.SetGeoTransform((east, pixel_size, 0, height * pixel_size, 0, -pixel_size))
        dataset.SetProjection(srs.ExportToWkt())
        for index, band_values in enumerate(values, 1):
            band = dataset.GetRasterBand(index)
            band.SetNoDataValue(-9999)
            band.WriteArray(band_values)
    return str(path)


def _read(path):
    with gdal.Open(path) as dataset:
        return dataset.ReadAsArray()


@pytest.mark.parametrize(("target_mode", "legacy_mode"),
                         [("consensus", "joint"), ("fixed_reference", "reference")])
def test_spatial_latent_change_uses_both_integer_solvers(tmp_path, target_mode, legacy_mode):
    rng = np.random.default_rng(419)
    ground = rng.integers(60, 650, (2, 48, 112), dtype=np.int16)
    images = []
    for index in range(3):
        east = 24 * index
        values = ground[:, :, east:east + 64] + 60 * index
        values[:, 0, 0] = -9999
        images.append(_write(tmp_path / f"scene{index}.tif", values, east))

    expected = [str(tmp_path / f"expected{index}.tif") for index in range(3)]
    params = dict(image_threads=1, compression=False)
    hm_mog(images, expected, target_mode=legacy_mode, max_iterations=50, **params)
    params["target_mode"] = target_mode

    folder = tmp_path / "matched"
    folder.mkdir()
    actual = spatial_latent_change(images, str(folder), **params)
    assert [Path(path).name for path in actual] == [
        f"scene{index}_SpatialLatentChange.tif" for index in range(3)
    ]
    for source, observed, target in zip(images, actual, expected):
        values = _read(observed)
        np.testing.assert_array_equal(values, _read(target))
        np.testing.assert_array_equal(values == -9999, _read(source) == -9999)
    pinned = np.array_equal(_read(actual[0]), _read(images[0]))
    assert pinned == (target_mode == "fixed_reference")

    stamp = Path(actual[0]).stat().st_mtime_ns
    Path(actual[-1]).unlink()
    assert spatial_latent_change(images, str(folder), resume_from_outputs="validate", **params) == actual
    assert Path(actual[0]).stat().st_mtime_ns == stamp
    np.testing.assert_array_equal(_read(actual[-1]), _read(expected[-1]))


@pytest.mark.parametrize(("minimum", "connected"), [(16, True), (20, False)])
def test_spatial_latent_change_min_overlap_area(tmp_path, minimum, connected):
    # The rasters share a column of 16 square-metre pixels.
    ground = np.arange(16 * 39, dtype=np.int16).reshape(1, 16, 39) + 50
    images = [
        _write(tmp_path / "west.tif", ground[:, :, :20], 0),
        _write(tmp_path / "east.tif", ground[:, :, 19:] + 100, 19),
    ]
    outputs = [str(tmp_path / f"matched{index}.tif") for index in range(2)]
    spatial_latent_change(images, outputs, min_overlap_area=minimum, image_threads=1)
    for source, output in zip(images, outputs):
        if connected:
            assert not np.array_equal(_read(source), _read(output))
        else:
            np.testing.assert_array_equal(_read(source), _read(output))


def test_coarse_spatial_change_applies_on_native_grid(tmp_path):
    rng = np.random.default_rng(26)
    ground = rng.integers(100, 800, (1, 200, 1000), dtype=np.int16)
    offset = np.linspace(0, 160, ground.shape[-1], dtype=np.int16)
    brighter = ground + offset
    brighter[:, :8, :20] = -9999
    sources = [
        _write(tmp_path / "west.tif", ground, 0, pixel_size=5),
        _write(tmp_path / "east.tif", brighter, 0, pixel_size=5),
    ]
    whole = [str(tmp_path / f"whole{index}.tif") for index in range(2)]
    spatial = [str(tmp_path / f"spatial{index}.tif") for index in range(2)]

    spatial_latent_change(sources, whole, analysis_resolution=10, image_threads=1)
    spatial_latent_change(sources, spatial, analysis_resolution=10,
                          spatial_block_size=1800, image_threads=1)

    for source, global_output, local_output in zip(sources, whole, spatial):
        with gdal.Open(source) as native, gdal.Open(local_output) as matched:
            assert matched.GetGeoTransform() == native.GetGeoTransform()
            assert matched.GetRasterBand(1).DataType == native.GetRasterBand(1).DataType
            values = matched.ReadAsArray()
            np.testing.assert_array_equal(values == -9999, native.ReadAsArray() == -9999)
        assert np.any(values != _read(global_output))
    assert not list(tmp_path.glob(".hm-mog-analysis-*"))
