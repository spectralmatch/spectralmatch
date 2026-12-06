import json
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr
from scipy.ndimage import gaussian_filter

from spectralmatch import spatial_latent_change
from spectralmatch.match.native_window_sampling import sample_windows, validate_common_crs


def _write(path, values, east, pixel_size=1):
    bands, height, width = values.shape
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32604)
    with gdal.GetDriverByName("GTiff").Create(str(path), width, height, bands, gdal.GDT_Int16) as dataset:
        dataset.SetGeoTransform((east, pixel_size, 0, height * pixel_size, 0, -pixel_size))
        dataset.SetProjection(srs.ExportToWkt())
        dataset.SetMetadataItem("SCENE_NAME", path.stem)
        for index, band_values in enumerate(values, 1):
            band = dataset.GetRasterBand(index)
            band.SetNoDataValue(-9999)
            band.SetDescription(f"Test band {index}")
            band.SetScale(.01)
            band.SetOffset(index)
            band.WriteArray(band_values)
    return str(path)


def _read(path):
    with gdal.Open(path) as dataset:
        return dataset.ReadAsArray()


def _mean_difference(left, right):
    valid = (left != -9999) & (right != -9999)
    return np.abs(left[valid].astype(np.float64) - right[valid]).mean()


@pytest.mark.parametrize("sample_window_size", [None, "3px", "3crs"])
def test_spatial_latent_change_matches_gradient_on_native_grid(tmp_path, sample_window_size):
    rng = np.random.default_rng(419)
    features = gaussian_filter(rng.standard_normal((2, 54, 112)), sigma=(0, 5, 5))
    ground = np.rint(400 + 1400 * features).astype(np.int16)
    images = []
    for index in range(3):
        east = 24 * index
        gradient = np.linspace(0, 40, 64, dtype=np.int16)
        values = ground[:, :, east:east + 64] + index * (60 + gradient)
        values[:, :2, :6] = -9999
        values[0, 4, 5] = -9999
        images.append(_write(tmp_path / f"scene{index}.tif", values, east))

    params = dict(image_threads=1, compression=False, sample_spacing=2.,
                  spatial_grid_spacing=16., spatial_window_radius=24.)
    if sample_window_size is not None:
        params["sample_window_size"] = sample_window_size
    folder = tmp_path / "matched"
    folder.mkdir()
    actual = spatial_latent_change(images, str(folder), **params)
    assert [Path(path).name for path in actual] == [
        f"scene{index}_SpatialLatentChange.tif" for index in range(3)
    ]
    for source, output in zip(images, actual):
        with gdal.Open(source) as native, gdal.Open(output) as matched:
            assert matched.GetGeoTransform() == native.GetGeoTransform()
            assert matched.GetSpatialRef().IsSame(native.GetSpatialRef())
            assert matched.GetMetadataItem("SCENE_NAME") == native.GetMetadataItem("SCENE_NAME")
            np.testing.assert_array_equal(matched.ReadAsArray() == -9999, native.ReadAsArray() == -9999)
            assert np.any(matched.ReadAsArray() != native.ReadAsArray())
            for index in range(1, native.RasterCount + 1):
                actual_band, native_band = matched.GetRasterBand(index), native.GetRasterBand(index)
                assert actual_band.DataType == native_band.DataType
                assert actual_band.GetNoDataValue() == native_band.GetNoDataValue()
                assert actual_band.GetDescription() == native_band.GetDescription()
                assert actual_band.GetScale() == native_band.GetScale()
                assert actual_band.GetOffset() == native_band.GetOffset()

    unmatched = [_read(path) for path in images]
    corrected = [_read(path) for path in actual]
    for index in range(2):
        before = _mean_difference(unmatched[index][:, :, 24:], unmatched[index + 1][:, :, :40])
        after = _mean_difference(corrected[index][:, :, 24:], corrected[index + 1][:, :, :40])
        assert after < before * .75

    if sample_window_size is None:
        stamp = Path(actual[0]).stat().st_mtime_ns
        Path(actual[-1]).unlink()
        assert spatial_latent_change(images, str(folder), resume_from_outputs="validate", **params) == actual
        assert Path(actual[0]).stat().st_mtime_ns == stamp
        np.testing.assert_array_equal(_read(actual[-1]), corrected[-1])


@pytest.mark.parametrize(("minimum", "connected"), [(16, True), (20, False)])
def test_spatial_latent_change_min_overlap_area(tmp_path, minimum, connected):
    # The rasters share a column of 16 square-metre pixels.
    ground = np.arange(16 * 39, dtype=np.int16).reshape(1, 16, 39) + 50
    images = [
        _write(tmp_path / "west.tif", ground[:, :, :20], 0),
        _write(tmp_path / "east.tif", ground[:, :, 19:] + 100, 19),
    ]
    outputs = [str(tmp_path / f"matched{index}.tif") for index in range(2)]
    spatial_latent_change(images, outputs, sample_window_size="1px", min_overlap_area=minimum, image_threads=1)
    for source, output in zip(images, outputs):
        changed = not np.array_equal(_read(source), _read(output))
        assert changed == connected


def test_spatial_latent_change_preserves_explicit_mask(tmp_path):
    pixels = np.broadcast_to(np.arange(64, dtype=np.int16).reshape(1, 8, 8) + 40, (2, 8, 8))
    sources = [_write(tmp_path / f"source{index}.tif", pixels, 12 * index) for index in range(2)]
    with gdal.Open(sources[0], gdal.GA_Update) as source:
        source.CreateMaskBand(gdal.GMF_PER_DATASET)
        mask = np.full((8, 8), 255, dtype=np.uint8)
        mask[2, 4] = 0
        source.GetRasterBand(1).GetMaskBand().WriteArray(mask)

    outputs = [str(tmp_path / f"masked{index}.tif") for index in range(2)]
    spatial_latent_change(sources, outputs, image_threads=1)
    with gdal.Open(outputs[0]) as output:
        np.testing.assert_array_equal(output.ReadAsArray(), np.where(mask, pixels, -9999))
        for index in range(1, output.RasterCount + 1):
            np.testing.assert_array_equal(output.GetRasterBand(index).GetMaskBand().ReadAsArray(), mask)


def test_native_sample_window_units_follow_each_source_grid(tmp_path):
    def values(side):
        rows, cols = np.indices((side, side), dtype=np.int16)
        first = 10 * rows**2 + cols**2
        return np.stack([first, first + 100])

    fine_values, coarse_values = values(12), values(6)
    fine_path = _write(tmp_path / "one_metre.tif", fine_values, 0, pixel_size=1)
    coarse_path = _write(tmp_path / "two_metres.tif", coarse_values, 0, pixel_size=2)
    point = [[5.4, 6.6]]
    widths = ["3px", "3crs", "1px", "0.003crs"]
    with gdal.Open(fine_path) as fine, gdal.Open(coarse_path) as coarse:
        validate_common_crs(fine, coarse)
        fine_samples = sample_windows(fine, point, widths)[:, 0]
        coarse_samples = sample_windows(coarse, point, widths)[:, 0]

    np.testing.assert_allclose(fine_samples[0], fine_values[:, 4:7, 4:7].mean(axis=(1, 2)))
    np.testing.assert_allclose(fine_samples[1], fine_samples[0])
    np.testing.assert_allclose(coarse_samples[0], coarse_values[:, 1:4, 1:4].mean(axis=(1, 2)))
    np.testing.assert_array_equal(coarse_samples[1], coarse_values[:, 2, 2])
    for observed, native in ((fine_samples, fine_values[:, 5, 5]),
                              (coarse_samples, coarse_values[:, 2, 2])):
        np.testing.assert_array_equal(observed[2], native)
        np.testing.assert_array_equal(observed[3], native)


@pytest.mark.parametrize("value", [0, "10", "0px", "1.5px", "-3crs", "1e1000crs", "3m"])
def test_spatial_latent_change_rejects_invalid_window_units(value):
    with pytest.raises(ValueError, match="sample_window_size|[Pp]ixel sample window"):
        spatial_latent_change([], [], sample_window_size=value)


def _profile_pair(tmp_path):
    rng = np.random.default_rng(419)
    features = gaussian_filter(rng.standard_normal((2, 48, 72)), sigma=(0, 4, 4))
    ground = np.rint(420 + 1200 * features).astype(np.int16)
    offset = np.linspace(40, 90, ground.shape[-1], dtype=np.int16)
    adjusted = ground + offset
    adjusted[:, :3, :5] = -9999
    return [_write(tmp_path / "base.tif", ground, 0), _write(tmp_path / "offset.tif", adjusted, 0)]


def test_zero_percentage_strengths_preserve_native_pixels(tmp_path):
    sources = _profile_pair(tmp_path)
    unchanged = [str(tmp_path / f"unchanged{index}.tif") for index in range(2)]
    matched = [str(tmp_path / f"matched{index}.tif") for index in range(2)]
    settings = dict(image_threads=1, sample_window_size="3px", sample_spacing=3.,
                    spatial_grid_spacing=16., spatial_window_radius=24.)
    spatial_latent_change(sources, unchanged, scene_strength="0%", local_strength=0., **settings)
    spatial_latent_change(sources, matched, scene_strength="50%", local_strength="25%", **settings)
    for source, zero, nonzero in zip(sources, unchanged, matched):
        original = _read(source)
        np.testing.assert_array_equal(_read(zero), original)
        assert np.any(_read(nonzero) != original)
    assert _mean_difference(*map(_read, matched)) < _mean_difference(*map(_read, sources))


def test_auto_profile_writes_report_and_native_outputs(tmp_path):
    sources = _profile_pair(tmp_path)
    outputs = [str(tmp_path / f"matched{index}.tif") for index in range(2)]
    report = tmp_path / "tuning" / "selected.json"
    actual = spatial_latent_change(
        sources, outputs, sample_window_size="auto", spatial_grid_spacing="auto",
        spatial_window_radius=24., sample_spacing=2., scene_strength="auto", local_strength="25%",
        auto_options=dict(report_path=str(report), sample_window_sizes=["1px", "3crs"],
                          grid_spacings=[12., 18.], max_candidates=3, seed=124,
                          validation_fraction=.25, validation_block_size=12., validation_guard=1.,
                          max_validation_samples=100), image_threads=1,
    )
    assert actual == outputs
    result = json.loads(report.read_text())
    tuning = result["tuning"]
    assert tuning["split"]["validation_blocks"] > 1
    assert tuning["split"]["validation_sites"] == 100
    assert tuning["split"]["training_sites"] > 200
    assert len(tuning["trials"]) == 3
    assert tuning["selected_mae_dn"] == min(trial["validation_mae_dn"] for trial in tuning["trials"])
    assert result["parameters"]["sample_window_size"] in ("1px", "3crs")
    assert result["parameters"]["grid_spacing"] in (12., 18.)
    assert result["strengths"]["local_strength"] == .25
    assert 0 <= result["strengths"]["scene_strength"] <= 1
    assert _mean_difference(*map(_read, outputs)) < _mean_difference(*map(_read, sources))


@pytest.mark.parametrize(("settings", "message"), [
    ({"auto_options": {}}, "requires at least one profile setting set to auto"),
    ({"scene_strength": "auto", "auto_options": {"unexpected": 1}}, "Unknown auto_options"),
    ({"scene_strength": "101%"}, "scene_strength must be"),
    ({"scene_strength": "auto", "auto_options": {"report_path": 123}}, "report_path must be a path"),
])
def test_spatial_latent_change_validates_tuning_options(settings, message):
    with pytest.raises(ValueError, match=message):
        spatial_latent_change([], [], **settings)


def test_tuning_report_rejects_raster_path(tmp_path):
    sources = _profile_pair(tmp_path)
    outputs = [str(tmp_path / f"matched{index}.tif") for index in range(2)]
    with pytest.raises(ValueError, match="report must use a separate path"):
        spatial_latent_change(sources, outputs, scene_strength="auto", auto_options={"report_path": outputs[0]})
    assert not any(Path(path).exists() for path in outputs)
