from hashlib import sha256

import numpy as np
import pytest
from osgeo import gdal, osr

from spectralmatch import hm_mog
from spectralmatch.match.hm_mog import _sample_windows
from spectralmatch.match.hm_mog_integer import _fit_integer_lookup
from shapely.geometry import box


def write_raster(path, data, x=0, nodata=-9999):
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32604)
    with gdal.GetDriverByName('GTiff').Create(str(path), data.shape[2], data.shape[1],
                                              data.shape[0], gdal.GDT_Float32) as ds:
        ds.SetProjection(srs.ExportToWkt())
        ds.SetGeoTransform((x, 1, 0, 32, 0, -1))
        for b, a in enumerate(data, 1):
            band = ds.GetRasterBand(b)
            if nodata is not None:
                band.SetNoDataValue(nodata)
            band.WriteArray(a)
    return str(path)


def test_outlying_changed_band_downweights_the_whole_pixel():
    rng = np.random.default_rng(8)
    source = rng.integers(1, 255, size=(16000, 3))
    clean = np.rint(7 + 1.4 * source + 0.002 * source**2)
    target = clean.copy()
    target[:4000, 0] += 90
    target[:4000, 1] += 18
    curves, weights = _fit_integer_lookup(source, target, 50, return_weights=True)
    assert np.median(weights[:4000]) < np.median(weights[4000:])
    for _, y in curves:
        assert np.all(np.diff(y) >= 0)


def test_nominal_billion_pixel_overlap_has_bounded_distributed_reads():
    w, h = 100000, 60000
    windows = list(_sample_windows(w, h, 16384, box(0, 0, w, h), (0, 1, 0, h, 0, -1)))
    assert 1 < len(windows) <= 64
    assert sum(a*b for _, _, a, b in windows) <= 16384
    assert np.ptp([x for x, _, _, _ in windows]) > w / 2
    assert np.ptp([y for _, y, _, _ in windows]) > h / 2


def test_process_pool_connected_chain_masks_and_reuse(tmp_path):
    ramp = np.arange(32)[:, None] + np.zeros((32, 32))
    images = []
    for i in range(3):
        a = np.stack([ramp, 5*ramp+3])*(1+i)+20*i
        a[:, 0, 0] = -9999
        images.append(write_raster(tmp_path/f'scene_{i}.tif', a, x=20*i))
    outputs = [str(tmp_path/f'matched_{i}.tif') for i in range(3)]
    kwargs = dict(image_threads=2, tile_threads=1, output_dtype='float32', window_size=32,
                  reference_index=3, validity_writing_postfix='_writing', compression=False)
    assert hm_mog(images, outputs, **kwargs) == outputs
    for i, file in enumerate(outputs):
        with gdal.Open(file) as ds:
            assert ds.GetGeoTransform()[0] == 20*i
            a = ds.ReadAsArray()
            assert np.all(a[:, 0, 0] == -9999)
            expected = np.stack([ramp, 5*ramp+3])*3+40
            assert np.max(abs(a[:, 1:, :] - expected[:, 1:, :])) < 5
    from pathlib import Path
    stamp = Path(outputs[1]).stat().st_mtime_ns
    Path(outputs[0]).unlink()
    hm_mog(images, outputs, resume_from_outputs='validate', **kwargs)
    assert Path(outputs[1]).stat().st_mtime_ns == stamp
    assert not list(tmp_path.glob('*_writing.tif'))
    with pytest.raises(ValueError, match='unique output'):
        hm_mog(images, images)


def test_custom_nodata_constant_band_and_explicit_mask(tmp_path):
    a = np.arange(1024, dtype=float).reshape(32, 32)
    source = write_raster(tmp_path/'subject.tif', np.stack([a, a*0+5]), nodata=None)
    target = write_raster(tmp_path/'reference.tif', np.stack([2*a+10, a*0+42]), nodata=None)
    with gdal.Open(source, gdal.GA_Update) as ds:
        ds.CreateMaskBand(gdal.GMF_PER_DATASET)
        mask = np.full((32,32), 255, np.uint8)
        mask[:, :2] = 0
        ds.GetRasterBand(1).GetMaskBand().WriteArray(mask)
        a[5, 5] = -9999
        ds.GetRasterBand(1).WriteArray(a)
    outputs = [str(tmp_path/f'out_{i}.tif') for i in (1, 2)]
    hm_mog([target, source], outputs, custom_nodata_value=-9999, save_as_cog=True,
           build_overviews=True, window_scales=(2,4), window_size=128)
    with gdal.Open(outputs[1]) as ds:
        a = ds.ReadAsArray()
        assert np.all(a[:, :, :2] == -9999)
        assert a[0, 5, 5] == -9999
        assert np.all(a[1, :, 2:] == 42)
        assert ds.GetRasterBand(1).GetOverviewCount() == 2


@pytest.mark.parametrize("seed, factor, expected_lookup, expected_output", [
    (421, 1, "b33aae92900a632cb307f73dd7af12ba4fdfaa32d67fa026f682ec2019732494",
     "b5cb6054718bfde6be99a0cad5316ec7107b39a20710660363eac63af6b8cfdd"),
    (518, 16, "054bd21643b5e002ddd632c00ffc65f473a5600f95571bbc6a7be4d2426cecb4",
     "02288853ddebdf1e21d2c4947082ceb05b850bb01d35854c57c7e827bcfb1e28"),
])
def test_integer_lookup_matches_upstream(tmp_path, seed, factor, expected_lookup, expected_output):
    # Checksums from the unmodified HM-MoG-RRN kernel at 8f6f58b and its image LUT application.
    rng = np.random.default_rng(seed)
    truth = rng.integers(18, 235, (32, 48, 3))
    source = truth + rng.integers(-1, 2, truth.shape)
    reference = (np.rint(4 + (truth / 250)**1.32 * 243).astype(int)
                 + rng.integers(-2, 3, truth.shape))[:, 16:].copy()
    changed = rng.random(reference.shape[:2]) < .08
    reference[changed] = np.clip(reference[changed] + 42, 3, 237)
    source[-1, -1] = reference[-1, -1] = 238
    source *= factor
    reference *= factor

    curves = _fit_integer_lookup(source[:, 16:].reshape(-1, 3), reference.reshape(-1, 3), 50)
    levels = np.arange(source.max() + 1)
    lookup = np.column_stack([np.interp(levels, x, y) for x, y in curves])
    np.testing.assert_array_equal(lookup, lookup.astype('<i2'))
    assert sha256(lookup.astype('<i2').tobytes()).hexdigest() == expected_lookup

    inputs = [write_raster(tmp_path/'reference.tif', reference.transpose(2, 0, 1), x=16),
              write_raster(tmp_path/'source.tif', source.transpose(2, 0, 1))]
    outputs = [str(tmp_path/'matched_reference.tif'), str(tmp_path/'matched_source.tif')]
    hm_mog(inputs, outputs, lookup_mode='integer', max_iterations=50, image_threads=1)
    with gdal.Open(outputs[1]) as dataset:
        adjusted = dataset.ReadAsArray().transpose(1, 2, 0)
    np.testing.assert_array_equal(adjusted, lookup[source, np.arange(3)])
    assert sha256(adjusted.astype('<i2').tobytes()).hexdigest() == expected_output


def test_integer_lookup_handles_large_signed_dn_gaps():
    levels = np.arange(24) * 10**12
    source = levels[:, None]
    target = (levels + levels // 3)[:, None]
    shift = 12 * 10**12
    expected, = _fit_integer_lookup(source, target, 10)
    actual, = _fit_integer_lookup(source - shift, target - shift, 10)
    np.testing.assert_array_equal(actual, np.array(expected) - shift)
    assert len(actual[0]) <= 2 * len(levels)
    assert (np.diff(actual[1]) >= 0).all()


def test_joint_lookup_matches_a_six_scene_chain_without_an_anchor(tmp_path):
    rng = np.random.default_rng(921)
    ground = rng.integers(40, 500, (2, 32, 224))
    # The first column is outside both the geographic and radiometric overlap.
    ground[:, :, 0] = -120
    shifts = np.arange(6) * 40
    inputs = [write_raster(tmp_path / f'scene{i}.tif', ground[:, :, i*32:i*32+64] + shift, x=i*32)
              for i, shift in enumerate(shifts)]
    outputs = [str(tmp_path / f'joint{i}.tif') for i in range(len(shifts))]
    options = dict(lookup_mode='integer', target_mode='joint', image_threads=1, output_dtype='int16')
    hm_mog(inputs, outputs, **options)
    matched = []
    for path in outputs:
        with gdal.Open(path) as dataset:
            matched.append(dataset.ReadAsArray())
    for left, right in zip(matched, matched[1:]):
        assert np.abs(left[:, :, 32:].astype(float) - right[:, :, :32]).mean() < 10
    # Both ends move towards a shared scale, including the patch outside all overlaps.
    assert 70 < np.median(matched[0] - ground[:, :, :64]) < 130
    assert -130 < np.median(matched[-1] - (ground[:, :, -64:] + shifts[-1])) < -70
    assert matched[0][0, 0, 0] < 20
    assert matched[0][0, 0, 0] > -100

    hm_mog(inputs[::-1], outputs[::-1], reference_index=6, **options)
    for path, expected in zip(outputs, matched):
        with gdal.Open(path) as dataset:
            np.testing.assert_array_equal(dataset.ReadAsArray(), expected)
