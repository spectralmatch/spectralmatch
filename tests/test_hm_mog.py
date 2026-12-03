import numpy as np
import pytest
from osgeo import gdal, osr

from spectralmatch import hm_mog
from spectralmatch.match.hm_mog import _fit_lookup, _sample_windows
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
    source = rng.uniform(1, 255, size=(16000, 3))
    clean = 7 + 1.4 * source + 0.002 * source**2
    target = clean.copy()
    target[:4000, 0] += 90
    target[:4000, 1] += 18
    curves = _fit_lookup(source, target, 10)
    for b, (x, y) in enumerate(curves):
        assert np.all(np.diff(y) >= 0)
        error = np.abs(np.interp(source[:, b], x, y) - clean[:, b])
        assert np.median(error) < 2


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
