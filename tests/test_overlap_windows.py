"""Empty geographic intersections and empty rounded pixel windows are different."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from osgeo import gdal, osr

from spectralmatch.overlap_windows import _reference_overlap_window
from spectralmatch.pif import pif
from spectralmatch.utils import _get_gdal_bounds

joint = importlib.import_module('spectralmatch.joint_coregistration.joint_coregistration')
match = importlib.import_module('spectralmatch.match.global_regression')


def raster(path, x=0, top=30, xres=1, yres=1):
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    dataset = gdal.GetDriverByName('GTiff').Create(str(path), 30, 30, 1, gdal.GDT_Float32)
    dataset.SetGeoTransform((x, xres, 0, top, 0, -yres))
    dataset.SetProjection(srs.ExportToWkt())
    dataset.GetRasterBand(1).SetNoDataValue(0)
    dataset.GetRasterBand(1).WriteArray(np.arange(1, 901, dtype='float32').reshape(30, 30))
    dataset = None
    return str(path)


EMPTY_OFFSETS = [(31, 30), (30, 30), (30-1e-6, 30), (0, 60-1e-6), (30-1e-6, 60-1e-6)]
EMPTY_IDS = ['disjoint', 'edge_touch', 'tiny_width', 'tiny_height', 'tiny_corner']


def unexpected(*args, **kwargs):
    raise AssertionError('An empty overlap must not be cropped, warped, or matched')


@pytest.mark.parametrize('x,top', EMPTY_OFFSETS, ids=EMPTY_IDS)
def test_pif_empty_overlap_never_reaches_translate_or_warp(tmp_path, monkeypatch, x, top):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', x, top)
    monkeypatch.setattr(gdal, 'Translate', unexpected)
    monkeypatch.setattr(gdal, 'Warp', unexpected)
    assert pif._build_overlap_vrts(*paths, str(tmp_path)) is None


@pytest.mark.parametrize('x,top,expected', [(29, 59, (1, 1)), (15, 30, (15, 30))],
                         ids=['one_pixel', 'normal'])
def test_pif_usable_overlap_retains_pixels_and_grid(tmp_path, x, top, expected):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', x, top)
    reference, sensed, width, height, transform, projection = pif._build_overlap_vrts(*paths, str(tmp_path))
    assert (width, height) == expected
    with gdal.Open(reference) as ref, gdal.Open(sensed) as other:
        assert (ref.RasterXSize, ref.RasterYSize) == expected
        assert (other.RasterXSize, other.RasterYSize) == expected
        assert ref.GetGeoTransform() == other.GetGeoTransform() == transform
        assert ref.GetProjection() == other.GetProjection() == projection
        assert np.all(ref.GetRasterBand(1).ReadAsArray() > 0)
        assert np.all(other.GetRasterBand(1).ReadAsArray() > 0)
        assert np.all(other.GetRasterBand(2).ReadAsArray() > 0)  # Warp alpha.


@pytest.mark.parametrize('origin,xres,yres', [(0, 1, 1), (244583.69, .3, .7)])
@pytest.mark.parametrize('left,top,width,height', [
    (0, 0, 1, 1), (15, 0, 15, 30), (29.999999, 0, .000001, 30),
    (0, 0, 30, .000001), (29.999999, 0, .000001, .000001),
    (4.25, 3.25, .0001, .0001), (4.25, 3.25, .4, .4),
    (4.998, 3.998, .002, .002), (4.9995, 3.9995, .0005, .0005),
])
def test_reference_window_matches_installed_gdal_rounding(
        tmp_path, origin, xres, yres, left, top, width, height):
    path = raster(tmp_path/'A.tif', origin, 2188291, xres, yres)
    xmin, xmax = origin+left*xres, origin+(left+width)*xres
    ymax, ymin = 2188291-top*yres, 2188291-(top+height)*yres
    with gdal.Open(path) as dataset:
        window = _reference_overlap_window(dataset, (xmin, ymin, xmax, ymax))
        if window is None:
            with pytest.raises(RuntimeError, match='negative width and/or height'):
                gdal.Translate('', dataset, format='MEM', projWin=(xmin, ymax, xmax, ymin))
        else:
            crop = gdal.Translate('', dataset, format='MEM', projWin=(xmin, ymax, xmax, ymin))
            assert (crop.RasterXSize, crop.RasterYSize) == window[2:]
            assert crop.GetGeoTransform()[0] == pytest.approx(origin+window[0]*xres)
            assert crop.GetGeoTransform()[3] == pytest.approx(2188291-window[1]*yres)


@pytest.mark.parametrize('version,expected', [('3100300', None), ('3110000', (4, 3, 1, 1))])
def test_reference_window_accounts_for_gdal_version(tmp_path, monkeypatch, version, expected):
    path = raster(tmp_path/'A.tif')
    monkeypatch.setattr(gdal, 'VersionInfo', lambda *args: version)
    with gdal.Open(path) as dataset:
        assert _reference_overlap_window(dataset, (4.25, 26.7499, 4.2501, 26.75)) == expected


@pytest.mark.parametrize('transform', [None, (0, 1, .1, 30, 0, -1), (0, 0, 0, 30, 0, -1)])
def test_invalid_georeferencing_is_not_silently_skipped(transform):
    dataset = SimpleNamespace(GetGeoTransform=lambda **kwargs: transform)
    with pytest.raises(ValueError, match='geotransform'):
        _reference_overlap_window(dataset, (1, 1, 2, 2))


@pytest.mark.parametrize('operation', ['Translate', 'Warp'])
def test_unrelated_pif_gdal_errors_propagate(tmp_path, monkeypatch, operation):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', 15)
    error = RuntimeError('Cannot read source raster block')
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(gdal, operation, fail)
    with pytest.raises(RuntimeError) as raised:
        pif._build_overlap_vrts(*paths, str(tmp_path))
    assert raised.value is error


def test_real_gdal_io_error_propagates(tmp_path):
    path = raster(tmp_path/'A.tif')
    with pytest.raises(RuntimeError, match='No such file'):
        pif._build_overlap_vrts(path, str(tmp_path/'missing.tif'), str(tmp_path))


@pytest.mark.parametrize('size', [(0, 1), (1, 0)])
def test_unexpected_zero_translate_result_never_reaches_warp(tmp_path, monkeypatch, size):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', 15)
    crop = SimpleNamespace(RasterXSize=size[0], RasterYSize=size[1],
                           GetGeoTransform=lambda: (15, 1, 0, 30, 0, -1))
    monkeypatch.setattr(gdal, 'Translate', lambda *args, **kwargs: crop)
    monkeypatch.setattr(gdal, 'Warp', unexpected)
    assert pif._build_overlap_vrts(*paths, str(tmp_path)) is None


@pytest.mark.parametrize('skip', [False, True])
def test_empty_pair_is_skipped_before_matching_independent_of_option(tmp_path, monkeypatch, capsys, skip):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', 30-1e-6, 60-1e-6)
    monkeypatch.setattr(gdal, 'Translate', unexpected)
    monkeypatch.setattr(gdal, 'Warp', unexpected)
    monkeypatch.setattr(joint, '_extract_pair_ties', unexpected)
    result = pif._calculate_pair_pif_stats(
        reference_path=paths[0], sensed_path=paths[1], reference_name='A', sensed_name='B',
        num_bands=1, nodata_value=0, calculation_dtype='float32', red_band_index=None,
        nir_band_index=None, vegetation_threshold=.2, inz_threshold=10, region_radius=5,
        max_samples=1000, min_samples=10, feature_method='orb', source_ties=None,
        cache=None, io_threads=None, tile_threads=None, save_inz_path=None, debug_logs=False,
        skip_overlap_when_not_enough_matches=skip,
    )
    assert result == ({}, {})
    assert 'no shared extent or usable reference pixels' in capsys.readouterr().out


def overlap_stats(paths):
    return match._overlap_stats_from_masked_images(
        False, 1, 1, *paths, 'A', 'B', *map(_get_gdal_bounds, paths), False,
    )


@pytest.mark.parametrize('x,top', EMPTY_OFFSETS, ids=EMPTY_IDS)
def test_statistics_empty_overlap_never_reaches_gdal(tmp_path, monkeypatch, x, top):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', x, top)
    monkeypatch.setattr(gdal, 'Translate', unexpected)
    monkeypatch.setattr(gdal, 'Warp', unexpected)
    assert overlap_stats(paths) == {'A': {'B': {}}, 'B': {'A': {}}}


@pytest.mark.parametrize('x,top,size', [(29, 59, 1), (15, 30, 450)])
def test_statistics_usable_overlap_is_retained(tmp_path, x, top, size):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', x, top)
    result = overlap_stats(paths)
    assert result['A']['B'][0]['size'] == result['B']['A'][0]['size'] == size
    assert result['A']['B'][0]['mean'] > 0


@pytest.mark.parametrize('operation', ['Translate', 'Warp'])
def test_statistics_gdal_errors_propagate(tmp_path, monkeypatch, operation):
    paths = raster(tmp_path/'A.tif'), raster(tmp_path/'B.tif', 15)
    def fail(*args, **kwargs):
        raise RuntimeError('Unrelated projection failure')
    monkeypatch.setattr(gdal, operation, fail)
    with pytest.raises(RuntimeError, match='Unrelated projection failure'):
        overlap_stats(paths)

