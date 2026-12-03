from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr
from spectralmatch import spatial_latent_change


def _write(path, values, x):
    bands, h, w = values.shape
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32604)
    with gdal.GetDriverByName('GTiff').Create(str(path), w, h, bands, gdal.GDT_Float32) as ds:
        ds.SetGeoTransform((x, 1, 0, h, 0, -1))
        ds.SetProjection(srs.ExportToWkt())
        for i, data in enumerate(values, 1):
            band = ds.GetRasterBand(i)
            band.SetNoDataValue(-9999)
            band.WriteArray(data)
    return str(path)


def _read(path):
    with gdal.Open(path) as ds:
        return ds.ReadAsArray()


def test_chain_nonlinear_spatial_nonoverlap_and_parallel_reuse(tmp_path):
    rng = np.random.default_rng(419)
    ground = rng.uniform(1, 150, (64, 160))
    images = []
    for i in range(4):
        tile = ground[:, 32*i:32*i+64]
        # Different nonlinear brightness responses in the north and south of each scene.
        drift = np.linspace(.05, .65, 64)[:, None]*i
        v = np.stack([tile*(1+drift)+10*i+.0005*i*tile**2, tile*2+15*i, tile*0+30+i])
        v[:, 0, 0] = -9999
        images.append(_write(tmp_path/f'scene{i}.tif',v,32*i))
    outs = [str(tmp_path/f'out{i}.tif') for i in range(4)]
    params = dict(number_of_blocks='[4,5]grd', window_size=32, compression=False, validity_writing_postfix='_writing')
    spatial_latent_change(images, outs, image_threads=2, tile_threads=2, **params)
    expected = [_read(p) for p in outs]
    np.testing.assert_array_equal(expected[0], _read(images[0]))
    for i in range(1,4):
        a = _read(images[i])
        v = expected[i]
        np.testing.assert_array_equal(a==-9999, v==-9999)
        target = ground[:,32*i:32*i+64]
        # Includes the east half of the final scene beyond all calibration overlaps.
        assert np.abs(v[0,1:]-target[1:]).mean() < .22*np.abs(a[0,1:]-target[1:]).mean()
        np.testing.assert_allclose(v[2,1:],30,atol=.01)
    stamp=Path(outs[0]).stat().st_mtime_ns
    Path(outs[-1]).unlink()
    spatial_latent_change(images, outs, resume_from_outputs='validate', **params)
    assert Path(outs[0]).stat().st_mtime_ns == stamp
    np.testing.assert_array_equal(_read(outs[-1]),expected[-1])
    assert not list(tmp_path.glob('.spatial_latent_change-*'))


def test_sparse_fallback_mask_cog_and_isolated_anchor(tmp_path):
    ramp = np.linspace(8, 225, 400, dtype='float32').reshape(20,20)
    original = _write(tmp_path/'a.tif', ramp[None], 0)
    subject = _write(tmp_path/'b.tif', (ramp*1.5+7)[None], 0)
    isolated = _write(tmp_path/'c.tif', ramp[None], 200)
    with gdal.Open(subject, gdal.GA_Update) as ds:
        ds.CreateMaskBand(gdal.GMF_PER_DATASET)
        mask = np.full((20,20),255,np.uint8)
        mask[:,0]=0
        ds.GetRasterBand(1).GetMaskBand().WriteArray(mask)
    outputs=[str(tmp_path/f'out{i}.tif') for i in range(3)]
    spatial_latent_change([original,subject,isolated], outputs, number_of_blocks='4crs', uniform_share=.75,
                          window_size=128, save_as_cog=True, build_overviews=True, window_scales=(2,4))
    with gdal.Open(outputs[1]) as ds:
        assert ds.GetMetadata('IMAGE_STRUCTURE')['LAYOUT']=='COG'
        assert ds.GetRasterBand(1).GetOverviewCount()==2
        result=ds.ReadAsArray()
        assert np.all(result[:,0]==-9999)
        np.testing.assert_allclose(result[:,1:],ramp[:,1:],atol=1.5)
    np.testing.assert_array_equal(_read(isolated),_read(outputs[-1]))
    with pytest.raises(ValueError,match='unique output'):
        spatial_latent_change([original], [original])


@pytest.mark.parametrize("minimum, connected", [(0, True), (16, True), (20, False)])
def test_min_overlap_area_controls_pairwise_matching(tmp_path, minimum, connected):
    # The rasters share one column of 16 one-square-metre pixels.
    ground = np.arange(16 * 39, dtype=np.float32).reshape(1, 16, 39)
    anchor = _write(tmp_path / 'anchor.tif', ground[:, :, :20], 0)
    values = ground[:, :, 19:] + 100
    subject = _write(tmp_path / 'subject.tif', values, 19)
    outputs = [str(tmp_path / f'out{i}.tif') for i in range(2)]

    spatial_latent_change([anchor, subject], outputs, min_overlap_area=minimum,
                          number_of_blocks='[1,1]grd')

    np.testing.assert_array_equal(_read(outputs[0]), _read(anchor))
    if connected:
        assert not np.array_equal(_read(outputs[1]), _read(subject))
    else:
        np.testing.assert_array_equal(_read(outputs[1]), _read(subject))


@pytest.mark.parametrize("far_row, far_col", [(2, 3), (2000, 3000)])
def test_grid_corners_at_edges_and_between_sparse_samples(far_row, far_col):
    from spectralmatch.match.spatial_latent_change import _Grid, _SpatialModel

    grid = _Grid(0, 0, 1, 1, far_row + 1, far_col + 1)
    rows = np.array([0, far_row - 1, far_row, far_row])
    cols = np.array([0, far_col - 1, far_col, far_col - 1])
    nodes, corners = _SpatialModel._grid_nodes(rows, cols, grid)
    for indices, (dr, dc) in zip(corners, [(0, 0), (0, 1), (1, 0), (1, 1)]):
        expected = np.minimum(rows + dr, far_row)*grid.cols + np.minimum(cols + dc, far_col)
        np.testing.assert_array_equal(nodes[indices], expected)


def test_integer_nodata_and_empty_output_windows(tmp_path):
    from spectralmatch.match.spatial_latent_change import _Grid, _write_spatial

    model = tmp_path / "model.npz"
    knots = np.array([0., 200.])
    np.savez(model, centers=[[0., 0.]], counts=[512], bands=1,
             q0=knots, curves0=[knots + 3])
    # The 31-pixel processing windows straddle physical 32-pixel TIFF blocks.
    # This exercises blank windows next to valid pixels in both directions.
    src = tmp_path / "integer.tif"
    data = np.full((100, 100), -9999, dtype=np.int16)
    data[28:35, 28:35] = 80
    data[-1, -1] = 100
    with gdal.GetDriverByName("GTiff").Create(str(src), 100, 100, 1, gdal.GDT_Int16) as ds:
        ds.SetGeoTransform((0, 1, 0, 100, 0, -1))
        band = ds.GetRasterBand(1)
        band.SetNoDataValue(-9999)
        band.WriteArray(data)
    for nodata in (-9999, -8888):
        dst = tmp_path / f"out{nodata}.tif"
        _write_spatial(str(src), str(dst), str(model), _Grid(0, 100, 100, 100, 1, 1),
                       "Int16", nodata, 31, False, None, False, 1, False)
        expected = np.where(data == -9999, nodata, data + 3)
        with gdal.Open(str(dst)) as ds:
            np.testing.assert_array_equal(ds.ReadAsArray(), expected)
            np.testing.assert_array_equal(ds.GetRasterBand(1).GetMaskBand().ReadAsArray() != 0,
                                          data != -9999)
