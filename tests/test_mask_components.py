"""Saved footprint components define explicit, reusable raster jobs."""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal, osr
from shapely.geometry import MultiPolygon, Polygon, box, mapping

from spectralmatch import create_footprints, mask_rasters
from spectralmatch.seamline.footprints import _split_coverage_scenes


def raster(path):
    ds = gdal.GetDriverByName('GTiff').Create(str(path), 20, 20, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((250000, 1, 0, 2215820, 0, -1))
    srs = osr.SpatialReference(); srs.ImportFromEPSG(32605)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).SetNoDataValue(0)
    ds.GetRasterBand(1).Fill(7)
    ds = None
    return str(path)


def geometry():
    ring = Polygon(box(250002, 2215802, 250008, 2215808).exterior.coords,
                   [box(250004, 2215804, 250006, 2215806).exterior.coords])
    return MultiPolygon([box(250012, 2215812, 250018, 2215818), ring])


def coverage(tmp_path, *, source=None, **kwargs):
    source = source or str(tmp_path / 'scene.tif')
    output = str(tmp_path / 'coverage.gpkg')
    create_footprints([source], output, footprint_source='metadata', metadata_crs='EPSG:32605',
                      metadata_records=[{'scene_id': 'parent', 'quality': 12,
                                         'geometry': mapping(geometry())}],
                      seperate_multipolygons=True, **kwargs)
    return output, gpd.read_file(output)


@pytest.mark.parametrize('epsg', [32605, 4326])
def test_split_footprints_need_no_rasters_and_preserve_metadata(tmp_path, epsg):
    output, frame = coverage(tmp_path, epsg=epsg)
    assert not (tmp_path / 'scene.tif').exists()
    assert frame.scene_id.tolist() == ['scene_coverage_1', 'scene_coverage_2']
    assert frame.image.tolist() == frame.scene_id.tolist()
    assert frame.parent_scene_id.tolist() == ['parent'] * 2
    assert frame.source_input.tolist() == [str(tmp_path / 'scene.tif')] * 2
    assert frame.component_index.tolist() == [1, 2]
    assert frame.quality.tolist() == [12, 12]
    assert len(frame.geometry.iloc[0].interiors) == 1
    assert set(frame.geometry.geom_type) == {'Polygon'}
    assert not list(tmp_path.glob('*_writing*'))


def test_final_components_dissolve_touching_pieces_before_numbering(tmp_path):
    shape = geometry()
    frame = gpd.GeoDataFrame({'image': ['scene'] * 3, 'image_path': ['missing.tif'] * 3},
                            geometry=[shape, box(250018, 2215812, 250020, 2215818), shape], crs=32605)
    result = _split_coverage_scenes(frame, 'image', {'scene': 'saved.gpkg'})
    assert len(result) == 2
    assert result.geometry.iloc[1].area == 48
    assert result.geometry.union_all().equals(frame.geometry.union_all())


@pytest.mark.parametrize('epsg', [32605, 4326])
def test_mask_exact_saved_components_preserves_holes_pixels_and_reuses(tmp_path, epsg):
    source = raster(tmp_path / 'scene.tif')
    vector, frame = coverage(tmp_path, source=source, epsg=epsg)
    paths = [str(tmp_path / f'{name}.tif') for name in frame.scene_id]
    kwargs = dict(vector_mask=('include', vector, 'scene_id'), image_ids=frame.scene_id.tolist(),
                  resume_from_outputs='validate', validity_writing_postfix='_writing')
    assert mask_rasters([source] * 2, paths, **kwargs) == paths
    for filename, expected in zip(paths, [32, 36]):
        with gdal.Open(filename) as ds:
            assert ds.ReadAsArray().shape == (6, 6)
            assert np.count_nonzero(ds.ReadAsArray()) == expected
    mtime = Path(paths[0]).stat().st_mtime_ns
    Path(paths[1]).unlink()
    mask_rasters([source] * 2, paths, **kwargs)
    assert Path(paths[0]).stat().st_mtime_ns == mtime
    assert not list(tmp_path.glob('*_writing*'))


@pytest.mark.parametrize('ids', [['scene_coverage_10'], ['missing'], ['scene_coverage_1', 'scene_coverage_1']])
def test_explicit_ids_never_fall_back_to_full_raster(tmp_path, ids):
    source = raster(tmp_path / 'scene.tif')
    vector, _ = coverage(tmp_path, source=source)
    with pytest.raises(ValueError):
        mask_rasters([source] * len(ids), [str(tmp_path / f'out{i}.tif') for i in range(len(ids))],
                     vector_mask=('include', vector, 'scene_id'), image_ids=ids)
    assert not list(tmp_path.glob('out*.tif'))


@pytest.mark.parametrize('value', [1, 'true', None])
def test_split_requires_boolean(tmp_path, value):
    with pytest.raises(ValueError, match='seperate_multipolygons must be a boolean'):
        create_footprints(['missing.tif'], str(tmp_path / 'out.gpkg'), seperate_multipolygons=value)


def test_mask_cannot_overwrite_its_input(tmp_path):
    source = raster(tmp_path / 'scene.tif')
    with pytest.raises(ValueError, match='must differ from inputs'):
        mask_rasters([source], [source])


def test_mask_no_longer_accepts_split_option(tmp_path):
    with pytest.raises(TypeError, match='seperate_multipolygons'):
        mask_rasters(['missing.tif'], [str(tmp_path / 'out.tif')], seperate_multipolygons=True)


def test_each_component_retains_its_own_ranking_metadata():
    frame = gpd.GeoDataFrame({'image': ['scene', 'scene'], 'image_path': ['missing.tif'] * 2,
                             'weighted_score': [20., 5.]},
                            geometry=[box(20, 20, 25, 25), box(0, 0, 5, 5)], crs=32605)
    result = _split_coverage_scenes(frame, 'image', {'scene': 'saved.gpkg'})
    assert result.scene_id.tolist() == ['scene_coverage_1', 'scene_coverage_2']
    assert result.weighted_score.tolist() == [5., 20.]
