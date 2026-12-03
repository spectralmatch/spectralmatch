"""Triangle expression statistics, raw area costs, and geometry-safe centers."""
import importlib
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon,box,Point
from spectralmatch.seamline._markov_cost import CostExpression
from .test_markov_triangles import _inputs,_run,_assert_partition

m=importlib.import_module('spectralmatch.seamline.markov_triangles')

@pytest.mark.parametrize('geometry',[
    box(0,0,10,10),
    Polygon(box(0,0,10,10).exterior.coords,[box(3,3,7,7).exterior.coords]),
    Polygon([(0,0),(10,0),(10,2),(2,2),(2,10),(0,10)])])
def test_source_center_is_in_valid_coverage(geometry):
    frame=gpd.GeoDataFrame({'image':['a']},geometry=[geometry],crs=3857)
    context=CostExpression('{stat:center_distance}','triangle').context(frame,'image')
    assert geometry.covers(Point(context['centers']['a']))

@pytest.mark.parametrize('expression',[
    '{var:quality} - 0.01 * {stat:center_distance}',
    'sqrt(abs({stat:center_distance}-2)) + log(max({stat:center_distance},1))',
    'min({stat:center_distance},3,5) + round({stat:center_distance}/3,2)',
    '0 if {stat:center_distance} == 0 else 1 / {stat:center_distance}',
    '{stat:triangle_area} * {stat:seed_distance} if {stat:has_seed} else 0'])
def test_vectorized_expression_statistics(expression):
    ex=CostExpression(expression,'triangle')
    stats={'center_distance':np.array([0.,1.,3.,8.]),'triangle_area':np.array([1.,2.,3.,4.]),
           'seed_distance':np.array([0.,2.,5.,8.]),'has_seed':np.array([True,False,True,True])}
    actual=ex.evaluate(4,attributes={'quality':10.},stats=stats)
    expected=[ex.evaluate(1,attributes={'quality':10.},stats={k:v[i] for k,v in stats.items()})[0] for i in range(4)]
    np.testing.assert_allclose(actual,expected)

def test_area_weighting_is_explicit():
    values=CostExpression('{var:quality}','triangle').evaluate(2,attributes={'quality':3})
    weighted=CostExpression('{stat:triangle_area}*{var:quality}','triangle').evaluate(2,attributes={'quality':3},stats={'triangle_area':[2,4]})
    np.testing.assert_array_equal(values,[3,3])
    np.testing.assert_array_equal(weighted,[6,12])

def test_metadata_summaries_are_fixed_globally():
    frame=gpd.GeoDataFrame({'image':['a','b'],'quality':[2.,4.]},geometry=[box(0,0,10,10),box(5,0,15,10)],crs=3857)
    ex=CostExpression('{var:quality}-{mean:quality}','triangle')
    context=ex.context(frame,'image')
    assert ex.evaluate(1,attributes=context['attributes']['a'],summaries=context['summaries'])[0]==-1

def test_seed_distance_expression_runs_hierarchy(tmp_path):
    source=_inputs(tmp_path,offsets=(0,8,16,24))
    out=_run(source,str(tmp_path/'seed.gpkg'),triangle_cost='{stat:triangle_area} * {stat:seed_distance}',
             edge_cost='0',mesh_max_edge_length_by_seam_distance={0: 4},quadtree_max_images_per_leaf=2)
    _assert_partition(source,out)
