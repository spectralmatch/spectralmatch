"""Uniform Delaunay geometry, single-node optimization and measured seam costs."""
import importlib
import numpy as np
import geopandas as gpd
import pytest
import shapely
from shapely.geometry import box, LineString
from spectralmatch import markov_triangles
from spectralmatch.seamline._delaunay_mesh import DelaunayMesh, validate_curve
from spectralmatch.seamline._markov_exploration import explore
from spectralmatch.seamline._markov_cost import CostExpression, DEFAULT_EDGE_COST
from .test_markov_triangles import _inputs, _assert_partition

m = importlib.import_module('spectralmatch.seamline.markov_triangles')


@pytest.mark.parametrize('curve',[None,{},[],{1:5},{0:0},{0:-1},{0:float('nan')},
                                 {False:5},{0:True},{0:5,10:2},{0:5,'0':6},{0:5,float('inf'):10}])
def test_invalid_curves(curve):
    with pytest.raises(ValueError,match='mesh_max_edge_length_by_seam_distance'):
        validate_curve(curve)


def test_delaunay_has_many_edge_angles_and_is_reproducible():
    coverages=[box(0,0,50,50),box(0,0,50,50)]
    first=m._mesh(coverages,5)[0]
    second=m._mesh(coverages,5)[0]
    assert [f.wkb for f in first]==[f.wkb for f in second]
    _,edges=m._adjacency(first)
    delta=np.array([np.asarray(line.coords)[-1]-np.asarray(line.coords)[0] for line in edges])
    remainder=np.mod(np.degrees(np.arctan2(delta[:,1],delta[:,0])),45)
    assert ((remainder>1)&(remainder<44)).mean()>.75


@pytest.mark.parametrize('expression,power', [
    (DEFAULT_EDGE_COST, 1), ('{stat:edge_length}', 1), ('7', 0),
    ('{stat:edge_length} ** 2', 2),
    ('laplacian_difference() / {stat:edge_length}', -1),
    ('1 + {stat:edge_length}', None), ('sqrt({stat:edge_length})', None),
])
def test_cost_estimates_respect_explicit_length_scaling(expression, power):
    assert CostExpression(expression, 'edge').length_power == power


def test_one_mesh_can_improve_a_zigzag_with_a_small_sampling_budget():
    n = 12
    visible = np.ones((n*n, 2), dtype=bool)
    visible[np.arange(n)*n, 1] = False
    visible[np.arange(n)*n+n-1, 0] = False
    initial = np.array([int(x >= (3 if y % 4 < 2 else 9))
                        for y in range(n) for x in range(n)])
    edges, segments = [], []
    for y in range(n):
        for x in range(n):
            if x+1 < n:
                edges.append([y*n+x, y*n+x+1])
                segments.append(LineString([(x+1, y), (x+1, y+1)]))
            if y+1 < n:
                edges.append([y*n+x, (y+1)*n+x])
                segments.append(LineString([(x, y+1), (x+1, y+1)]))
    edges = np.asarray(edges)
    calls = []
    def evaluate(indexes):
        calls.extend(indexes.tolist())
        return np.ones((len(indexes), 1))
    labels, measured = explore(visible, edges, segments, initial, np.zeros_like(visible, dtype=float),
                               .1, evaluate, length_power=1)
    initial_cut = initial[edges[:, 0]] != initial[edges[:, 1]]
    final_cut = labels[edges[:, 0]] != labels[edges[:, 1]]
    assert final_cut.sum() == n  # A straight, fully measured minimum-length seam.
    assert final_cut.sum() < initial_cut.sum()/2
    assert measured[final_cut].all()
    assert len(calls) == len(set(calls))
    assert len(calls) <= initial_cut.sum() + np.ceil(.1*(len(edges)-initial_cut.sum()))


def test_failure_while_validating_a_provisional_route_propagates():
    visible = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
    edges = np.array([[0, 1], [1, 2]])
    segments = [LineString([(0, 0), (0, 1)]), LineString([(1, 0), (1, 2)])]
    def failure(indexes):
        if 0 in indexes:
            raise RuntimeError('real raster read failure')
        return np.full((len(indexes),1),10.)
    with pytest.raises(RuntimeError, match='real raster read failure'):
        explore(visible, edges, segments, np.array([0, 0, 1]), np.zeros((3, 2)), 1,
                failure, length_power=1)


@pytest.mark.parametrize('workers',[None,2])
def test_public_run_preserves_coverage(tmp_path,workers):
    source=_inputs(tmp_path,offsets=(0,8,16))
    frame=gpd.read_file(source)
    output=markov_triangles(frame.image_path.tolist(),str(tmp_path/'out.gpkg'),input_footprints=source,
                            mesh_max_edge_length_by_seam_distance={0:2,3:2,10:5,40:12},
                            edge_cost='{stat:edge_length}',image_threads=workers,quadtree_max_images_per_leaf=2)
    _assert_partition(source,output)


def test_each_node_optimizes_one_mesh(tmp_path,monkeypatch):
    source=_inputs(tmp_path,offsets=(0,8))
    records=[]
    module=importlib.import_module('spectralmatch.seamline._markov_exploration')
    native=module.explore
    def solve(visible,edges,segments,initial,unary,fraction,evaluate,*args,**kwargs):
        result=native(visible,edges,segments,initial,unary,fraction,evaluate,*args,**kwargs)
        assert result[1][result[0][edges[:,0]]!=result[0][edges[:,1]]].all()
        records.append(len(initial))
        return result
    monkeypatch.setattr(module,'explore',solve)
    output=markov_triangles(gpd.read_file(source).image_path.tolist(),str(tmp_path/'out.gpkg'),
                            input_footprints=source,mesh_max_edge_length_by_seam_distance={0:2,3:2,10:5,40:12},
                            edge_cost='{stat:edge_length}',seam_exploration_fraction=1)
    assert len(records) == 1
    _assert_partition(source,output)


def test_projected_boundary_roundoff_preserves_valid_coverage():
    # Slanted boundaries from the small real-image example, without raster data.
    a=shapely.from_wkt('POLYGON ((230511.96526759258 2161282.7198028457, 230511.60626759258 2161297.438802846, 230511.24726759258 2161315.7478028457, 230510.88826759256 2161334.0568028456, 230510.68903478025 2161338.041459092, 231016.87767707885 2161338.041459092, 231016.87767707885 2161115.241962989, 230817.83326759256 2160930.8998028454, 230815.93071115392 2160930.5408028457, 230512.32426759257 2161240.4854157227, 230512.32426759257 2161264.7698028455, 230511.96526759258 2161282.7198028457))')
    b=shapely.from_wkt('POLYGON ((230517.72891069838 2160819.7852529595, 230794.5201060623 2161128.6733820257, 231016.87767707885 2160958.4852098403, 231016.87767707885 2160738.041459092, 230517.73108800125 2160738.041459092, 230517.72891069838 2160819.7852529595))')
    precision=m._geometry_roundoff(a.union(b))
    mesh=DelaunayMesh([a,b],precision,100000)
    faces, visible = mesh.build(200)
    assert visible.any(axis=1).all()
    for face, owners in zip(faces, visible):
        for owner in np.flatnonzero(owners):
            assert face.difference([a, b][owner]).area <= precision*face.length*16
    assert shapely.union_all(faces).symmetric_difference(a.union(b)).area < .001
