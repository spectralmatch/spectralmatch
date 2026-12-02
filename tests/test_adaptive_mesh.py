"""Adaptive edge sizing, exact ownership, and public hierarchical execution."""

import importlib
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from spectralmatch import markov_triangles
from spectralmatch.seamline._adaptive_mesh import curve_edge_lengths, validate_edge_curve
from .test_markov_triangles import _inputs, _run, _assert_partition

module = importlib.import_module('spectralmatch.seamline.markov_triangles')
CURVE = [[0, 4], [20, 4], [80, 40], [100, 40]]


def assert_mesh(coverages, curve=CURVE):
    faces, visible = module._mesh(coverages, curve)
    assert len(faces) == len(visible)
    assert all(face.is_valid for face in faces)
    extent = unary_union(coverages)
    actual = unary_union(faces)
    assert actual.symmetric_difference(extent).area < 1e-6
    assert abs(sum(face.area for face in faces) - actual.area) < 1e-6
    for face, owners in zip(faces, visible):
        assert owners.any()
        for i in np.flatnonzero(owners):
            assert face.difference(coverages[i]).area < 1e-7
    return faces, visible


def test_piecewise_line_passes_through_all_points_and_has_flat_tails():
    curve = validate_edge_curve([[0, 20], [100, 20], [400, 200], [500, 200]])
    distances = [-1, 0, 50, 100, 175, 250, 325, 400, 450, 500, 1000]
    expected = [20, 20, 20, 20, 65, 110, 155, 200, 200, 200, 200]
    assert np.allclose(curve_edge_lengths(distances, curve), expected)
    assert np.array_equal(curve_edge_lengths(curve[:, 0], curve), curve[:, 1])


@pytest.mark.parametrize('curve,distances,expected', [
    ([[10, 5]], [-10, 0, 10, 1000], [5, 5, 5, 5]),
    ([[10, 5], [30, 15]], [0, 10, 20, 30, 50], [5, 5, 10, 15, 15]),
    ([[0, 1], [10, 2], [20, 5]], [5, 15], [1.5, 3.5]),
    ([[0, 1], [10, 2], [20, 3], [30, 4], [40, 10]], [25, 35, 50], [3.5, 7, 10]),
])
def test_any_number_of_points_and_nonzero_first_distance(curve, distances, expected):
    assert np.allclose(curve_edge_lengths(distances, validate_edge_curve(curve)), expected)


def test_default_profile_matches_explicit_points():
    assert np.array_equal(validate_edge_curve(None), [[0, 20], [100, 20], [400, 200], [500, 200]])


@pytest.mark.parametrize('curve', [
    [], [20, 40, 50], [[0, 20, 30]], [[0, 20], [100]],
    [[-1, 20], [100, 20], [400, 200], [500, 200]],
    [[0, 20], [100, 20], [100, 200], [500, 200]],
    [[0, 20], [100, 10], [400, 200], [500, 200]],
    [[0, 0], [100, 20], [400, 200], [500, 200]],
    [[0, True], [100, 20], [400, 200], [500, 200]],
    [[0, 20], [100, float('nan')], [400, 200], [500, 200]],
])
def test_invalid_curves_rejected_before_raster_reads(tmp_path, curve):
    with pytest.raises(ValueError, match='mesh_max_edge_length_curve'):
        markov_triangles('unused.tif', str(tmp_path/'out.gpkg'), mesh_max_edge_length_curve=curve)


def test_overlap_remains_fully_available_and_single_source_is_not_meshed():
    coverages = [box(0, 0, 200, 200), box(100, 0, 300, 200)]
    faces, visible = assert_mesh(coverages)
    assert (visible.sum(axis=1) == 1).sum() == 2
    choices = unary_union([f for f, v in zip(faces, visible) if v.all()])
    assert choices.symmetric_difference(coverages[0].intersection(coverages[1])).area < 1e-7


def test_spacing_grows_away_from_boundaries():
    coverage = box(0, 0, 400, 400)
    faces, visible = assert_mesh([coverage, coverage])
    centers = shapely.centroid(faces)
    distance = shapely.distance(centers, coverage.boundary)
    max_edges = np.array([max(np.linalg.norm(np.diff(np.asarray(f.exterior.coords),axis=0),axis=1)) for f in faces])
    assert np.median(max_edges[distance > 140]) > 3*np.median(max_edges[distance < 4])
    assert np.all(max_edges <= curve_edge_lengths(distance, CURVE)*(1+1e-8))


def test_thin_overlap_holes_and_three_source_choices_survive():
    a = box(0, 0, 100, 100).difference(box(20, 20, 30, 30))
    b = box(99.99, 0, 200, 100)
    c = box(90, 30, 110, 70)
    faces, visible = assert_mesh([a, b, c])
    triple = unary_union([f for f, v in zip(faces, visible) if v.all()])
    assert triple.symmetric_difference(a.intersection(b).intersection(c)).area < 1e-7
    assert len(faces) < 10000


def test_tiny_boundary_segments_do_not_trigger_quality_refinement():
    x = np.linspace(0, 100, 1001)
    top = [(v, 100 + (i % 2)*1e-7) for i,v in enumerate(x)]
    detailed = Polygon([(0, 0), (100, 0), *reversed(top)])
    faces, visible = assert_mesh([detailed, box(50, 0, 150, 110)])
    assert len(faces) < 20000


def test_adjacency_keeps_multiple_shared_edges_of_forced_regions():
    inner = box(1, 0, 3, 3)
    outer = box(0, 0, 4, 4).difference(inner)
    edges, segments = module._adjacency([outer, inner])
    assert len(edges) > 0
    assert np.all(edges == [0, 1])
    assert sum(s.length for s in segments) == pytest.approx(8)


@pytest.mark.parametrize('workers', [None, 2])
def test_public_curve_mode_runs_hierarchy_and_preserves_coverage(tmp_path, workers):
    source = _inputs(tmp_path, offsets=(0, 8, 16, 24))
    result = _run(source, str(tmp_path/'out.gpkg'), mesh_max_edge_length_curve=[[0, 1], [2, 1], [6, 4], [8, 4]],
                  image_threads=workers, quadtree_max_images_per_leaf=2)
    _assert_partition(source, result)


def test_default_mesh_uses_adaptive_overlap_partition():
    coverages = [box(0, 0, 100, 100), box(50, 0, 150, 100)]
    default_faces, default_visible = module._mesh(coverages)
    explicit_faces, explicit_visible = assert_mesh(coverages, validate_edge_curve(None))
    assert np.array_equal(default_visible, explicit_visible)
    assert all(a.equals(b) for a, b in zip(default_faces, explicit_faces))


def test_forced_concave_region_needs_no_composite_centroid_source_lookup():
    ring = box(0, 0, 100, 100).difference(box(20, 20, 80, 80))
    other = box(200, 0, 300, 100)
    candidates = [{'left': ring.intersection(box(0, 0, 50, 100)),
                   'right': ring.intersection(box(50, 0, 100, 100))}, {'other': other}]
    ranking = {'expression':'-{stat:center_distance}', 'descending':True,
               'summaries':{}, 'images':{name:{'center':np.array([0,0]),'attributes':{},'polygon_area':None}
                                         for name in ('left','right','other')}}
    result = module._solve_node(candidates, {}, [], Polygon(),
                                dict.fromkeys(ranking['images'],0), 1, 'EPSG:6635',50,False,
                                ranking, CURVE)
    assert unary_union(list(result.values())).symmetric_difference(ring.union(other)).area < 1e-6


def test_curve_mode_preserves_foreground_constraints():
    candidates=[{'left':box(0,0,100,100)}, {'right':box(50,0,150,100)}]
    with pytest.raises(ValueError,match='Foreground constraints are infeasible'):
        module._solve_node(candidates,{},[],box(0,0,150,100),
                           {'left':0,'right':0},1,'EPSG:6635',50,False,None,CURVE)


def test_adaptive_levels_connect_at_large_projected_coordinates():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    coverage=box(200000,2200000,200160,2200160)
    faces,visible=assert_mesh([coverage,coverage])
    edges,segments=module._adjacency(faces)
    graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(faces),len(faces))).tocsr()
    assert connected_components(graph,directed=False,return_labels=False)==1


def test_adaptive_face_budget_remains_enforced(monkeypatch):
    monkeypatch.setattr(module,'_MAX_ADAPTIVE_FACES',10)
    with pytest.raises(ValueError,match='budget'):
        module._mesh([box(0,0,100,100),box(0,0,100,100)],CURVE)
