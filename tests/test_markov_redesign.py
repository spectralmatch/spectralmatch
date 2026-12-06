"""Measured-cost exploration, geometry seeds, bounded sampling, and the new API."""

import importlib
import inspect

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union

from spectralmatch import markov_triangles
from spectralmatch.seamline._markov_cost import CostExpression
from spectralmatch.seamline._markov_exploration import initialize, explore
from spectralmatch.seamline._markov_grid import _Readers
from spectralmatch.seamline._markov_sampling import term_costs
from .test_markov_triangles import _inputs, _assert_partition

m = importlib.import_module('spectralmatch.seamline.markov_triangles')


def setup_mesh(coverages, spacing=4):
    faces, visible = m._mesh(coverages, spacing)
    edges, segments = m._adjacency(faces)
    initial, distance, seeded, clearance = initialize(faces, visible, coverages, edges, segments)
    return faces, visible, edges, segments, initial, distance, seeded, clearance


def test_fixed_mesh_preserves_holes_islands_and_whole_face_eligibility():
    a = box(0, 0, 40, 40).difference(box(8, 8, 12, 16))
    b = MultiPolygon([box(20, 0, 60, 40), box(80, 2, 81, 3)])
    faces, visible, *_ = setup_mesh([a, b], 5)
    expected = a.union(b)
    actual = unary_union(faces)
    assert actual.symmetric_difference(expected).area < 1e-7
    assert sum(f.area for f in faces) == pytest.approx(actual.area)
    for face, owners in zip(faces, visible):
        assert owners.any()
        for label in np.flatnonzero(owners):
            assert face.difference([a, b][label]).area < 1e-7
        if owners.sum() > 1:
            assert np.linalg.norm(np.diff(np.asarray(face.exterior.coords), axis=0), axis=1).max() <= 5.000001


def test_aligned_edges_start_seam_near_middle_of_large_overlap():
    faces, visible, edges, segments, labels, *_ = setup_mesh([box(0, 0, 100, 80), box(10, 0, 110, 80)], 5)
    seams = [segment for edge, segment in zip(edges, segments) if labels[edge[0]] != labels[edge[1]]]
    assert seams
    centers = shapely.get_coordinates(shapely.line_interpolate_point(seams, .5, normalized=True))
    assert np.median(centers[:, 0]) == pytest.approx(55, abs=5)
    assert visible[np.arange(len(labels)), labels].all()


def test_identical_footprints_choose_first_not_sorted_identifier(tmp_path):
    source = _inputs(tmp_path, offsets=(0, 0))
    frame = gpd.read_file(source)
    paths = frame.image_path.tolist()[::-1]
    output = markov_triangles(paths, str(tmp_path/'first.gpkg'), input_footprints=source,
                              edge_cost='0', seam_exploration_fraction=0, mesh_max_edge_length_by_seam_distance={0: 4})
    result = gpd.read_file(output)
    assert result.image.tolist() == ['image1']


def test_no_exclusive_coverage_and_disconnected_components_are_filled():
    a = MultiPolygon([box(0, 0, 20, 20), box(40, 0, 50, 10)])
    b = box(0, 0, 20, 20)
    c = box(40, 0, 50, 10)
    faces, visible, _, _, labels, distances, *_ = setup_mesh([b, a, c])
    assert visible[np.arange(len(labels)), labels].all()
    assert np.isfinite(distances).all()
    assert unary_union(faces).equals(a)


def test_clearance_breaks_zero_distance_tie_before_order():
    # Two nested footprints: the larger has more valid coverage around every seed.
    data = setup_mesh([box(5, 5, 15, 15), box(0, 0, 20, 20)], 2)
    assert np.all(data[4] == 1)
    assert data[1][:, 0].any()  # Smaller image remains eligible.


def test_shared_seed_region_uses_clearance_before_candidate_order():
    # Every point has at least two sources; none contains another. A wins the
    # zero-distance tie near (12, 10) despite B appearing first.
    b, a = box(10, 0, 30, 20), box(0, 0, 20, 20)
    c = box(0, 0, 30, 20).difference(box(11, 8, 19, 12))
    faces, visible, _, _, labels, distances, _, clearance = setup_mesh([b, a, c], 1)
    target = next(i for i, face in enumerate(faces) if face.covers(shapely.Point(12, 10)))
    assert visible[target, :2].all()
    assert visible.sum(axis=1).min() == 2
    assert distances[target, 1] == 0
    assert clearance[target, 1] > clearance[target, 0]
    assert labels[target] == 1


@pytest.mark.parametrize('fraction', [0, .1, 1])
def test_budget_and_unknown_edge_constraints(fraction):
    faces, visible, edges, segments, initial, *_ = setup_mesh([box(0, 0, 20, 20), box(10, 0, 30, 20)])
    calls = []
    def evaluate(indexes):
        calls.extend(indexes.tolist())
        return np.ones((len(indexes), 1))
    labels, measured = explore(visible, edges, segments, initial,
                               np.zeros(visible.shape), fraction, evaluate)
    start = np.count_nonzero(initial[edges[:, 0]] != initial[edges[:, 1]])
    assert measured.sum() <= start + np.ceil(fraction * (len(edges) - start))
    assert len(calls) == len(set(calls)) == measured.sum()
    assert measured[labels[edges[:, 0]] != labels[edges[:, 1]]].all()
    if fraction == 0:
        np.testing.assert_array_equal(labels, initial)
    if fraction == 1:
        assert measured.all()


def test_unused_contained_image_can_be_added_when_it_improves_cost():
    faces, visible, edges, segments, initial, *_ = setup_mesh([box(0, 0, 30, 30), box(8, 8, 22, 22)], 3)
    assert not (initial == 1).any()
    unary = np.zeros(visible.shape)
    unary[:, 0] = shapely.area(faces)
    labels, measured = explore(visible, edges, segments, initial, unary, 1,
                               lambda indexes: np.full((len(indexes), 1), .01))
    assert (labels == 1).any()
    assert visible[np.arange(len(labels)), labels].all()
    assert measured[labels[edges[:, 0]] != labels[edges[:, 1]]].all()


def test_long_edges_keep_original_sample_positions_and_reduce_in_small_batches(monkeypatch):
    calls = []
    def laplacian(candidate, paths, coordinates, bands, gsd, sampler):
        label = int(next(iter(candidate)))
        calls.append(coordinates.copy())
        return np.column_stack([(label+1)*coordinates[:, 0]**2 + gsd*band for band in bands])
    monkeypatch.setattr(m, '_laplacian', laplacian)
    candidates = [{'0': box(0, 0, 300, 10)}, {'1': box(0, 0, 300, 10)}]
    segments = [LineString([(0, 2), (100.25, 2)]), LineString([(110, 2), (180, 2)])]
    terms = m._variables([['laplacian_difference', 1, {'average':[1, 3]}, {'largest':[1, 2]}]])
    large = term_costs(candidates, {}, segments, terms[0], 'EPSG:32604', None, 16)
    calls.clear()
    small = term_costs(candidates, {}, segments, terms[0], 'EPSG:32604', None, .01)
    np.testing.assert_allclose(small, large, rtol=0, atol=1e-12)
    assert max(map(len, calls)) <= 5
    expected = ((np.arange(101)+.5)/101)*100.25
    actual = np.unique(np.concatenate(calls)[:, 0])
    np.testing.assert_allclose(actual[actual < 101], expected)


def test_magnitude_long_edge_reduces_each_image_before_pair_average(monkeypatch):
    def laplacian(candidate, paths, coordinates, bands, gsd, sampler):
        label = int(next(iter(candidate)))
        return (coordinates[:, 0] if label == 0 else 10-coordinates[:, 0])[:, None]
    monkeypatch.setattr(m, '_laplacian', laplacian)
    terms = m._variables([['laplacian_magnitude', 1, [1], [1]]])
    result = term_costs([{'0':box(0,0,10,10)}, {'1':box(0,0,10,10)}], {},
                        [LineString([(0,1),(10,1)])], terms[0], 'EPSG:32604', None, .001)
    assert result[0,0] == pytest.approx(9.5)


def test_expressions_have_no_hidden_weights_or_normalization():
    triangle = CostExpression('{stat:triangle_area} * ({var:penalty} + 0.2 * {stat:seed_distance})', 'triangle')
    result = triangle.evaluate(2, attributes={'penalty': 3},
                               stats={'triangle_area':np.array([2, 4]), 'seed_distance':np.array([5, 10])})
    np.testing.assert_array_equal(result, [8, 20])
    edge = CostExpression('2 * laplacian_difference(gsds=[1], bands=[1]) + .1 * {stat:edge_length}', 'edge')
    np.testing.assert_allclose(edge.evaluate(2, stats={'edge_length':[10,20]}, raster_values=[np.array([3,4])]), [7,10])
    assert not CostExpression('laplacian_difference(gsds=[1], bands=[1]) ** 2', 'edge').metric


@pytest.mark.parametrize('expression', ['__import__("os").getcwd()', '(1).__class__', '[x for x in [1]]', '{stat:unknown}', 'open("x")'])
def test_expressions_reject_unsupported_code(expression):
    with pytest.raises(ValueError):
        CostExpression(expression, 'triangle')


@pytest.mark.parametrize('expression', ['-1', '1/0', 'sqrt(-1)'])
def test_invalid_edge_costs_are_rejected(expression):
    with pytest.raises(ValueError, match='finite'):
        CostExpression(expression, 'edge').evaluate(1)


@pytest.mark.parametrize('workers', [None, 2])
def test_public_api_hierarchy_and_metadata_expressions(tmp_path, workers):
    source = _inputs(tmp_path, offsets=(0,8,16,24))
    frame = gpd.read_file(source)
    frame['penalty'] = [0,1,2,3]
    frame.to_file(source, layer='footprints')
    output = markov_triangles(frame.image_path.tolist(), str(tmp_path/'out.gpkg'),
                              input_footprints=source, mesh_max_edge_length_by_seam_distance={0: 4},
                              quadtree_max_images_per_leaf=2, image_threads=workers,
                              triangle_cost='{stat:triangle_area} * {var:penalty}',
                              edge_cost='.01 * {stat:edge_length}', seam_exploration_fraction=1)
    _assert_partition(source, output)


def test_old_parameters_are_not_supported(tmp_path):
    names = inspect.signature(markov_triangles).parameters
    old = ['mesh_max_edge_length', 'input_polygons','mesh_max_edge_length_curve','image_rank_function',
           'image_rank_descending','image_quality_weight','edge_variables_weights_gsds_bands']
    assert not set(old).intersection(names)
    for name in old:
        with pytest.raises(TypeError):
            markov_triangles('unused.tif', str(tmp_path/'out.gpkg'), **{name:None})


def test_parent_can_reintroduce_image_omitted_by_child(tmp_path, monkeypatch):
    source = _inputs(tmp_path, offsets=(0, 0, 8))
    frame = gpd.read_file(source)
    frame['penalty'] = [0, -1, 0]
    frame.to_file(source, layer='footprints')
    native = m._solve_node
    parent_names = []

    def tree(candidates, *args):
        bounds = unary_union(frame.geometry).bounds
        return [[('root', bounds, candidates)],
                [('left', bounds, candidates[:2]), ('right', bounds, candidates[2:])]], {'root':['left', 'right']}

    def solve(candidates, *args, **kwargs):
        names = {name for candidate in candidates for name in candidate}
        if names == {'image0', 'image1'}:
            return candidates[0]  # Simulate a child omitting the duplicate image.
        if names == {'image2'}:
            return candidates[0]
        parent_names.extend(names)
        return native(candidates, *args, **kwargs)

    monkeypatch.setattr(m, '_quadtree', tree)
    monkeypatch.setattr(m, '_solve_node', solve)
    output = markov_triangles(frame.image_path.tolist(), str(tmp_path/'parent.gpkg'),
                              input_footprints=source, mesh_max_edge_length_by_seam_distance={0: 4},
                              triangle_cost='{stat:triangle_area} * {var:penalty}',
                              edge_cost='0', seam_exploration_fraction=1)
    assert 'image1' in parent_names
    assert 'image1' in set(gpd.read_file(output).image)
    _assert_partition(source, output)


def test_unrelated_sampling_error_propagates(tmp_path, monkeypatch):
    source = _inputs(tmp_path)
    def fail(*args, **kwargs):
        raise RuntimeError('unrelated GDAL I/O failure')
    monkeypatch.setattr(_Readers, 'sample', fail)
    with pytest.raises(RuntimeError, match='unrelated GDAL'):
        markov_triangles(gpd.read_file(source).image_path.tolist(), str(tmp_path/'out.gpkg'),
                         input_footprints=source, mesh_max_edge_length_by_seam_distance={0: 4})
