"""Fixed meshing validation and coverage with complicated boundaries."""
import importlib
import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from spectralmatch import markov_triangles
from .test_markov_redesign import setup_mesh
m = importlib.import_module('spectralmatch.seamline.markov_triangles')

@pytest.mark.parametrize('value', [0,-1,None,True,float('nan'),float('inf'),[[0,20]]])
def test_bad_edge_length_rejected_before_io(tmp_path,value):
    with pytest.raises(ValueError,match='mesh_max_edge_length'):
        markov_triangles('unused.tif',str(tmp_path/'out.gpkg'),mesh_max_edge_length_by_seam_distance={0: value})

def test_detailed_boundary_does_not_drive_recursive_refinement():
    x=np.linspace(0,100,1001)
    top=[(v,100+(i%2)*1e-7) for i,v in enumerate(x)]
    a=Polygon([(0,0),(100,0),*reversed(top)])
    b=box(50,0,150,110)
    faces,visible=m._mesh([a,b],10)
    assert len(faces)<20000
    assert unary_union(faces).symmetric_difference(a.union(b)).area<1e-6
    for face,owners in zip(faces,visible):
        assert owners.any()
        for i in np.flatnonzero(owners):
            assert face.difference([a,b][i]).area<1e-7

def test_thin_overlap_retains_valid_partition():
    shapes=[box(0,0,100,100).difference(box(20,20,30,30)),box(99.99,0,200,100),box(90,30,110,70)]
    faces,visible,*_=setup_mesh(shapes,10)
    assert unary_union(faces).symmetric_difference(unary_union(shapes)).area<1e-6
    assert visible.any(axis=1).all()

def test_adjacency_retains_all_shared_boundary_pieces():
    inner=box(1,0,3,3)
    outer=box(0,0,4,4).difference(inner)
    edges,segments=m._adjacency([outer,inner])
    assert np.all(edges==[0,1])
    assert sum(s.length for s in segments)==pytest.approx(8)
