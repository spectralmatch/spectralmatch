import numpy as np
import pytest

from spectralmatch.match.global_regression import _fit_component, _solve_global_model
from spectralmatch.match.local_block_adjustment import _resolve_block_grid
from spectralmatch.types_and_validation import Match


def test_disconnected_components_and_singletons_keep_their_own_scale():
    names = list("ABCDE")
    stats = {}
    for a, b in (("A", "B"), ("C", "D")):
        for i, j, mean, spread in ((a, b, 20., 5.), (b, a, 50., 10.)):
            stats.setdefault(i, {})[j] = {0: dict(mean=mean, std=spread, size=100)}
    for included in (names, ["A", "C"]):
        result = _solve_global_model(1, 5, names, included, names, stats, {}, 1., 1.,
                                     (("A","B"), ("C","D")), False)[0,:,0].reshape(-1, 2)
        for i in (0, 2):
            left, right = result[i:i+2]
            np.testing.assert_allclose(left @ [20,1], right @ [50,1])
            np.testing.assert_allclose(left[0]*5, right[0]*10)
            target = (left + right)/2 if included == names else left
            np.testing.assert_allclose(target, [1, 0], atol=1e-10)
        np.testing.assert_array_equal(result[-1], [1,0])


def test_conflicting_moments_cannot_reverse_contrast():
    # Different overlap populations give mutually inconsistent mean constraints.
    matrix = np.array([[98,1,-15,-1,0,0], [3,0,-5,0,0,0],
                       [5,1,0,0,-81,-1], [1,0,0,0,-1,0],
                       [0,0,7,1,-28,-1], [0,0,2,0,-1,0]], dtype=float)
    result = _fit_component(matrix,[True]*3).reshape(3,2)
    assert np.all(result[:,0] > 0)
    assert np.min(result[:,0]) == pytest.approx(.001, abs=1e-7)
    np.testing.assert_allclose(result.mean(0), [1,0], atol=1e-8)


@pytest.mark.parametrize("setting, expected", [
    ("100crs",(3,6)), ("[2, 4]grd",(2,4)), ([2,4],(2,4)), ((2,4),(2,4)),
    ("3cnt",(2,3)), (3,(2,3)), ("5000crs",(1,1)), (".01crs",(25,60)),
    ("[200,300]grd",(25,60))
])
def test_resolve_local_block_targets(setting,expected):
    mode,target=Match.parse_block_target(setting)
    assert _resolve_block_grid(mode,target,2,(0,0,600,250),(10,10)) == expected


@pytest.mark.parametrize("value",["0crs","3.5cnt","[3,0]grd","[3]grd","7px",False,-1])
def test_invalid_block_targets(value):
    with pytest.raises(ValueError,match="number_of_blocks"):
        Match._validate_local_block_adjustment(number_of_blocks=value)
