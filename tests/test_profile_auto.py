import numpy as np
import pytest

from spectralmatch.match._profile_auto import STRENGTHS, partition_overlap_sites, select_profile
from spectralmatch.match._profile_model import fit_profiles


class _Profile:
    def __init__(self, scene, local, spatial, spectral, support):
        self.values = scene, local, spatial, spectral, support

    def components(self, raw, xy):
        return self.values


def test_select_profile_adjusts_controls_on_the_same_native_sites():
    scene = np.array([[1000, 1100], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0.]], dtype=np.float32)
    local = np.asarray([[0, 0], [1000, 1100], [100, 110], [100, 110], [100, 110], [100, 110.]],
                       dtype=np.float32)[:, None]
    spatial = np.array([[1, 1, 0, 1, 1, .2]], dtype=np.float32).T
    spectral = np.array([[1, 1, 1, 0, 1, .4]], dtype=np.float32).T
    support = np.array([[1, 1, 1, 1, 0, .8]], dtype=np.float32).T
    expected = .5 * scene + .75 * local[:, 0] * (1 - .25 * (1 - spatial)) * (1 - .5 * (1 - spectral)) * (
        1 - .75 * (1 - support))
    left = np.full(scene.shape, 200.0, dtype=np.float32)
    heldout = [dict(i=0, j=1, xy=np.arange(12.).reshape(6, 2), raw_left=left, raw_right=left + expected)]
    good = {0: _Profile(scene, local, spatial, spectral, support)}
    choices = [({"window": "10crs"}, {}, {}), ({"window": "3crs"}, good, {})]
    controls = dict.fromkeys(STRENGTHS, "auto")
    label, models, strengths, report = select_profile(choices, heldout, controls=controls)
    assert label == {"window": "3crs"}
    assert models == good
    assert strengths == dict(zip(STRENGTHS, (.5, .75, .25, .5, .75)))
    assert report["selected_mae_dn"] == pytest.approx(0, abs=1e-5)
    assert report["sites"] == 6
    assert report["band_values"] == 12
    assert report["trials"][1]["default_native_mae"] > 0


def test_native_objective_uses_every_valid_band_and_keeps_numeric_controls():
    left = [[10, 10], [20, 20], [np.nan, 1000]]
    right = [[15, 20], [35, 40], [2000, 2000]]
    native = [dict(i=0, j=1, xy=np.arange(6.).reshape(3, 2), raw_left=left, raw_right=right)]
    model = _Profile(np.array([[10, 20], [30, 40.]]), np.empty((2, 0, 2)),
                     np.empty((2, 0)), np.empty((2, 0)), np.empty((2, 0)))
    choices = [("profile", {0: model}, {})]
    controls = {"scene_strength": .25, "spectral_strength": "auto"}
    _, _, strengths, report = select_profile(choices, native, controls=controls)
    assert strengths["scene_strength"] == .25
    assert strengths["spectral_strength"] == 1
    assert report["sites"] == 2
    assert report["band_values"] == 4
    assert report["raw_native_mae"] == pytest.approx(12.5)
    assert report["selected_mae_dn"] == pytest.approx(6.25)


def test_geographic_validation_split_guards_the_same_blocks_for_every_overlap():
    x, y = np.meshgrid(np.arange(-19.9, 40, 2.), np.arange(-19.9, 40, 2.))
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    overlaps = [dict(i=0, j=j, xy=coordinates, raw_left=coordinates[:, :1], row_index=np.arange(len(coordinates)))
                for j in (1, 2)]
    settings = dict(fraction=.25, block_size=10., guard=2., seed=48)
    training, validation, report = partition_overlap_sites(overlaps, **settings)
    assert report["validation_blocks"] == 9
    assert report["guarded_sites"] > 0
    np.testing.assert_array_equal(training[0]["xy"], training[1]["xy"])
    np.testing.assert_array_equal(validation[0]["xy"], validation[1]["xy"])
    np.testing.assert_array_equal(training[0]["raw_left"], training[0]["xy"][:, :1])
    np.testing.assert_array_equal(coordinates[training[0]["row_index"]], training[0]["xy"])
    centers = (np.unique(np.floor(validation[0]["xy"] / 10), axis=0) + .5) * 10
    distances = np.abs(training[0]["xy"][:, None] - centers[None, :]).max(axis=2)
    assert (distances > 7).all()

    capped_training, capped, capped_report = partition_overlap_sites(overlaps, **settings, max_samples=101)
    assert capped_report["validation_sites"] == 101
    assert capped_report["withheld_sites"] == report["withheld_sites"]
    for full_pair, capped_pair in zip(training, capped_training):
        np.testing.assert_array_equal(full_pair["xy"], capped_pair["xy"])
    _, rerun, _ = partition_overlap_sites(overlaps, **settings, max_samples=101)
    for pair, repeat in zip(capped, rerun):
        np.testing.assert_array_equal(pair["xy"], repeat["xy"])


def test_tuner_score_matches_deployed_prediction():
    x, y = np.meshgrid(np.arange(8, 540, 15.), np.arange(8, 300, 15.))
    train_xy = np.column_stack((x.ravel(), y.ravel()))

    def spectra(xy):
        x, y = xy.T
        left = np.column_stack((150 + .2 * x + 90 * np.sin(y / 30), 300 + .3 * y + 65 * np.sin(x / 40)))
        right = left + np.column_stack((20 + 18 * np.cos(x / 60), 40 + 35 * np.cos(y / 35)))
        return left.astype(np.float32), right.astype(np.float32)

    raw_left, raw_right = spectra(train_xy)
    train = [dict(i=0, j=1, xy=train_xy, raw_left=raw_left, raw_right=raw_right)]
    _, profiles, fit_report = fit_profiles(train, 2, grid_spacing=100., window_radius=120.)
    assert all(len(model.support) for model in profiles.values())

    xy = train_xy[::4] + [5., 6.]
    raw_left, raw_right = spectra(xy)
    heldout = [dict(i=0, j=1, xy=xy, raw_left=raw_left, raw_right=raw_right)]
    controls = dict(zip(STRENGTHS, (.65, .8, .5, .55, .75)))
    _, models, strengths, report = select_profile([("candidate", profiles, fit_report)], heldout, controls=controls)
    left = models[0].with_strengths(strengths).predict(raw_left, xy)
    right = models[1].with_strengths(strengths).predict(raw_right, xy)
    assert report["selected_mae_dn"] == pytest.approx(np.abs(left - right).mean(), abs=5e-5)
