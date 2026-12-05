import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from lpbf_map import Material, DesignSpace, ScanStrategy
from lpbf_map.design import model_matrix
from lpbf_map.defects import DefectSuite, BallingPlateauRayleighCriterion, LackOfFusionCriterion, KeyholeGanCriterion

MAT = Material.from_library("Ti64")


def suite():
    s = DefectSuite()
    s.add(1, BallingPlateauRayleighCriterion()); s.add(2, LackOfFusionCriterion()); s.add(3, KeyholeGanCriterion())
    return s


@pytest.fixture(scope="module")
def space_and_cands():
    space = DesignSpace(MAT, suite(),
                        variables={'laser_power': (80, 200), 'scan_speed': (0.4, 1.6), 'hatch_spacing': (50e-6, 120e-6)},
                        fixed={'beam_radius': 40e-6, 'layer_thickness': 30e-6})
    return space, space.candidates(256)


def test_candidates_have_physics_and_classes(space_and_cands):
    _, c = space_and_cands
    assert len(c) == 256 and c.unit.shape == (256, 3)
    assert 0 < c.safe.sum() < 256
    assert np.all(c.unit >= 0) and np.all(c.unit <= 1)
    assert np.all(c.safety_margin()[~c.safe] == 0)


def test_maximin_is_safe_and_spread(space_and_cands):
    space, c = space_and_cands
    plan = space.select(8, c, method='maximin', margin=0.02)
    assert len(plan) == 8 and np.all(c.safe[plan.selected]) and len(set(plan.selected)) == 8
    X = c.unit[plan.selected]
    d_plan = min(np.linalg.norm(X[i] - X[j]) for i in range(8) for j in range(i))
    rng = np.random.default_rng(1)
    safe = np.flatnonzero(c.safe)
    d_rand = np.median([min(np.linalg.norm(c.unit[a] - c.unit[b]) for i, a in enumerate(s) for b in s[:i])
                        for s in (rng.choice(safe, 8, replace=False) for _ in range(50))])
    assert d_plan > d_rand


def test_d_optimal_beats_random(space_and_cands):
    space, c = space_and_cands
    plan = space.select(12, c, method='d_optimal', model='quadratic')
    F = model_matrix(c.unit, 'quadratic')
    ld = lambda s: np.linalg.slogdet(F[s].T @ F[s])[1]
    rng = np.random.default_rng(2)
    safe = np.flatnonzero(c.safe)
    assert ld(plan.selected) > np.median([ld(rng.choice(safe, 12, replace=False)) for _ in range(50)])
    with pytest.raises(ValueError):
        space.select(5, c, method='d_optimal', model='quadratic')   # 10 terms > 5 runs


def test_constraints_strategy_and_export(tmp_path):
    space = DesignSpace(MAT, suite(),
                        variables={'laser_power': (80, 200), 'scan_speed': (0.4, 1.6), 'interlayer_time': (2.0, 20.0)},
                        fixed={'beam_radius': 40e-6, 'layer_thickness': 30e-6, 'hatch_spacing': 80e-6},
                        strategy=ScanStrategy(track_length=5e-3, layers_before=100),
                        constraints=[lambda v: v['scan_speed'] * 80e-6 * 30e-6 * 1e9 >= 2.0])   # build rate ≥ 2 mm³/s
    c = space.candidates(64, method='lhs')
    assert 'effective_ambient_temperature' in c.values and np.all(c.values['effective_ambient_temperature'] > 298)
    assert np.all(c.values['scan_speed'][c.safe] * 80e-6 * 30e-6 * 1e9 >= 2.0)
    plan = space.select(4, c, coordinates='dimensionless')
    plan.to_csv(tmp_path / 'doe.csv')
    assert (tmp_path / 'doe.csv').read_text().count('\n') == 5
    plan.plot('scan_speed', 'laser_power')


def test_bad_inputs():
    with pytest.raises(ValueError):
        DesignSpace(MAT, suite(), variables={'laser_power': (100, 50)}, fixed={'scan_speed': 1, 'beam_radius': 4e-5})
    with pytest.raises(ValueError):
        DesignSpace(MAT, suite(), variables={'interlayer_time': (1, 2)}, fixed={'laser_power': 1, 'scan_speed': 1, 'beam_radius': 4e-5})
