import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from lpbf_map import (Material, MeasurementSet, MeltPoolCalibrator, GaussianProcess, DesignSpace,
                      next_experiments)
from lpbf_map.defects import DefectSuite, LackOfFusionCriterion, KeyholeGanCriterion

MAT = Material.from_library("Ti64")


def synthetic(n=6, A=0.45, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    vals = {'laser_power': rng.uniform(120, 280, n), 'scan_speed': rng.uniform(0.6, 1.6, n)}
    gen = MeltPoolCalibrator(MAT, MeasurementSet({**vals, 'depth': np.ones(n)}), fixed={'beam_radius': 40e-6},
                             parameters=('absorptivity',))
    W, D = gen.predict({'absorptivity': A})
    return MeasurementSet({**vals, 'width': W * np.exp(rng.normal(0, noise, n)),
                           'depth': D * np.exp(rng.normal(0, noise, n))})


def test_recovers_absorptivity_with_credible_interval():
    data = synthetic()
    cal = MeltPoolCalibrator(MAT, data, fixed={'beam_radius': 40e-6}, parameters=('absorptivity',),
                             relative_noise=0.03)
    res = cal.fit()
    lo, hi = res.credible_interval('absorptivity')
    assert abs(res.map_estimate['absorptivity'] - 0.45) < 0.02
    assert lo < 0.45 < hi and hi - lo < 0.1
    assert float(res.calibrated_material().absorptivity) == pytest.approx(res.map_estimate['absorptivity'])
    assert len(res.samples(5)) == 5 and 'absorptivity' in res.summary()


def test_measurements_csv_roundtrip(tmp_path):
    p = tmp_path / 'm.csv'
    p.write_text("laser_power,scan_speed,depth\n200,1.0,5e-5\n250,0.8,7e-5\n")
    m = MeasurementSet.from_csv(str(p))
    assert len(m) == 2 and m.targets == ['depth']
    with pytest.raises(ValueError):
        MeasurementSet({'laser_power': [1.0]})


def test_gaussian_process_interpolates_and_is_uncertain_far_away():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (25, 2))
    y = np.sin(3 * X[:, 0]) + 0.5 * X[:, 1]
    gp = GaussianProcess().fit(X, y)
    m, s = gp.predict(X)
    assert np.max(np.abs(m - y)) < 0.05
    _, s_far = gp.predict(np.array([[3.0, 3.0]]))
    assert s_far[0] > 5 * np.median(s)


def test_next_experiments_targets_depth():
    data = synthetic(n=6)
    cal = MeltPoolCalibrator(MAT, data, fixed={'beam_radius': 40e-6}, parameters=('absorptivity',),
                             relative_noise=0.03)
    res = cal.fit()
    suite = DefectSuite(); suite.add(1, LackOfFusionCriterion()); suite.add(2, KeyholeGanCriterion())
    space = DesignSpace(MAT, suite, variables={'laser_power': (100, 300), 'scan_speed': (0.5, 1.8)},
                        fixed={'beam_radius': 40e-6, 'hatch_spacing': 80e-6, 'layer_thickness': 30e-6})
    gp = cal.discrepancy(res, space)
    plan, acq = next_experiments(space, res, gp, n=3, target_depth=50e-6, n_candidates=64)
    assert len(plan) == 3 and np.all(plan.candidates.safe[plan.selected])
    assert np.all(np.abs(plan.columns['predicted_depth'] / 50e-6 - 1) < 0.25)
    explore, _ = next_experiments(space, res, gp, n=2, candidates=plan.candidates)
    assert len(explore) == 2


def test_next_experiments_reevaluates_and_never_repeats():
    data = synthetic(n=6)
    res = MeltPoolCalibrator(MAT, data, fixed={'beam_radius': 40e-6}, parameters=('absorptivity',),
                             relative_noise=0.03).fit()
    suite = DefectSuite(); suite.add(1, LackOfFusionCriterion())
    space = DesignSpace(MAT, suite, variables={'laser_power': (100, 300), 'scan_speed': (0.5, 1.8)},
                        fixed={'beam_radius': 40e-6, 'hatch_spacing': 80e-6, 'layer_thickness': 30e-6})
    old = space.candidates(32)                                    # evaluated with nominal A = 0.60
    plan, _ = next_experiments(space, res, None, n=3, candidates=old, exclusion=0.0, target_depth=50e-6)
    assert len(set(plan.selected.tolist())) == 3
    assert not np.allclose(plan.candidates.values['depth'], old.values['depth'])   # recomputed with new A
