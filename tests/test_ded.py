import numpy as np
import pytest

from lpbf_map import (Material, ProcessParameters, MeltPool, DEDProcessParameters, DEDMeltPool, DEDCalibrator,
                      PrintabilitySpace)
from lpbf_map.calibration import MeasurementSet
from lpbf_map.ded_meltpool import catchment_from_width, bead_height, _circular_segment_area
from lpbf_map.defects import (DefectSuite, LackOfFusionCriterion, InsufficientDilutionCriterion,
                              ExcessiveDilutionCriterion, WettingAngleCriterion, LowCatchmentCriterion,
                              LayerHeightMismatchCriterion)


@pytest.fixture
def ti64():
    m = Material.from_library('Ti64')
    m.latent_heat_fusion = np.asarray(2.86e5)
    return m


def ded(**kw):
    base = dict(laser_power=400.0, scan_speed=10e-3, beam_radius=0.5e-3, powder_feed_rate=4 / 6e4,
                powder_spot_radius=1.0e-3)
    base.update(kw)
    return DEDProcessParameters(**base)


# ------------------------------------------------------------------------- parameters
def test_parameters_defaults_and_derived():
    p = ded(powder_spot_radius=None)
    assert float(p.powder_spot_radius) == pytest.approx(0.5e-3)   # matched to the beam
    assert float(p.mass_per_length) == pytest.approx(4 / 6e4 / 10e-3)
    assert float(p.specific_energy) == pytest.approx(400 / (4 / 6e4))
    assert float(p.powder_optical_depth(4250)) == 0.0             # attenuation off by default


def test_parameters_validation():
    with pytest.raises(ValueError, match="powder_feed_rate"):
        DEDProcessParameters(laser_power=400, scan_speed=0.01, beam_radius=5e-4)
    with pytest.raises(ValueError):
        ded(powder_feed_rate=-1.0)
    with pytest.raises(ValueError):
        ded(particle_absorptivity=1.5)


def test_parameters_broadcast_and_get_point():
    p = ded(laser_power=np.array([300.0, 500.0])[:, None], powder_feed_rate=np.array([2, 4, 6]) / 6e4)
    assert p.shape == (2, 3)
    pt = p.get_point((1, 2))
    assert isinstance(pt, DEDProcessParameters)
    assert pt.laser_power == 500.0 and pt.powder_feed_rate == pytest.approx(6 / 6e4)


def test_optical_depth_formula():
    p = ded(interaction_length=5e-3, particle_radius=40e-6, particle_velocity=2.0)
    tau = float(p.powder_optical_depth(4250))
    expected = 3 * (4 / 6e4) * 5e-3 / (4 * 4250 * 40e-6 * 2.0 * np.pi * 1e-3 ** 2)
    assert tau == pytest.approx(expected)


# ------------------------------------------------------------------------ geometry helpers
def test_catchment_limits():
    assert catchment_from_width(0.0, 1e-3) == 0.0
    assert catchment_from_width(10e-3, 1e-3) == pytest.approx(1.0)
    # Width equal to the 1/e² diameter catches 1 - e^-2
    assert catchment_from_width(2e-3, 1e-3) == pytest.approx(1 - np.exp(-2))


def test_bead_height_profiles():
    W = 1e-3
    # Semicircle: area pi W²/8, height W/2, contact angle 90°
    h, angle = bead_height(np.pi * W ** 2 / 8, W, 'circular')
    assert h == pytest.approx(W / 2, rel=1e-6)
    assert angle == pytest.approx(90.0, rel=1e-6)
    h, angle = bead_height(2 / 3 * W * 0.2e-3, W, 'parabolic')
    assert h == pytest.approx(0.2e-3)
    assert _circular_segment_area(0.1e-3, W) > 0
    assert bead_height(0.0, W)[0] == 0.0


# ------------------------------------------------------------------------------ melt pool
def test_no_powder_matches_lpbf_meltpool(ti64):
    p = ded(powder_feed_rate=0.0)
    pool = DEDMeltPool(ti64, p, depth_model='hybrid')
    ref = MeltPool(ti64, ProcessParameters(laser_power=400.0, scan_speed=10e-3, beam_radius=0.5e-3))
    for a, b in zip(pool.dimensions, ref.dimensions):
        assert float(a) == pytest.approx(float(b), rel=1e-9)
    assert pool.track_height == 0.0 and pool.catchment_efficiency == 0.0
    # default conduction depth is the Eagar-Tsai depth, never deeper than the hybrid one
    cond = DEDMeltPool(ti64, p)
    assert 0 < float(cond.depth) <= float(pool.depth)
    with pytest.raises(ValueError):
        DEDMeltPool(ti64, p, depth_model='nope').dimensions


def test_powder_reduces_melt_and_builds_track(ti64):
    bare = DEDMeltPool(ti64, ded(powder_feed_rate=0.0))
    fed = DEDMeltPool(ti64, ded())
    assert float(fed.depth) < float(bare.depth)                 # powder melting is an energy sink
    assert 0.0 < fed.catchment_efficiency < 1.0
    assert fed.track_height > 0 and 0.0 < fed.dilution < 1.0
    # mass balance: deposited area = eta * mdot / (rho v)
    assert fed.track_area == pytest.approx(fed.catchment_efficiency * (4 / 6e4) / (4250 * 10e-3))
    # self-consistency of the fixed point: eta equals the catchment of the final width
    assert fed.catchment_efficiency == pytest.approx(float(catchment_from_width(fed.width, 1e-3)), abs=2e-3)


def test_attenuation_reduces_power(ti64):
    off = DEDMeltPool(ti64, ded())
    on = DEDMeltPool(ti64, ded(interaction_length=10e-3))
    assert on.transmitted_fraction < 1.0
    assert on.effective_power < off.effective_power
    assert float(on.width) < float(off.width)


def test_trends(ti64):
    v = np.array([5e-3, 10e-3, 20e-3])
    pool = DEDMeltPool(ti64, ded(scan_speed=v))
    assert np.all(np.diff(pool.track_height) < 0)               # faster → lower track
    m = np.array([2, 4, 8]) / 6e4
    pool = DEDMeltPool(ti64, ded(powder_feed_rate=m))
    assert np.all(np.diff(pool.track_height) > 0)               # more powder → higher track
    assert np.all(np.diff(pool.dilution) < 0)                   # ... and less dilution


def test_layer_thickness_falls_back_to_track_height(ti64):
    pool = DEDMeltPool(ti64, ded())
    assert pool.get_property('layer_thickness') == pytest.approx(pool.track_height)
    pool_z = DEDMeltPool(ti64, ded(layer_thickness=0.3e-3))
    assert pool_z.get_property('layer_thickness') == pytest.approx(0.3e-3)


def test_requires_ded_parameters(ti64):
    with pytest.raises(TypeError):
        DEDMeltPool(ti64, ProcessParameters(laser_power=400, scan_speed=0.01, beam_radius=5e-4))


def test_equivalent_meltpool_and_solidification(ti64):
    pool = DEDMeltPool(ti64, ded())
    eq = pool.equivalent_meltpool()
    assert float(eq.parameters.laser_power) == pytest.approx(pool.effective_power)
    assert np.isfinite(pool.cooling_rate)


# ------------------------------------------------------------------------------- defects
def test_printability_space_with_ded_criteria(ti64):
    P = np.array([250.0, 500.0, 900.0])[:, None]
    m = np.array([2, 6, 12])[None, :] / 6e4
    pool = DEDMeltPool(ti64, ded(laser_power=P, powder_feed_rate=m, hatch_spacing=0.6e-3, layer_thickness=0.4e-3))
    suite = DefectSuite()
    suite.add(1, InsufficientDilutionCriterion(0.1))
    suite.add(2, ExcessiveDilutionCriterion(0.5))
    suite.add(3, WettingAngleCriterion(90))
    suite.add(4, LowCatchmentCriterion(0.2))
    suite.add(5, LayerHeightMismatchCriterion(0.25))
    suite.add(6, LackOfFusionCriterion())
    space = PrintabilitySpace(pool, suite)
    space.evaluate()
    assert space.defect_map.shape == (3, 3)
    assert set(np.unique(space.defect_map)) <= {0, 1, 2, 3, 4, 5, 6}
    crit = ExcessiveDilutionCriterion(0.5)
    for idx in np.ndindex(3, 3):
        assert crit.check(pool, idx) == bool(pool.dilution[idx] > 0.5)


# --------------------------------------------------------------------------- calibration
def test_ded_calibration_recovers_conductivity_scale(ti64):
    P = np.array([500.0, 700.0, 900.0, 500.0, 700.0, 900.0])
    v = np.array([5e-3, 5e-3, 5e-3, 12e-3, 12e-3, 12e-3])
    fixed = {'beam_radius': 0.6e-3, 'powder_spot_radius': 1.0e-3, 'powder_feed_rate': 4 / 6e4}
    truth = DEDCalibrator(ti64, MeasurementSet({'laser_power': P, 'scan_speed': v, 'width': np.ones(6)}),
                          fixed=fixed, parameters=('conductivity_scale',))
    pred = truth.predict_all({'conductivity_scale': 1.8})
    assert np.all(pred['width'] > 0) and np.all(pred['height'] > 0)
    data = MeasurementSet({'laser_power': P, 'scan_speed': v, 'width': pred['width'], 'height': pred['height']})
    cal = DEDCalibrator(ti64, data, fixed=fixed, parameters=('conductivity_scale',))
    res = cal.fit()
    assert res.map_estimate['conductivity_scale'] == pytest.approx(1.8, rel=0.1)
    with pytest.raises(ValueError):
        DEDCalibrator(ti64, data, fixed=fixed, parameters=('nonsense',))


# ------------------------------------------------------------------ wetting-angle bead model
def test_bead_width_from_angle_round_trip():
    from lpbf_map.ded_meltpool import bead_width_from_angle
    area = 2.0e-6
    for theta in (30.0, 55.0, 90.0, 120.0):
        W = bead_width_from_angle(area, theta, 'circular')
        h, angle = bead_height(area, W, 'circular')
        assert angle == pytest.approx(theta, rel=1e-6)
    W = bead_width_from_angle(area, 40.0, 'parabolic')
    assert bead_height(area, W, 'parabolic')[1] == pytest.approx(40.0, rel=1e-6)
    with pytest.raises(ValueError):
        bead_width_from_angle(area, 100.0, 'parabolic')


def test_wetting_model_spreads_bead(ti64):
    iso = DEDMeltPool(ti64, ded(contact_angle=40.0))
    wet = DEDMeltPool(ti64, ded(contact_angle=40.0), bead_width_model='wetting')
    assert iso.bead_width == pytest.approx(float(iso.width))
    assert wet.bead_width > float(wet.width)                       # spread past the fusion line
    assert wet.wetting_angle == pytest.approx(40.0, rel=1e-3)
    assert wet.catchment_efficiency >= iso.catchment_efficiency     # wider bead catches more powder
    # depth only changes through the larger powder-melting sink, so it can only go down
    assert float(wet.depth) <= float(iso.depth)
    # a steep contact angle cannot pull the bead inside the fusion width
    steep = DEDMeltPool(ti64, ded(contact_angle=170.0), bead_width_model='wetting')
    assert steep.bead_width == pytest.approx(float(steep.width))


def test_wetting_model_needs_angle(ti64):
    with pytest.raises(ValueError, match="contact_angle"):
        DEDMeltPool(ti64, ded(), bead_width_model='wetting').dimensions
    with pytest.raises(ValueError):
        ded(contact_angle=200.0)
