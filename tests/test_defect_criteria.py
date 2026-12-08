"""
One hand-calculated point on each side of every defect boundary (phase-1 brief, task 3).
Geometric criteria use MeltPool(custom_dimensions=(L, W, D)) so the boundary is exact.
"""
import numpy as np
import pytest

from lpbf_map import Material, ProcessParameters, MeltPool
from lpbf_map.meltpool import _calculate_gladush_smurov_depth
from lpbf_map.defects import (BallingPlateauRayleighCriterion, BallingYadroitsevCriterion,
                              LackOfFusionCriterion, LackOfFusionDepthRatioCriterion, KeyholeCriterion,
                              KeyholeGeometricCriterion, KeyholeGanCriterion, KeyholeKingCriterion)

MAT = Material.from_library("Ti64")          # rho 4250, cp 745, k 38, Tm 1877, Tb 3560, A 0.60
UM = 1e-6


def pool(L=300 * UM, W=100 * UM, D=50 * UM, **params):
    p = dict(laser_power=200.0, scan_speed=1.0, beam_radius=50 * UM)
    p.update(params)
    return MeltPool(MAT, ProcessParameters(**p), custom_dimensions=(L, W, D))


# ------------------------------------------------------------------ balling
def test_plateau_rayleigh_L_over_W_2p3():
    c = BallingPlateauRayleighCriterion()
    assert c.check(pool(L=231 * UM, W=100 * UM), ())          # L/W = 2.31
    assert not c.check(pool(L=229 * UM, W=100 * UM), ())      # L/W = 2.29


def test_yadroitsev_pi_W_over_L():
    c = BallingYadroitsevCriterion()
    L_crit = np.pi * 100 * UM / np.sqrt(2 / 3)                # pi W / L = sqrt(2/3)  →  L = 384.8 µm
    assert c.check(pool(L=1.01 * L_crit, W=100 * UM), ())     # pi W / L just below sqrt(2/3): balling
    assert not c.check(pool(L=0.99 * L_crit, W=100 * UM), ())


# ------------------------------------------------------------ lack of fusion
def test_lof_seede_overlap():
    # h/W = 0.6 → (h/W)² = 0.36, so the boundary is t/(t+D) = 0.64 → D = t (1/0.64 − 1) = 28.125 µm at t = 50 µm
    c = LackOfFusionCriterion()
    kw = dict(W=100 * UM, hatch_spacing=60 * UM, layer_thickness=50 * UM)
    assert c.check(pool(D=27.0 * UM, **kw), ())               # 0.36 + 50/77 = 1.009 ≥ 1
    assert not c.check(pool(D=29.5 * UM, **kw), ())           # 0.36 + 50/79.5 = 0.989
    assert not c.check(pool(D=27.0 * UM, W=100 * UM), ())     # no hatch / layer given: not flagged
    # the old (h/W)² + (t/D)² > 1 form would flag D = 60 µm here (0.36 + 0.69); Seede does not
    assert not c.check(pool(D=60 * UM, **kw), ())


def test_lof_depth_ratio():
    c = LackOfFusionDepthRatioCriterion(threshold=1.0)        # lof01: D ≤ t
    assert c.check(pool(D=49 * UM, layer_thickness=50 * UM), ())
    assert not c.check(pool(D=51 * UM, layer_thickness=50 * UM), ())


# ------------------------------------------------------------------ keyhole
def test_key06_width_over_depth():
    c = KeyholeCriterion(threshold=2.3)
    assert c.check(pool(W=100 * UM, D=100 / 2.29 * UM), ())
    assert not c.check(pool(W=100 * UM, D=100 / 2.31 * UM), ())


def test_geometric_depth_over_beam_radius():
    c = KeyholeGeometricCriterion(threshold=2.0)              # D > 2 a, a = 50 µm
    assert c.check(pool(D=101 * UM), ())
    assert not c.check(pool(D=99 * UM), ())


def king_power(v, a=50 * UM):
    """ Hand calculation: P* = (pi Tb/Tm) · rho cp Tm · sqrt(pi alpha v sigma³) / A, sigma = a/√2. """
    alpha = 38 / (4250 * 745)
    sigma = a / np.sqrt(2)
    return (np.pi * 3560 / 1877) * 4250 * 745 * 1877 * np.sqrt(np.pi * alpha * v * sigma ** 3) / 0.60


def test_king_threshold_power_and_speed_dependence():
    c = KeyholeKingCriterion()
    for v in (0.5, 1.5):
        Pc = king_power(v)
        assert c.check(pool(laser_power=1.01 * Pc, scan_speed=v), ())
        assert not c.check(pool(laser_power=0.99 * Pc, scan_speed=v), ())
    assert king_power(1.5) / king_power(0.5) == pytest.approx(np.sqrt(3))   # threshold ∝ sqrt(v)
    P = 0.5 * (king_power(0.5) + king_power(1.5))
    assert c.check(pool(laser_power=P, scan_speed=0.5), ())                 # slow: keyhole
    assert not c.check(pool(laser_power=P, scan_speed=1.5), ())             # fast: conduction
    # preheat does not enter King's h_s = rho cp Tm
    assert c.value(pool(ambient_temperature=900.0), ()) == pytest.approx(c.value(pool(), ()))
    # empirical threshold option
    assert KeyholeKingCriterion(threshold=30.0).threshold_at(pool(), ()) == 30.0


def test_gan_keyhole_number():
    alpha, a, v, T0 = 38 / (4250 * 745), 50 * UM, 1.0, 373.0
    Pc = 6.0 * (1877 - T0) * np.pi * 4250 * 745 * np.sqrt(alpha * v * a ** 3) / 0.60
    c = KeyholeGanCriterion()
    assert c.check(pool(laser_power=1.01 * Pc, ambient_temperature=T0), ())
    assert not c.check(pool(laser_power=0.99 * Pc, ambient_temperature=T0), ())


# ------------------------------------------------------------- depth model
def test_gladush_smurov_uses_sigma():
    md = {k: float(getattr(MAT, k)) for k in ['absorptivity', 'thermal_conductivity', 'boiling_temperature',
                                              'thermal_diffusivity']}
    P, v, a = 300.0, 0.2, 40 * UM
    sigma = a / np.sqrt(2)
    expected = 0.60 * P / (2 * np.pi * 38 * 3560) * np.log((sigma + md['thermal_diffusivity'] / v) / sigma)
    assert _calculate_gladush_smurov_depth(P, v, a, md) == pytest.approx(expected)
    assert expected * 1e6 == pytest.approx(241, abs=1)      # 194 µm with the old a-based form
