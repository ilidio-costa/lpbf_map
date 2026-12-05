import warnings
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from lpbf_map import Material, ProcessParameters, MeltPool, PrintabilitySpace
from lpbf_map.solidification_path import SolidificationPath
from lpbf_map.defects import (DefectSuite, FreezingRangeCriterion, TerminalFreezingRangeCriterion,
                              KouIndexCriterion, ClyneDaviesCriterion, RDGCriterion)

# Al–Cu binary, typical handbook constants (illustrative): T_f, liquidus slope, k, eutectic
TF, SLOPE, K, TE = 933.47, -3.39, 0.17, 821.2


def alcu(cu):
    return SolidificationPath.analytic_scheil(TF, TF + SLOPE * cu, K, TE)


def alcu_material(cu, **extra):
    base = Material.from_library("Al6061")
    data = {k: float(getattr(base, k)) for k in ['density', 'specific_heat', 'thermal_conductivity',
                                                  'melting_temperature', 'boiling_temperature', 'absorptivity']}
    data.update(solvent_melting_temperature=TF, liquidus_temperature=TF + SLOPE * np.asarray(cu),
                partition_coefficient=K, eutectic_temperature=TE, **extra)
    return Material.from_dict(data, name="Al-Cu")


def test_analytic_scheil_matches_closed_form():
    p = alcu(1.0)
    fs = 0.5
    expected = TF - (TF - (TF + SLOPE)) * (1 - fs) ** (K - 1)
    assert np.isclose(p.temperature_at(fs), expected, atol=0.05)
    assert np.isclose(p.solidus, TE)


def test_tabulated_path_reproduces_analytic_indices():
    p = alcu(1.0)
    tab = SolidificationPath(np.r_[p.temperature[:-3:2], p.temperature[-3:]], np.r_[p.solid_fraction[:-3:2], p.solid_fraction[-3:]])
    assert np.isclose(tab.kou_index(), p.kou_index(), rtol=0.05)   # max slope is sensitive to table spacing at the eutectic kink
    assert np.isclose(tab.clyne_davies_csc(), p.clyne_davies_csc(), rtol=0.02)


def test_al_cu_susceptibility_peaks_at_low_copper():
    cu = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 6.0])
    kou = np.array([alcu(c).kou_index() for c in cu])
    csc = np.array([alcu(c).clyne_davies_csc() for c in cu])
    assert cu[np.argmax(kou)] == 1.0                      # Kou 2015: Al–Cu peak near 1 wt% Cu
    assert cu[np.argmax(csc)] <= 1.0 and csc[-1] < csc.max() / 5     # lambda-shaped CSC curve


def test_criteria_on_material_sweep_and_caching():
    cu = np.array([0.5, 1.0, 4.0])[:, None]
    mat = alcu_material(cu)
    params = ProcessParameters(laser_power=np.array([[200.0, 300.0]]), scan_speed=1.0, beam_radius=50e-6)
    space = PrintabilitySpace(MeltPool(mat, params), DefectSuite())
    kou = KouIndexCriterion(threshold=5000.0)
    vals = space.value_map(kou)
    assert vals.shape == (3, 2) and np.allclose(vals[:, 0], vals[:, 1])   # material-only: same across powers
    assert len(kou._cache) == 3
    assert kou.check(space.melt_pool, (1, 0)) and not kou.check(space.melt_pool, (2, 0))
    fr = space.value_map(FreezingRangeCriterion(threshold=100.0))
    assert np.all(fr > 0)
    assert np.all(np.isfinite(space.value_map(TerminalFreezingRangeCriterion(threshold=50.0))))
    assert np.all(np.isfinite(space.value_map(ClyneDaviesCriterion(threshold=2.0))))


def test_missing_data_is_not_flagged():
    pool = MeltPool(Material.from_library("Ti64"), ProcessParameters(250, 1.0, 50e-6))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert not KouIndexCriterion(threshold=1.0).check(pool, ())
    assert FreezingRangeCriterion(1.0).value(pool, ()) != FreezingRangeCriterion(1.0).value(pool, ())  # NaN


def test_rdg_runs_and_responds_to_process():
    mat = alcu_material(1.0, liquid_viscosity=1.3e-3, solidification_shrinkage=0.06,
                        thermal_expansion=2.3e-5, cavitation_pressure=2e3, dendrite_arm_spacing=1e-6)
    mat.absorptivity = np.asarray(0.4)
    params = ProcessParameters(laser_power=np.array([200.0, 400.0]), scan_speed=1.0, beam_radius=50e-6)
    vals = PrintabilitySpace(MeltPool(mat, params), DefectSuite()).value_map(RDGCriterion(fs_coalescence=0.9))
    assert vals.shape == (2,) and np.all(np.isfinite(vals) & (vals > 0))
    assert vals[0] != vals[1]
    # consistency: at eps_max the pressure drop equals the cavitation depression
    p = alcu(1.0)
    eps = p.rdg_max_strain_rate(6000, 1.7e-4, 1e-3, 0.06, 50e-6, 2e3, 0.9)
    assert np.isclose(sum(p.rdg_pressure_drop(6000, 1.7e-4, 1e-3, 0.06, 50e-6, eps, 0.9)), 2e3)


def test_path_without_eutectic_or_solidus_has_no_freezing_range():
    p = SolidificationPath.analytic_scheil(933.0, 925.0, 0.13)
    assert np.isnan(p.freezing_range) and np.isfinite(p.kou_index())
    q = SolidificationPath.analytic_scheil(933.0, 925.0, 0.13, solidus_temperature=880.0)
    assert np.isclose(q.freezing_range, 45.0)


def test_cache_tracks_table_content():
    p = alcu(1.0)
    mat = Material.from_library("Al6061")
    mat.scheil_temperature, mat.scheil_solid_fraction = p.temperature, p.solid_fraction
    pool = MeltPool(mat, ProcessParameters(300, 1.0, 50e-6))
    kou = KouIndexCriterion(threshold=1.0)
    v1 = kou.value(pool, ())
    q = alcu(4.0)
    mat.scheil_temperature, mat.scheil_solid_fraction = q.temperature, q.solid_fraction
    assert kou.value(pool, ()) != v1
