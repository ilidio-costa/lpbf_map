import numpy as np
import matplotlib
matplotlib.use("Agg")

from lpbf_map import Material, ProcessParameters, MeltPool
from lpbf_map.meltpool import _calculate_eagar_tsai_temperature_at_point
from lpbf_map.solidification import (
    _eagar_tsai_field, equiaxed_fraction, cet_boundary_gradient, FULLY_EQUIAXED_FRACTION,
)

MAT = Material.from_library("Ti64")
MAT_DICT = {k: float(getattr(MAT, k)) for k in
            ['density', 'specific_heat', 'thermal_conductivity', 'melting_temperature',
             'boiling_temperature', 'absorptivity', 'thermal_diffusivity']}


def test_vectorised_field_matches_scalar_solver_and_gradient():
    point = (-1e-4, 2e-5, -3e-5)
    T, gx, gy, gz = _eagar_tsai_field(*point, 250, 1.0, 50e-6, MAT_DICT, 298, with_gradient=True)
    T_ref = _calculate_eagar_tsai_temperature_at_point(*point, 250, 1.0, 50e-6, MAT_DICT, 298)
    assert np.isclose(T, T_ref, rtol=1e-10)

    h = 1e-8
    def fd(axis):
        p1, p2 = list(point), list(point)
        p1[axis] += h
        p2[axis] -= h
        return (_calculate_eagar_tsai_temperature_at_point(*p1, 250, 1.0, 50e-6, MAT_DICT, 298)
                - _calculate_eagar_tsai_temperature_at_point(*p2, 250, 1.0, 50e-6, MAT_DICT, 298)) / (2 * h)
    for g, axis in zip((gx, gy, gz), range(3)):
        assert np.isclose(g, fd(axis), rtol=1e-4)


def test_centreline_solidification_trends():
    pool = MeltPool(MAT, ProcessParameters(250, 1.0, 50e-6))
    f = pool.solidification_front('longitudinal')
    G, R = f['temperature_gradient'][f['melted']], f['solidification_rate'][f['melted']]
    # R rises from ~0 at the pool bottom to the scan speed at the surface; G falls.
    assert R[0] < 0.1 and R[-1] > 0.95
    assert G[0] > G[-1]
    assert np.all((R >= 0) & (R <= 1.0 + 1e-12))
    # Typical L-PBF cooling rates: 1e5 – 1e8 K/s
    assert 1e5 < np.nanmean(f['cooling_rate']) < 1e8


def test_transverse_field_symmetry():
    pool = MeltPool(MAT, ProcessParameters(250, 1.0, 50e-6))
    f = pool.solidification_front('transverse', resolution=30)
    assert np.allclose(np.nan_to_num(f['temperature_gradient']), np.nan_to_num(f['temperature_gradient'][:, ::-1]))
    assert f['melted'].any()


def test_cet_inversion_roundtrip():
    a, n, n0 = 1.25e6, 3.4, 2e15
    R = np.array([0.01, 0.1, 1.0])
    G = cet_boundary_gradient(R, FULLY_EQUIAXED_FRACTION, a, n, n0)
    assert np.allclose(equiaxed_fraction(G, R, a, n, n0), FULLY_EQUIAXED_FRACTION)


def test_grid_summary_and_plots():
    P, V = np.meshgrid([150.0, 300.0], [0.8, 1.5])
    pool = MeltPool(MAT, ProcessParameters(P, V, 50e-6))
    s = pool.solidification_summary
    assert s['cooling_rate_mean'].shape == (2, 2)
    # Faster scanning → higher cooling rate at fixed power.
    assert s['cooling_rate_mean'][1, 0] > s['cooling_rate_mean'][0, 0]
    pool.plot_solidification_map('G_mean', 'laser_power', 'scan_speed')
    pool.plot_microstructure('longitudinal', idx=(0, 1), resolution=40)
    assert pool.cooling_rate.shape == (2, 2) and np.allclose(pool.cooling_rate, s['cooling_rate_mean'], equal_nan=True)


def test_material_loads_optional_microstructure_constants():
    m = Material.from_dict({**MAT_DICT, 'cet_coefficient': 1e6, 'cet_exponent': 3.0,
                            'nucleation_density': 1e15})
    pool = MeltPool(m, ProcessParameters(250, 1.0, 50e-6))
    f = pool.solidification_front('longitudinal')
    assert f['equiaxed_fraction'] is not None and f['morphology'] is not None
