import json
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from lpbf_map import Material, TemperatureTable, ProcessParameters, MeltPool, ScanStrategy, ThermalHistory

BASE = dict(density=4250, specific_heat=745, thermal_conductivity=38, melting_temperature=1877,
            boiling_temperature=3560, absorptivity=0.6)


def test_table_interpolation_and_exact_mean():
    t = TemperatureTable([300, 1300], [10.0, 30.0])
    assert t(800) == pytest.approx(20.0)
    assert t(100) == 10.0 and t(2000) == 30.0                         # end values held
    assert t.mean(300, 1300) == pytest.approx(20.0)                    # linear: midpoint value
    assert t.mean(1300, 1800) == pytest.approx(30.0)                   # beyond the table: held
    assert t.mean(800, 1800) == pytest.approx((500 * 25 + 500 * 30) / 1000)
    three = TemperatureTable([300, 500, 1300], [10.0, 50.0, 10.0])
    Tq = np.linspace(400, 1200, 200001)
    assert three.mean(400, 1200) == pytest.approx(np.trapezoid(three(Tq), Tq) / 800 if hasattr(np, 'trapezoid')
                                                  else np.trapz(three(Tq), Tq) / 800, rel=1e-6)
    assert np.allclose(three.mean(np.array([400, 600]), 1200), [three.mean(400, 1200), three.mean(600, 1200)])
    with pytest.raises(ValueError):
        TemperatureTable([500, 300], [1, 2])


def test_constant_inputs_unchanged():
    m = Material(name="c", **BASE)
    assert not m.is_temperature_dependent and m.resolve(500) is m
    pool = MeltPool(m, ProcessParameters(250, 1.0, 50e-6))
    assert pool.material is m


def test_flat_table_equals_constant():
    const = Material(name="c", **BASE)
    flat = Material(name="t", **{**BASE, 'thermal_conductivity': {"temperature": [298, 1877], "value": [38, 38]}})
    p = ProcessParameters(250, 1.0, 50e-6)
    assert np.allclose(MeltPool(const, p).dimensions, MeltPool(flat, p).dimensions)


def test_effective_values_follow_preheat_and_rules():
    k = TemperatureTable([298, 1877], [7.0, 30.0])
    m = Material(name="t", **{**BASE, 'thermal_conductivity': k})
    for T0 in (298.0, 600.0):
        assert m.effective_value('thermal_conductivity', T0) == pytest.approx((k(T0) + 30.0) / 2)
    r = m.resolve(600.0)
    assert float(r.thermal_diffusivity) == pytest.approx(float(r.thermal_conductivity) / (4250 * 745))
    assert Material(name="a", property_evaluation='ambient', **{**BASE, 'thermal_conductivity': k}
                    ).effective_value('thermal_conductivity', 600) == pytest.approx(k(600))
    assert Material(name="b", property_evaluation='melting', **{**BASE, 'thermal_conductivity': k}
                    ).effective_value('thermal_conductivity', 600) == pytest.approx(30.0)
    assert Material(name="c", property_evaluation=1000.0, **{**BASE, 'thermal_conductivity': k}
                    ).effective_value('thermal_conductivity', 600) == pytest.approx(k(1000))
    with pytest.raises(ValueError):
        Material(name="d", property_evaluation='median', **BASE)


def test_swept_preheat_gives_pointwise_properties_and_pools():
    m = Material(name="t", **{**BASE, 'thermal_conductivity': {"temperature": [298, 1877], "value": [7, 30]},
                              'specific_heat': {"temperature": [298, 1877], "value": [550, 800]}})
    T0 = np.array([298.0, 473.0, 673.0])
    pool = MeltPool(m, ProcessParameters(250, 1.0, 50e-6, ambient_temperature=T0))
    assert pool.material.thermal_conductivity.shape == (3,)
    assert np.all(np.diff(pool.material.thermal_conductivity) > 0)
    assert np.all(np.diff(pool.depth) > 0)                             # hotter start → deeper pool
    assert pool.source_material is m
    hist = ThermalHistory(m, ProcessParameters(250, 1.0, 50e-6, hatch_spacing=100e-6, layer_thickness=30e-6),
                          ScanStrategy(interlayer_time=5.0, layers_before=50))
    assert np.isfinite(hist.effective_ambient_temperature)


def test_json_and_resistivity_table(tmp_path):
    data = {**BASE, 'name': 'Tj', 'electrical_resistivity': {"temperature": [298, 1877], "value": [1.7e-6, 1.9e-6]},
            'thermal_conductivity': {"temperature": [298, 1000, 1877], "value": [7, 18, 30]}}
    m = Material.from_dict(data, name='Tj')
    assert isinstance(m.thermal_conductivity, TemperatureTable)
    m.calculate_absorptivity(1.07e-6)
    assert isinstance(m.absorptivity, TemperatureTable) and m.absorptivity.value.size == 2
    m.plot_properties(ambient_temperature=[298, 473])
