import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from lpbf_map import Material, ProcessParameters, MeltPool
from lpbf_map.heat_accumulation import ScanStrategy, ThermalHistory
from lpbf_map.solidification import _eagar_tsai_field

MAT = Material.from_library("Ti64")
PARAMS = ProcessParameters(laser_power=250, scan_speed=1.0, beam_radius=50e-6,
                           hatch_spacing=100e-6, layer_thickness=30e-6)


def test_line_source_matches_eagar_tsai_far_behind_beam():
    # A point far behind the beam on a long track sees the past track as a line source.
    md = {k: float(getattr(MAT, k)) for k in ['absorptivity', 'thermal_conductivity', 'thermal_diffusivity']}
    tau, r = 2e-3, 100e-6
    et = float(_eagar_tsai_field(-1.0 * tau, r, 0.0, 250, 1.0, 50e-6, md, 0.0))
    k, a = md['thermal_conductivity'], md['thermal_diffusivity']
    line = (md['absorptivity'] * 250 / 1.0) / (2 * np.pi * k * tau) * np.exp(-r ** 2 / (4 * a * tau))
    assert np.isclose(et, line, rtol=0.05)


def test_contributions_vanish_far_away_and_long_after():
    far = ProcessParameters(250, 1.0, 50e-6, hatch_spacing=5e-3, layer_thickness=30e-6)
    h = ThermalHistory(MAT, far, ScanStrategy(track_length=50e-3, jump_time=1.0))
    assert h.track_rise < 1.0
    h = ThermalHistory(MAT, PARAMS, ScanStrategy(interlayer_time=1e6, layers_before=5, tracks_before=0))
    assert h.layer_rise < 1e-3


def test_trends_with_hatch_interlayer_and_rescans():
    hatch = np.array([60e-6, 120e-6])
    p = ProcessParameters(250, 1.0, 50e-6, hatch_spacing=hatch, layer_thickness=30e-6)
    s = ScanStrategy(track_length=2e-3, interlayer_time=5.0, layers_before=100)
    T = ThermalHistory(MAT, p, s).effective_ambient_temperature
    assert T[0] > T[1]                                          # tighter hatch → hotter
    hot = ThermalHistory(MAT, PARAMS, ScanStrategy(interlayer_time=2.0, layers_before=100)).layer_rise
    cool = ThermalHistory(MAT, PARAMS, ScanStrategy(interlayer_time=20.0, layers_before=100)).layer_rise
    assert hot > cool                                           # shorter interlayer time → hotter
    once = ThermalHistory(MAT, PARAMS, ScanStrategy()).preheat
    twice = ThermalHistory(MAT, PARAMS, ScanStrategy(rescan_count=1)).preheat
    assert twice > once                                         # rescans add heat


def test_baseplate_sink_bounds_tall_parts():
    def rise(n, sink):
        s = ScanStrategy(interlayer_time=5.0, layers_before=n, tracks_before=0, baseplate_sink=sink)
        return float(ThermalHistory(MAT, PARAMS, s).layer_rise)
    assert rise(400, True) < rise(400, False)


def test_apply_feeds_meltpool_and_broadcasts_strategy_sweep():
    s = ScanStrategy(interlayer_time=np.array([2.0, 20.0]), layers_before=100)
    hist = ThermalHistory(MAT, PARAMS, s)
    hot = hist.apply()
    assert hot.shape == (2,)
    assert np.all(hot.ambient_temperature > 298.0)
    pool = MeltPool(MAT, hot)
    assert pool.depth[0] > pool.depth[1]                        # hotter part → deeper pool


def test_validation_and_plots():
    with pytest.raises(ValueError):
        ScanStrategy(scan_pattern='spiral')
    with pytest.raises(ValueError):
        ThermalHistory(MAT, ProcessParameters(250, 1.0, 50e-6), ScanStrategy()).preheat
    ThermalHistory(MAT, PARAMS, ScanStrategy(interlayer_time=5.0)).plot_preheat_curve(n_layers=20)
    P, H = np.meshgrid([150.0, 300.0], [80e-6, 140e-6])
    grid = ProcessParameters(P, 1.0, 50e-6, hatch_spacing=H, layer_thickness=30e-6)
    ThermalHistory(MAT, grid, ScanStrategy(interlayer_time=5.0, layers_before=50)).plot_map(
        'laser_power', 'hatch_spacing')


def test_fields_reproduce_the_preheat_and_plot():
    s = ScanStrategy(track_length=2e-3, tracks_before=8, interlayer_time=2.0, layers_before=150,
                     evaluation_position=0.6)
    h = ThermalHistory(MAT, PARAMS, s)
    T_eff = 298.0 + float(h.preheat)
    assert float(h.temperature_field(0.0, 0.0)) == pytest.approx(T_eff)
    surf = h.surface_field(0.6 * 2e-3, 0.0, beam_position=0.6 * 2e-3, include_beam=False)
    assert float(surf) == pytest.approx(T_eff)
    # deeper and farther from the tracks is cooler
    assert h.temperature_field(0.0, -300e-6) < h.temperature_field(0.0, 0.0)
    h.plot_scan_snapshot(beam_fraction=0.6, tracks_shown=4)
    h.plot_temperature_field(track_counts=(1, 4))
    h.plot_build_history(n_layers=40)


def test_layer_losses():
    kw = dict(track_length=2e-3, tracks_before=0, interlayer_time=5.0, layers_before=150)
    base = float(ThermalHistory(MAT, PARAMS, ScanStrategy(**kw)).layer_rise)
    tiny = float(ThermalHistory(MAT, PARAMS, ScanStrategy(**kw, top_heat_transfer=1e-9)).layer_rise)
    top = float(ThermalHistory(MAT, PARAMS, ScanStrategy(**kw, top_heat_transfer=200)).layer_rise)
    side = float(ThermalHistory(MAT, PARAMS, ScanStrategy(**kw, side_heat_transfer=50, section_area=1e-4,
                                                          section_perimeter=0.04)).layer_rise)
    assert tiny == pytest.approx(base, rel=1e-6)
    assert top < base and side < base
    with pytest.raises(ValueError):
        ScanStrategy(**kw, side_heat_transfer=10)


def test_interlayer_time_from_recoat_and_exposure():
    h = ThermalHistory(MAT, PARAMS, ScanStrategy(layers_before=10))
    assert float(h.interlayer_time) == pytest.approx(20.0)                       # default guess
    s = ScanStrategy(recoat_time=8.0, scanned_area=1e-3, layers_before=10)
    expected = 8.0 + 1e-3 / (PARAMS.scan_speed * PARAMS.hatch_spacing)
    assert float(ThermalHistory(MAT, PARAMS, s).interlayer_time) == pytest.approx(expected)
    s = ScanStrategy(recoat_time=8.0, layer_exposure_time=4.0, interlayer_time=30.0, layers_before=10)
    assert float(ThermalHistory(MAT, PARAMS, s).interlayer_time) == 30.0       # explicit value wins
    assert float(ThermalHistory(MAT, PARAMS, ScanStrategy(recoat_time=8.0, layer_exposure_time=4.0,
                                                          layers_before=10)).interlayer_time) == 12.0
