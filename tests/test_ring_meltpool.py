import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from lpbf_map import Material, ProcessParameters, MeltPool, RingMeltPool
from lpbf_map.meltpool import _calculate_eagar_tsai_temperature_at_point as et


@pytest.fixture(scope="module")
def mat():
    return Material.from_library("Ti64")


def _mat_dict(m):
    return {k: float(getattr(m, k)) for k in
            ('absorptivity', 'thermal_conductivity', 'thermal_diffusivity', 'melting_temperature')}


def test_zero_radius_matches_gaussian_eagar_tsai(mat):
    pp = ProcessParameters(laser_power=250.0, scan_speed=1.0, beam_radius=50e-6)
    ring = RingMeltPool(mat, pp, ring_radius=0.0)
    for x, y, z in [(-80e-6, 10e-6, -15e-6), (20e-6, 0.0, 0.0), (-300e-6, 30e-6, -40e-6)]:
        ref = et(x, y, z, 250.0, 1.0, 50e-6, _mat_dict(mat), 298.0)
        assert float(ring.temperature_field(x, y, z)) == pytest.approx(ref, rel=1e-5)


def test_zero_radius_dimensions_match_gaussian(mat):
    pp = ProcessParameters(laser_power=250.0, scan_speed=1.0, beam_radius=50e-6)
    gauss, ring = MeltPool(mat, pp), RingMeltPool(mat, pp, ring_radius=0.0)
    assert ring.length == pytest.approx(float(gauss.length), rel=5e-3)
    assert ring.width == pytest.approx(float(gauss.width), rel=5e-3)
    assert ring.depth == pytest.approx(float(gauss.depth), rel=5e-3)


def test_field_symmetric_in_y(mat):
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    ring = RingMeltPool(mat, pp, ring_radius=100e-6)
    assert float(ring.temperature_field(-1e-4, 5e-5, -1e-5)) == float(ring.temperature_field(-1e-4, -5e-5, -1e-5))


def test_ring_is_cooler_at_centre_than_on_the_ring(mat):
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=30e-6)
    ring = RingMeltPool(mat, pp, ring_radius=150e-6)
    assert float(ring.temperature_field(0.0, 0.0, 0.0)) < float(ring.temperature_field(0.0, 150e-6, 0.0))


def test_dimensions_and_no_melt(mat):
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    d = RingMeltPool(mat, pp, ring_radius=100e-6).dimensions
    assert d.length > 0 and d.width > 0 and d.depth > 0
    assert d.center_depth <= d.depth
    cold = ProcessParameters(laser_power=100.0, scan_speed=1.0, beam_radius=40e-6)
    assert RingMeltPool(mat, cold, ring_radius=100e-6).dimensions.as_tuple() == (0.0, 0.0, 0.0)


def test_centre_spot_adds_heat_at_centre(mat):
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=30e-6)
    plain = RingMeltPool(mat, pp, ring_radius=150e-6)
    spot = RingMeltPool(mat, pp, ring_radius=150e-6, center_power_fraction=0.3)
    assert float(spot.temperature_field(0.0, 0.0, 0.0)) > float(plain.temperature_field(0.0, 0.0, 0.0))


def test_rejects_grids_and_bad_inputs(mat):
    grid = ProcessParameters(laser_power=np.array([200.0, 300.0]), scan_speed=1.0, beam_radius=40e-6)
    with pytest.raises(ValueError):
        RingMeltPool(mat, grid, ring_radius=1e-4)
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    with pytest.raises(ValueError):
        RingMeltPool(mat, pp, ring_radius=-1e-6)
    with pytest.raises(ValueError):
        RingMeltPool(mat, pp, ring_radius=1e-4, center_power_fraction=1.0)


@pytest.mark.parametrize("power", [300.0, 100.0])  # melting and non-melting
def test_top_and_side_views_render(mat, power, tmp_path):
    import matplotlib.pyplot as plt
    pp = ProcessParameters(laser_power=power, scan_speed=1.0, beam_radius=40e-6)
    ring = RingMeltPool(mat, pp, ring_radius=100e-6, center_power_fraction=0.2)
    for fn in (ring.plot_top_view, ring.plot_side_view):
        fig, ax = fn(save_path=str(tmp_path / "v.png"), resolution=40)
        assert (tmp_path / "v.png").exists()
        plt.close(fig)
    with pytest.raises(ValueError):
        from lpbf_map.ring_meltpool_plots import plot_ring_views
        plot_ring_views(ring, view_type="front")


from lpbf_map.ring_meltpool import _find_flanks


def test_find_flanks_shapes():
    y = np.linspace(-1, 1, 401)
    u = np.clip(1 - y**2, 0, None)                                  # U: one lobe across the pool
    assert len(_find_flanks(y, u)) == 1
    w = np.exp(-((y - 0.5) / 0.15) ** 2) + np.exp(-((y + 0.5) / 0.15) ** 2)  # deep valley: two lobes
    fl = _find_flanks(y, w)
    assert len(fl) == 2 and fl[0].y_center == pytest.approx(-0.5, abs=0.01)
    split = np.where(np.abs(np.abs(y) - 0.5) < 0.2, 1.0, 0.0)       # separate tracks: lobe = melted extent
    fl = _find_flanks(y, split)
    assert len(fl) == 2 and fl[1].width == pytest.approx(0.4, abs=0.02)


def test_overlap_depth_limits(mat):
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    ring = RingMeltPool(mat, pp, ring_radius=100e-6)
    assert ring.overlap_depth(1e-6) == pytest.approx(ring.depth, rel=0.02)   # tiny hatch: full depth
    assert ring.overlap_depth(10 * ring.width) == 0.0                         # no overlap: gap between tracks


def test_defect_indicators(mat):
    ok = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6,
                           hatch_spacing=120e-6, layer_thickness=40e-6)
    ind = RingMeltPool(mat, ok, ring_radius=100e-6).defect_indicators()
    assert ind['lack_of_fusion'] is False and ind['keyhole'] is False and ind['balling'] is False
    hot = ProcessParameters(laser_power=600.0, scan_speed=0.4, beam_radius=40e-6)
    ind = RingMeltPool(mat, hot, ring_radius=150e-6).defect_indicators()
    assert ind['keyhole'] is True and ind['lack_of_fusion'] is None          # no hatch/layer given
    cold = ProcessParameters(laser_power=100.0, scan_speed=1.0, beam_radius=40e-6)
    assert RingMeltPool(mat, cold, ring_radius=100e-6).defect_indicators()['lack_of_fusion'] is True


def test_cross_section_renders(mat, tmp_path):
    import matplotlib.pyplot as plt
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    fig, _ = RingMeltPool(mat, pp, ring_radius=100e-6).plot_cross_section(
        save_path=str(tmp_path / "xs.png"), resolution=40, hatch_spacing=150e-6, layer_thickness=40e-6)
    assert (tmp_path / "xs.png").exists()
    plt.close(fig)


def test_solidification_matches_gaussian_at_zero_radius(mat):
    pp = ProcessParameters(laser_power=250.0, scan_speed=1.0, beam_radius=50e-6)
    fg = MeltPool(mat, pp).solidification_front('transverse', resolution=30)
    fr = RingMeltPool(mat, pp, ring_radius=0.0).solidification_front('transverse', resolution=30)
    m = fg['melted'] & fr['melted']
    assert m.sum() > 50
    for k in ('temperature_gradient', 'solidification_rate', 'cooling_rate'):
        a, b = fg[k][m], fr[k][m]
        assert np.nanmedian(np.abs(a - b) / np.abs(a)) < 1e-2


def test_ring_solidification_plots(mat, tmp_path):
    import matplotlib.pyplot as plt
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    ring = RingMeltPool(mat, pp, ring_radius=100e-6, solidification_resolution=20)
    s = ring.solidification_summary
    assert s['G_mean'] > 0 and 0 < s['R_mean'] <= 1.0
    assert ring.cooling_rate == s['cooling_rate_mean'] and ring.temperature_gradient == s['G_mean']
    front = ring.solidification_front('transverse', resolution=20)
    assert isinstance(front, dict) and front['melted'].any()
    for fn in (ring.plot_solidification_fields, ring.plot_gr_map):
        fig, _ = fn(resolution=24, save_path=str(tmp_path / "s.png"))
        plt.close(fig)
    fig, _ = ring.plot_microstructure(resolution=60, save_path=str(tmp_path / "m.png"))
    plt.close(fig)


def test_ring_printability_map(mat, tmp_path):
    import matplotlib.pyplot as plt
    from lpbf_map import RingPrintabilityMap
    rpm = RingPrintabilityMap(mat, ring_radius=150e-6, laser_power=[150.0, 400.0, 700.0], scan_speed=[0.3, 1.0, 2.0],
                              beam_radius=40e-6, hatch_spacing=150e-6, layer_thickness=40e-6).evaluate(n_jobs=1)
    assert rpm.defect_map.shape == (3, 3)
    assert rpm.defect_map[0, 2] == 2          # 150 W, 2 m/s: lack of fusion
    assert rpm.defect_map[2, 0] == 3          # 700 W, 0.3 m/s: keyhole proxy
    for fig, _ in (rpm.plot_map(), rpm.plot_individual_defects(), rpm.plot_indicator('depth')):
        plt.close(fig)
    assert 'G_mean' not in rpm.results        # solidification is lazy
    fig, _ = rpm.plot_indicator('cooling_rate_mean')
    plt.close(fig)
    assert rpm.results_for('G_mean').shape == (3, 3)
    with pytest.raises(KeyError):
        rpm.plot_indicator('not_a_quantity')


# ---------------------------------------------------------------- temperature-dependent properties
def _ti64_table():
    return Material.from_dict({
        "thermal_conductivity": {"temperature": [298, 1000, 1877], "value": [6.7, 17.5, 28.0]},
        "specific_heat": {"temperature": [298, 1877], "value": [546, 800]},
        "density": 4420, "melting_temperature": 1877, "boiling_temperature": 3560, "absorptivity": 0.6,
    }, name="Ti-6Al-4V (T-dependent)")


def test_temperature_dependent_material_is_resolved():
    mat = _ti64_table()
    pp = ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6)
    ring = RingMeltPool(mat, pp, ring_radius=100e-6)
    assert ring.source_material is mat
    assert not ring.material.is_temperature_dependent
    const = RingMeltPool(mat.resolve(298.0), pp, ring_radius=100e-6)
    assert ring.width == pytest.approx(const.width, rel=1e-9)
    assert ring.depth == pytest.approx(const.depth, rel=1e-9)


def test_temperature_dependent_zero_radius_matches_meltpool():
    mat = _ti64_table()
    pp = ProcessParameters(laser_power=250.0, scan_speed=1.0, beam_radius=50e-6)
    g, r = MeltPool(mat, pp), RingMeltPool(mat, pp, ring_radius=0.0)
    for x, y, z in [(-80e-6, 10e-6, -15e-6), (20e-6, 0.0, 0.0)]:
        ref = et(x, y, z, 250.0, 1.0, 50e-6, _mat_dict(g.material), 298.0)
        assert float(r.temperature_field(x, y, z)) == pytest.approx(ref, rel=1e-5)


def test_preheat_changes_effective_properties_and_pool():
    mat = _ti64_table()
    cold = RingMeltPool(mat, ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6,
                                               ambient_temperature=298.0), ring_radius=100e-6)
    hot = RingMeltPool(mat, ProcessParameters(laser_power=300.0, scan_speed=1.0, beam_radius=40e-6,
                                              ambient_temperature=773.0), ring_radius=100e-6)
    assert float(hot.material.thermal_conductivity) > float(cold.material.thermal_conductivity)
    assert hot.width > cold.width


def test_plot_styles(mat):
    import matplotlib.pyplot as plt
    from lpbf_map import RingPrintabilityMap
    rpm = RingPrintabilityMap(mat, ring_radius=150e-6, laser_power=[150.0, 400.0, 700.0], scan_speed=[0.3, 1.0, 2.0],
                              beam_radius=40e-6, hatch_spacing=150e-6, layer_thickness=40e-6,
                              plot_style='voxel').evaluate(n_jobs=1)
    for fig, _ in (rpm.plot_map(), rpm.plot_individual_defects(), rpm.plot_indicator('depth'),
                   rpm.plot_map(style='smooth')):
        plt.close(fig)
    with pytest.raises(ValueError):
        rpm.plot_map(style='blocky')
