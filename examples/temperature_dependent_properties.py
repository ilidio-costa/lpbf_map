"""Ti-6Al-4V with temperature-dependent properties vs the constant database values.
Room- and high-temperature points below are typical literature magnitudes (illustrative) —
replace them with the values from your own property evaluation. Run from the repository root."""
import sys; sys.path.insert(0, 'src')  # run from the repository root
import matplotlib; matplotlib.use('Agg')
import numpy as np
from lpbf_map import Material, TemperatureTable, ProcessParameters, MeltPool

const = Material.from_library("Ti64")                       # constants: rho 4250, cp 745, k 38
dyn = Material.from_dict({
    "density":              {"temperature": [298, 1877], "value": [4420, 4000]},
    "specific_heat":        {"temperature": [298, 1877], "value": [546, 800]},
    "thermal_conductivity": {"temperature": [298, 1000, 1877], "value": [6.7, 17.5, 28.0]},
    "melting_temperature": 1877, "boiling_temperature": 3560, "absorptivity": 0.60,
}, name="Ti-6Al-4V")

T0 = np.array([298.0, 373.0, 473.0])
dyn.plot_properties(ambient_temperature=T0, save_path='examples/plots/ti64_temperature_dependent_properties.png')
params = ProcessParameters(laser_power=250, scan_speed=1.0, beam_radius=50e-6, ambient_temperature=T0)
p_const, p_dyn = MeltPool(const, params), MeltPool(dyn, params)
print(" T0 [K] | k_eff  cp_eff  rho_eff | depth const / dyn [um] | width const / dyn [um]")
for i, t in enumerate(T0):
    r = p_dyn.material
    print(f" {t:6.0f} | {r.thermal_conductivity[i]:5.1f}  {r.specific_heat[i]:6.0f}  {r.density[i]:6.0f} | "
          f"{p_const.depth[i]*1e6:6.1f} / {p_dyn.depth[i]*1e6:6.1f}        | {p_const.width[i]*1e6:6.1f} / {p_dyn.width[i]*1e6:6.1f}")
