"""Ti-6Al-4V article case (Bustillos et al.): identical inputs before/after. Usage: python ti64_maps.py <src_dir> <out_prefix>"""
import sys, json
sys.path.insert(0, sys.argv[1])
import matplotlib; matplotlib.use('Agg')
import numpy as np, matplotlib.pyplot as plt
from lpbf_map import Material, ProcessParameters, MeltPool, PrintabilitySpace
from lpbf_map.defects import (DefectSuite, BallingPlateauRayleighCriterion, BallingYadroitsevCriterion,
    LackOfFusionDepthRatioCriterion, LackOfFusionCriterion, KeyholeCriterion, KeyholeKingCriterion,
    KeyholeGanCriterion, KeyholeGeometricCriterion)
out = sys.argv[2]
mat = Material.from_library("Ti64")
mat.absorptivity = np.asarray(0.60)
P, V = np.meshgrid(np.linspace(100, 350, 30), np.linspace(0.5, 1.5, 30), indexing='ij')
params = ProcessParameters(laser_power=P, scan_speed=V, beam_radius=50e-6, hatch_spacing=50e-6,
                           layer_thickness=50e-6, ambient_temperature=373.0)
pool = MeltPool(mat, params)
crit = {'ball01 Plateau-Rayleigh L/W≥2.3': BallingPlateauRayleighCriterion(),
        'ball02 Yadroitsev': BallingYadroitsevCriterion(),
        'lof01 depth D≤t': LackOfFusionDepthRatioCriterion(threshold=1.0),
        'lof04 geometric overlap': LackOfFusionCriterion(),
        'key06 W/D<2.3': KeyholeCriterion(threshold=2.3),
        'King normalised enthalpy': KeyholeKingCriterion(),
        'Gan Ke>6': KeyholeGanCriterion(),
        'geometric keyhole (D/a)': KeyholeGeometricCriterion()}
maps, frac = {}, {}
for name, c in crit.items():
    M = np.array([[c.check(pool, (i, j)) for j in range(P.shape[1])] for i in range(P.shape[0])], float)
    maps[name] = M; frac[name] = float(M.mean())
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
for ax, (name, M) in zip(axes.ravel(), maps.items()):
    ax.contourf(V, P, M, levels=[-0.5, 0.5, 1.5], colors=['#e8e8e8', '#84206b'])
    ax.set_title(f"{name}\nflagged {100*frac[name]:.0f}%", fontsize=10)
for ax in axes[-1]: ax.set_xlabel('Scan speed (m/s)')
for ax in axes[:, 0]: ax.set_ylabel('Laser power (W)')
fig.suptitle(f'Ti-6Al-4V individual criteria ({out})', fontsize=14); plt.tight_layout()
plt.savefig(f'{out}_individual.png', dpi=150)
suite = DefectSuite()
suite.add(1, BallingPlateauRayleighCriterion()); suite.add(2, LackOfFusionCriterion()); suite.add(3, KeyholeCriterion(threshold=2.3))
space = PrintabilitySpace(pool, suite); space.evaluate()
space.plot_2d('scan_speed', 'laser_power', save_path=f'{out}_composite.png')
comp = {space.defect_labels[k]: float((space.defect_map == k).mean()) for k in space.defect_labels}
L, W, D = (np.asarray(a) for a in pool.dimensions)
json.dump({'individual': frac, 'composite': comp, 'depth_um_range': [float(D.min()*1e6), float(D.max()*1e6)]},
          open(f'{out}_summary.json', 'w'), indent=1)
print(json.dumps({'individual': frac, 'composite': comp}, indent=1))
