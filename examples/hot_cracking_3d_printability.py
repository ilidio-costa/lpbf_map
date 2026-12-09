import sys; sys.path.insert(0, 'src')  # run from the repository root
import matplotlib; matplotlib.use('Agg')
import numpy as np, matplotlib.pyplot as plt
from lpbf_map import Material, ProcessParameters, MeltPool, PrintabilitySpace
from lpbf_map.defects import (DefectSuite, BallingPlateauRayleighCriterion, LackOfFusionDepthRatioCriterion,
                              KeyholeCriterion, KouIndexCriterion)
from lpbf_map.printability_plots import DEFECT_COLORS
TF, SLOPE, K, TE = 933.47, -3.39, 0.17, 821.2          # Al–Cu binary, typical handbook constants (illustrative)
cu = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 6.0])
base = Material.from_library("Al6061")
data = {k: float(getattr(base, k)) for k in ['density', 'specific_heat', 'thermal_conductivity',
                                              'melting_temperature', 'boiling_temperature']}
data.update(absorptivity=0.40, solvent_melting_temperature=TF, liquidus_temperature=(TF + SLOPE * cu)[None, None, :],
            partition_coefficient=K, eutectic_temperature=TE)
mat = Material.from_dict(data, name="Al-Cu")
P = np.linspace(150, 450, 22)[:, None, None]
V = np.linspace(0.4, 2.0, 22)[None, :, None]
params = ProcessParameters(laser_power=P, scan_speed=V, beam_radius=50e-6, hatch_spacing=100e-6, layer_thickness=30e-6)
suite = DefectSuite()
suite.add(1, BallingPlateauRayleighCriterion()); suite.add(2, LackOfFusionDepthRatioCriterion(threshold=1.0))
suite.add(3, KeyholeCriterion(threshold=2.3)); suite.add(4, KouIndexCriterion(threshold=5000.0))
space = PrintabilitySpace(MeltPool(mat, params), suite); space.evaluate()
D = space.defect_map
kou = [space.melt_pool.material and KouIndexCriterion(1.0).value(space.melt_pool, (0, 0, i)) for i in range(len(cu))]
print('Kou index by Cu:', dict(zip(cu, np.round(kou))))
print('safe % by Cu:', dict(zip(cu, np.round(100 * (D == 0).mean(axis=(0, 1))))))

# 3D: one translucent slice per composition, coloured by predicted defect
from mpl_toolkits.mplot3d import Axes3D  # noqa
fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(projection='3d')
Vg, Pg = np.meshgrid(V.ravel(), P.ravel())
labels = space.defect_labels
for k in range(len(cu)):
    cols = np.empty(D[:, :, k].shape, dtype=object)
    for uid in labels:
        cols[D[:, :, k] == uid] = DEFECT_COLORS[uid]
    ax.plot_surface(Vg, np.full_like(Vg, k), Pg, facecolors=cols, shade=False, alpha=0.85,
                    rstride=1, cstride=1, linewidth=0)
ax.set_yticks(range(len(cu))); ax.set_yticklabels([f'{c:g}' for c in cu])
ax.set_xlabel('Scan speed (m/s)'); ax.set_ylabel('Cu (wt%)'); ax.set_zlabel('Laser power (W)')
ax.view_init(elev=18, azim=-58)
import matplotlib.patches as mp
ax.legend(handles=[mp.Patch(color=DEFECT_COLORS[u], label=labels[u].replace('IndexCriterion', ' index (hot cracking)').replace('KouIndex', 'Kou index (hot cracking)'))
                   for u in sorted(labels)], loc='upper left', bbox_to_anchor=(0.0, 0.95), frameon=False)
ax.set_title('Al–Cu printability with hot cracking: power × speed × copper', fontsize=13)
plt.tight_layout(); plt.savefig('examples/plots/alcu_printability_3d_hot_cracking.png', dpi=200)

# 2D slices for reading values
fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
from scipy.ndimage import gaussian_filter
for ax, k in zip(axes.ravel(), range(len(cu))):
    for uid in sorted(labels):
        m = (D[:, :, k] == uid).astype(float)
        if m.any():
            ax.contourf(V.ravel(), P.ravel(), gaussian_filter(m, 0.8), levels=[0.5, 2], colors=[DEFECT_COLORS[uid]])
    ax.set_title(f'Cu = {cu[k]:g} wt%  (Kou index {kou[k]:.0f} K)\nsafe {100*(D[:, :, k]==0).mean():.0f}%', fontsize=11)
for ax in axes[-1]: ax.set_xlabel('Scan speed (m/s)')
for ax in axes[:, 0]: ax.set_ylabel('Laser power (W)')
fig.legend(handles=[mp.Patch(color=DEFECT_COLORS[u], label=labels[u]) for u in sorted(labels)],
           loc='lower center', ncol=5, frameon=False)
fig.suptitle('Al–Cu printability by copper content (hot cracking = Kou index > 5000 K)', fontsize=14)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig('examples/plots/alcu_printability_slices_hot_cracking.png', dpi=170)
