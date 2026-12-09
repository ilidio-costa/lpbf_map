"""NiTi printability: laser power x scan speed x beam diameter, with hot-cracking criteria in the suite.
Run from the repository root."""
import sys, warnings; sys.path.insert(0, 'src')  # run from the repository root
import matplotlib; matplotlib.use('Agg')
import numpy as np, matplotlib.pyplot as plt, matplotlib.patches as mp
from scipy.ndimage import gaussian_filter
from lpbf_map import Material, ProcessParameters, MeltPool, PrintabilitySpace
from lpbf_map.defects import (DefectSuite, BallingPlateauRayleighCriterion, LackOfFusionDepthRatioCriterion,
                              KeyholeCriterion, FreezingRangeCriterion, KouIndexCriterion)
from lpbf_map.printability_plots import DEFECT_COLORS

mat = Material.from_library("NiTi_Sheikh")
d_beam = np.array([50, 80, 110, 140]) * 1e-6                     # beam diameters
P = np.linspace(50, 300, 22)[:, None, None]
V = np.linspace(0.2, 1.5, 22)[None, :, None]
params = ProcessParameters(laser_power=P, scan_speed=V, beam_radius=(d_beam / 2)[None, None, :],
                           hatch_spacing=80e-6, layer_thickness=30e-6)
suite = DefectSuite()
suite.add(1, BallingPlateauRayleighCriterion())
suite.add(2, LackOfFusionDepthRatioCriterion(threshold=1.0))
suite.add(3, KeyholeCriterion(threshold=2.3))
suite.add(4, FreezingRangeCriterion(threshold=100.0))           # hot cracking (needs T_L/T_S or a Scheil path)
suite.add(5, KouIndexCriterion(threshold=5000.0))               # hot cracking (needs a Scheil path)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    space = PrintabilitySpace(MeltPool(mat, params), suite); space.evaluate()
    for x in {str(i.message) for i in w}: print('note:', x)
D, labels = space.defect_map, space.defect_labels
for k, d in enumerate(d_beam):
    print(f"d = {d*1e6:.0f} um:", {labels[u]: f"{100*(D[:, :, k]==u).mean():.0f}%" for u in labels if (D[:, :, k]==u).any()})

fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(projection='3d')
Vg, Pg = np.meshgrid(V.ravel(), P.ravel())
for k in range(len(d_beam)):
    cols = np.empty(D[:, :, k].shape, dtype=object)
    for u in labels:
        cols[D[:, :, k] == u] = DEFECT_COLORS.get(u, '#3a7bd5')
    ax.plot_surface(Vg, np.full_like(Vg, d_beam[k] * 1e6), Pg, facecolors=cols, shade=False, alpha=0.85,
                    rstride=1, cstride=1, linewidth=0)
ax.set_xlabel('Scan speed (m/s)'); ax.set_ylabel('Beam diameter (µm)'); ax.set_zlabel('Laser power (W)')
ax.set_yticks(d_beam * 1e6); ax.view_init(elev=18, azim=-58)
present = sorted(set(np.unique(D)))
ax.legend(handles=[mp.Patch(color=DEFECT_COLORS.get(u, '#3a7bd5'), label=labels[u]) for u in present],
          loc='upper left', bbox_to_anchor=(0.0, 0.95), frameon=False)
ax.set_title('NiTi printability: power × speed × beam diameter', fontsize=13)
plt.tight_layout(); plt.savefig('examples/plots/niti_printability_3d_beam.png', dpi=200)

fig, axes = plt.subplots(1, len(d_beam), figsize=(5 * len(d_beam), 5), sharey=True)
for ax, k in zip(axes, range(len(d_beam))):
    for u in present:
        m = (D[:, :, k] == u).astype(float)
        if m.any():
            ax.contourf(V.ravel(), P.ravel(), gaussian_filter(m, 0.8), levels=[0.5, 2], colors=[DEFECT_COLORS.get(u, '#3a7bd5')])
    ax.set_title(f'beam diameter {d_beam[k]*1e6:.0f} µm\nsafe {100*(D[:, :, k]==0).mean():.0f}%')
    ax.set_xlabel('Scan speed (m/s)')
axes[0].set_ylabel('Laser power (W)')
fig.legend(handles=[mp.Patch(color=DEFECT_COLORS.get(u, '#3a7bd5'), label=labels[u]) for u in present],
           loc='lower center', ncol=len(present), frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig('examples/plots/niti_printability_slices_beam.png', dpi=170)
