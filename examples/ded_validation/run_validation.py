"""
Validation of the lpbf_map DED-LB/p module against published single tracks.

Case A — fully specified operating point (absolute, calibration-free test)
    Paulus et al., J. Manuf. Mater. Process. 2023, 7, 86 (doi:10.3390/jmmp7030086): VDM Alloy 780 on 316L,
    3500 W, 612 mm/min, 24 g/min, beam matched to the 4 mm powder focus, 16 mm standoff (ILT SO16 nozzle).
    Measured: width 5.25 mm, height 1.38 mm, dilution 30 %.
    Material: 316L-like properties from Donadello et al. (arXiv:2103.12103, Table 2: rho 8000, c_p 500,
    T_m 1670 K, L_f 300 kJ/kg, A 0.35); k = 25 W/(m·K) assumed (high-temperature mean). The powder alloy
    differs from the substrate; the model has one material, so this is a stated approximation.

Case B — 25-track power × speed grid (trend test + calibrate-then-predict)
    Metals 2021, 11(6), 887 (doi:10.3390/met11060887): Ti-6Al-4V on Ti-6Al-4V, InssTek DED, 200–600 W,
    0.3–1.5 m/min. Reported: fusion-zone width, fusion-zone "length" (read here as depth below the substrate
    surface — the paper does not define it) and deposited height. Beam size and feed rate are NOT reported,
    so absolute prediction is impossible without calibration; the test is (i) whether the uncalibrated model
    reproduces the trends (rank correlation, which does not depend on the unknown scales), and (ii) how well
    a model calibrated on 13 tracks predicts the other 12.

Run from the repository root:  PYTHONPATH=src python examples/ded_validation/run_validation.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from lpbf_map import Material, DEDProcessParameters, DEDMeltPool, DEDCalibrator
from lpbf_map.calibration import MeasurementSet

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
os.makedirs(OUT, exist_ok=True)
results = {}


def pct(pred, meas):
    return 100.0 * (pred - meas) / meas


# =============================================================== Case A: Paulus et al. 2023
def ss316l(k=25.0, A=0.35):
    return Material(name='316L (Donadello)', density=8000, specific_heat=500, thermal_conductivity=k,
                    melting_temperature=1670, boiling_temperature=3090, absorptivity=A, latent_heat_fusion=3.0e5)


meas_A = {'width': 5.25e-3, 'height': 1.38e-3, 'dilution': 0.30}
params_A = dict(laser_power=3500.0, scan_speed=612 / 6e4, beam_radius=2.0e-3, powder_feed_rate=24 / 6e4,
                powder_spot_radius=2.0e-3)
pool = DEDMeltPool(ss316l(), DEDProcessParameters(**params_A))
case_a = {'nominal': {'width_mm': float(pool.width) * 1e3, 'height_mm': pool.track_height * 1e3,
                      'depth_mm': float(pool.depth) * 1e3, 'dilution': pool.dilution,
                      'catchment': pool.catchment_efficiency, 'effective_power_W': pool.effective_power},
          'measured': {'width_mm': 5.25, 'height_mm': 1.38, 'dilution': 0.30}}
case_a['error_pct'] = {'width': pct(case_a['nominal']['width_mm'], 5.25),
                       'height': pct(case_a['nominal']['height_mm'], 1.38),
                       'dilution_points': 100 * (case_a['nominal']['dilution'] - 0.30)}

# One-at-a-time sensitivity of the assumed inputs
sens = []
for label, mat_kw, par_kw in [('k = 20', {'k': 20}, {}), ('k = 30', {'k': 30}, {}),
                              ('A = 0.30', {'A': 0.30}, {}), ('A = 0.40', {'A': 0.40}, {}),
                              ('r_s = 1.5 mm', {}, {'powder_spot_radius': 1.5e-3}),
                              ('r_s = 2.5 mm', {}, {'powder_spot_radius': 2.5e-3}),
                              ('attenuation on (L = 16 mm)', {}, {'interaction_length': 16e-3,
                                                                  'particle_radius': 38e-6,
                                                                  'particle_velocity': 3.0}),
                              ('parabolic bead', {}, {})]:
    pk = {**params_A, **par_kw}
    p = DEDMeltPool(ss316l(**mat_kw), DEDProcessParameters(**pk),
                    bead_profile='parabolic' if label == 'parabolic bead' else 'circular')
    sens.append({'case': label, 'width_mm': float(p.width) * 1e3, 'height_mm': p.track_height * 1e3,
                 'dilution': p.dilution, 'catchment': p.catchment_efficiency})
case_a['sensitivity'] = sens
# Wetting-angle bead model: bead width from the deposited area and a contact angle.
# The measured bead (W 5.25, h 1.38 mm) has a circular-arc contact angle of 2·atan(2h/W) = 55.5°; the
# independent part of the test is the deposited mass (catchment), since the angle comes from the same track.
theta_meas = float(np.degrees(2 * np.arctan(2 * 1.38 / 5.25)))
wet = []
for th in (40.0, 50.0, theta_meas, 60.0, 70.0):
    p = DEDMeltPool(ss316l(), DEDProcessParameters(**params_A, contact_angle=th), bead_width_model='wetting')
    wet.append({'contact_angle_deg': th, 'bead_width_mm': p.bead_width * 1e3, 'fusion_width_mm': float(p.width) * 1e3,
                'height_mm': p.track_height * 1e3, 'depth_mm': float(p.depth) * 1e3, 'dilution': p.dilution,
                'catchment': p.catchment_efficiency, 'area_mm2': p.track_area * 1e6})
case_a['wetting_model'] = {'measured_contact_angle_deg': theta_meas, 'measured_area_mm2_circular': None,
                           'sweep': wet}
from lpbf_map.ded_meltpool import _circular_segment_area
case_a['wetting_model']['measured_area_mm2_circular'] = _circular_segment_area(1.38e-3, 5.25e-3) * 1e6
results['case_A_paulus2023'] = case_a

# ============================================================ Case B: Ti-6Al-4V 25-track grid
raw = np.genfromtxt(os.path.join(HERE, 'ti64_metals2021_tracks.csv'), delimiter=',', names=True)
P = raw['laser_power']
v = raw['scan_speed_m_per_min'] / 60.0
W, D, H = raw['width_mm'] * 1e-3, raw['depth_mm'] * 1e-3, raw['height_mm'] * 1e-3

ti64 = Material.from_library('Ti64')
ti64.latent_heat_fusion = np.asarray(2.86e5)
# Placeholder machine settings (NOT reported by the source): beam & powder spot radius 0.5 mm, 3 g/min.
nominal = {'beam_radius': 0.5e-3, 'powder_spot_radius': 0.5e-3, 'powder_feed_rate': 3.0 / 6e4}

pool_nom = DEDMeltPool(ti64, DEDProcessParameters(laser_power=P, scan_speed=v, **nominal))
pred_nom = {'width': np.asarray(pool_nom.width), 'depth': np.asarray(pool_nom.depth),
            'height': np.asarray(pool_nom.track['track_height'])}
meas_B = {'width': W, 'depth': D, 'height': H}
case_b = {'rank_correlation_uncalibrated': {k: float(spearmanr(pred_nom[k], meas_B[k]).statistic) for k in meas_B}}

# Calibrate on a checkerboard half, predict the other half
train = (np.arange(len(P)) % 2) == 0
test = ~train
data = MeasurementSet({'laser_power': P[train], 'scan_speed': v[train],
                       'width': W[train], 'depth': D[train], 'height': H[train]})
# Main calibration: only the machine settings the paper does not report (beam size, powder-stream size,
# feed rate) plus absorptivity. No model-form correction, so the fitted values stay physically readable.
names = ('absorptivity', 'beam_radius_scale', 'powder_spot_scale', 'powder_feed_scale')
cal = DEDCalibrator(ti64, data, fixed=nominal, parameters=names, relative_noise=0.10,
                    priors={'absorptivity': (0.4, 0.2), 'beam_radius_scale': (1.0, 0.5),
                            'powder_spot_scale': (1.0, 1.0), 'powder_feed_scale': (1.0, 1.0)})
res = cal.fit()
ci = {k: res.credible_interval(k) for k in res.names}
pred_cal = cal.predict_all(res.map_estimate, {'laser_power': P, 'scan_speed': v})


def metrics(pred, mask):
    out = {}
    for k in meas_B:
        e = np.log(pred[k][mask] / meas_B[k][mask])
        out[k] = {'MAPE_pct': float(100 * np.mean(np.abs(pred[k][mask] - meas_B[k][mask]) / meas_B[k][mask])),
                  'RMS_log': float(np.sqrt(np.mean(e ** 2))), 'bias_pct': float(100 * (np.exp(np.mean(e)) - 1))}
    return out


case_b['calibration'] = {'map': res.map_estimate, 'ci95': ci, 'n_train': int(train.sum()), 'n_test': int(test.sum())}
case_b['train_metrics'] = metrics(pred_cal, train)
case_b['test_metrics'] = metrics(pred_cal, test)
melted = pred_nom['width'] > 0
case_b['uncalibrated_no_melt_tracks'] = int((~melted).sum())
case_b['uncalibrated_metrics_melted'] = metrics(pred_nom, melted)
case_b['rank_correlation_calibrated'] = {k: float(spearmanr(pred_cal[k], meas_B[k]).statistic) for k in meas_B}
case_b['calibrated_catchment_range'] = [float(np.min(pred_cal['catchment'])), float(np.max(pred_cal['catchment']))]
# Variant: + effective-conductivity (Marangoni) correction
cal5 = DEDCalibrator(ti64, data, fixed=nominal, parameters=names + ('conductivity_scale',), relative_noise=0.10,
                     priors={'absorptivity': (0.4, 0.2), 'beam_radius_scale': (1.0, 0.5),
                             'powder_spot_scale': (1.0, 1.0), 'powder_feed_scale': (1.0, 1.0),
                             'conductivity_scale': (1.0, 0.7)})
res5 = cal5.fit(start=res.map_estimate)
pred5 = cal5.predict_all(res5.map_estimate, {'laser_power': P, 'scan_speed': v})
case_b['calibration_with_k'] = {'map': res5.map_estimate, 'test_metrics': metrics(pred5, test),
                                'train_metrics': metrics(pred5, train)}
# Wetting-angle bead model on the same split: the contact angle is fitted as one extra physical number.
# FZ width in this dataset is the substrate fusion width, which the wetting model leaves to conduction;
# the bead itself was not measured, so the test is height, depth, fusion width and the fitted angle.
cal_w = DEDCalibrator(ti64, data, fixed={**nominal, 'contact_angle': 60.0},
                      parameters=names + ('contact_angle_scale',), relative_noise=0.10,
                      priors={'absorptivity': (0.4, 0.2), 'beam_radius_scale': (1.0, 0.5),
                              'powder_spot_scale': (1.0, 1.0), 'powder_feed_scale': (1.0, 1.0),
                              'contact_angle_scale': (1.0, 0.5)},
                      bead_width_model='wetting')
res_w = cal_w.fit(start={**res.map_estimate, 'contact_angle_scale': 1.0})
pred_w = cal_w.predict_all(res_w.map_estimate, {'laser_power': P, 'scan_speed': v})
case_b['wetting_model'] = {'map': res_w.map_estimate,
                           'contact_angle_deg': 60.0 * res_w.map_estimate['contact_angle_scale'],
                           'test_metrics': metrics(pred_w, test), 'train_metrics': metrics(pred_w, train),
                           'bead_to_fusion_width_range': [float(np.min(pred_w['bead_width'] / pred_w['width'])),
                                                          float(np.max(pred_w['bead_width'] / pred_w['width']))],
                           'catchment_range': [float(np.min(pred_w['catchment'])), float(np.max(pred_w['catchment']))]}
results['case_B_ti64_metals2021'] = case_b

# ------------------------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, key, lab in zip(axes, ('width', 'height', 'depth'), ('Width', 'Height', 'Depth')):
    m = meas_B[key] * 1e3
    ax.scatter(m[train], pred_cal[key][train] * 1e3, s=22, label='calibration set', color='#4C78A8')
    ax.scatter(m[test], pred_cal[key][test] * 1e3, s=22, marker='s', label='held-out', color='#F58518')
    lim = [0, 1.1 * max(m.max(), pred_cal[key].max() * 1e3)]
    ax.plot(lim, lim, color='0.4', lw=0.8)
    ax.plot(lim, [0, lim[1] * 1.2], color='0.7', lw=0.6, ls='--')
    ax.plot(lim, [0, lim[1] * 0.8], color='0.7', lw=0.6, ls='--')
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f'Measured {lab.lower()} (mm)'); ax.set_ylabel(f'Predicted {lab.lower()} (mm)')
    ax.set_title(f"{lab}: held-out MAPE {case_b['test_metrics'][key]['MAPE_pct']:.0f} %", fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'ti64_parity_calibrated.png'), dpi=180)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
speeds = np.unique(raw['scan_speed_m_per_min'])
colors = plt.cm.viridis(np.linspace(0, 0.9, len(speeds)))
for ax, key, lab in zip(axes, ('width', 'height', 'depth'), ('Width', 'Height', 'Depth')):
    for s, c in zip(speeds, colors):
        sel = raw['scan_speed_m_per_min'] == s
        ax.plot(P[sel], meas_B[key][sel] * 1e3, 'o', color=c, ms=4)
        ax.plot(P[sel], pred_cal[key][sel] * 1e3, '-', color=c, lw=1.2, label=f'{s:.1f} m/min')
    ax.set_xlabel('Laser power (W)'); ax.set_ylabel(f'{lab} (mm)')
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(frameon=False, fontsize=7, title='markers: measured\nlines: calibrated model', title_fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'ti64_trends.png'), dpi=180)

fig, ax = plt.subplots(figsize=(6, 3.6))
labels = ['Width (mm)', 'Height (mm)', 'Dilution (%)']
x = np.arange(3)
meas_vals = [5.25, 1.38, 30]
pred_vals = [case_a['nominal']['width_mm'], case_a['nominal']['height_mm'], 100 * case_a['nominal']['dilution']]
ax.bar(x - 0.18, meas_vals, 0.36, label='Measured (Paulus 2023)', color='0.6')
ax.bar(x + 0.18, pred_vals, 0.36, label='lpbf_map DED, uncalibrated', color='#4C78A8')
ax.set_xticks(x, labels)
ax.legend(frameon=False, fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'paulus_point.png'), dpi=180)

pool.plot_cross_section(save_path=os.path.join(OUT, 'paulus_cross_section.png'))

fig, ax = plt.subplots(figsize=(6, 3.6))
th = [w['contact_angle_deg'] for w in wet]
ax.plot(th, [w['bead_width_mm'] for w in wet], 'o-', color='#4C78A8', label='Bead width, wetting model')
ax.plot(th, [w['height_mm'] for w in wet], 's-', color='#F58518', label='Height, wetting model')
ax.axhline(case_a['nominal']['width_mm'], color='#4C78A8', ls=':', lw=1, label='Width, isotherm model')
ax.axhline(5.25, color='#4C78A8', ls='--', lw=0.8)
ax.axhline(1.38, color='#F58518', ls='--', lw=0.8)
ax.axvline(theta_meas, color='0.5', lw=0.8)
ax.text(theta_meas + 0.5, 2.6, 'measured\nbead angle', fontsize=7, color='0.4')
ax.set_xlabel('Contact angle (deg)'); ax.set_ylabel('mm')
ax.set_title('Case A, wetting model (dashed: measured width and height)', fontsize=9)
ax.legend(frameon=False, fontsize=7, loc='center right')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'paulus_wetting_sweep.png'), dpi=180)

with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2, default=float)
print(json.dumps(results, indent=2, default=float))
