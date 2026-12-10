"""
Optional Bayesian calibration of the DED model against measured single tracks.

The DED model is meant to run without calibration; this module is for when measurements exist and the
user wants the model to absorb what first principles leave out (Marangoni flow, the real powder-stream
shape, the real absorptivity). It reuses the MAP + Laplace machinery of `MeltPoolCalibrator`.

    data = MeasurementSet({'laser_power': P, 'scan_speed': v, 'powder_feed_rate': mdot,
                           'width': W, 'height': h, 'depth': d})            # SI; any subset of targets
    cal = DEDCalibrator(material, data, fixed={'beam_radius': 0.6e-3, 'powder_spot_radius': 1e-3},
                        parameters=('absorptivity', 'conductivity_scale'))
    res = cal.fit(); print(res.summary())

Calibration parameters (any subset):
    absorptivity         A                       prior N(material value, 0.15)
    beam_radius_scale    effective beam radius   prior lognormal(0, 0.15)
    conductivity_scale   k_eff = s·k (Marangoni) prior lognormal(0, 0.5)
    powder_spot_scale    effective r_s           prior lognormal(0, 0.3)
    powder_feed_scale    actual / set feed rate  prior lognormal(0, 0.3)
    contact_angle_scale  bead contact angle      prior lognormal(0, 0.3)   (bead_width_model='wetting')
    depth_scale          multiplies the depth    prior lognormal(0, 0.2)
Targets: width (substrate fusion width), bead_width, depth, height (track height above the substrate),
catchment (catchment efficiency).
"""
from dataclasses import replace, fields
from typing import Dict, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from .calibration import MeltPoolCalibrator, CalibrationResult, MeasurementSet, _PRIORS, _from_free, _to_free, _hessian
from .ded_parameters import DEDProcessParameters
from .ded_meltpool import DEDMeltPool

_DED_PARAM_FIELDS = {f.name for f in fields(DEDProcessParameters)}
DED_TARGETS = ('width', 'depth', 'height', 'catchment', 'bead_width')


class DEDCalibrator(MeltPoolCalibrator):
    SUPPORTED = ('absorptivity', 'beam_radius_scale', 'conductivity_scale', 'powder_spot_scale', 'powder_feed_scale',
                 'contact_angle_scale', 'depth_scale')

    def __init__(self, material, measurements: MeasurementSet, fixed: Optional[Dict[str, float]] = None,
                 parameters=('absorptivity', 'conductivity_scale'), priors=None, relative_noise: float = 0.10,
                 bead_profile: str = 'circular', bead_width_model: str = 'isotherm'):
        super().__init__(material, measurements, fixed=fixed, parameters=parameters, priors=priors,
                         relative_noise=relative_noise)
        self.bead_profile = bead_profile
        self.bead_width_model = bead_width_model
        self.targets = [t for t in DED_TARGETS if t in measurements.values]
        if not self.targets:
            raise ValueError(f"Measurements need at least one of {DED_TARGETS}.")

    def model(self, theta: Dict[str, float], values: Optional[Dict[str, np.ndarray]] = None) -> DEDMeltPool:
        vals = self.data.values if values is None else values
        mat = replace(self.material)
        if 'absorptivity' in theta:
            mat.absorptivity = np.asarray(theta['absorptivity'])
        if 'conductivity_scale' in theta:
            s = theta['conductivity_scale']
            mat.thermal_conductivity = np.asarray(mat.thermal_conductivity) * s
            mat.thermal_diffusivity = np.asarray(mat.thermal_diffusivity) * s
        kw = {k: v for k, v in {**self.fixed, **vals}.items() if k in _DED_PARAM_FIELDS}
        if 'beam_radius_scale' in theta:
            kw['beam_radius'] = np.asarray(kw['beam_radius']) * theta['beam_radius_scale']
        if 'powder_spot_scale' in theta:
            r_s = kw.get('powder_spot_radius', kw['beam_radius'] / theta.get('beam_radius_scale', 1.0))
            kw['powder_spot_radius'] = np.asarray(r_s) * theta['powder_spot_scale']
        if 'powder_feed_scale' in theta:
            kw['powder_feed_rate'] = np.asarray(kw['powder_feed_rate']) * theta['powder_feed_scale']
        if 'contact_angle_scale' in theta:
            kw['contact_angle'] = np.minimum(np.asarray(kw['contact_angle']) * theta['contact_angle_scale'], 179.0)
        return DEDMeltPool(mat, DEDProcessParameters(**kw), bead_profile=self.bead_profile,
                           bead_width_model=self.bead_width_model)

    def predict_all(self, theta: Dict[str, float], values=None) -> Dict[str, np.ndarray]:
        vals = self.data.values if values is None else values
        n = len(next(iter(vals.values())))
        pool = self.model(theta, vals)
        _, W, D = (np.broadcast_to(a, (n,)) for a in pool.dimensions)
        self.n_evaluations += 1
        return {'width': np.asarray(W, float),
                'depth': np.asarray(D, float) * theta.get('depth_scale', 1.0),
                'height': np.broadcast_to(pool.track['track_height'], (n,)).astype(float),
                'catchment': np.broadcast_to(pool.track['catchment_efficiency'], (n,)).astype(float),
                'bead_width': np.broadcast_to(pool.track['bead_width'], (n,)).astype(float)}

    def predict(self, theta, values=None):
        pred = self.predict_all(theta, values)
        return pred['width'], pred['depth']

    def log_posterior(self, z) -> float:
        theta = self._theta(z)
        pred = self.predict_all(theta)
        lp = 0.0
        for t in self.targets:
            # Floor instead of -inf: a missing pool is a large, finite misfit, which keeps the
            # posterior surface usable for the simplex and the finite-difference Hessian.
            y, m = self.data.values[t], np.maximum(pred[t], 1e-3 * self.data.values[t])
            lp += -0.5 * np.sum((np.log(y / m) / self.relative_noise) ** 2)
        for i, k in enumerate(self.names):
            mu, sd = self.priors[k]
            if _PRIORS[k] == 'logit':
                lp += norm.logpdf(theta[k], mu, sd) + np.log(theta[k] * (1 - theta[k]))
            else:
                lp += norm.logpdf(z[i], np.log(mu), sd)
        return float(lp)

    def fit(self, start: Optional[Dict[str, float]] = None, hessian_step: float = 0.05,
            initial_step: float = 0.3) -> CalibrationResult:
        z0 = np.array([_to_free(k, (start or {}).get(k, self.priors[k][0])) for k in self.names])
        # Explicit initial simplex: SciPy's default perturbs zero entries by only 2.5e-4, and every
        # log-scaled parameter starts at z = 0 (scale 1), so the default simplex barely explores them.
        simplex = np.vstack([z0, z0 + initial_step * np.eye(len(z0))])
        res = minimize(lambda z: -self.log_posterior(z), z0, method='Nelder-Mead',
                       options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 400 * len(z0),
                                'initial_simplex': simplex})
        z = res.x
        H = _hessian(lambda q: -self.log_posterior(q), z, hessian_step)
        try:
            if not np.all(np.isfinite(H)):
                raise np.linalg.LinAlgError
            cov = np.linalg.inv(H)
            if np.any(np.linalg.eigvalsh(cov) <= 0):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            # Non-positive-definite or non-finite curvature: fall back to the (finite) diagonal.
            d = np.diag(H) if np.all(np.isfinite(np.diag(H))) else np.ones(len(z))
            cov = np.diag(1.0 / np.maximum(d, 1e-6))
        theta = self._theta(z)
        pred = self.predict_all(theta)
        residuals = {t: np.log(self.data.values[t] / np.maximum(pred[t], 1e-3 * self.data.values[t]))
                     for t in self.targets}
        return CalibrationResult(self.names, theta, cov, -float(res.fun), self.material, self.fixed, residuals)
