"""
Bayesian calibration of the melt-pool model against measured single tracks, a Gaussian-process
discrepancy, and selection of the next experiments.

    data = MeasurementSet.from_csv('tracks.csv')      # SI columns: laser_power, scan_speed, ..., width, depth
    cal = MeltPoolCalibrator(material, data, fixed={'beam_radius': 40e-6})
    res = cal.fit()                                   # MAP + Laplace covariance of absorptivity, beam-radius scale
    res.summary()
    gp = cal.discrepancy(res, design_space)           # GP on log(measured / calibrated prediction) of depth
    nxt = next_experiments(design_space, res, gp, n=4, target_depth=60e-6)

Calibration parameters (any subset):
    absorptivity        A, prior N(material value, 0.15), bounded to (0, 1)
    beam_radius_scale   multiplies the nominal beam radius (effective spot), prior lognormal(0, 0.15)
    depth_scale         multiplies the predicted depth (keyhole/convection correction), prior lognormal(0, 0.2)
Likelihood: log(measured) ~ N(log(predicted), relative_noise²) for width and depth.
"""
from dataclasses import dataclass, field, replace, fields
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from .materials import Material
from .parameters import ProcessParameters
from .meltpool import MeltPool

_PARAM_FIELDS = {f.name for f in fields(ProcessParameters)}
_TARGETS = ('width', 'depth')


# --------------------------------------------------------------------------- data
@dataclass
class MeasurementSet:
    """ Measured tracks. `values` holds 1D arrays: process variables (SI) and measured width/depth [m]. """
    values: Dict[str, np.ndarray]

    def __post_init__(self):
        self.values = {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in self.values.items()}
        if not any(t in self.values for t in _TARGETS):
            raise ValueError("Measurements need a 'width' and/or 'depth' column [m].")
        n = {len(v) for v in self.values.values()}
        if len(n) != 1:
            raise ValueError("All measurement columns must have the same length.")

    def __len__(self):
        return len(next(iter(self.values.values())))

    @property
    def targets(self) -> List[str]:
        return [t for t in _TARGETS if t in self.values]

    @classmethod
    def from_csv(cls, path: str) -> "MeasurementSet":
        data = np.genfromtxt(path, delimiter=',', names=True, dtype=float, encoding='utf-8')
        return cls({name: np.atleast_1d(data[name]) for name in data.dtype.names})


# ------------------------------------------------------------------ parameters
_PRIORS = {
    # parameter name → transform to the unconstrained space used for optimisation and the Laplace step
    'absorptivity': 'logit',
    'beam_radius_scale': 'log',
    'depth_scale': 'log',
    # DED (DEDCalibrator only)
    'conductivity_scale': 'log',     # effective conductivity k_eff = s·k (Marangoni-flow correction)
    'powder_spot_scale': 'log',      # effective powder-stream radius r_s,eff = s·r_s
    'powder_feed_scale': 'log',      # actual / set-point powder feed rate (feeder calibration)
    'contact_angle_scale': 'log',    # bead contact angle θ_eff = s·θ (bead_width_model='wetting')
}


def _to_free(name, x):
    return np.log(x / (1 - x)) if _PRIORS[name] == 'logit' else np.log(x)


def _from_free(name, z):
    return 1 / (1 + np.exp(-z)) if _PRIORS[name] == 'logit' else np.exp(z)


@dataclass
class CalibrationResult:
    names: List[str]
    map_estimate: Dict[str, float]
    free_covariance: np.ndarray            # Laplace covariance in the unconstrained (logit/log) space
    log_posterior: float
    material: Material
    fixed: Dict[str, float]
    residuals: Dict[str, np.ndarray]       # log(measured / predicted) at the MAP

    def credible_interval(self, name: str, level: float = 0.95):
        i = self.names.index(name)
        z = _to_free(name, self.map_estimate[name])
        half = norm.ppf(0.5 + level / 2) * np.sqrt(self.free_covariance[i, i])
        return float(_from_free(name, z - half)), float(_from_free(name, z + half))

    def samples(self, n: int, seed: int = 0) -> List[Dict[str, float]]:
        rng = np.random.default_rng(seed)
        z0 = np.array([_to_free(k, self.map_estimate[k]) for k in self.names])
        Z = rng.multivariate_normal(z0, self.free_covariance, size=n)
        return [{k: float(_from_free(k, z[i])) for i, k in enumerate(self.names)} for z in Z]

    def calibrated_material(self) -> Material:
        mat = replace(self.material)
        if 'absorptivity' in self.map_estimate:
            mat.absorptivity = np.asarray(self.map_estimate['absorptivity'])
        return mat

    def summary(self) -> str:
        lines = []
        for k in self.names:
            lo, hi = self.credible_interval(k)
            lines.append(f"{k:>18s} = {self.map_estimate[k]:.4g}   95% CI [{lo:.4g}, {hi:.4g}]")
        for t, r in self.residuals.items():
            lines.append(f"{t:>18s} residual RMS (log) = {np.sqrt(np.mean(r ** 2)):.3f}")
        return "\n".join(lines)


class MeltPoolCalibrator:
    """ Bayesian calibration (MAP + Laplace) of melt-pool model parameters against measurements. """
    SUPPORTED = ('absorptivity', 'beam_radius_scale', 'depth_scale')

    def __init__(self, material: Material, measurements: MeasurementSet, fixed: Optional[Dict[str, float]] = None,
                 parameters: Sequence[str] = ('absorptivity', 'beam_radius_scale'),
                 priors: Optional[Dict[str, tuple]] = None, relative_noise: float = 0.08,
                 strategy=None):
        unknown = set(parameters) - set(self.SUPPORTED)
        if unknown:
            raise ValueError(f"Unknown calibration parameters {unknown}; choose from {list(self.SUPPORTED)}.")
        self.material, self.data = material, measurements
        self.fixed = dict(fixed or {})
        self.names = list(parameters)
        self.relative_noise = float(relative_noise)
        self.strategy = strategy
        T0 = self.fixed.get('ambient_temperature', 298.15)
        default = {'absorptivity': (float(np.mean(material.resolve(T0).absorptivity)), 0.15),
                   'beam_radius_scale': (1.0, 0.15), 'depth_scale': (1.0, 0.2),
                   'conductivity_scale': (1.0, 0.5), 'powder_spot_scale': (1.0, 0.3),
                   'powder_feed_scale': (1.0, 0.3), 'contact_angle_scale': (1.0, 0.3)}
        self.priors = {k: (priors or {}).get(k, default[k]) for k in self.names}
        self.n_evaluations = 0

    # ------------------------------------------------------------ forward model
    def predict(self, theta: Dict[str, float], values: Optional[Dict[str, np.ndarray]] = None):
        """ Predicted (width, depth) arrays [m] at the measurement points (or at `values`). """
        vals = self.data.values if values is None else values
        mat = replace(self.material)
        if 'absorptivity' in theta:
            mat.absorptivity = np.asarray(theta['absorptivity'])
        kw = {k: v for k, v in {**self.fixed, **vals}.items() if k in _PARAM_FIELDS}
        if 'beam_radius_scale' in theta:
            kw['beam_radius'] = np.asarray(kw['beam_radius']) * theta['beam_radius_scale']
        params = ProcessParameters(**kw)
        if self.strategy is not None:
            from .heat_accumulation import ThermalHistory
            params = ThermalHistory(mat, params, self.strategy).apply()
        pool = MeltPool(mat, params)
        n = len(next(iter(vals.values())))
        _, W, D = (np.broadcast_to(a, (n,)) for a in pool.dimensions)
        D = D * theta.get('depth_scale', 1.0)
        self.n_evaluations += 1
        return np.asarray(W, float), np.asarray(D, float)

    def _theta(self, z):
        return {k: float(_from_free(k, z[i])) for i, k in enumerate(self.names)}

    def log_posterior(self, z) -> float:
        theta = self._theta(z)
        W, D = self.predict(theta)
        pred = {'width': W, 'depth': D}
        lp = 0.0
        for t in self.data.targets:
            y, m = self.data.values[t], pred[t]
            if np.any(m <= 0):
                return -np.inf
            lp += -0.5 * np.sum((np.log(y / m) / self.relative_noise) ** 2)
        for i, k in enumerate(self.names):
            mu, sd = self.priors[k]
            if _PRIORS[k] == 'logit':
                lp += norm.logpdf(theta[k], mu, sd) + np.log(theta[k] * (1 - theta[k]))   # + Jacobian
            else:
                lp += norm.logpdf(z[i], np.log(mu), sd)                                    # lognormal prior
        return float(lp)

    # --------------------------------------------------------------------- fit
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
            cov = np.linalg.inv(H)
            if np.any(np.linalg.eigvalsh(cov) <= 0):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H + 1e-6 * np.eye(len(z)))
        theta = self._theta(z)
        W, D = self.predict(theta)
        pred = {'width': W, 'depth': D}
        residuals = {t: np.log(self.data.values[t] / pred[t]) for t in self.data.targets}
        return CalibrationResult(self.names, theta, cov, -float(res.fun), self.material, self.fixed, residuals)

    def plot_parity(self, result: CalibrationResult, gp=None, design_space=None, save_path: Optional[str] = None):
        """ Measured vs predicted width/depth for the nominal and the calibrated model (+ GP if given). """
        from .calibration_plots import plot_parity
        return plot_parity(self, result, gp, design_space, save_path=save_path)

    def discrepancy(self, result: CalibrationResult, design_space, target: str = 'depth') -> "GaussianProcess":
        """ GP on log(measured / calibrated prediction) over the design space's unit coordinates. """
        X = _unit_coords(design_space, self.data.values)
        gp = GaussianProcess().fit(X, result.residuals[target])
        gp.target = target
        return gp


def _hessian(f, x, h):
    n = len(x)
    H = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            if i == j:
                H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h ** 2
            else:
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


def _unit_coords(design_space, values):
    lo = np.array([design_space.variables[k][0] for k in design_space.names])
    hi = np.array([design_space.variables[k][1] for k in design_space.names])
    X = np.column_stack([np.broadcast_to(values[k] if k in values else design_space.fixed[k],
                                         (len(next(iter(values.values()))),)) for k in design_space.names])
    return (X - lo) / (hi - lo)


# ------------------------------------------------------------------------- GP
class GaussianProcess:
    """ Zero-mean GP with an ARD squared-exponential kernel and noise, hyperparameters by max marginal likelihood. """

    def __init__(self):
        self.log_params = None

    @staticmethod
    def _kernel(A, B, ls, sf2):
        d = (A[:, None, :] - B[None, :, :]) / ls
        return sf2 * np.exp(-0.5 * np.sum(d ** 2, axis=-1))

    def _nll(self, p, X, y):
        d = X.shape[1]
        ls, sf2, sn2 = np.exp(p[:d]), np.exp(p[d]), np.exp(p[d + 1])
        K = self._kernel(X, X, ls, sf2) + (sn2 + 1e-9) * np.eye(len(X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, y))
        return 0.5 * y @ a + np.sum(np.log(np.diag(L))) + 0.5 * len(X) * np.log(2 * np.pi)

    def fit(self, X, y) -> "GaussianProcess":
        X, y = np.atleast_2d(X), np.asarray(y, float)
        d = X.shape[1]
        var = max(np.var(y), 1e-6)
        p0 = np.r_[np.log(np.full(d, 0.4)), np.log(var), np.log(var * 0.1)]
        bounds = [(np.log(0.05), np.log(5.0))] * d + [(np.log(1e-6), np.log(10.0)), (np.log(1e-8), np.log(1.0))]
        res = minimize(self._nll, p0, args=(X, y), method='L-BFGS-B', bounds=bounds)
        self.log_params, self.X, self.y = res.x, X, y
        return self

    def predict(self, Xs):
        """ Posterior mean and standard deviation (latent function, without observation noise). """
        d = self.X.shape[1]
        ls, sf2, sn2 = np.exp(self.log_params[:d]), np.exp(self.log_params[d]), np.exp(self.log_params[d + 1])
        K = self._kernel(self.X, self.X, ls, sf2) + (sn2 + 1e-9) * np.eye(len(self.X))
        Ks = self._kernel(np.atleast_2d(Xs), self.X, ls, sf2)
        L = np.linalg.cholesky(K)
        a = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
        v = np.linalg.solve(L, Ks.T)
        mean = Ks @ a
        var = np.maximum(sf2 - np.sum(v ** 2, axis=0), 1e-12)
        return mean, np.sqrt(var)


# ------------------------------------------------------------- next experiments
def next_experiments(design_space, result: CalibrationResult, gp: Optional[GaussianProcess] = None, n: int = 4,
                     candidates=None, target_depth: Optional[float] = None, tolerance: float = 0.1,
                     relative_noise: float = 0.08, exclusion: float = 0.1, n_candidates: int = 512, seed: int = 1):
    """
    Picks the next n runs among safe candidates of a DesignSpace re-evaluated with the calibrated material.
      target_depth given → maximise P(|depth − target| < tolerance·target)  (exploit)
      otherwise          → maximise predictive uncertainty of depth          (explore)
    Batch: greedy picks, each excluding candidates within `exclusion` (unit coordinates) of earlier picks.
    Supplied `candidates` are re-evaluated with the calibrated material. Limitation: a calibrated
    `depth_scale` enters the acquisition but not the DefectSuite safety classification.
    Returns (DesignTable, acquisition values of all candidates).
    """
    from .design import DesignTable
    space = replace(design_space, material=result.calibrated_material())
    scale = result.map_estimate.get('beam_radius_scale', 1.0)
    if scale != 1.0:   # physics sees the effective spot; the table reports the nominal machine setting
        space = replace(space, variables={k: ((v[0] * scale, v[1] * scale) if k == 'beam_radius' else v)
                                          for k, v in space.variables.items()},
                        fixed={k: (v * scale if k == 'beam_radius' else v) for k, v in space.fixed.items()})
    if candidates is None:
        cands = space.candidates(n_candidates, seed=seed)
    else:   # re-evaluate supplied points with the calibrated material / effective spot
        pts = {k: np.asarray(candidates.values[k], float) * (scale if k == 'beam_radius' else 1.0)
               for k in space.names}
        cands = space.evaluate(pts)
    if scale != 1.0 and 'beam_radius' in cands.values:
        cands.values['beam_radius'] = cands.values['beam_radius'] / scale
    log_pred = np.log(np.maximum(cands.values['depth'] * result.map_estimate.get('depth_scale', 1.0), 1e-12))
    if gp is not None:
        mu_gp, sd_gp = gp.predict(cands.unit)
    else:
        mu_gp, sd_gp = np.zeros(len(cands)), np.zeros(len(cands))
    mu = log_pred + mu_gp
    sd = np.sqrt(sd_gp ** 2 + relative_noise ** 2)
    if target_depth is not None:
        lo, hi = np.log(target_depth * (1 - tolerance)), np.log(target_depth * (1 + tolerance))
        acq = norm.cdf((hi - mu) / sd) - norm.cdf((lo - mu) / sd)
    else:
        acq = sd_gp.copy()
    acq = np.where(cands.safe, acq, -np.inf)
    chosen = []
    a = acq.copy()
    for _ in range(n):
        i = int(np.argmax(a))
        if not np.isfinite(a[i]):
            break
        chosen.append(i)
        a[i] = -np.inf
        a[np.linalg.norm(cands.unit - cands.unit[i], axis=1) < exclusion] = -np.inf
    chosen = np.array(chosen, dtype=int)
    cols = {'run': np.arange(1, len(chosen) + 1)}
    for k in space.names:
        cols[k] = cands.values[k][chosen]
    cols['predicted_depth'] = np.exp(mu[chosen])
    cols['predicted_depth_sd_log'] = sd[chosen]
    cols['acquisition'] = acq[chosen]
    return DesignTable(cols, cands, chosen), acq
