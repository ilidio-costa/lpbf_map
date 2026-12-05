"""
Multidimensional design of experiments inside the predicted printable window.

    space = DesignSpace(material, suite,
                        variables={'laser_power': (100, 300), 'scan_speed': (0.4, 2.0),
                                   'hatch_spacing': (60e-6, 140e-6), 'beam_radius': (35e-6, 60e-6)},
                        fixed={'layer_thickness': 30e-6})
    cands = space.candidates(1024)                 # Sobol / LHS points, each evaluated by the physics
    plan = space.select(16, cands, method='maximin', margin=0.05)
    plan.to_csv('doe.csv'); plan.plot('scan_speed', 'laser_power')

Variables may be any ProcessParameters field or, when a ScanStrategy is given, a ScanStrategy field
(e.g. interlayer_time); heat accumulation is then applied to every candidate. Selection works in
unit-cube coordinates (each variable scaled to [0, 1]) or in dimensionless groups
(normalised enthalpy, dwell-time ratio, hatch/width, layer/depth) via `coordinates='dimensionless'`.
"""
from dataclasses import dataclass, field, replace, fields
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from .materials import Material
from .parameters import ProcessParameters
from .meltpool import MeltPool
from .printability import PrintabilitySpace

_PARAM_FIELDS = {f.name for f in fields(ProcessParameters)}


@dataclass
class CandidateSet:
    """ Evaluated candidate points. `values[name]` holds each variable / derived quantity (SI units). """
    names: List[str]
    values: Dict[str, np.ndarray]
    unit: np.ndarray                      # (N, d) unit-cube coordinates of the design variables
    defect: np.ndarray                    # (N,) defect priority id, 0 = safe
    defect_labels: Dict[int, str]

    def __len__(self):
        return self.defect.size

    @property
    def safe(self) -> np.ndarray:
        return self.defect == 0

    def coordinates(self, kind: str = 'unit') -> np.ndarray:
        if kind == 'unit':
            return self.unit
        if kind == 'dimensionless':
            cols = [self.values[k] for k in ('normalized_enthalpy', 'dwell_time_ratio',
                                             'hatch_to_width', 'layer_to_depth') if k in self.values]
            X = np.log(np.column_stack(cols))             # groups span decades: compare in log space
            span = np.ptp(X, axis=0)
            return (X - X.min(axis=0)) / np.where(span > 0, span, 1.0)
        raise ValueError("coordinates must be 'unit' or 'dimensionless'.")

    def safety_margin(self, kind: str = 'unit') -> np.ndarray:
        """ Distance from each candidate to the nearest non-safe candidate (inf if none). """
        X = self.coordinates(kind)
        if self.safe.all():
            return np.full(len(self), np.inf)
        d, _ = cKDTree(X[~self.safe]).query(X)
        return np.where(self.safe, d, 0.0)


@dataclass
class DesignTable:
    """ Selected experiments: one row per run, columns = variables and predictions. """
    columns: Dict[str, np.ndarray]
    candidates: CandidateSet
    selected: np.ndarray                  # indices into candidates

    def __len__(self):
        return self.selected.size

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.columns)

    def to_csv(self, path: str):
        names = list(self.columns)
        rows = np.column_stack([np.asarray(self.columns[n], dtype=object) for n in names])
        with open(path, 'w') as f:
            f.write(','.join(names) + '\n')
            for r in rows:
                f.write(','.join(f'{v:.6g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + '\n')

    def plot(self, x_axis: str, y_axis: str, save_path: Optional[str] = None):
        from .design_plots import plot_design
        return plot_design(self, x_axis, y_axis, save_path=save_path)


@dataclass
class DesignSpace:
    material: Material
    defect_suite: object
    variables: Dict[str, Tuple[float, float]]
    fixed: Dict[str, float] = field(default_factory=dict)
    strategy: Optional[object] = None                     # ScanStrategy for heat accumulation
    constraints: List[Callable[[Dict[str, np.ndarray]], np.ndarray]] = field(default_factory=list)

    def __post_init__(self):
        strat_fields = {f.name for f in fields(type(self.strategy))} if self.strategy is not None else set()
        for name, (lo, hi) in self.variables.items():
            if name not in _PARAM_FIELDS | strat_fields:
                raise ValueError(f"Unknown design variable '{name}' (not a ProcessParameters"
                                 f"{' or ScanStrategy' if self.strategy is not None else ''} field).")
            if not hi > lo:
                raise ValueError(f"Variable '{name}': upper bound must exceed lower bound.")
        for req in ('laser_power', 'scan_speed', 'beam_radius'):
            if req not in self.variables and req not in self.fixed:
                raise ValueError(f"'{req}' must be a design variable or fixed.")
        self._strat_fields = strat_fields

    @property
    def names(self) -> List[str]:
        return list(self.variables)

    # -------------------------------------------------------------- candidates
    def evaluate(self, values: Dict[str, np.ndarray]) -> CandidateSet:
        """ Runs the physics and the DefectSuite on explicit points (dict of 1D arrays). """
        names = self.names
        n = len(np.atleast_1d(values[names[0]]))
        vals = {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in values.items()}
        p_kwargs = {k: v for k, v in {**self.fixed, **vals}.items() if k in _PARAM_FIELDS}
        params = ProcessParameters(**p_kwargs)
        if self.strategy is not None:
            from .heat_accumulation import ThermalHistory
            s_kwargs = {k: v for k, v in {**self.fixed, **vals}.items() if k in self._strat_fields}
            hist = ThermalHistory(self.material, params, replace(self.strategy, **s_kwargs))
            vals['effective_ambient_temperature'] = np.broadcast_to(hist.effective_ambient_temperature, (n,)).copy()
            params = hist.apply()
        pool = MeltPool(self.material, params)
        space = PrintabilitySpace(pool, self.defect_suite)
        space.evaluate()
        L, W, D = (np.broadcast_to(a, (n,)).copy() for a in pool.dimensions)
        vals.update(length=L, width=W, depth=D,
                    normalized_enthalpy=np.broadcast_to(pool.normalized_enthalpy, (n,)).copy(),
                    dwell_time_ratio=np.broadcast_to(pool.dwell_time_ratio, (n,)).copy())
        if params.hatch_spacing is not None:
            with np.errstate(divide='ignore'):
                vals['hatch_to_width'] = np.broadcast_to(params.hatch_spacing, (n,)) / np.maximum(W, 1e-12)
        if params.layer_thickness is not None:
            vals['layer_to_depth'] = np.broadcast_to(params.layer_thickness, (n,)) / np.maximum(D, 1e-12)
        lo = np.array([self.variables[k][0] for k in names])
        hi = np.array([self.variables[k][1] for k in names])
        unit = (np.column_stack([vals[k] for k in names]) - lo) / (hi - lo)
        defect = np.broadcast_to(space.defect_map, (n,)).astype(int).copy()
        for c in self.constraints:
            defect[(defect == 0) & ~np.asarray(c(vals), dtype=bool)] = -1
        labels = dict(space.defect_labels)
        labels[-1] = 'Constraint'
        return CandidateSet(names, vals, unit, defect, labels)

    def candidates(self, n: int = 1024, method: str = 'sobol', seed: int = 0) -> CandidateSet:
        """ Space-filling candidate points (Sobol or Latin hypercube), evaluated by the physics. """
        d = len(self.names)
        if method == 'sobol':
            u = qmc.Sobol(d, scramble=True, seed=seed).random(n)
        elif method == 'lhs':
            u = qmc.LatinHypercube(d, seed=seed).random(n)
        else:
            raise ValueError("method must be 'sobol' or 'lhs'.")
        lo = np.array([self.variables[k][0] for k in self.names])
        hi = np.array([self.variables[k][1] for k in self.names])
        x = lo + u * (hi - lo)
        return self.evaluate({k: x[:, i] for i, k in enumerate(self.names)})

    # --------------------------------------------------------------- selection
    def select(self, n: int, candidates: CandidateSet, method: str = 'maximin', margin: float = 0.0,
               coordinates: str = 'unit', model: str = 'quadratic', existing: Optional[np.ndarray] = None
               ) -> DesignTable:
        """
        Picks n safe runs from the candidates.
          method='maximin'  : greedy farthest-point design (best with no response model yet)
          method='d_optimal': greedy + exchange maximising det(XᵀX) for a 'linear', 'interaction'
                              or 'quadratic' model in unit coordinates
        margin:   minimum distance (in the chosen coordinates) from any non-safe candidate
        existing: candidate indices already run; new points are spread away from them (maximin)
        """
        pool_mask = candidates.safe & (candidates.safety_margin(coordinates) >= margin)
        idx = np.flatnonzero(pool_mask)
        if idx.size < n:
            raise ValueError(f"Only {idx.size} candidates pass the safety filter; lower the margin or add candidates.")
        X = candidates.coordinates(coordinates)
        if method == 'maximin':
            chosen = _maximin(X, idx, n, existing)
        elif method == 'd_optimal':
            chosen = _d_optimal(candidates.unit, idx, n, model)
        else:
            raise ValueError("method must be 'maximin' or 'd_optimal'.")
        cols = {'run': np.arange(1, n + 1)}
        for k in self.names:
            cols[k] = candidates.values[k][chosen]
        for k in ('effective_ambient_temperature', 'width', 'depth', 'length', 'normalized_enthalpy'):
            if k in candidates.values:
                cols[f'predicted_{k}' if k in ('width', 'depth', 'length') else k] = candidates.values[k][chosen]
        cols['safety_margin'] = candidates.safety_margin(coordinates)[chosen]
        return DesignTable(cols, candidates, chosen)


def _maximin(X, pool, n, existing=None):
    if existing is not None and len(existing):
        dmin = cKDTree(X[np.asarray(existing)]).query(X[pool])[0]
        first = pool[np.argmax(dmin)]
    else:
        first = pool[np.argmin(np.linalg.norm(X[pool] - X[pool].mean(axis=0), axis=1))]
        dmin = np.full(pool.size, np.inf)
    chosen = [first]
    dmin = np.minimum(dmin, np.linalg.norm(X[pool] - X[first], axis=1))
    for _ in range(n - 1):
        nxt = pool[np.argmax(dmin)]
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(X[pool] - X[nxt], axis=1))
    return np.array(chosen)


def model_matrix(U: np.ndarray, model: str = 'quadratic') -> np.ndarray:
    """ Columns: 1, x_i, (x_i x_j for i<j), (x_i²) depending on the model. Centred coordinates. """
    Z = 2 * U - 1
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    d = Z.shape[1]
    if model in ('interaction', 'quadratic'):
        cols += [Z[:, i] * Z[:, j] for i in range(d) for j in range(i + 1, d)]
    if model == 'quadratic':
        cols += [Z[:, i] ** 2 for i in range(d)]
    elif model not in ('linear', 'interaction'):
        raise ValueError("model must be 'linear', 'interaction' or 'quadratic'.")
    return np.column_stack(cols)


def _d_optimal(U, pool, n, model, exchange_passes: int = 3):
    F = model_matrix(U[pool], model)
    p = F.shape[1]
    if n < p:
        raise ValueError(f"A '{model}' model has {p} terms; D-optimal needs at least that many runs (got {n}).")
    ridge = 1e-8 * np.eye(p)

    def logdet(sel):
        return np.linalg.slogdet(F[sel].T @ F[sel] + ridge)[1]

    sel = [int(np.argmax(np.abs(F).sum(axis=1)))]
    while len(sel) < n:                                    # greedy forward selection
        M = np.linalg.inv(F[sel].T @ F[sel] + 1e-6 * np.eye(p))
        gain = np.einsum('ij,jk,ik->i', F, M, F)           # prediction variance
        gain[sel] = -np.inf
        sel.append(int(np.argmax(gain)))
    for _ in range(exchange_passes):                       # Fedorov-style exchange
        improved = False
        for i in range(n):
            best, best_j = logdet(sel), None
            for j in range(F.shape[0]):
                if j in sel:
                    continue
                trial = sel.copy()
                trial[i] = j
                val = logdet(trial)
                if val > best + 1e-9:
                    best, best_j = val, j
            if best_j is not None:
                sel[i] = best_j
                improved = True
        if not improved:
            break
    return pool[np.array(sel)]
