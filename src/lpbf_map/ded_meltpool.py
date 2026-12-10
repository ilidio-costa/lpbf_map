"""
Melt pool and deposited-track model for powder-fed laser DED (DED-LB/p).

The substrate heat conduction is the same moving-Gaussian (Eagar-Tsai / Rubenchik) solution that `MeltPool`
uses for L-PBF; what DED adds is a power balance with the powder stream and the mass that the track gains.

Per grid point, with laser power P, powder feed ṁ, powder-stream 1/e² radius r_s and material absorptivity A:

  1. Beam attenuation by the powder (Beer–Lambert, geometric cross-section; Frenk et al. 1997,
     Pinkerton & Li 2004):           τ = 3 ṁ L / (4 ρ r_p v_p π r_s²),     transmitted fraction  T = exp(−τ)
  2. Energy taken out of the beam by the particles in flight:   Q_p = A_p · P · (1 − T)
  3. Catchment efficiency — the fraction of a Gaussian powder stream that lands inside the melt-pool
     width W (Huang et al. 2016; Picasso et al. 1994):         η = 1 − exp(−W² / (2 r_s²))
  4. Net power that drives the melt pool, used in the moving-Gaussian solution (caught particles bring their
     in-flight heat with them, and must be heated to T_m and melted):
                                       A·P_eff = A·P·T + η·Q_p − η·ṁ·[c_p (T_m − T_0) + L_f]
  5. η and W depend on each other through step 4, so they are solved together by damped fixed-point
     iteration (η ↑ → melting sink ↑ → W ↓ → η ↓, which converges).
  6. Track cross-section above the substrate, A_c = η ṁ / (ρ v), with chord W and a circular-arc profile
     (default; the usual assumption for clad beads) or a parabolic one (h = 3 A_c / 2W). The height h
     follows from A_c and W.
  7. Dilution (geometric) D = d / (d + h) with d the melt depth below the original surface, and the
     wetting (contact) angle of the bead: θ = 2·atan(2h/W) (circular) or atan(4h/W) (parabolic).

Known limits (first-order model, stated so results are read correctly):
  * Semi-infinite substrate at the ambient temperature: no heat build-up in walls or after many layers
    (combine with `ThermalHistory` / a raised ambient temperature for that).
  * Conduction only: Marangoni flow widens and flattens large DED pools; `conductivity_scale` in
    `DEDCalibrator` is the conventional effective-conductivity correction if calibration is wanted.
  * The melt depth is computed on a flat surface; energy spent in the clad is only accounted for through
    the powder-melting sink, not through the changed geometry.
  * The powder stream is Gaussian and co-axial; side-fed / multi-jet nozzles are approximated by an
    equivalent Gaussian r_s.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np

from .meltpool import (MeltPool, _calculate_rubenchik_meltpool_dimensions, _calculate_maximum_hybrid_depth_gs_et,
                       _calculate_eagar_tsai_meltpool_dimensions)
from .ded_parameters import DEDProcessParameters

_MATERIAL_KEYS = ('density', 'specific_heat', 'thermal_conductivity', 'melting_temperature',
                  'boiling_temperature', 'absorptivity', 'thermal_diffusivity', 'latent_heat_fusion')
_PARAM_KEYS = ('laser_power', 'scan_speed', 'beam_radius', 'ambient_temperature', 'powder_feed_rate',
               'powder_spot_radius', 'particle_radius', 'particle_velocity', 'interaction_length',
               'particle_absorptivity', 'contact_angle')
_TRACK_FIELDS = ('bead_width', 'catchment_efficiency', 'transmitted_fraction', 'effective_power', 'track_area',
                 'track_height', 'dilution', 'wetting_angle')


def catchment_from_width(width, powder_spot_radius):
    """ Fraction of a Gaussian (1/e² radius r_s) powder stream falling inside a band of width W. """
    width = np.asarray(width, float)
    return 1.0 - np.exp(-width ** 2 / (2.0 * np.asarray(powder_spot_radius, float) ** 2))


def _circular_segment_area(h, W):
    """ Area of a circular segment with chord W and height h. """
    R = (W ** 2 / 4.0 + h ** 2) / (2.0 * h)
    return R ** 2 * np.arccos((R - h) / R) - (R - h) * np.sqrt(max(2.0 * R * h - h ** 2, 0.0))


def bead_height(area, width, profile: str = 'circular'):
    """ Bead height [m] for cross-section `area` and chord `width`; returns (height, wetting angle [deg]). """
    if width <= 0 or area <= 0:
        return 0.0, (float('nan') if width <= 0 else 0.0)
    if profile == 'parabolic':
        h = 1.5 * area / width
        return h, float(np.degrees(np.arctan(4.0 * h / width)))
    if profile != 'circular':
        raise ValueError("profile must be 'circular' or 'parabolic'.")
    from scipy.optimize import brentq
    hi = 1.5 * area / width
    while _circular_segment_area(hi, width) < area:
        hi *= 2.0
    h = brentq(lambda x: _circular_segment_area(x, width) - area, 1e-15, hi, xtol=1e-12 * width)
    return h, float(np.degrees(2.0 * np.arctan(2.0 * h / width)))


def bead_width_from_angle(area, contact_angle_deg, profile: str = 'circular'):
    """
    Width (chord) of a bead of cross-section `area` that meets the substrate at `contact_angle_deg`:
        circular arc:  A = R²(θ − sinθ cosθ),  W = 2R sinθ   →  W = 2 sinθ · sqrt(A / (θ − sinθ cosθ))
        parabola:      tanθ = 4h/W, A = 2Wh/3               →  W = sqrt(6A / tanθ)        (θ < 90°)
    """
    if area <= 0:
        return 0.0
    th = np.radians(contact_angle_deg)
    if not 0.0 < th < np.pi:
        raise ValueError("Contact angle must lie in (0, 180) degrees.")
    if profile == 'parabolic':
        if th >= np.pi / 2:
            raise ValueError("A parabolic bead needs a contact angle below 90 degrees.")
        return float(np.sqrt(6.0 * area / np.tan(th)))
    return float(2.0 * np.sin(th) * np.sqrt(area / (th - np.sin(th) * np.cos(th))))


def solve_ded_point(params: Dict[str, Optional[float]], mat: Dict[str, Optional[float]],
                    max_iter: int = 30, tol: float = 1e-3, relaxation: float = 0.5,
                    profile: str = 'circular', depth_model: str = 'conduction',
                    bead_width_model: str = 'isotherm') -> Dict[str, float]:
    """
    Solves one DED operating point. `params` / `mat` are dicts of floats (see _PARAM_KEYS, _MATERIAL_KEYS).
    Returns length, width, depth [m] and the track fields of `_TRACK_FIELDS`.

    bead_width_model:
      'isotherm' — the bead sits on the substrate melt width: W_bead = W_iso (conduction isotherm).
      'wetting'  — the liquid bead spreads until it meets the substrate at the contact angle θ
                   (params['contact_angle'], deg): W_bead = max(W_iso, W(A_c, θ)). Powder landing on the
                   spread bead is caught, so catchment uses W_bead. Depth and the fusion width W_iso are
                   still the conduction solution.
    """
    if bead_width_model not in ('isotherm', 'wetting'):
        raise ValueError("bead_width_model must be 'isotherm' or 'wetting'.")
    theta = params.get('contact_angle')
    if bead_width_model == 'wetting' and theta is None:
        raise ValueError("bead_width_model='wetting' needs DEDProcessParameters.contact_angle [deg].")
    P, v, a, T0 = params['laser_power'], params['scan_speed'], params['beam_radius'], params['ambient_temperature']
    mdot, r_s = params['powder_feed_rate'], params['powder_spot_radius']
    A = mat['absorptivity']
    A_p = A if params.get('particle_absorptivity') is None else params['particle_absorptivity']
    rho = mat['density']

    L_int = params.get('interaction_length')
    tau = 0.0 if not L_int else 3.0 * mdot * L_int / (
        4.0 * rho * params['particle_radius'] * params['particle_velocity'] * np.pi * r_s ** 2)
    transmitted = float(np.exp(-tau))
    q_flight = A_p * P * (1.0 - transmitted)
    h_melt = mat['specific_heat'] * max(mat['melting_temperature'] - T0, 0.0) + (mat.get('latent_heat_fusion') or 0.0)

    def p_eff_of(eta):
        return max(A * P * transmitted + eta * q_flight - eta * mdot * h_melt, 0.0) / A

    def surface(p_eff):
        """ Length and width of the pool (depth is only needed once, after the fixed point). """
        if p_eff <= 0.0:
            return 0.0, 0.0
        L, W, _, _, _ = _calculate_rubenchik_meltpool_dimensions(p_eff, v, a, mat, ambient_temperature=T0,
                                                                 resolution=100)
        return (0.0, 0.0) if (W == 0.0 or L == 0.0) else (float(L), float(W))

    def bead_width(eta, W_iso):
        if bead_width_model == 'isotherm' or W_iso <= 0.0:
            return W_iso
        return max(W_iso, bead_width_from_angle(eta * mdot / (rho * v), theta, profile))

    # Start from the pool without the melting sink: an upper bound on W_iso.
    eta = float(catchment_from_width(surface(p_eff_of(0.0))[1], r_s)) if mdot > 0 else 0.0
    p_eff = p_eff_of(eta)
    L, W = surface(p_eff)
    W_bead = bead_width(eta, W)
    for _ in range(max_iter):
        eta_new = float(catchment_from_width(W_bead, r_s)) if mdot > 0 else 0.0
        if abs(eta_new - eta) < tol:
            eta = eta_new
            break
        eta = (1.0 - relaxation) * eta + relaxation * eta_new
        p_eff = p_eff_of(eta)
        L, W = surface(p_eff)
        W_bead = bead_width(eta, W)
    W_bead = bead_width(eta, W)
    if W <= 0.0:
        eta, D = 0.0, 0.0
    else:
        if depth_model == 'conduction':
            D = float(_calculate_eagar_tsai_meltpool_dimensions(p_eff, v, a, mat, ambient_temperature=T0,
                                                                resolution=250)[2])
        elif depth_model == 'hybrid':
            D = float(_calculate_maximum_hybrid_depth_gs_et(p_eff, v, a, mat, ambient_temperature=T0)[0])
        else:
            raise ValueError("depth_model must be 'conduction' or 'hybrid'.")

    if W <= 0.0:
        W_bead = 0.0
    area = eta * mdot / (rho * v)
    height, angle = bead_height(area, W_bead, profile)
    dilution = D / (D + height) if (D + height) > 0 else float('nan')
    return {'length': L, 'width': W, 'depth': D, 'bead_width': W_bead, 'catchment_efficiency': eta,
            'transmitted_fraction': transmitted, 'effective_power': p_eff, 'track_area': area,
            'track_height': height, 'dilution': dilution, 'wetting_angle': angle}


@dataclass
class DEDMeltPool(MeltPool):
    """
    MeltPool for powder-fed laser DED. Same lazy, vectorised interface as `MeltPool` (length, width, depth,
    PrintabilitySpace, DefectSuite) plus the deposited-track outputs:

        catchment_efficiency  η [-]      transmitted_fraction  exp(−τ) [-]   effective_power  P_eff [W]
        track_area            A_c [m²]   track_height          h [m]          dilution         d/(d+h) [-]
        wetting_angle         θ [deg]    deposition_rate       η ṁ [kg/s]

    `get_property('layer_thickness')` returns the machine z-increment when one is set and the predicted track
    height otherwise, so the L-PBF `LackOfFusionCriterion` applies to multi-track DED as-is (with
    hatch_spacing = track offset).

    bead_profile: 'circular' (default) or 'parabolic' cross-section of the deposited bead.
    depth_model:  'conduction' (default, Eagar-Tsai) or 'hybrid' (max of Eagar-Tsai and Gladush-Smurov, as in
                  the L-PBF MeltPool). DED intensities are far below the keyhole threshold, and at DED scan
                  speeds the Gladush-Smurov log term (α/v ≫ a) predicts melting even where the conduction
                  solution has none, so the hybrid is opt-in only.
    bead_width_model: 'isotherm' (default; bead width = substrate melt width) or 'wetting' (the bead spreads to
                  the contact angle given in DEDProcessParameters.contact_angle; `bead_width` ≥ `width`).
                  `width` is always the substrate fusion width, which is what inter-track bonding depends on.
    """
    bead_profile: str = 'circular'
    depth_model: str = 'conduction'
    bead_width_model: str = 'isotherm'

    def __post_init__(self):
        if not isinstance(self.parameters, DEDProcessParameters):
            raise TypeError("DEDMeltPool needs DEDProcessParameters.")
        super().__post_init__()
        self._track: Optional[Dict[str, np.ndarray]] = None

    # ----------------------------------------------------------------------- solver
    def _point_inputs(self, idx, shape):
        def pick(obj, key):
            val = getattr(obj, key, None)
            if val is None:
                return None
            return float(np.broadcast_to(val, shape)[idx]) if idx is not None else float(val)
        return ({k: pick(self.parameters, k) for k in _PARAM_KEYS},
                {k: pick(self.material, k) for k in _MATERIAL_KEYS})

    def _solve(self):
        if self.custom_dimensions is not None:
            raise ValueError("DEDMeltPool computes its own dimensions; custom_dimensions is not supported.")
        shape = self.shape
        out = {k: np.zeros(shape) for k in ('length', 'width', 'depth') + _TRACK_FIELDS}
        indices = [None] if len(shape) == 0 else list(np.ndindex(shape))
        for idx in indices:
            res = solve_ded_point(*self._point_inputs(idx, shape), profile=self.bead_profile,
                                  depth_model=self.depth_model, bead_width_model=self.bead_width_model)
            for k, val in res.items():
                if idx is None:
                    out[k] = np.array(val)
                else:
                    out[k][idx] = val
        self._cached_dimensions = (out.pop('length'), out.pop('width'), out.pop('depth'))
        self._track = out

    @property
    def dimensions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._cached_dimensions is None:
            self._solve()
        return self._cached_dimensions

    @property
    def track(self) -> Dict[str, np.ndarray]:
        if self._track is None:
            self._solve()
        return self._track

    def _field(self, name):
        val = self.track[name]
        return float(val) if val.ndim == 0 else val

    # ----------------------------------------------------------------------- outputs
    @property
    def catchment_efficiency(self):
        return self._field('catchment_efficiency')

    @property
    def transmitted_fraction(self):
        return self._field('transmitted_fraction')

    @property
    def effective_power(self):
        return self._field('effective_power')

    @property
    def bead_width(self):
        """ Width of the deposited bead [m]; equals `width` unless bead_width_model='wetting'. """
        return self._field('bead_width')

    @property
    def track_area(self):
        return self._field('track_area')

    @property
    def track_height(self):
        return self._field('track_height')

    @property
    def dilution(self):
        return self._field('dilution')

    @property
    def wetting_angle(self):
        return self._field('wetting_angle')

    @property
    def deposition_rate(self):
        """ Mass deposited per second, η ṁ [kg/s]. """
        return self.track['catchment_efficiency'] * np.broadcast_to(self.parameters.powder_feed_rate, self.shape)

    def get_property(self, name: str, idx: Optional[tuple] = None):
        if name == 'layer_thickness' and self.parameters.layer_thickness is None:
            h = self.track['track_height']
            return float(h if (idx is None or h.ndim == 0) else h[idx])
        if name in _TRACK_FIELDS:
            val = self.track[name]
            return float(val if (idx is None or val.ndim == 0) else val[idx])
        return super().get_property(name, idx)

    @property
    def normalized_enthalpy(self) -> np.ndarray:
        """ King's normalised enthalpy evaluated with the net power that reaches the pool. """
        m, p = self.material, self.parameters
        result = (m.absorptivity * self.track['effective_power']) / (
            np.pi * m.density * m.specific_heat * m.melting_temperature
            * np.sqrt(m.thermal_diffusivity * p.scan_speed * p.beam_radius ** 3))
        return np.broadcast_to(result, self.shape)

    # ------------------------------------------------- delegate thermal fields to an equivalent pool
    def equivalent_meltpool(self) -> MeltPool:
        """
        A plain `MeltPool` driven by the effective power and carrying this pool's dimensions, so the
        thermal-field plots and the solidification analysis see the same heat input as the DED solver.
        """
        if getattr(self, '_equivalent', None) is None:
            params = self.parameters.to_lpbf(laser_power=np.maximum(self.track['effective_power'], 1e-9))
            self._equivalent = MeltPool(self.source_material, params, custom_dimensions=self.dimensions)
        return self._equivalent

    @property
    def solidification_summary(self) -> dict:
        return self.equivalent_meltpool().solidification_summary

    def solidification_front(self, view: str = 'transverse', idx: Optional[tuple] = None, resolution: int = 60):
        return self.equivalent_meltpool().solidification_front(view, idx, resolution)

    def plot_side_view(self, save_path: Optional[str] = None, resolution: int = 100, remove_background: bool = False):
        return self.equivalent_meltpool().plot_side_view(save_path, resolution, remove_background)

    def plot_top_view(self, save_path: Optional[str] = None, resolution: int = 100, remove_background: bool = False):
        return self.equivalent_meltpool().plot_top_view(save_path, resolution, remove_background)

    def plot_track_geometry(self, sweep_axis: str, save_path: Optional[str] = None):
        """ Width, height, depth, dilution and catchment against a 1D parameter sweep. """
        from .ded_plots import plot_track_geometry
        return plot_track_geometry(self, sweep_axis, save_path=save_path)

    def plot_cross_section(self, idx: Optional[tuple] = None, save_path: Optional[str] = None):
        """ Schematic transverse section of the deposited track: parabolic clad above, melt pool below. """
        from .ded_plots import plot_cross_section
        return plot_cross_section(self, idx=idx, save_path=save_path)
