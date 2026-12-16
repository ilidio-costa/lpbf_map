"""
Heat accumulation: effective preheat from earlier tracks, earlier layers and rescans.

Composition, as in the rest of the package:

    strategy = ScanStrategy(track_length=10e-3, interlayer_time=10.0, layers_before=50)
    history  = ThermalHistory(material, params, strategy)
    hot      = history.apply()                       # ProcessParameters with ambient_temperature = T_eff
    pool     = MeltPool(material, hot)               # everything downstream sees the preheat

Model (linear conduction, constant properties, so contributions superpose):

  * Neighbouring tracks: instantaneous line source of A·P/v [J/m] on the surface of a half-space,
        dT_track(r, tau) = (A P / v) / (2 pi k tau) · exp(-r² / (4 alpha tau)),   r = n·h
  * Rescans: the same term at r = 0 with tau = m · rescan_delay.
  * Earlier layers: instantaneous plane source of E'' = (1 + rescans)·A·P/(v·h) [J/m²] at depth d = j·t,
    deposited tau = j·t_layer ago, below an adiabatic top surface:
        dT_layer(d, tau) = 2 E'' / (rho C_p sqrt(4 pi alpha tau)) · exp(-d² / (4 alpha tau))
    With `baseplate_sink`, the baseplate (part height H below the surface) is held at the ambient
    temperature using the image series for an adiabatic-top / fixed-bottom slab.

Limits: no latent heat, no temperature-dependent properties, no surface losses, powder treated
as insulating, line sources treated as infinitely long. Intended for trends and screening.
"""
from dataclasses import dataclass, replace
from typing import Optional, Union

import numpy as np

from .materials import Material
from .parameters import ProcessParameters

ArrayLike = Union[float, np.ndarray]
_IMAGE_TERMS = 4
_EIGEN_TERMS = 40
_DEFAULT_EXPOSURE_TIME = 10.0     # [s] laser-on time per layer when nothing else is known (educated guess)


@dataclass
class ScanStrategy:
    """
    Scan-path and build-timing description used by ThermalHistory. Numeric fields may be arrays
    that broadcast with the ProcessParameters grid (e.g. an interlayer-time sweep).

    track_length:        length of one scan vector [m]; default 10 mm (typical stripe or island width)
    jump_time:           idle time between consecutive vectors (turnaround / jump) [s]
    scan_pattern:        'bidirectional' (meander) or 'unidirectional'
    evaluation_position: where along the current vector the preheat is evaluated, 0 = start, 1 = end
    tracks_before:       number of earlier vectors in the current layer that are summed
    interlayer_time:     time between the starts of consecutive layers [s]. None (default) derives it as
                         recoat_time + layer exposure time (see below); a value given here overrides that.
    recoat_time:         recoater stroke, powder settling and gas/machine dwell per layer [s]
                         (educated guess 10 s; machine dependent, roughly 5-15 s)
    layer_exposure_time: laser-on time for the whole build plate per layer [s]. None derives it from
                         scanned_area/(v·h); with neither given, 10 s is assumed (so the default
                         interlayer time is 20 s)
    scanned_area:        total area scanned per layer on the plate, all parts together [m²]
    layers_before:       number of layers already built under the current one (0 = no layer heating)
    base_height:         part height below the first counted layer (e.g. supports) [m]
    baseplate_sink:      hold the baseplate at the ambient temperature (else semi-infinite part)
    rescan_count:        extra passes over each vector (0 = single scan)
    rescan_delay:        time between passes over the same point [s]; None = one vector period
    top_heat_transfer:   loss coefficient of the top surface between layers (radiation + gas,
                         linearised) [W/m²K]; 0 = adiabatic top. Used with baseplate_sink.
    side_heat_transfer:  loss coefficient from the part walls into the surrounding powder [W/m²K];
                         needs section_area and section_perimeter. 0 = no lateral loss.
    section_area:        scanned cross-section of the part [m²] (for lateral losses)
    section_perimeter:   perimeter of that cross-section [m]
    """
    track_length: ArrayLike = 10e-3
    jump_time: ArrayLike = 0.0
    scan_pattern: str = 'bidirectional'
    evaluation_position: float = 0.5
    tracks_before: int = 20
    interlayer_time: Optional[ArrayLike] = None
    recoat_time: ArrayLike = 10.0
    layer_exposure_time: Optional[ArrayLike] = None
    scanned_area: Optional[ArrayLike] = None
    layers_before: int = 0
    base_height: ArrayLike = 0.0
    baseplate_sink: bool = True
    rescan_count: int = 0
    rescan_delay: Optional[ArrayLike] = None
    top_heat_transfer: ArrayLike = 0.0
    side_heat_transfer: ArrayLike = 0.0
    section_area: Optional[ArrayLike] = None
    section_perimeter: Optional[ArrayLike] = None

    def __post_init__(self):
        if self.scan_pattern not in ('bidirectional', 'unidirectional'):
            raise ValueError("scan_pattern must be 'bidirectional' or 'unidirectional'.")
        if not 0.0 <= self.evaluation_position <= 1.0:
            raise ValueError("evaluation_position must be within [0, 1].")
        if np.any(np.asarray(self.side_heat_transfer) > 0) and (self.section_area is None
                                                                or self.section_perimeter is None):
            raise ValueError("side_heat_transfer needs section_area and section_perimeter.")
        for name in ('track_length', 'jump_time', 'interlayer_time', 'recoat_time', 'layer_exposure_time',
                     'scanned_area', 'base_height', 'rescan_delay',
                     'top_heat_transfer', 'side_heat_transfer', 'section_area', 'section_perimeter'):
            val = getattr(self, name)
            if val is not None:
                arr = np.asarray(val, dtype=float)
                if np.any(arr < 0) or (name == 'track_length' and np.any(arr <= 0)):
                    raise ValueError(f"{name} must be positive.")
                setattr(self, name, arr)
        if self.interlayer_time is not None and np.any(self.interlayer_time <= 0):
            raise ValueError("interlayer_time must be > 0.")
        for name in ('tracks_before', 'layers_before', 'rescan_count'):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0.")


@dataclass
class ThermalHistory:
    """
    Effective preheat seen by the current track. All results broadcast over the combined
    Material × ProcessParameters × ScanStrategy grid.
    """
    material: Material
    parameters: ProcessParameters
    strategy: ScanStrategy

    # ------------------------------------------------------------------ inputs
    def _inputs(self):
        p, s = self.parameters, self.strategy
        m = self.material.resolve(p.ambient_temperature)        # constants for temperature tables
        if p.hatch_spacing is None:
            raise ValueError("ThermalHistory needs ProcessParameters.hatch_spacing.")
        if s.layers_before > 0 and p.layer_thickness is None:
            raise ValueError("Layer heating needs ProcessParameters.layer_thickness.")
        layer_t = p.layer_thickness if p.layer_thickness is not None else 0.0
        delay = s.rescan_delay if s.rescan_delay is not None else np.nan
        t_layer = self._interlayer_time(p, s)
        side = (s.side_heat_transfer * s.section_perimeter / s.section_area
                if s.section_area is not None else 0.0)          # [W/m³K] lateral sink per unit volume
        names = ['A', 'P', 'v', 'h', 't', 'T0', 'k', 'rho', 'cp', 'alpha', 'Tm',
                 'L', 'tj', 'H0', 'delay', 't_layer', 'h_top', 'side']
        values = [m.absorptivity, p.laser_power, p.scan_speed, p.hatch_spacing, layer_t,
                  p.ambient_temperature, m.thermal_conductivity, m.density, m.specific_heat,
                  m.thermal_diffusivity, m.melting_temperature, s.track_length, s.jump_time,
                  s.base_height, delay, t_layer, s.top_heat_transfer, side]
        arrays = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in values])
        return dict(zip(names, arrays))

    @staticmethod
    def _interlayer_time(p, s):
        if s.interlayer_time is not None:
            return s.interlayer_time
        if s.layer_exposure_time is not None:
            exposure = s.layer_exposure_time
        elif s.scanned_area is not None:
            exposure = s.scanned_area / (p.scan_speed * p.hatch_spacing)
        else:
            exposure = _DEFAULT_EXPOSURE_TIME
        return s.recoat_time + exposure

    @property
    def interlayer_time(self) -> np.ndarray:
        """ Time between the starts of consecutive layers [s] actually used (given or derived). """
        return self._inputs()['t_layer']

    @property
    def shape(self) -> tuple:
        return self._inputs()['P'].shape

    # ------------------------------------------------------------ contributions
    @property
    def track_rise(self) -> np.ndarray:
        """ Temperature rise from earlier vectors in the current layer [K]. """
        q, s = self._inputs(), self.strategy
        n = s.tracks_before
        if n == 0:
            return np.zeros(q['P'].shape)
        k = np.arange(1, n + 1).reshape((-1,) + (1,) * q['P'].ndim)
        period = q['L'] / q['v'] + q['tj']
        if s.scan_pattern == 'unidirectional':
            tau = k * period
        else:
            pos = s.evaluation_position * q['L'] / q['v']
            tau = np.where(k % 2 == 0, k * period, (k - 1) * period + 2 * pos + q['tj'])
        tau = np.maximum(tau, 1e-9)
        # each earlier vector was scanned (1 + rescan_count) times
        rise = (1 + s.rescan_count) * (q['A'] * q['P'] / q['v']) / (2 * np.pi * q['k'] * tau) \
            * np.exp(-(k * q['h']) ** 2 / (4 * q['alpha'] * tau))
        return rise.sum(axis=0)

    @property
    def rescan_rise(self) -> np.ndarray:
        """ Temperature rise at the start of the last pass from earlier passes over the same vector [K]. """
        q, s = self._inputs(), self.strategy
        if s.rescan_count == 0:
            return np.zeros(q['P'].shape)
        delay = np.where(np.isnan(q['delay']), q['L'] / q['v'] + q['tj'], q['delay'])
        m = np.arange(1, s.rescan_count + 1).reshape((-1,) + (1,) * q['P'].ndim)
        rise = (q['A'] * q['P'] / q['v']) / (2 * np.pi * q['k'] * np.maximum(m * delay, 1e-9))
        return rise.sum(axis=0)

    @property
    def layer_rise(self) -> np.ndarray:
        """ Temperature rise at the surface from earlier layers [K]. """
        q = self._inputs()
        return self._layer_rise_at(q, np.zeros(q['P'].shape))

    def _layer_rise_at(self, q, depth_below_surface) -> np.ndarray:
        """
        Rise from earlier layers at a depth below the current surface (array broadcasting with q).
        Plane sources below an adiabatic top; with `baseplate_sink`, the baseplate at depth H is held
        at ambient (image series at short times, eigenfunction series at long times).
        """
        s = self.strategy
        zd = np.asarray(depth_below_surface, dtype=float)
        if s.layers_before == 0:
            return np.zeros(np.broadcast(q['P'], zd).shape)
        nd = np.broadcast(q['P'], zd).ndim
        j = np.arange(1, s.layers_before + 1).reshape((-1,) + (1,) * nd)
        tau = j * q['t_layer']
        depth = j * q['t']
        e_area = (1 + s.rescan_count) * q['A'] * q['P'] / (q['v'] * q['h'])
        diff = 4 * q['alpha'] * tau
        pref = e_area / (q['rho'] * q['cp'] * np.sqrt(np.pi * diff))

        def g(x):
            return pref * np.exp(-x ** 2 / diff)

        if not s.baseplate_sink:
            rise = g(zd - depth) + g(zd + depth)
        elif np.any(q['h_top'] > 0):
            rise = self._robin_series(q, zd, depth, tau, e_area)
        else:
            H = q['H0'] + s.layers_before * q['t']
            images = np.zeros(np.broadcast(tau, H, zd).shape)
            for mm in range(-_IMAGE_TERMS, _IMAGE_TERMS + 1):
                images = images + (-1) ** mm * (g(zd - depth + 2 * mm * H) + g(zd + depth + 2 * mm * H))
            eigen = np.zeros_like(images)
            for n in range(_EIGEN_TERMS):
                lam = (n + 0.5) * np.pi / H
                eigen = eigen + np.cos(lam * zd) * np.cos(lam * depth) * np.exp(-q['alpha'] * lam ** 2 * tau)
            eigen = 2 * e_area / (q['rho'] * q['cp'] * H) * eigen
            rise = np.where(q['alpha'] * tau / H ** 2 < 0.25, images, eigen)
            rise = np.where(zd <= H, rise, 0.0)        # below the baseplate: not part of the model
        # lateral loss into the powder: a uniform sink, so each layer's rise decays as exp(-beta·tau)
        rise = rise * np.exp(-q['side'] / (q['rho'] * q['cp']) * tau)
        return np.maximum(rise, 0.0).sum(axis=0)

    def _robin_series(self, q, zd, depth, tau, e_area):
        """
        Slab 0 ≤ zd ≤ H with a convective top (k ∂θ/∂zd = h_top·θ at zd = 0) and the baseplate held at
        ambient (θ = 0 at zd = H). Eigenfunctions X = cos(λ·zd + φ), tan φ = -h_top/(kλ), λH + φ = (n+½)π.
        """
        s = self.strategy
        H = q['H0'] + s.layers_before * q['t']
        Bi = q['h_top'] * H / q['k']
        n_terms = int(np.clip(np.nanmax(4 * H / np.sqrt(q['alpha'] * q['t_layer'])), 40, 3000))
        n = np.arange(n_terms).reshape((-1,) + (1,) * np.ndim(Bi))
        lo, hi = (n + 0.5) * np.pi + 0 * Bi, (n + 1.0) * np.pi + 0 * Bi
        for _ in range(60):                                   # μ - atan(Bi/μ) = (n+½)π, bisection
            mu = 0.5 * (lo + hi)
            too_big = mu - np.arctan(Bi / mu) > (n + 0.5) * np.pi
            hi, lo = np.where(too_big, mu, hi), np.where(too_big, lo, mu)
        mu = 0.5 * (lo + hi)
        lam = mu / H
        phi = (n + 0.5) * np.pi - mu
        norm = H / 2 - np.sin(2 * phi) / (4 * lam)
        out = np.zeros(np.broadcast(tau, zd, H).shape)
        for i in range(n_terms):                              # sum term by term to bound memory
            li, pi, ni = lam[i], phi[i], norm[i]
            out = out + np.cos(li * zd + pi) * np.cos(li * depth + pi) / ni * np.exp(-q['alpha'] * li ** 2 * tau)
        out = e_area / (q['rho'] * q['cp']) * out
        return np.where(zd <= H, out, 0.0)

    def temperature_field(self, y, z) -> np.ndarray:
        """
        Temperature [K] in the y–z cross-section at the moment the current track starts
        (scalar parameter sets only). The current track runs along y = 0 at the surface z = 0;
        earlier vectors lie at y = -n·h; z < 0 is below the surface. Same superposition as
        `preheat`, evaluated at every (y, z) instead of only at the track: the value at (0, 0)
        is the effective ambient temperature before capping.
        """
        q = self._inputs()
        if q['P'].ndim:
            raise ValueError("temperature_field needs a scalar parameter set; slice the grid first.")
        q = {k: float(v) for k, v in q.items()}
        s = self.strategy
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        T = np.full(y.shape, q['T0'])
        coef = (q['A'] * q['P'] / q['v']) / (2 * np.pi * q['k'])
        period = q['L'] / q['v'] + q['tj']
        for k in range(1, s.tracks_before + 1):
            if s.scan_pattern == 'unidirectional':
                tau = k * period
            else:
                pos = s.evaluation_position * q['L'] / q['v']
                tau = k * period if k % 2 == 0 else (k - 1) * period + 2 * pos + q['tj']
            tau = max(tau, 1e-9)
            r2 = (y + k * q['h']) ** 2 + z ** 2
            T += (1 + s.rescan_count) * coef / tau * np.exp(-r2 / (4 * q['alpha'] * tau))
        if s.rescan_count:
            delay = q['delay'] if np.isfinite(q['delay']) else period
            for m in range(1, s.rescan_count + 1):
                tau = max(m * delay, 1e-9)
                T += coef / tau * np.exp(-(y ** 2 + z ** 2) / (4 * q['alpha'] * tau))
        T += self._layer_rise_at(q, -z)
        return T

    # ------------------------------------------------------------------ results
    @property
    def preheat(self) -> np.ndarray:
        """ Total temperature rise above ambient [K]. """
        return self.track_rise + self.layer_rise + self.rescan_rise

    @property
    def exceeds_melting(self) -> np.ndarray:
        """ True where the superposed preheat reaches the melting temperature (model invalid there). """
        q = self._inputs()
        return q['T0'] + self.preheat >= q['Tm']

    @property
    def effective_ambient_temperature(self) -> np.ndarray:
        """ Ambient + preheat, capped 1 K below the melting temperature [K]. """
        q = self._inputs()
        return np.minimum(q['T0'] + self.preheat, q['Tm'] - 1.0)

    def apply(self) -> ProcessParameters:
        """ Returns a copy of the ProcessParameters with ambient_temperature = effective preheat. """
        return replace(self.parameters, ambient_temperature=self.effective_ambient_temperature)

    def preheat_curve(self, n_layers: int) -> np.ndarray:
        """ Effective ambient temperature for layers 0..n_layers-1 (array: layer × grid shape). """
        out = []
        for n in range(n_layers):
            hist = ThermalHistory(self.material, self.parameters, replace(self.strategy, layers_before=n))
            out.append(hist.effective_ambient_temperature)
        return np.asarray(out)

    def compare_printability(self, defect_suite, x_axis: str, y_axis: str,
                             fixed_indices: Optional[dict] = None, save_path: Optional[str] = None):
        """
        Evaluates the same DefectSuite without and with heat accumulation and plots both maps.
        Returns (fig, axes, area_fractions, (space_without, space_with)).
        """
        from .meltpool import MeltPool
        from .printability import PrintabilitySpace
        from .heat_accumulation_plots import plot_printability_comparison
        spaces = []
        for params in (self.parameters, self.apply()):
            space = PrintabilitySpace(MeltPool(self.material, params), defect_suite)
            space.evaluate()
            spaces.append(space)
        fig, axes, fractions = plot_printability_comparison(
            spaces, ['Without heat accumulation', 'With heat accumulation'],
            x_axis, y_axis, fixed_indices, save_path=save_path)
        return fig, axes, fractions, tuple(spaces)

    def surface_field(self, x, y, beam_position: float, include_beam: bool = True) -> np.ndarray:
        """
        Top-view surface temperature [K] of the current layer while the beam is at x = beam_position
        on the current vector (scalar parameter sets only). Follows the ScanStrategy: vector k back
        lies at y = -k·h and was scanned +x (k even) or -x (k odd, bidirectional); each point uses its
        own time since that vector passed it. With include_beam the Eagar–Tsai field of the moving beam
        (current vector, +x) is superposed, so the melt pool and its wake appear.
        """
        from .solidification import _eagar_tsai_field
        q = self._inputs()
        if q['P'].ndim:
            raise ValueError("surface_field needs a scalar parameter set; slice the grid first.")
        q = {k: float(v) for k, v in q.items()}
        s = self.strategy
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        L, v = q['L'], q['v']
        period = L / v + q['tj']
        t_now = beam_position / v
        coef = (1 + s.rescan_count) * (q['A'] * q['P'] / v) / (2 * np.pi * q['k'])
        T = np.full(x.shape, q['T0'])
        for k in range(1, s.tracks_before + 1):
            forward = s.scan_pattern == 'unidirectional' or k % 2 == 0
            t_pass = -k * period + (x / v if forward else (L - x) / v)
            tau = np.maximum(t_now - t_pass, 1e-9)
            T += coef / tau * np.exp(-(y + k * q['h']) ** 2 / (4 * q['alpha'] * tau))
        T += self._layer_rise_at(q, np.zeros(x.shape))
        if include_beam:
            md = {'thermal_diffusivity': q['alpha'], 'absorptivity': q['A'], 'thermal_conductivity': q['k']}
            r = float(self.parameters.beam_radius)
            T += _eagar_tsai_field(x - beam_position, y, 0.0, q['P'], v, r, md, 0.0)
        return T

    def plot_scan_snapshot(self, beam_fraction: float = 0.5, tracks_shown: Optional[int] = None,
                           save_path: Optional[str] = None):
        """
        Scan strategy and the simulated temperature side by side: the scan path of the current layer
        (top view, with vector directions and the beam), the surface temperature field at that moment,
        and the cross-section through the beam.
        """
        from .heat_accumulation_plots import plot_scan_snapshot
        return plot_scan_snapshot(self, beam_fraction, tracks_shown, save_path=save_path)

    # -------------------------------------------------------------------- plots
    def plot_temperature_field(self, track_counts=(1, 5, 20), width: float = 1.5e-3, depth: float = 0.4e-3,
                               save_path: Optional[str] = None):
        """ Cross-section temperature fields as the current track starts, after 1, 5, 20 … earlier tracks. """
        from .heat_accumulation_plots import plot_temperature_field
        return plot_temperature_field(self, track_counts, width, depth, save_path=save_path)

    def plot_build_history(self, n_layers: int = 300, depth: float = 3e-3, save_path: Optional[str] = None):
        """ Temperature below the current surface as the build grows (layer number × depth). """
        from .heat_accumulation_plots import plot_build_history
        return plot_build_history(self, n_layers, depth, save_path=save_path)

    def plot_preheat_curve(self, n_layers: int = 200, save_path: Optional[str] = None):
        """ Effective preheat against layer number (scalar parameter sets only). """
        from .heat_accumulation_plots import plot_preheat_curve
        return plot_preheat_curve(self, n_layers, save_path=save_path)

    def plot_map(self, x_axis: str, y_axis: str, fixed_indices: Optional[dict] = None,
                 save_path: Optional[str] = None):
        """ Contour of the effective ambient temperature over a 2D slice of the grid. """
        from .heat_accumulation_plots import plot_preheat_map
        return plot_preheat_map(self, x_axis, y_axis, fixed_indices, save_path=save_path)
