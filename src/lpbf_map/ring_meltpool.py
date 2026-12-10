import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple

from scipy.special import i0e

from .materials import Material
from .parameters import ProcessParameters

## ============== Ring-shaped Eagar-Tsai heat source ============== ##
#
# Source: a circle of radius `ring_radius` (R) whose line density is blurred by the same
# Gaussian that the Gaussian beam uses (1/e radius a = parameters.beam_radius). The surface flux is
#
#     q(r) = P/(pi a^2) * exp(-(r^2 + R^2)/a^2) * I0(2 r R / a^2)        (total power P)
#
# and R -> 0 recovers the Gaussian beam of meltpool.py exactly. The Eagar-Tsai time integral keeps its
# form; only the lateral factor changes (the heat kernel widens the blurred ring to d = 4 alpha s + a^2):
#
#     exp(-(r - R)^2 / d) * i0e(2 r R / d) / d,        r = sqrt((x + v s)^2 + y^2)
#
# An optional centre spot (Gaussian, radius `center_radius`) carries `center_power_fraction` of the power.
# The heat equation is linear, so the two contributions add.

_N_NODES = 160       # Gauss-Legendre nodes per point (u = sqrt(s) substitution, as in meltpool.py)
_CHUNK = 4000        # points per vectorised block (memory bound: chunk * nodes floats)
_SIGMA_WINDOW = 5.0  # integration window half-width in units of sqrt(d)

_GL_T, _GL_W = np.polynomial.legendre.leggauss(_N_NODES)


def _ring_temperature_rise_block(x, y, z, laser_power, scan_speed, a, R, alpha, k, absorptivity):
    """Temperature rise [K] at flat arrays of points (x, y, z); x < 0 is behind the beam."""
    s0 = np.maximum(0.0, -x / scan_speed)

    # Per-point time window: the (blurred) ring overlaps the point only while |x + v s| <~ R + 5 sqrt(d)
    s_up = s0 + (R + _SIGMA_WINDOW * a) / scan_speed
    for _ in range(3):
        d_up = a**2 + 4.0 * alpha * s_up
        s_up = s0 + (R + _SIGMA_WINDOW * np.sqrt(d_up)) / scan_speed
    d_up = a**2 + 4.0 * alpha * s_up
    s_lo = np.maximum(0.0, (-x - R - _SIGMA_WINDOW * np.sqrt(d_up)) / scan_speed)

    u_lo, u_hi = np.sqrt(s_lo), np.sqrt(s_up)
    half = 0.5 * (u_hi - u_lo)
    u = (0.5 * (u_hi + u_lo))[:, None] + half[:, None] * _GL_T[None, :]
    s = u**2

    d = 4.0 * alpha * s + a**2
    r = np.hypot(x[:, None] + scan_speed * s, y[:, None])
    expo = -((r - R) ** 2) / d - z[:, None] ** 2 / (4.0 * alpha * s)
    integrand = 2.0 * np.exp(expo) * i0e(2.0 * r * R / d) / d
    integral = half * (integrand @ _GL_W)

    pre = (absorptivity * laser_power / (np.pi * k)) * np.sqrt(alpha / np.pi)
    return pre * integral


def _ring_temperature_rise(x, y, z, laser_power, scan_speed, a, R, material_dict):
    """Vectorised temperature rise [K] of a ring source of power `laser_power`; x, y, z broadcast."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    shape = x.shape
    xf, yf, zf = x.ravel(), np.abs(y.ravel()), z.ravel()  # the field is symmetric in y
    out = np.empty(xf.size)
    for i in range(0, xf.size, _CHUNK):
        sl = slice(i, i + _CHUNK)
        out[sl] = _ring_temperature_rise_block(
            xf[sl], yf[sl], zf[sl], laser_power, scan_speed, a, R,
            material_dict['thermal_diffusivity'], material_dict['thermal_conductivity'],
            material_dict['absorptivity'],
        )
    return out.reshape(shape)


def _crossings(coords, values, level):
    """Outermost level crossings (low, high) of a 1D profile, linearly interpolated; None if never above."""
    above = np.flatnonzero(values > level)
    if above.size == 0:
        return None
    i0, i1 = above[0], above[-1]
    lo = coords[i0]
    if i0 > 0:
        t = (level - values[i0 - 1]) / (values[i0] - values[i0 - 1])
        lo = coords[i0 - 1] + t * (coords[i0] - coords[i0 - 1])
    hi = coords[i1]
    if i1 < len(coords) - 1:
        t = (values[i1] - level) / (values[i1] - values[i1 + 1])
        hi = coords[i1] + t * (coords[i1 + 1] - coords[i1])
    return float(lo), float(hi)


@dataclass
class RingDimensions:
    """
    Melt pool geometry of a ring source. A ring can give a W-shaped or split pool, so the usual
    (length, width, depth) triple is extended with the transverse depth profile.
    """
    length: float = 0.0          # [m] frontmost to rearmost melted surface point
    width: float = 0.0           # [m] outermost melted y at the surface, times 2
    depth: float = 0.0           # [m] deepest melted point of the profile
    center_depth: float = 0.0    # [m] depth profile at y = 0 (the valley between the two flanks)
    gap_width: float = 0.0       # [m] unmelted strip on the surface centreline (0 if continuous)
    x_tail: float = 0.0          # [m]
    x_front: float = 0.0         # [m]
    vapour_depth: float = 0.0    # [m] deepest point above the boiling temperature (0 if never boils)
    y_profile: np.ndarray = field(default_factory=lambda: np.zeros(0))      # [m] y >= 0
    depth_profile: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [m] d(y)

    def as_tuple(self) -> Tuple[float, float, float]:
        return self.length, self.width, self.depth

    def full_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        """Depth profile mirrored to -W/2 .. W/2 (the field is symmetric in y)."""
        if self.y_profile.size == 0:
            return np.zeros(0), np.zeros(0)
        y = np.concatenate([-self.y_profile[:0:-1], self.y_profile])
        d = np.concatenate([self.depth_profile[:0:-1], self.depth_profile])
        return y, d


@dataclass
class Flank:
    """One lobe of the transverse depth profile d(y)."""
    y_center: float   # [m] lateral position of the deepest point of the lobe
    y_min: float      # [m] lobe extent (melted, or bounded by the valley to the next lobe)
    y_max: float      # [m]
    depth: float      # [m]

    @property
    def width(self) -> float:
        return self.y_max - self.y_min

    @property
    def aspect_ratio(self) -> float:
        """Local depth / width of the lobe."""
        return self.depth / self.width if self.width > 0 else 0.0


def _find_flanks(y, d, split_fraction=0.5):
    """
    Split d(y) into lobes. Lobe cores are the connected regions where d > split_fraction * max(d);
    neighbouring cores are separated at the shallowest point between them (a watershed), and each lobe
    then extends over the melted part (d > 0) of its partition. A U-shaped pool gives one lobe spanning
    the full width; a W-shaped or split pool gives two (three with a strong centre spot).
    """
    if d.size == 0 or d.max() <= 0.0:
        return []
    core = d > split_fraction * d.max()
    edges = np.flatnonzero(np.diff(core.astype(int)))
    starts = list(np.flatnonzero(core[:1])) + [e + 1 for e in edges if core[e + 1]]
    ends = [e for e in edges if core[e]] + ([len(d) - 1] if core[-1] else [])
    cuts = [0]
    for e, s_next in zip(ends[:-1], starts[1:]):
        cuts.append(e + int(np.argmin(d[e:s_next + 1])))
    cuts.append(len(d) - 1)
    flanks = []
    for i0, i1 in zip(cuts[:-1], cuts[1:]):
        seg = np.arange(i0, i1 + 1)
        melted = seg[d[seg] > 0.0]
        if melted.size == 0:
            continue
        k = melted[np.argmax(d[melted])]
        flanks.append(Flank(y_center=float(y[k]), y_min=float(y[melted[0]]), y_max=float(y[melted[-1]]),
                            depth=float(d[k])))
    return flanks


@dataclass
class RingMeltPool:
    """
    Melt pool of a ring-shaped laser source (optionally with a centre spot), built on the
    Eagar-Tsai solution. Scalar process parameters only. `parameters.beam_radius` is the 1/e radius
    of the Gaussian blur applied to the ring line (and of the centre spot unless `center_radius` is given).

    Temperature-dependent material properties (TemperatureTable) are resolved to effective constants
    for `parameters.ambient_temperature` on construction, as in MeltPool.

    Dimensions are found without assuming where the hottest or deepest point is: the surface
    envelopes max_y T(x, y, 0) and max_x T(x, y, 0) give length and width, and the envelope
    max_x T(x, y, z) gives the depth profile d(y).
    """
    material: Material
    parameters: ProcessParameters
    ring_radius: float
    center_power_fraction: float = 0.0
    center_radius: Optional[float] = None

    _cached_dimensions: Optional[RingDimensions] = field(default=None, repr=False)

    def __post_init__(self):
        if self.parameters.shape != ():
            raise ValueError("RingMeltPool supports scalar process parameters only (no grids yet).")
        if self.ring_radius < 0:
            raise ValueError("ring_radius must be non-negative.")
        if not 0.0 <= self.center_power_fraction < 1.0:
            raise ValueError("center_power_fraction must be in [0, 1).")
        if self.center_radius is None:
            self.center_radius = float(self.parameters.beam_radius)
        # Temperature-dependent properties -> effective constants at this ambient / preheat temperature,
        # exactly as MeltPool does (Material.resolve). The original stays available as source_material.
        self.source_material = self.material
        if self.material.is_temperature_dependent:
            self.material = self.material.resolve(self.parameters.ambient_temperature)

    # ------------------------------------------------------------------ field
    def _mat_dict(self) -> dict:
        m = self.material
        return {
            'absorptivity': float(m.absorptivity),
            'thermal_conductivity': float(m.thermal_conductivity),
            'thermal_diffusivity': float(m.thermal_diffusivity),
            'melting_temperature': float(m.melting_temperature),
        }

    def temperature_field(self, x, y, z=0.0) -> np.ndarray:
        """Temperature [K] at (x, y, z) in the beam frame (x < 0 behind the beam, z < 0 into the part)."""
        md = self._mat_dict()
        P = float(self.parameters.laser_power)
        v = float(self.parameters.scan_speed)
        a = float(self.parameters.beam_radius)
        f = self.center_power_fraction
        T = _ring_temperature_rise(x, y, z, (1.0 - f) * P, v, a, self.ring_radius, md)
        if f > 0.0:
            T = T + _ring_temperature_rise(x, y, z, f * P, v, float(self.center_radius), 0.0, md)
        return T + float(self.parameters.ambient_temperature)

    # ------------------------------------------------------------- dimensions
    def _surface_envelopes(self, x_lo, x_hi, y_hi, nx, ny):
        xs = np.linspace(x_lo, x_hi, nx)
        ys = np.linspace(0.0, y_hi, ny)
        T = self.temperature_field(xs[:, None], ys[None, :], 0.0)
        return xs, ys, T

    def _compute_dimensions(self, resolution: int = 80) -> RingDimensions:
        Tm = float(self.material.melting_temperature)
        a = float(self.parameters.beam_radius)
        R = float(self.ring_radius)
        scale = R + a

        # 1) Find the melted surface region. Grow the box until the melt does not touch its edges.
        x_tail_box, x_front_box, y_box = -6.0 * scale, 2.0 * scale, 2.5 * scale
        for _ in range(7):
            xs, ys, T = self._surface_envelopes(x_tail_box, x_front_box, y_box, 90, 45)
            melted = T > Tm
            if not melted.any():
                return RingDimensions()
            ix = np.flatnonzero(melted.any(axis=1))
            iy = np.flatnonzero(melted.any(axis=0))
            grow = False
            if ix[0] == 0:
                x_tail_box *= 2.0; grow = True
            if ix[-1] == len(xs) - 1:
                x_front_box *= 2.0; grow = True
            if iy[-1] == len(ys) - 1:
                y_box *= 2.0; grow = True
            if not grow:
                break

        # 2) Zoom on the melted region and read the extents from the surface envelopes.
        dx, dy = xs[1] - xs[0], ys[1] - ys[0]
        xz0, xz1 = xs[ix[0]] - 2 * dx, xs[ix[-1]] + 2 * dx
        yz1 = ys[iy[-1]] + 2 * dy
        nx, ny = int(resolution) * 2, int(resolution)
        xs, ys, T = self._surface_envelopes(xz0, xz1, yz1, nx, ny)
        x_ext = _crossings(xs, T.max(axis=1), Tm)
        y_ext = _crossings(ys, T.max(axis=0), Tm)
        if x_ext is None:
            return RingDimensions()
        x_tail, x_front = x_ext
        half_width = y_ext[1]
        length = x_front - x_tail
        width = 2.0 * half_width

        # Unmelted strip on the centreline (first upward crossing of the y-envelope from y = 0)
        env_y = T.max(axis=0)
        gap_half = 0.0
        if env_y[0] <= Tm:
            up = np.flatnonzero(env_y > Tm)
            j = up[0]
            t = (Tm - env_y[j - 1]) / (env_y[j] - env_y[j - 1])
            gap_half = ys[j - 1] + t * (ys[j] - ys[j - 1])

        # 3) Depth profile d(y): envelope over x of the field on a (y, z) grid, deepening z until it closes.
        nxd, nyd, nzd = max(30, resolution // 2), max(24, resolution // 2), max(30, resolution // 2)
        xd = np.linspace(x_tail - 0.05 * length, x_front + 0.05 * length, nxd)
        yd = np.linspace(0.0, half_width * 1.02, nyd)
        z_depth = max(0.5 * width, 2.0 * a)
        for _ in range(6):
            zd = np.linspace(-z_depth, 0.0, nzd)
            G = self.temperature_field(xd[:, None, None], yd[None, :, None], zd[None, None, :]).max(axis=0)  # (y, z)
            if not (G[:, 0] > Tm).any():  # bottom row z = -z_depth
                break
            z_depth *= 2.0
        profile = np.array([self._depth_from_profile(zd, G[i], Tm) for i in range(nyd)])
        depth = float(profile.max())
        center_depth = float(profile[0])
        Tb = getattr(self.material, 'boiling_temperature', None)
        vapour_depth = 0.0
        if Tb is not None and float(Tb) > 0:
            vapour_depth = float(max(self._depth_from_profile(zd, G[i], float(Tb)) for i in range(nyd)))

        return RingDimensions(
            length=float(length), width=float(width), depth=depth, center_depth=center_depth,
            gap_width=float(2.0 * gap_half), x_tail=float(x_tail), x_front=float(x_front),
            vapour_depth=vapour_depth, y_profile=yd, depth_profile=profile,
        )

    @staticmethod
    def _depth_from_profile(zd, g, Tm):
        """Depth [m] where g(z) (z ascending from -z_depth to 0) crosses Tm below the surface; 0 if never melted."""
        melted = np.flatnonzero(g > Tm)
        if melted.size == 0:
            return 0.0
        i = melted[0]  # deepest melted node
        if i == 0:
            return abs(zd[0])
        t = (Tm - g[i - 1]) / (g[i] - g[i - 1])
        return abs(zd[i - 1] + t * (zd[i] - zd[i - 1]))

    @property
    def dimensions(self) -> RingDimensions:
        if self._cached_dimensions is None:
            self._cached_dimensions = self._compute_dimensions()
        return self._cached_dimensions

    @property
    def length(self) -> float:
        return self.dimensions.length

    @property
    def width(self) -> float:
        return self.dimensions.width

    @property
    def depth(self) -> float:
        return self.dimensions.depth

    @property
    def center_depth(self) -> float:
        return self.dimensions.center_depth

    @property
    def gap_width(self) -> float:
        return self.dimensions.gap_width

    # ----------------------------------------------------------- flank analysis
    @property
    def vapour_depth(self) -> float:
        return self.dimensions.vapour_depth

    @property
    def flanks(self):
        """Lobes of the depth profile d(y), ordered by y (see `Flank`)."""
        y, d = self.dimensions.full_profile()
        return _find_flanks(y, d)

    @property
    def surface_tracks(self) -> Tuple[int, float]:
        """(number of separate surface melt tracks, width of each track [m])."""
        dims = self.dimensions
        if dims.width <= 0.0:
            return 0, 0.0
        if dims.gap_width > 0.0:
            return 2, 0.5 * (dims.width - dims.gap_width)
        return 1, dims.width

    def overlap_depth(self, hatch_spacing: float) -> float:
        """
        Shallowest melted depth [m] across the build when identical tracks are placed every
        `hatch_spacing`: min over y of max over tracks k of d(y - k h). This replaces the elliptical
        cross-section of the Gaussian lack-of-fusion criteria with the actual profile, so the
        valley of a ring pool is accounted for.
        """
        y, d = self.dimensions.full_profile()
        if d.size == 0 or d.max() <= 0.0:
            return 0.0
        h = float(hatch_spacing)
        yy = np.linspace(0.0, h, 201)
        n = int(np.ceil(y[-1] / h)) + 1
        combined = np.zeros_like(yy)
        for k in range(-n, n + 1):
            combined = np.maximum(combined, np.interp(yy - k * h, y, d, left=0.0, right=0.0))
        return float(combined.min())

    def defect_indicators(self, hatch_spacing: Optional[float] = None, layer_thickness: Optional[float] = None,
                          lof_threshold: float = 1.0, balling_threshold: float = float(np.sqrt(2.0 / 3.0)),
                          keyhole_aspect_threshold: float = 1.0 / 2.3,
                          keyhole_vapour_threshold: float = 1.0) -> dict:
        """
        Ring-adapted defect indicators. All of them work on the parts of the pool that behave like a
        track (flanks, separate surface tracks) instead of the overall width, which a ring inflates.

        Lack of fusion : overlap_depth(h) / t < lof_threshold     (needs hatch_spacing and layer_thickness)
        Balling        : Yadroitsev pi * w / L <= balling_threshold, with w the width of one surface track
        Keyhole (proxy): deepest flank has depth / width > keyhole_aspect_threshold
                         (default 1/2.3, the W/D < 2.3 criterion applied per flank), or the boiling zone
                         reaches deeper than keyhole_vapour_threshold * beam_radius.
                         Neither threshold has been calibrated for ring beams.

        Hatch spacing and layer thickness default to those on `parameters`.
        """
        dims = self.dimensions
        h = hatch_spacing if hatch_spacing is not None else self.parameters.hatch_spacing
        t = layer_thickness if layer_thickness is not None else self.parameters.layer_thickness
        out = {'melted': dims.length > 0.0}
        if not out['melted']:
            out.update(lack_of_fusion=True, balling=False, keyhole=False)
            return out

        if h is not None and t is not None:
            od = self.overlap_depth(float(h))
            out['overlap_depth'] = od
            out['lof_ratio'] = od / float(t)
            out['lack_of_fusion'] = bool(out['lof_ratio'] < lof_threshold)
        else:
            out['lack_of_fusion'] = None

        n_tracks, w_track = self.surface_tracks
        out['surface_tracks'] = n_tracks
        out['track_width'] = w_track
        out['balling_ratio'] = np.pi * w_track / dims.length
        out['balling'] = bool(out['balling_ratio'] <= balling_threshold)

        flanks = self.flanks
        out['n_flanks'] = len(flanks)
        out['flank_aspect_ratio'] = max((f.aspect_ratio for f in flanks), default=0.0)
        out['vapour_depth_ratio'] = dims.vapour_depth / float(self.parameters.beam_radius)
        out['keyhole'] = bool(out['flank_aspect_ratio'] > keyhole_aspect_threshold
                              or out['vapour_depth_ratio'] > keyhole_vapour_threshold)
        return out

    # ---------------------------------------------------------- solidification
    # Same quantities and container as solidification.py (G, R = v·dTx/|grad T|, G·R, G/R, growth direction),
    # evaluated where each point of the section finally re-solidifies: the trailing-most T = T_m crossing.
    # A point under the ring centreline can melt, freeze and remelt as the leading and trailing arcs pass;
    # only the last freezing is kept, since that sets the final microstructure.
    is_vectorized = False
    shape = ()

    def get_property(self, name: str, idx=None):
        """Scalar property from parameters or material (None when absent); idx is ignored (scalar pool)."""
        for obj in (self.parameters, self.material):
            val = getattr(obj, name, None)
            if val is not None:
                return float(np.asarray(val))
        return None

    def _temperature_gradient(self, x, y, z):
        h = 1e-3 * float(self.parameters.beam_radius)
        f = self.temperature_field
        dTx = (f(x + h, y, z) - f(x - h, y, z)) / (2 * h)
        dTy = (f(x, y + h, z) - f(x, y - h, z)) / (2 * h)
        dTz = (f(x, y, z + h) - f(x, y, z - h)) / (2 * h)
        return dTx, dTy, dTz

    def _final_freezing_front(self, y, z, n_x=160, n_bisect=40):
        """For each (y, z): melted?, peak T, x of the last T = T_m crossing, and grad T there."""
        dims = self.dimensions
        Tm = float(self.material.melting_temperature)
        y = np.asarray(y, float); z = np.asarray(z, float)
        shape = y.shape
        yf, zf = y.ravel(), z.ravel()
        x_grid = np.linspace(dims.x_tail - 0.05 * dims.length, dims.x_front, n_x)
        T = self.temperature_field(x_grid[None, :], yf[:, None], zf[:, None])
        T_peak = T.max(axis=1)
        melted = T_peak >= Tm
        j = np.argmax(T >= Tm, axis=1)              # first (trailing-most) melted node
        j = np.clip(j, 1, n_x - 1)
        lo, hi = x_grid[j - 1].copy(), x_grid[j].copy()   # T(lo) < Tm <= T(hi)
        m = melted
        for _ in range(n_bisect):
            mid = 0.5 * (lo[m] + hi[m])
            hot = self.temperature_field(mid, yf[m], zf[m]) >= Tm
            hi_m, lo_m = hi[m], lo[m]
            hi_m[hot] = mid[hot]; lo_m[~hot] = mid[~hot]
            hi[m], lo[m] = hi_m, lo_m
        x_front = np.full(yf.size, np.nan)
        x_front[m] = 0.5 * (lo[m] + hi[m])
        g = [np.full(yf.size, np.nan) for _ in range(3)]
        if m.any():
            for arr, val in zip(g, self._temperature_gradient(x_front[m], yf[m], zf[m])):
                arr[m] = val
        r = lambda a: a.reshape(shape)
        return r(melted), r(T_peak), r(x_front), r(g[0]), r(g[1]), r(g[2])

    def solidification_front(self, view: str = 'transverse', idx=None, resolution: int = 60):
        """
        Solidification field (SolidificationField, as for MeltPool) of the ring track.
        view='transverse' → y–z section; view='longitudinal' → depth profile at y = 0 (the centre valley).
        """
        from .solidification import SolidificationField, micro_constants, _derive
        dims = self.dimensions
        if dims.length <= 0.0:
            raise ValueError("No melt pool forms at these conditions.")
        v = float(self.parameters.scan_speed)
        consts = micro_constants(self, None)
        Tm = float(self.material.melting_temperature)
        if view == 'transverse':
            y_axis = np.linspace(0.0, 0.5 * dims.width * 1.04, resolution // 2 + 1)
            z_axis = np.linspace(-dims.depth * 1.04, 0.0, resolution)
            Y, Z = np.meshgrid(y_axis, z_axis)
            melted, T_peak, x_front, dTx, dTy, dTz = self._final_freezing_front(Y, Z)

            def mirror(a, sign=1.0):
                return np.concatenate([sign * a[:, :0:-1], a], axis=1)
            Y, Z = mirror(Y, -1.0), mirror(Z)
            melted, x_front, T_peak = mirror(melted.astype(float)).astype(bool), mirror(x_front), mirror(T_peak)
            dTx, dTy, dTz = mirror(dTx), mirror(dTy, -1.0), mirror(dTz)
        elif view == 'longitudinal':
            if dims.center_depth <= 0.0:
                raise ValueError("The centreline (y = 0) does not melt: no longitudinal section to show.")
            Z = np.sort(-dims.center_depth * 0.5 * (1 + np.cos(np.linspace(0.02, 1.0, resolution) * np.pi)))
            Y = np.zeros_like(Z)
            melted, T_peak, x_front, dTx, dTy, dTz = self._final_freezing_front(Y, Z)
        else:
            raise ValueError("view must be 'transverse' or 'longitudinal'.")
        G, R, cooling, direction, phi, spacing = _derive(v, dTx, dTy, dTz, consts)
        return SolidificationField(view, Y, Z, melted, x_front, G, R, cooling, direction, phi, spacing,
                                   peak_temperature=T_peak, melting_temperature=Tm,
                                   meltpool_width=dims.width, meltpool_depth=dims.depth)

    def solidification_summary(self, resolution: int = 40) -> dict:
        """Means and maxima of G, R, G·R and G/R over the melted transverse section (NaN if no melt)."""
        keys = ('G_mean', 'G_max', 'R_mean', 'cooling_rate_mean', 'cooling_rate_max', 'morphology_factor_mean')
        if self.dimensions.length <= 0.0:
            return {k: float('nan') for k in keys}
        f = self.solidification_front('transverse', resolution=resolution)
        ok = f.melted & np.isfinite(f.temperature_gradient)
        G, R, C = f.temperature_gradient[ok], f.solidification_rate[ok], f.cooling_rate[ok]
        with np.errstate(divide='ignore', invalid='ignore'):
            GR = np.where(R > 0, G / R, np.nan)
        return {'G_mean': float(np.mean(G)), 'G_max': float(np.max(G)), 'R_mean': float(np.mean(R)),
                'cooling_rate_mean': float(np.mean(C)), 'cooling_rate_max': float(np.max(C)),
                'morphology_factor_mean': float(np.nanmean(GR))}

    def plot_solidification_fields(self, resolution: int = 60, save_path: Optional[str] = None):
        """Contour maps of G, R, cooling rate and G/R over the transverse section."""
        from .solidification_plots import plot_transverse_fields
        return plot_transverse_fields(self, self.solidification_front('transverse', resolution=resolution),
                                      save_path=save_path)

    def plot_gr_map(self, resolution: int = 60, save_path: Optional[str] = None):
        """G–R solidification map of every point in the section (CET limits if the material has them)."""
        from .solidification_plots import plot_gr_map
        return plot_gr_map(self, self.solidification_front('transverse', resolution=resolution), save_path=save_path)

    def plot_microstructure(self, view: str = 'transverse', grain_spacing: Optional[float] = None, seed: int = 0,
                            resolution: int = 160, save_path: Optional[str] = None):
        """Schematic grain structure, same model as MeltPool.plot_microstructure."""
        from .solidification_plots import plot_microstructure
        return plot_microstructure(self, view=view, idx=None, grain_spacing=grain_spacing, seed=seed,
                                   resolution=resolution, save_path=save_path)

    # ------------------------------------------------------------------ plots
    def plot_cross_section(self, save_path: Optional[str] = None, resolution: int = 100,
                           hatch_spacing: Optional[float] = None, layer_thickness: Optional[float] = None):
        """
        Transverse view (Y vs Z): peak temperature reached at each (y, z) as the beam passes, with the melting
        and boiling isotherms, the flanks, and optionally the neighbouring tracks and the layer thickness.
        """
        from .ring_meltpool_plots import plot_ring_cross_section
        return plot_ring_cross_section(self, save_path=save_path, resolution=resolution,
                                       hatch_spacing=hatch_spacing, layer_thickness=layer_thickness)

    def plot_top_view(self, save_path: Optional[str] = None, resolution: int = 120, remove_background: bool = False):
        """Surface temperature field (X vs Y), with the melting isotherm and the beam ring outline."""
        from .ring_meltpool_plots import plot_ring_views
        return plot_ring_views(self, view_type='top', save_path=save_path, resolution=resolution,
                               remove_background=remove_background)

    def plot_side_view(self, save_path: Optional[str] = None, resolution: int = 120, remove_background: bool = False,
                       y_slice: float = 0.0):
        """Longitudinal section (X vs depth Z) at lateral position `y_slice` (default: the beam centreline)."""
        from .ring_meltpool_plots import plot_ring_views
        return plot_ring_views(self, view_type='side', save_path=save_path, resolution=resolution,
                               remove_background=remove_background, y_slice=y_slice)
