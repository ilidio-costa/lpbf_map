# Heat accumulation: inputs, defaults and limitations

`ThermalHistory` replaces the nominal ambient temperature by an effective preheat
`T_eff = T0 + ΔT_track + ΔT_layer`, which is passed to `MeltPool`. It is a fast, first-order
estimate made from educated guesses. **Treat its output as an indication, not a prediction**,
until it is calibrated against measurements for your machine and part.

## Timing inputs (`ScanStrategy`)

| Field | Meaning | Default |
|---|---|---|
| `track_length` | length of one scan vector (stripe or island width) | 10 mm |
| `jump_time` | idle time between vectors | 0 s |
| `recoat_time` | recoater stroke, powder settling and machine dwell per layer | 10 s (guess) |
| `layer_exposure_time` | laser-on time for the whole plate per layer | derived, else 10 s (guess) |
| `scanned_area` | total area scanned per layer, all parts on the plate | none |
| `interlayer_time` | time between the starts of consecutive layers | derived (20 s with defaults) |
| `layers_before` | layers already built under the current one; 0 switches layer heating off | 0 |

The interlayer time is taken from `interlayer_time` if given. Otherwise it is
`recoat_time + layer_exposure_time`, where the exposure time is `scanned_area / (v·h)` if a scanned
area is given, and 10 s if not. `ThermalHistory.interlayer_time` returns the value actually used.

## Main limitations

These are large. They have been written down rather than solved.

**Timing and build layout**
- Recoat time, exposure time and the resulting 20 s interlayer time are educated guesses; real
  values depend on the machine, recoater speed, gas settling, the number of parts on the plate and
  their areas. The interlayer time is the single most influential input to layer heating.
- Every layer is assumed to take the same time and to deposit the same energy. Changing cross
  sections, contours, supports, skin/core parameters, and the order in which parts are exposed are
  ignored.
- Exposure time from `scanned_area / (v·h)` ignores jumps, contours, skywriting and multi-laser
  sharing.

**Layer heating (plane sources in a slab)**
- 1D: the part is a prism of constant cross-section above a baseplate; heat flows only downwards
  (plus optional uniform lateral loss). Overhangs, thin walls, lattices and narrowing sections,
  which trap heat, are not represented.
- The baseplate is held at its set temperature. Real plates warm up, especially with many parts.
- Top-surface loss (`top_heat_transfer`) and wall loss into powder (`side_heat_transfer`) are
  constant, linearised coefficients and are off by default. The powder conductivity, emissivity
  and gas flow behind them are not modelled.
- Validated against only two reported values from one study (316L, Mohr et al. 2021), with one
  calibrated parameter (absorptivity). Absorptivity and top loss compensate each other.

**In-layer heating (line sources from earlier vectors)**
- Not validated against any measurement. Likely to overestimate the preheat, especially for short
  vectors: the line-source form is a far-field approximation, wrong within about one beam radius of
  a track; latent heat is ignored; the value at one point of the vector is used for the whole pool.
- Simple meander only: no island rotation, no layer-to-layer rotation, no contours, no neighbouring
  stripes or islands, no edge effects at part boundaries.

**Material and physics**
- Constant properties within each run (mean over [T0, Tm] by default), no phase change, no
  evaporation, no powder-to-solid property change, no convection in the melt pool.
- `T_eff` shifts the Eagar–Tsai solution uniformly; the real preheat field is not uniform.

## What would remove the largest uncertainties
1. Real interlayer times from the build job (machine log or slicer).
2. In-situ temperature data (thermocouples, IR) for calibration with `MeltPoolCalibrator`.
3. A few finite-element runs as a reference for the in-layer part.
