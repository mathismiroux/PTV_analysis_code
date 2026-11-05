# Momentum integrals over existing observed masks

Run from the repository root:

```powershell
python scripts/integrate_observed_momentum.py
```

This reuses `common_support` from the four existing
`outputs/figures/reynolds_shear_stresses/aligned_*D.h5` files. It does not
redetect the wake, alter validity thresholds, use a gradient-eroded mask or
reconstruct unobserved boundaries. The original five-case comparison includes
Static, SurgeLF, SurgeHF, PitchLF and PitchHF.

The predefined slab centres come from the existing robustness manifest:
x/D = 0.95, 2.25, 3.45 and 4.75. The corresponding mean.nc files are checked
against the validated native stress grids, source file sizes and vector counts.
No instantaneous velocity arrays are reread.

## Definitions

With u*=U/Uinf and dA*=dA/D², the primary reported integral is

`M* = integral_A u*(1-u*) dA* = M_A / (rho Uinf² D²)`.

Two complementary measures are exported:

`J* = integral_A (1-u*) dA*`, the velocity-deficit integral,

`K* = integral_A u*² dA*`, the mean-flow streamwise momentum-flux integral.

These are integrals, not means divided by the available area. The CSV separately
reports observed area, requested area, coverage and area means for interpretation.
No density value is assumed, no physical force is inferred, and no integral is
scaled up to compensate for missing area. Negative contributions, including
those from U > Uinf in M*, are retained rather than clipped.

The quantities use the time-mean velocity, not instantaneous velocity squared.
K* excludes the streamwise Reynolds normal-stress contribution. M* is not
total momentum deficit including turbulence/pressure effects, turbine thrust,
or a full-wake control-volume balance.

M* is not monotonic with U: the derivative of u*(1-u*) is 1-2u*. Below
u*=0.5, increasing mean velocity increases this integrand. Therefore an increase
in M* on a fixed partial footprint does not necessarily mean weaker recovery.
J*, K*, mean velocity and the observed fraction below Uinf/2 are exported to
make this distinction visible.

## Fixed footprints and numerical integration

For each station, the saved three-dimensional mask is intersected over every
grid cell contributing to its predefined 0.1D slab. This keeps exactly the same
transverse footprint throughout the slab. It is more restrictive than a
volume-coverage average; any axial hole removes that transverse column.

The nonlinear integrands are calculated at each voxel first, then averaged
with clipped axial cell widths over the 0.1D slab. Forming U*(1-U*) after
averaging U across the slab would give a different quantity. Transverse cell
areas are clipped to the predefined rectangular regions. A zero-area region
has undefined (NaN) integrals, not an observed zero deficit.

Two types of comparison are kept separate:

- **Within station:** all five cases use the same saved-mask footprint. Areas
  can differ between stations, so the plot does not connect stations.
- **Fixed across stations:** station footprints are conservatively aligned
  onto the first selected station's transverse grid, cropped to the common
  geometric range. Every interpolation contributor must be supported. The
  intersection is used identically for all included cases and stations.
  Integrands, rather than already-integrated values or averaged U, are aligned.

The defaults include both all four stations and the 2.25D–3.5D subset.
Intersection and conservative alignment can further reduce coverage. No
coverage-dependent adjustment of the integral is made.

## CLI examples

Only compare 2.25D and 3.5D in the core and narrower core:

```powershell
python scripts/integrate_observed_momentum.py --stations 2.25 3.5 --comparison-groups all --regions core core_narrow --output-folder outputs/figures/observed_momentum_core
```

Request a different fixed station group using the saved masks:

```powershell
python scripts/integrate_observed_momentum.py --comparison-groups 1,2.25,3.5 --output-folder outputs/figures/observed_momentum_nearwake
```

Regenerate plots and change tables from saved outputs without reading means:

```powershell
python scripts/integrate_observed_momentum.py --plot-only
```

The plot-only mode restores settings from the output manifest. Use a separate
output folder for another numerical comparison. Default region bounds are:

| Region | y/D | z/D |
|---|---|---|
| core | 0 to 0.25 | −0.2 to 0.2 |
| core_narrow | 0 to 0.15 | −0.1 to 0.1 |
| upper_lower | 0.25 to 0.45 | −0.2 to 0.2 |
| upper_band | 0.35 to 0.65 | −0.2 to 0.2 |

Other predefined regions are available through `--regions`. The plotting
threshold defaults to 10% requested-region coverage; the CSV retains all
values. Open symbols mark coverage below 50%. These are display conventions,
not statistical confidence thresholds.

## Interpretation and outputs

An increase in K* or decrease in J* on a fixed observed footprint describes a
change in the measured mean wake. It does not identify the pathway of momentum
transfer, measure flux through missing outer boundaries or isolate entrainment
from pressure and mean advection. The datasets at different stations are
separate acquisitions. No new temporal uncertainty or significance intervals
are computed in this analysis; window sensitivity is not a substitute for them.

Outputs are `integrals.csv`, `coverage.csv`, `downstream_changes.csv`,
`footprints.h5`, `manifest.json` and four figure sets in PNG/PDF/SVG.
Changes are calculated only between stations belonging to the same fixed
footprint group. `footprints.h5` records the exact intersections used.

Tests verify integration of nonlinear local quantities before averaging,
removal of incomplete axial columns without area correction, undefined
zero-support integrals, and conservative cross-station mask alignment:

```powershell
python -m pytest tests/test_integrate_observed_momentum.py -q
```
