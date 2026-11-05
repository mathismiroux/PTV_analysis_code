# Transport convergence and coherent cancellation

Run from the repository root:

```powershell
python scripts/check_transport_convergence.py
```

Options: `--stations 2.25 3.5`, `--input-folder` (existing robustness folder),
and `--output-folder`. Defaults analyse LF surge and LF pitch on the saved
five-case and LF-pair weights for the core and narrower core. All original
inputs remain unchanged. No instantaneous velocity or phase-product files
are needed: cycle counts, shifted velocity sums and uv/uw sums suffice.

The script exports cumulative fits starting with two cycles, overlapping
five-cycle fits, separate half-record fits and the full record. Local temporal
and phase means are refitted for every selection. It validates the original
stress against saved estimates and total/coherent/residual closure.
The spatial support stays fixed. Any selection lacking a phase bin at a
supported voxel is marked undefined rather than changing the mask.

Velocity sums contain a fixed offset at each voxel. The plotted mean-velocity
change is therefore computed as the selected-record mean minus the full-record
mean **at each voxel**, followed by the original spatial weights. The offset
cancels exactly. This is a relative mean-velocity diagnostic, not absolute U.
The valid-vector fraction averages each voxel's observed sample count divided
by the expected count in the selection, using those same spatial weights.
Sampling rate is checked against saved snapshot counts and forcing frequency.
Interpolated samples remain included under the original estimator rules.

For half/full-record cancellation, products of coherent velocities are formed
locally, classified by sign, weighted by local observed phase occupancy and
then averaged spatially. With positive contribution P and negative contribution
N, the net is P+N and the gross is P-N. The retention ratio is |P+N|/(P-N).

The cancellation split additionally uses Gphase = sum over phases of the
absolute spatially averaged, occupancy-weighted contribution. With G=P-N:

- Within-phase spatial cancellation fraction: (G-Gphase)/G.
- Between-phase cancellation fraction: (Gphase-|P+N|)/G.
- Net retention: |P+N|/G.

These fractions sum to one. This is an ordered algebraic split: first spatial
averaging within phase, then summing across phase. It separates mechanisms
hidden by a single net-to-gross ratio but is not a unique physical budget.
Quadrants describe coherent velocities, not instantaneous turbulent events.

Nested prefixes and overlapping windows are dependent. Their convergence to
the full-record endpoint is automatic and does not prove statistical convergence.
No plateau threshold or new confidence interval is imposed. The half-record
fits are descriptive checks, not independent experimental replication; sample
size and phase-fit bias differ from the full-record fit. Phase remains relative
to each recording, without calibrated platform motion or cross-case phase lag.

Outputs: `convergence.csv`, `cancellation.csv`, `half_phase_curves.csv`,
`manifest.json` and eight PNG/PDF figures. Figures show the LF-pair masks;
both masks are retained in the tables. Findings are documented in
`outputs/figures/transport_convergence/README.md`.

```powershell
python -m pytest tests/test_check_transport_convergence.py tests/test_compare_phase_transport.py tests/test_reynolds_stress_robustness.py -q
```
