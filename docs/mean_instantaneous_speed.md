# Mean instantaneous speed

Mean products contain two different speed statistics:

- `abs_U` (also `speed_from_mean`): `sqrt(u_mean**2 + v_mean**2 + w_mean**2)`.
- `mean_instantaneous_speed`: the temporal average of `sqrt(u(t)**2 + v(t)**2 + w(t)**2)` at each voxel.

The second statistic pairs all components at the same time before taking the
magnitude. It includes fluctuations that cancel in the component means. For a
common set of valid samples, the magnitude of the mean vector cannot exceed the
mean instantaneous speed. Component means calculated from different validity
masks do not necessarily obey that comparison.

The new statistic uses jointly valid, finite components and the original mean
product's `zero_mask`, `invalid_samples`, and `min_valid_fraction` settings.
`mean_instantaneous_speed_count` records the number of contributing time samples.
With vector masking, a zero transverse component is valid when the vector is
otherwise valid. With component masking and zero rejection, every component must
be nonzero. Future temporal mean products include the new statistic automatically
(and its count unless count storage is disabled).

To append both fields to existing mean files, using the source paths in their
metadata:

```powershell
python scripts/add_mean_instantaneous_speed.py "D:\path\to\mean_products"
```

Existing velocity means and `abs_U` remain unchanged. Completed files are skipped
when rerunning the command. Original time-resolved sources must remain available;
the new statistic cannot be reconstructed from component means alone.

For radial plots, use `--velocity-mode mean-speed`. The deficit is
`(u_inf - mean_instantaneous_speed) / u_inf`; `--min-valid-fraction` uses the
speed's own sample count. The existing default remains the streamwise deficit.
Saved radial runs can be loaded into the profile script with `--radial-run`
without changing the statistic. Speed deficit and streamwise deficit answer
different questions; speed deficit is not a substitute for streamwise momentum
deficit.
