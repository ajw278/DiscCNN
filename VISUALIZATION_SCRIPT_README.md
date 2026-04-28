# Visualization Script: visualize_population_histograms.py

## Purpose

This script loads saved 3D histograms from `save_population_histograms_sobol_sweep.py` and creates publication-quality 3-panel figures showing:

1. **2D Population Heatmap** (left): Distribution in log10(mdot) vs log10(mass) space with optional HPD contours for credible regions
2. **Cumulative Mass Function** (middle): Fraction of discs with mass > M, compared to observations if provided
3. **Disc Survival Fraction** (right): Fraction of discs surviving to age t, with reference exponential decay for comparison

## Quick Start

```bash
# Simple visualization of first parameter point
python3 visualize_population_histograms.py histograms_viscous.npz

# Save to file instead of displaying
python3 visualize_population_histograms.py histograms_viscous.npz --output fig.png

# Visualize a specific parameter point
python3 visualize_population_histograms.py histograms_mhd.npz --point 42

# Compare to observations
python3 visualize_population_histograms.py histograms_viscous.npz --obs observed_data.npz --output comparison.png

# Custom contour levels
python3 visualize_population_histograms.py histograms_viscous.npz --contour-fracs 0.5 0.68 0.95
```

## Command-Line Arguments

- `histogram_npz` (required): Path to NPZ file with saved histograms
- `--point` (int, default=0): Which histogram point to visualize (0-indexed)
- `--obs` (str, default=None): Optional observed data NPZ file for overlay comparison
- `--contour-fracs` (float, default=[0.68, 0.95]): Credible region fractions for contours
- `--output` (str, default=None): Save figure to this file path; if None, displays interactively

## Output Features

### Panel 1: 2D Heatmap
- **Contours**: HPD-based credible regions (e.g., 68%, 95%)
- **Color**: Normalized probability density in log10(mdot) vs log10(mass)
- **Observation overlay** (if --obs provided):
  - Red circles: Detected objects
  - Red inverted triangles: Upper limits

### Panel 2: Cumulative Mass Function
- **Log scale**: Better visualization of low-mass discs
- **Model curve**: Step function from marginalized histogram
- **Observed curve** (if provided): Empirical CDF from detected objects

### Panel 3: Disc Survival vs Age
- **Log scale**: Shows systematic population decline
- **Model line**: Disc fraction from age marginalization
- **Reference curve**: Exponential decay with tau = age_max/2.3 for comparison

## Technical Details

### Histogram Projection

The 5D histogram structure is projected as follows:

```
5D input: (2, 2, n_mdot, n_mass, n_age)
         { mdot_zero_flag, mass_zero_flag, mdot_bins, mass_bins, age_bins }

2D heatmap: Sum[hist[1, 1, :, :, :]] over age dimension
            → shape (n_mdot, n_mass) showing only mdot>0, mass>0 objects

Age distribution: Sum[hist[:, :, :, :, :]] over all other dimensions
                  → shape (n_age,) total population by age

Mass CMF: Sum[histogram] over mdot → marginal in mass
          Then 1 - CDF to get P(M > M_threshold)
```

### Contour Levels

Highest Posterior Density (HPD) contours are computed from the 2D probability density:
1. Sort all pixels by probability density (descending)
2. Cumsum to get cumulative probability
3. Find pixel value corresponding to requested fractions (e.g., 0.68 for 68% credible region)
4. Plot contours at these levels

This naturally produces non-overlapping, nested credible regions.

## Examples

### Comparing 3 parameter points from one model
```bash
for i in 0 1 2; do
  python3 visualize_population_histograms.py histograms_mhd_replenished.npz \
    --point $i \
    --output mhd_replenished_point${i}.png
done
```

### Compare observed vs modeled mass function
```bash
python3 visualize_population_histograms.py best_fit_histograms.npz \
  --obs observed_discs.npz \
  --output best_fit_comparison.pdf
```

### Batch processing all points
```bash
python3 -c "
import numpy as np
import json
z = np.load('histograms_viscous.npz', allow_pickle=True)
n_points = z['histograms'].shape[0]
" && python3 << 'EOF'
import numpy as np
import subprocess

z = np.load('histograms_viscous.npz', allow_pickle=True)
n_points = z['histograms'].shape[0]

for i in range(n_points):
    subprocess.run([
        'python3', 'visualize_population_histograms.py',
        'histograms_viscous.npz',
        '--point', str(i),
        '--output', f'figs/viscous_point_{i:03d}.png'
    ])
EOF
```

## Integration with Fitting Workflows

After fitting parameters with nested sampling, visualize the posterior predictive histograms:

```bash
# Given best-fit parameters from nested sampling
python3 save_population_histograms_sobol_sweep.py \
  --model viscous \
  --n-sobol 1 \
  --Nsim 10000 \
  --lifetime 30.0 \
  --run-name best_fit

# Then visualize
python3 visualize_population_histograms.py best_fit_histograms.npz \
  --obs observed_data.npz \
  --output best_fit_result.png
```

## Notes

- LaTeX rendering is disabled for better compatibility; uses standard matplotlib fonts
- Legend in heatmap plot only appears when observation data is provided
- Age axis uses log scale to emphasize exponential survival; can be linear if needed (edit script)
- CMF uses empirical CDF for observations (step function); model uses histogram bins
