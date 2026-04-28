# Script: save_population_histograms_sobol_sweep.py

## Purpose

This script performs a uniform Sobol-based parameter-space exploration and builds 3D population
histograms mapping parameters to distributions of accretion rate, gas mass, and age.
The histograms are saved to an NPZ file for later use in training a surrogate model.

**Key principle:** This is a training data generation script, not a likelihood-based parameter search.
No whitening, metric scaling, or likelihood optimization is applied.

**Output:** Each histogram maps the population distribution across three dimensions:
- **mdot**: log10(stellar accretion rate in Msun/yr)
- **mass**: log10(gas mass in Msun)
- **age**: age in Myr (linear)

## Histogram Structure

To handle zero values in log space without sentinel values or awkward negative logs, the histograms use a **5D array structure**:

```
hist.shape = (2, 2, n_mdot_bins, n_mass_bins, n_age_bins)

Dimension 0 (mdot zero flag):
  0: mdot == 0
  1: mdot > 0

Dimension 1 (mass zero flag):
  0: mass == 0
  1: mass > 0

Dimensions 2-4: Log10 bins for positive values
  (empty when the zero flag is 0)
```

### Practical Usage

**To extract objects with mdot>0 and mass>0 only:**
```python
hist_positive = hist[1, 1, :, :, :]  # Shape: (n_mdot_bins, n_mass_bins, n_age_bins)
```

**To count all objects with zero mdot:**
```python
count_zero_mdot = np.sum(hist[0, :, :, :, :])
```

## Quick Start

```bash
# Basic viscous model: 64 base Sobol points + 64 whitened points
python3 save_population_histograms_sobol_sweep.py \
  --model viscous \
  --n-sobol 64 \
  --n-sobol-whiten 64 \
  --Nsim 5000 \
  --lifetime 30.0 \
  --outdir ./results \
  --run-name viscous_64x64

# Custom histogram bins
python3 save_population_histograms_sobol_sweep.py \
  --model mhd \
  --n-sobol 128 \
  --n-sobol-whiten 128 \
  --Nsim 5000 \
  --lifetime 30.0 \
  --hist-mdot-min -12.0 --hist-mdot-max -4.0 --hist-mdot-nbins 32 \
  --hist-mass-min -4.0 --hist-mass-max -0.3 --hist-mass-nbins 32 \
  --hist-age-nbins 40 \
  --outdir ./results \
  --run-name mhd_histograms
```

## Command-Line Arguments

### Model & Simulation
- `--model`: Model name or number (1/2/3/4/5/6 or viscous/mhd/viscous_replenished/mhd_replenished/viscous_replenished_accreting/mhd_replenished_accreting)
- `--seed`: Random seed (default: 123)
- `--Nsim`: Number of objects per simulation (default: 5000)
- `--lifetime`: Age range in Myr (default: 30.0)

### Sobol Sweep
- `--n-sobol`: Number of base Sobol samples (default: 256)
- `--n-sobol-whiten`: Number of whitened Sobol resweep samples (default: 256)
- `--whiten-dll`: Elite set log-likelihood window for whitening (default: 40.0)
- `--whiten-pad`: Padding for elite region in whitened space (default: 0.25)
- `--whiten-ridge`: Ridge regularization for whitener (default: 1e-3)
- `--whiten-shrink`: Shrinkage toward diagonal for whitener (default: 0.20)
- `--checkpoint-every`: Save cache every N points (default: 32)

### Histogram Bins
- `--hist-mdot-min`: log10(mdot) minimum (default: -12.0)
- `--hist-mdot-max`: log10(mdot) maximum (default: -4.0)
- `--hist-mdot-nbins`: Number of mdot bins (default: 32)
- `--hist-mass-min`: log10(mass) minimum (default: -4.0)
- `--hist-mass-max`: log10(mass) maximum (default: -0.3)
- `--hist-mass-nbins`: Number of mass bins (default: 32)
- `--hist-age-nbins`: Number of age bins (default: 40)

### Output
- `--outdir`: Output directory (default: ./histogram_outputs)
- `--run-name`: Base name for output NPZ file (default: histograms_<model>)
- `--cache`: Explicit cache NPZ path
- `--no-cache`: Disable caching
- `--refresh-cache`: Discard existing cache and recompute from scratch

## Output NPZ Structure

File: `<run_name>_histograms.npz`

**Keys:**
- `meta` (JSON string): Configuration metadata
  - `model`, `seed`, `Nsim`, `lifetime_myr`
  - `n_sobol_base`, `n_sobol_whiten`
  - `param_specs`: List of ParamSpec dicts
  - `bounds_int`: Internal coordinate bounds
  - `histogram_spec`: Bin configuration
  - `has_whitener`: Whether whitening was applied

- `X` (ndarray, float): Internal parameter coordinates, shape (n_points, n_params)
- `theta` (ndarray, float): Physical parameter values, shape (n_points, n_params)
- `histograms` (ndarray, float32): All histograms, shape (n_points, 2, 2, n_mdot, n_mass, n_age)

## Loading and Inspecting Output

```python
import numpy as np
import json

# Load
data = np.load('histograms_viscous.npz', allow_pickle=True)
meta = json.loads(str(data['meta'].tolist()))
X = data['X']  # Internal coords
theta = data['theta']  # Physical params
histograms = data['histograms']

print(f"Total points: {histograms.shape[0]}")
print(f"Bin structure: {histograms.shape[1:]}")

# Get one histogram
hist_idx = 5
h = histograms[hist_idx]  # Shape: (2, 2, 32, 32, 40)

# Count objects in full 3D (mdot>0, mass>0)
full_3d = h[1, 1, :, :, :]  # Shape: (32, 32, 40)
total_count = np.sum(full_3d)

# Marginal distributions
mdot_margin = np.sum(full_3d, axis=(1, 2))  # Shape: (32,)
mass_margin = np.sum(full_3d, axis=(0, 2))  # Shape: (32,)
age_margin = np.sum(full_3d, axis=(0, 1))   # Shape: (40,)
```

## Features

1. **Checkpointing**: Saves cache every N points (configurable), enabling resumable runs
2. **Whitened Resweep**: Optional second-stage Sobol sweep in whitened parameter space to focus on elite regions
3. **Metric Scaling**: Estimates parameter sensitivities from the base sweep
4. **No Cuts Applied**: All valid objects included (no mass or accretion-rate thresholds)
5. **Zero Handling**: Proper handling of zero masses/rates without log singularities

## Next Steps

This script generates the training data. The typical workflow is:

1. **Generate histograms** (this script) from parameter space
2. **Train a model** (separate script) to predict histogram locations from parameters
   - Could use convolutional networks, normalizing flows, etc.
   - Input: parameter vector → Output: predicted 5D histogram
3. **Fit to observed data** (separate script) using nested sampling (pymultinest, etc.)
   - Use the trained model to quickly evaluate parameter likelihood
   - Compare predicted histograms to observed distributions

## Notes

- Dust depletion is not applied (all depletion_factor=1.0)
- No cuts are applied by default (all valid objects binned)
- Ages are linear; masses and accretion rates are log10
- The script reuses components from `find_sobol_analytic_models_lifetime_nc_revised.py`
