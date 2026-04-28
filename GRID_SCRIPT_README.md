# Grid Script: run_histogram_grid.sh

## Purpose

Bash script to generate 3D population histograms for all 6 disc evolution models with a single command. Handles parameter sweeps across a grid of configuration options and manages output organization.

## Quick Start

```bash
# Make executable (one time)
chmod +x run_histogram_grid.sh

# Run with defaults (full grid for all 6 models)
./run_histogram_grid.sh

# Quick test with small parameters
./run_histogram_grid.sh --n-sobol 32 --nsim 2000

# High-resolution full grid (takes longer)
./run_histogram_grid.sh --n-sobol 512 --n-sobol-whiten 512 --nsim 20000
```

## Default Behavior

When run without arguments, the script:
- Runs all 6 models in sequence
- Uses 256 base Sobol points + 256 whitened resweep points per model
- Simulates 10,000 objects per parameter point
- Age range: 30 Myr
- Histogram bins: 64×64×40 (mdot × mass × age)
- Saves to `./histogram_outputs/`

**Estimated time:** ~5-10 minutes for small Sobol size (256 points), longer for larger sweeps

## Command-Line Options

### Model Selection
```bash
# Run only specific models
./run_histogram_grid.sh --models viscous mhd

# Run replenishment models only
./run_histogram_grid.sh --models viscous_replenished mhd_replenished \
                                   viscous_replenished_accreting \
                                   mhd_replenished_accreting
```

### Sobol Sweep Configuration
```bash
# Adjust number of points
./run_histogram_grid.sh --n-sobol 128

# Fast approximation (testing, troubleshooting)
./run_histogram_grid.sh --n-sobol 64 --nsim 3000
```

### Simulation Size
```bash
# Fewer objects per point (faster, noisier)
./run_histogram_grid.sh --nsim 2000

# More objects per point (slower, cleaner)
./run_histogram_grid.sh --nsim 30000

# Longer age range
./run_histogram_grid.sh --lifetime 50.0
```

### Histogram Binning
```bash
# Finer accretion-rate resolution for low-mdot sources
./run_histogram_grid.sh --hist-mdot-min -11.0 --hist-mdot-max -3.0 \
                       --hist-mdot-nbins 128

# Coarser mass binning for speed
./run_histogram_grid.sh --hist-mass-nbins 32

# Different age resolution
./run_histogram_grid.sh --hist-age-nbins 60
```

### Output Configuration
```bash
# Change output directory
./run_histogram_grid.sh --outdir /path/to/results

# Set checkpoint frequency (for resumable runs)
./run_histogram_grid.sh --checkpoint 16

# Use different Python executable
./run_histogram_grid.sh --python /usr/local/bin/python3.11
```

### Reproducibility
```bash
# Specify seed base for reproducible results
./run_histogram_grid.sh --seed 999

# Same as default (for re-running)
./run_histogram_grid.sh --seed 123
```

## Examples

### Quick validation run
```bash
./run_histogram_grid.sh --n-sobol 16 --nsim 500 --models viscous mhd
```
Runs 2 models with minimal data to verify setup works. Takes ~1 minute.

### Production grid (all models, high quality)
```bash
./run_histogram_grid.sh \
  --n-sobol 256 \
  --n-sobol-whiten 256 \
  --nsim 15000 \
  --lifetime 30.0 \
  --hist-mdot-nbins 64 \
  --hist-mass-nbins 64 \
  --outdir ./production_histograms
```
Takes ~30-40 minutes for all 6 models.

### Fine-tuned mdot bins (low-accretion focus)
```bash
./run_histogram_grid.sh \
  --hist-mdot-min -12.0 \
  --hist-mdot-max -3.5 \
  --hist-mdot-nbins 96 \
  --models viscous mhd
```

### Parallel execution (if desired)
```bash
# Run viscous and MHD in parallel, then replenishment models
(./run_histogram_grid.sh --models viscous mhd &)
(./run_histogram_grid.sh --models viscous_replenished mhd_replenished &)
wait
```

## Output

### File Structure
```
histogram_outputs/
├── histograms_viscous_grid_histograms.npz
├── histograms_mhd_grid_histograms.npz
├── histograms_viscous_replenished_grid_histograms.npz
├── histograms_mhd_replenished_grid_histograms.npz
├── histograms_viscous_replenished_accreting_grid_histograms.npz
└── histograms_mhd_replenished_accreting_grid_histograms.npz
```

### File Information
Each NPZ file contains:
- Metadata (model name, parameters, bin definitions)
- Sobol parameter coordinates (internal and physical)
- 5D histograms for each parameter point
- Shape: `(n_points, 2, 2, n_mdot, n_mass, n_age)`

### Size Estimates
- **Nsim=10000, n_sobol=256:** ~50-100 MB per model
- **Nsim=20000, n_sobol=512:** ~200-300 MB per model
- **Full grid (6 models, default):** ~300-600 MB total

## Post-Processing

### Visualize histograms
```bash
# View first parameter point of viscous model
python3 visualize_population_histograms.py \
  histogram_outputs/histograms_viscous_grid_histograms.npz \
  --point 0 \
  --output viscous_sample.png

# View different models side-by-side
for model in viscous mhd viscous_replenished; do
  python3 visualize_population_histograms.py \
    histogram_outputs/histograms_${model}_grid_histograms.npz \
    --point 0 \
    --output ${model}_sample.png
done
```

### Compare to observations
```bash
python3 visualize_population_histograms.py \
  histogram_outputs/histograms_viscous_grid_histograms.npz \
  --point 42 \
  --obs observed_discs.npz \
  --output viscous_vs_obs.png
```

## Troubleshooting

### Script fails with "command not found"
```bash
# Ensure script is in current directory or PATH
ls -l run_histogram_grid.sh

# Or run with explicit bash
bash run_histogram_grid.sh
```

### Out of memory errors
Reduce `--nsim` or run fewer models at once:
```bash
./run_histogram_grid.sh --nsim 5000 --models viscous mhd
```

### Very slow execution
- Reduce `--n-sobol` (use 64 instead of 256 for testing)
- Reduce `--nsim` (10000 instead of 20000)
- Use `--no-whiten` to skip resweep stage

### Resuming interrupted run
The NPZ cache is preserved, so re-running the same command will resume from the last checkpoint:
```bash
./run_histogram_grid.sh  # Interrupted after point 50
./run_histogram_grid.sh  # Resumes from point 51
```

To force fresh start:
```bash
# Delete old cache and restart
rm histogram_outputs/*.npz
./run_histogram_grid.sh
```

## Environment Requirements

- Python 3.7+
- numpy, scipy, matplotlib (usually in pymc_env)
- `save_population_histograms_sobol_sweep.py` in same directory

Test setup:
```bash
python3 -c "import numpy, scipy, matplotlib; print('✓ Dependencies OK')"
./run_histogram_grid.sh --help
```

## Performance Notes

- **Base Sobol vs. Whitened Sobol**: Whitened resweep focuses on high-likelihood regions but takes ~2× longer. Good compromise: 256 base + 128 whitened.
- **Nsim scaling**: Doubling Nsim approximately doubles runtime but reduces histogram noise.
- **Model complexity**: Replenishment + accretion models are ~1.5-2× slower than pure viscous/MHD.
- **Typical throughput**: ~100-200 parameter points per minute (depends on Nsim and model).
