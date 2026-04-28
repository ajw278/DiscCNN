# Quick Reference: Common Grid Commands

## One-Liners for Common Tasks

### Test/Validation
```bash
# Quick sanity check (all models, minimal data)
./run_histogram_grid.sh --n-sobol 8 --nsim 500

# Single model test
./run_histogram_grid.sh --n-sobol 16 --nsim 1000 --models viscous
```

### Production Grids
```bash
# Balanced (medium speed, good quality)
./run_histogram_grid.sh --n-sobol 256 --nsim 10000 --lifetime 30.0

# High resolution (slower, cleaner)
./run_histogram_grid.sh --n-sobol 512 --nsim 20000

# Fast approximation (testing, troubleshooting)
./run_histogram_grid.sh --n-sobol 64 --nsim 3000
```

### Specific Model Subsets
```bash
# Pure models only (fastest)
./run_histogram_grid.sh --models viscous mhd

# Replenishment models only
./run_histogram_grid.sh --models viscous_replenished mhd_replenished

# Only accreting models
./run_histogram_grid.sh --models viscous_replenished_accreting mhd_replenished_accreting

# Replenishment comparison
./run_histogram_grid.sh --models viscous viscous_replenished viscous_replenished_accreting
```

### Custom Science Configurations
```bash
# Low accretion-rate focus
./run_histogram_grid.sh \
  --hist-mdot-min -12.0 --hist-mdot-max -3.5 --hist-mdot-nbins 96

# Fine mass resolution
./run_histogram_grid.sh \
  --hist-mass-min -6.5 --hist-mass-max -0.5 --hist-mass-nbins 128

# Extended age range
./run_histogram_grid.sh --lifetime 50.0

# Conservative bins (memory-efficient)
./run_histogram_grid.sh \
  --hist-mdot-nbins 32 --hist-mass-nbins 32 --hist-age-nbins 20
```

### Output Management
```bash
# Named run for specific science
./run_histogram_grid.sh \
  --outdir ./results_lowmdot \
  --hist-mdot-min -12.0 --hist-mdot-max -4.0

# Save with timestamp (avoid overwrites)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
./run_histogram_grid.sh --outdir ./results_$TIMESTAMP

# Archive previous results before new run
mkdir -p ./archive_$(date +%Y%m%d)
mv histogram_outputs/*.npz ./archive_$(date +%Y%m%d)/
./run_histogram_grid.sh
```

### Reproducibility
```bash
# Fixed seed (for exact reproduction)
./run_histogram_grid.sh --seed 42

# Re-run default configuration exactly as before
./run_histogram_grid.sh --seed 123 --n-sobol 256 --nsim 10000 --lifetime 30.0
```

---

## Expected Runtime Estimates

| Config | N. Points | Time | Size |
|--------|-----------|------|------|
| Test   | 16 points | 1 min | 10 MB |
| Quick  | 64 points | 3 min | 30 MB |
| Standard | 256 points | 15-20 min | 100-150 MB |
| High res | 512 points | 30-40 min | 200-300 MB |

(Rough estimates for all 6 models, Nsim=10000, typical desktop hardware)

---

## Batch Processing Multiple Grids

### Sequential (safe, simple)
```bash
# Run different science configurations one after another
./run_histogram_grid.sh --outdir ./results_baseline --n-sobol 256
./run_histogram_grid.sh --outdir ./results_fineMdot --hist-mdot-nbins 128
./run_histogram_grid.sh --outdir ./results_extendedAge --lifetime 50.0
```

### Parallel (faster, requires care)
```bash
# Run independent grids in background
(./run_histogram_grid.sh --models viscous mhd --outdir ./results_pure &)
(./run_histogram_grid.sh --models viscous_replenished mhd_replenished --outdir ./results_repl &)
wait
```

---

## Visualization Workflows

### After running grid, visualize all models
```bash
mkdir -p ./figs
for npz in histogram_outputs/*.npz; do
    base=$(basename "$npz" _histograms.npz)
    python3 visualize_population_histograms.py "$npz" \
        --point 0 \
        --output "./figs/${base}_sample.png"
done
```

### Compare all models side-by-side at same parameter point
```bash
python3 << 'EOF'
import subprocess
import os

npz_files = sorted([f for f in os.listdir('histogram_outputs') if f.endswith('.npz')])

for point in [0, 10, 50]:  # Compare points 0, 10, 50
    for npz in npz_files:
        model = npz.replace('histograms_', '').replace('_grid_histograms.npz', '')
        subprocess.run([
            'python3', 'visualize_population_histograms.py',
            f'histogram_outputs/{npz}',
            '--point', str(point),
            '--output', f'figs/{model}_point{point}.png'
        ])
EOF
```

---

## Troubleshooting Quick Fixes

```bash
# Check that all required scripts exist
ls -la *.py *.sh | grep -E "(save_population|visualize|run_histogram)"

# Verify Python environment
conda activate pymc_env && python3 -c "import numpy, scipy, matplotlib; print('OK')"

# Check disk space for output
du -sh ./histogram_outputs/ || echo "Empty directory"

# List generated files with sizes
ls -lh histogram_outputs/*.npz 2>/dev/null | awk '{print $9, "→", $5}'

# Test visualization on one file
python3 visualize_population_histograms.py histogram_outputs/histograms_viscous_*.npz --point 0
```
