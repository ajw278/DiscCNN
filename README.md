# DisCNN

**DisCNN** is a Bayesian population-fitting framework for protoplanetary disc observations.
It fits analytic disc evolution models to observed accretion rates and dust masses of Herbig Ae/Be stars by training a convolutional neural network (CNN) surrogate over the parameter space and then running nested sampling against the observations.

---

## Overview

Fitting a disc population model directly inside a nested sampler is expensive: each likelihood evaluation requires simulating thousands of synthetic discs.
DisCNN replaces this forward model with a fast CNN surrogate trained on a pre-computed grid of population histograms, reducing each likelihood call from seconds to milliseconds.

### Pipeline stages

```
1. Data preparation
   prepare_observed_npz_from_xlsx.py
        ↓
2. Histogram generation (Sobol parameter sweep)
   save_population_histograms_sobol_sweep.py  [run_histogram_grid.sh]
        ↓
3. Surrogate training (FiLM CNN)
   train_histogram_surrogate_film.py  [run_surrogate_training.sh]
        ↓
4. Nested sampling
   nested_sampling_surrogate.py  [run_nested_sampling.sh]
        ↓
5. Analysis & visualisation
   summarise_nested_sampling_results.py
   plot_posterior_corner.py          [run_corner_plots.sh]
   compare_best_fit_posterior.py     [run_map_comparison.sh]
   diagnose_likelihood_outliers.py
```

---

## Disc evolution models

Eight analytic models are implemented, all variants of viscous or MHD wind-driven disc evolution:

| Tag | Model |
|-----|-------|
| `VISC` | Pure viscous (similarity solution) |
| `MHD` | Pure MHD wind-driven |
| `VISC_REP` | Viscous + NHPP replenishment |
| `MHD_REP` | MHD + NHPP replenishment |
| `VISC_REP_BURST` | Viscous + replenishment + accretion burst reservoir |
| `MHD_REP_BURST` | MHD + replenishment + equivalent-timescale burst |
| `VISC_BURST` | Viscous + burst only (no net replenishment) |
| `MHD_BURST` | MHD + burst only |

Replenishment events are drawn from a non-homogeneous Poisson process (NHPP) with rate
λ(t) = (1/τ_rep,0) exp(−t/τ_SF).

---

## Surrogate architecture

The surrogate is a **FiLM-conditioned convolutional network** (`ConvFiLMSurrogate`):

- **Encoder**: two-layer MLP (width 512) mapping the parameter vector to a hidden representation
- **FiLM context**: linear projection to a context vector (dim 128) used to modulate each decoder layer
- **Decoder**: cascade of FiLM-conditioned transposed-convolution upsample blocks producing a (n_mdot × n_mass) log-probability map, plus a scalar mean disc lifetime
- **Output**: normalised 2D histogram over (log Mdot, log Mgas) + predicted mean lifetime

The surrogate operates in gas-mass space; dust masses are generated at inference time by convolving with a one-sided exponential depletion kernel parameterised by σ_dep.

---

## Likelihood

The likelihood combines three terms:

- **Detections**: joint probability P(log Mdot, log Mdust) evaluated by interpolating the surrogate prediction convolved with the depletion kernel
- **Upper limits**: joint survival probability — the total probability that dust mass falls below the upper limit at the observed Mdot
- **Lifetime constraint**: fraction of the population with non-zero disc mass consistent with the observed stellar age distribution

Sources HD 158643 (51 Oph) and BD−06 1253 are excluded from the fit by default; see `notes_excluded_sources.tex`.

---

## Installation

```bash
pip install numpy scipy matplotlib torch dynesty numba tqdm openpyxl
```

Numba is optional but strongly recommended for replenishment/bursting models: it JIT-compiles the per-disc event loops, giving ~50–100× speedup at small τ_rep,0.

---

## Quick start

### 1. Prepare observations

```bash
python prepare_observed_npz_from_xlsx.py \
    --input Herbig_data/herbig_observations.xlsx \
    --out Herbig_data/herbig_observations_d500pc.npz
```

### 2. Generate training histograms

```bash
./run_histogram_grid.sh --n-sobol 512 --nsim 30000
```

To regenerate only specific models:

```bash
./run_histogram_grid.sh \
    --models mhd viscous_replenished mhd_replenished \
             viscous_replenished_accreting mhd_replenished_accreting \
             viscous_bursting mhd_bursting \
    --n-sobol 512 --nsim 30000
```

### 3. Train surrogates

```bash
./run_surrogate_training.sh
```

### 4. Run nested sampling

```bash
./run_nested_sampling.sh
```

Runs both depletion (`dep`) and no-depletion (`nodep`) variants for all 8 models by default.
Pass `--exclude SOURCE_NAME` to omit specific sources from the fit.

### 5. Summarise results

```bash
python summarise_nested_sampling_results.py
./run_corner_plots.sh
./run_map_comparison.sh
```

---

## Parameter space

| Parameter | Symbol | Range | Models |
|-----------|--------|-------|--------|
| `log10_median_mgas0` | log⟨M_gas,0⟩ | [−4, −0.3] | all |
| `sigma_mgas0_dex` | σ_Mgas,0 | [0.05, 1.5] | all |
| `log10_median_timescale_myr` | log⟨t_ν⟩ or log⟨t_acc⟩ | [log(0.01), 1.0] | all |
| `sigma_timescale_dex` | σ_t | [0, 1.2] | all |
| `sigma_dust_depletion_dex` | σ_dep | [0, 1.0] | all (nested sampling only) |
| `log10_extra_wind_mdot_gas_msunyr` | log Ṁ_wind | [−9.5, −6.5] | VISC variants |
| `log10_f_m` | log f_M | [log(0.001), log(50)] | MHD variants |
| `omega` | ω | [0, 2] | MHD |
| `log10_tau_rep0_myr` | log τ_rep,0 | [log(0.01), log(5)] | replenishment variants |
| `log10_tau_sf_myr` | log τ_SF | [log(0.5), log(5)] | replenishment variants |
| `log10_median_delta_mgas0` | log⟨ΔM_gas,0⟩ | [−3, −1] | replenishment variants |
| `sigma_delta_mgas_dex` | σ_ΔM | [0, 1.5] | replenishment variants |
| `log10_tau_burst_myr` | log τ_burst | [log(0.1), log(5)] | burst variants |

---

## Key source files

| File | Role |
|------|------|
| `disc_analytic_models_revised.py` | Analytic disc physics + Numba JIT kernels |
| `disc_population_models_revised.py` | Population synthesis wrapper |
| `save_population_histograms_sobol_sweep.py` | Sobol sweep → training histograms |
| `train_histogram_surrogate_film.py` | FiLM CNN surrogate training |
| `nested_sampling_surrogate.py` | Likelihood + dynesty nested sampling |
| `compare_best_fit_posterior.py` | MAP comparison: surrogate vs direct model |
| `plot_posterior_corner.py` | Corner plots of posterior samples |
| `summarise_nested_sampling_results.py` | Summary table of all model fits |
| `diagnose_likelihood_outliers.py` | Per-source log-likelihood breakdown |
| `parameter_labels.py` | Centralised LaTeX labels for all parameters |
| `mpl_setup.py` | Shared matplotlib configuration |
| `prepare_observed_npz_from_xlsx.py` | Convert Excel observations to NPZ |

---

## Output directories

| Directory | Contents |
|-----------|----------|
| `histogram_outputs/` | Training histograms (NPZ, one per model) |
| `surrogate_outputs/` | Trained surrogate weights + configs |
| `nested_outputs/` | Posterior samples with dust depletion |
| `nested_outputs_nodep/` | Posterior samples, depletion fixed at zero |
| `nested_summary/` | Summary tables and plots |
| `corner_plots/` | Per-model posterior corner plots |
| `outlier_diagnostics/` | Per-source likelihood breakdown plots |
| `docs/` | Paper draft (LaTeX) |
| `archive/` | Superseded scripts and old outputs |
