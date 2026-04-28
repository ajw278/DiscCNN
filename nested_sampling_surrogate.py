#!/usr/bin/env python3
"""Nested sampling posterior for disc population parameters using a trained surrogate.

Uses PyMultiNest (default) or dynesty to recover P(theta | data).
MultiNest is installed via conda-forge; the script auto-configures
DYLD_FALLBACK_LIBRARY_PATH on macOS so no manual environment setup is needed.
Use --sampler dynesty to fall back to the pure-Python sampler.

Likelihood terms
----------------
  1. Joint (log_mdot, log_gas_mass) distribution
     The surrogate predicts a normalised 2D probability map p_2d over
     (log10_mdot, log10_gas_mass).  Apparent dust mass relates to gas mass by
         log10(mdust) = log10(mgas) + log10(dtg),  default dtg=0.01 → offset -2 dex
     - Detected sources:  log p(log_mdot_obs, log_mgas_obs)  via bilinear interpolation
     - Dust upper limits: log P(log_mgas ≤ UL | log_mdot_obs)  via conditional row CDF

  2. Lifetime constraint
     The surrogate predicts mean_lifetime_myr directly.  An asymmetric log-normal
     (split-normal in log space) is evaluated at the predicted lifetime.
     Constraint supplied via:
       (a) ArviZ/PyMC NetCDF trace (--lifetime-nc), or
       (b) explicit percentiles  (--tau16 --tau50 --tau84)

Prior: uniform in the same internal-coordinate box used during Sobol training.
       Bounds are read from the training NPZ metadata (stored alongside the surrogate).

Outputs (in --out directory)
    run_config.json         settings used
    posterior_samples.npz   physical-space samples, log-likelihoods, log-evidence
    corner_plot.png         corner / marginal distribution plot

Usage
-----
  python nested_sampling_surrogate.py \\
      --model viscous \\
      --surrogate-dir surrogate_outputs/viscous/ \\
      --obs   Herbig_data/herbig_observations_d500pc.npz \\
      --tau16 3.83 --tau50 4.58 --tau84 5.56

  # Use dynesty instead (pure Python, no Fortran library needed):
  python nested_sampling_surrogate.py --sampler dynesty  ...

  # Run all six models:
  for m in viscous mhd viscous_replenished mhd_replenished \\
            viscous_replenished_accreting mhd_replenished_accreting; do
    python nested_sampling_surrogate.py --model $m \\
        --surrogate-dir surrogate_outputs/$m/ \\
        --obs Herbig_data/herbig_observations_d500pc.npz \\
        --tau16 3.83 --tau50 4.58 --tau84 5.56 \\
        --out nested_outputs/$m/ &
  done
  wait
"""

import argparse
import json
import math
import os
import warnings
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from train_histogram_surrogate_film import load_surrogate, predict
from disc_population_models_revised import load_observed_npz, ObsData


# ─────────────────────────────────────────────────────────────────────────────
# IMF helpers
# ─────────────────────────────────────────────────────────────────────────────

def kroupa_imf_median_mass(m_lo: float, m_hi: float) -> float:
    """Median stellar mass drawn from a Kroupa (2001) IMF in [m_lo, m_hi] M_sun.

    The Kroupa IMF is  ξ(M) ∝ M^{-α}  with piecewise slopes and continuity:
      α = 0.3  for  0.01 ≤ M < 0.08 M_sun
      α = 1.3  for  0.08 ≤ M < 0.50 M_sun
      α = 2.3  for  0.50 ≤ M         (Salpeter-like; all Herbig masses land here)

    The continuity constants k_i satisfy k_{i} * M_b^{-α_i} = k_{i+1} * M_b^{-α_{i+1}}
    at each break mass M_b, so k_{i+1} = k_i * M_b^{α_{i+1} - α_i}.

    For the default Herbig range [1.5, 4.0] M_sun (entirely Salpeter) the
    k constants cancel and the median works out to ≈ 2.12 M_sun.
    """
    # Piecewise definition
    breaks = [0.01, 0.08, 0.50, math.inf]
    alphas = [0.3,  1.3,  2.3]

    # Continuity prefactors (k[0] = 1 by convention)
    k = [1.0]
    for i in range(len(alphas) - 1):
        k.append(k[-1] * breaks[i + 1] ** (alphas[i + 1] - alphas[i]))

    def _seg_integral(a: float, b: float, alpha: float, ki: float) -> float:
        """k_i * ∫_a^b M^{-alpha} dM"""
        if alpha == 1.0:
            return ki * math.log(b / a)
        return ki * (b ** (1 - alpha) - a ** (1 - alpha)) / (1 - alpha)

    # Accumulate per-segment weights that overlap [m_lo, m_hi]
    segs: List[Tuple[float, float, float, float]] = []   # (a, b, alpha, ki)
    total = 0.0
    for i, (alpha, seg_lo, seg_hi) in enumerate(
        zip(alphas, breaks[:-1], breaks[1:])
    ):
        a = max(m_lo, seg_lo)
        b = min(m_hi, float(seg_hi))
        if a >= b:
            continue
        w = _seg_integral(a, b, alpha, k[i])
        segs.append((a, b, alpha, k[i]))
        total += w

    if total <= 0.0:
        raise ValueError(
            f"No Kroupa IMF probability in [{m_lo}, {m_hi}] M_sun. "
            f"Check --mstar-lo / --mstar-hi."
        )

    # Walk segments until we cross the 50th percentile, then solve analytically
    half = total / 2.0
    cumulative = 0.0
    for a, b, alpha, ki in segs:
        w = _seg_integral(a, b, alpha, ki)
        if cumulative + w >= half:
            remaining = half - cumulative   # probability left to reach median
            if alpha == 1.0:
                # ki * ln(M/a) = remaining  →  M = a * exp(remaining/ki)
                m_med = a * math.exp(remaining / ki)
            else:
                # ki * (M^{1-alpha} - a^{1-alpha}) / (1-alpha) = remaining
                # M^{1-alpha} = a^{1-alpha} + remaining*(1-alpha)/ki
                exponent = 1.0 - alpha
                m_med = (a ** exponent + remaining * exponent / ki) ** (1.0 / exponent)
            return float(np.clip(m_med, a, b))
        cumulative += w

    return float(m_hi)   # fallback (shouldn't be reached)


# ─────────────────────────────────────────────────────────────────────────────
# Lifetime constraint helpers
# ─────────────────────────────────────────────────────────────────────────────

def _split_normal_logpdf(
    y: float, mu: float, sigma_lo: float, sigma_hi: float
) -> float:
    """Asymmetric normal log-pdf in y (both in log space)."""
    if not (math.isfinite(y) and math.isfinite(mu)):
        return -1e300
    if sigma_lo <= 0 or sigma_hi <= 0:
        return -1e300
    sigma = sigma_lo if y < mu else sigma_hi
    return (
        math.log(2.0 / (sigma_lo + sigma_hi))
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * ((y - mu) / sigma) ** 2
    )


def _lifetime_logpdf(
    mean_lifetime_myr: float,
    ln_mu: float, ln_sigma_lo: float, ln_sigma_hi: float,
) -> float:
    t = float(mean_lifetime_myr)
    if not math.isfinite(t) or t <= 0:
        return -1e300
    return _split_normal_logpdf(math.log(t), ln_mu, ln_sigma_lo, ln_sigma_hi)


def _constraint_from_netcdf(
    nc_path: Union[str, Path],
    *,
    direct_var: Optional[str] = None,
    tau0_var: str = "tau0_Myr",
    log_tau0_var: str = "log_tau0",
    alpha_var: Optional[str] = "alpha_tau",
    m_eval_msun: float = 1.0,
    m0_msun: float = 1.0,
) -> Tuple[float, float, float]:
    """Read a PyMC/ArviZ NetCDF trace and return (ln_mu, ln_sigma_lo, ln_sigma_hi).

    The trace is expected to contain a power-law lifetime model
        τ(M★) = τ₀ × (M★ / M₀)^α
    where τ₀ (`tau0_Myr` variable) and α (`alpha_tau` variable) are posterior
    draws, and M₀ is the reference mass `m0_msun`.

    The lifetime is evaluated at `m_eval_msun`, which should be set to the
    median stellar mass of the observed sample (see `kroupa_imf_median_mass`).
    The posterior percentiles of τ(M_eval) are then used as the constraint.

    If `direct_var` is provided and found in the trace, that variable is used
    directly as the lifetime draws (no power-law evaluation is performed).
    """
    import arviz as az
    idata = az.from_netcdf(str(nc_path))

    def _get(name: str) -> Optional[np.ndarray]:
        if "posterior" not in idata.groups() or name not in idata.posterior:
            return None
        return np.asarray(idata.posterior[name].values, float).reshape(-1)

    draws = None
    if direct_var:
        d = _get(direct_var)
        if d is not None:
            draws = d

    if draws is None:
        tau0 = _get(tau0_var)
        if tau0 is None:
            lt = _get(log_tau0_var)
            if lt is None:
                raise KeyError(
                    f"Lifetime variable not found: tried '{direct_var}', "
                    f"'{tau0_var}', '{log_tau0_var}'."
                )
            tau0 = np.exp(lt)
        alpha = _get(alpha_var) if alpha_var else None
        if alpha is not None:
            n = min(tau0.size, alpha.size)
            mass_ratio = float(m_eval_msun) / float(m0_msun)
            draws = tau0[:n] * mass_ratio ** alpha[:n]
            print(f"  Power-law lifetime evaluated at M★ = {m_eval_msun:.3f} M_sun  "
                  f"(M₀ = {m0_msun:.1f} M_sun,  mass ratio = {mass_ratio:.3f})")
        else:
            draws = tau0
            print(f"  No power-law index found ('{alpha_var}'); using τ₀ directly.")

    draws = draws[np.isfinite(draws) & (draws > 0)]
    if draws.size < 10:
        raise RuntimeError("Too few valid lifetime posterior draws after filtering.")

    tau16, tau50, tau84 = np.percentile(draws, [16, 50, 84])
    return _make_constraint(tau16, tau50, tau84)


def _make_constraint(tau16: float, tau50: float, tau84: float
                     ) -> Tuple[float, float, float]:
    ln_mu       = math.log(tau50)
    ln_sigma_lo = math.log(tau50 / tau16)
    ln_sigma_hi = math.log(tau84 / tau50)
    print(f"  Lifetime constraint:  tau50 = {tau50:.2f}  [{tau16:.2f}, {tau84:.2f}] Myr")
    return ln_mu, ln_sigma_lo, ln_sigma_hi


# ─────────────────────────────────────────────────────────────────────────────
# Interpolation helpers
# ─────────────────────────────────────────────────────────────────────────────



# ─────────────────────────────────────────────────────────────────────────────
# Core likelihood
# ─────────────────────────────────────────────────────────────────────────────

def build_loglike(
    *,
    surr_model:         torch.nn.Module,
    cfg:                dict,
    obs:                ObsData,
    lo_int:             np.ndarray,
    hi_int:             np.ndarray,
    ln_mu:              float,
    ln_sigma_lo:        float,
    ln_sigma_hi:        float,
    n_surrogate_params: int,
    log10_dtg:          float = -2.0,
    lifetime_weight:    float = 1.0,
    smooth_sigma:       float = 0.5,
    mdot_floor:         float = -12.0,
    no_depletion:       bool  = False,
) -> Callable:
    """Return a log-likelihood function  loglike(theta_internal) -> float.

    When no_depletion=False (default), theta_internal has length
    n_surrogate_params + 1: the first n_surrogate_params elements are passed to
    the surrogate, and the last element is sigma_dust_depletion_dex >= 0.

    When no_depletion=True, theta_internal has length n_surrogate_params; the
    depletion scale is fixed at 0 (dust = gas × 10^log10_dtg exactly).

    The surrogate predicts in (log_mdot, log_mgas) space.  To compare with
    dust mass observations we marginalise the gas mass distribution over the
    depletion kernel:

      Detection at (mdot_obs, mdust_obs):
        P ∝ ∫ density(mdot_obs, mgas) · (1/σ) · exp(−δ/σ) d_mgas
            where δ = mgas + log10_dtg − mdust_obs  (must be ≥ 0)

      Dust upper limit (mdot_obs, UL_dust):
        P(mdust ≤ UL | mdot_obs) = Σ_k row_k · P(δ_k ≥ mgas_k + log10_dtg − UL) · d_mgas
                                  / Σ_k row_k · d_mgas
        where P(δ ≥ x) = exp(−x/σ) for x > 0, 1 for x ≤ 0
    """
    spec   = cfg["histogram_spec"]
    n_mdot = cfg["n_mdot"]
    n_mass = cfg["n_mass"]

    mdot_edges = np.linspace(spec["mdot_min"], spec["mdot_max"], n_mdot + 1)
    mass_edges = np.linspace(spec["mass_min"], spec["mass_max"], n_mass + 1)
    mass_cents = 0.5 * (mass_edges[:-1] + mass_edges[1:])   # (n_mgas,)
    d_mdot     = mdot_edges[1] - mdot_edges[0]
    d_mass     = mass_edges[1] - mass_edges[0]

    # Pre-filter observed data — keep raw dust masses (conversion is theta-dependent)
    logmdot  = np.asarray(obs.logmdot,       float)
    logmdust = np.asarray(obs.logmdust,      float)
    is_det   = np.asarray(obs.mdust_is_det,  bool)

    valid = np.isfinite(logmdot) & (logmdot >= float(mdot_floor))

    det_mask     = valid & is_det & np.isfinite(logmdust)
    obs_mdot_det = logmdot[det_mask]
    obs_mdust_det = logmdust[det_mask]

    ul_mask      = valid & (~is_det) & np.isfinite(logmdust)
    obs_mdot_ul  = logmdot[ul_mask]
    obs_mdust_ul = logmdust[ul_mask]

    n_det = int(det_mask.sum())
    n_ul  = int(ul_mask.sum())
    print(f"  Observations: {n_det} detections, {n_ul} dust upper limits "
          f"(mdot floor {mdot_floor:.1f} dex)")

    # Pre-compute per-UL delta arrays: depletion needed for each gas bin to produce
    # the upper-limit dust mass.  Used in the survival-probability integral.
    if n_ul > 0:
        # (N_ul, n_mgas)
        delta_ul = mass_cents[None, :] + log10_dtg - obs_mdust_ul[:, None]

    # Boolean mask of mdot bins that are entirely above the accretion threshold.
    # The threshold is the same one used to define the survival fraction / lifetime.
    # Bins whose upper edge is at or below the threshold represent dead discs and
    # should be excluded from the fitted distribution (renormalised away).
    lifetime_threshold = float(spec.get("lifetime_threshold_log10", -9.5))
    alive_mdot_mask = (mdot_edges[1:] > lifetime_threshold)  # (n_mdot,) bool
    # Column mask for broadcasting: (n_mdot, 1)
    alive_mdot_mask_2d = alive_mdot_mask[:, None]

    # ── Gaussian measurement-uncertainty weights (pre-computed once) ──────────
    # For each source we replace sharp row-interpolation with a Gaussian-weighted
    # sum over bin centres.  Sources whose uncertainties are NaN or zero fall back
    # to a near-delta function (width = 0.1 × bin size).
    mdot_cents = 0.5 * (mdot_edges[:-1] + mdot_edges[1:])   # (n_mdot,)
    _floor_mdot = d_mdot * 0.1
    _floor_mass = d_mass * 0.1

    def _gauss_row_weights(obs_vals, obs_errs, bin_cents, floor):
        """Normalised Gaussian weights over bins.  Returns (N, n_bins)."""
        errs = np.where(np.isfinite(obs_errs) & (obs_errs > 0), obs_errs, floor)
        z = (bin_cents[None, :] - obs_vals[:, None]) / errs[:, None]
        w = np.exp(-0.5 * z * z)
        s = w.sum(axis=1, keepdims=True)
        return np.where(s > 0, w / s, 1.0 / bin_cents.size)

    if n_det > 0:
        logmdot_err_det  = np.asarray(obs.logmdot_err_dex,  float)[det_mask]
        logmdust_err_det = np.asarray(obs.logmdust_err_dex, float)[det_mask]
        w_mdot_det = _gauss_row_weights(obs_mdot_det,  logmdot_err_det,
                                        mdot_cents, _floor_mdot)   # (N_det, n_mdot)
        w_dust_det = _gauss_row_weights(obs_mdust_det, logmdust_err_det,
                                        mass_cents, _floor_mass)   # (N_det, n_mass)

    if n_ul > 0:
        logmdot_err_ul = np.asarray(obs.logmdot_err_dex, float)[ul_mask]
        w_mdot_ul = _gauss_row_weights(obs_mdot_ul, logmdot_err_ul,
                                       mdot_cents, _floor_mdot)    # (N_ul, n_mdot)

    # Gas-to-dust delta matrix (sigma_dep-independent; pre-computed for efficiency).
    # delta_gtd[k, l] = mass_cents[k] + log10_dtg − mass_cents[l]
    # Positive value means gas bin k can be depleted to land in dust bin l.
    delta_gtd = mass_cents[:, None] + log10_dtg - mass_cents[None, :]  # (n_mgas, n_dust)

    eps = 1e-300
    surr_model.eval()

    def loglike(theta: np.ndarray) -> float:
        theta_surr = theta[:n_surrogate_params]
        sigma_dep  = 0.0 if no_depletion else float(theta[n_surrogate_params])

        # Surrogate forward pass (disc-model params only, in gas-mass space)
        try:
            p_2d, lifetime_myr = predict(surr_model, cfg, theta_surr)
        except Exception:
            return -1e300

        if not np.isfinite(p_2d).all() or not math.isfinite(lifetime_myr):
            return -1e300

        # Gaussian smoothing
        if smooth_sigma > 0:
            p_sm = gaussian_filter(p_2d, sigma=float(smooth_sigma),
                                   mode="constant", cval=0.0)
        else:
            p_sm = p_2d

        # Zero out bins below the accretion threshold and renormalise.
        # This restricts the fitted distribution to the observable (alive) population,
        # consistent with the lifetime criterion used during training.
        p_sm = p_sm * alive_mdot_mask_2d

        total = p_sm.sum()
        if total <= 0:
            return -1e300
        density = p_sm / (total * d_mdot * d_mass)   # (n_mdot, n_mgas)

        # ── Pre-compute depletion kernel (shared by det and UL terms) ────────
        # dep_km[k, l] = P(gas bin k depletes into dust bin l).
        # Row sums can be < 1: the remainder is probability that has flowed to
        # dust masses below mass_min (i.e. below the survey detection floor).
        # This correctly reduces p_det for detections, and is already fully
        # captured by the UL survival function which returns 1 for any gas bin
        # whose undepleted dust falls below the UL threshold.
        if sigma_dep >= 1e-6:
            dep_km = np.where(delta_gtd >= 0,
                              (1.0 / sigma_dep) * np.exp(-delta_gtd / sigma_dep),
                              0.0) * d_mass            # (n_mgas, n_dust)

        # ── Term 1a: detections ───────────────────────────────────────────────
        if n_det > 0:
            rows_det = w_mdot_det @ density            # (N_det, n_mgas)
            if sigma_dep < 1e-6:
                # Zero depletion: dust = mgas × dtg exactly.
                w_mass_zero = _gauss_row_weights(
                    obs_mdust_det - float(log10_dtg), logmdust_err_det,
                    mass_cents, _floor_mass,
                )                                      # (N_det, n_mass)
                p_det = np.maximum(
                    np.sum(rows_det * w_mass_zero, axis=1) * d_mass, eps)
            else:
                # Convolve gas density with depletion + dust measurement noise.
                # p_det is naturally reduced when probability leaks below mass_min,
                # correctly penalising models that deplete too many discs out of range.
                kernel_det = w_dust_det @ dep_km.T     # (N_det, n_mgas)
                p_det = np.maximum(
                    np.sum(rows_det * kernel_det, axis=1), eps)
            ll_det = float(np.sum(np.log(p_det)))
        else:
            ll_det = 0.0

        # ── Term 1b: dust upper limits ────────────────────────────────────────
        # Use the same joint-probability formulation as the detection term so
        # that both are consistent.  p_ul = P(mdot_n, dust ≤ UL_n) — this is
        # NOT normalised by the marginal mdot probability.
        #
        # For the depletion case the exponential CDF naturally folds in all
        # probability that has leaked below mass_min:
        #   P(dep. dust ≤ UL | gas k) = exp(-delta_ul/σ)
        #     = [prob in (mass_min, UL)] + [prob leaked below mass_min]
        # so no separate tracking of leaked probability is needed.
        if n_ul > 0:
            rows_ul = w_mdot_ul @ density              # (N_ul, n_mgas)
            if sigma_dep < 1e-6:
                # No depletion: dust = mgas + log10_dtg exactly.
                # p_ul = P(mdot_n, mgas ≤ ul_mgas) — unnormalised joint CDF.
                cumrows_ul = np.cumsum(rows_ul, axis=1) * d_mass   # (N_ul, n_mgas)
                ul_mgas = obs_mdust_ul - float(log10_dtg)
                p_ul = np.array([
                    float(np.interp(ul, mass_cents, cumrows_ul[n],
                                    left=0.0, right=float(cumrows_ul[n, -1])))
                    for n, ul in enumerate(ul_mgas)
                ])
            else:
                # survival[n, k] = P(dust ≤ UL | gas bin k), including all
                # probability that has flowed to dust masses below mass_min.
                survival = np.where(delta_ul <= 0, 1.0,
                                    np.exp(-delta_ul / sigma_dep))  # (N_ul, n_mgas)
                # Joint probability — no division by row_totals.
                p_ul = np.sum(rows_ul * survival, axis=1) * d_mass  # (N_ul,)
            ll_ul = float(np.sum(np.log(np.maximum(p_ul, eps))))
        else:
            ll_ul = 0.0

        # ── Term 2: lifetime constraint ───────────────────────────────────────
        ll_life = float(lifetime_weight) * _lifetime_logpdf(
            lifetime_myr, ln_mu, ln_sigma_lo, ln_sigma_hi,
        )

        ll = ll_det + ll_ul + ll_life
        return float(ll) if math.isfinite(ll) else -1e300

    return loglike


# ─────────────────────────────────────────────────────────────────────────────
# Sampler wrappers
# ─────────────────────────────────────────────────────────────────────────────

def run_dynesty(
    loglike:     Callable,
    lo_int:      np.ndarray,
    hi_int:      np.ndarray,
    n_params:    int,
    *,
    n_live:      int   = 400,
    dlogz:       float = 0.5,
    sample:      str   = "rwalk",   # "rwalk" handles multimodality well
    seed:        int   = 42,
    print_every: int   = 500,
) -> dict:
    """Run dynesty dynamic nested sampling. Returns result dict."""
    import dynesty

    scale = hi_int - lo_int

    def prior_transform(u: np.ndarray) -> np.ndarray:
        """Map unit cube to internal-space parameter box."""
        return lo_int + u * scale

    print(f"  Starting dynesty (n_live={n_live}, dlogz={dlogz}, sample={sample})")

    # dynesty 3.x expects a numpy Generator for rstate
    sampler = dynesty.DynamicNestedSampler(
        loglike,
        prior_transform,
        ndim   = n_params,
        sample = sample,
        rstate = np.random.default_rng(int(seed)),
    )
    sampler.run_nested(
        nlive_init     = n_live,
        dlogz_init     = dlogz,
        print_progress = True,
    )
    return sampler.results


def run_multinest(
    loglike:     Callable,
    lo_int:      np.ndarray,
    hi_int:      np.ndarray,
    n_params:    int,
    *,
    prefix:      str,
    n_live:      int   = 400,
    evidence_tol: float = 0.3,
    sampling_eff: float = 0.3,
    multimodal:  bool  = True,
    max_iter:    int   = 0,
    seed:        int   = -1,
) -> dict:
    """Run PyMultiNest. Returns dict with samples and log-evidence.

    On macOS the MultiNest shared library lives in the conda environment's lib/
    directory.  We set DYLD_FALLBACK_LIBRARY_PATH before importing pymultinest
    so that ctypes can find libmultinest.dylib without requiring the user to
    pre-set environment variables.
    """
    # Ensure libmultinest.dylib is discoverable on macOS via conda-forge install
    import sys
    if sys.platform == "darwin":
        import sysconfig
        lib_dir = sysconfig.get_config_var("prefix")
        if lib_dir:
            lib_dir = os.path.join(lib_dir, "lib")
            current = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            if lib_dir not in current:
                os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = (
                    lib_dir + (":" + current if current else "")
                )

    try:
        import pymultinest
    except ImportError:
        raise ImportError(
            "pymultinest is not importable.  Either install it and compile "
            "MultiNest, or use --sampler dynesty."
        )

    scale = hi_int - lo_int

    def mn_prior(cube, ndim, nparams):
        for i in range(ndim):
            cube[i] = lo_int[i] + cube[i] * scale[i]

    def mn_loglike(cube, ndim, nparams):
        theta = np.array([cube[i] for i in range(ndim)])
        return loglike(theta)

    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    pymultinest.run(
        mn_loglike, mn_prior, n_dims=n_params,
        outputfiles_basename = prefix,
        n_live_points        = n_live,
        evidence_tolerance   = evidence_tol,
        sampling_efficiency  = sampling_eff,
        multimodal           = multimodal,
        max_iter             = max_iter,
        seed                 = seed,
        verbose              = True,
        resume               = True,
        write_output         = True,
        log_zero             = -1e100,
        init_MPI             = False,
    )
    analyzer = pymultinest.Analyzer(n_params=n_params,
                                    outputfiles_basename=prefix)
    stats    = analyzer.get_stats()
    data     = analyzer.get_equal_weighted_posterior()  # (n, n_params+1)
    return {
        "samples":          data[:, :n_params],      # already physical (after prior)
        "logwt":            np.zeros(len(data)),
        "logl":             data[:, n_params],
        "logz":             float(stats["global evidence"]),
        "logzerr":          float(stats["global evidence error"]),
        "_from_multinest":  True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing
# ─────────────────────────────────────────────────────────────────────────────

def save_results(
    out_dir:     Path,
    results,             # dynesty Results object or dict from multinest wrapper
    param_names: List[str],
    lo_int:      np.ndarray,
    hi_int:      np.ndarray,
    from_dynesty: bool = True,
) -> None:
    """Save NPZ posterior + corner plot."""
    if from_dynesty:
        from dynesty import utils as dutils
        # Equal-weight resampling.  dynesty >= 2.0 resample_equal returns only
        # samples; older versions return (samples, logl).  Resample consistently
        # by drawing a shared index array so both arrays stay in sync.
        weights = np.exp(results.logwt - results.logz[-1])
        weights = weights / weights.sum()
        rng = np.random.default_rng(0)
        idx = rng.choice(len(results.samples), size=len(results.samples),
                         replace=True, p=weights)
        samples_eq = results.samples[idx]
        logl_eq    = results.logl[idx]
        logz     = float(results.logz[-1])
        logzerr  = float(results.logzerr[-1])
    else:
        samples_eq = results["samples"]
        logl_eq    = results["logl"]
        logz       = results["logz"]
        logzerr    = results["logzerr"]

    np.savez_compressed(
        out_dir / "posterior_samples.npz",
        samples      = samples_eq,
        logl         = logl_eq,
        param_names  = np.array(param_names),
        log_evidence = np.float64(logz),
        log_evidence_err = np.float64(logzerr),
        lo_int       = lo_int,
        hi_int       = hi_int,
    )
    n_samp = len(samples_eq)
    print(f"  Posterior samples: {n_samp}")
    print(f"  log Z = {logz:.3f} ± {logzerr:.3f}")
    print(f"  Saved → {out_dir/'posterior_samples.npz'}")

    # Print median + 68% CI for each parameter
    print("\n  Posterior summaries (median [16th, 84th]):")
    for i, name in enumerate(param_names):
        p16, p50, p84 = np.percentile(samples_eq[:, i], [16, 50, 84])
        print(f"    {name:<45s}  {p50:+.3f}  [{p16:+.3f}, {p84:+.3f}]")

    # Corner plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        try:
            import corner
            fig = corner.corner(
                samples_eq,
                labels       = param_names,
                quantiles    = [0.16, 0.50, 0.84],
                show_titles  = True,
                title_kwargs = {"fontsize": 8},
                label_kwargs = {"fontsize": 8},
            )
        except ImportError:
            # Fallback: 1-D marginals only
            n = len(param_names)
            ncols = min(n, 4)
            nrows = math.ceil(n / ncols)
            fig, axes = plt.subplots(nrows, ncols,
                                     figsize=(4 * ncols, 3 * nrows),
                                     constrained_layout=True)
            axes = np.atleast_1d(axes).ravel()
            for i, (ax, name) in enumerate(zip(axes, param_names)):
                ax.hist(samples_eq[:, i], bins=40, edgecolor="none")
                p16, p50, p84 = np.percentile(samples_eq[:, i], [16, 50, 84])
                ax.axvline(p50, color="red", lw=1.5)
                ax.axvspan(p16, p84, alpha=0.2, color="red")
                ax.set_xlabel(name, fontsize=7)
                ax.set_title(f"{p50:.3g} +{p84-p50:.2g} -{p50-p16:.2g}", fontsize=7)
            for ax in axes[n:]:
                ax.axis("off")

        fig.suptitle(f"log Z = {logz:.2f} ± {logzerr:.2f}", fontsize=11, y=1.01)
        fig.savefig(out_dir / "corner_plot.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"  Corner plot → {out_dir/'corner_plot.png'}")
    except Exception as e:
        print(f"  [warn] Plotting failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Bounds loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_bounds_from_npz(model_name: str, hint_dirs: List[Path]
                           ) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Search for the training NPZ for this exact model and return bounds."""
    for d in hint_dirs:
        if not d.is_dir():
            continue
        # Exact-match patterns: require the model name to be surrounded by
        # word boundaries (underscore or string start/end), not just a substring.
        for npz in d.glob("*.npz"):
            stem = npz.stem  # e.g. "viscous_grid_histograms" or "histograms_viscous"
            # Accept if model_name appears as a whole token in the stem
            parts = stem.replace("-", "_").split("_")
            # Reconstruct model tokens (model name may contain underscores)
            stem_no_common = stem.replace("grid", "").replace("histograms", "").replace("__", "_").strip("_")
            # The model name should match exactly after removing common suffixes
            # Simplest: require that all words of model_name appear consecutively
            if model_name.replace("_", " ") in stem_no_common.replace("_", " "):
                # But exclude names that are strictly longer (e.g. viscous matches
                # viscous_replenished). Check the residual after removing model_name.
                residual = stem_no_common.replace(model_name, "").strip("_")
                # If the residual contains another model-specific word, skip
                model_specific_words = {"replenished", "accreting", "mhd"}
                if any(w in residual for w in model_specific_words):
                    continue
                try:
                    data      = np.load(npz, allow_pickle=True)
                    meta      = json.loads(str(data["meta"]))
                    bounds    = np.asarray(meta["bounds_int"], float)
                    names     = [p["name"] for p in meta["param_specs"]]
                    print(f"  Parameter bounds loaded from {npz.name}  "
                          f"({len(names)} params)")
                    return bounds[:, 0], bounds[:, 1], names
                except Exception as e:
                    print(f"  [warn] Could not read {npz}: {e}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Nested sampling posterior for disc population parameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--model",          required=True,
                    help="Model name or number (1-6).")
    ap.add_argument("--surrogate-dir",  required=True,
                    help="Directory with best_model.pt and model_config.json.")
    ap.add_argument("--obs",            required=True,
                    help="Observed sample NPZ.")

    lt = ap.add_mutually_exclusive_group(required=True)
    lt.add_argument("--lifetime-nc",  default=None,
                    help="ArviZ/PyMC NetCDF trace for lifetime posterior.")
    lt.add_argument("--tau50", type=float, default=None,
                    help="Median disc lifetime [Myr] (use with --tau16, --tau84).")

    ap.add_argument("--tau16",          type=float, default=None)
    ap.add_argument("--tau84",          type=float, default=None)

    ap.add_argument("--mstar-lo",       type=float, default=1.5,
                    help="Lower stellar mass [M_sun] for Kroupa IMF median "
                         "(used when --lifetime-nc is provided). Default: 1.5")
    ap.add_argument("--mstar-hi",       type=float, default=4.0,
                    help="Upper stellar mass [M_sun] for Kroupa IMF median "
                         "(used when --lifetime-nc is provided). Default: 4.0")
    ap.add_argument("--m0-msun",        type=float, default=1.0,
                    help="Reference mass M₀ in the power-law τ = τ₀(M★/M₀)^α. "
                         "Must match the value used when fitting the NetCDF trace."
                         " Default: 1.0")

    ap.add_argument("--log10-dtg",          type=float, default=-2.0,
                    help="log10(standard dust-to-gas ratio), default -2 (= 0.01).")
    ap.add_argument("--sigma-depletion-hi", type=float, default=1.0,
                    help="Upper bound on sigma_dust_depletion_dex (lower bound is 0).  "
                         "Scale of the exponential depletion distribution; 0 = no scatter.")
    ap.add_argument("--no-depletion",  action="store_true",
                    help="Fix sigma_dust_depletion_dex = 0 (no depletion scatter); "
                         "removes it as a free parameter.  Dust = gas × 10^log10_dtg exactly.")
    ap.add_argument("--lifetime-weight",    type=float, default=1.0)
    ap.add_argument("--smooth-sigma",   type=float, default=0.5,
                    help="Gaussian smoothing (bins) on p_2d before likelihood eval.")
    ap.add_argument("--mdot-floor",     type=float, default=-12.0,
                    help="log10(Msun/yr) floor for observed accretion rates.")
    ap.add_argument("--exclude",        nargs="*", default=[],
                    help="Source names to exclude from the likelihood (e.g. 'HD 158643' "
                         "'BD-06 1253').  Names are matched case-insensitively and must "
                         "match the 'names' array in the observation NPZ.")

    ap.add_argument("--sampler",        default="multinest",
                    choices=["dynesty", "multinest"],
                    help="Nested sampler to use.")
    ap.add_argument("--n-live",         type=int,   default=400)
    ap.add_argument("--dlogz",          type=float, default=0.5,
                    help="dynesty stopping criterion: remaining log-evidence.")
    ap.add_argument("--sample",         default="rwalk",
                    help="dynesty sampling method (rwalk, slice, auto, ...).")
    ap.add_argument("--evidence-tol",   type=float, default=0.3,
                    help="PyMultiNest evidence tolerance (if --sampler multinest).")
    ap.add_argument("--seed",           type=int,   default=42)
    ap.add_argument("--out",            default=None,
                    help="Output directory (default: nested_outputs/<model>/).")
    ap.add_argument("--device",         default="cpu")
    ap.add_argument("--npz-dir",        default="histogram_outputs",
                    help="Directory to search for the training NPZ (for bounds).")
    args = ap.parse_args()

    # Canonical model name
    aliases = {
        "1": "viscous", "2": "mhd",
        "3": "viscous_replenished", "4": "mhd_replenished",
        "5": "viscous_replenished_accreting", "6": "mhd_replenished_accreting",
        "7": "viscous_bursting", "8": "mhd_bursting",
    }
    model_name = aliases.get(args.model.strip(), args.model.strip().lower())

    out_dir = Path(args.out) if args.out else Path("nested_outputs") / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Normalise excluded names once (lower-stripped) for consistent matching
    exclude_set = {n.strip().lower() for n in (args.exclude or [])}

    # ── Skip-if-complete check ────────────────────────────────────────────
    posterior_npz = out_dir / "posterior_samples.npz"
    run_cfg_path  = out_dir / "run_config.json"
    if posterior_npz.exists() and run_cfg_path.exists():
        try:
            with open(run_cfg_path) as _f:
                prev = json.load(_f)
            prev_excl = {n.strip().lower() for n in prev.get("excluded_sources", [])}
            if (prev.get("model") == model_name and
                    prev.get("no_depletion", False) == bool(args.no_depletion) and
                    prev_excl == exclude_set):
                print(f"[cache] Run already complete for {model_name} "
                      f"(no_depletion={args.no_depletion}) — skipping.")
                print(f"[cache] Posterior: {posterior_npz}")
                return
        except Exception:
            pass

    # ── Load surrogate ────────────────────────────────────────────────────
    surrogate_dir = Path(args.surrogate_dir)
    model_pt      = surrogate_dir / "best_model.pt"
    if not model_pt.exists():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {model_pt}")
    print(f"Loading surrogate from {model_pt}")
    surr_model, cfg = load_surrogate(model_pt, device_str=args.device)

    # ── Parameter bounds ──────────────────────────────────────────────────
    if "bounds_int" not in cfg:
        search_dirs = [
            Path(args.npz_dir),
            surrogate_dir,
            surrogate_dir.parent,
            Path("histogram_outputs"),
            Path("."),
        ]
        result = _load_bounds_from_npz(model_name, search_dirs)
        if result is None:
            raise RuntimeError(
                f"Could not find training NPZ for model '{model_name}' in "
                f"{[str(d) for d in search_dirs]}.\n"
                f"Pass --npz-dir to specify where the histogram NPZ files live, "
                f"or manually add 'bounds_int' to "
                f"{surrogate_dir/'model_config.json'}."
            )
        lo_int, hi_int, param_names = result
        cfg["bounds_int"]  = np.stack([lo_int, hi_int], axis=1).tolist()
        cfg["param_names"] = param_names
    else:
        bounds    = np.asarray(cfg["bounds_int"], float)
        lo_int    = bounds[:, 0]
        hi_int    = bounds[:, 1]
        param_names = cfg.get("param_names",
                               [f"p{i}" for i in range(cfg["n_params"])])

    # n_surrogate_params = number of disc-model params the surrogate was trained on.
    # sigma_dust_depletion_dex is excluded from the surrogate (it only shifts dust
    # masses, not gas masses) and is therefore fit here as an extra free parameter,
    # unless --no-depletion is set, in which case it is fixed at 0.
    n_surrogate_params = len(lo_int)
    if not args.no_depletion:
        lo_int      = np.append(lo_int,      0.0)
        hi_int      = np.append(hi_int,      args.sigma_depletion_hi)
        param_names = list(param_names) + ["sigma_dust_depletion_dex"]
        n_params    = n_surrogate_params + 1
        print(f"  Added free parameter: sigma_dust_depletion_dex "
              f"∈ [0, {args.sigma_depletion_hi}]")
    else:
        param_names = list(param_names)
        n_params    = n_surrogate_params
        print("  --no-depletion: sigma_dust_depletion_dex fixed at 0 (not a free parameter)")

    # ── Observations ──────────────────────────────────────────────────────
    obs_path = Path(args.obs)
    if not obs_path.exists():
        raise FileNotFoundError(f"Observations not found: {obs_path}")
    print(f"Loading observations from {obs_path}")
    obs = load_observed_npz(obs_path)

    # Apply source exclusions if requested
    if exclude_set:
        raw_npz   = np.load(obs_path, allow_pickle=True)
        obs_names = raw_npz["names"] if "names" in raw_npz else np.array(
            [f"obs_{i}" for i in range(len(obs.logmdot))])
        keep = np.array([n.strip().lower() not in exclude_set
                         for n in obs_names])
        excluded_found = [n for n in obs_names if n.strip().lower() in exclude_set]
        unmatched = exclude_set - {n.strip().lower() for n in excluded_found}
        if unmatched:
            print(f"  [warn] --exclude: no match found for: {sorted(unmatched)}")
        if excluded_found:
            print(f"  Excluding {len(excluded_found)} source(s) from likelihood:")
            for nm in excluded_found:
                print(f"    - {nm}")
        obs = ObsData(
            logmdust        = obs.logmdust[keep],
            mdust_is_det    = obs.mdust_is_det[keep],
            logmdot         = obs.logmdot[keep],
            logmdust_err_dex= obs.logmdust_err_dex[keep],
            logmdot_err_dex = obs.logmdot_err_dex[keep],
        )

    # ── Lifetime constraint ───────────────────────────────────────────────
    if args.lifetime_nc:
        m_eval = kroupa_imf_median_mass(args.mstar_lo, args.mstar_hi)
        print(f"  Kroupa IMF median mass in [{args.mstar_lo}, {args.mstar_hi}] M_sun"
              f" → M★_eval = {m_eval:.3f} M_sun")
        ln_mu, ln_sigma_lo, ln_sigma_hi = _constraint_from_netcdf(
            args.lifetime_nc,
            m_eval_msun = m_eval,
            m0_msun     = args.m0_msun,
        )
    else:
        if args.tau16 is None or args.tau84 is None:
            ap.error("--tau16 and --tau84 are required alongside --tau50.")
        ln_mu, ln_sigma_lo, ln_sigma_hi = _make_constraint(
            args.tau16, args.tau50, args.tau84
        )

    # ── Build likelihood ──────────────────────────────────────────────────
    loglike = build_loglike(
        surr_model          = surr_model,
        cfg                 = cfg,
        obs                 = obs,
        lo_int              = lo_int,
        hi_int              = hi_int,
        ln_mu               = ln_mu,
        ln_sigma_lo         = ln_sigma_lo,
        ln_sigma_hi         = ln_sigma_hi,
        n_surrogate_params  = n_surrogate_params,
        log10_dtg           = float(args.log10_dtg),
        lifetime_weight     = float(args.lifetime_weight),
        smooth_sigma        = float(args.smooth_sigma),
        mdot_floor          = float(args.mdot_floor),
        no_depletion        = bool(args.no_depletion),
    )

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\nModel:      {model_name}")
    print(f"Sampler:    {args.sampler}")
    print(f"n_params:   {n_params}")
    print(f"Parameters: {param_names}")
    print(f"n_live:     {args.n_live}")
    print(f"Output:     {out_dir}/\n")

    with open(out_dir / "run_config.json", "w") as f:
        json.dump({
            "model": model_name, "n_params": n_params,
            "param_names": param_names,
            "lo_int": lo_int.tolist(), "hi_int": hi_int.tolist(),
            "obs": str(obs_path.resolve()),
            "surrogate_dir": str(surrogate_dir.resolve()),
            "n_surrogate_params": n_surrogate_params,
            "log10_dtg": args.log10_dtg,
            "no_depletion": args.no_depletion,
            "sigma_depletion_hi": args.sigma_depletion_hi,
            "lifetime_weight": args.lifetime_weight,
            "smooth_sigma": args.smooth_sigma,
            "mdot_floor": args.mdot_floor,
            "excluded_sources": sorted(exclude_set),
            "ln_mu": ln_mu, "ln_sigma_lo": ln_sigma_lo, "ln_sigma_hi": ln_sigma_hi,
            "lifetime_nc": args.lifetime_nc,
            "mstar_lo": args.mstar_lo, "mstar_hi": args.mstar_hi,
            "m0_msun": args.m0_msun,
            "sampler": args.sampler, "n_live": args.n_live,
            "dlogz": args.dlogz, "seed": args.seed,
        }, f, indent=2)

    # ── Run nested sampler ────────────────────────────────────────────────
    if args.sampler == "dynesty":
        results = run_dynesty(
            loglike, lo_int, hi_int, n_params,
            n_live      = args.n_live,
            dlogz       = args.dlogz,
            sample      = args.sample,
            seed        = args.seed,
        )
        save_results(out_dir, results, param_names, lo_int, hi_int,
                     from_dynesty=True)
    else:
        prefix  = str(out_dir / "multinest_")
        results = run_multinest(
            loglike, lo_int, hi_int, n_params,
            prefix       = prefix,
            n_live       = args.n_live,
            evidence_tol = args.evidence_tol,
            seed         = args.seed,
        )
        save_results(out_dir, results, param_names, lo_int, hi_int,
                     from_dynesty=False)

    print(f"\nDone.  All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
