#!/usr/bin/env python3
"""Compare best-fit posterior sample against a direct forward model simulation.

Takes the sample with the highest log-likelihood from a nested sampling run
(posterior_samples.npz), runs the forward population model directly at those
parameters (including dust depletion), and overlays it against the surrogate
prediction and the observations.

Layout (one figure, 2×2 panels):
  [0,0]  Surrogate prediction  (log_mdot × log_mdust, gas-space marginalised over depletion)
  [0,1]  Direct simulation     (same axes, dust masses applied object-by-object)
  [1,0]  Residual              (surrogate − direct, diverging colormap)
  [1,1]  Observations scatter  (with surrogate contours for context)

Usage
-----
  python compare_best_fit_posterior.py \\
      --posterior nested_outputs/viscous/posterior_samples.npz \\
      --surrogate-dir surrogate_outputs/viscous/ \\
      --model viscous \\
      --obs Herbig_data/herbig_observations_d500pc.npz

  # Use more simulated objects for smoother direct histogram:
  python compare_best_fit_posterior.py ... --n-sim 50000
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
from scipy.ndimage import gaussian_filter

from parameter_labels import format_param, param_label_short
from save_population_histograms_sobol_sweep import (
    HistogramSpec,
    build_2d_histogram_and_lifetime,
    canonical_model_name,
    param_specs_for_model,
    _simulator_from_params,
)
from train_histogram_surrogate_film import load_surrogate, predict
from disc_population_models_revised import (
    load_observed_npz,
    PopulationHyperParams,
    PopulationSimulator,
)
from disc_analytic_models_revised import (
    draw_smooth_depletion_tail,
    gas_to_apparent_dust_mass,
)

from mpl_setup import *

MODEL_TAGS: Dict[str, str] = {
    "viscous":                       r"\texttt{VISC}",
    "mhd":                           r"\texttt{MHD}",
    "viscous_replenished":           r"\texttt{VISC\_REP}",
    "mhd_replenished":               r"\texttt{MHD\_REP}",
    "viscous_replenished_accreting": r"\texttt{VISC\_REP\_BURST}",
    "mhd_replenished_accreting":     r"\texttt{MHD\_REP\_BURST}",
    "viscous_bursting":              r"\texttt{VISC\_BURST}",
    "mhd_bursting":                  r"\texttt{MHD\_BURST}",
}

_LABEL_FS  = 10   # axis label fontsize
_TICK_FS   = 9    # tick label fontsize
_LEG_FS    = 9    # legend fontsize
_TITLE_FS  = 10   # panel title fontsize


# ─────────────────────────────────────────────────────────────────────────────
# Direct simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_direct(
    model_name: str,
    theta_surr: np.ndarray,   # surrogate-space params (no depletion)
    sigma_dep: float,         # sigma_dust_depletion_dex
    param_specs: list,
    cfg: dict,
    n_sim: int,
    log10_dtg: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run the direct forward model and return dust-space 2D histogram.

    Returns
    -------
    hist_dust  : (n_mdot, n_mass) normalised density in (log_mdot, log_mdust) space
    hist_gas   : (n_mdot, n_mass) normalised density in (log_mdot, log_mgas) space
    lifetime   : mean disc lifetime in Myr
    """
    spec_cfg = cfg["histogram_spec"]
    age_max  = float(spec_cfg["age_max"])

    # Convert internal coords → physical params
    params = {sp.name: sp.from_internal(float(xi))
              for xi, sp in zip(theta_surr, param_specs)}

    sim, kwargs = _simulator_from_params(model_name, params, n_sim, seed, age_max)

    # Override depletion with the fitted value
    hyper = sim.hyper
    sim_with_dep = PopulationSimulator(PopulationHyperParams(
        n_objects=hyper.n_objects,
        age_max_myr=hyper.age_max_myr,
        log10_median_mgas0=hyper.log10_median_mgas0,
        sigma_mgas0_dex=hyper.sigma_mgas0_dex,
        log10_median_timescale_myr=hyper.log10_median_timescale_myr,
        sigma_timescale_dex=hyper.sigma_timescale_dex,
        dust_to_gas_ratio=10.0 ** log10_dtg,
        sigma_dust_depletion_dex=sigma_dep,
        seed=seed,
    ))
    result = sim_with_dep.simulate(**kwargs)

    gas    = result.gas_mass_msun          # (n_sim,)
    mdot   = result.mdot_star_msun_per_yr  # (n_sim,)
    mdust  = result.apparent_dust_mass_msun  # gas × dtg × depletion

    # Spec for the gas-mass histogram (same binning as surrogate)
    n_mdot = int(cfg["n_mdot"])
    n_mass = int(cfg["n_mass"])
    spec = HistogramSpec(
        mdot_min  = float(spec_cfg["mdot_min"]),
        mdot_max  = float(spec_cfg["mdot_max"]),
        mdot_nbins = n_mdot,
        mass_min  = float(spec_cfg["mass_min"]),
        mass_max  = float(spec_cfg["mass_max"]),
        mass_nbins = n_mass,
        age_max   = age_max,
        lifetime_threshold_log10 = float(spec_cfg.get("lifetime_threshold_log10", -9.5)),
    )
    edges = spec.bin_edges()

    # Gas-space histogram (matches surrogate output)
    counts_gas, lifetime = build_2d_histogram_and_lifetime(gas, mdot, spec)

    # Dust-space histogram: bin (log_mdot, log_mdust) directly
    mdust_min = 10.0 ** float(spec_cfg["mass_min"])
    mdot_min  = 10.0 ** float(spec_cfg["mdot_min"])
    mask      = (mdot > mdot_min) & (mdust > mdust_min)

    if np.any(mask):
        log_mdot  = np.log10(np.clip(mdot[mask],  1e-300, None))
        log_mdust = np.log10(np.clip(mdust[mask], 1e-300, None))
        counts_dust, _, _ = np.histogram2d(
            log_mdot, log_mdust,
            bins=[edges["mdot"], edges["mass"]],
        )
    else:
        counts_dust = np.zeros((n_mdot, n_mass), dtype=float)

    return counts_dust.astype(float), counts_gas.astype(float), lifetime


# ─────────────────────────────────────────────────────────────────────────────
# Surrogate dust-space prediction
# ─────────────────────────────────────────────────────────────────────────────

def surrogate_dust_histogram(
    surr_model,
    cfg: dict,
    theta_surr: np.ndarray,
    sigma_dep: float,
    log10_dtg: float,
    smooth_sigma: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Return the surrogate prediction marginalised over the depletion kernel.

    The surrogate predicts p(log_mdot, log_mgas).  We convolve the gas mass
    axis with the exponential depletion kernel to obtain p(log_mdot, log_mdust).

    Returns
    -------
    dust_density : (n_mdot, n_mass)  probability density in dust-mass space
    lifetime_myr : float
    """
    p_2d, lifetime_myr = predict(surr_model, cfg, theta_surr)  # (n_mdot, n_mgas)

    if smooth_sigma > 0:
        p_2d = gaussian_filter(p_2d, sigma=float(smooth_sigma),
                               mode="constant", cval=0.0)

    spec_cfg   = cfg["histogram_spec"]
    n_mass     = int(cfg["n_mass"])
    mass_edges = np.linspace(float(spec_cfg["mass_min"]),
                             float(spec_cfg["mass_max"]), n_mass + 1)
    mass_cents = 0.5 * (mass_edges[:-1] + mass_edges[1:])  # log10 gas mass bin centres
    d_mass     = mass_edges[1] - mass_edges[0]

    if sigma_dep < 1e-6:
        # Zero scatter: dust = gas × dtg  → shift mass axis by log10_dtg
        # The histogram shape is the same; axis label changes.
        dust_density = p_2d / max(p_2d.sum() * d_mass * d_mass, 1e-300)
        return dust_density, lifetime_myr

    # Marginalise: for each gas bin j, smear probability to lower dust bins.
    # dust_j_k = P(depletion moves bin j to dust bin k)
    # delta[j, k] = mass_cents[j] + log10_dtg - mass_cents[k]
    # kernel[j, k] = (1/sigma) * exp(-delta/sigma)  for delta >= 0, else 0
    delta = (mass_cents[:, None]          # gas bins  (n_gas, 1)
             + log10_dtg
             - mass_cents[None, :])       # dust bins (1, n_dust)
    kernel = np.where(delta >= 0,
                      (1.0 / sigma_dep) * np.exp(-delta / sigma_dep),
                      0.0)               # (n_gas, n_dust)
    kernel *= d_mass                     # integrate over dust bins

    # p_2d is (n_mdot, n_gas); kernel is (n_gas, n_dust)
    # dust_pred[i, k] = sum_j p_2d[i, j] * kernel[j, k]
    dust_pred = p_2d @ kernel            # (n_mdot, n_dust)

    total = dust_pred.sum() * d_mass * d_mass
    dust_density = dust_pred / max(total, 1e-300)

    return dust_density, lifetime_myr


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _plot_hist2d(ax, density, mdot_edges, mass_edges, vmin=None, vmax=None,
                 cmap="viridis", title="", xlabel=True, ylabel=True):
    """pcolormesh of a 2D density array.  x = mass, y = mdot."""
    im = ax.pcolormesh(
        mass_edges, mdot_edges,
        density,
        cmap=cmap, vmin=vmin, vmax=vmax,
        shading="flat", rasterized=True,
    )
    ax.set_title(title, fontsize=_TITLE_FS)
    if xlabel:
        ax.set_xlabel(r"$\log(M_\mathrm{dust}\,/\,M_\odot)$", fontsize=_LABEL_FS)
    if ylabel:
        ax.set_ylabel(r"$\log(\dot{M}_\star\,/\,M_\odot\,\mathrm{yr}^{-1})$",
                      fontsize=_LABEL_FS)
    ax.tick_params(labelsize=_TICK_FS)
    return im


def _overlay_obs(ax, obs, log10_dtg: float, mdot_edges, mass_edges):
    """Scatter observed (mdot, mdust) over an existing axes, with error bars."""
    logmdot      = np.asarray(obs.logmdot,          float)
    logmdust     = np.asarray(obs.logmdust,         float)
    logmdot_err  = np.asarray(obs.logmdot_err_dex,  float)
    logmdust_err = np.asarray(obs.logmdust_err_dex, float)
    is_det       = np.asarray(obs.mdust_is_det,     bool)

    # Clip to axes range with a margin
    md_lo, md_hi = mdot_edges[0], mdot_edges[-1]
    ms_lo, ms_hi = mass_edges[0], mass_edges[-1]
    in_range = (np.isfinite(logmdot) & np.isfinite(logmdust)
                & (logmdot >= md_lo - 0.5) & (logmdot <= md_hi + 0.5)
                & (logmdust >= ms_lo - 0.5) & (logmdust <= ms_hi + 0.5))

    det = in_range & is_det
    ul  = in_range & ~is_det

    if det.any():
        xerr = np.where(np.isfinite(logmdust_err[det]) & (logmdust_err[det] > 0),
                        logmdust_err[det], 0.0)
        yerr = np.where(np.isfinite(logmdot_err[det])  & (logmdot_err[det] > 0),
                        logmdot_err[det],  0.0)
        ax.errorbar(logmdust[det], logmdot[det],
                    xerr=xerr, yerr=yerr,
                    fmt="none", ecolor="0.75", elinewidth=0.6, capsize=1.5,
                    zorder=4)
        ax.scatter(logmdust[det], logmdot[det],
                   c="white", edgecolors="black", s=18, lw=0.6,
                   zorder=5, label="detected")
    if ul.any():
        yerr_ul = np.where(np.isfinite(logmdot_err[ul]) & (logmdot_err[ul] > 0),
                           logmdot_err[ul], 0.0)
        ax.errorbar(logmdust[ul], logmdot[ul],
                    xerr=None, yerr=yerr_ul,
                    fmt="none", ecolor="0.75", elinewidth=0.6, capsize=1.5,
                    zorder=4)
        ax.scatter(logmdust[ul], logmdot[ul],
                   c="none", edgecolors="grey", s=18, marker="<", lw=0.6,
                   zorder=5, label="UL")


def _param_text(ax, model_name, param_names, theta_surr, sigma_dep,
                lifetime_surr, lifetime_dir, logl_map, log_evidence, jsd):
    """Render best-fit info as a single multi-column box spanning the axes width."""
    ax.axis("off")

    tag = MODEL_TAGS.get(model_name, model_name)

    # Column 0: model identity + fit statistics
    col0 = [
        f"${tag}$  —  MAP fit",
        "",
        f"$\\ln\\mathcal{{L}}_{{\\rm MAP}}$ = {logl_map:.2f}",
        f"$\\ln Z$ = {log_evidence:.2f}",
        f"JSD = {jsd:.4f} / {math.log(2):.4f} nats",
        "",
        f"Lifetime (surrogate): {lifetime_surr:.2f} Myr",
        f"Lifetime (direct):    {lifetime_dir:.2f} Myr",
    ]

    # Parameter columns split evenly
    all_params = (
        [(n, v) for n, v in zip(param_names, theta_surr)]
        + [("sigma_dust_depletion_dex", sigma_dep)]
    )
    mid = math.ceil(len(all_params) / 2)
    col1 = [format_param(n, v) for n, v in all_params[:mid]]
    col2 = [format_param(n, v) for n, v in all_params[mid:]]

    # Single background box spanning the axes
    bg = mpatches.FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle="round,pad=0.01",
        transform=ax.transAxes, clip_on=False,
        fc="white", ec="grey", lw=0.8, zorder=0,
    )
    ax.add_patch(bg)

    kw = dict(transform=ax.transAxes, fontsize=10, family="monospace",
              va="top", ha="left", zorder=1)
    ax.text(0.01, 0.97, "\n".join(col0), **kw)
    ax.text(0.34, 0.97, "\n".join(col1), **kw)
    ax.text(0.67, 0.97, "\n".join(col2), **kw)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare MAP posterior sample: surrogate vs direct model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--posterior",     required=True,
                    help="Path to posterior_samples.npz from nested sampling run.")
    ap.add_argument("--surrogate-dir", required=True,
                    help="Directory with best_model.pt and model_config.json.")
    ap.add_argument("--model",         required=True,
                    help="Model name or number (1-6).")
    ap.add_argument("--obs",           required=True,
                    help="Observed sample NPZ.")
    ap.add_argument("--out",           default=None,
                    help="Output PNG path (default: <posterior_dir>/map_comparison.png).")
    ap.add_argument("--n-sim",         type=int, default=100000,
                    help="Number of objects for the direct simulation.")
    ap.add_argument("--log10-dtg",     type=float, default=-2.0,
                    help="log10(dust-to-gas ratio).")
    ap.add_argument("--smooth-sigma",  type=float, default=0.5,
                    help="Gaussian smoothing (bins) applied to both histograms.")
    ap.add_argument("--seed",          type=int, default=42,
                    help="RNG seed for the direct simulation.")
    ap.add_argument("--device",        default="cpu")
    args = ap.parse_args()

    aliases = {
        "1": "viscous", "2": "mhd",
        "3": "viscous_replenished", "4": "mhd_replenished",
        "5": "viscous_replenished_accreting", "6": "mhd_replenished_accreting",
        "7": "viscous_bursting", "8": "mhd_bursting",
    }
    model_name = aliases.get(args.model.strip(), args.model.strip().lower())

    # ── Load posterior ────────────────────────────────────────────────────
    post_path = Path(args.posterior)
    post = np.load(post_path, allow_pickle=True)
    samples     = post["samples"]     # (n_samples, n_params)
    logl        = post["logl"]        # (n_samples,)
    param_names = list(post["param_names"])
    log_evidence = float(post.get("log_evidence", np.nan))

    map_idx    = int(np.argmax(logl))
    theta_map  = samples[map_idx]         # full parameter vector inc. depletion
    logl_map   = float(logl[map_idx])

    # The last parameter is sigma_dust_depletion_dex; the rest go to the surrogate
    sigma_dep   = float(theta_map[-1])
    theta_surr  = theta_map[:-1]
    n_surr      = len(theta_surr)

    print(f"Model:      {model_name}")
    print(f"MAP index:  {map_idx}  (log-likelihood = {logl_map:.3f})")
    print(f"log Z:      {log_evidence:.3f}")
    print("\nMAP parameters:")
    for name, val in zip(param_names, theta_map):
        print(f"  {name:<42s} {val:+.4f}")

    # ── Load surrogate ────────────────────────────────────────────────────
    surr_dir  = Path(args.surrogate_dir)
    surr_model, cfg = load_surrogate(surr_dir / "best_model.pt", device_str=args.device)

    # ── Get param specs for the direct model ─────────────────────────────
    age_max     = float(cfg["histogram_spec"]["age_max"])
    param_specs = param_specs_for_model(model_name, age_max)
    if len(param_specs) != n_surr:
        raise ValueError(
            f"Surrogate has {n_surr} params but param_specs has {len(param_specs)}. "
            f"Check --model matches the trained surrogate."
        )

    # ── Grid spec ─────────────────────────────────────────────────────────
    spec_cfg   = cfg["histogram_spec"]
    n_mdot     = int(cfg["n_mdot"])
    n_mass     = int(cfg["n_mass"])
    mdot_edges = np.linspace(float(spec_cfg["mdot_min"]),
                             float(spec_cfg["mdot_max"]), n_mdot + 1)
    mass_edges = np.linspace(float(spec_cfg["mass_min"]),
                             float(spec_cfg["mass_max"]), n_mass + 1)
    d_mdot     = mdot_edges[1] - mdot_edges[0]
    d_mass     = mass_edges[1] - mass_edges[0]

    # ── Surrogate dust-space prediction ───────────────────────────────────
    print("\nRunning surrogate prediction …")
    surr_dust, lifetime_surr = surrogate_dust_histogram(
        surr_model, cfg, theta_surr, sigma_dep,
        log10_dtg=args.log10_dtg, smooth_sigma=args.smooth_sigma,
    )

    # ── Direct simulation ─────────────────────────────────────────────────
    print(f"Running direct simulation (n={args.n_sim}) …")
    dir_counts_dust, dir_counts_gas, lifetime_dir = run_direct(
        model_name, theta_surr, sigma_dep,
        param_specs, cfg, args.n_sim, args.log10_dtg, args.seed,
    )

    # Normalise direct histogram to density
    dir_dust_total = dir_counts_dust.sum() * d_mdot * d_mass
    if dir_dust_total > 0:
        dir_dust_density = dir_counts_dust / dir_dust_total
    else:
        dir_dust_density = dir_counts_dust

    if args.smooth_sigma > 0:
        dir_dust_density = gaussian_filter(dir_dust_density,
                                           sigma=float(args.smooth_sigma),
                                           mode="constant", cval=0.0)
        total2 = dir_dust_density.sum() * d_mdot * d_mass
        if total2 > 0:
            dir_dust_density /= total2

    # ── Load observations ─────────────────────────────────────────────────
    obs = load_observed_npz(Path(args.obs))

    # ── Plotting ──────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 11), constrained_layout=True)
    gs  = fig.add_gridspec(3, 2, height_ratios=[0.22, 1, 1])

    ax_txt  = fig.add_subplot(gs[0, :])   # top row, full width
    ax_surr = fig.add_subplot(gs[1, 0])
    ax_dir  = fig.add_subplot(gs[1, 1])
    ax_res  = fig.add_subplot(gs[2, 0])
    ax_obs  = fig.add_subplot(gs[2, 1])

    # Colour scale anchored to surrogate peak; residual normalised by same value
    vmax = float(surr_dust.max())
    vmax = vmax if vmax > 0 else 1.0

    obs_xlim = (-6.0, -3.0)
    obs_ylim = (-9.5, -4.7)

    im0 = _plot_hist2d(ax_surr, surr_dust, mdot_edges, mass_edges,
                       vmin=0, vmax=vmax, cmap="viridis",
                       title=f"Surrogate  (lt = {lifetime_surr:.2f} Myr)")
    ax_surr.set_xlim(*obs_xlim); ax_surr.set_ylim(*obs_ylim)

    im1 = _plot_hist2d(ax_dir, dir_dust_density, mdot_edges, mass_edges,
                       vmin=0, vmax=vmax, cmap="viridis",
                       title=f"Direct model  (lt = {lifetime_dir:.2f} Myr)",
                       ylabel=False)
    ax_dir.set_xlim(*obs_xlim); ax_dir.set_ylim(*obs_ylim)

    # Residual: (surrogate − direct) / peak_density; scale ∈ [−1, 1]
    residual = (surr_dust - dir_dust_density) / vmax
    im2 = _plot_hist2d(ax_res, residual, mdot_edges, mass_edges,
                       vmin=-1, vmax=1, cmap="RdBu_r",
                       title="(Surrogate − Direct) / peak")
    ax_res.set_xlim(*obs_xlim); ax_res.set_ylim(*obs_ylim)

    # Observations panel: direct contours + scatter
    dir_vmax = float(dir_dust_density.max())
    dir_vmax = dir_vmax if dir_vmax > 0 else 1.0
    contour_levels = np.linspace(0.05 * dir_vmax, dir_vmax, 6)
    ax_obs.contourf(
        0.5 * (mass_edges[:-1] + mass_edges[1:]),
        0.5 * (mdot_edges[:-1] + mdot_edges[1:]),
        dir_dust_density,
        levels=contour_levels, cmap="Blues", alpha=0.6, extend="min",
    )
    _overlay_obs(ax_obs, obs, args.log10_dtg, mdot_edges, mass_edges)
    ax_obs.set_xlim(*obs_xlim)
    ax_obs.set_ylim(*obs_ylim)
    ax_obs.set_title("Direct model + observations", fontsize=_TITLE_FS)
    ax_obs.set_xlabel(r"$\log(M_\mathrm{dust}\,/\,M_\odot)$", fontsize=_LABEL_FS)
    ax_obs.set_ylabel(r"$\log(\dot{M}_\star\,/\,M_\odot\,\mathrm{yr}^{-1})$",
                      fontsize=_LABEL_FS)
    ax_obs.tick_params(labelsize=_TICK_FS)
    leg = ax_obs.legend(fontsize=_LEG_FS, loc="upper right")

    # Colourbars pinned directly to each panel via inset axes
    for im, ax, label in [
        (im0, ax_surr, "probability density"),
        (im1, ax_dir,  "probability density"),
        (im2, ax_res,  "(Surrogate − Direct) / surrogate peak"),
    ]:
        cax = ax.inset_axes([1.03, 0.0, 0.04, 1.0])
        fig.colorbar(im, cax=cax, label=label)

    # Jensen-Shannon divergence (true JSD, bounded in [0, ln2] ≈ [0, 0.693] nats)
    eps = 1e-300
    p = surr_dust.ravel() + eps
    q = dir_dust_density.ravel() + eps
    p /= p.sum();  q /= q.sum()
    m = 0.5 * (p + q)
    jsd = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))

    # Top header panel
    _param_text(ax_txt, model_name, param_names[:-1], theta_surr, sigma_dep,
                lifetime_surr, lifetime_dir, logl_map, log_evidence, jsd)

    out_path = Path(args.out) if args.out else post_path.parent / "map_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved → {out_path}")
    print(f"JSD (surrogate vs direct): {jsd:.5f} / {math.log(2):.5f} nats  "
          f"({100*jsd/math.log(2):.1f}% of maximum)")


if __name__ == "__main__":
    main()
