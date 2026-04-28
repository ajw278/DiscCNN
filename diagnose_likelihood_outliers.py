#!/usr/bin/env python3
"""Per-observation likelihood diagnostic for all nested-sampling models.

For each completed model run, loads the MAP (highest-LL) posterior sample,
re-evaluates the likelihood with per-observation breakdown, and reports the
worst-contributing sources.

Usage
-----
  python diagnose_likelihood_outliers.py \\
      --obs Herbig_data/herbig_observations_d500pc.npz \\
      --lifetime-nc simple_final.nc

  python diagnose_likelihood_outliers.py \\
      --obs Herbig_data/herbig_observations_d500pc.npz \\
      --tau16 3.57 --tau50 4.23 --tau84 5.02 \\
      --dep-dir nested_outputs \\
      --nodep-dir nested_outputs_nodep \\
      --n-worst 10 --plot
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

# Import shared utilities from the main sampling script
from nested_sampling_surrogate import (
    _constraint_from_netcdf,
    _make_constraint,
    kroupa_imf_median_mass,
    _load_bounds_from_npz,
)
from train_histogram_surrogate_film import load_surrogate, predict
from disc_population_models_revised import load_observed_npz, ObsData


# ─────────────────────────────────────────────────────────────────────────────
# Per-observation likelihood breakdown
# ─────────────────────────────────────────────────────────────────────────────

def _gauss_row_weights(obs_vals, obs_errs, bin_cents, floor):
    errs = np.where(np.isfinite(obs_errs) & (obs_errs > 0), obs_errs, floor)
    z = (bin_cents[None, :] - obs_vals[:, None]) / errs[:, None]
    w = np.exp(-0.5 * z * z)
    s = w.sum(axis=1, keepdims=True)
    return np.where(s > 0, w / s, 1.0 / bin_cents.size)


def eval_breakdown(
    *,
    surr_model:         torch.nn.Module,
    cfg:                dict,
    obs:                ObsData,
    obs_names:          np.ndarray,
    theta:              np.ndarray,          # full physical-space parameter vector
    n_surrogate_params: int,
    lo_int:             np.ndarray,
    hi_int:             np.ndarray,
    ln_mu:              float,
    ln_sigma_lo:        float,
    ln_sigma_hi:        float,
    log10_dtg:          float = -2.0,
    lifetime_weight:    float = 1.0,
    smooth_sigma:       float = 0.5,
    mdot_floor:         float = -12.0,
    no_depletion:       bool  = False,
) -> dict:
    """Return per-observation log-likelihood contributions at a given theta.

    Returns a dict with:
      'det_names', 'det_logmdot', 'det_logmdust', 'det_logl'   (detections)
      'ul_names',  'ul_logmdot',  'ul_logmdust',  'ul_logl'    (upper limits)
      'll_det', 'll_ul', 'll_life', 'll_total'                  (summed terms)
      'lifetime_myr'                                            (surrogate prediction)
    """
    spec   = cfg["histogram_spec"]
    n_mdot = cfg["n_mdot"]
    n_mass = cfg["n_mass"]

    mdot_edges = np.linspace(spec["mdot_min"], spec["mdot_max"], n_mdot + 1)
    mass_edges = np.linspace(spec["mass_min"], spec["mass_max"], n_mass + 1)
    mass_cents = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    d_mdot     = mdot_edges[1] - mdot_edges[0]
    d_mass     = mass_edges[1] - mass_edges[0]
    mdot_cents = 0.5 * (mdot_edges[:-1] + mdot_edges[1:])
    _floor_mdot = d_mdot * 0.1
    _floor_mass = d_mass * 0.1

    logmdot  = np.asarray(obs.logmdot,      float)
    logmdust = np.asarray(obs.logmdust,     float)
    is_det   = np.asarray(obs.mdust_is_det, bool)

    valid = np.isfinite(logmdot) & (logmdot >= float(mdot_floor))
    det_mask = valid & is_det  & np.isfinite(logmdust)
    ul_mask  = valid & (~is_det) & np.isfinite(logmdust)

    obs_mdot_det  = logmdot[det_mask];   obs_mdust_det = logmdust[det_mask]
    obs_mdot_ul   = logmdot[ul_mask];    obs_mdust_ul  = logmdust[ul_mask]
    n_det = int(det_mask.sum());         n_ul = int(ul_mask.sum())

    names_det = obs_names[det_mask]
    names_ul  = obs_names[ul_mask]

    logmdot_err_det  = np.asarray(obs.logmdot_err_dex,  float)[det_mask]
    logmdust_err_det = np.asarray(obs.logmdust_err_dex, float)[det_mask]
    logmdot_err_ul   = np.asarray(obs.logmdot_err_dex,  float)[ul_mask]

    w_mdot_det = _gauss_row_weights(obs_mdot_det, logmdot_err_det, mdot_cents, _floor_mdot)
    w_dust_det = _gauss_row_weights(obs_mdust_det, logmdust_err_det, mass_cents, _floor_mass)
    w_mdot_ul  = _gauss_row_weights(obs_mdot_ul,  logmdot_err_ul,  mdot_cents, _floor_mdot)

    if n_ul > 0:
        delta_ul = mass_cents[None, :] + log10_dtg - obs_mdust_ul[:, None]

    delta_gtd = mass_cents[:, None] + log10_dtg - mass_cents[None, :]

    lifetime_threshold = float(spec.get("lifetime_threshold_log10", -9.5))
    alive_mask_2d = (mdot_edges[1:] > lifetime_threshold)[:, None]

    eps = 1e-300

    # ── Surrogate forward pass ────────────────────────────────────────────────
    theta_surr = theta[:n_surrogate_params]
    sigma_dep  = 0.0 if no_depletion else float(theta[n_surrogate_params])

    surr_model.eval()
    p_2d, lifetime_myr = predict(surr_model, cfg, theta_surr)

    if smooth_sigma > 0:
        p_sm = gaussian_filter(p_2d, sigma=float(smooth_sigma),
                               mode="constant", cval=0.0)
    else:
        p_sm = p_2d

    p_sm = p_sm * alive_mask_2d
    total = p_sm.sum()
    if total <= 0:
        raise ValueError("Surrogate density is all-zero at this theta.")
    density = p_sm / (total * d_mdot * d_mass)

    # ── Depletion kernel ──────────────────────────────────────────────────────
    if sigma_dep >= 1e-6:
        dep_km = np.where(delta_gtd >= 0,
                          (1.0 / sigma_dep) * np.exp(-delta_gtd / sigma_dep),
                          0.0) * d_mass

    # ── Per-detection log-likelihood ──────────────────────────────────────────
    if n_det > 0:
        rows_det = w_mdot_det @ density
        if sigma_dep < 1e-6:
            w_mass_zero = _gauss_row_weights(obs_mdust_det - float(log10_dtg),
                                             logmdust_err_det, mass_cents, _floor_mass)
            p_det_arr = np.maximum(np.sum(rows_det * w_mass_zero, axis=1) * d_mass, eps)
        else:
            kernel_det = w_dust_det @ dep_km.T
            p_det_arr = np.maximum(np.sum(rows_det * kernel_det, axis=1), eps)
        logl_det = np.log(p_det_arr)
    else:
        logl_det = np.array([])

    # ── Per-UL log-likelihood ─────────────────────────────────────────────────
    if n_ul > 0:
        rows_ul = w_mdot_ul @ density
        if sigma_dep < 1e-6:
            cumrows_ul = np.cumsum(rows_ul, axis=1) * d_mass
            ul_mgas = obs_mdust_ul - float(log10_dtg)
            p_ul_arr = np.array([
                float(np.interp(ul, mass_cents, cumrows_ul[n],
                                left=0.0, right=float(cumrows_ul[n, -1])))
                for n, ul in enumerate(ul_mgas)
            ])
        else:
            survival = np.where(delta_ul <= 0, 1.0,
                                np.exp(-delta_ul / sigma_dep))
            p_ul_arr = np.sum(rows_ul * survival, axis=1) * d_mass
        logl_ul = np.log(np.maximum(p_ul_arr, eps))
    else:
        logl_ul = np.array([])

    # ── Lifetime ──────────────────────────────────────────────────────────────
    ln_lt = math.log(max(lifetime_myr, 1e-10))
    if ln_lt < ln_mu:
        ll_life = -0.5 * ((ln_lt - ln_mu) / ln_sigma_lo) ** 2
    else:
        ll_life = -0.5 * ((ln_lt - ln_mu) / ln_sigma_hi) ** 2
    ll_life *= float(lifetime_weight)

    return {
        "det_names":   names_det,
        "det_logmdot": obs_mdot_det,
        "det_logmdust":obs_mdust_det,
        "det_logl":    logl_det,
        "ul_names":    names_ul,
        "ul_logmdot":  obs_mdot_ul,
        "ul_logmdust": obs_mdust_ul,
        "ul_logl":     logl_ul,
        "ll_det":      float(logl_det.sum()) if n_det > 0 else 0.0,
        "ll_ul":       float(logl_ul.sum())  if n_ul  > 0 else 0.0,
        "ll_life":     ll_life,
        "ll_total":    (float(logl_det.sum()) if n_det > 0 else 0.0)
                     + (float(logl_ul.sum())  if n_ul  > 0 else 0.0)
                     + ll_life,
        "lifetime_myr": lifetime_myr,
        "sigma_dep":   sigma_dep,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Discover completed runs
# ─────────────────────────────────────────────────────────────────────────────

MODELS = [
    "viscous", "mhd",
    "viscous_replenished", "mhd_replenished",
    "viscous_replenished_accreting", "mhd_replenished_accreting",
    "viscous_bursting", "mhd_bursting",
]


def discover_runs(dep_dir: Path, nodep_dir: Path) -> list[dict]:
    runs = []
    for model in MODELS:
        for d, label in [(dep_dir, "dep"), (nodep_dir, "nodep")]:
            npz = d / model / "posterior_samples.npz"
            if not npz.exists():
                continue
            data = np.load(npz, allow_pickle=True)
            pnames = list(data["param_names"])
            no_dep = "sigma_dust_depletion_dex" not in pnames
            runs.append({
                "model":      model,
                "label":      "nodep" if no_dep else "dep",
                "npz":        npz,
                "surr_dir":   Path("surrogate_outputs") / model,
            })
    return runs


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def _print_table(bd: dict, model: str, label: str, n_worst: int) -> None:
    # Combine detections and ULs into one ranked list
    all_names  = np.concatenate([bd["det_names"],  bd["ul_names"]])
    all_mdot   = np.concatenate([bd["det_logmdot"], bd["ul_logmdot"]])
    all_mdust  = np.concatenate([bd["det_logmdust"],bd["ul_logmdust"]])
    all_logl   = np.concatenate([bd["det_logl"],   bd["ul_logl"]])
    all_type   = np.array(
        ["det"] * len(bd["det_logl"]) + ["UL"] * len(bd["ul_logl"])
    )

    order = np.argsort(all_logl)   # worst first

    med = np.median(all_logl)
    title = f"  {model}  ({label})   σ_dep={bd['sigma_dep']:.3f}  " \
            f"τ={bd['lifetime_myr']:.2f} Myr  " \
            f"LL={bd['ll_total']:.1f}  (det={bd['ll_det']:.1f}  ul={bd['ll_ul']:.1f}  " \
            f"life={bd['ll_life']:.1f})"

    print()
    print("=" * 90)
    print(title)
    print("=" * 90)
    print(f"  {'Rank':<5}  {'Name':<20}  {'Type':<4}  "
          f"{'log_mdot':>9}  {'log_mdust':>10}  {'log_LL':>8}  {'Δ_med':>8}")
    print("  " + "-" * 78)
    for rank, idx in enumerate(order[:n_worst], 1):
        print(f"  {rank:<5d}  {all_names[idx]:<20s}  {all_type[idx]:<4s}  "
              f"{all_mdot[idx]:>9.3f}  {all_mdust[idx]:>10.3f}  "
              f"{all_logl[idx]:>8.3f}  {all_logl[idx]-med:>+8.3f}")
    print(f"\n  Median log-LL per obs: {med:.3f}   "
          f"N_det={len(bd['det_logl'])}  N_ul={len(bd['ul_logl'])}")

    # Flag outliers: more than 3× IQR below the lower quartile
    q25, q75 = np.percentile(all_logl, [25, 75])
    iqr = q75 - q25
    cutoff = q25 - 3.0 * iqr
    bad = np.where(all_logl < cutoff)[0]
    if len(bad) > 0:
        print(f"\n  Extreme outliers (log-LL < Q1 − 3×IQR = {cutoff:.2f}):")
        for idx in bad[np.argsort(all_logl[bad])]:
            print(f"    {all_names[idx]:<20s}  {all_type[idx]:<4s}  "
                  f"log_LL={all_logl[idx]:.3f}  "
                  f"log_mdot={all_mdot[idx]:.3f}  log_mdust={all_mdust[idx]:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# Optional scatter plot
# ─────────────────────────────────────────────────────────────────────────────

def _make_plot(breakdowns: list[tuple[str, str, dict]], outdir: Path, fmt: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    nrows = math.ceil(len(breakdowns) / 2)
    ncols = min(len(breakdowns), 2)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 5 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, (model, label, bd) in zip(axes, breakdowns):
        all_mdot  = np.concatenate([bd["det_logmdot"], bd["ul_logmdot"]])
        all_mdust = np.concatenate([bd["det_logmdust"],bd["ul_logmdust"]])
        all_logl  = np.concatenate([bd["det_logl"],   bd["ul_logl"]])
        all_type  = np.array(["det"] * len(bd["det_logl"]) + ["UL"] * len(bd["ul_logl"]))

        vmin, vmax = np.percentile(all_logl, [5, 95])
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.cm.RdYlGn

        det_mask = all_type == "det"
        sc = ax.scatter(all_mdot[det_mask],  all_mdust[det_mask],
                        c=all_logl[det_mask], cmap=cmap, norm=norm,
                        s=60, marker="o", edgecolors="k", linewidths=0.4, zorder=3)
        ax.scatter(all_mdot[~det_mask], all_mdust[~det_mask],
                   c=all_logl[~det_mask], cmap=cmap, norm=norm,
                   s=60, marker="v", edgecolors="k", linewidths=0.4, zorder=3)

        # Label worst 5
        order = np.argsort(all_logl)
        for idx in order[:5]:
            ax.annotate(bd["det_names"][idx - len(bd["det_logl"])]
                        if idx >= len(bd["det_logl"])
                        else bd["det_names"][idx],
                        (all_mdot[idx], all_mdust[idx]),
                        fontsize=5, ha="left", va="bottom",
                        xytext=(3, 3), textcoords="offset points")

        ax.set_xlabel(r"$\log_{10}(\dot{M}\,/\,M_\odot\,\mathrm{yr}^{-1})$", fontsize=9)
        ax.set_ylabel(r"$\log_{10}(M_\mathrm{dust}\,/\,M_\odot)$", fontsize=9)
        ax.set_title(f"{model} ({label})", fontsize=9)
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                     label="log LL / obs", shrink=0.7)

    for ax in axes[len(breakdowns):]:
        ax.axis("off")

    outpath = outdir / f"likelihood_outliers.{fmt}"
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved → {outpath}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Per-observation likelihood diagnostic for all nested-sampling models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--obs",          required=True,
                    help="Observed sample NPZ.")
    ap.add_argument("--dep-dir",      default="./nested_outputs",
                    help="Root directory of depletion runs.")
    ap.add_argument("--nodep-dir",    default="./nested_outputs_nodep",
                    help="Root directory of no-depletion runs.")
    ap.add_argument("--surr-dir",     default="./surrogate_outputs",
                    help="Root directory of trained surrogates.")
    ap.add_argument("--hist-dir",     default="./histogram_outputs",
                    help="Directory containing histogram NPZ files (for bounds).")
    ap.add_argument("--n-worst",      type=int, default=10,
                    help="Number of worst observations to print per model.")
    ap.add_argument("--models",       nargs="*", default=None,
                    help="Restrict to these models (default: all).")

    lt = ap.add_mutually_exclusive_group(required=True)
    lt.add_argument("--lifetime-nc",  default=None)
    lt.add_argument("--tau50",        type=float, default=None)

    ap.add_argument("--tau16",        type=float, default=None)
    ap.add_argument("--tau84",        type=float, default=None)
    ap.add_argument("--mstar-lo",     type=float, default=1.5)
    ap.add_argument("--mstar-hi",     type=float, default=4.0)
    ap.add_argument("--m0-msun",      type=float, default=1.0)

    ap.add_argument("--log10-dtg",         type=float, default=-2.0)
    ap.add_argument("--lifetime-weight",   type=float, default=1.0)
    ap.add_argument("--smooth-sigma",      type=float, default=0.5)
    ap.add_argument("--mdot-floor",        type=float, default=-12.0)

    ap.add_argument("--use-median",  action="store_true",
                    help="Evaluate at posterior median instead of MAP (highest LL).")
    ap.add_argument("--plot",        action="store_true",
                    help="Save a scatter plot coloured by per-observation log-LL.")
    ap.add_argument("--outdir",      default="./outlier_diagnostics",
                    help="Output directory for plots.")
    ap.add_argument("--fmt",         default="png", choices=["png", "pdf"])
    args = ap.parse_args()

    # ── Lifetime constraint ───────────────────────────────────────────────────
    if args.lifetime_nc:
        m_eval = kroupa_imf_median_mass(args.mstar_lo, args.mstar_hi)
        print(f"Kroupa IMF median mass in [{args.mstar_lo}, {args.mstar_hi}] M_sun "
              f"→ M★_eval = {m_eval:.3f} M_sun")
        ln_mu, ln_sigma_lo, ln_sigma_hi = _constraint_from_netcdf(
            Path(args.lifetime_nc),
            m_eval_msun=m_eval, m0_msun=args.m0_msun,
        )
    else:
        if args.tau16 is None or args.tau84 is None:
            ap.error("--tau50 requires --tau16 and --tau84")
        ln_mu, ln_sigma_lo, ln_sigma_hi = _make_constraint(
            args.tau16, args.tau50, args.tau84)

    # ── Observations ─────────────────────────────────────────────────────────
    obs = load_observed_npz(Path(args.obs))
    raw = np.load(args.obs, allow_pickle=True)
    obs_names = raw["names"] if "names" in raw else np.array(
        [f"obs_{i}" for i in range(len(obs.logmdot))])

    # ── Discover runs ─────────────────────────────────────────────────────────
    runs = discover_runs(Path(args.dep_dir), Path(args.nodep_dir))
    if args.models:
        runs = [r for r in runs if r["model"] in args.models]
    if not runs:
        print("No completed posterior NPZ files found.  Check --dep-dir / --nodep-dir.")
        sys.exit(1)

    print(f"\nFound {len(runs)} completed run(s):")
    for r in runs:
        print(f"  {r['model']:<40s}  ({r['label']})  {r['npz']}")

    # ── Evaluate per-observation LL for each run ──────────────────────────────
    hist_dir = Path(args.hist_dir)
    breakdowns = []

    for run in runs:
        model = run["model"]
        label = run["label"]
        no_dep = label == "nodep"
        surr_dir = Path(args.surr_dir) / model

        print(f"\n{'─'*60}")
        print(f"Processing  {model}  ({label})")
        print(f"{'─'*60}")

        # Load surrogate
        pt = surr_dir / "best_model.pt"
        if not pt.exists():
            print(f"  [SKIP] Surrogate not found: {pt}")
            continue
        surr_model, cfg = load_surrogate(pt)

        # Load parameter bounds
        result = _load_bounds_from_npz(model, [hist_dir, surr_dir])
        if result is None:
            print(f"  [SKIP] Could not load parameter bounds for {model}")
            continue
        lo_int, hi_int, param_names = result
        n_surr = len(param_names)

        # Load posterior and find MAP / median sample
        post = np.load(run["npz"], allow_pickle=True)
        samples = post["samples"]    # (n_samples, n_params)
        logl    = post["logl"]       # (n_samples,)

        if args.use_median:
            theta = np.median(samples, axis=0)
            print(f"  Using posterior median  (n_samples={len(samples)})")
        else:
            map_idx = int(np.argmax(logl))
            theta   = samples[map_idx]
            print(f"  Using MAP sample  (log-LL = {logl[map_idx]:.3f}, "
                  f"index {map_idx} of {len(samples)})")

        # Print parameter values
        pnames_full = list(post["param_names"])
        print("  Parameters:")
        for name, val in zip(pnames_full, theta):
            print(f"    {name:<45s}  {val:+.4f}")

        # Evaluate breakdown
        try:
            bd = eval_breakdown(
                surr_model         = surr_model,
                cfg                = cfg,
                obs                = obs,
                obs_names          = obs_names,
                theta              = theta,
                n_surrogate_params = n_surr,
                lo_int             = lo_int,
                hi_int             = hi_int,
                ln_mu              = ln_mu,
                ln_sigma_lo        = ln_sigma_lo,
                ln_sigma_hi        = ln_sigma_hi,
                log10_dtg          = args.log10_dtg,
                lifetime_weight    = args.lifetime_weight,
                smooth_sigma       = args.smooth_sigma,
                mdot_floor         = args.mdot_floor,
                no_depletion       = no_dep,
            )
        except Exception as e:
            print(f"  [ERROR] {e}")
            continue

        _print_table(bd, model, label, args.n_worst)
        breakdowns.append((model, label, bd))

    # ── Summary across all models ─────────────────────────────────────────────
    if breakdowns:
        print()
        print("=" * 90)
        print("  Cross-model outlier summary  (sources appearing in worst-5 of any model)")
        print("=" * 90)
        from collections import Counter
        worst_counts: Counter = Counter()
        for model, label, bd in breakdowns:
            all_names = np.concatenate([bd["det_names"], bd["ul_names"]])
            all_logl  = np.concatenate([bd["det_logl"],  bd["ul_logl"]])
            order = np.argsort(all_logl)[:5]
            for idx in order:
                worst_counts[all_names[idx]] += 1
        print(f"\n  {'Source':<22}  {'# models in worst-5':>20}")
        print("  " + "-" * 45)
        for name, count in worst_counts.most_common():
            if count >= 1:
                print(f"  {name:<22}  {count:>20d}")

    # ── Optional plot ─────────────────────────────────────────────────────────
    if args.plot and breakdowns:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        _make_plot(breakdowns, outdir, args.fmt)


if __name__ == "__main__":
    main()
