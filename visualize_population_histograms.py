#!/usr/bin/env python3
"""Visualize saved 3D population histograms.

Loads NPZ files created by `save_population_histograms_sobol_sweep.py` and displays:
1. 2D heatmap of model population (log10 mdot vs log10 mass) with optional contours
2. Cumulative mass function (survival)
3. Disc fraction vs age

Optionally overlays observed data for comparison.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from mpl_setup import *

# Disable TeX rendering to avoid font issues
plt.rcParams['text.usetex'] = False

try:
    from disc_population_models_revised import load_observed_npz
except ImportError:
    from disc_population_models import load_observed_npz


def _hpd_levels_from_hist(P: np.ndarray, fracs: np.ndarray) -> np.ndarray:
    """Compute HPD contour levels from a probability distribution."""
    p = np.asarray(P, float).ravel()
    p = p[np.isfinite(p)]
    if p.size == 0:
        return np.array([], dtype=float)
    p_sorted = np.sort(p)[::-1]
    cdf = np.cumsum(p_sorted)
    levels: List[float] = []
    for f in fracs:
        i = int(np.searchsorted(cdf, f))
        i = max(0, min(i, p_sorted.size - 1))
        levels.append(float(p_sorted[i]))
    return np.asarray(levels, dtype=float)


def normalize_histogram(hist: np.ndarray) -> np.ndarray:
    """Normalize histogram to probability density."""
    total = np.sum(hist)
    if total <= 0:
        return hist
    return hist / total


def project_to_2d_mdot_mass(hist_5d: np.ndarray) -> np.ndarray:
    """Project 5D histogram to 2D (mdot x mass) by marginalizing over age and zero flags.

    Parameters
    ----------
    hist_5d : ndarray
        Shape (2, 2, n_mdot, n_mass, n_age)

    Returns
    -------
    hist_2d : ndarray
        Shape (n_mdot, n_mass) containing only (mdot>0, mass>0) objects
    """
    # Extract only positive-value objects: hist_5d[1, 1, :, :, :]
    # Marginalize over age
    hist_3d = hist_5d[1, 1, :, :, :]  # Shape (n_mdot, n_mass, n_age)
    hist_2d = np.sum(hist_3d, axis=2)  # Shape (n_mdot, n_mass)
    return hist_2d


def project_to_age(hist_5d: np.ndarray) -> np.ndarray:
    """Sum histogram over mdot, mass, and zero flags to get age distribution."""
    return np.sum(hist_5d, axis=(0, 1, 2, 3))  # Shape (n_age,)


def compute_survival_fraction(age_dist: np.ndarray) -> np.ndarray:
    """Compute disc survival fraction (1 - CDF) from age distribution."""
    total = np.sum(age_dist)
    if total <= 0:
        return np.zeros_like(age_dist, dtype=float)
    cdf = np.cumsum(age_dist)
    return 1.0 - (cdf / total)


def compute_cumulative_mass_function(hist_2d: np.ndarray, mdot_edges: np.ndarray, mass_edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute >M cumulative mass function from 2D histogram.

    Marginalizes over accretion rate and does a reverse cumsum in mass.

    Returns
    -------
    log_mass : ndarray
        log10(mass) bin centers
    survival : ndarray
        Fraction with mass > M
    """
    # Marginalize over mdot
    mass_marginal = np.sum(hist_2d, axis=0)  # Shape (n_mass,)

    # Compute 1 - CDF (survival)
    total = np.sum(mass_marginal)
    if total <= 0:
        return np.array([]), np.array([])

    cdf = np.cumsum(mass_marginal)
    survival = 1.0 - (cdf / total)

    # Bin centers
    mass_cent = 0.5 * (mass_edges[:-1] + mass_edges[1:])

    return mass_cent, survival


def plot_histograms(
    hist_5d: np.ndarray,
    meta: dict,
    obs_data=None,
    contour_fracs: Optional[List[float]] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """Create 3-panel figure with 2D heatmap, cumulative mass, and age fractions.

    Parameters
    ----------
    hist_5d : ndarray
        5D histogram (2, 2, n_mdot, n_mass, n_age)
    meta : dict
        Metadata from NPZ (includes bin edges, etc.)
    obs_data : ObsData, optional
        Observed data for overlay
    contour_fracs : list[float], optional
        Contour levels as fractions (default: [0.68, 0.95])
    title_suffix : str
        Suffix for figure title

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if contour_fracs is None:
        contour_fracs = [0.68, 0.95]

    hist_spec = meta["histogram_spec"]

    # Build bin edges
    mdot_edges = np.linspace(
        hist_spec["mdot_min"],
        hist_spec["mdot_max"],
        hist_spec["mdot_nbins"] + 1,
    )
    mass_edges = np.linspace(
        hist_spec["mass_min"],
        hist_spec["mass_max"],
        hist_spec["mass_nbins"] + 1,
    )
    age_edges = np.linspace(0.0, hist_spec["age_max"], hist_spec["age_nbins"] + 1)

    mdot_cent = 0.5 * (mdot_edges[:-1] + mdot_edges[1:])
    mass_cent = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    age_cent = 0.5 * (age_edges[:-1] + age_edges[1:])

    # Projections
    hist_2d = project_to_2d_mdot_mass(hist_5d)
    age_dist = project_to_age(hist_5d)
    survival_age = compute_survival_fraction(age_dist)
    mass_cent_cmf, survival_mass = compute_cumulative_mass_function(hist_2d, mdot_edges, mass_edges)

    # Normalize for heatmap
    P = normalize_histogram(hist_2d.T)

    # Create figure
    fig, (ax_heat, ax_cmf, ax_age) = plt.subplots(
        1, 3, figsize=(16, 4.8), constrained_layout=True
    )

    # Panel 1: 2D heatmap
    Xc, Yc = np.meshgrid(mdot_cent, mass_cent)

    levels_sorted = _hpd_levels_from_hist(P, contour_fracs)
    fracs_sorted = np.asarray(contour_fracs, float)

    if levels_sorted.size > 0 and np.all(np.diff(levels_sorted) > 0):
        Pmax = float(np.nanmax(P))
        eps = np.finfo(float).eps * max(1.0, Pmax)
        fill_levels = np.unique(np.r_[0.0, levels_sorted, Pmax + eps])
        if fill_levels.size >= 3:
            ax_heat.contourf(Xc, Yc, P, levels=fill_levels, alpha=0.18)
        cs = ax_heat.contour(Xc, Yc, P, levels=levels_sorted, linewidths=1.5)
        fmt = {lvl: f"{int(round(frac * 100))}%" for lvl, frac in zip(levels_sorted, fracs_sorted)}
        ax_heat.clabel(cs, cs.levels, inline=True, fmt=fmt, fontsize=10)
    else:
        Hplot = np.where(hist_2d.T > 0, hist_2d.T, np.nan)
        ax_heat.pcolormesh(mdot_edges, mass_edges, Hplot, shading="auto", alpha=0.6)

    # Overlay observations if provided
    if obs_data is not None:
        logmdust = np.asarray(obs_data.logmdust, float)
        logmdot = np.asarray(obs_data.logmdot, float)
        is_det = np.asarray(obs_data.mdust_is_det, bool)

        det_mask = is_det & np.isfinite(logmdust) & np.isfinite(logmdot)
        ul_mask = (~is_det) & np.isfinite(logmdust) & np.isfinite(logmdot)

        if np.any(det_mask):
            ax_heat.scatter(
                logmdot[det_mask],
                logmdust[det_mask],
                s=30,
                alpha=0.6,
                edgecolors="red",
                facecolors="none",
                linewidth=1.5,
                label="Detected",
            )

        if np.any(ul_mask):
            ax_heat.scatter(
                logmdot[ul_mask],
                logmdust[ul_mask],
                s=30,
                alpha=0.4,
                marker="v",
                edgecolors="red",
                facecolors="none",
                linewidth=1.5,
                label="Upper limits",
            )

    ax_heat.set_xlabel(r"$\log(\dot M_*\,[M_\odot\,{\rm yr}^{-1}])$")
    ax_heat.set_ylabel(r"$\log(M_{\rm gas/dust}\,[M_\odot])$")
    ax_heat.set_xlim(mdot_edges[0], mdot_edges[-1])
    ax_heat.set_ylim(mass_edges[0], mass_edges[-1])
    ax_heat.margins(x=0.0, y=0.0)
    ax_heat.legend(loc="lower left", fontsize=9)
    ax_heat.set_title("2D Population Distribution")

    # Panel 2: Cumulative mass function
    if mass_cent_cmf.size > 0:
        ax_cmf.plot(mass_cent_cmf, survival_mass, "o-", lw=2.0, label="Model")

    if obs_data is not None:
        logmdust_all = np.asarray(obs_data.logmdust, float)
        is_det_all = np.asarray(obs_data.mdust_is_det, bool)

        logmdust_valid = logmdust_all[np.isfinite(logmdust_all)]
        if logmdust_valid.size > 0:
            logmdust_sorted = np.sort(logmdust_valid)
            survival_obs = 1.0 - np.arange(1, logmdust_sorted.size + 1) / logmdust_sorted.size
            ax_cmf.step(logmdust_sorted, survival_obs, where="mid", lw=1.5, alpha=0.7, label="Observed")

    ax_cmf.set_xlabel(r"$\log(M\,[M_\odot])$")
    ax_cmf.set_ylabel(r"$P(M_{\rm dust} > M)$")
    ax_cmf.set_yscale("log")
    ax_cmf.set_ylim(1e-3, 1.05)
    ax_cmf.legend(loc="upper right", fontsize=9)
    ax_cmf.grid(True, which="both", alpha=0.3, ls=":")
    ax_cmf.set_title("Cumulative Mass Function")

    # Panel 3: Disc fraction vs age
    ax_age.step(age_edges[:-1], survival_age, where="post", lw=2.0, label="Model")

    # Reference exponential decay
    tau_ref = hist_spec["age_max"] / 2.3  # e-folding timescale
    y_ref = np.exp(-age_cent / tau_ref)
    ax_age.plot(age_cent, y_ref, "--", lw=1.5, alpha=0.6, label=f"$e^{{-t/{tau_ref:.2f}}}$")

    ax_age.set_xlim(0.0, hist_spec["age_max"])
    ax_age.set_yscale("log")
    ax_age.set_ylim(1e-2, 1.05)
    ax_age.set_xlabel("Age [Myr]")
    ax_age.set_ylabel("Disc fraction")
    ax_age.legend(loc="upper right", fontsize=9)
    ax_age.grid(True, which="both", alpha=0.3, ls=":")
    ax_age.set_title("Disc Survival Fraction")

    # Figure title
    model = meta.get("model", "unknown")
    n_base = meta.get("n_sobol_base", 0)
    n_whiten = meta.get("n_sobol_whiten", 0)
    n_total = n_base + n_whiten

    title = f"Model: {model} | {n_total} parameter points"
    if title_suffix:
        title += f" | {title_suffix}"
    fig.suptitle(title, fontsize=12)

    return fig


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Visualize saved 3D population histograms from Sobol sweep."
    )
    ap.add_argument("histogram_npz", help="NPZ file with saved histograms.")
    ap.add_argument(
        "--point",
        type=int,
        default=0,
        help="Which histogram point to visualize (default: 0).",
    )
    ap.add_argument(
        "--obs",
        type=str,
        default=None,
        help="Optional observed data NPZ file for overlay.",
    )
    ap.add_argument(
        "--contour-fracs",
        type=float,
        nargs="*",
        default=[0.68, 0.95],
        help="Contour levels as fractions.",
    )
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save figure to file instead of displaying.",
    )
    args = ap.parse_args()

    # Load histograms
    npz_path = Path(args.histogram_npz).expanduser().resolve()
    if not npz_path.exists():
        raise FileNotFoundError(f"Histogram NPZ not found: {npz_path}")

    z = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(z["meta"].tolist()))
    histograms = np.asarray(z["histograms"], float)

    point_idx = int(args.point)
    if point_idx < 0 or point_idx >= histograms.shape[0]:
        raise ValueError(
            f"Point index {point_idx} out of range [0, {histograms.shape[0] - 1}]"
        )

    hist_5d = histograms[point_idx]

    # Load observations if provided
    obs_data = None
    if args.obs is not None:
        obs_path = Path(args.obs).expanduser().resolve()
        if obs_path.exists():
            obs_data = load_observed_npz(obs_path)
            print(f"[obs] Loaded {np.sum(np.isfinite(obs_data.logmdust))} objects from {obs_path.name}")

    # Create figure
    print(f"[viz] Plotting histogram point {point_idx}/{histograms.shape[0] - 1}")
    fig = plot_histograms(
        hist_5d,
        meta,
        obs_data=obs_data,
        contour_fracs=args.contour_fracs,
        title_suffix=f"Point {point_idx}",
    )

    # Save or display
    if args.output is not None:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=150)
        print(f"[done] Saved figure to {output_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
