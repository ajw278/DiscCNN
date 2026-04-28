#!/usr/bin/env python3
"""
Produce a corner plot for a nested-sampling posterior.

Reads posterior_samples.npz (and optionally a second posterior for overlay)
and produces a full corner plot with:

  - Diagonal:      1D marginal KDE, median + 1σ credible interval marked,
                   prior boundaries shown as dashed vertical lines
  - Off-diagonal:  2D filled-contour density (68% / 95% levels) with the
                   MAP point (highest-likelihood sample) marked
  - Title/legend:  log Z, best log L, model name, dep class

Usage
-----
  python plot_posterior_corner.py \\
      --posterior nested_outputs/viscous/posterior_samples.npz \\
      --outdir    corner_plots

  # Overlay dep and no-dep runs for the same model
  python plot_posterior_corner.py \\
      --posterior  nested_outputs/viscous/posterior_samples.npz \\
      --posterior2 nested_outputs_nodep/viscous/posterior_samples.npz \\
      --outdir     corner_plots

Optional
--------
  --title STR       Override the figure title
  --n-contour N     Number of contour levels (default: 2 → 68%, 95%)
  --smooth F        KDE bandwidth relative to IQR (default: 0.35)
  --dpi N           Output DPI (default: 150)
  --fmt {png,pdf}   Output format (default: png)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter

from parameter_labels import param_label_short, model_label, MODEL_DISPLAY


# ── data loading ──────────────────────────────────────────────────────────────

def load_posterior(path: Path) -> dict:
    d           = np.load(path, allow_pickle=True)
    samples     = np.asarray(d["samples"], float)
    logl        = np.asarray(d["logl"],    float)
    param_names = [str(p) for p in d["param_names"]]
    lo_int      = np.asarray(d["lo_int"],  float)
    hi_int      = np.asarray(d["hi_int"],  float)
    logz        = float(np.asarray(d["log_evidence"]))
    logzerr     = float(np.asarray(d["log_evidence_err"]))

    # Infer dep class from param names
    no_dep = "sigma_dust_depletion_dex" not in param_names

    # Try to get model name from run_config.json
    model = path.parent.name
    cfg_path = path.parent / "run_config.json"
    if cfg_path.exists():
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
            model = cfg.get("model", model)
        except Exception:
            pass

    return dict(
        samples     = samples,
        logl        = logl,
        param_names = param_names,
        lo_int      = lo_int,
        hi_int      = hi_int,
        logz        = logz,
        logzerr     = logzerr,
        no_dep      = no_dep,
        model       = model,
        path        = path,
    )


# ── KDE helpers ───────────────────────────────────────────────────────────────

def _kde1d(samples: np.ndarray, lo: float, hi: float,
           n_grid: int = 300, bw_frac: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """1-D KDE on [lo, hi] with bandwidth proportional to IQR."""
    q25, q75 = np.percentile(samples, [25, 75])
    iqr = max(q75 - q25, 1e-10)
    bw  = bw_frac * iqr
    kde = gaussian_kde(samples, bw_method=bw / samples.std(ddof=1))
    xs  = np.linspace(lo, hi, n_grid)
    ys  = kde(xs)
    return xs, ys


def _kde2d(x: np.ndarray, y: np.ndarray,
           xlim: tuple[float, float], ylim: tuple[float, float],
           n_grid: int = 80, smooth: float = 1.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-D histogram smoothed to approximate KDE density."""
    xe = np.linspace(xlim[0], xlim[1], n_grid + 1)
    ye = np.linspace(ylim[0], ylim[1], n_grid + 1)
    H, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    H = gaussian_filter(H.astype(float), sigma=smooth)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    return xc, yc, H.T           # transpose so H[iy, ix]


def _contour_levels(H: np.ndarray, fractions: tuple[float, ...]) -> list[float]:
    """Return density thresholds enclosing the given probability fractions."""
    flat = np.sort(H.ravel())[::-1]
    cumsum = np.cumsum(flat)
    cumsum /= cumsum[-1]
    levels = []
    for frac in fractions:
        idx = np.searchsorted(cumsum, frac)
        levels.append(float(flat[min(idx, len(flat) - 1)]))
    return sorted(levels)


# ── main plotting ─────────────────────────────────────────────────────────────

# Colour palette for up to two overlaid posteriors
_COLOURS = ["#2176AE", "#E84855"]   # blue, red
_ALPHA_FILL  = 0.18
_ALPHA_CONT  = 0.85
_LW_CONTOUR  = 1.2
_LW_PRIOR    = 0.9
_LW_QUANTILE = 0.8


def _param_label(name: str) -> str:
    return param_label_short(name)


def make_corner(
    posteriors: list[dict],
    labels:     list[str],
    smooth:     float = 0.35,
    n_contour:  int   = 2,
) -> plt.Figure:
    """
    Draw a corner plot for one or two posteriors.

    posteriors : list of dicts from load_posterior (1 or 2 entries)
    labels     : legend labels for each posterior
    """
    # Use the union of parameter names (primary posterior defines order)
    primary    = posteriors[0]
    param_names = primary["param_names"]
    k           = len(param_names)

    # Prior ranges: use the widest range seen across all posteriors
    lo_all = primary["lo_int"].copy()
    hi_all = primary["hi_int"].copy()
    for post in posteriors[1:]:
        for i, name in enumerate(param_names):
            if name in post["param_names"]:
                j = post["param_names"].index(name)
                lo_all[i] = min(lo_all[i], post["lo_int"][j])
                hi_all[i] = max(hi_all[i], post["hi_int"][j])

    # Small padding so prior lines don't sit exactly on axis edge
    pad   = (hi_all - lo_all) * 0.03
    xlims = [(lo_all[i] - pad[i], hi_all[i] + pad[i]) for i in range(k)]

    fig, axes = plt.subplots(k, k, figsize=(2.4 * k, 2.4 * k))
    if k == 1:
        axes = np.array([[axes]])

    fig.subplots_adjust(hspace=0.05, wspace=0.05)

    for row in range(k):
        for col in range(k):
            ax = axes[row, col]

            if col > row:
                ax.set_visible(False)
                continue

            xname = param_names[col]
            yname = param_names[row]
            xlo, xhi = xlims[col]
            ylo, yhi = xlims[row]

            for pi, (post, colour) in enumerate(zip(posteriors, _COLOURS)):
                samp = post["samples"]
                pnames = post["param_names"]

                # Get column indices for this posterior (may be missing)
                if xname not in pnames:
                    continue
                xi = pnames.index(xname)
                xs = samp[:, xi]

                if col == row:
                    # ── Diagonal: 1-D marginal ────────────────────────────
                    gx, gy = _kde1d(xs, lo_all[col], hi_all[col], bw_frac=smooth)
                    ax.plot(gx, gy, color=colour, lw=1.4, zorder=3)
                    ax.fill_between(gx, gy, alpha=_ALPHA_FILL, color=colour, zorder=2)

                    # Median + 1σ
                    p16, p50, p84 = np.percentile(xs, [16, 50, 84])
                    ymax = gy.max()
                    for pv, ls in [(p16, "--"), (p50, "-"), (p84, "--")]:
                        ax.axvline(pv, color=colour, lw=_LW_QUANTILE,
                                   ls=ls, alpha=0.8, zorder=4)

                    # Prior boundaries
                    for bv in (lo_all[col], hi_all[col]):
                        ax.axvline(bv, color="0.55", lw=_LW_PRIOR,
                                   ls=":", zorder=1)

                    ax.set_xlim(xlo, xhi)
                    ax.set_ylim(0, ymax * 1.25)
                    ax.yaxis.set_visible(False)

                else:
                    # ── Off-diagonal: 2-D density ─────────────────────────
                    if yname not in pnames:
                        continue
                    yi  = pnames.index(yname)
                    ys  = samp[:, yi]

                    xc, yc, H = _kde2d(xs, ys, (lo_all[col], hi_all[col]),
                                       (lo_all[row], hi_all[row]))

                    fracs = tuple(np.linspace(0.95, 0.68, n_contour))
                    lvls  = _contour_levels(H, fracs)

                    if len(lvls) >= 2 and lvls[-1] > lvls[0]:
                        # Add the peak as an extra level so the innermost
                        # region is also filled (not left as white background).
                        lvls_fill = sorted(set(lvls + [float(H.max()) * 1.001]))
                        n_bands   = len(lvls_fill) - 1
                        for bi in range(n_bands):
                            # Outer band lighter, inner band darker
                            alpha_i = 0.15 + 0.25 * (bi / max(n_bands - 1, 1))
                            ax.contourf(xc, yc, H,
                                        levels=[lvls_fill[bi], lvls_fill[bi + 1]],
                                        colors=[colour], alpha=alpha_i, zorder=2)
                        ax.contour(xc, yc, H, levels=lvls,
                                   colors=[colour], alpha=_ALPHA_CONT,
                                   linewidths=_LW_CONTOUR, zorder=3)

                    # Prior boundary lines
                    ax.axvline(lo_all[col], color="0.55", lw=_LW_PRIOR, ls=":", zorder=1)
                    ax.axvline(hi_all[col], color="0.55", lw=_LW_PRIOR, ls=":", zorder=1)
                    ax.axhline(lo_all[row], color="0.55", lw=_LW_PRIOR, ls=":", zorder=1)
                    ax.axhline(hi_all[row], color="0.55", lw=_LW_PRIOR, ls=":", zorder=1)

                    ax.set_xlim(xlo, xhi)
                    ax.set_ylim(ylo, yhi)

            # MAP point (highest-logl sample) for each posterior
            for pi, (post, colour) in enumerate(zip(posteriors, _COLOURS)):
                pnames = post["param_names"]
                if xname not in pnames:
                    continue
                xi  = pnames.index(xname)
                map_idx = int(np.argmax(post["logl"]))

                if col == row:
                    ax.axvline(post["samples"][map_idx, xi],
                               color=colour, lw=1.0, ls="-.", alpha=0.6, zorder=5)
                else:
                    if yname not in pnames:
                        continue
                    yi = pnames.index(yname)
                    ax.scatter(
                        post["samples"][map_idx, xi],
                        post["samples"][map_idx, yi],
                        marker="*", s=60, color=colour, zorder=6,
                        edgecolors="k", linewidths=0.4,
                    )

            # ── Axis labels (only on edges) ───────────────────────────────
            label_x = _param_label(xname)
            label_y = _param_label(yname)

            if row == k - 1:
                ax.set_xlabel(label_x, fontsize=8)
                ax.xaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))
                ax.tick_params(axis="x", labelsize=6.5, rotation=30)
            else:
                ax.xaxis.set_visible(False)

            if col == 0 and row > 0:
                ax.set_ylabel(label_y, fontsize=8)
                ax.yaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))
                ax.tick_params(axis="y", labelsize=6.5)
            elif col > 0:
                ax.yaxis.set_visible(False)

    # ── Legend and title ──────────────────────────────────────────────────────
    model_str = model_label(primary["model"])
    title_parts = [model_str]
    for post, lbl in zip(posteriors, labels):
        dep_str = "no dep." if post["no_dep"] else r"$\sigma_{\rm dep}$ free"
        title_parts.append(
            f"{lbl}  [{dep_str}]  "
            f"log Z = {post['logz']:.2f} ± {post['logzerr']:.2f}  "
            f"best log L = {float(np.nanmax(post['logl'])):.2f}"
        )
    fig.suptitle("\n".join(title_parts), fontsize=8, y=1.01)

    # Custom legend entries
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_handles = []
    for post, lbl, colour in zip(posteriors, labels, _COLOURS):
        legend_handles += [
            Patch(facecolor=colour, alpha=0.5, label=lbl),
            Line2D([0], [0], color="0.55", lw=_LW_PRIOR, ls=":",
                   label="Prior boundary"),
            Line2D([0], [0], color=colour, lw=_LW_QUANTILE, ls="--",
                   label="16th/84th pct."),
            Line2D([0], [0], color=colour, lw=1.0, ls="-.",
                   label="MAP"),
        ]
        break   # one set of style entries is enough; colours distinguish posteriors

    # Place legend in the top-right corner of the upper-right hidden cell
    ax_legend = axes[0, k - 1] if k > 1 else axes[0, 0]
    ax_legend.set_visible(True)
    ax_legend.axis("off")
    ax_legend.legend(handles=legend_handles, fontsize=7,
                     loc="center", framealpha=0.9)

    return fig


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--posterior",  required=True,
                    help="Path to posterior_samples.npz (primary).")
    ap.add_argument("--posterior2", default=None,
                    help="Optional second posterior to overlay (e.g. nodep run).")
    ap.add_argument("--outdir",     default="corner_plots",
                    help="Output directory (default: corner_plots).")
    ap.add_argument("--title",      default=None,
                    help="Override figure title.")
    ap.add_argument("--label",      default=None,
                    help="Legend label for primary posterior (default: dep/nodep inferred).")
    ap.add_argument("--label2",     default=None,
                    help="Legend label for second posterior.")
    ap.add_argument("--n-contour",  type=int, default=2,
                    help="Number of 2-D contour levels (default: 2 → 68%%, 95%%).")
    ap.add_argument("--smooth",     type=float, default=0.35,
                    help="KDE bandwidth as fraction of IQR (default: 0.35).")
    ap.add_argument("--dpi",        type=int, default=150)
    ap.add_argument("--fmt",        default="png", choices=["png", "pdf"])
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    p1   = load_posterior(Path(args.posterior))
    posts = [p1]
    if args.posterior2:
        posts.append(load_posterior(Path(args.posterior2)))

    # Build legend labels
    def _auto_label(post: dict) -> str:
        return "no dep." if post["no_dep"] else r"$\sigma_{\rm dep}$ free"

    label1 = args.label  or _auto_label(p1)
    labels = [label1]
    if len(posts) > 1:
        labels.append(args.label2 or _auto_label(posts[1]))

    fig = make_corner(posts, labels,
                      smooth=args.smooth, n_contour=args.n_contour)

    if args.title:
        fig.suptitle(args.title, fontsize=8, y=1.01)

    # Output filename encodes model + dep class
    dep_tag = "_".join(
        ("nodep" if p["no_dep"] else "dep") for p in posts
    )
    out_stem = f"corner_{p1['model']}_{dep_tag}"
    if len(posts) > 1:
        out_stem = f"corner_{p1['model']}_overlay"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{out_stem}.{args.fmt}"

    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
