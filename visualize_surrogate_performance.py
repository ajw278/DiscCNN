#!/usr/bin/env python3
"""Visualise surrogate model performance after training.

Produces three figures saved to --output (PDF by default):

  training_curves.pdf     — loss, val-KL, lifetime MAE and learning rate vs epoch
  test_overview.pdf       — test KL distribution (left) + true vs predicted lifetime
                            scatter (right)
  example_comparisons.pdf — for N test examples: true 2D heatmap | predicted 2D heatmap |
                            residual, with per-example text panel showing parameters
                            (LaTeX labels) and distribution statistics

Usage
-----
  python visualize_surrogate_performance.py \\
      --surrogate-dir surrogate_outputs/viscous/ \\
      --npz            histogram_outputs/viscous_histograms.npz

  python visualize_surrogate_performance.py \\
      --surrogate-dir surrogate_outputs/viscous/ \\
      --npz            histogram_outputs/viscous_histograms.npz \\
      --val-frac 0.10 --test-frac 0.10 --seed 42 --n-examples 4
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from mpl_setup import *
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from torch.utils.data import random_split

plt.rcParams["text.usetex"] = False

try:
    from mpl_setup import *  # noqa: F401,F403
except ImportError:
    pass

from train_histogram_surrogate_film import HistogramDataset, load_surrogate
from parameter_labels import format_param, param_label


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_training_log(log_path: Path) -> Dict[str, np.ndarray]:
    rows: List[Dict] = []
    with open(log_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    if not rows:
        return {}
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _get_test_indices(
    dataset:   HistogramDataset,
    val_frac:  float,
    test_frac: float,
    seed:      int,
) -> List[int]:
    n        = len(dataset)
    n_test   = max(1, int(n * test_frac))
    n_val    = max(1, int(n * val_frac))
    n_train  = n - n_val - n_test
    _, _, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed),
    )
    return list(test_ds.indices)


def _evaluate_test_set(
    model:        torch.nn.Module,
    dataset:      HistogramDataset,
    test_indices: List[int],
    cfg:          Dict,
    device:       torch.device,
    eps:          float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on all test points.

    Returns
    -------
    kls            : (n_test,)  KL(true || pred) on the 2D histogram
    true_lifetimes : (n_test,)  true mean lifetime in Myr
    pred_lifetimes : (n_test,)  predicted mean lifetime in Myr
    """
    age_max = cfg["age_max"]
    X_mean  = torch.tensor(cfg["X_mean"], dtype=torch.float32, device=device)
    X_std   = torch.tensor(cfg["X_std"],  dtype=torch.float32, device=device)

    kls:            List[float] = []
    true_lifetimes: List[float] = []
    pred_lifetimes: List[float] = []

    model.eval()
    with torch.no_grad():
        for idx in test_indices:
            _, counts_2d, lifetime = dataset[idx]

            xn = ((dataset.X_raw[idx].to(device) - X_mean) / X_std).unsqueeze(0)
            log_p_2d, log_lt_frac = model(xn)
            log_p_2d = log_p_2d.squeeze(0).cpu().numpy()
            lt_pred  = float(log_lt_frac.exp().item()) * age_max

            c = counts_2d.numpy().ravel()
            N = c.sum()
            if N > 0:
                p = c / N
                mask = p > 0
                kls.append(float(np.sum(p[mask] * (np.log(p[mask] + eps) - log_p_2d[mask]))))

            true_lifetimes.append(float(lifetime.item()))
            pred_lifetimes.append(lt_pred)

    return np.array(kls), np.array(true_lifetimes), np.array(pred_lifetimes)


def _dist_summary(
    p_2d:        np.ndarray,
    mdot_cent:   np.ndarray,
    mass_cent:   np.ndarray,
) -> Dict[str, float]:
    """Summary statistics from a normalised 2D probability array.

    Returns median and 16th/84th percentiles of the marginal mdot and mass
    distributions, plus the fraction of probability above the histogram range
    (which is effectively zero by construction).
    """
    def weighted_percentile(x: np.ndarray, w: np.ndarray, q: float) -> float:
        order = np.argsort(x)
        cdf   = np.cumsum(w[order]) / w.sum()
        return float(np.interp(q / 100.0, cdf, x[order]))

    m_mdot = p_2d.sum(axis=1)   # marginal over mass
    m_mass = p_2d.sum(axis=0)   # marginal over mdot

    stats = {}
    for name, centres, marginal in [
        ("mdot", mdot_cent, m_mdot),
        ("mass", mass_cent, m_mass),
    ]:
        total = marginal.sum()
        if total > 0:
            stats[f"{name}_p16"] = weighted_percentile(centres, marginal, 16)
            stats[f"{name}_p50"] = weighted_percentile(centres, marginal, 50)
            stats[f"{name}_p84"] = weighted_percentile(centres, marginal, 84)
        else:
            stats[f"{name}_p16"] = float("nan")
            stats[f"{name}_p50"] = float("nan")
            stats[f"{name}_p84"] = float("nan")
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(log: Dict[str, np.ndarray], out_path: Path) -> None:
    epochs  = log["epoch"].astype(int)
    has_lt  = "val_lt_mae_myr" in log
    ncols   = 4 if has_lt else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4), constrained_layout=True)

    best_idx = int(np.argmin(log["val_loss"]))

    # Loss
    ax = axes[0]
    ax.plot(epochs, log["train_loss"], label="Train")
    ax.plot(epochs, log["val_loss"],   label="Val", ls="--")
    ax.axvline(epochs[best_idx], color="red", ls=":", lw=1.2, label=f"Best ep {epochs[best_idx]}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Loss curves")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, ls=":")

    # KL
    ax = axes[1]
    ax.plot(epochs, log["val_kl"], color="tab:orange")
    best_kl = float(log["val_kl"][best_idx])
    ax.scatter([epochs[best_idx]], [best_kl], color="red", zorder=5,
               label=f"KL = {best_kl:.4f}")
    ax.axvline(epochs[best_idx], color="red", ls=":", lw=1.2)
    ax.set_xlabel("Epoch"); ax.set_ylabel(r"KL(true $\|$ pred)")
    ax.set_title("Val KL divergence"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3, ls=":")

    # Lifetime MAE
    lr_ax_idx = 2
    if has_lt:
        ax = axes[2]
        ax.plot(epochs, log["val_lt_mae_myr"], color="tab:purple")
        best_lt = float(log["val_lt_mae_myr"][best_idx])
        ax.scatter([epochs[best_idx]], [best_lt], color="red", zorder=5,
                   label=f"MAE = {best_lt:.2f} Myr")
        ax.axvline(epochs[best_idx], color="red", ls=":", lw=1.2)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Lifetime MAE [Myr]")
        ax.set_title("Lifetime MAE"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3, ls=":")
        lr_ax_idx = 3

    # LR
    axes[lr_ax_idx].semilogy(epochs, log["lr"], color="tab:green")
    axes[lr_ax_idx].set_xlabel("Epoch"); axes[lr_ax_idx].set_ylabel("Learning rate")
    axes[lr_ax_idx].set_title("LR schedule"); axes[lr_ax_idx].grid(True, alpha=0.3, ls=":")

    fig.suptitle("Training history", fontsize=13)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Test overview: KL + lifetime calibration
# ─────────────────────────────────────────────────────────────────────────────

def plot_test_overview(
    kls:            np.ndarray,
    true_lifetimes: np.ndarray,
    pred_lifetimes: np.ndarray,
    age_max:        float,
    out_path:       Path,
) -> None:
    fig, (ax_kl, ax_lt) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    # KL histogram
    ax_kl.hist(kls, bins=40, edgecolor="white", linewidth=0.4)
    med      = np.median(kls)
    p16, p84 = np.percentile(kls, [16, 84])
    ax_kl.axvline(med, color="red", ls="--", lw=1.5, label=f"Median {med:.4f}")
    ax_kl.axvspan(p16, p84, alpha=0.15, color="red", label=f"16–84th: {p16:.3f}–{p84:.3f}")
    ax_kl.set_xlabel(r"KL(true $\|$ pred) per sample")
    ax_kl.set_ylabel("Count")
    ax_kl.set_title(f"2D histogram KL  (n = {len(kls)})")
    ax_kl.legend(fontsize=9); ax_kl.grid(True, alpha=0.3, ls=":")

    # Lifetime scatter
    mae = float(np.mean(np.abs(pred_lifetimes - true_lifetimes)))
    r   = float(np.corrcoef(true_lifetimes, pred_lifetimes)[0, 1])

    lim = (0.0, age_max * 1.02)
    hb  = ax_lt.hexbin(true_lifetimes, pred_lifetimes,
                       gridsize=40, mincnt=1, cmap="Blues", bins="log")
    ax_lt.plot(lim, lim, "r--", lw=1.5, label="1:1")
    ax_lt.set_xlim(*lim); ax_lt.set_ylim(*lim)
    ax_lt.set_xlabel("True mean lifetime [Myr]")
    ax_lt.set_ylabel("Predicted mean lifetime [Myr]")
    ax_lt.set_title(f"Lifetime calibration  (MAE = {mae:.2f} Myr,  r = {r:.3f})")
    ax_lt.legend(fontsize=9)
    plt.colorbar(hb, ax=ax_lt, label="log(count)")

    fig.suptitle("Test-set performance overview", fontsize=13)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Example comparisons
# ─────────────────────────────────────────────────────────────────────────────

def plot_example_comparisons(
    model:           torch.nn.Module,
    dataset:         HistogramDataset,
    example_indices: List[int],
    cfg:             Dict,
    device:          torch.device,
    out_path:        Path,
) -> None:
    """Four-column layout per example: True | Predicted | Residual | text panel.

    The three map panels share x and y axes (only the leftmost carries axis
    labels).  The text panel on the right lists the input parameters with
    LaTeX labels, followed by distribution statistics for both the true and
    predicted histograms.
    """
    spec        = cfg["histogram_spec"]
    n_mdot      = cfg["n_mdot"]
    n_mass      = cfg["n_mass"]
    age_max     = cfg["age_max"]
    lt_thresh   = spec.get("lifetime_threshold_log10", -9.5)
    param_names = cfg.get("param_names", [f"p{i}" for i in range(cfg["n_params"])])

    mdot_edges = np.linspace(spec["mdot_min"], spec["mdot_max"], n_mdot + 1)
    mass_edges = np.linspace(spec["mass_min"], spec["mass_max"], n_mass + 1)
    mdot_cent  = 0.5 * (mdot_edges[:-1] + mdot_edges[1:])
    mass_cent  = 0.5 * (mass_edges[:-1] + mass_edges[1:])

    X_mean = torch.tensor(cfg["X_mean"], dtype=torch.float32, device=device)
    X_std  = torch.tensor(cfg["X_std"],  dtype=torch.float32, device=device)

    n_ex = len(example_indices)
    # Wider figure: x/y aspect ratio unconstrained (map panels can be rectangular)
    fig      = plt.figure(figsize=(20, 5 * n_ex), constrained_layout=True)
    outer_gs = gridspec.GridSpec(n_ex, 1, figure=fig)

    cmap_hist = "viridis"
    cmap_res  = "RdBu_r"

    model.eval()
    with torch.no_grad():
        for row, idx in enumerate(example_indices):
            _, counts_2d, lifetime = dataset[idx]
            theta_raw = dataset.X_raw[idx].numpy()

            xn = ((dataset.X_raw[idx].to(device) - X_mean) / X_std).unsqueeze(0)
            log_p_2d, log_lt_frac = model(xn)
            log_p_2d = log_p_2d.squeeze(0).cpu().numpy()
            lt_pred  = float(log_lt_frac.exp().item()) * age_max
            lt_true  = float(lifetime.item())

            # True distribution (normalised)
            c_true = counts_2d.numpy()
            N      = c_true.sum()
            p_true = (c_true / N) if N > 0 else np.zeros_like(c_true)

            # Predicted
            p_pred = np.exp(log_p_2d).reshape(n_mdot, n_mass)

            # Summary stats
            stats_true = _dist_summary(p_true, mdot_cent, mass_cent)
            stats_pred = _dist_summary(p_pred, mdot_cent, mass_cent)

            # ── Layout: 3 map panels + 1 text panel ──────────────────────
            # Generous width_ratio for text panel to fit LaTeX parameter labels
            inner_gs = gridspec.GridSpecFromSubplotSpec(
                1, 4, subplot_spec=outer_gs[row],
                width_ratios=[1.3, 1.3, 1.3, 1.1],
                wspace=0.08,
            )
            ax_true = fig.add_subplot(inner_gs[0])
            ax_pred = fig.add_subplot(inner_gs[1])
            ax_res  = fig.add_subplot(inner_gs[2])
            ax_txt  = fig.add_subplot(inner_gs[3])

            # Share axes — pred and res follow true's limits
            ax_pred.sharex(ax_true)
            ax_pred.sharey(ax_true)
            ax_res.sharex(ax_true)
            ax_res.sharey(ax_true)

            # Only the leftmost panel carries axis labels; hide others
            ax_pred.tick_params(labelleft=False)
            ax_res.tick_params(labelleft=False)

            vmax = float(p_true.max()) if p_true.max() > 0 else 1.0

            # True
            ax_true.pcolormesh(mass_edges, mdot_edges, p_true,
                               shading="auto", cmap=cmap_hist, vmin=0, vmax=vmax)
            ax_true.set_ylabel(
                r"$\log_{10}(\dot{M}_\star\,/\,M_\odot\,{\rm yr}^{-1})$", fontsize=8)
            ax_true.set_title(f"True  (idx {idx})", fontsize=8)

            # Predicted
            ax_pred.pcolormesh(mass_edges, mdot_edges, p_pred,
                               shading="auto", cmap=cmap_hist, vmin=0, vmax=vmax)
            # Shared x-label centred on the middle panel
            ax_pred.set_xlabel(
                r"$\log_{10}(M_{\rm gas}\,/\,M_\odot)$", fontsize=8)
            ax_pred.set_title("Predicted", fontsize=8)

            # Residual
            resid  = p_pred - p_true
            absmax = float(np.abs(resid).max()) or 1e-9
            im = ax_res.pcolormesh(mass_edges, mdot_edges, resid,
                                   shading="auto", cmap=cmap_res,
                                   vmin=-absmax, vmax=absmax)
            plt.colorbar(im, ax=ax_res, fraction=0.046, pad=0.04,
                         label="pred $-$ true")
            ax_res.set_title("Residual", fontsize=8)

            # ── Text panel: parameters + statistics ───────────────────────
            ax_txt.axis("off")

            # Parameters section — formatted with LaTeX labels
            param_lines = [r"$\mathbf{Parameters}$"]
            for pname, pval in zip(param_names, theta_raw):
                param_lines.append("  " + format_param(pname, pval))

            # Statistics section
            def _s(v):
                return f"{v:+.2f}" if abs(v) < 99 else f"{v:+.1f}"

            stat_lines = [
                "",
                r"$\mathbf{Lifetime}$",
                rf"  threshold: {lt_thresh:.1f} dex",
                rf"  true: {lt_true:.2f} Myr    pred: {lt_pred:.2f} Myr",
                rf"  $\Delta$: {lt_pred - lt_true:+.2f} Myr",
                "",
                r"$\log_{10}\,\dot{M}_\star$",
                rf"  true p50 = {_s(stats_true['mdot_p50'])}   "
                rf"[{_s(stats_true['mdot_p16'])}, {_s(stats_true['mdot_p84'])}]",
                rf"  pred p50 = {_s(stats_pred['mdot_p50'])}   "
                rf"[{_s(stats_pred['mdot_p16'])}, {_s(stats_pred['mdot_p84'])}]",
                "",
                r"$\log_{10}\,M_{\rm gas}$",
                rf"  true p50 = {_s(stats_true['mass_p50'])}   "
                rf"[{_s(stats_true['mass_p16'])}, {_s(stats_true['mass_p84'])}]",
                rf"  pred p50 = {_s(stats_pred['mass_p50'])}   "
                rf"[{_s(stats_pred['mass_p16'])}, {_s(stats_pred['mass_p84'])}]",
            ]

            ax_txt.text(
                0.04, 0.97,
                "\n".join(param_lines + stat_lines),
                transform=ax_txt.transAxes,
                va="top", ha="left",
                fontsize=7,
                linespacing=1.55,
            )

    fig.suptitle("Example true vs predicted histograms", fontsize=13, y=1.01)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Visualise trained surrogate performance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--surrogate-dir", required=True,
                    help="Directory with best_model.pt, training_log.csv, model_config.json.")
    ap.add_argument("--npz", required=True,
                    help="NPZ file used for training (to reconstruct the test split).")
    ap.add_argument("--val-frac",   type=float, default=None,
                    help="Override val fraction (default: read from model_config.json).")
    ap.add_argument("--test-frac",  type=float, default=None,
                    help="Override test fraction (default: read from model_config.json).")
    ap.add_argument("--seed",       type=int,   default=None,
                    help="Override random seed (default: read from model_config.json).")
    ap.add_argument("--n-examples", type=int,   default=4,
                    help="Number of example test points to plot.")
    ap.add_argument("--output",     default=None,
                    help="Output directory (default: <surrogate-dir>/plots/).")
    ap.add_argument("--device",     default="cpu")
    args = ap.parse_args()

    surrogate_dir = Path(args.surrogate_dir)
    out_dir = Path(args.output) if args.output else surrogate_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────
    model_path = surrogate_dir / "best_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    print(f"Loading model from {model_path}")
    model, cfg = load_surrogate(model_path, device_str=args.device)
    device = next(model.parameters()).device

    val_frac           = args.val_frac  if args.val_frac  is not None else cfg.get("val_frac",  0.10)
    test_frac          = args.test_frac if args.test_frac is not None else cfg.get("test_frac", 0.10)
    seed               = args.seed      if args.seed      is not None else cfg.get("seed",      42)
    spatial_downsample = cfg.get("spatial_downsample", 1)

    # ── Load dataset ──────────────────────────────────────────────────────
    npz_path = Path(args.npz)
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ not found: {npz_path}")
    print(f"Loading dataset from {npz_path}  (spatial_downsample={spatial_downsample})")
    dataset = HistogramDataset(npz_path, spatial_downsample=spatial_downsample)

    test_indices = _get_test_indices(dataset, val_frac, test_frac, seed)
    print(f"Test set: {len(test_indices)} points")

    # ── Figure 1: Training curves ─────────────────────────────────────────
    log_path = surrogate_dir / "training_log.csv"
    if log_path.exists():
        log = _load_training_log(log_path)
        if log:
            plot_training_curves(log, out_dir / "training_curves.pdf")
        else:
            print("  [skip] training_log.csv is empty.")
    else:
        print(f"  [skip] {log_path} not found.")

    # ── Evaluate test set ─────────────────────────────────────────────────
    print("Evaluating test set...")
    kls, true_lifetimes, pred_lifetimes = _evaluate_test_set(
        model, dataset, test_indices, cfg, device,
    )
    lt_mae = float(np.mean(np.abs(pred_lifetimes - true_lifetimes)))
    print(f"  Median KL     = {np.median(kls):.4f}  "
          f"(16–84: {np.percentile(kls,16):.4f}–{np.percentile(kls,84):.4f})")
    print(f"  Lifetime MAE  = {lt_mae:.2f} Myr")

    # ── Figure 2: Test overview ───────────────────────────────────────────
    plot_test_overview(
        kls, true_lifetimes, pred_lifetimes,
        age_max=dataset.age_max,
        out_path=out_dir / "test_overview.pdf",
    )

    # ── Figure 3: Example comparisons ────────────────────────────────────
    rng = np.random.default_rng(seed)
    n_ex = min(args.n_examples, len(test_indices))
    example_indices = list(rng.choice(test_indices, size=n_ex, replace=False))
    plot_example_comparisons(
        model, dataset, example_indices, cfg, device,
        out_path=out_dir / "example_comparisons.pdf",
    )

    print(f"\nAll plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
