#!/usr/bin/env python3
"""
Summarise nested-sampling results for all disc models (with and without
dust depletion as a free parameter) into LaTeX tables.

Reads posterior_samples.npz + run_config.json from each model output
directory and produces:

  summary_table.tex  — one-row-per-model comparison (log Z, ΔlogZ, best
                        log-likelihood, flagged edge parameters)
  param_tables.tex   — per-model parameter breakdown with median and
                        asymmetric 1σ credible intervals
  full_report.tex    — standalone compilable document combining both

Edge flag
---------
A parameter is flagged if its 16th or 84th posterior percentile falls
within EDGE_FRAC × (hi − lo) of the corresponding prior boundary.
Default EDGE_FRAC = 0.05.

Usage
-----
python summarise_nested_sampling_results.py \
    --dep-dir    nested_outputs \
    --nodep-dir  nested_outputs_nodep \
    --outdir     nested_summary

Optional
--------
--dep-dir DIR      Directory containing depletion runs  (default: nested_outputs)
--nodep-dir DIR    Directory containing no-depletion runs (default: nested_outputs_nodep)
--outdir DIR       Output directory for .tex files (default: nested_summary)
--edge-frac F      Fraction of prior range for edge detection (default: 0.05)
--models M [M ...] Restrict to these model names (default: all found)
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from parameter_labels import (
    param_label_short, model_label,
    MODEL_DISPLAY, MODEL_ORDER, PARAM_COLUMN_ORDER,
)

# ── constants ────────────────────────────────────────────────────────────────


# ── data loading ─────────────────────────────────────────────────────────────

def _model_sort_key(name: str) -> int:
    try:
        return MODEL_ORDER.index(name)
    except ValueError:
        return len(MODEL_ORDER)


def load_run(npz_path: Path) -> Optional[dict]:
    """Load posterior_samples.npz and adjacent run_config.json."""
    cfg_path = npz_path.parent / "run_config.json"
    if not npz_path.exists():
        return None
    try:
        d = np.load(npz_path, allow_pickle=True)
        samples   = np.asarray(d["samples"],    float)         # (N, k)
        logl      = np.asarray(d["logl"],       float)         # (N,)
        lo_int    = np.asarray(d["lo_int"],     float)
        hi_int    = np.asarray(d["hi_int"],     float)
        logz      = float(np.asarray(d["log_evidence"]))
        logzerr   = float(np.asarray(d["log_evidence_err"]))
        pnames_raw = d["param_names"]
        param_names = [str(p) for p in pnames_raw]
    except Exception as exc:
        print(f"[warn] Could not load {npz_path}: {exc}")
        return None

    # Determine dep/nodep from the npz itself — run_config.json can be stale
    # if a run was interrupted after the config was written but before sampling
    # completed (e.g. a --no-depletion run that overwrote an earlier dep config).
    no_depletion = "sigma_dust_depletion_dex" not in param_names

    return dict(
        npz_path    = npz_path,
        samples     = samples,
        logl        = logl,
        lo_int      = lo_int,
        hi_int      = hi_int,
        logz        = logz,
        logzerr     = logzerr,
        param_names = param_names,
        no_depletion= no_depletion,
    )


def discover_runs(dep_dir: Path, nodep_dir: Path,
                  model_filter: Optional[List[str]]) -> List[dict]:
    """Return list of run dicts sorted by model order then dep/nodep."""
    runs = []
    for directory, nodep_flag in [(dep_dir, False), (nodep_dir, True)]:
        if not directory.exists():
            continue
        for model_dir in sorted(directory.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            if model_filter and model_name not in model_filter:
                continue
            npz = model_dir / "posterior_samples.npz"
            run = load_run(npz)
            if run is None:
                continue
            run["model"] = model_name
            # Prefer no_depletion flag from run_config; fall back to directory
            if (model_dir.parent == nodep_dir):
                run["no_depletion"] = True
            runs.append(run)

    runs.sort(key=lambda r: (_model_sort_key(r["model"]), int(r["no_depletion"])))
    return runs


# ── statistics ───────────────────────────────────────────────────────────────

def param_stats(run: dict) -> List[dict]:
    """Return per-parameter statistics for one run."""
    samples = run["samples"]
    lo      = run["lo_int"]
    hi      = run["hi_int"]
    stats   = []
    for i, name in enumerate(run["param_names"]):
        col = samples[:, i]
        p16, p50, p84 = np.percentile(col, [16, 50, 84])
        err_lo = p50 - p16
        err_hi = p84 - p50
        width  = float(hi[i] - lo[i])
        edge   = ""
        if width > 0:
            if (p16 - lo[i]) / width < 0.05:
                edge += "lo"
            if (hi[i] - p84) / width < 0.05:
                edge += ("/" if edge else "") + "hi"
        stats.append(dict(name=name, p16=p16, p50=p50, p84=p84,
                          err_lo=err_lo, err_hi=err_hi,
                          lo=lo[i], hi=hi[i], edge=edge))
    return stats


def _delta_logz(runs: List[dict]) -> Dict[Tuple[str, bool], float]:
    """ΔlogZ relative to the best model within each depletion class."""
    best: Dict[bool, float] = {}
    for r in runs:
        cls = r["no_depletion"]
        if cls not in best or r["logz"] > best[cls]:
            best[cls] = r["logz"]
    return {(r["model"], r["no_depletion"]): best[r["no_depletion"]] - r["logz"]
            for r in runs}


# ── LaTeX helpers ────────────────────────────────────────────────────────────

def _latex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def _fmt(x: float, dp: int = 2) -> str:
    if not math.isfinite(x):
        return "--"
    return f"{x:.{dp}f}"


def _param_label(name: str) -> str:
    return param_label_short(name)


def _model_label(name: str) -> str:
    return model_label(name)


def _dep_label(no_dep: bool) -> str:
    return "fixed" if no_dep else "free"


# ── canonical parameter order across all models ──────────────────────────────

# Parameters that appear in at least one model, in the order they should appear
# as columns.  Any name not listed here is appended at the end in discovery order.

def _all_param_names(runs: List[dict]) -> List[str]:
    """Return the union of all parameter names across runs in canonical order."""
    seen: Set[str] = set()
    ordered: List[str] = []
    for name in PARAM_COLUMN_ORDER:
        for r in runs:
            if name in r["param_names"] and name not in seen:
                seen.add(name)
                ordered.append(name)
                break
    # Append any remaining names not in the canonical list
    for r in runs:
        for name in r["param_names"]:
            if name not in seen:
                seen.add(name)
                ordered.append(name)
    return ordered


def _fmt_param_cell(pstat: dict) -> str:
    """Render a parameter cell as  median^{+hi}_{-lo} [†]."""
    val = _fmt(pstat["p50"], 3)
    ehi = _fmt(pstat["err_hi"], 3)
    elo = _fmt(pstat["err_lo"], 3)
    dagger = r"$^\dagger$" if pstat["edge"] else ""
    return rf"${val}^{{+{ehi}}}_{{-{elo}}}${dagger}"


# ── Summary table ────────────────────────────────────────────────────────────

def make_summary_table(runs: List[dict]) -> str:
    """One wide row per run: model, dep class, logZ, ΔlogZ, best logL,
    then all parameters as median^{+err}_{-err} columns."""
    delta      = _delta_logz(runs)
    all_params = _all_param_names(runs)
    n_fixed    = 6                          # non-parameter columns
    n_cols     = n_fixed + len(all_params)

    col_spec = "ll" + "r" * (n_fixed - 2) + "c" * len(all_params)

    # Build parameter header labels (short symbols to keep columns narrow)
    param_headers = " & ".join(_param_label(p) for p in all_params)

    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Nested-sampling model comparison.  "
                 r"$\log\mathcal{Z}$: Bayesian log-evidence.  "
                 r"$\Delta\log\mathcal{Z}$: relative to the best model in "
                 r"each dust-depletion class.  "
                 r"$\sigma_{\rm dep}$: \emph{free} = fitted; "
                 r"\emph{fixed} = fixed at zero.  "
                 r"Parameter values: posterior median with asymmetric "
                 r"$1\sigma$ credible intervals.  "
                 r"$\dagger$: 16th or 84th percentile within 5\% of the "
                 r"prior boundary.  "
                 r"Blank cells: parameter not present in that model.}")
    lines.append(r"\label{tab:model_comparison}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\hline")
    lines.append(
        r"Model & $\sigma_{\rm dep}$ & "
        r"$\log\mathcal{Z}$ & $\sigma_{\log\mathcal{Z}}$ & "
        r"$\Delta\log\mathcal{Z}$ & "
        r"Best $\log\mathcal{L}$ & "
        + param_headers + r" \\"
    )
    lines.append(r"\hline")

    prev_model = None
    for r in runs:
        model   = r["model"]
        no_dep  = r["no_depletion"]
        logz    = r["logz"]
        logzerr = r["logzerr"]
        dlogz   = delta[(model, no_dep)]
        best_ll = float(np.nanmax(r["logl"]))

        # Build a lookup for this run's parameter stats
        pstats_map = {p["name"]: p for p in param_stats(r)}

        # Separator between model groups
        if prev_model is not None and model != prev_model:
            lines.append(r"\hline")
        prev_model = model

        # Fixed columns
        cells = [
            _model_label(model),
            _dep_label(no_dep),
            _fmt(logz, 2),
            _fmt(logzerr, 2),
            _fmt(dlogz, 2),
            _fmt(best_ll, 2),
        ]

        # One cell per parameter column — blank if not in this model
        for pname in all_params:
            if pname in pstats_map:
                cells.append(_fmt_param_cell(pstats_map[pname]))
            else:
                cells.append("")

        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\hline")
    lines.append(r"\end{tabular}}")   # closes resizebox
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ── Parameter tables ─────────────────────────────────────────────────────────

def make_param_table(run: dict) -> str:
    """One table for a single run showing all parameters + uncertainties."""
    model   = run["model"]
    no_dep  = run["no_depletion"]
    pstats  = param_stats(run)

    dep_str = r"$\sigma_{\rm dep}$ fixed at 0" if no_dep \
              else r"$\sigma_{\rm dep}$ free"
    caption = (
        f"Posterior parameter estimates for the "
        f"\\textbf{{{_model_label(model)}}} model ({dep_str}).  "
        r"Values are posterior medians; uncertainties are the 16th–84th "
        r"percentile range.  Prior bounds are listed for reference.  "
        r"$\dagger$ marks parameters within 5\% of the prior boundary."
    )
    label = f"tab:params_{model}_{'nodep' if no_dep else 'dep'}"

    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lrrrrrr}")
    lines.append(r"\hline")
    lines.append(r"Parameter & Median & $-1\sigma$ & $+1\sigma$ & "
                 r"Prior lo & Prior hi & Edge \\")
    lines.append(r"\hline")

    for p in pstats:
        edge_marker = r"$\dagger$" if p["edge"] else ""
        row = " & ".join([
            _param_label(p["name"]),
            _fmt(p["p50"], 3),
            _fmt(p["err_lo"], 3),
            _fmt(p["err_hi"], 3),
            _fmt(p["lo"],   3),
            _fmt(p["hi"],   3),
            edge_marker,
        ])
        lines.append(row + r" \\")

    lines.append(r"\hline")
    # Evidence and best-fit summary below the param rows
    best_ll = float(np.nanmax(run["logl"]))
    lines.append(r"\multicolumn{7}{l}{"
                 rf"$\log\mathcal{{Z}} = {_fmt(run['logz'], 2)} \pm "
                 rf"{_fmt(run['logzerr'], 2)}$;\quad"
                 rf"Best $\log\mathcal{{L}} = {_fmt(best_ll, 2)}$"
                 r"} \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ── Full standalone document ─────────────────────────────────────────────────

PREAMBLE = r"""\documentclass[a4paper,11pt]{article}
\usepackage{booktabs}
\usepackage{geometry}
\usepackage{amsmath}
\usepackage{longtable}
\usepackage{rotating}
\usepackage{graphicx}
\geometry{margin=1.5cm, landscape}
\begin{document}
"""

POSTAMBLE = r"\end{document}"


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dep-dir",    default="nested_outputs",
                    help="Root directory of runs with depletion as a free parameter.")
    ap.add_argument("--nodep-dir",  default="nested_outputs_nodep",
                    help="Root directory of runs with depletion fixed at zero.")
    ap.add_argument("--outdir",     default="nested_summary",
                    help="Output directory for .tex files.")
    ap.add_argument("--edge-frac",  type=float, default=0.05,
                    help="Fraction of prior range within which a parameter is flagged "
                         "as being at the edge (default 0.05 = 5%%).")
    ap.add_argument("--models",     nargs="*", default=None,
                    help="Restrict to these model names (default: all found).")
    return ap.parse_args()


def main() -> None:
    args   = parse_args()
    dep_dir   = Path(args.dep_dir)
    nodep_dir = Path(args.nodep_dir)
    outdir    = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(dep_dir, nodep_dir, args.models)
    if not runs:
        print(f"No completed runs found in '{dep_dir}' or '{nodep_dir}'.")
        return

    print(f"Found {len(runs)} completed run(s):")
    for r in runs:
        dep_tag = "nodep" if r["no_depletion"] else "dep"
        print(f"  {r['model']:<40s}  [{dep_tag}]  "
              f"logZ = {r['logz']:.2f} ± {r['logzerr']:.2f}  "
              f"(k={len(r['param_names'])})")

    # ── write summary table ───────────────────────────────────────────────
    summary_tex = make_summary_table(runs)
    (outdir / "summary_table.tex").write_text(summary_tex)
    print(f"\nWritten: {outdir / 'summary_table.tex'}")

    # ── write per-model parameter tables ─────────────────────────────────
    param_blocks = []
    for r in runs:
        param_blocks.append(make_param_table(r))
        param_blocks.append("")        # blank line between tables

    param_tex = "\n".join(param_blocks)
    (outdir / "param_tables.tex").write_text(param_tex)
    print(f"Written: {outdir / 'param_tables.tex'}")

    # ── write standalone document ─────────────────────────────────────────
    full_tex = (
        PREAMBLE
        + "\n\\section*{Model comparison}\n\n"
        + summary_tex
        + "\n\n\\clearpage\n\\section*{Parameter posteriors}\n\n"
        + param_tex
        + "\n" + POSTAMBLE
    )
    (outdir / "full_report.tex").write_text(full_tex)
    print(f"Written: {outdir / 'full_report.tex'}")

    # ── plain-text console summary ────────────────────────────────────────
    delta = _delta_logz(runs)
    print()
    print(f"{'Model':<40s}  {'dep':5s}  {'logZ':>8s}  {'±':>6s}  "
          f"{'ΔlogZ':>7s}  {'bestL':>9s}  edge")
    print("-" * 100)
    prev = None
    for r in runs:
        if prev and r["model"] != prev:
            print()
        pstats  = param_stats(r)
        flagged = [p["name"] for p in pstats if p["edge"]]
        dep_tag = "nodep" if r["no_depletion"] else "dep"
        dlogz   = delta[(r["model"], r["no_depletion"])]
        best_ll = float(np.nanmax(r["logl"]))
        print(f"{r['model']:<40s}  {dep_tag:5s}  {r['logz']:8.2f}  "
              f"{r['logzerr']:6.2f}  {dlogz:7.2f}  {best_ll:9.2f}  "
              f"{', '.join(flagged) if flagged else '--'}")
        prev = r["model"]


if __name__ == "__main__":
    main()
