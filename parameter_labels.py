"""Centralised LaTeX labels and formatters for disc population model parameters.

Single source of truth for all plotting and reporting scripts.

Usage
-----
  from parameter_labels import param_label, param_label_short, format_param
  from parameter_labels import PARAM_LATEX, PARAM_LATEX_SHORT, MODEL_DISPLAY

  # Full axis label (for paper figures, supplementary panels)
  param_label("log10_median_mgas0")
  # result: "$log10(M_gas0/M_sun)$" style label

  # Short label (for corner plots, table headers)
  param_label_short("log10_median_mgas0")
  # e.g. "$log10(M_gas0)$"

  # "label = value [unit]" line for figure text boxes
  format_param("sigma_mgas0_dex", 0.42)
  # e.g. "$sigma_Mgas0$ = +0.420 dex"

Notes
-----
All parameters whose *stored* value is in log₁₀ space have a ``log10_`` prefix
in their internal name.  This covers:

  log10-scale ParamSpec parameters (stored as log₁₀ of the physical quantity):
    log10_f_m, log10_tau_rep0_myr, log10_tau_sf_myr, log10_tau_burst_myr

  Explicitly log₁₀-named parameters (lin ParamSpec, value already in log space):
    log10_median_mgas0, log10_median_timescale_myr,
    log10_extra_wind_mdot_gas_msunyr, log10_median_delta_mgas0

  Free depletion parameter (added at nested-sampling stage):
    sigma_dust_depletion_dex  (linear, in dex)
"""

from typing import Dict, List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Full-form labels  (latex_math_string, unit_string)
# latex_math_string: content inside $...$
# unit_string:       appended after "="; empty if dimensionless
# ─────────────────────────────────────────────────────────────────────────────

PARAM_LATEX: Dict[str, Tuple[str, str]] = {

    # ── Common to all models ──────────────────────────────────────────────────
    "log10_median_mgas0": (
        r"\log_{10}\!\left(\langle M_{\rm gas,0}\rangle / M_\odot\right)",
        "",
    ),
    "sigma_mgas0_dex": (
        r"\sigma_{M_{\rm gas,0}}",
        "dex",
    ),
    "log10_median_timescale_myr": (
        r"\log_{10}\!\left(\langle t_\nu\rangle / {\rm Myr}\right)",
        "",
    ),
    "sigma_timescale_dex": (
        r"\sigma_{t_\nu}",
        "dex",
    ),
    "sigma_dust_depletion_dex": (
        r"\sigma_{\delta_{\rm dust}}",
        "dex",
    ),

    # ── Viscous models ────────────────────────────────────────────────────────
    "log10_extra_wind_mdot_gas_msunyr": (
        r"\log_{10}\!\left(\dot{M}_{\rm wind} / M_\odot\,{\rm yr}^{-1}\right)",
        "",
    ),

    # ── MHD models ────────────────────────────────────────────────────────────
    "log10_f_m": (
        r"\log_{10}(f_M)",
        "",
    ),
    "omega": (
        r"\omega",
        "",
    ),

    # ── Replenishment models ──────────────────────────────────────────────────
    "log10_tau_rep0_myr": (
        r"\log_{10}\!\left(\tau_{\rm rep,0} / {\rm Myr}\right)",
        "",
    ),
    "log10_tau_sf_myr": (
        r"\log_{10}\!\left(\tau_{\rm SF} / {\rm Myr}\right)",
        "",
    ),
    "log10_median_delta_mgas0": (
        r"\log_{10}\!\left(\langle \Delta M_{\rm gas,0}\rangle / M_\odot\right)",
        "",
    ),
    "sigma_delta_mgas_dex": (
        r"\sigma_{\Delta M_{\rm gas,0}}",
        "dex",
    ),

    # ── Bursting models ───────────────────────────────────────────────────────
    "log10_tau_burst_myr": (
        r"\log_{10}\!\left(\tau_{\rm burst} / {\rm Myr}\right)",
        "",
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Short-form labels  (for corner plots, table column headers, inline text)
# ─────────────────────────────────────────────────────────────────────────────

PARAM_LATEX_SHORT: Dict[str, str] = {
    "log10_median_mgas0":               r"$\log_{10}\tilde{M}_{\rm gas,0}$",
    "sigma_mgas0_dex":                  r"$\sigma_{M_{\rm gas,0}}$",
    "log10_median_timescale_myr":       r"$\log_{10}\tilde{t}_\nu$",
    "sigma_timescale_dex":              r"$\sigma_{t_\nu}$",
    "sigma_dust_depletion_dex":         r"$\sigma_{\rm dep}$",

    "log10_extra_wind_mdot_gas_msunyr": r"$\log_{10}\dot{M}_{\rm wind}$",

    "log10_f_m":                        r"$\log_{10}f_M$",
    "omega":                            r"$\omega$",

    "log10_tau_rep0_myr":               r"$\log_{10}\tau_{\rm rep,0}$",
    "log10_tau_sf_myr":                 r"$\log_{10}\tau_{\rm SF}$",
    "log10_median_delta_mgas0":         r"$\log_{10}\tilde{\Delta M}_{\rm gas,0}$",
    "sigma_delta_mgas_dex":             r"$\sigma_{\Delta M}$",

    "log10_tau_burst_myr":              r"$\log_{10}\tau_{\rm burst}$",
}

# ─────────────────────────────────────────────────────────────────────────────
# Model display names
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DISPLAY: Dict[str, str] = {
    "viscous":                       "Viscous",
    "mhd":                           "MHD wind",
    "viscous_replenished":           "Viscous + replenishment",
    "mhd_replenished":               "MHD + replenishment",
    "viscous_replenished_accreting": "Viscous + replenishment + burst",
    "mhd_replenished_accreting":     "MHD + replenishment + burst",
    "viscous_bursting":              "Viscous + burst only",
    "mhd_bursting":                  "MHD + burst only",
}

# Canonical order for columns / legend entries
MODEL_ORDER: List[str] = list(MODEL_DISPLAY.keys())

# Canonical parameter column order (for summary tables)
PARAM_COLUMN_ORDER: List[str] = [
    "log10_median_mgas0",
    "sigma_mgas0_dex",
    "log10_median_timescale_myr",
    "sigma_timescale_dex",
    "log10_extra_wind_mdot_gas_msunyr",
    "log10_f_m",
    "omega",
    "log10_tau_rep0_myr",
    "log10_tau_sf_myr",
    "log10_median_delta_mgas0",
    "sigma_delta_mgas_dex",
    "log10_tau_burst_myr",
    "sigma_dust_depletion_dex",
]

# ─────────────────────────────────────────────────────────────────────────────
# Public helpers
# ─────────────────────────────────────────────────────────────────────────────

def param_label(name: str) -> str:
    """Full LaTeX axis label wrapped in ``$...$``.  Falls back gracefully."""
    info = PARAM_LATEX.get(name)
    if info is not None:
        return rf"${info[0]}$"
    safe = name.replace("_", r"\_")
    return rf"$\mathrm{{{safe}}}$"


def param_label_short(name: str) -> str:
    """Compact LaTeX label suitable for corner-plot axes and table headers."""
    s = PARAM_LATEX_SHORT.get(name)
    if s is not None:
        return s
    return param_label(name)


def model_label(name: str) -> str:
    """Human-readable model name for legends and table rows."""
    return MODEL_DISPLAY.get(name, name.replace("_", " "))


def format_param(name: str, value: float, *, precision: int = 3) -> str:
    """Return ``"label = value [unit]"`` for figure text annotations."""
    info = PARAM_LATEX.get(name)
    if info is None:
        safe = name.replace("_", r"\_")
        return rf"$\mathrm{{{safe}}}$ = {value:.{precision}g}"
    latex, unit = info
    val_str = f"{value:.{precision}f}"
    if unit:
        return rf"${latex}$ = {val_str} {unit}"
    return rf"${latex}$ = {val_str}"
