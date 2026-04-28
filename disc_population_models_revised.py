"""Population synthesis helpers for analytic disc models.

This module wraps the single-disc analytic solutions from
`disc_analytic_models.py` into simple population-level simulators that keep the
same basic mechanics as the previous scripts:

* draw ages uniformly over a chosen lifetime window,
* evolve each disc analytically to its age,
* convert true gas masses to apparent dust masses only at the comparison stage,
* optionally apply dust detection and accretion-rate cuts.

The code is intentionally lightweight and avoids PyMC / pytensor dependencies so
that it can be used both as a forward model and as a clean starting point for a
future fitting overhaul.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from disc_analytic_models_revised import (
    MHDBurstParams,
    MHDParams,
    NUMBA_AVAILABLE,
    ReplenishmentParams,
    Snapshot,
    ViscousBurstParams,
    ViscousParams,
    draw_smooth_depletion_tail,
    gas_to_apparent_dust_mass,
    lognormal_from_median,
    snapshot_mhd_bursting,
    snapshot_mhd_replenished,
    snapshot_pure_mhd,
    snapshot_pure_viscous,
    snapshot_viscous_bursting,
    snapshot_viscous_replenished,
)

if NUMBA_AVAILABLE:
    from disc_analytic_models_revised import (
        _pop_viscous_replenished_jit,
        _pop_viscous_bursting_jit,
        _pop_mhd_replenished_jit,
        _pop_mhd_drain_jit,
    )

ModelName = str  # one of: "viscous", "mhd", "viscous_replenished", "mhd_replenished",
                 # "viscous_replenished_accreting", "mhd_replenished_accreting",
                 # "viscous_bursting", "mhd_bursting"

MEARTH_CGS = 5.9722e27
MSUN_CGS = 1.98847e33


@dataclass
class ObsData:
    """Observed dust masses and accretion rates in log10 space."""

    logmdust: np.ndarray
    mdust_is_det: np.ndarray
    logmdot: np.ndarray
    logmdust_err_dex: np.ndarray
    logmdot_err_dex: np.ndarray


@dataclass
class PopulationHyperParams:
    """Population-level hyperparameters.

    Parameters
    ----------
    n_objects:
        Number of simulated discs.
    age_max_myr:
        Ages are drawn uniformly on [0, age_max_myr] when ages are not provided.
    log10_median_mgas0:
        Median initial gas mass in Msun.
    sigma_mgas0_dex:
        Log10 scatter of the initial gas-mass distribution.
    log10_median_timescale_myr:
        Median of t_nu,0 or t_acc,0 in Myr, depending on model.
    sigma_timescale_dex:
        Log10 scatter in the baseline evolution timescale.
    dust_to_gas_ratio:
        Conversion factor used only when constructing apparent dust masses.
    sigma_dust_depletion_dex:
        One-sided depletion factor applied only to the apparent dust masses.
    seed:
        Random seed.
    """

    n_objects: int
    age_max_myr: float
    log10_median_mgas0: float
    sigma_mgas0_dex: float
    log10_median_timescale_myr: float
    sigma_timescale_dex: float = 0.0
    dust_to_gas_ratio: float = 1.0 / 100.0
    sigma_dust_depletion_dex: float = 0.0
    seed: int = 12345


@dataclass
class PopulationResult:
    """Outputs of one forward population realisation."""

    ages_myr: np.ndarray
    gas_mass_msun: np.ndarray
    apparent_dust_mass_msun: np.ndarray
    mdot_star_msun_per_yr: np.ndarray
    mdot_wind_intrinsic_msun_per_yr: np.ndarray
    mdot_wind_external_msun_per_yr: np.ndarray
    initial_gas_mass_msun: np.ndarray
    baseline_timescale_myr: np.ndarray
    depletion_factor: np.ndarray
    had_replenishment: np.ndarray
    n_replenishments: np.ndarray
    time_since_last_replenishment_myr: np.ndarray
    burst_reservoir_msun: np.ndarray
    burst_boost: np.ndarray

    def survivor_mask(
        self,
        mdust_min_msun: Optional[float] = None,
        mdot_floor_msun_per_yr: Optional[float] = None,
    ) -> np.ndarray:
        mask = np.isfinite(self.gas_mass_msun) & (self.gas_mass_msun > 0.0)
        if mdust_min_msun is not None:
            mask &= self.apparent_dust_mass_msun >= float(mdust_min_msun)
        if mdot_floor_msun_per_yr is not None:
            mask &= self.mdot_star_msun_per_yr >= float(mdot_floor_msun_per_yr)
        return mask


class PopulationSimulator:
    """Forward population model for the six clean analytic branches."""

    def __init__(self, hyper: PopulationHyperParams):
        self.hyper = hyper
        self.rng = np.random.default_rng(int(hyper.seed))

    def draw_ages(self, ages_myr: Optional[np.ndarray] = None) -> np.ndarray:
        if ages_myr is not None:
            arr = np.asarray(ages_myr, dtype=float)
            if arr.shape != (self.hyper.n_objects,):
                raise ValueError(
                    f"ages_myr must have shape ({self.hyper.n_objects},), got {arr.shape}"
                )
            return arr
        return self.rng.uniform(0.0, float(self.hyper.age_max_myr), size=self.hyper.n_objects)

    def draw_initial_gas_masses(self) -> np.ndarray:
        return lognormal_from_median(
            self.hyper.log10_median_mgas0,
            self.hyper.sigma_mgas0_dex,
            self.hyper.n_objects,
            self.rng,
        )

    def draw_timescales(self) -> np.ndarray:
        return lognormal_from_median(
            self.hyper.log10_median_timescale_myr,
            self.hyper.sigma_timescale_dex,
            self.hyper.n_objects,
            self.rng,
        )

    def draw_depletion_factors(self) -> np.ndarray:
        return draw_smooth_depletion_tail(
            self.hyper.sigma_dust_depletion_dex,
            self.hyper.n_objects,
            self.rng,
        )

    def simulate(
        self,
        model: ModelName,
        *,
        ages_myr: Optional[np.ndarray] = None,
        viscous_template: Optional[ViscousParams] = None,
        mhd_template: Optional[MHDParams] = None,
        replenishment: Optional[ReplenishmentParams] = None,
        viscous_burst: Optional[ViscousBurstParams] = None,
        mhd_burst: Optional[MHDBurstParams] = None,
    ) -> PopulationResult:
        ages = self.draw_ages(ages_myr)
        m0 = self.draw_initial_gas_masses()
        t0 = self.draw_timescales()
        depletion = self.draw_depletion_factors()

        gas = np.zeros(self.hyper.n_objects, dtype=float)
        mdot_star = np.zeros_like(gas)
        mdot_wind_intr = np.zeros_like(gas)
        mdot_wind_ext = np.zeros_like(gas)
        had_rep = np.zeros(self.hyper.n_objects, dtype=bool)
        n_rep = np.zeros(self.hyper.n_objects, dtype=int)
        dt_last = np.full(self.hyper.n_objects, np.nan, dtype=float)
        burst_res = np.full(self.hyper.n_objects, np.nan, dtype=float)
        burst_boost = np.full(self.hyper.n_objects, np.nan, dtype=float)

        # ── JIT fast-path for replenishment / bursting models ─────────────────
        _jit_handled = False
        if NUMBA_AVAILABLE and replenishment is not None:
            np.random.seed(int(self.rng.integers(0, 2**31)))
            rep = replenishment
            lm  = float(rep.log10_median_delta_mgas0)
            sf  = float(rep.tau_sf_myr)
            sig = float(rep.sigma_delta_mgas_dex)
            r0  = float(rep.tau_rep0_myr)

            if model in ("viscous_replenished", "viscous_replenished_accreting"):
                eta  = 0.0 if model == "viscous_replenished" else 1.0
                tb   = 1.0 if model == "viscous_replenished" else float(viscous_burst.tau_burst_myr)
                wind = float(viscous_template.extra_wind_mdot_gas_msun_per_myr)
                gas, mdot_star = _pop_viscous_replenished_jit(
                    ages.astype(np.float64), m0.astype(np.float64), t0.astype(np.float64),
                    wind, r0, sf, lm, sig, eta, tb,
                )
                mdot_wind_ext[:] = wind * 1.0e-6
                _jit_handled = True

            elif model == "viscous_bursting":
                tb   = float(viscous_burst.tau_burst_myr)
                wind = float(viscous_template.extra_wind_mdot_gas_msun_per_myr)
                gas, mdot_star = _pop_viscous_bursting_jit(
                    ages.astype(np.float64), m0.astype(np.float64), t0.astype(np.float64),
                    wind, r0, sf, lm, sig, tb,
                )
                mdot_wind_ext[:] = wind * 1.0e-6
                _jit_handled = True

            elif model == "mhd_replenished":
                tb  = 1.0
                f_m = float(mhd_template.f_m)
                gas, mdot_star = _pop_mhd_replenished_jit(
                    ages.astype(np.float64), m0.astype(np.float64), t0.astype(np.float64),
                    f_m, r0, sf, lm, sig, tb,
                )
                mdot_wind_intr[:] = f_m / (1.0 + f_m) * mdot_star
                _jit_handled = True

            elif model in ("mhd_replenished_accreting", "mhd_bursting"):
                inject = (model == "mhd_replenished_accreting")
                tb     = float(mhd_burst.tau_burst_myr)
                floor  = float(mhd_burst.reference_mass_floor_msun)
                f_m    = float(mhd_template.f_m)
                gas, mdot_star = _pop_mhd_drain_jit(
                    ages.astype(np.float64), m0.astype(np.float64), t0.astype(np.float64),
                    f_m, r0, sf, lm, sig, tb, floor, inject,
                )
                mdot_wind_intr[:] = f_m / (1.0 + f_m) * mdot_star
                _jit_handled = True

        if _jit_handled:
            app_dust = gas_to_apparent_dust_mass(
                gas_mass_msun=gas,
                dust_to_gas_ratio=self.hyper.dust_to_gas_ratio,
                depletion_factor=depletion,
            )
            return PopulationResult(
                ages_myr=ages, gas_mass_msun=gas,
                apparent_dust_mass_msun=app_dust,
                mdot_star_msun_per_yr=mdot_star,
                mdot_wind_intrinsic_msun_per_yr=mdot_wind_intr,
                mdot_wind_external_msun_per_yr=mdot_wind_ext,
                initial_gas_mass_msun=m0, baseline_timescale_myr=t0,
                depletion_factor=depletion,
                had_replenishment=had_rep, n_replenishments=n_rep,
                time_since_last_replenishment_myr=dt_last,
                burst_reservoir_msun=burst_res, burst_boost=burst_boost,
            )
        # ── Python fallback (non-replenishment models or numba unavailable) ──

        for i in range(self.hyper.n_objects):
            if model == "viscous":
                if viscous_template is None:
                    raise ValueError("viscous_template must be provided for model='viscous'")
                snap = snapshot_pure_viscous(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    params=ViscousParams(
                        t_nu_myr=float(t0[i]),
                        extra_wind_mdot_gas_msun_per_myr=viscous_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                )
            elif model == "mhd":
                if mhd_template is None:
                    raise ValueError("mhd_template must be provided for model='mhd'")
                snap = snapshot_pure_mhd(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    params=MHDParams(
                        t_acc_myr=float(t0[i]),
                        f_m=mhd_template.f_m,
                        omega=mhd_template.omega,
                        extra_wind_mdot_gas_msun_per_myr=mhd_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                )
            elif model == "viscous_replenished":
                if viscous_template is None or replenishment is None:
                    raise ValueError(
                        "viscous_template and replenishment must be provided for model='viscous_replenished'"
                    )
                snap = snapshot_viscous_replenished(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    viscous=ViscousParams(
                        t_nu_myr=float(t0[i]),
                        extra_wind_mdot_gas_msun_per_myr=viscous_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                    replenishment=replenishment,
                    burst=ViscousBurstParams(tau_burst_myr=1.0, eta_burst=0.0),
                    rng=self.rng,
                )
            elif model == "mhd_replenished":
                if mhd_template is None or replenishment is None:
                    raise ValueError(
                        "mhd_template and replenishment must be provided for model='mhd_replenished'"
                    )
                snap = snapshot_mhd_replenished(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    mhd=MHDParams(
                        t_acc_myr=float(t0[i]),
                        f_m=mhd_template.f_m,
                        omega=mhd_template.omega,
                        extra_wind_mdot_gas_msun_per_myr=mhd_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                    replenishment=replenishment,
                    burst=MHDBurstParams(
                        tau_burst_myr=1.0,
                        burst_boost_norm=0.0,
                        burst_boost_power=1.0,
                        boost_mode="powerlaw",
                    ),
                    rng=self.rng,
                )
            elif model == "viscous_replenished_accreting":
                if viscous_template is None or replenishment is None or viscous_burst is None:
                    raise ValueError(
                        "viscous_template, replenishment, and viscous_burst must be provided for model='viscous_replenished_accreting'"
                    )
                snap = snapshot_viscous_replenished(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    viscous=ViscousParams(
                        t_nu_myr=float(t0[i]),
                        extra_wind_mdot_gas_msun_per_myr=viscous_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                    replenishment=replenishment,
                    burst=ViscousBurstParams(
                        tau_burst_myr=float(viscous_burst.tau_burst_myr),
                        eta_burst=1.0,
                    ),
                    rng=self.rng,
                )
            elif model == "mhd_replenished_accreting":
                if mhd_template is None or replenishment is None or mhd_burst is None:
                    raise ValueError(
                        "mhd_template, replenishment, and mhd_burst must be provided for model='mhd_replenished_accreting'"
                    )
                snap = snapshot_mhd_replenished(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    mhd=MHDParams(
                        t_acc_myr=float(t0[i]),
                        f_m=mhd_template.f_m,
                        omega=mhd_template.omega,
                        extra_wind_mdot_gas_msun_per_myr=mhd_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                    replenishment=replenishment,
                    burst=MHDBurstParams(
                        tau_burst_myr=float(mhd_burst.tau_burst_myr),
                        burst_boost_norm=0.0,
                        burst_boost_power=1.0,
                        reference_mass_floor_msun=float(mhd_burst.reference_mass_floor_msun),
                        boost_mode="equivalent_packet_drain",
                    ),
                    rng=self.rng,
                )
            elif model == "viscous_bursting":
                if viscous_template is None or replenishment is None or viscous_burst is None:
                    raise ValueError(
                        "viscous_template, replenishment, and viscous_burst must be provided for model='viscous_bursting'"
                    )
                snap = snapshot_viscous_bursting(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    viscous=ViscousParams(
                        t_nu_myr=float(t0[i]),
                        extra_wind_mdot_gas_msun_per_myr=viscous_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                    replenishment=replenishment,
                    burst=ViscousBurstParams(
                        tau_burst_myr=float(viscous_burst.tau_burst_myr),
                        eta_burst=1.0,
                    ),
                    rng=self.rng,
                )
            elif model == "mhd_bursting":
                if mhd_template is None or replenishment is None or mhd_burst is None:
                    raise ValueError(
                        "mhd_template, replenishment, and mhd_burst must be provided for model='mhd_bursting'"
                    )
                snap = snapshot_mhd_bursting(
                    age_myr=float(ages[i]),
                    m0_gas_msun=float(m0[i]),
                    mhd=MHDParams(
                        t_acc_myr=float(t0[i]),
                        f_m=mhd_template.f_m,
                        omega=mhd_template.omega,
                        extra_wind_mdot_gas_msun_per_myr=mhd_template.extra_wind_mdot_gas_msun_per_myr,
                    ),
                    replenishment=replenishment,
                    burst=MHDBurstParams(
                        tau_burst_myr=float(mhd_burst.tau_burst_myr),
                        burst_boost_norm=0.0,
                        burst_boost_power=1.0,
                        reference_mass_floor_msun=float(mhd_burst.reference_mass_floor_msun),
                        boost_mode="equivalent_packet_drain",
                    ),
                    rng=self.rng,
                )
            else:
                raise ValueError(f"Unknown model '{model}'")

            gas[i] = snap.gas_mass_msun
            mdot_star[i] = snap.mdot_star_msun_per_yr
            mdot_wind_intr[i] = snap.mdot_wind_intrinsic_msun_per_yr
            mdot_wind_ext[i] = snap.mdot_wind_external_msun_per_yr
            had_rep[i] = bool(snap.had_replenishment)
            n_rep[i] = int(snap.n_replenishments)
            dt_last[i] = np.nan if snap.time_since_last_replenishment_myr is None else float(snap.time_since_last_replenishment_myr)
            burst_res[i] = np.nan if snap.burst_reservoir_msun is None else float(snap.burst_reservoir_msun)
            burst_boost[i] = np.nan if snap.burst_boost is None else float(snap.burst_boost)

        app_dust = gas_to_apparent_dust_mass(
            gas_mass_msun=gas,
            dust_to_gas_ratio=self.hyper.dust_to_gas_ratio,
            depletion_factor=depletion,
        )

        return PopulationResult(
            ages_myr=ages,
            gas_mass_msun=gas,
            apparent_dust_mass_msun=app_dust,
            mdot_star_msun_per_yr=mdot_star,
            mdot_wind_intrinsic_msun_per_yr=mdot_wind_intr,
            mdot_wind_external_msun_per_yr=mdot_wind_ext,
            initial_gas_mass_msun=m0,
            baseline_timescale_myr=t0,
            depletion_factor=depletion,
            had_replenishment=had_rep,
            n_replenishments=n_rep,
            time_since_last_replenishment_myr=dt_last,
            burst_reservoir_msun=burst_res,
            burst_boost=burst_boost,
        )


# -----------------------------------------------------------------------------
# Observational I/O: lightweight carry-over from the previous scripts
# -----------------------------------------------------------------------------


def _sigma_log10_from_linear(m: np.ndarray, em: np.ndarray, floor_dex: float = 0.0) -> np.ndarray:
    m = np.asarray(m, float)
    em = np.asarray(em, float)
    m = np.clip(m, 1e-300, np.inf)

    good = np.isfinite(em) & (em > 0.0)
    sig = np.full_like(m, float(floor_dex), dtype=float)
    if not np.any(good):
        return sig

    lo = np.clip(m[good] - em[good], 1e-300, np.inf)
    hi = np.clip(m[good] + em[good], 1e-300, np.inf)
    sig[good] = 0.5 * (np.log10(hi) - np.log10(lo))
    sig = np.where(np.isfinite(sig), sig, float(floor_dex))
    return sig


def load_observed_npz(path: Path) -> ObsData:
    """Load the NPZ formats already supported by the existing scripts."""
    d = np.load(path, allow_pickle=True)

    if "sample" in d:
        s = d["sample"]
        names = getattr(s.dtype, "names", None) or ()

        if "det" in names:
            det = np.asarray(s["det"], int)
        elif "detected" in d:
            det = np.asarray(d["detected"], int)
        else:
            raise ValueError(f"No detection flag found in {path}. Keys: {list(d.keys())}")

        if "mdust_mearth" in names:
            mdust_mearth = np.asarray(s["mdust_mearth"], float)
            mdust_msun = np.clip(mdust_mearth * (MEARTH_CGS / MSUN_CGS), 1e-30, np.inf)
            logmdust = np.log10(mdust_msun)
            mdust_mearth_err = (
                np.asarray(s["mdust_mearth_err"], float)
                if "mdust_mearth_err" in names
                else np.full_like(mdust_mearth, np.nan)
            )
            mdust_msun_err = mdust_mearth_err * (MEARTH_CGS / MSUN_CGS)
            logmdust_err = _sigma_log10_from_linear(mdust_msun, mdust_msun_err, floor_dex=0.0)
        elif "mdust_msun" in names:
            mdust_msun = np.clip(np.asarray(s["mdust_msun"], float), 1e-30, np.inf)
            logmdust = np.log10(mdust_msun)
            mdust_msun_err = (
                np.asarray(s["mdust_msun_err"], float)
                if "mdust_msun_err" in names
                else np.full_like(mdust_msun, np.nan)
            )
            logmdust_err = _sigma_log10_from_linear(mdust_msun, mdust_msun_err, floor_dex=0.0)
        else:
            raise ValueError(f"NPZ has `sample`, but no dust-mass field. sample dtype fields: {names}")

        if "log_macc_msun_per_yr" in names:
            logmdot = np.asarray(s["log_macc_msun_per_yr"], float)
        elif "log_macc_msun_per_yr" in d:
            logmdot = np.asarray(d["log_macc_msun_per_yr"], float)
        else:
            logmdot = np.full_like(logmdust, np.nan)

        if "log_macc_msun_per_yr_err" in names:
            logmdot_err = np.asarray(s["log_macc_msun_per_yr_err"], float)
        elif "log_macc_err" in d:
            logmdot_err = np.asarray(d["log_macc_err"], float)
        else:
            logmdot_err = np.full_like(logmdot, np.nan)

        logmdot = np.where(np.isfinite(logmdot), logmdot, np.nan)
        logmdot_err = np.where(np.isfinite(logmdot_err) & (logmdot_err >= 0.0), logmdot_err, np.nan)

        return ObsData(
            logmdust=np.asarray(logmdust, float),
            mdust_is_det=det.astype(bool),
            logmdot=np.asarray(logmdot, float),
            logmdust_err_dex=np.asarray(logmdust_err, float),
            logmdot_err_dex=np.asarray(logmdot_err, float),
        )

    mdust = None
    for key in ("mdust_msun", "mdust", "dust_mass_msun", "Mdust_msun"):
        if key in d:
            mdust = np.asarray(d[key], float)
            break
    if mdust is None:
        raise ValueError(f"No dust-mass array found in {path}. Keys: {list(d.keys())}")

    mdust = np.clip(mdust, 1e-30, np.inf)
    logmdust = np.log10(mdust)
    det = np.asarray(d.get("detected", np.ones_like(mdust, dtype=bool)), bool)

    mdust_err = np.asarray(d.get("mdust_err_msun", np.full_like(mdust, np.nan)), float)
    logmdust_err = _sigma_log10_from_linear(mdust, mdust_err, floor_dex=0.0)

    if "log_macc_msun_per_yr" in d:
        logmdot = np.asarray(d["log_macc_msun_per_yr"], float)
    elif "mdot_msun_per_yr" in d:
        mdot = np.asarray(d["mdot_msun_per_yr"], float)
        logmdot = np.where(mdot > 0.0, np.log10(mdot), np.nan)
    else:
        logmdot = np.full_like(logmdust, np.nan)

    logmdot_err = np.asarray(d.get("log_macc_err", np.full_like(logmdot, np.nan)), float)
    logmdot = np.where(np.isfinite(logmdot), logmdot, np.nan)
    logmdot_err = np.where(np.isfinite(logmdot_err) & (logmdot_err >= 0.0), logmdot_err, np.nan)

    return ObsData(
        logmdust=np.asarray(logmdust, float),
        mdust_is_det=np.asarray(det, bool),
        logmdot=np.asarray(logmdot, float),
        logmdust_err_dex=np.asarray(logmdust_err, float),
        logmdot_err_dex=np.asarray(logmdot_err, float),
    )
