"""Analytic disc-evolution building blocks.

This module provides clean, self-contained analytic solutions for eight
population models discussed in the conversation:

1. Pure viscous evolution.
2. Pure MHD wind-driven evolution.
3. Viscous evolution with NHPP replenishment and no accretion-timescale change.
4. MHD wind-driven evolution with NHPP replenishment and no accretion-timescale change.
5. Viscous evolution with NHPP replenishment and a packet-draining accretion reservoir.
6. MHD wind-driven evolution with NHPP replenishment and an equivalent transient boost of the inverse accretion timescale.
7. Viscous evolution with stochastic accretion bursts drawn from disc mass (no external replenishment).
8. MHD wind-driven evolution with stochastic accretion bursts (no external mass addition).

Units
-----
Masses are in Msun.
Times are in Myr.
Accretion and wind rates returned to the user are in Msun / yr.

Design choices
--------------
* Gas mass is the internal state variable throughout.
* Apparent dust masses are constructed only at the end using a dust-to-gas
  ratio and an optional dust depletion factor.
* For the pure MHD models, the wind mass-loss associated with the MHD torque is
  already part of the analytic solution through f_M; we do not add a second
  identical sink by default.
* For the viscous models, an optional extra constant wind sink can be added as a
  separate external mass-loss channel.

The pure-viscous and pure-MHD scalings follow the analytic similarity solutions
in Tabone et al. (2021): viscous discs evolve as power laws in time, whereas
constant-alpha pure-wind discs decline exponentially and sigma-dependent wind
solutions can disperse in finite time.
"""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np

MSUN_PER_MYR_TO_MSUN_PER_YR = 1.0e-6
EPS = 1.0e-300


@dataclass(frozen=True)
class ViscousParams:
    """Parameters for the purely viscous similarity solution.

    Parameters
    ----------
    t_nu_myr:
        Initial viscous timescale t_nu,0 in Myr.
    extra_wind_mdot_gas_msun_per_myr:
        Optional extra constant gas mass-loss sink, separate from the viscous
        evolution, in Msun / Myr. Set to zero to recover the pure analytic
        viscous solution.
    """

    t_nu_myr: float
    extra_wind_mdot_gas_msun_per_myr: float = 0.0


@dataclass(frozen=True)
class MHDParams:
    """Parameters for the purely MHD wind-driven solution.

    Parameters
    ----------
    t_acc_myr:
        Initial accretion timescale t_acc,0 in Myr.
    f_m:
        Global mass ejection-to-accretion ratio f_M = Mdot_w / Mdot_*.
        The total mass drain rate is then dM/dt = -(1+f_M) Mdot_* = -M/(2 t_acc).
    omega:
        Sigma-dependent wind-torque exponent. omega=0 gives the constant-alpha
        pure-wind solution. omega>0 gives finite-time dispersal.
    extra_wind_mdot_gas_msun_per_myr:
        Optional second, external constant wind sink. This is disabled by
        default to avoid double-counting the MHD wind mass-loss already encoded
        by f_M.
    """

    t_acc_myr: float
    f_m: float
    omega: float = 0.0
    extra_wind_mdot_gas_msun_per_myr: float = 0.0


@dataclass(frozen=True)
class ReplenishmentParams:
    """Parameters of the NHPP replenishment process.

    The event rate is
        lambda(t) = 1 / tau_rep0 * exp(-t / tau_sf)
    so the integrated intensity is
        Lambda(t) = (tau_sf / tau_rep0) * (1 - exp(-t/tau_sf)).

    Event packet masses are drawn from a lognormal distribution with a median
    that declines with time as exp(-t_evt/tau_sf), matching the spirit of the
    previous scripts.
    """

    tau_rep0_myr: float
    tau_sf_myr: float
    log10_median_delta_mgas0: float
    sigma_delta_mgas_dex: float


@dataclass(frozen=True)
class ViscousBurstParams:
    """Transient-burst prescription for replenished viscous discs.

    Each replenishment event with packet mass DeltaM is split into

        (1 - eta_burst) DeltaM  -> main disc reservoir,
        eta_burst DeltaM        -> burst reservoir.

    The burst reservoir drains exponentially with timescale tau_burst_myr,
    producing a transient accretion spike

        Mdot_burst = M_burst / tau_burst.

    This construction is fully analytic, conservative, and keeps the burst
    amplitude tied directly to the replenished mass.
    """

    tau_burst_myr: float
    eta_burst: float = 0.5


@dataclass(frozen=True)
class MHDBurstParams:
    """Transient-timescale reduction for replenished MHD discs.

    Two closely related parameterisations are supported.

    ``boost_mode='powerlaw'``
        The legacy form in which each packet adds an exponentially decaying
        boost

            DeltaB = burst_boost_norm * (DeltaM / M_ref)**burst_boost_power.

    ``boost_mode='equivalent_packet_drain'``
        The new matched-timescale form used for the added sixth model. For a
        packet DeltaM added to a post-event disc mass M_ref, the boost is chosen
        so that the *extra* initial accretion rate is exactly DeltaM/tau_burst:

            DeltaB = (2 t_acc,0 / tau_burst) * (DeltaM / M_ref).

        This is the direct MHD analogue of routing all replenished material into
        a reservoir that drains on tau_burst. The subsequent boost still decays
        exponentially, so the evolution remains analytic between events.
    """

    tau_burst_myr: float
    burst_boost_norm: float = 1.0
    burst_boost_power: float = 1.0
    reference_mass_floor_msun: float = 1.0e-8
    boost_mode: str = "powerlaw"


@dataclass
class Snapshot:
    """State of a single disc at one age."""

    gas_mass_msun: float
    mdot_star_msun_per_yr: float
    mdot_wind_intrinsic_msun_per_yr: float
    mdot_wind_external_msun_per_yr: float
    had_replenishment: bool = False
    n_replenishments: int = 0
    time_since_last_replenishment_myr: Optional[float] = None
    burst_reservoir_msun: Optional[float] = None
    burst_boost: Optional[float] = None


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------


def _as_float_array(x: Union[np.ndarray, Iterable[float], float]) -> np.ndarray:
    return np.asarray(x, dtype=float)


def lognormal_from_median(log10_median: float, sigma_dex: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw samples from a lognormal distribution parameterised in log10-space."""
    z = rng.standard_normal(size)
    return 10.0 ** (float(log10_median) + float(sigma_dex) * z)


def draw_smooth_depletion_tail(scale_dex: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """One-sided exponential tail in log10 depletion depth.

    Returns multiplicative factors in (0, 1]. The same helper existed in the
    previous scripts and is retained here for the apparent dust masses.
    """
    scale_dex = float(scale_dex)
    if (not np.isfinite(scale_dex)) or scale_dex <= 0.0:
        return np.ones(size, dtype=float)
    u = np.clip(rng.random(size), 1e-12, 1.0 - 1e-12)
    delta_dex = -scale_dex * np.log1p(-u)
    return 10.0 ** (-delta_dex)


def gas_to_apparent_dust_mass(
    gas_mass_msun: Union[np.ndarray, float],
    dust_to_gas_ratio: float = 1.0 / 100.0,
    depletion_factor: Union[np.ndarray, float] = 1.0,
) -> np.ndarray:
    """Convert true gas mass to an apparent dust mass used for comparison."""
    gas = _as_float_array(gas_mass_msun)
    dep = _as_float_array(depletion_factor)
    return np.clip(gas * float(dust_to_gas_ratio) * dep, 0.0, np.inf)


# -----------------------------------------------------------------------------
# Base interval solutions
# -----------------------------------------------------------------------------


def viscous_mass_between_times(
    m_at_t0_msun: float,
    t0_myr: float,
    t1_myr: float,
    params: ViscousParams,
) -> float:
    """Exact viscous solution advanced between two *absolute* times.

    The similarity-solution branch satisfies

        dM/dt = - M / [2 (t_nu + t)] - W,

    where ``t`` is the absolute age since disc birth, not the elapsed time since
    the most recent replenishment event. Advancing from ``t0`` to ``t1`` gives

        M(t1) = [ M(t0) sqrt(t_nu+t0)
                  - (2/3) W ((t_nu+t1)^(3/2) - (t_nu+t0)^(3/2)) ]
                / sqrt(t_nu+t1).

    This avoids the unphysical "clock reset" in which every replenishment event
    would otherwise rejuvenate the whole viscous disc.
    """
    tnu = float(params.t_nu_myr)
    w = float(params.extra_wind_mdot_gas_msun_per_myr)
    t0 = max(float(t0_myr), 0.0)
    t1 = max(float(t1_myr), t0)

    if t1 == t0:
        return max(float(m_at_t0_msun), 0.0)

    x0 = tnu + t0
    x1 = tnu + t1
    m1 = (
        float(m_at_t0_msun) * np.sqrt(x0)
        - (2.0 / 3.0) * w * (x1 ** 1.5 - x0 ** 1.5)
    ) / np.sqrt(x1)
    return max(float(m1), 0.0)


def viscous_interval_mass(m0_msun: float, dt_myr: float, params: ViscousParams) -> float:
    """Backward-compatible wrapper for intervals starting at age zero."""
    return viscous_mass_between_times(m0_msun, 0.0, dt_myr, params)


def viscous_mdot_star_at_time(m_msun: float, t_myr: float, params: ViscousParams) -> float:
    """Instantaneous stellar accretion rate at absolute age ``t``."""
    coeff = 1.0 / (2.0 * (float(params.t_nu_myr) + max(float(t_myr), 0.0)))
    return max(float(m_msun), 0.0) * coeff * MSUN_PER_MYR_TO_MSUN_PER_YR


def viscous_interval_mdot_star(m_msun: float, dt_since_interval_start_myr: float, params: ViscousParams) -> float:
    """Backward-compatible wrapper for intervals measured from age zero."""
    return viscous_mdot_star_at_time(m_msun, dt_since_interval_start_myr, params)


def mhd_interval_mass(m0_msun: float, dt_myr: float, params: MHDParams) -> float:
    """Exact pure-MHD interval solution for the constant-alpha branch.

    With omega=0 and no external sink,

        M(t) = M0 exp[-t / (2 t_acc)].

    An optional second constant external sink W can be included analytically via

        dM/dt = -M/(2 t_acc) - W.
    """
    tacc = float(params.t_acc_myr)
    wext = float(params.extra_wind_mdot_gas_msun_per_myr)
    dt = max(float(dt_myr), 0.0)
    if dt == 0.0:
        return max(float(m0_msun), 0.0)

    if float(params.omega) != 0.0:
        return mhd_sigma_dependent_mass(m0_msun, dt, params)

    e = np.exp(-dt / (2.0 * tacc))
    m1 = (float(m0_msun) + 2.0 * tacc * wext) * e - 2.0 * tacc * wext
    return max(float(m1), 0.0)


def mhd_sigma_dependent_mass(m0_msun: float, dt_myr: float, params: MHDParams) -> float:
    """Sigma-dependent pure-MHD solution.

    For omega > 0,

        M(t) = M0 [1 - omega t / (2 t_acc,0)]^(1/omega)

    until dispersal at t = 2 t_acc,0 / omega.

    The optional extra external sink is intentionally ignored here to keep the
    evolution fully analytic and directly comparable to the similarity solution.
    """
    omega = float(params.omega)
    if omega <= 0.0:
        return mhd_interval_mass(m0_msun, dt_myr, MHDParams(
            t_acc_myr=params.t_acc_myr,
            f_m=params.f_m,
            omega=0.0,
            extra_wind_mdot_gas_msun_per_myr=params.extra_wind_mdot_gas_msun_per_myr,
        ))

    y = 1.0 - omega * max(float(dt_myr), 0.0) / (2.0 * float(params.t_acc_myr))
    if y <= 0.0:
        return 0.0
    return max(float(m0_msun), 0.0) * y ** (1.0 / omega)


def mhd_interval_rates(m_msun: float, dt_myr: float, params: MHDParams) -> Tuple[float, float, float]:
    """Return (stellar accretion, intrinsic wind, external wind) in Msun/yr."""
    m = max(float(m_msun), 0.0)
    tacc = float(params.t_acc_myr)
    f_m = float(params.f_m)
    omega = float(params.omega)

    if omega <= 0.0:
        k_total = 1.0 / (2.0 * tacc)  # total analytic mass drain rate in 1/Myr
    else:
        denom = 2.0 * tacc - omega * max(float(dt_myr), 0.0)
        if denom <= 0.0:
            return 0.0, 0.0, float(params.extra_wind_mdot_gas_msun_per_myr) * MSUN_PER_MYR_TO_MSUN_PER_YR
        k_total = 1.0 / denom

    mdot_star = m * k_total / (1.0 + f_m)
    mdot_wind_intr = f_m * mdot_star
    mdot_wind_ext = float(params.extra_wind_mdot_gas_msun_per_myr)
    return (
        mdot_star * MSUN_PER_MYR_TO_MSUN_PER_YR,
        mdot_wind_intr * MSUN_PER_MYR_TO_MSUN_PER_YR,
        mdot_wind_ext * MSUN_PER_MYR_TO_MSUN_PER_YR,
    )


# -----------------------------------------------------------------------------
# NHPP replenishment machinery
# -----------------------------------------------------------------------------


def sample_nhpp_event_times(age_myr: float, params: ReplenishmentParams, rng: np.random.Generator) -> np.ndarray:
    """Sample NHPP replenishment times up to a given age.

    The integrated intensity is inverted analytically, mirroring the event-time
    construction already used in the previous scripts.
    """
    age = max(float(age_myr), 0.0)
    tau_rep0 = float(params.tau_rep0_myr)
    tau_sf = float(params.tau_sf_myr)
    if (not np.isfinite(tau_rep0)) or tau_rep0 <= 0.0:
        return np.empty(0, dtype=float)
    if (not np.isfinite(tau_sf)) or tau_sf <= 0.0:
        raise ValueError("tau_sf_myr must be finite and > 0")

    a = tau_sf / tau_rep0
    lam_t = a * (1.0 - np.exp(-age / tau_sf))
    if lam_t <= 0.0:
        return np.empty(0, dtype=float)

    out: List[float] = []
    lam = 0.0
    while True:
        lam += -np.log(max(rng.random(), EPS))
        if lam >= lam_t:
            break
        frac = min(lam / a, 1.0 - 1.0e-15)
        t_evt = -tau_sf * np.log1p(-frac)
        out.append(float(t_evt))
    return np.asarray(out, dtype=float)


def sample_replenishment_packet_masses(
    event_times_myr: np.ndarray,
    params: ReplenishmentParams,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw packet masses for replenishment events.

    The median packet mass declines as exp(-t_evt/tau_sf), following the same
    phenomenology used in the previous replenishment scripts.
    """
    event_times_myr = _as_float_array(event_times_myr)
    if event_times_myr.size == 0:
        return np.empty(0, dtype=float)

    base_med = 10.0 ** float(params.log10_median_delta_mgas0)
    tau_sf = float(params.tau_sf_myr)
    med = np.clip(base_med * np.exp(-event_times_myr / tau_sf), EPS, np.inf)
    z = rng.standard_normal(event_times_myr.size)
    log10_m = np.log10(med) + float(params.sigma_delta_mgas_dex) * z
    return 10.0 ** log10_m


def mhd_equivalent_packet_drain_boost_increment(
    delta_msun: float,
    *,
    total_mass_post_event_msun: float,
    t_acc_myr: float,
    tau_burst_myr: float,
    reference_mass_floor_msun: float = 1.0e-8,
) -> float:
    """Boost increment that matches an initial packet-drain rate.

    The returned increment is chosen so that, immediately after a replenishment
    event, the boost-driven *extra* accretion rate is exactly

        DeltaM / tau_burst.

    With the MHD boost prescription

        Mdot_extra = [DeltaB / (2 t_acc)] M_ref,

    the required boost is therefore

        DeltaB = (2 t_acc / tau_burst) * (DeltaM / M_ref),

    with ``M_ref`` taken to be the post-event disc mass.
    """
    tau_b = float(tau_burst_myr)
    if tau_b <= 0.0:
        raise ValueError("tau_burst_myr must be > 0")
    m_ref = max(float(total_mass_post_event_msun), float(reference_mass_floor_msun))
    dme = max(float(delta_msun), 0.0)
    return (2.0 * float(t_acc_myr) / tau_b) * (dme / m_ref)


# -----------------------------------------------------------------------------
# Single-disc snapshot solvers
# -----------------------------------------------------------------------------


def snapshot_pure_viscous(age_myr: float, m0_gas_msun: float, params: ViscousParams) -> Snapshot:
    gas = viscous_mass_between_times(m0_gas_msun, 0.0, age_myr, params)
    mdot_star = viscous_mdot_star_at_time(gas, age_myr, params)
    return Snapshot(
        gas_mass_msun=gas,
        mdot_star_msun_per_yr=mdot_star,
        mdot_wind_intrinsic_msun_per_yr=0.0,
        mdot_wind_external_msun_per_yr=float(params.extra_wind_mdot_gas_msun_per_myr) * MSUN_PER_MYR_TO_MSUN_PER_YR,
    )


def snapshot_pure_mhd(age_myr: float, m0_gas_msun: float, params: MHDParams) -> Snapshot:
    gas = mhd_interval_mass(m0_gas_msun, age_myr, params)
    mdot_star, mdot_wind_intr, mdot_wind_ext = mhd_interval_rates(gas, age_myr, params)
    return Snapshot(
        gas_mass_msun=gas,
        mdot_star_msun_per_yr=mdot_star,
        mdot_wind_intrinsic_msun_per_yr=mdot_wind_intr,
        mdot_wind_external_msun_per_yr=mdot_wind_ext,
    )


def snapshot_viscous_replenished(
    age_myr: float,
    m0_gas_msun: float,
    viscous: ViscousParams,
    replenishment: ReplenishmentParams,
    burst: ViscousBurstParams,
    rng: np.random.Generator,
) -> Snapshot:
    """Analytic replenished viscous model with a burst reservoir.

    Discussion
    ----------
    This is the cleanest conservative analytic construction we found for the
    replenished viscous case. Each event adds gas mass DeltaM. A fraction
    eta_burst of DeltaM is placed into a short-lived burst reservoir that drains
    exponentially onto the star, while the remainder joins the main disc and
    evolves under the standard viscous similarity solution.

    The burst amplitude is therefore set directly by the replenished mass,
    and the decay is controlled by a single burst timescale tau_burst_myr.
    Between replenishments, both the main reservoir and the burst reservoir are
    evolved analytically.
    """
    age = max(float(age_myr), 0.0)
    eta = float(np.clip(burst.eta_burst, 0.0, 1.0))
    tau_b = float(burst.tau_burst_myr)
    if tau_b <= 0.0:
        raise ValueError("tau_burst_myr must be > 0")

    t_evt = sample_nhpp_event_times(age, replenishment, rng)
    dm_evt = sample_replenishment_packet_masses(t_evt, replenishment, rng)

    main = max(float(m0_gas_msun), 0.0)
    burst_res = 0.0
    t_prev = 0.0

    for te, dme in zip(t_evt, dm_evt):
        dt = te - t_prev
        if dt > 0.0:
            main = viscous_mass_between_times(main, t_prev, te, viscous)
            burst_res *= np.exp(-dt / tau_b)
        main += (1.0 - eta) * dme
        burst_res += eta * dme
        t_prev = te

    dt = age - t_prev
    if dt > 0.0:
        main = viscous_mass_between_times(main, t_prev, age, viscous)
        burst_res *= np.exp(-dt / tau_b)

    gas = main + burst_res
    mdot_visc = viscous_mdot_star_at_time(main, age, viscous)
    mdot_burst = burst_res / tau_b * MSUN_PER_MYR_TO_MSUN_PER_YR

    t_last = float(age - t_evt[-1]) if t_evt.size else age
    return Snapshot(
        gas_mass_msun=gas,
        mdot_star_msun_per_yr=mdot_visc + mdot_burst,
        mdot_wind_intrinsic_msun_per_yr=0.0,
        mdot_wind_external_msun_per_yr=float(viscous.extra_wind_mdot_gas_msun_per_myr) * MSUN_PER_MYR_TO_MSUN_PER_YR,
        had_replenishment=bool(t_evt.size > 0),
        n_replenishments=int(t_evt.size),
        time_since_last_replenishment_myr=t_last,
        burst_reservoir_msun=burst_res,
        burst_boost=None,
    )


def snapshot_mhd_replenished(
    age_myr: float,
    m0_gas_msun: float,
    mhd: MHDParams,
    replenishment: ReplenishmentParams,
    burst: MHDBurstParams,
    rng: np.random.Generator,
) -> Snapshot:
    """Analytic replenished MHD model with transient reductions of t_acc.

    The total mass evolves according to

        dM/dt = - k(t) M,
        k(t) = [1 + B(t)] / (2 t_acc,0),

    where B(t) is the sum of exponentially decaying event-driven boosts. With a
    shared tau_burst, only the total boost amplitude at the beginning of each
    interval is needed.
    """
    if float(mhd.omega) != 0.0:
        raise ValueError("The replenished MHD model is implemented for omega=0 only.")

    age = max(float(age_myr), 0.0)
    tau_b = float(burst.tau_burst_myr)
    if tau_b <= 0.0:
        raise ValueError("tau_burst_myr must be > 0")

    t_evt = sample_nhpp_event_times(age, replenishment, rng)
    dm_evt = sample_replenishment_packet_masses(t_evt, replenishment, rng)

    mass = max(float(m0_gas_msun), 0.0)
    boost_amp = 0.0
    t_prev = 0.0
    tacc0 = float(mhd.t_acc_myr)

    def _advance(mass0: float, boost0: float, dt_seg: float) -> Tuple[float, float]:
        if dt_seg <= 0.0:
            return mass0, boost0
        exp_term = np.exp(-dt_seg / tau_b)
        integral = dt_seg + boost0 * tau_b * (1.0 - exp_term)
        mass1 = mass0 * np.exp(-integral / (2.0 * tacc0))
        boost1 = boost0 * exp_term
        return mass1, boost1

    for te, dme in zip(t_evt, dm_evt):
        dt = te - t_prev
        mass, boost_amp = _advance(mass, boost_amp, dt)
        mass += dme
        if burst.boost_mode == "equivalent_packet_drain":
            boost_inc = mhd_equivalent_packet_drain_boost_increment(
                dme,
                total_mass_post_event_msun=mass,
                t_acc_myr=tacc0,
                tau_burst_myr=tau_b,
                reference_mass_floor_msun=float(burst.reference_mass_floor_msun),
            )
        elif burst.boost_mode == "powerlaw":
            m_ref = max(mass, float(burst.reference_mass_floor_msun))
            boost_inc = float(burst.burst_boost_norm) * (dme / m_ref) ** float(burst.burst_boost_power)
        else:
            raise ValueError(
                f"Unknown MHDBurstParams.boost_mode='{burst.boost_mode}'. "
                "Expected 'powerlaw' or 'equivalent_packet_drain'."
            )
        boost_amp += boost_inc
        t_prev = te

    dt = age - t_prev
    mass, boost_amp = _advance(mass, boost_amp, dt)

    k_total = (1.0 + boost_amp) / (2.0 * tacc0)
    mdot_star = mass * k_total / (1.0 + float(mhd.f_m)) * MSUN_PER_MYR_TO_MSUN_PER_YR
    mdot_wind_intr = float(mhd.f_m) * mdot_star

    t_last = float(age - t_evt[-1]) if t_evt.size else age
    return Snapshot(
        gas_mass_msun=mass,
        mdot_star_msun_per_yr=mdot_star,
        mdot_wind_intrinsic_msun_per_yr=mdot_wind_intr,
        mdot_wind_external_msun_per_yr=float(mhd.extra_wind_mdot_gas_msun_per_myr) * MSUN_PER_MYR_TO_MSUN_PER_YR,
        had_replenishment=bool(t_evt.size > 0),
        n_replenishments=int(t_evt.size),
        time_since_last_replenishment_myr=t_last,
        burst_reservoir_msun=None,
        burst_boost=boost_amp,
    )


def snapshot_viscous_bursting(
    age_myr: float,
    m0_gas_msun: float,
    viscous: ViscousParams,
    replenishment: ReplenishmentParams,
    burst: ViscousBurstParams,
    rng: np.random.Generator,
) -> Snapshot:
    """Viscous disc with stochastic accretion bursts drawn from disc mass.

    Identical to the replenished accreting model except that each burst event
    draws mass *from the main disc* rather than injecting external material.
    At each event a mass dme (drawn from the replenishment packet distribution)
    is transferred from the main disc into the burst reservoir; it then drains
    exponentially onto the star with timescale tau_burst.

    The disc mass budget is strictly conserved: total gas = main + burst_res at
    all times.  Net effect is purely a redistribution of when mass accretes —
    no net replenishment occurs.
    """
    age = max(float(age_myr), 0.0)
    tau_b = float(burst.tau_burst_myr)
    if tau_b <= 0.0:
        raise ValueError("tau_burst_myr must be > 0")

    t_evt = sample_nhpp_event_times(age, replenishment, rng)
    dm_evt = sample_replenishment_packet_masses(t_evt, replenishment, rng)

    main = max(float(m0_gas_msun), 0.0)
    burst_res = 0.0
    t_prev = 0.0

    for te, dme in zip(t_evt, dm_evt):
        dt = te - t_prev
        if dt > 0.0:
            main = viscous_mass_between_times(main, t_prev, te, viscous)
            burst_res *= np.exp(-dt / tau_b)
        # Move dme from main disc to burst reservoir (capped at available mass)
        transfer = min(float(dme), main)
        main -= transfer
        burst_res += transfer
        t_prev = te

    dt = age - t_prev
    if dt > 0.0:
        main = viscous_mass_between_times(main, t_prev, age, viscous)
        burst_res *= np.exp(-dt / tau_b)

    gas = main + burst_res
    mdot_visc = viscous_mdot_star_at_time(main, age, viscous)
    mdot_burst = burst_res / tau_b * MSUN_PER_MYR_TO_MSUN_PER_YR

    t_last = float(age - t_evt[-1]) if t_evt.size else age
    return Snapshot(
        gas_mass_msun=gas,
        mdot_star_msun_per_yr=mdot_visc + mdot_burst,
        mdot_wind_intrinsic_msun_per_yr=0.0,
        mdot_wind_external_msun_per_yr=float(viscous.extra_wind_mdot_gas_msun_per_myr) * MSUN_PER_MYR_TO_MSUN_PER_YR,
        had_replenishment=bool(t_evt.size > 0),
        n_replenishments=int(t_evt.size),
        time_since_last_replenishment_myr=t_last,
        burst_reservoir_msun=burst_res,
        burst_boost=None,
    )


def snapshot_mhd_bursting(
    age_myr: float,
    m0_gas_msun: float,
    mhd: MHDParams,
    replenishment: ReplenishmentParams,
    burst: MHDBurstParams,
    rng: np.random.Generator,
) -> Snapshot:
    """MHD disc with stochastic accretion bursts and no external mass injection.

    Identical to the replenished MHD accreting model except that the burst
    boost is applied at each event without adding the packet mass to the disc.
    The boost amplitude is computed via the same ``equivalent_packet_drain``
    prescription so that the burst accretion signature is physically consistent,
    but the disc does not receive any net replenishment.
    """
    if float(mhd.omega) != 0.0:
        raise ValueError("The bursting MHD model is implemented for omega=0 only.")

    age = max(float(age_myr), 0.0)
    tau_b = float(burst.tau_burst_myr)
    if tau_b <= 0.0:
        raise ValueError("tau_burst_myr must be > 0")

    t_evt = sample_nhpp_event_times(age, replenishment, rng)
    dm_evt = sample_replenishment_packet_masses(t_evt, replenishment, rng)

    mass = max(float(m0_gas_msun), 0.0)
    boost_amp = 0.0
    t_prev = 0.0
    tacc0 = float(mhd.t_acc_myr)

    def _advance(mass0: float, boost0: float, dt_seg: float) -> Tuple[float, float]:
        if dt_seg <= 0.0:
            return mass0, boost0
        exp_term = np.exp(-dt_seg / tau_b)
        integral = dt_seg + boost0 * tau_b * (1.0 - exp_term)
        mass1 = mass0 * np.exp(-integral / (2.0 * tacc0))
        boost1 = boost0 * exp_term
        return mass1, boost1

    for te, dme in zip(t_evt, dm_evt):
        dt = te - t_prev
        mass, boost_amp = _advance(mass, boost_amp, dt)
        # No mass += dme — burst amplitude is applied without external injection
        boost_inc = mhd_equivalent_packet_drain_boost_increment(
            dme,
            total_mass_post_event_msun=max(mass, float(burst.reference_mass_floor_msun)),
            t_acc_myr=tacc0,
            tau_burst_myr=tau_b,
            reference_mass_floor_msun=float(burst.reference_mass_floor_msun),
        )
        boost_amp += boost_inc
        t_prev = te

    dt = age - t_prev
    mass, boost_amp = _advance(mass, boost_amp, dt)

    k_total = (1.0 + boost_amp) / (2.0 * tacc0)
    mdot_star = mass * k_total / (1.0 + float(mhd.f_m)) * MSUN_PER_MYR_TO_MSUN_PER_YR
    mdot_wind_intr = float(mhd.f_m) * mdot_star

    t_last = float(age - t_evt[-1]) if t_evt.size else age
    return Snapshot(
        gas_mass_msun=mass,
        mdot_star_msun_per_yr=mdot_star,
        mdot_wind_intrinsic_msun_per_yr=mdot_wind_intr,
        mdot_wind_external_msun_per_yr=float(mhd.extra_wind_mdot_gas_msun_per_myr) * MSUN_PER_MYR_TO_MSUN_PER_YR,
        had_replenishment=bool(t_evt.size > 0),
        n_replenishments=int(t_evt.size),
        time_since_last_replenishment_myr=t_last,
        burst_reservoir_msun=None,
        burst_boost=boost_amp,
    )


# =============================================================================
# Optional Numba JIT acceleration for replenishment / bursting models
#
# When numba is installed these population-level functions compile the outer
# disc loop AND the inner per-event loop together, eliminating Python overhead
# for both.  The NHPP sampling uses a Poisson-count + analytic-inverse-CDF
# approach (no Python while-loop) so the event-time generation is also cheap.
#
# RNG note: numba @njit uses numpy's legacy global MT19937 state (seeded via
# np.random.seed before each call) rather than the Generator objects used
# elsewhere.  Results are reproducible but will differ from the non-JIT path.
# =============================================================================

try:
    import numba as _numba
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

if NUMBA_AVAILABLE:
    _MYR2YR = MSUN_PER_MYR_TO_MSUN_PER_YR
    _JEPS   = 1.0e-300

    @_numba.njit(cache=True)
    def _nhpp_times_jit(age, tau_rep0, tau_sf):
        a     = tau_sf / tau_rep0
        lam_t = a * (1.0 - np.exp(-age / tau_sf))
        if lam_t <= 0.0:
            return np.empty(0, np.float64)
        n = np.random.poisson(lam_t)
        if n == 0:
            return np.empty(0, np.float64)
        t = np.empty(n, np.float64)
        for k in range(n):
            u    = np.random.uniform(0.0, lam_t)
            frac = min(u / a, 1.0 - 1.0e-15)
            t[k] = -tau_sf * np.log1p(-frac)
        t.sort()
        return t

    @_numba.njit(cache=True)
    def _packet_masses_jit(t_evts, base_log10_med, tau_sf, sigma_dex):
        n  = len(t_evts)
        dm = np.empty(n, np.float64)
        for k in range(n):
            med     = 10.0 ** base_log10_med * np.exp(-t_evts[k] / tau_sf)
            log10_m = np.log10(max(med, _JEPS)) + sigma_dex * np.random.standard_normal()
            dm[k]   = 10.0 ** log10_m
        return dm

    @_numba.njit(cache=True)
    def _visc_advance_jit(mass, t0, t1, t_nu, wind):
        if t1 <= t0:
            return max(mass, 0.0)
        x0 = t_nu + t0
        x1 = t_nu + t1
        return max(
            (mass * np.sqrt(x0) - (2.0 / 3.0) * wind * (x1 ** 1.5 - x0 ** 1.5))
            / np.sqrt(x1),
            0.0,
        )

    @_numba.njit(cache=True)
    def _mhd_advance_jit(mass, boost, dt, tau_b, t_acc):
        if dt <= 0.0:
            return mass, boost
        exp_b    = np.exp(-dt / tau_b)
        integral = dt + boost * tau_b * (1.0 - exp_b)
        return mass * np.exp(-integral / (2.0 * t_acc)), boost * exp_b

    @_numba.njit(cache=True)
    def _pop_viscous_replenished_jit(ages, m0s, t_nus, wind, tau_rep0, tau_sf,
                                     base_log10_med, sigma_dex, eta, tau_b):
        n   = len(ages)
        gas = np.empty(n, np.float64)
        mdt = np.empty(n, np.float64)
        for i in range(n):
            t_evts  = _nhpp_times_jit(ages[i], tau_rep0, tau_sf)
            dm_evts = _packet_masses_jit(t_evts, base_log10_med, tau_sf, sigma_dex)
            main    = max(m0s[i], 0.0)
            bres    = 0.0
            t_prev  = 0.0
            for k in range(len(t_evts)):
                te     = t_evts[k]
                main   = _visc_advance_jit(main, t_prev, te, t_nus[i], wind)
                bres  *= np.exp(-(te - t_prev) / tau_b)
                dme    = dm_evts[k]
                main  += (1.0 - eta) * dme
                bres  += eta * dme
                t_prev = te
            main   = _visc_advance_jit(main, t_prev, ages[i], t_nus[i], wind)
            bres  *= np.exp(-(ages[i] - t_prev) / tau_b)
            gas[i] = main + bres
            mdt[i] = (max(main, 0.0) / (2.0 * (t_nus[i] + ages[i])) + bres / tau_b) * _MYR2YR
        return gas, mdt

    @_numba.njit(cache=True)
    def _pop_viscous_bursting_jit(ages, m0s, t_nus, wind, tau_rep0, tau_sf,
                                  base_log10_med, sigma_dex, tau_b):
        n   = len(ages)
        gas = np.empty(n, np.float64)
        mdt = np.empty(n, np.float64)
        for i in range(n):
            t_evts  = _nhpp_times_jit(ages[i], tau_rep0, tau_sf)
            dm_evts = _packet_masses_jit(t_evts, base_log10_med, tau_sf, sigma_dex)
            main    = max(m0s[i], 0.0)
            bres    = 0.0
            t_prev  = 0.0
            for k in range(len(t_evts)):
                te     = t_evts[k]
                main   = _visc_advance_jit(main, t_prev, te, t_nus[i], wind)
                bres  *= np.exp(-(te - t_prev) / tau_b)
                tr     = min(dm_evts[k], main)
                main  -= tr
                bres  += tr
                t_prev = te
            main   = _visc_advance_jit(main, t_prev, ages[i], t_nus[i], wind)
            bres  *= np.exp(-(ages[i] - t_prev) / tau_b)
            gas[i] = main + bres
            mdt[i] = (max(main, 0.0) / (2.0 * (t_nus[i] + ages[i])) + bres / tau_b) * _MYR2YR
        return gas, mdt

    @_numba.njit(cache=True)
    def _pop_mhd_replenished_jit(ages, m0s, t_accs, f_m, tau_rep0, tau_sf,
                                 base_log10_med, sigma_dex, tau_b):
        n   = len(ages)
        gas = np.empty(n, np.float64)
        mdt = np.empty(n, np.float64)
        for i in range(n):
            t_evts  = _nhpp_times_jit(ages[i], tau_rep0, tau_sf)
            dm_evts = _packet_masses_jit(t_evts, base_log10_med, tau_sf, sigma_dex)
            mass    = max(m0s[i], 0.0)
            boost   = 0.0
            t_prev  = 0.0
            for k in range(len(t_evts)):
                mass, boost = _mhd_advance_jit(mass, boost, t_evts[k] - t_prev, tau_b, t_accs[i])
                mass       += dm_evts[k]
                t_prev      = t_evts[k]
            mass, boost = _mhd_advance_jit(mass, boost, ages[i] - t_prev, tau_b, t_accs[i])
            gas[i] = mass
            mdt[i] = mass * (1.0 + boost) / (2.0 * t_accs[i]) / (1.0 + f_m) * _MYR2YR
        return gas, mdt

    @_numba.njit(cache=True)
    def _pop_mhd_drain_jit(ages, m0s, t_accs, f_m, tau_rep0, tau_sf,
                           base_log10_med, sigma_dex, tau_b, mass_floor, inject):
        n   = len(ages)
        gas = np.empty(n, np.float64)
        mdt = np.empty(n, np.float64)
        for i in range(n):
            t_evts  = _nhpp_times_jit(ages[i], tau_rep0, tau_sf)
            dm_evts = _packet_masses_jit(t_evts, base_log10_med, tau_sf, sigma_dex)
            mass    = max(m0s[i], 0.0)
            boost   = 0.0
            t_prev  = 0.0
            for k in range(len(t_evts)):
                mass, boost = _mhd_advance_jit(mass, boost, t_evts[k] - t_prev, tau_b, t_accs[i])
                dme         = dm_evts[k]
                if inject:
                    mass += dme
                m_ref  = max(mass, mass_floor)
                boost += (2.0 * t_accs[i] / tau_b) * (dme / m_ref)
                t_prev = t_evts[k]
            mass, boost = _mhd_advance_jit(mass, boost, ages[i] - t_prev, tau_b, t_accs[i])
            gas[i] = mass
            mdt[i] = mass * (1.0 + boost) / (2.0 * t_accs[i]) / (1.0 + f_m) * _MYR2YR
        return gas, mdt
