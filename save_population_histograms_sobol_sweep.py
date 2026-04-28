#!/usr/bin/env python3
"""Save 2D population histograms (mdot × mass) and mean disc lifetimes from Sobol sweep.

This script performs a uniform Sobol-based parameter-space exploration and saves two
outputs per parameter point:

  counts_2d   (n_mdot, n_mass) float32 — age-integrated 2D histogram in log10(mdot) ×
              log10(mass) space.  Objects whose mdot or mass fall below the lowest bin
              edge are excluded.

  lifetime    scalar float32 — mean disc lifetime in Myr, defined as the fraction of
              simulated objects whose accretion rate exceeds a threshold (default
              log10(Msun/yr) = -9.5) multiplied by the simulation time range.  Because
              ages are drawn uniformly from [0, age_max], this fraction equals
              mean_lifetime / age_max.

The age axis is dropped relative to earlier script versions: the surrogate model only
needs to predict the 2D distribution and the mean lifetime scalar, not a full 3D
(mdot, mass, age) cube.  This removes most of the sparsity that made the 3D histogram
hard to fit.

Dust depletion is not applied (all objects have depletion_factor=1.0).
No likelihood-based optimization or whitening is performed (this is training data).
"""

import argparse
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.stats import qmc as _qmc
    _QMC_BACKEND = "scipy"
except ImportError:
    _qmc = None
    try:
        import sobol_seq as _sobol_seq
        _QMC_BACKEND = "sobol_seq"
    except ImportError:
        _sobol_seq = None
        _QMC_BACKEND = "numpy"

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


def _unlink_if_exists(p):
    # Path.unlink(missing_ok=True) is Python 3.8+; use try/except for 3.6
    try:
        p.unlink()
    except OSError:
        pass

from disc_analytic_models_revised import (
    MHDBurstParams,
    MHDParams,
    ReplenishmentParams,
    ViscousBurstParams,
    ViscousParams,
)
from disc_population_models_revised import (
    PopulationHyperParams,
    PopulationSimulator,
)

Transform = str  # one of "lin" or "log10"

# =============================================================================
# Parameter specifications (reused from find_sobol_analytic_models_lifetime_nc_revised.py)
# =============================================================================


@dataclass(frozen=True)
class ParamSpec:
    name: str
    lo: float
    hi: float
    transform: Transform = "lin"

    def to_internal(self, value: float) -> float:
        if self.transform == "lin":
            return float(value)
        if value <= 0.0:
            return float("nan")
        return float(np.log10(value))

    def from_internal(self, x: float) -> float:
        if self.transform == "lin":
            return float(x)
        return float(10.0 ** x)

    def bounds_internal(self) -> Tuple[float, float]:
        if self.transform == "lin":
            return float(self.lo), float(self.hi)
        return float(np.log10(self.lo)), float(np.log10(self.hi))


MODEL_ALIASES: Dict[str, str] = {
    "1": "viscous",
    "2": "mhd",
    "3": "viscous_replenished",
    "4": "mhd_replenished",
    "5": "viscous_replenished_accreting",
    "6": "mhd_replenished_accreting",
    "7": "viscous_bursting",
    "8": "mhd_bursting",
    "viscous": "viscous",
    "mhd": "mhd",
    "viscous_replenished": "viscous_replenished",
    "mhd_replenished": "mhd_replenished",
    "viscous_replenished_accreting": "viscous_replenished_accreting",
    "mhd_replenished_accreting": "mhd_replenished_accreting",
    "viscous_bursting": "viscous_bursting",
    "mhd_bursting": "mhd_bursting",
}


def canonical_model_name(model: str) -> str:
    key = str(model).strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(
            f"Unknown model '{model}'. Expected one of: "
            f"{', '.join(sorted(MODEL_ALIASES))}."
        )
    return MODEL_ALIASES[key]


def param_specs_for_model(model: str, lifetime_myr: float) -> List[ParamSpec]:
    lifetime_hi = max(float(lifetime_myr), 0.05)
    time_hi = max(2.0 * lifetime_hi, 10.0)

    common = [
        ParamSpec("log10_median_mgas0", -4.0, -0.3, "lin"),
        ParamSpec("sigma_mgas0_dex", 0.05, 1.5, "lin"),
        ParamSpec("log10_median_timescale_myr", math.log10(0.01), 1.0, "lin"),
        ParamSpec("sigma_timescale_dex", 0.0, 1.2, "lin"),
        # sigma_dust_depletion_dex intentionally excluded: only affects dust masses,
        # not gas masses or accretion rates, so has no influence on the histograms.
        # Hardcoded to 0.0 in _simulator_from_params.
    ]

    if model == "viscous":
        return common + [
            ParamSpec("log10_extra_wind_mdot_gas_msunyr", -9.5, -6.5, "lin"),
        ]

    if model == "mhd":
        return common + [
            ParamSpec("log10_f_m", 1.0e-3, 50.0, "log10"),
            ParamSpec("omega", 0.0, 2.0, "lin"),
        ]

    repl = [
        ParamSpec("log10_tau_rep0_myr", 0.01, 5.0, "log10"),
        ParamSpec("log10_tau_sf_myr", 0.5, 5.0, "log10"),
        ParamSpec("log10_median_delta_mgas0", -3.0, -1.0, "lin"),
        ParamSpec("sigma_delta_mgas_dex", 0.0, 1.5, "lin"),
    ]
    tau_burst_spec = ParamSpec("log10_tau_burst_myr", 0.1, min(time_hi, 5.0), "log10")

    if model == "viscous_replenished":
        return common + [
            ParamSpec("log10_extra_wind_mdot_gas_msunyr", -9.0, -7.0, "lin"),
        ] + repl

    if model == "mhd_replenished":
        return common + [
            ParamSpec("log10_f_m", 1.0e-3, 50.0, "log10"),
        ] + repl

    if model == "viscous_replenished_accreting":
        return common + [
            ParamSpec("log10_extra_wind_mdot_gas_msunyr", -9.0, -7.0, "lin"),
        ] + repl + [tau_burst_spec]

    if model == "mhd_replenished_accreting":
        return common + [
            ParamSpec("log10_f_m", 1.0e-3, 50.0, "log10"),
        ] + repl + [tau_burst_spec]

    if model == "viscous_bursting":
        return common + [
            ParamSpec("log10_extra_wind_mdot_gas_msunyr", -9.0, -7.0, "lin"),
        ] + repl + [tau_burst_spec]

    if model == "mhd_bursting":
        return common + [
            ParamSpec("log10_f_m", 1.0e-3, 50.0, "log10"),
        ] + repl + [tau_burst_spec]

    raise ValueError(f"Unsupported model '{model}'")


# =============================================================================
# Histogram building
# =============================================================================


@dataclass(frozen=True)
class HistogramSpec:
    """Specification for 2D population histogram bins (log10-mdot × log10-mass).

    The age axis is dropped: the surrogate predicts the population projected
    over all ages plus a single mean-lifetime scalar.
    """
    mdot_min: float
    mdot_max: float
    mdot_nbins: int
    mass_min: float
    mass_max: float
    mass_nbins: int
    age_max: float                      # simulation time range in Myr (for lifetime calc)
    lifetime_threshold_log10: float = -9.5  # log10(Msun/yr) threshold for disc lifetime

    def bin_edges(self) -> Dict[str, np.ndarray]:
        """Return dictionary of bin edges for each dimension."""
        return {
            "mdot": np.linspace(self.mdot_min, self.mdot_max, self.mdot_nbins + 1),
            "mass": np.linspace(self.mass_min, self.mass_max, self.mass_nbins + 1),
        }

    def histogram_shape(self) -> Tuple[int, ...]:
        """Return shape of histogram array: (mdot_nbins, mass_nbins)"""
        return (self.mdot_nbins, self.mass_nbins)


def build_2d_histogram_and_lifetime(
    gas_masses: np.ndarray,
    mdots: np.ndarray,
    spec: HistogramSpec,
) -> Tuple[np.ndarray, float]:
    """Build a 2D (mdot × mass) histogram and compute mean disc lifetime.

    The age axis is marginalised out: all simulated objects (drawn at uniform
    random ages from [0, age_max]) are projected into the (log10-mdot,
    log10-mass) plane regardless of their age.

    Mean lifetime is estimated from the fraction of objects whose accretion
    rate exceeds ``spec.lifetime_threshold_log10`` (in log10 Msun/yr).
    Because ages are drawn uniformly from [0, age_max], this fraction equals
    mean_lifetime / age_max.

    Parameters
    ----------
    gas_masses : ndarray  (n_objects,)  gas mass in Msun
    mdots      : ndarray  (n_objects,)  accretion rate in Msun/yr
    spec       : HistogramSpec

    Returns
    -------
    counts_2d       : float32 array shape (mdot_nbins, mass_nbins)
    mean_lifetime   : float  mean disc lifetime in Myr
    """
    gas_masses = np.asarray(gas_masses, dtype=float)
    mdots      = np.asarray(mdots,      dtype=float)

    # ── Mean lifetime by accretion threshold ──────────────────────────────
    alive_thresh      = 10.0 ** spec.lifetime_threshold_log10
    fraction_alive    = float(np.mean(mdots > alive_thresh))
    mean_lifetime_myr = fraction_alive * spec.age_max

    # ── 2D histogram: objects within the histogram range ──────────────────
    edges      = spec.bin_edges()
    edges_mdot = edges["mdot"]
    edges_mass = edges["mass"]
    mdot_hist_thresh = 10.0 ** np.amin(edges_mdot)   # linear Msun/yr
    mass_hist_thresh = 10.0 ** np.amin(edges_mass)   # linear Msun

    mask = (mdots > mdot_hist_thresh) & (gas_masses > mass_hist_thresh)
    if np.any(mask):
        log_mdots  = np.log10(np.clip(mdots[mask],      1e-300, None))
        log_masses = np.log10(np.clip(gas_masses[mask], 1e-300, None))
        counts_2d, _, _ = np.histogram2d(
            log_mdots, log_masses,
            bins=[edges_mdot, edges_mass],
        )
    else:
        counts_2d = np.zeros((spec.mdot_nbins, spec.mass_nbins), dtype=np.float64)

    return counts_2d.astype(np.float32), mean_lifetime_myr


# =============================================================================
# Parameter conversion helpers
# =============================================================================


def _params_from_internal(x: np.ndarray, specs: List[ParamSpec]) -> Dict[str, float]:
    x = np.asarray(x, float)
    return {sp.name: sp.from_internal(float(xi)) for xi, sp in zip(x, specs)}


def _simulator_from_params(
    model: str, params: Dict[str, float], n_sim: int, seed: int, lifetime_myr: float
) -> Tuple[PopulationSimulator, dict]:
    """Create simulator and kwargs for a given parameter set."""
    hyper = PopulationHyperParams(
        n_objects=int(n_sim),
        age_max_myr=float(lifetime_myr),
        log10_median_mgas0=float(params["log10_median_mgas0"]),
        sigma_mgas0_dex=float(params["sigma_mgas0_dex"]),
        log10_median_timescale_myr=float(params["log10_median_timescale_myr"]),
        sigma_timescale_dex=float(params["sigma_timescale_dex"]),
        sigma_dust_depletion_dex=0.0,  # not a free parameter; no effect on gas masses
        seed=int(seed),
    )
    sim = PopulationSimulator(hyper)

    if model == "viscous":
        extra = 10.0 ** float(params["log10_extra_wind_mdot_gas_msunyr"]) * 1.0e6
        kwargs = {
            "model": "viscous",
            "viscous_template": ViscousParams(t_nu_myr=1.0, extra_wind_mdot_gas_msun_per_myr=extra),
        }
        return sim, kwargs

    if model == "mhd":
        kwargs = {
            "model": "mhd",
            "mhd_template": MHDParams(
                t_acc_myr=1.0,
                f_m=float(params["log10_f_m"]),
                omega=float(params["omega"]),
                extra_wind_mdot_gas_msun_per_myr=0.0,
            ),
        }
        return sim, kwargs

    replenishment = ReplenishmentParams(
        tau_rep0_myr=float(params["log10_tau_rep0_myr"]),
        tau_sf_myr=float(params["log10_tau_sf_myr"]),
        log10_median_delta_mgas0=float(params["log10_median_delta_mgas0"]),
        sigma_delta_mgas_dex=float(params["sigma_delta_mgas_dex"]),
    )

    if model == "viscous_replenished":
        extra = 10.0 ** float(params["log10_extra_wind_mdot_gas_msunyr"]) * 1.0e6
        kwargs = {
            "model": "viscous_replenished",
            "viscous_template": ViscousParams(t_nu_myr=1.0, extra_wind_mdot_gas_msun_per_myr=extra),
            "replenishment": replenishment,
        }
        return sim, kwargs

    if model == "mhd_replenished":
        kwargs = {
            "model": "mhd_replenished",
            "mhd_template": MHDParams(
                t_acc_myr=1.0,
                f_m=float(params["log10_f_m"]),
                omega=0.0,
                extra_wind_mdot_gas_msun_per_myr=0.0,
            ),
            "replenishment": replenishment,
        }
        return sim, kwargs

    if model == "viscous_replenished_accreting":
        extra = 10.0 ** float(params["log10_extra_wind_mdot_gas_msunyr"]) * 1.0e6
        kwargs = {
            "model": "viscous_replenished_accreting",
            "viscous_template": ViscousParams(t_nu_myr=1.0, extra_wind_mdot_gas_msun_per_myr=extra),
            "replenishment": replenishment,
            "viscous_burst": ViscousBurstParams(
                tau_burst_myr=float(params["log10_tau_burst_myr"]),
                eta_burst=1.0,
            ),
        }
        return sim, kwargs

    if model == "mhd_replenished_accreting":
        kwargs = {
            "model": "mhd_replenished_accreting",
            "mhd_template": MHDParams(
                t_acc_myr=1.0,
                f_m=float(params["log10_f_m"]),
                omega=0.0,
                extra_wind_mdot_gas_msun_per_myr=0.0,
            ),
            "replenishment": replenishment,
            "mhd_burst": MHDBurstParams(
                tau_burst_myr=float(params["log10_tau_burst_myr"]),
                burst_boost_norm=0.0,
                burst_boost_power=1.0,
                reference_mass_floor_msun=1.0e-7,
                boost_mode="equivalent_packet_drain",
            ),
        }
        return sim, kwargs

    if model == "viscous_bursting":
        extra = 10.0 ** float(params["log10_extra_wind_mdot_gas_msunyr"]) * 1.0e6
        kwargs = {
            "model": "viscous_bursting",
            "viscous_template": ViscousParams(t_nu_myr=1.0, extra_wind_mdot_gas_msun_per_myr=extra),
            "replenishment": replenishment,
            "viscous_burst": ViscousBurstParams(
                tau_burst_myr=float(params["log10_tau_burst_myr"]),
                eta_burst=1.0,
            ),
        }
        return sim, kwargs

    if model == "mhd_bursting":
        kwargs = {
            "model": "mhd_bursting",
            "mhd_template": MHDParams(
                t_acc_myr=1.0,
                f_m=float(params["log10_f_m"]),
                omega=0.0,
                extra_wind_mdot_gas_msun_per_myr=0.0,
            ),
            "replenishment": replenishment,
            "mhd_burst": MHDBurstParams(
                tau_burst_myr=float(params["log10_tau_burst_myr"]),
                burst_boost_norm=0.0,
                burst_boost_power=1.0,
                reference_mass_floor_msun=1.0e-7,
                boost_mode="equivalent_packet_drain",
            ),
        }
        return sim, kwargs

    raise ValueError(f"Unsupported model '{model}'")




# =============================================================================
# Cache I/O helpers
# =============================================================================


def _default_outdir() -> Path:
    return Path.cwd() / "histogram_outputs"


def _default_run_name(model: str) -> str:
    return f"histograms_{model}"


def _read_checkpoint(ckpt_path: Path) -> Optional[dict]:
    """Read checkpoint metadata and parameter arrays (NOT histograms).

    The checkpoint NPZ stores only meta, X, and theta — the small arrays.
    Histogram data lives in the companion ``.f32bin`` file so it is never
    loaded into RAM in bulk.
    """
    try:
        z = np.load(ckpt_path, allow_pickle=False)
        meta = json.loads(str(z["meta"].tolist()))
        X = np.asarray(z["X"], np.float64)
        theta = np.asarray(z["theta"], np.float64) if "theta" in z.files else None
        if X.ndim != 2:
            return None
        return {"meta": meta, "X": X, "theta": theta}
    except Exception:
        return None


def _save_checkpoint(
    ckpt_path: Path,
    meta: dict,
    X: np.ndarray,
    theta: np.ndarray,
) -> None:
    """Save a small checkpoint NPZ (meta + X + theta, no histograms).

    Writes atomically via a temp file so a mid-write crash never corrupts
    the previous good checkpoint.
    """
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(meta, sort_keys=True)
    tmp = ckpt_path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(tmp, meta=np.array(meta_json), X=X, theta=theta)
        tmp.replace(ckpt_path)
    except Exception:
        _unlink_if_exists(tmp)
        raise



# =============================================================================
# Main
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Save 3D population histograms (mdot, mass, age) from Sobol sweep."
    )
    ap.add_argument("--model", required=True, help="Model name or number (1-6).")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--Nsim", type=int, default=30000, help="Number of objects per simulation.")
    ap.add_argument("--lifetime", type=float, default=40.0, help="Age range in Myr.")

    ap.add_argument("--n-sobol", type=int, default=256, help="Number of Sobol samples.")
    ap.add_argument("--checkpoint-every", type=int, default=512, help="Checkpoint cache every N Sobol points.")

    ap.add_argument("--hist-mdot-min",  type=float, default=-12.0)
    ap.add_argument("--hist-mdot-max",  type=float, default=-4.0)
    ap.add_argument("--hist-mdot-nbins",type=int,   default=64)
    ap.add_argument("--hist-mass-min",  type=float, default=-6.0)
    ap.add_argument("--hist-mass-max",  type=float, default=-0.3)
    ap.add_argument("--hist-mass-nbins",type=int,   default=64)
    ap.add_argument("--lifetime-threshold", type=float, default=-9.5,
                    help="log10(Msun/yr) accretion-rate threshold for disc lifetime "
                         "criterion. Objects with mdot > 10^threshold count as alive. "
                         "Default -9.5.")

    ap.add_argument("--outdir", type=str, default=None, help="Output directory.")
    ap.add_argument("--run-name", type=str, default=None, help="Base name for output files.")
    ap.add_argument("--cache", type=str, default=None, help="Explicit cache NPZ path.")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--train-downsample", type=int, default=2,
                    help="Spatial pooling factor applied when saving companion .npy "
                         "training files (default 2: 64×64 → 32×32). Use 1 for no pooling.")

    args = ap.parse_args()

    model = canonical_model_name(args.model)
    args.model = model

    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else _default_outdir()
    run_name = args.run_name or _default_run_name(model)
    outdir.mkdir(parents=True, exist_ok=True)

    cache_path = None
    if not args.no_cache:
        cache_path = (
            Path(args.cache).expanduser().resolve()
            if args.cache
            else outdir / f"{run_name}_histograms.npz"
        )

    # Histogram spec
    hist_spec = HistogramSpec(
        mdot_min=float(args.hist_mdot_min),
        mdot_max=float(args.hist_mdot_max),
        mdot_nbins=int(args.hist_mdot_nbins),
        mass_min=float(args.hist_mass_min),
        mass_max=float(args.hist_mass_max),
        mass_nbins=int(args.hist_mass_nbins),
        age_max=float(args.lifetime),
        lifetime_threshold_log10=float(args.lifetime_threshold),
    )

    specs = param_specs_for_model(model, args.lifetime)
    bounds_int = [sp.bounds_internal() for sp in specs]
    d = len(bounds_int)
    lo_int = np.array([b[0] for b in bounds_int], float)
    hi_int = np.array([b[1] for b in bounds_int], float)

    desired_n_sobol = int(args.n_sobol)

    # Slice shapes written incrementally to disk
    f               = int(args.train_downsample)
    n_mdot_pool     = hist_spec.mdot_nbins // f
    n_mass_pool     = hist_spec.mass_nbins // f
    counts_2d_shape = (n_mdot_pool, n_mass_pool)
    counts_2d_bytes = int(np.prod(counts_2d_shape)) * 4
    lifetime_bytes  = 4  # one float32 scalar

    def _meta_dict(n_sobol: int) -> dict:
        return {
            "model": model,
            "seed": int(args.seed),
            "Nsim": int(args.Nsim),
            "lifetime_myr": float(args.lifetime),
            "n_sobol": n_sobol,
            "param_specs": [asdict(sp) for sp in specs],
            "bounds_int": [[float(a), float(b)] for (a, b) in bounds_int],
            "histogram_spec": {
                "mdot_min": float(hist_spec.mdot_min),
                "mdot_max": float(hist_spec.mdot_max),
                "mdot_nbins": int(hist_spec.mdot_nbins),
                "mass_min": float(hist_spec.mass_min),
                "mass_max": float(hist_spec.mass_max),
                "mass_nbins": int(hist_spec.mass_nbins),
                "age_max": float(hist_spec.age_max),
                "lifetime_threshold_log10": float(hist_spec.lifetime_threshold_log10),
                "train_downsample": int(f),
            },
        }

    # Paths:
    #   ckpt_path     : small NPZ (meta + X + theta), written at checkpoints
    #   counts_2d_bin : raw float32 binary, 2D histogram slice per row
    #   lifetime_bin  : raw float32 binary, 1 scalar (mean lifetime Myr) per row
    if cache_path is not None:
        ckpt_path     = cache_path.with_suffix(".ckpt.npz")
        counts_2d_bin = cache_path.with_name(cache_path.stem + "_counts_2d.f32bin")
        lifetime_bin  = cache_path.with_name(cache_path.stem + "_lifetime.f32bin")
    else:
        tmp_base      = Path(tempfile.NamedTemporaryFile(delete=False).name)
        ckpt_path     = tmp_base.with_suffix(".ckpt.npz")
        counts_2d_bin = tmp_base.with_name(tmp_base.stem + "_counts_2d.f32bin")
        lifetime_bin  = tmp_base.with_name(tmp_base.stem + "_lifetime.f32bin")

    # ── Generate Sobol grid ───────────────────────────────────────────────
    if _QMC_BACKEND == "scipy":
        sampler = _qmc.Sobol(d, scramble=True, seed=args.seed + 1)
        u = sampler.random(desired_n_sobol)
        X = _qmc.scale(u, lo_int, hi_int)
    elif _QMC_BACKEND == "sobol_seq":
        # sobol_seq does not support scrambling; shuffle rows for randomisation
        u = _sobol_seq.i4_sobol_generate(d, desired_n_sobol)
        rng_shuf = np.random.RandomState(args.seed + 1)
        rng_shuf.shuffle(u)
        lo = np.asarray(lo_int, dtype=float)
        hi = np.asarray(hi_int, dtype=float)
        X = lo + u * (hi - lo)
    else:
        # Last-resort fallback: plain uniform random (loses quasi-random properties)
        print("[WARN] Neither scipy.stats.qmc nor sobol_seq available; "
              "falling back to uniform random sampling.")
        rng_fb = np.random.RandomState(args.seed + 1)
        lo = np.asarray(lo_int, dtype=float)
        hi = np.asarray(hi_int, dtype=float)
        u = rng_fb.uniform(size=(desired_n_sobol, d))
        X = lo + u * (hi - lo)

    # ── Short-circuit: final outputs already exist and are complete ───────
    if cache_path is not None and not args.refresh_cache:
        counts_2d_npy_early = cache_path.with_name(cache_path.stem + "_counts_2d.npy")
        lifetime_npy_early  = cache_path.with_name(cache_path.stem + "_lifetime.npy")
        if counts_2d_npy_early.exists() and lifetime_npy_early.exists() and cache_path.exists():
            try:
                stored = np.load(cache_path, allow_pickle=True)
                stored_X = stored["X"]
                n_stored = stored_X.shape[0]
                c2d_shape_stored = np.load(counts_2d_npy_early, mmap_mode="r").shape
                if (n_stored >= desired_n_sobol and
                        c2d_shape_stored[0] >= desired_n_sobol and
                        np.allclose(stored_X[:desired_n_sobol], X[:desired_n_sobol],
                                    rtol=0.0, atol=1e-12)):
                    print(f"[cache] Already complete: {n_stored} points in {cache_path.name} — skipping.")
                    return
            except Exception:
                pass  # corrupted or unreadable; fall through to normal run

    # ── Recover from a previous interrupted run ───────────────────────────
    n_have = 0
    if (not args.refresh_cache and
            ckpt_path.exists() and
            counts_2d_bin.exists() and lifetime_bin.exists()):
        ckpt = _read_checkpoint(ckpt_path)
        if ckpt is not None:
            n_rows_2d = counts_2d_bin.stat().st_size // counts_2d_bytes
            n_rows_lt = lifetime_bin.stat().st_size  // lifetime_bytes
            n_rows_bin = min(n_rows_2d, n_rows_lt)
            n_have_ckpt = min(ckpt["X"].shape[0], desired_n_sobol, n_rows_bin)
            if (n_have_ckpt > 0 and
                    np.allclose(ckpt["X"][:n_have_ckpt], X[:n_have_ckpt],
                                rtol=0.0, atol=1e-12)):
                n_have = n_have_ckpt
                print(f"[cache] Resuming from {n_have} completed points "
                      f"(checkpoint: {ckpt_path.name})")
            else:
                print("[cache] Checkpoint Sobol prefix does not match; "
                      "recomputing from scratch")

    # ── Simulate remaining points, appending slice bytes ─────────────────
    if n_have < desired_n_sobol:
        open_mode = "ab" if n_have > 0 else "wb"
        with open(counts_2d_bin, open_mode) as c2d_f:
            with open(lifetime_bin,  open_mode) as lt_f:
                iterator = range(n_have, desired_n_sobol)
                if tqdm is not None:
                    iterator = tqdm(iterator, desc="Sobol sweep", unit="pt",
                                    initial=n_have, total=desired_n_sobol)

                for i in iterator:
                    params = _params_from_internal(X[i], specs)
                    try:
                        sim, kwargs = _simulator_from_params(
                            model, params, n_sim=int(args.Nsim),
                            seed=int(args.seed) + i, lifetime_myr=float(args.lifetime),
                        )
                        result = sim.simulate(**kwargs)
                        counts_2d, mean_lt = build_2d_histogram_and_lifetime(
                            result.gas_mass_msun,
                            result.mdot_star_msun_per_yr,
                            hist_spec,
                        )
                    except Exception as e:
                        print(f"[sobol] Warning: simulation failed at point {i}: {e}")
                        counts_2d = np.zeros(hist_spec.histogram_shape(), dtype=np.float32)
                        mean_lt   = 0.0

                    # Optional spatial pooling of the 2D histogram
                    if f > 1:
                        m, ms = counts_2d.shape
                        counts_2d = (
                            counts_2d.reshape(m // f, f, ms // f, f)
                            .sum(axis=(1, 3))
                        )

                    c2d_f.write(counts_2d.astype(np.float32).tobytes())
                    lt_f.write(np.float32(mean_lt).tobytes())

                    if (i + 1) % int(args.checkpoint_every) == 0:
                        c2d_f.flush()
                        lt_f.flush()
                        theta_ckpt = np.stack([
                            [sp.from_internal(float(xi)) for xi, sp in zip(row, specs)]
                            for row in X[:i + 1]
                        ], axis=0)
                        _save_checkpoint(ckpt_path, _meta_dict(i + 1),
                                         X[:i + 1], theta_ckpt)

    # ── Save final .npy files and metadata NPZ ────────────────────────────
    if cache_path is not None:
        n_rows_2d = counts_2d_bin.stat().st_size // counts_2d_bytes
        n_rows_lt = lifetime_bin.stat().st_size  // lifetime_bytes
        n_final   = min(n_rows_2d, n_rows_lt, desired_n_sobol)

        X_final = X[:n_final]
        theta_final = np.stack([
            [sp.from_internal(float(xi)) for xi, sp in zip(row, specs)]
            for row in X_final
        ], axis=0)

        # Memory-map binary files and save as .npy (uncompressed, mmappable)
        counts_2d_npy = cache_path.with_name(cache_path.stem + "_counts_2d.npy")
        lifetime_npy  = cache_path.with_name(cache_path.stem + "_lifetime.npy")

        c2d_mm = np.memmap(counts_2d_bin, dtype=np.float32, mode="r",
                           shape=(n_final,) + counts_2d_shape)
        lt_mm  = np.memmap(lifetime_bin,  dtype=np.float32, mode="r",
                           shape=(n_final,))
        np.save(counts_2d_npy, c2d_mm)
        np.save(lifetime_npy,  lt_mm)
        del c2d_mm, lt_mm

        # Metadata-only NPZ (no histograms array — keeps file small)
        meta_npz  = cache_path
        meta_json = json.dumps(_meta_dict(n_final), sort_keys=True)
        tmp = meta_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,
                            meta=np.array(meta_json),
                            X=X_final,
                            theta=theta_final)
        tmp.replace(meta_npz)

        _unlink_if_exists(counts_2d_bin)
        _unlink_if_exists(lifetime_bin)
        _unlink_if_exists(ckpt_path)

        print(f"[done] {n_final} points")
        print(f"[done] counts_2d  → {counts_2d_npy.name}  "
              f"{counts_2d_npy.stat().st_size // 1024**2} MB")
        print(f"[done] lifetime   → {lifetime_npy.name}   "
              f"{lifetime_npy.stat().st_size // 1024} KB")
        print(f"[done] metadata   → {meta_npz.name}")


if __name__ == "__main__":
    main()
