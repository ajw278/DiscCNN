#!/bin/bash
# Run nested sampling for each disc model using trained surrogates.
# Run run_surrogate_training.sh first to produce the surrogate checkpoints.
#
# Usage:
#   ./run_nested_sampling.sh \
#       --obs Herbig_data/herbig_observations_d500pc.npz \
#       --tau16 3.83 --tau50 4.58 --tau84 5.56
#
#   # Or with a PyMC/ArviZ lifetime trace:
#   ./run_nested_sampling.sh --obs data.npz --lifetime-nc lifetime_trace.nc
#
#   # Run all 6 models in parallel:
#   ./run_nested_sampling.sh --obs data.npz --tau50 4.58 --tau16 3.83 --tau84 5.56 --parallel
#
#   ./run_nested_sampling.sh --help

set -euo pipefail

# =============================================================================
# Defaults
# =============================================================================

OBS=${OBS:-""}                          # required: path to observed sample NPZ
SURR_DIR=${SURR_DIR:-"./surrogate_outputs"}
HIST_DIR=${HIST_DIR:-"./histogram_outputs"}   # for reading parameter bounds
OUT_DIR=${OUT_DIR:-""}                        # set after arg parsing; default depends on NO_DEPLETION

# Lifetime constraint — supply either --lifetime-nc or all three tau values
LIFETIME_NC=${LIFETIME_NC:-""}
TAU16=${TAU16:-""}
TAU50=${TAU50:-""}
TAU84=${TAU84:-""}

# Sampling settings
SAMPLER=${SAMPLER:-"multinest"}         # multinest or dynesty
N_LIVE=${N_LIVE:-400}
EVIDENCE_TOL=${EVIDENCE_TOL:-0.3}      # multinest only
DLOGZ=${DLOGZ:-0.5}                    # dynesty only

# Physical settings
LOG10_DTG=${LOG10_DTG:-"-2.0"}
SIGMA_DEP_HI=${SIGMA_DEP_HI:-0.5}
LIFETIME_WEIGHT=${LIFETIME_WEIGHT:-1.0}
SMOOTH_SIGMA=${SMOOTH_SIGMA:-0.5}
MDOT_FLOOR=${MDOT_FLOOR:-"-12.0"}

# Kroupa IMF stellar mass range for lifetime evaluation (used with --lifetime-nc)
MSTAR_LO=${MSTAR_LO:-1.5}
MSTAR_HI=${MSTAR_HI:-4.0}
M0_MSUN=${M0_MSUN:-1.0}    # reference mass in the tau = tau0*(M/M0)^alpha fit

SEED=${SEED:-42}
DEVICE=${DEVICE:-"cpu"}
PYTHON=${PYTHON:-"python3"}
PARALLEL=${PARALLEL:-0}
NO_DEPLETION=${NO_DEPLETION:-0}      # set to 1 or pass --no-depletion to fix sigma_dep=0
EXCLUDE=()                           # source names to exclude, e.g. "HD 158643" "BD-06 1253"

MODELS=(
    "viscous"
    "mhd"
    "viscous_replenished"
    "mhd_replenished"
    "viscous_replenished_accreting"
    "mhd_replenished_accreting"
    "viscous_bursting"
    "mhd_bursting"
)

# =============================================================================
# Helpers
# =============================================================================

show_help() {
    cat << EOF
Usage: $0 [OPTIONS]

Run nested sampling for all disc models using trained surrogates.

REQUIRED:
  --obs FILE            Path to observed sample NPZ
  Lifetime constraint — one of:
    --lifetime-nc FILE  ArviZ/PyMC NetCDF trace for lifetime posterior
    --tau16 T --tau50 T --tau84 T
                        Explicit lifetime percentiles in Myr

OPTIONS:
  --surr-dir DIR        Root directory with trained surrogates (default: ./surrogate_outputs)
  --hist-dir DIR        Histogram NPZ dir for reading parameter bounds (default: ./histogram_outputs)
  --out-dir DIR         Root output directory for nested sampling results (default: ./nested_outputs)

  --sampler NAME        multinest or dynesty (default: multinest)
  --n-live N            Number of live points (default: 400)
  --evidence-tol T      MultiNest evidence tolerance (default: 0.3)
  --dlogz T             dynesty stopping criterion (default: 0.5)

  --log10-dtg V         log10(dust-to-gas ratio) (default: -2.0)
  --sigma-dep-hi V      Upper bound on sigma_dust_depletion_dex (default: 2.0)
  --lifetime-weight W   Weight for lifetime constraint term (default: 1.0)
  --smooth-sigma S      Gaussian smoothing on surrogate map in bins (default: 0.5)
  --mdot-floor V        log10(Msun/yr) floor for accretion rates (default: -12.0)

  --mstar-lo M          Lower stellar mass [M_sun] for Kroupa IMF median,
                        used when evaluating the power-law lifetime from --lifetime-nc
                        (default: 1.5)
  --mstar-hi M          Upper stellar mass [M_sun] for Kroupa IMF median (default: 4.0)
  --m0-msun M           Reference mass M_0 in tau=tau_0*(M/M_0)^alpha; must match
                        the value used when fitting the lifetime trace (default: 1.0)

  --seed N              RNG seed (default: 42)
  --device DEV          torch device: cpu, cuda, mps (default: cpu)
  --python BIN          Python executable (default: python3)
  --parallel            Run all models simultaneously in the background
  --no-depletion        Fix sigma_dust_depletion_dex=0; removes it as a free parameter
  --exclude S1 S2 ...   Source names to exclude from the likelihood evaluation.
                        Names must match the 'names' field in the obs NPZ
                        (case-insensitive).  E.g.:
                          --exclude "HD 158643" "BD-06 1253"

  --models M1 M2 ...    Subset of models to run (default: all 6)
  --help                Show this message and exit

EXAMPLES:
  # Standard run with explicit lifetime percentiles
  ./run_nested_sampling.sh \\
      --obs Herbig_data/herbig_observations_d500pc.npz \\
      --tau16 3.83 --tau50 4.58 --tau84 5.56

  # All 6 models in parallel with dynesty
  ./run_nested_sampling.sh \\
      --obs data.npz --tau16 3.83 --tau50 4.58 --tau84 5.56 \\
      --sampler dynesty --parallel

EOF
}

log_section() { echo ""; echo "================================================================================"; echo "  $1"; echo "================================================================================"; echo ""; }
log_info()    { echo "[INFO]    $1"; }
log_error()   { echo "[ERROR]   $1" >&2; }
log_success() { echo "[SUCCESS] $1"; }

# =============================================================================
# Argument parsing
# =============================================================================

CUSTOM_MODELS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --obs)             OBS="$2";             shift 2 ;;
        --surr-dir)        SURR_DIR="$2";        shift 2 ;;
        --hist-dir)        HIST_DIR="$2";        shift 2 ;;
        --out-dir)         OUT_DIR="$2";         shift 2 ;;
        --lifetime-nc)     LIFETIME_NC="$2";     shift 2 ;;
        --tau16)           TAU16="$2";           shift 2 ;;
        --tau50)           TAU50="$2";           shift 2 ;;
        --tau84)           TAU84="$2";           shift 2 ;;
        --sampler)         SAMPLER="$2";         shift 2 ;;
        --n-live)          N_LIVE="$2";          shift 2 ;;
        --evidence-tol)    EVIDENCE_TOL="$2";    shift 2 ;;
        --dlogz)           DLOGZ="$2";           shift 2 ;;
        --log10-dtg)       LOG10_DTG="$2";       shift 2 ;;
        --sigma-dep-hi)    SIGMA_DEP_HI="$2";   shift 2 ;;
        --lifetime-weight) LIFETIME_WEIGHT="$2"; shift 2 ;;
        --smooth-sigma)    SMOOTH_SIGMA="$2";    shift 2 ;;
        --mdot-floor)      MDOT_FLOOR="$2";      shift 2 ;;
        --mstar-lo)        MSTAR_LO="$2";        shift 2 ;;
        --mstar-hi)        MSTAR_HI="$2";        shift 2 ;;
        --m0-msun)         M0_MSUN="$2";         shift 2 ;;
        --seed)            SEED="$2";            shift 2 ;;
        --device)          DEVICE="$2";          shift 2 ;;
        --python)          PYTHON="$2";          shift 2 ;;
        --parallel)        PARALLEL=1;           shift   ;;
        --no-depletion)    NO_DEPLETION=1;       shift   ;;
        --models)
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                CUSTOM_MODELS+=("$1"); shift
            done ;;
        --exclude)
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                EXCLUDE+=("$1"); shift
            done ;;
        --help) show_help; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1"; show_help; exit 1 ;;
    esac
done

[[ ${#CUSTOM_MODELS[@]} -gt 0 ]] && MODELS=("${CUSTOM_MODELS[@]}")

# Default output directory depends on whether depletion is a free parameter
if [[ -z "$OUT_DIR" ]]; then
    [[ "$NO_DEPLETION" -eq 1 ]] && OUT_DIR="./nested_outputs_nodep" \
                                 || OUT_DIR="./nested_outputs"
fi

# =============================================================================
# Validation
# =============================================================================

if [[ -z "$OBS" ]]; then
    echo "[ERROR] --obs is required"; show_help; exit 1
fi
if [[ ! -f "$OBS" ]]; then
    echo "[ERROR] Observation file not found: $OBS"; exit 1
fi

# Build lifetime args
LIFETIME_ARGS=()
if [[ -n "$LIFETIME_NC" ]]; then
    if [[ ! -f "$LIFETIME_NC" ]]; then
        echo "[ERROR] Lifetime NC file not found: $LIFETIME_NC"; exit 1
    fi
    LIFETIME_ARGS=("--lifetime-nc" "$LIFETIME_NC")
elif [[ -n "$TAU50" && -n "$TAU16" && -n "$TAU84" ]]; then
    LIFETIME_ARGS=("--tau16" "$TAU16" "--tau50" "$TAU50" "--tau84" "$TAU84")
else
    echo "[ERROR] Provide either --lifetime-nc or all three of --tau16 --tau50 --tau84"
    show_help; exit 1
fi

# =============================================================================
# Setup
# =============================================================================

mkdir -p "$OUT_DIR"

log_section "Nested Sampling Configuration"
cat << EOF
  Observations:        $OBS
  Surrogate dir:       $SURR_DIR
  Output dir:          $OUT_DIR
  Models:              ${MODELS[*]}
  Sampler:             $SAMPLER
  Live points:         $N_LIVE
  Lifetime args:       ${LIFETIME_ARGS[*]}
  log10(dtg):          $LOG10_DTG
  sigma_dep upper:     $SIGMA_DEP_HI
  No depletion:        $([[ "$NO_DEPLETION" -eq 1 ]] && echo "yes (fixed at 0)" || echo "no (free parameter)")
  Parallel:            $PARALLEL
EOF

# =============================================================================
# Sampling loop
# =============================================================================

TOTAL=${#MODELS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
PIDS=()
MODEL_PIDS=()
START_TIME=$(date +%s)

for MODEL in "${MODELS[@]}"; do
    SURR="${SURR_DIR}/${MODEL}/best_model.pt"
    if [[ ! -f "$SURR" ]]; then
        log_error "Surrogate not found for $MODEL: $SURR  (run run_surrogate_training.sh first)"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        continue
    fi

    CMD=(
        "$PYTHON" "nested_sampling_surrogate.py"
        "--model"              "$MODEL"
        "--surrogate-dir"      "${SURR_DIR}/${MODEL}"
        "--obs"                "$OBS"
        "${LIFETIME_ARGS[@]}"
        "--out"                "${OUT_DIR}/${MODEL}"
        "--npz-dir"            "$HIST_DIR"
        "--sampler"            "$SAMPLER"
        "--n-live"             "$N_LIVE"
        "--log10-dtg"          "$LOG10_DTG"
        "--sigma-depletion-hi" "$SIGMA_DEP_HI"
        "--lifetime-weight"    "$LIFETIME_WEIGHT"
        "--smooth-sigma"       "$SMOOTH_SIGMA"
        "--mdot-floor"         "$MDOT_FLOOR"
        "--mstar-lo"           "$MSTAR_LO"
        "--mstar-hi"           "$MSTAR_HI"
        "--m0-msun"            "$M0_MSUN"
        "--seed"               "$SEED"
        "--device"             "$DEVICE"
    )

    # Add sampler-specific tolerances
    if [[ "$SAMPLER" == "multinest" ]]; then
        CMD+=("--evidence-tol" "$EVIDENCE_TOL")
    else
        CMD+=("--dlogz" "$DLOGZ")
    fi

    # Optional: remove depletion as a free parameter
    [[ "$NO_DEPLETION" -eq 1 ]] && CMD+=("--no-depletion")

    # Optional: exclude named sources
    if [[ ${#EXCLUDE[@]} -gt 0 ]]; then
        CMD+=("--exclude" "${EXCLUDE[@]}")
    fi

    log_info "Queuing $MODEL"
    log_info "Command: ${CMD[*]}"

    if [[ "$PARALLEL" -eq 1 ]]; then
        LOG_FILE="${OUT_DIR}/${MODEL}_sampling.log"
        mkdir -p "${OUT_DIR}/${MODEL}"
        "${CMD[@]}" > "$LOG_FILE" 2>&1 &
        PIDS+=($!)
        MODEL_PIDS+=("$MODEL")
        log_info "  → PID $! | log: $LOG_FILE"
    else
        log_section "Running nested sampling: $MODEL"
        if "${CMD[@]}"; then
            log_success "$MODEL done"
            SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        else
            log_error "$MODEL FAILED"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    fi
done

if [[ "$PARALLEL" -eq 1 ]]; then
    log_section "Waiting for parallel sampling jobs…"
    for i in "${!PIDS[@]}"; do
        MODEL="${MODEL_PIDS[$i]}"
        PID="${PIDS[$i]}"
        if wait "$PID"; then
            log_success "$MODEL (PID $PID) done"
            SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        else
            log_error "$MODEL (PID $PID) FAILED — check ${OUT_DIR}/${MODEL}_sampling.log"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    done
fi

# =============================================================================
# Summary
# =============================================================================

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))

log_section "Nested Sampling Summary"
cat << EOF
  Completed:  $SUCCESS_COUNT / $TOTAL models
  Failed:     $FAIL_COUNT / $TOTAL models
  Elapsed:    ${ELAPSED} minutes

  Posterior files:
EOF

for MODEL in "${MODELS[@]}"; do
    NPZ="${OUT_DIR}/${MODEL}/posterior_samples.npz"
    if [[ -f "$NPZ" ]]; then
        echo "    ✓  $NPZ"
    else
        echo "    ✗  ${OUT_DIR}/${MODEL}/posterior_samples.npz  (missing)"
    fi
done

echo ""
[[ $FAIL_COUNT -eq 0 ]] && { log_success "All models completed!"; exit 0; } \
                         || { log_error "$FAIL_COUNT model(s) failed"; exit 1; }
