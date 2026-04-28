#!/bin/bash
# Generate MAP comparison plots for each disc model.
# Run run_nested_sampling.sh first to produce the posterior NPZ files.
#
# Usage:
#   ./run_map_comparison.sh --obs Herbig_data/herbig_observations_d500pc.npz
#   ./run_map_comparison.sh --obs data.npz --n-sim 50000 --parallel
#   ./run_map_comparison.sh --help

set -euo pipefail

# =============================================================================
# Defaults
# =============================================================================

OBS=${OBS:-""}                          # required: path to observed sample NPZ
SURR_DIR=${SURR_DIR:-"./surrogate_outputs"}
NESTED_DIR=${NESTED_DIR:-"./nested_outputs"}

N_SIM=${N_SIM:-20000}                   # objects for the direct simulation
LOG10_DTG=${LOG10_DTG:-"-2.0"}
SMOOTH_SIGMA=${SMOOTH_SIGMA:-0.5}
SEED=${SEED:-42}
DEVICE=${DEVICE:-"cpu"}
PYTHON=${PYTHON:-"python3"}
PARALLEL=${PARALLEL:-0}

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

Generate MAP parameter comparison plots (surrogate vs direct model) for all disc models.

REQUIRED:
  --obs FILE            Path to observed sample NPZ

OPTIONS:
  --surr-dir DIR        Root directory with trained surrogates (default: ./surrogate_outputs)
  --nested-dir DIR      Root directory with nested sampling results (default: ./nested_outputs)

  --n-sim N             Objects for the direct simulation (default: 20000; use 50000+ for
                        publication-quality smoothness)
  --log10-dtg V         log10(dust-to-gas ratio) (default: -2.0)
  --smooth-sigma S      Gaussian smoothing in bins for both histograms (default: 0.5)
  --seed N              RNG seed for the direct simulation (default: 42)
  --device DEV          torch device: cpu, cuda, mps (default: cpu)
  --python BIN          Python executable (default: python3)
  --parallel            Run all models simultaneously in the background

  --models M1 M2 ...    Subset of models to compare (default: all 6)
  --help                Show this message and exit

EXAMPLES:
  # Quick comparison
  ./run_map_comparison.sh --obs Herbig_data/herbig_observations_d500pc.npz

  # High-resolution direct simulation for publication
  ./run_map_comparison.sh --obs data.npz --n-sim 100000

  # Single model
  ./run_map_comparison.sh --obs data.npz --models viscous

  # All models in parallel
  ./run_map_comparison.sh --obs data.npz --parallel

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
        --obs)           OBS="$2";           shift 2 ;;
        --surr-dir)      SURR_DIR="$2";      shift 2 ;;
        --nested-dir)    NESTED_DIR="$2";    shift 2 ;;
        --n-sim)         N_SIM="$2";         shift 2 ;;
        --log10-dtg)     LOG10_DTG="$2";     shift 2 ;;
        --smooth-sigma)  SMOOTH_SIGMA="$2";  shift 2 ;;
        --seed)          SEED="$2";          shift 2 ;;
        --device)        DEVICE="$2";        shift 2 ;;
        --python)        PYTHON="$2";        shift 2 ;;
        --parallel)      PARALLEL=1;         shift   ;;
        --models)
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                CUSTOM_MODELS+=("$1"); shift
            done ;;
        --help) show_help; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1"; show_help; exit 1 ;;
    esac
done

[[ ${#CUSTOM_MODELS[@]} -gt 0 ]] && MODELS=("${CUSTOM_MODELS[@]}")

# =============================================================================
# Validation
# =============================================================================

if [[ -z "$OBS" ]]; then
    echo "[ERROR] --obs is required"; show_help; exit 1
fi
if [[ ! -f "$OBS" ]]; then
    echo "[ERROR] Observation file not found: $OBS"; exit 1
fi

# =============================================================================
# Setup
# =============================================================================

log_section "MAP Comparison Configuration"
cat << EOF
  Observations:    $OBS
  Surrogate dir:   $SURR_DIR
  Nested dir:      $NESTED_DIR
  Models:          ${MODELS[*]}
  n_sim (direct):  $N_SIM
  log10(dtg):      $LOG10_DTG
  Smooth sigma:    $SMOOTH_SIGMA (bins)
  Parallel:        $PARALLEL
EOF

# =============================================================================
# Comparison loop
# =============================================================================

TOTAL=${#MODELS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
PIDS=()
MODEL_PIDS=()
START_TIME=$(date +%s)

for MODEL in "${MODELS[@]}"; do
    POSTERIOR="${NESTED_DIR}/${MODEL}/posterior_samples.npz"
    SURR="${SURR_DIR}/${MODEL}/best_model.pt"

    if [[ ! -f "$POSTERIOR" ]]; then
        log_error "Posterior not found for $MODEL: $POSTERIOR  (run run_nested_sampling.sh first)"
        ((FAIL_COUNT++))
        continue
    fi
    if [[ ! -f "$SURR" ]]; then
        log_error "Surrogate not found for $MODEL: $SURR"
        ((FAIL_COUNT++))
        continue
    fi

    CMD=(
        "$PYTHON" "compare_best_fit_posterior.py"
        "--posterior"    "$POSTERIOR"
        "--surrogate-dir" "${SURR_DIR}/${MODEL}"
        "--model"        "$MODEL"
        "--obs"          "$OBS"
        "--n-sim"        "$N_SIM"
        "--log10-dtg"    "$LOG10_DTG"
        "--smooth-sigma" "$SMOOTH_SIGMA"
        "--seed"         "$SEED"
        "--device"       "$DEVICE"
    )

    log_info "Comparing $MODEL"
    log_info "Command: ${CMD[*]}"

    if [[ "$PARALLEL" -eq 1 ]]; then
        LOG_FILE="${NESTED_DIR}/${MODEL}_comparison.log"
        "${CMD[@]}" > "$LOG_FILE" 2>&1 &
        PIDS+=($!)
        MODEL_PIDS+=("$MODEL")
        log_info "  → PID $! | log: $LOG_FILE"
    else
        log_section "Comparing: $MODEL"
        if "${CMD[@]}"; then
            log_success "$MODEL done"
            ((SUCCESS_COUNT++))
        else
            log_error "$MODEL FAILED"
            ((FAIL_COUNT++))
        fi
    fi
done

if [[ "$PARALLEL" -eq 1 ]]; then
    log_section "Waiting for parallel comparison jobs…"
    for i in "${!PIDS[@]}"; do
        MODEL="${MODEL_PIDS[$i]}"
        PID="${PIDS[$i]}"
        if wait "$PID"; then
            log_success "$MODEL (PID $PID) done"
            ((SUCCESS_COUNT++))
        else
            log_error "$MODEL (PID $PID) FAILED — check ${NESTED_DIR}/${MODEL}_comparison.log"
            ((FAIL_COUNT++))
        fi
    done
fi

# =============================================================================
# Summary
# =============================================================================

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))

log_section "MAP Comparison Summary"
cat << EOF
  Completed:  $SUCCESS_COUNT / $TOTAL models
  Failed:     $FAIL_COUNT / $TOTAL models
  Elapsed:    ${ELAPSED} minutes

  Output plots:
EOF

for MODEL in "${MODELS[@]}"; do
    PNG="${NESTED_DIR}/${MODEL}/map_comparison.png"
    if [[ -f "$PNG" ]]; then
        echo "    ✓  $PNG"
    else
        echo "    ✗  ${NESTED_DIR}/${MODEL}/map_comparison.png  (missing)"
    fi
done

echo ""
[[ $FAIL_COUNT -eq 0 ]] && { log_success "All comparisons done!"; exit 0; } \
                         || { log_error "$FAIL_COUNT model(s) failed"; exit 1; }
