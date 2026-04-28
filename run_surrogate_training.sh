#!/bin/bash
# Train a FiLM surrogate for each disc model from pre-generated histogram NPZ files.
# Run run_histogram_grid.sh first to produce the NPZ inputs.
#
# Usage:
#   ./run_surrogate_training.sh --obs Herbig_data/herbig_observations_d500pc.npz
#   ./run_surrogate_training.sh --epochs 2000 --alpha0 200
#   ./run_surrogate_training.sh --models viscous mhd
#   ./run_surrogate_training.sh --parallel
#   ./run_surrogate_training.sh --help

set -euo pipefail

# =============================================================================
# Defaults (override via environment variables or flags below)
# =============================================================================

HIST_DIR=${HIST_DIR:-"./histogram_outputs"}   # where histogram NPZs live
NPZ_SUFFIX=${NPZ_SUFFIX:-"_grid_histograms.npz"}  # appended to model name → NPZ filename
SURR_DIR=${SURR_DIR:-"./surrogate_outputs"}   # output root (subdirs per model)

EPOCHS=${EPOCHS:-200}
BATCH_SIZE=${BATCH_SIZE:-128}
LR=${LR:-"3e-4"}
ALPHA0=${ALPHA0:-200}         # DM-loss concentration; ≥200 gives sharper predictions
HIDDEN_DIM=${HIDDEN_DIM:-512}
CTX_DIM=${CTX_DIM:-128}
BASE_CHANNELS=${BASE_CHANNELS:-64}
PATIENCE=${PATIENCE:-20}
LIFETIME_WEIGHT=${LIFETIME_WEIGHT:-1.0}
SEED=${SEED:-42}
DEVICE=${DEVICE:-"auto"}
PYTHON=${PYTHON:-"python3"}
PARALLEL=${PARALLEL:-0}       # set to 1 to run all models simultaneously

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

Train FiLM CNN surrogates for each disc model.

OPTIONS:
  --hist-dir DIR        Directory containing histogram NPZ files (default: ./histogram_outputs)
  --npz-suffix SUFFIX   Suffix appended to model name to form NPZ filename
                        (default: _grid_histograms.npz → viscous_grid_histograms.npz)
  --surr-dir DIR        Root output directory for surrogates (default: ./surrogate_outputs)

  --epochs N            Training epochs (default: 1000)
  --batch-size N        Batch size (default: 128)
  --lr RATE             Learning rate (default: 3e-4)
  --alpha0 A            Dirichlet concentration for DM loss (default: 200)
                        Higher → sharper predictions; lower → broader/smoother
  --hidden-dim N        MLP hidden dimension (default: 512)
  --ctx-dim N           FiLM context dimension (default: 128)
  --base-channels N     CNN base channels (default: 64)
  --patience N          Early-stopping patience in epochs (default: 80)
  --lifetime-weight W   Weight of lifetime MSE term (default: 1.0)
  --seed N              Random seed (default: 42)
  --device DEV          torch device: auto, cpu, cuda, mps (default: auto)
  --python BIN          Python executable (default: python3)
  --parallel            Run all models simultaneously in the background

  --models M1 M2 ...    Subset of models to train (default: all 6)
  --help                Show this message and exit

EXAMPLES:
  # Train all models with recommended settings
  ./run_surrogate_training.sh

  # Sharper predictions with more epochs
  ./run_surrogate_training.sh --alpha0 500 --epochs 2000

  # Quick test
  ./run_surrogate_training.sh --models viscous --epochs 100

  # Run all 6 in parallel (requires enough RAM/VRAM)
  ./run_surrogate_training.sh --parallel

EOF
}

log_section() { echo ""; echo "================================================================================"; echo "  $1"; echo "================================================================================"; echo ""; }
log_info()    { echo "[INFO]    $1"; }
log_warn()    { echo "[WARN]    $1" >&2; }
log_error()   { echo "[ERROR]   $1" >&2; }
log_success() { echo "[SUCCESS] $1"; }

# =============================================================================
# Argument parsing
# =============================================================================

CUSTOM_MODELS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --hist-dir)       HIST_DIR="$2";        shift 2 ;;
        --npz-suffix)     NPZ_SUFFIX="$2";      shift 2 ;;
        --surr-dir)       SURR_DIR="$2";        shift 2 ;;
        --epochs)         EPOCHS="$2";          shift 2 ;;
        --batch-size)     BATCH_SIZE="$2";      shift 2 ;;
        --lr)             LR="$2";              shift 2 ;;
        --alpha0)         ALPHA0="$2";          shift 2 ;;
        --hidden-dim)     HIDDEN_DIM="$2";      shift 2 ;;
        --ctx-dim)        CTX_DIM="$2";         shift 2 ;;
        --base-channels)  BASE_CHANNELS="$2";   shift 2 ;;
        --patience)       PATIENCE="$2";        shift 2 ;;
        --lifetime-weight) LIFETIME_WEIGHT="$2"; shift 2 ;;
        --seed)           SEED="$2";            shift 2 ;;
        --device)         DEVICE="$2";          shift 2 ;;
        --python)         PYTHON="$2";          shift 2 ;;
        --parallel)       PARALLEL=1;           shift   ;;
        --models)
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                CUSTOM_MODELS+=("$1"); shift
            done ;;
        --help) show_help; exit 0 ;;
        *) log_error "Unknown option: $1"; show_help; exit 1 ;;
    esac
done

[[ ${#CUSTOM_MODELS[@]} -gt 0 ]] && MODELS=("${CUSTOM_MODELS[@]}")

# =============================================================================
# Setup
# =============================================================================

mkdir -p "$SURR_DIR"

log_section "Surrogate Training Configuration"
cat << EOF
  Histogram NPZ dir:  $HIST_DIR
  NPZ suffix:         $NPZ_SUFFIX
  Output dir:         $SURR_DIR
  Models:             ${MODELS[*]}
  Epochs:             $EPOCHS
  Batch size:         $BATCH_SIZE
  Learning rate:      $LR
  Alpha0 (DM loss):   $ALPHA0
  Patience:           $PATIENCE
  Device:             $DEVICE
  Parallel:           $PARALLEL
EOF

# =============================================================================
# Training loop
# =============================================================================

TOTAL=${#MODELS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
PIDS=()
START_TIME=$(date +%s)

for MODEL in "${MODELS[@]}"; do
    NPZ="${HIST_DIR}/${MODEL}${NPZ_SUFFIX}"
    OUT="${SURR_DIR}/${MODEL}"

    if [[ ! -f "$NPZ" ]]; then
        log_error "NPZ not found for $MODEL: $NPZ  (run run_histogram_grid.sh first)"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        continue
    fi

    CMD=(
        "$PYTHON" "train_histogram_surrogate_film.py"
        "--npz"              "$NPZ"
        "--out"              "$OUT"
        "--epochs"           "$EPOCHS"
        "--batch-size"       "$BATCH_SIZE"
        "--lr"               "$LR"
        "--alpha0"           "$ALPHA0"
        "--hidden-dim"       "$HIDDEN_DIM"
        "--ctx-dim"          "$CTX_DIM"
        "--base-channels"    "$BASE_CHANNELS"
        "--patience"         "$PATIENCE"
        "--lifetime-weight"  "$LIFETIME_WEIGHT"
        "--seed"             "$SEED"
        "--device"           "$DEVICE"
    )

    log_info "Training $MODEL"
    log_info "Command: ${CMD[*]}"

    if [[ "$PARALLEL" -eq 1 ]]; then
        LOG_FILE="${SURR_DIR}/${MODEL}_train.log"
        "${CMD[@]}" > "$LOG_FILE" 2>&1 &
        PIDS+=($!)
        log_info "  → PID $! | log: $LOG_FILE"
    else
        log_section "Training: $MODEL"
        if "${CMD[@]}"; then
            log_success "$MODEL done"
            SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        else
            log_error "$MODEL FAILED"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    fi
done

# Wait for background jobs
if [[ "$PARALLEL" -eq 1 ]]; then
    log_section "Waiting for parallel training jobs…"
    for i in "${!PIDS[@]}"; do
        MODEL="${MODELS[$i]}"
        PID="${PIDS[$i]}"
        if wait "$PID"; then
            log_success "$MODEL (PID $PID) done"
            SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        else
            log_error "$MODEL (PID $PID) FAILED — check ${SURR_DIR}/${MODEL}_train.log"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    done
fi

# =============================================================================
# Summary
# =============================================================================

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))

log_section "Surrogate Training Summary"
cat << EOF
  Completed:  $SUCCESS_COUNT / $TOTAL models
  Failed:     $FAIL_COUNT / $TOTAL models
  Elapsed:    ${ELAPSED} minutes

  Trained surrogates:
EOF

for MODEL in "${MODELS[@]}"; do
    PT="${SURR_DIR}/${MODEL}/best_model.pt"
    if [[ -f "$PT" ]]; then
        echo "    ✓  $PT"
    else
        echo "    ✗  ${SURR_DIR}/${MODEL}/best_model.pt  (missing)"
    fi
done

echo ""
[[ $FAIL_COUNT -eq 0 ]] && { log_success "All models trained successfully!"; exit 0; } \
                         || { log_error "$FAIL_COUNT model(s) failed"; exit 1; }
