#!/bin/bash

# Grid generation script for all 6 disc population models
# Generates 3D population histograms (mdot, mass, age) for parameter sweeps
#
# Usage:
#   ./run_histogram_grid.sh                    # Run with defaults
#   ./run_histogram_grid.sh --n-sobol 512      # Custom Sobol points
#   ./run_histogram_grid.sh --models viscous mhd  # Subset of models
#   ./run_histogram_grid.sh --help             # Show all options

set -e

# =============================================================================
# Configuration
# =============================================================================

# Default parameters
N_SOBOL=${N_SOBOL:-512}
NSIM=${NSIM:-20000}
LIFETIME=${LIFETIME:-40.0}

# Histogram binning defaults
HIST_MDOT_MIN=${HIST_MDOT_MIN:-"-11.0"}
HIST_MDOT_MAX=${HIST_MDOT_MAX:-"-3.0"}
HIST_MDOT_NBINS=${HIST_MDOT_NBINS:-64}

HIST_MASS_MIN=${HIST_MASS_MIN:-"-6.0"}
HIST_MASS_MAX=${HIST_MASS_MAX:-"1.0"}
HIST_MASS_NBINS=${HIST_MASS_NBINS:-64}

#HIST_AGE_NBINS=${HIST_AGE_NBINS:-40}

# Output directory
OUTDIR=${OUTDIR:-"./histogram_outputs"}

# Random seed base
SEED_BASE=${SEED_BASE:-123}

# Which models to run (subset or all)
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

# Checkpoint interval
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-512}

# Python executable
PYTHON=${PYTHON:-"python3"}

# =============================================================================
# Functions
# =============================================================================

show_help() {
    cat << EOF
Usage: $0 [OPTIONS]

Generate 3D population histograms for all 6 disc models using Sobol parameter sweeps.

OPTIONS:
  --n-sobol N              Number of Sobol points (default: 256)
  --nsim N                 Number of objects per simulation (default: 10000)
  --lifetime T             Lifetime/age range in Myr (default: 30.0)

  --hist-mdot-min V        Log10(mdot) minimum (default: -12.0)
  --hist-mdot-max V        Log10(mdot) maximum (default: -4.0)
  --hist-mdot-nbins N      Number of mdot bins (default: 64)

  --hist-mass-min V        Log10(mass) minimum (default: -6.0)
  --hist-mass-max V        Log10(mass) maximum (default: -0.3)
  --hist-mass-nbins N      Number of mass bins (default: 64)

  --hist-age-nbins N       Number of age bins (default: 40)

  --outdir DIR             Output directory (default: ./histogram_outputs)
  --seed N                 Random seed base (default: 123)
  --checkpoint N           Checkpoint every N points (default: 64)
  --python BIN             Python executable (default: python3)

  --models M1 M2 ...       Subset of models to run (default: all 6)
                           Options: viscous, mhd, viscous_replenished,
                           mhd_replenished, viscous_replenished_accreting,
                           mhd_replenished_accreting

  --help                   Show this message and exit

EXAMPLES:
  # Quick test with small Sobol size
  $0 --n-sobol 16 --nsim 1000

  # Full grid with high resolution
  $0 --n-sobol 512 --nsim 20000

  # Run only viscous models
  $0 --models viscous

  # Custom histogram bins for specific science
  $0 --hist-mdot-min -11 --hist-mdot-max -3 --hist-mdot-nbins 32

EOF
}

log_section() {
    echo ""
    echo "================================================================================"
    echo "  $1"
    echo "================================================================================"
    echo ""
}

log_info() {
    echo "[INFO] $1"
}

log_error() {
    echo "[ERROR] $1" >&2
}

log_success() {
    echo "[SUCCESS] $1"
}

# =============================================================================
# Parse command-line arguments
# =============================================================================

CUSTOM_MODELS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --n-sobol)
            N_SOBOL="$2"
            shift 2
            ;;
        --nsim)
            NSIM="$2"
            shift 2
            ;;
        --lifetime)
            LIFETIME="$2"
            shift 2
            ;;
        --hist-mdot-min)
            HIST_MDOT_MIN="$2"
            shift 2
            ;;
        --hist-mdot-max)
            HIST_MDOT_MAX="$2"
            shift 2
            ;;
        --hist-mdot-nbins)
            HIST_MDOT_NBINS="$2"
            shift 2
            ;;
        --hist-mass-min)
            HIST_MASS_MIN="$2"
            shift 2
            ;;
        --hist-mass-max)
            HIST_MASS_MAX="$2"
            shift 2
            ;;
        --hist-mass-nbins)
            HIST_MASS_NBINS="$2"
            shift 2
            ;;
        #--hist-age-nbins)
        #    HIST_AGE_NBINS="$2"
        #    shift 2
        #    ;;
        --outdir)
            OUTDIR="$2"
            shift 2
            ;;
        --seed)
            SEED_BASE="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT_EVERY="$2"
            shift 2
            ;;
        --python)
            PYTHON="$2"
            shift 2
            ;;
        --models)
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                CUSTOM_MODELS+=("$1")
                shift
            done
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Use custom models if provided, otherwise use all
if [[ ${#CUSTOM_MODELS[@]} -gt 0 ]]; then
    MODELS=("${CUSTOM_MODELS[@]}")
fi

# =============================================================================
# Setup
# =============================================================================

mkdir -p "$OUTDIR"

log_section "Herbig Disc Model Grid Configuration"

cat << EOF
Parameters:
  - Sobol points:       $N_SOBOL
  - Objects per sim:    $NSIM
  - Lifetime:           $LIFETIME Myr
  - Seed base:          $SEED_BASE
  - Checkpoint every:   $CHECKPOINT_EVERY points

Histogram bins:
  - Mdot (log10):   [$HIST_MDOT_MIN, $HIST_MDOT_MAX] in $HIST_MDOT_NBINS bins
  - Mass (log10):   [$HIST_MASS_MIN, $HIST_MASS_MAX] in $HIST_MASS_NBINS bins

Age range: 
   0 to $LIFETIME Myr 

Models to run: ${MODELS[@]}
Output directory: $OUTDIR
EOF

# =============================================================================
# Run grid
# =============================================================================

TOTAL_MODELS=${#MODELS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
START_TIME=$(date +%s)

for ((i=0; i<${#MODELS[@]}; i++)); do
    MODEL="${MODELS[$i]}"
    MODEL_NUM=$((i + 1))
    SEED=$((SEED_BASE + i * 7919))

    log_section "[$MODEL_NUM/$TOTAL_MODELS] Running model: $MODEL"

    RUN_NAME="${MODEL}_grid"

    CMD=(
        "$PYTHON"
        "save_population_histograms_sobol_sweep.py"
        "--model" "$MODEL"
        "--n-sobol" "$N_SOBOL"
        "--Nsim" "$NSIM"
        "--lifetime" "$LIFETIME"
        "--seed" "$SEED"
        "--hist-mdot-min" "$HIST_MDOT_MIN"
        "--hist-mdot-max" "$HIST_MDOT_MAX"
        "--hist-mdot-nbins" "$HIST_MDOT_NBINS"
        "--hist-mass-min" "$HIST_MASS_MIN"
        "--hist-mass-max" "$HIST_MASS_MAX"
        "--hist-mass-nbins" "$HIST_MASS_NBINS"
        #"--hist-age-nbins" "$HIST_AGE_NBINS"
        "--outdir" "$OUTDIR"
        "--run-name" "$RUN_NAME"
        "--checkpoint-every" "$CHECKPOINT_EVERY"
    )

    log_info "Command: ${CMD[*]}"
    log_info "Starting at $(date)"

    if "${CMD[@]}"; then
        log_success "$MODEL completed successfully"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        log_error "$MODEL FAILED"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi

done

# =============================================================================
# Summary
# =============================================================================

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
ELAPSED_MIN=$((ELAPSED / 60))

log_section "Grid Completion Summary"

cat << EOF
Completed:  $SUCCESS_COUNT / $TOTAL_MODELS models
Failed:     $FAIL_COUNT / $TOTAL_MODELS models
Elapsed:    ${ELAPSED_MIN} minutes

Output directory: $OUTDIR

Generated files:
EOF

ls -1h "$OUTDIR"/*.npz 2>/dev/null | while read f; do
    SIZE=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f" 2>/dev/null)
    SIZE_MB=$(bc <<< "scale=1; $SIZE / 1048576")
    echo "  - $(basename "$f") (${SIZE_MB} MB)"
done

echo ""

if [[ $FAIL_COUNT -eq 0 ]]; then
    log_success "All models completed successfully!"
    exit 0
else
    log_error "$FAIL_COUNT model(s) failed"
    exit 1
fi
