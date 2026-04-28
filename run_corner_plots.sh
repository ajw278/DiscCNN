#!/bin/bash
# Generate corner plots for all completed nested-sampling runs.
# Produces one plot per run (dep and nodep separately) and, where both
# exist for the same model, an overlay plot comparing them.
#
# Usage:
#   ./run_corner_plots.sh
#   ./run_corner_plots.sh --dep-dir nested_outputs --nodep-dir nested_outputs_nodep
#   ./run_corner_plots.sh --models viscous mhd --overlay-only
#   ./run_corner_plots.sh --help

set -euo pipefail

# =============================================================================
# Defaults
# =============================================================================

DEP_DIR=${DEP_DIR:-"./nested_outputs"}
NODEP_DIR=${NODEP_DIR:-"./nested_outputs_nodep"}
OUTDIR=${OUTDIR:-"./corner_plots"}
DPI=${DPI:-150}
FMT=${FMT:-"png"}
SMOOTH=${SMOOTH:-0.35}
N_CONTOUR=${N_CONTOUR:-2}
PYTHON=${PYTHON:-"python3"}
OVERLAY_ONLY=${OVERLAY_ONLY:-0}   # 1 = skip individual plots, only overlays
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

Generate corner plots for all completed nested-sampling runs.

OPTIONS:
  --dep-dir DIR       Root directory of depletion runs (default: ./nested_outputs)
  --nodep-dir DIR     Root directory of no-depletion runs (default: ./nested_outputs_nodep)
  --outdir DIR        Output directory for corner plots (default: ./corner_plots)
  --dpi N             Output DPI (default: 150)
  --fmt png|pdf       Output format (default: png)
  --smooth F          KDE bandwidth fraction of IQR (default: 0.35)
  --n-contour N       Number of 2D contour levels (default: 2)
  --python BIN        Python executable (default: python3)
  --parallel          Run all jobs simultaneously in the background
  --overlay-only      Skip individual plots; only produce dep+nodep overlay plots
  --models M1 M2 ...  Restrict to these models (default: all)
  --help              Show this message and exit

EXAMPLES:
  # All models, individual + overlay plots
  ./run_corner_plots.sh

  # Only overlay (dep vs nodep) for viscous and mhd
  ./run_corner_plots.sh --overlay-only --models viscous mhd

  # High-res PDF
  ./run_corner_plots.sh --dpi 300 --fmt pdf
EOF
}

log_info()    { echo "[INFO]    $1"; }
log_success() { echo "[SUCCESS] $1"; }
log_warn()    { echo "[WARN]    $1" >&2; }
log_error()   { echo "[ERROR]   $1" >&2; }
log_section() { echo ""; echo "================================================================================"; echo "  $1"; echo "================================================================================"; echo ""; }

# =============================================================================
# Argument parsing
# =============================================================================

CUSTOM_MODELS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --dep-dir)      DEP_DIR="$2";      shift 2 ;;
        --nodep-dir)    NODEP_DIR="$2";    shift 2 ;;
        --outdir)       OUTDIR="$2";       shift 2 ;;
        --dpi)          DPI="$2";          shift 2 ;;
        --fmt)          FMT="$2";          shift 2 ;;
        --smooth)       SMOOTH="$2";       shift 2 ;;
        --n-contour)    N_CONTOUR="$2";    shift 2 ;;
        --python)       PYTHON="$2";       shift 2 ;;
        --parallel)     PARALLEL=1;        shift   ;;
        --overlay-only) OVERLAY_ONLY=1;    shift   ;;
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

COMMON_ARGS=(
    "--outdir"    "$OUTDIR"
    "--dpi"       "$DPI"
    "--fmt"       "$FMT"
    "--smooth"    "$SMOOTH"
    "--n-contour" "$N_CONTOUR"
)

# =============================================================================
# Setup
# =============================================================================

mkdir -p "$OUTDIR"

log_section "Corner Plot Configuration"
cat << EOF
  Dep dir:     $DEP_DIR
  No-dep dir:  $NODEP_DIR
  Output dir:  $OUTDIR
  Models:      ${MODELS[*]}
  Format:      $FMT  (${DPI} dpi)
  Overlay only: $OVERLAY_ONLY
  Parallel:    $PARALLEL
EOF

# =============================================================================
# Main loop
# =============================================================================

PIDS=()
SUCCESS=0
FAIL=0
SKIP=0

run_cmd() {
    local label="$1"; shift
    local cmd=("$@")
    if [[ "$PARALLEL" -eq 1 ]]; then
        "${cmd[@]}" &
        PIDS+=($!)
        log_info "  → PID $! (${label})"
    else
        if "${cmd[@]}"; then
            log_success "${label}"
            SUCCESS=$((SUCCESS + 1))
        else
            log_error "${label} FAILED"
            FAIL=$((FAIL + 1))
        fi
    fi
}

for MODEL in "${MODELS[@]}"; do
    DEP_NPZ="${DEP_DIR}/${MODEL}/posterior_samples.npz"
    NODEP_NPZ="${NODEP_DIR}/${MODEL}/posterior_samples.npz"

    HAS_DEP=0;   [[ -f "$DEP_NPZ"   ]] && HAS_DEP=1
    HAS_NODEP=0; [[ -f "$NODEP_NPZ" ]] && HAS_NODEP=1

    if [[ $HAS_DEP -eq 0 && $HAS_NODEP -eq 0 ]]; then
        log_warn "No completed runs found for $MODEL — skipping"
        SKIP=$((SKIP + 1))
        continue
    fi

    log_info "Processing $MODEL  (dep=$HAS_DEP  nodep=$HAS_NODEP)"

    # ── Individual dep plot ───────────────────────────────────────────────
    if [[ $HAS_DEP -eq 1 && $OVERLAY_ONLY -eq 0 ]]; then
        run_cmd "${MODEL} dep" \
            "$PYTHON" "plot_posterior_corner.py" \
            --posterior "$DEP_NPZ" \
            "${COMMON_ARGS[@]}"
    fi

    # ── Individual nodep plot ─────────────────────────────────────────────
    if [[ $HAS_NODEP -eq 1 && $OVERLAY_ONLY -eq 0 ]]; then
        run_cmd "${MODEL} nodep" \
            "$PYTHON" "plot_posterior_corner.py" \
            --posterior "$NODEP_NPZ" \
            "${COMMON_ARGS[@]}"
    fi

    # ── Overlay plot (dep + nodep) ────────────────────────────────────────
    if [[ $HAS_DEP -eq 1 && $HAS_NODEP -eq 1 ]]; then
        run_cmd "${MODEL} overlay" \
            "$PYTHON" "plot_posterior_corner.py" \
            --posterior  "$DEP_NPZ" \
            --posterior2 "$NODEP_NPZ" \
            --label  "dep" \
            --label2 "nodep" \
            "${COMMON_ARGS[@]}"
    fi
done

# =============================================================================
# Wait for parallel jobs
# =============================================================================

if [[ "$PARALLEL" -eq 1 ]]; then
    log_section "Waiting for parallel jobs…"
    for PID in "${PIDS[@]}"; do
        if wait "$PID"; then
            ((SUCCESS++))
        else
            log_error "PID $PID FAILED"
            ((FAIL++))
        fi
    done
fi

# =============================================================================
# Summary
# =============================================================================

log_section "Corner Plot Summary"
TOTAL=$((SUCCESS + FAIL + SKIP))
echo "  Models processed : $TOTAL"
echo "  Plots generated  : $SUCCESS"
echo "  Failed           : $FAIL"
echo "  Skipped          : $SKIP"
echo ""
echo "  Output directory : $OUTDIR"
echo ""

[[ $FAIL -eq 0 ]] && { log_success "Done!"; exit 0; } \
                  || { log_error "$FAIL job(s) failed"; exit 1; }
