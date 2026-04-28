#!/bin/bash
# =============================================================================
# DisCNN full-pipeline Slurm submission script
#
# Submits four pipeline stages with automatic job dependencies:
#   Stage 1 – histogram generation  (job array, one job per model)
#   Stage 2 – surrogate training    (job array, depends on Stage 1)
#   Stage 3 – nested sampling       (job array, dep+nodep, depends on Stage 2)
#   Stage 4 – analysis & plots      (single job, depends on Stage 3)
#
# Usage:
#   ./submit_pipeline.sh                        # run all stages
#   ./submit_pipeline.sh --start surrogate      # skip histogram generation
#   ./submit_pipeline.sh --start nested         # skip through to nested sampling
#   ./submit_pipeline.sh --start analysis       # analysis only (requires existing results)
#   ./submit_pipeline.sh --dry-run              # print sbatch commands without submitting
#   ./submit_pipeline.sh --help
#
# Required: set OBS, TAU50, TAU16, TAU84 below (or pass --obs / --tau* flags).
# =============================================================================

set -euo pipefail

# =============================================================================
# Cluster-specific settings — edit these for your HPC system
# =============================================================================

PARTITION=${PARTITION:-"compute"}          # Slurm partition / queue name
ACCOUNT=${ACCOUNT:-""}                    # project/account code (leave blank if not needed)
PYTHON=${PYTHON:-"python3"}
CONDA_ENV=${CONDA_ENV:-""}                # conda env to activate (leave blank if not needed)
MODULE_LOAD=${MODULE_LOAD:-""}            # space-separated list of modules to load

# Resource budgets per stage
HIST_CPUS=${HIST_CPUS:-8}
HIST_MEM=${HIST_MEM:-"32G"}
HIST_TIME=${HIST_TIME:-"04:00:00"}

SURR_CPUS=${SURR_CPUS:-4}
SURR_MEM=${SURR_MEM:-"16G"}
SURR_TIME=${SURR_TIME:-"02:00:00"}
SURR_GPUS=${SURR_GPUS:-0}                # set to 1 to request one GPU per surrogate job

NEST_CPUS=${NEST_CPUS:-4}
NEST_MEM=${NEST_MEM:-"16G"}
NEST_TIME=${NEST_TIME:-"12:00:00"}

ANAL_CPUS=${ANAL_CPUS:-4}
ANAL_MEM=${ANAL_MEM:-"16G"}
ANAL_TIME=${ANAL_TIME:-"02:00:00"}

# =============================================================================
# Pipeline parameters — edit defaults or override with flags
# =============================================================================

OBS=${OBS:-"Herbig_data/herbig_observations_d500pc.npz"}
TAU16=${TAU16:-"3.83"}
TAU50=${TAU50:-"4.58"}
TAU84=${TAU84:-"5.56"}

# Histogram generation
N_SOBOL=${N_SOBOL:-512}
NSIM=${NSIM:-20000}
HIST_DIR=${HIST_DIR:-"./histogram_outputs"}

# Surrogate training
SURR_DIR=${SURR_DIR:-"./surrogate_outputs"}
EPOCHS=${EPOCHS:-200}
ALPHA0=${ALPHA0:-200}

# Nested sampling
N_LIVE=${N_LIVE:-400}
SAMPLER=${SAMPLER:-"multinest"}
SIGMA_DEP_HI=${SIGMA_DEP_HI:-1.0}
SMOOTH_SIGMA=${SMOOTH_SIGMA:-0.5}
EXCLUDE_SOURCES=${EXCLUDE_SOURCES:-""}   # space-separated source names to exclude

# Analysis
MAP_NSIM=${MAP_NSIM:-30000}              # direct-model Nsim for MAP comparison plots

WORKDIR=$(pwd)
LOG_DIR="${WORKDIR}/slurm_logs"
START_STAGE="histogram"
DRY_RUN=0

# =============================================================================
# Models
# =============================================================================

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
N_MODELS=${#MODELS[@]}

# =============================================================================
# Argument parsing
# =============================================================================

usage() {
    grep '^#' "$0" | head -20 | sed 's/^# \?//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --start)         START_STAGE="$2";    shift 2 ;;
        --obs)           OBS="$2";            shift 2 ;;
        --tau16)         TAU16="$2";          shift 2 ;;
        --tau50)         TAU50="$2";          shift 2 ;;
        --tau84)         TAU84="$2";          shift 2 ;;
        --n-sobol)       N_SOBOL="$2";        shift 2 ;;
        --nsim)          NSIM="$2";           shift 2 ;;
        --epochs)        EPOCHS="$2";         shift 2 ;;
        --n-live)        N_LIVE="$2";         shift 2 ;;
        --sampler)       SAMPLER="$2";        shift 2 ;;
        --exclude)       EXCLUDE_SOURCES="$2"; shift 2 ;;
        --partition)     PARTITION="$2";      shift 2 ;;
        --account)       ACCOUNT="$2";        shift 2 ;;
        --dry-run)       DRY_RUN=1;           shift ;;
        --help|-h)       usage ;;
        *)               echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Validate start stage
case "$START_STAGE" in
    histogram|surrogate|nested|analysis) ;;
    *) echo "ERROR: --start must be one of: histogram surrogate nested analysis"; exit 1 ;;
esac

# =============================================================================
# Helpers
# =============================================================================

mkdir -p "$LOG_DIR"

# Build common Slurm header block (printed into heredoc)
_slurm_header() {
    local job_name="$1" cpus="$2" mem="$3" time="$4" gpus="${5:-0}" extra="${6:-}"
    echo "#SBATCH --job-name=${job_name}"
    echo "#SBATCH --output=${LOG_DIR}/${job_name}_%A_%a.out"
    echo "#SBATCH --error=${LOG_DIR}/${job_name}_%A_%a.err"
    echo "#SBATCH --ntasks=1"
    echo "#SBATCH --cpus-per-task=${cpus}"
    echo "#SBATCH --mem=${mem}"
    echo "#SBATCH --time=${time}"
    echo "#SBATCH --partition=${PARTITION}"
    [[ -n "$ACCOUNT" ]]  && echo "#SBATCH --account=${ACCOUNT}"
    [[ "$gpus" -gt 0 ]]  && echo "#SBATCH --gres=gpu:${gpus}"
    [[ -n "$extra" ]]    && echo "$extra"
}

_env_setup() {
    echo "cd '${WORKDIR}'"
    if [[ -n "$MODULE_LOAD" ]]; then
        for mod in $MODULE_LOAD; do
            echo "module load $mod"
        done
    fi
    if [[ -n "$CONDA_ENV" ]]; then
        echo "source \"\$(conda info --base)/etc/profile.d/conda.sh\""
        echo "conda activate '${CONDA_ENV}'"
    fi
    echo "export OMP_NUM_THREADS=1"
}

# Submit or print a job script (from stdin), return job ID
_submit() {
    local script_file="$1"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "--- [DRY RUN] would submit: ---"
        cat "$script_file"
        echo "--------------------------------"
        echo "12345"   # fake job ID
    else
        sbatch --parsable "$script_file"
    fi
}

# Build --exclude flag string for nested_sampling_surrogate.py
_exclude_args() {
    local args=""
    for src in $EXCLUDE_SOURCES; do
        args+=" --exclude $src"
    done
    echo "$args"
}

# =============================================================================
# Stage 1 — Histogram generation (job array, one element per model)
# =============================================================================

HIST_JID=""

if [[ "$START_STAGE" == "histogram" ]]; then
    # Write model list to a file that the array job can index into
    MODEL_LIST_FILE="${LOG_DIR}/models.txt"
    printf '%s\n' "${MODELS[@]}" > "$MODEL_LIST_FILE"

    SCRIPT=$(mktemp /tmp/discnn_hist_XXXXXX.sh)
    cat > "$SCRIPT" <<SBATCH_EOF
#!/bin/bash
$(_slurm_header "discnn_hist" "$HIST_CPUS" "$HIST_MEM" "$HIST_TIME" 0 "#SBATCH --array=0-$((N_MODELS-1))")

$(_env_setup)

# Resolve model name from array index
MODELS=($(printf '"%s" ' "${MODELS[@]}"))
MODEL=\${MODELS[\$SLURM_ARRAY_TASK_ID]}

echo "[Stage 1] Generating histograms for model: \$MODEL (task \$SLURM_ARRAY_TASK_ID)"

${PYTHON} save_population_histograms_sobol_sweep.py \\
    --model "\$MODEL" \\
    --n-sobol ${N_SOBOL} \\
    --nsim ${NSIM} \\
    --outdir "${HIST_DIR}" \\
    --seed \$((123 + SLURM_ARRAY_TASK_ID))

echo "[Stage 1] Done: \$MODEL"
SBATCH_EOF

    echo "Submitting Stage 1: histogram generation (${N_MODELS}-element job array)..."
    HIST_JID=$(_submit "$SCRIPT")
    rm -f "$SCRIPT"
    echo "  Job ID: ${HIST_JID}"
fi

# =============================================================================
# Stage 2 — Surrogate training (job array, depends on Stage 1)
# =============================================================================

SURR_JID=""
SURR_DEPS=""
[[ -n "$HIST_JID" ]] && SURR_DEPS="--dependency=afterok:${HIST_JID}"

if [[ "$START_STAGE" == "histogram" || "$START_STAGE" == "surrogate" ]]; then
    SURR_GPU_EXTRA=""
    [[ "$SURR_GPUS" -gt 0 ]] && SURR_GPU_EXTRA="#SBATCH --gres=gpu:${SURR_GPUS}"

    SCRIPT=$(mktemp /tmp/discnn_surr_XXXXXX.sh)
    cat > "$SCRIPT" <<SBATCH_EOF
#!/bin/bash
$(_slurm_header "discnn_surr" "$SURR_CPUS" "$SURR_MEM" "$SURR_TIME" "$SURR_GPUS" "#SBATCH --array=0-$((N_MODELS-1))")

$(_env_setup)

MODELS=($(printf '"%s" ' "${MODELS[@]}"))
MODEL=\${MODELS[\$SLURM_ARRAY_TASK_ID]}

echo "[Stage 2] Training surrogate for model: \$MODEL"

${PYTHON} train_histogram_surrogate_film.py \\
    --model "\$MODEL" \\
    --hist-dir "${HIST_DIR}" \\
    --out-dir "${SURR_DIR}" \\
    --epochs ${EPOCHS} \\
    --alpha0 ${ALPHA0} \\
    --device auto \\
    --seed \$((42 + SLURM_ARRAY_TASK_ID))

echo "[Stage 2] Done: \$MODEL"
SBATCH_EOF

    SUBMIT_CMD="sbatch --parsable"
    [[ -n "$SURR_DEPS" ]] && SUBMIT_CMD="$SUBMIT_CMD $SURR_DEPS"

    echo "Submitting Stage 2: surrogate training (${N_MODELS}-element job array)..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "--- [DRY RUN] dependency: ${SURR_DEPS:-none} ---"
        SURR_JID=$(_submit "$SCRIPT")
    else
        SURR_JID=$(sbatch --parsable ${SURR_DEPS} "$SCRIPT")
    fi
    rm -f "$SCRIPT"
    echo "  Job ID: ${SURR_JID}"
fi

# =============================================================================
# Stage 3 — Nested sampling (job array: N_MODELS × 2 variants dep/nodep)
# =============================================================================
# Array index encoding:
#   task_id = model_idx * 2 + variant_idx
#   variant 0 → with dust depletion (nested_outputs/)
#   variant 1 → no depletion        (nested_outputs_nodep/)

NEST_JID=""
NEST_DEPS=""
[[ -n "$SURR_JID" ]] && NEST_DEPS="--dependency=afterok:${SURR_JID}"

N_NEST_TASKS=$((N_MODELS * 2))
EXCLUDE_ARGS=$(_exclude_args)

if [[ "$START_STAGE" == "histogram" || "$START_STAGE" == "surrogate" || "$START_STAGE" == "nested" ]]; then
    SCRIPT=$(mktemp /tmp/discnn_nest_XXXXXX.sh)
    cat > "$SCRIPT" <<SBATCH_EOF
#!/bin/bash
$(_slurm_header "discnn_nest" "$NEST_CPUS" "$NEST_MEM" "$NEST_TIME" 0 "#SBATCH --array=0-$((N_NEST_TASKS-1))")

$(_env_setup)

MODELS=($(printf '"%s" ' "${MODELS[@]}"))

MODEL_IDX=\$(( SLURM_ARRAY_TASK_ID / 2 ))
VARIANT=\$(( SLURM_ARRAY_TASK_ID % 2 ))
MODEL=\${MODELS[\$MODEL_IDX]}

if [[ "\$VARIANT" -eq 0 ]]; then
    DEPLETION_FLAG=""
    OUT_DIR="nested_outputs"
    echo "[Stage 3] Nested sampling (with depletion) for model: \$MODEL"
else
    DEPLETION_FLAG="--no-depletion"
    OUT_DIR="nested_outputs_nodep"
    echo "[Stage 3] Nested sampling (no depletion) for model: \$MODEL"
fi

${PYTHON} nested_sampling_surrogate.py \\
    --model "\$MODEL" \\
    --obs "${OBS}" \\
    --surr-dir "${SURR_DIR}" \\
    --hist-dir "${HIST_DIR}" \\
    --out-dir "\$OUT_DIR" \\
    --sampler ${SAMPLER} \\
    --n-live ${N_LIVE} \\
    --tau16 ${TAU16} \\
    --tau50 ${TAU50} \\
    --tau84 ${TAU84} \\
    --sigma-depletion-hi ${SIGMA_DEP_HI} \\
    --smooth-sigma ${SMOOTH_SIGMA} \\
    \$DEPLETION_FLAG \\
    ${EXCLUDE_ARGS}

echo "[Stage 3] Done: \$MODEL variant=\$VARIANT"
SBATCH_EOF

    echo "Submitting Stage 3: nested sampling (${N_NEST_TASKS}-element job array: ${N_MODELS} models × dep/nodep)..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "--- [DRY RUN] dependency: ${NEST_DEPS:-none} ---"
        NEST_JID=$(_submit "$SCRIPT")
    else
        NEST_JID=$(sbatch --parsable ${NEST_DEPS} "$SCRIPT")
    fi
    rm -f "$SCRIPT"
    echo "  Job ID: ${NEST_JID}"
fi

# =============================================================================
# Stage 4 — Analysis and plots (single job, depends on Stage 3)
# =============================================================================

ANAL_DEPS=""
[[ -n "$NEST_JID" ]] && ANAL_DEPS="--dependency=afterok:${NEST_JID}"

if [[ "$START_STAGE" != "noop" ]]; then
    SCRIPT=$(mktemp /tmp/discnn_anal_XXXXXX.sh)
    cat > "$SCRIPT" <<SBATCH_EOF
#!/bin/bash
$(_slurm_header "discnn_anal" "$ANAL_CPUS" "$ANAL_MEM" "$ANAL_TIME")

$(_env_setup)

echo "[Stage 4] Running analysis pipeline..."

# Summary table
echo "  summarise_nested_sampling_results.py"
${PYTHON} summarise_nested_sampling_results.py \
    --nested-dir "nested_outputs" \
    --nested-dir-nodep "nested_outputs_nodep" \
    --out-dir "nested_summary"

# Corner plots
echo "  run_corner_plots.sh"
bash run_corner_plots.sh

# MAP comparison plots
echo "  run_map_comparison.sh"
bash run_map_comparison.sh \
    --obs "${OBS}" \
    --nsim ${MAP_NSIM}

echo "[Stage 4] Analysis complete."
SBATCH_EOF

    echo "Submitting Stage 4: analysis and plots (single job)..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "--- [DRY RUN] dependency: ${ANAL_DEPS:-none} ---"
        ANAL_JID=$(_submit "$SCRIPT")
    else
        ANAL_JID=$(sbatch --parsable ${ANAL_DEPS} "$SCRIPT")
    fi
    rm -f "$SCRIPT"
    echo "  Job ID: ${ANAL_JID}"
fi

# =============================================================================
# Summary
# =============================================================================

echo ""
echo "============================================"
echo "  DisCNN pipeline submitted"
echo "============================================"
[[ -n "$HIST_JID" ]] && echo "  Stage 1 (histograms):    job ${HIST_JID}"
[[ -n "$SURR_JID" ]] && echo "  Stage 2 (surrogates):    job ${SURR_JID}"
[[ -n "$NEST_JID" ]] && echo "  Stage 3 (nested samp.):  job ${NEST_JID}"
[[ -n "$ANAL_JID" ]] && echo "  Stage 4 (analysis):      job ${ANAL_JID}"
echo ""
echo "  Logs → ${LOG_DIR}/"
echo "  Monitor: squeue -u \$USER"
echo "============================================"
