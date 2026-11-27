#!/usr/bin/env bash
# ==============================================================================
# run_eval_and_assets.slurm
# SLURM Batch Job: Apples-to-Apples pd_test Evaluation + TTA + Paper Assets
# Target Architecture: KU Leuven Tier-2 wICE GPU Cluster
#
# Runs:
#   1. Creates/verifies data/plantdoc_splits.json
#   2. Re-evaluates existing checkpoints (resnet50_baseline, resnet50_cutmix_mixup,
#      swin_t_baseline, swin_t_cutmix_mixup) on pv_test & pd_test (standard + TTA),
#      backing up any prior full-PlantDoc N=1407 report first
#   3. Evaluates any completed follow-up checkpoints (swin_t_field_only,
#      resnet50_field_only, swin_t_lab_to_field_ft, swin_t_bg_aug_cutmix)
#   4. Executes src/generate_paper_assets.py to produce master tables & figures
#
# Submit:
#   sbatch slurm/run_eval_and_assets.slurm
# ==============================================================================

#SBATCH --job-name=eval_and_assets
#SBATCH --cluster=wICE
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -eo pipefail

echo "======================================================================"
echo " JOB STARTED: ${SLURM_JOB_NAME} (Job ID: ${SLURM_JOB_ID})"
echo " Start Time:  $(date)"
echo "======================================================================"

module purge
if module avail cluster/wICE 2>&1 | grep -q "cluster/wICE"; then
    module load cluster/wICE
fi
module load Python/3.10.8-GCCcore-12.2.0 CUDA/12.1.1 2>/dev/null || module load Python CUDA 2>/dev/null || true

VENV_DIR="${VSC_DATA}/venvs/dl_plants_env"
if [ ! -d "${VENV_DIR}" ]; then
    echo "[ERROR] Virtualenv not found at ${VENV_DIR}. Run slurm/01_setup_env.sh first!"
    exit 1
fi
source "${VENV_DIR}/bin/activate"

REPO_ROOT="${SLURM_SUBMIT_DIR}"
cd "${REPO_ROOT}"
mkdir -p slurm/logs experiments/evaluation_results experiments/paper_assets

PV_DIR="${VSC_DATA}/datasets/PlantVillage"
PD_DIR="${VSC_DATA}/datasets/PlantDoc"

if [ ! -d "${PV_DIR}" ] && [ -d "${REPO_ROOT}/data/PlantVillage" ]; then
    PV_DIR="${REPO_ROOT}/data/PlantVillage"
fi
if [ ! -d "${PD_DIR}" ] && [ -d "${REPO_ROOT}/data/PlantDoc" ]; then
    PD_DIR="${REPO_ROOT}/data/PlantDoc"
elif [ ! -d "${PD_DIR}" ] && [ -d "${REPO_ROOT}/data/plantdoc" ]; then
    PD_DIR="${REPO_ROOT}/data/plantdoc"
fi

if [ ! -d "${PV_DIR}" ] || [ ! -d "${PD_DIR}" ]; then
    echo "[ERROR] Datasets missing (PV_DIR=${PV_DIR}, PD_DIR=${PD_DIR})."
    exit 1
fi

nvidia-smi

# ------------------------------------------------------------------------------
# STEP 1: Ensure Deterministic 13-Class PlantDoc Split Exists
# ------------------------------------------------------------------------------
python3 src/dataset.py \
    --make_pd_splits \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --pv_split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --seed 42

eval_model () {
    local MODEL_NAME=$1
    local EXP_NAME=$2
    local CKPT="${REPO_ROOT}/experiments/outputs/${EXP_NAME}/checkpoints/best_checkpoint.pt"
    local OUT_DIR="${REPO_ROOT}/experiments/evaluation_results/${EXP_NAME}"

    if [ ! -f "${CKPT}" ]; then
        echo "[WARN] Checkpoint not found: ${CKPT}. Skipping ${EXP_NAME}."
        return
    fi

    mkdir -p "${OUT_DIR}"
    # Preserve historical full-PlantDoc (N=1407) report if present before overwriting with pd_test
    local STD_REP="${OUT_DIR}/domain_shift_report.json"
    local BKP_REP="${OUT_DIR}/domain_shift_report_full_pd_backup.json"
    if [ -f "${STD_REP}" ] && [ ! -f "${BKP_REP}" ]; then
        python3 -c "
import json, shutil
with open('${STD_REP}') as f:
    d = json.load(f)
if d.get('target_domain', {}).get('total_samples', 0) > 500:
    shutil.copy2('${STD_REP}', '${BKP_REP}')
    print('[INFO] Backed up historical full-PD report to ${BKP_REP}')
"
    fi

    echo "----------------------------------------------------------------------"
    echo "[EVALUATING (pd_test + TTA)] ${EXP_NAME} (${MODEL_NAME})"
    echo "----------------------------------------------------------------------"
    python3 src/evaluate.py \
        --checkpoint "${CKPT}" \
        --model_name "${MODEL_NAME}" \
        --pv_dir "${PV_DIR}" \
        --pd_dir "${PD_DIR}" \
        --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
        --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
        --pd_split pd_test \
        --output_dir "${OUT_DIR}" \
        --batch_size 32 \
        --num_workers 4 \
        --seed 42

    python3 src/evaluate.py \
        --checkpoint "${CKPT}" \
        --model_name "${MODEL_NAME}" \
        --pv_dir "${PV_DIR}" \
        --pd_dir "${PD_DIR}" \
        --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
        --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
        --pd_split pd_test \
        --output_dir "${OUT_DIR}" \
        --batch_size 32 \
        --num_workers 4 \
        --seed 42 \
        --tta
}

# ------------------------------------------------------------------------------
# STEP 2: Re-evaluate Existing Baseline/Zero-Shot Models on pd_test (+ TTA)
# ------------------------------------------------------------------------------
eval_model "resnet50" "resnet50_baseline"
eval_model "resnet50" "resnet50_cutmix_mixup"
eval_model "swin_t"   "swin_t_baseline"
eval_model "swin_t"   "swin_t_cutmix_mixup"

# ------------------------------------------------------------------------------
# STEP 3: Evaluate Follow-Up Models (if trained)
# ------------------------------------------------------------------------------
eval_model "swin_t"   "swin_t_bg_aug_cutmix"
eval_model "resnet50" "resnet50_field_only"
eval_model "swin_t"   "swin_t_field_only"
eval_model "swin_t"   "swin_t_lab_to_field_ft"

# ------------------------------------------------------------------------------
# STEP 4: Generate Publication Tables & Figures
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " GENERATING MASTER PAPER ASSETS"
echo "======================================================================"
python3 src/generate_paper_assets.py \
    --eval_dir "${REPO_ROOT}/experiments/evaluation_results" \
    --gradcam_dir "${REPO_ROOT}/experiments/gradcam_analysis" \
    --outputs_dir "${REPO_ROOT}/experiments/outputs" \
    --output_dir "${REPO_ROOT}/experiments/paper_assets"

echo "======================================================================"
echo " ALL EVALUATIONS AND PAPER ASSETS COMPLETED!"
echo " Outputs saved under: ${REPO_ROOT}/experiments/paper_assets/"
echo " End Time: $(date)"
echo "======================================================================"
