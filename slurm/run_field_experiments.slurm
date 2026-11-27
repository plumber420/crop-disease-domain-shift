#!/usr/bin/env bash
# ==============================================================================
# run_field_experiments.slurm
# SLURM Batch Job: Field-Only Training (Exp 1) & Lab-to-Field Fine-Tuning (Exp 2)
# Target Architecture: KU Leuven Tier-2 wICE GPU Cluster
#
# Runs:
#   0. Deterministic 13-class PlantDoc split manifest (data/plantdoc_splits.json)
#   1. swin_t_field_only   (Swin-T + CutMix/MixUp on pd_train, val on pd_val)
#   2. resnet50_field_only (ResNet-50 baseline on pd_train, val on pd_val)
#   3. swin_t_lab_to_field_ft (Init from swin_t_cutmix_mixup, differential LR FT)
#   4. Standard + 4-view TTA evaluations on pv_test & pd_test
#   5. Grad-CAM explainability & shortcut metrics on held-out pv_test & pd_test
#
# Submit:
#   sbatch slurm/run_field_experiments.slurm
# ==============================================================================

#SBATCH --job-name=field_experiments
#SBATCH --cluster=wICE
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -eo pipefail

echo "======================================================================"
echo " JOB STARTED: ${SLURM_JOB_NAME} (Job ID: ${SLURM_JOB_ID})"
echo " Node:        ${SLURM_NODELIST}"
echo " Submit Dir:  ${SLURM_SUBMIT_DIR}"
echo " Start Time:  $(date)"
echo "======================================================================"

# 1. Load Modules & Activate Environment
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

# 2. Path Configurations
REPO_ROOT="${SLURM_SUBMIT_DIR}"
cd "${REPO_ROOT}"
mkdir -p slurm/logs experiments/outputs experiments/evaluation_results experiments/gradcam_analysis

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

if [ ! -d "${PD_DIR}" ]; then
    echo "[ERROR] PlantDoc dataset directory not found at: ${PD_DIR}"
    exit 1
fi

echo "[INFO] PlantVillage Dir: ${PV_DIR}"
echo "[INFO] PlantDoc Dir:     ${PD_DIR}"
nvidia-smi

# ------------------------------------------------------------------------------
# STEP 0: Generate / Verify Leak-Free 13-Class PlantDoc Split Manifest
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " [0/5] GENERATING LEAK-FREE 13-CLASS PLANTDOC SPLITS"
echo "======================================================================"
python3 src/dataset.py \
    --make_pd_splits \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --pv_split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --seed 42

# ------------------------------------------------------------------------------
# EXPERIMENT 1A: Swin-T Field-Only (CutMix/MixUp + Class Weights)
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " [1/5] TRAINING: swin_t_field_only"
echo "======================================================================"
python3 src/train.py \
    --dataset_mode field \
    --model_name swin_t \
    --pretrained \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --output_dir "${REPO_ROOT}/experiments/outputs" \
    --experiment_name "swin_t_field_only" \
    --epochs 40 \
    --batch_size 32 \
    --lr 5e-5 \
    --head_lr_mult 10.0 \
    --warmup_epochs 4 \
    --weight_decay 5e-2 \
    --use_cutmix_mixup \
    --mixup_alpha 0.8 \
    --cutmix_alpha 1.0 \
    --class_weighted_loss \
    --num_workers 8 \
    --seed 42

# ------------------------------------------------------------------------------
# EXPERIMENT 1B: ResNet-50 Field-Only Baseline (+ Class Weights)
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " [2/5] TRAINING: resnet50_field_only"
echo "======================================================================"
python3 src/train.py \
    --dataset_mode field \
    --model_name resnet50 \
    --pretrained \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --output_dir "${REPO_ROOT}/experiments/outputs" \
    --experiment_name "resnet50_field_only" \
    --epochs 40 \
    --batch_size 32 \
    --lr 1e-4 \
    --head_lr_mult 5.0 \
    --warmup_epochs 3 \
    --weight_decay 1e-2 \
    --class_weighted_loss \
    --num_workers 8 \
    --seed 42

# ------------------------------------------------------------------------------
# EXPERIMENT 2: Swin-T Lab-to-Field Fine-Tuning
# ------------------------------------------------------------------------------
INIT_CKPT="${REPO_ROOT}/experiments/outputs/swin_t_cutmix_mixup/checkpoints/best_checkpoint.pt"
if [ ! -f "${INIT_CKPT}" ]; then
    echo "[ERROR] Source checkpoint not found for Lab->Field FT: ${INIT_CKPT}"
    exit 1
fi

echo "======================================================================"
echo " [3/5] TRAINING: swin_t_lab_to_field_ft"
echo "======================================================================"
python3 src/train.py \
    --dataset_mode field \
    --model_name swin_t \
    --no-pretrained \
    --init_checkpoint "${INIT_CKPT}" \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --output_dir "${REPO_ROOT}/experiments/outputs" \
    --experiment_name "swin_t_lab_to_field_ft" \
    --epochs 30 \
    --batch_size 32 \
    --lr 5e-6 \
    --head_lr_mult 10.0 \
    --warmup_epochs 2 \
    --weight_decay 5e-2 \
    --use_cutmix_mixup \
    --mixup_alpha 0.4 \
    --cutmix_alpha 0.8 \
    --class_weighted_loss \
    --num_workers 8 \
    --seed 42

# ------------------------------------------------------------------------------
# STEP 4 & 5: Evaluate (Standard + 4-View TTA) & Run Grad-CAM
# ------------------------------------------------------------------------------
eval_and_cam () {
    local MODEL_NAME=$1
    local EXP_NAME=$2
    local CKPT="${REPO_ROOT}/experiments/outputs/${EXP_NAME}/checkpoints/best_checkpoint.pt"
    local EVAL_OUT="${REPO_ROOT}/experiments/evaluation_results/${EXP_NAME}"
    local CAM_OUT="${REPO_ROOT}/experiments/gradcam_analysis/${EXP_NAME}"

    if [ -f "${CKPT}" ]; then
        echo "----------------------------------------------------------------------"
        echo " [EVAL & GRADCAM] ${EXP_NAME} (${MODEL_NAME})"
        echo "----------------------------------------------------------------------"
        python3 src/evaluate.py \
            --checkpoint "${CKPT}" \
            --model_name "${MODEL_NAME}" \
            --pv_dir "${PV_DIR}" \
            --pd_dir "${PD_DIR}" \
            --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
            --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
            --pd_split pd_test \
            --output_dir "${EVAL_OUT}" \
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
            --output_dir "${EVAL_OUT}" \
            --batch_size 32 \
            --num_workers 4 \
            --seed 42 \
            --tta

        python3 src/explainability.py \
            --checkpoint "${CKPT}" \
            --model_name "${MODEL_NAME}" \
            --pv_dir "${PV_DIR}" \
            --pd_dir "${PD_DIR}" \
            --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
            --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
            --output_dir "${CAM_OUT}" \
            --num_samples 12 \
            --num_metric_samples 100
    else
        echo "[WARN] Missing checkpoint ${CKPT}, skipping evaluation."
    fi
}

eval_and_cam "swin_t" "swin_t_field_only"
eval_and_cam "resnet50" "resnet50_field_only"
eval_and_cam "swin_t" "swin_t_lab_to_field_ft"

echo "======================================================================"
echo " FIELD EXPERIMENTS COMPLETED!"
echo " End Time: $(date)"
echo "======================================================================"
