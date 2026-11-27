#!/usr/bin/env bash
# ==============================================================================
# run_bg_aug_experiment.slurm
# SLURM Batch Job: Zero-Shot Synthetic Agricultural Background Replacement (Exp 3)
# Target Architecture: KU Leuven Tier-2 wICE GPU Cluster
#
# Runs:
#   1. Generates 4x3 visual preview grid (experiments/aug_preview/synthetic_bg_samples.png)
#   2. Trains swin_t_bg_aug_cutmix on PlantVillage with SyntheticBackgroundReplacement
#      + CutMix/MixUp (100% offline, identical hyperparams to swin_t_cutmix_mixup)
#   3. Zero-shot evaluates on pv_test & pd_test (standard + 4-view TTA)
#   4. Runs Grad-CAM explainability & shortcut metrics on pv_test & pd_test
#
# Submit:
#   sbatch slurm/run_bg_aug_experiment.slurm
# ==============================================================================

#SBATCH --job-name=bg_aug_experiment
#SBATCH --cluster=wICE
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=36G
#SBATCH --time=03:00:00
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
mkdir -p slurm/logs experiments/outputs experiments/aug_preview experiments/evaluation_results experiments/gradcam_analysis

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

if [ ! -d "${PV_DIR}" ]; then
    echo "[ERROR] PlantVillage dataset directory not found at: ${PV_DIR}"
    exit 1
fi

echo "[INFO] PlantVillage Dir: ${PV_DIR}"
echo "[INFO] PlantDoc Dir:     ${PD_DIR}"
nvidia-smi

# Ensure leak-free PlantDoc split exists before training/evaluation
if [ -d "${PD_DIR}" ]; then
    python3 src/dataset.py \
        --make_pd_splits \
        --pv_dir "${PV_DIR}" \
        --pd_dir "${PD_DIR}" \
        --pv_split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
        --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
        --seed 42
fi

# ------------------------------------------------------------------------------
# STEP 1: Generate 4x3 Synthetic Background Visual Verification Grid
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " [1/4] GENERATING SYNTHETIC BACKGROUND PREVIEW GRID"
echo "======================================================================"
python3 src/augmentations.py \
    --pv_dir "${PV_DIR}" \
    --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --output "${REPO_ROOT}/experiments/aug_preview/synthetic_bg_samples.png" \
    --seed 42

# ------------------------------------------------------------------------------
# STEP 2: Train swin_t_bg_aug_cutmix (Offline Synthetic BG + CutMix/MixUp)
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " [2/4] TRAINING: swin_t_bg_aug_cutmix"
echo "======================================================================"
python3 src/train.py \
    --dataset_mode bg_augmented_lab \
    --model_name swin_t \
    --pretrained \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --output_dir "${REPO_ROOT}/experiments/outputs" \
    --experiment_name "swin_t_bg_aug_cutmix" \
    --epochs 30 \
    --batch_size 32 \
    --lr 5e-5 \
    --head_lr_mult 10.0 \
    --warmup_epochs 4 \
    --weight_decay 5e-2 \
    --use_cutmix_mixup \
    --mixup_alpha 0.8 \
    --cutmix_alpha 1.0 \
    --bg_aug_prob 0.90 \
    --num_workers 8 \
    --seed 42

# ------------------------------------------------------------------------------
# STEP 3: Zero-Shot Evaluation (Standard + 4-View TTA)
# ------------------------------------------------------------------------------
CKPT="${REPO_ROOT}/experiments/outputs/swin_t_bg_aug_cutmix/checkpoints/best_checkpoint.pt"
EVAL_OUT="${REPO_ROOT}/experiments/evaluation_results/swin_t_bg_aug_cutmix"
CAM_OUT="${REPO_ROOT}/experiments/gradcam_analysis/swin_t_bg_aug_cutmix"

echo "======================================================================"
echo " [3/4] ZERO-SHOT EVALUATION: swin_t_bg_aug_cutmix (Standard & TTA)"
echo "======================================================================"
python3 src/evaluate.py \
    --checkpoint "${CKPT}" \
    --model_name swin_t \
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
    --model_name swin_t \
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

# ------------------------------------------------------------------------------
# STEP 4: Grad-CAM Explainability & Shortcut Diagnostics
# ------------------------------------------------------------------------------
echo "======================================================================"
echo " [4/4] GRAD-CAM EXPLAINABILITY: swin_t_bg_aug_cutmix"
echo "======================================================================"
python3 src/explainability.py \
    --checkpoint "${CKPT}" \
    --model_name swin_t \
    --pv_dir "${PV_DIR}" \
    --pd_dir "${PD_DIR}" \
    --split_manifest "${REPO_ROOT}/data/dataset_splits.json" \
    --pd_split_manifest "${REPO_ROOT}/data/plantdoc_splits.json" \
    --output_dir "${CAM_OUT}" \
    --num_samples 12 \
    --num_metric_samples 100

echo "======================================================================"
echo " BG-AUGMENTED EXPERIMENT COMPLETED!"
echo " End Time: $(date)"
echo "======================================================================"
