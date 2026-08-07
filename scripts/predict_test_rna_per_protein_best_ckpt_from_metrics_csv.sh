#!/bin/bash
#SBATCH --account=wanglab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/predict_test_rna_per_protein_best_ckpt_from_metrics_csv-%j.log
#SBATCH --error=logs/predict_test_rna_per_protein_best_ckpt_from_metrics_csv-%J.error


source ~/.bashrc
conda activate scconcept

# 配置参数
LOG_DIR="lightning_logs/sntjf8uv"
METRICS_CSV="${LOG_DIR}/checkpoints/lightning_logs/version_0/metrics.csv"
CHECKPOINTS_DIR="${LOG_DIR}/checkpoints"

python scripts/predict_test_rna_per_protein_best_ckpt_from_metrics_csv.py \
    --metrics-csv "${METRICS_CSV}" \
    --checkpoints-dir "${CHECKPOINTS_DIR}" \
    --log-dir "${LOG_DIR}" \
    --test-rna-path ./input/test_rna.h5ad \
    --he-features-path he_patch_features_test_224/uni_v2_identity_features.pt \
    --scconcept-num-neighbors 8 \
    --lstm-num-neighbors 143 \
    --spatial-row-col pxl_row_in_fullres \
    --spatial-col-col pxl_col_in_fullres \
    --batch-size 128 \
    --num-workers 32 \
    --model-name Corpus-30M \
    --cache-dir ./cache \
    --output-csv lightning_logs/sntjf8uv/per_protein_best_test_predictions.csv \
    --verbose

