#!/bin/bash
#SBATCH --account=wanglab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/predict_test_rna_per_protein_best_ckpt_from_metrics_csv_ema_v2-%j.log
#SBATCH --error=logs/predict_test_rna_per_protein_best_ckpt_from_metrics_csv_ema_v2-%j.error


source ~/.bashrc
conda activate scconcept

# 设置实验目录（根据需要修改）
LOG_DIR=lightning_logs/8o6czp1h
echo $LOG_DIR

python scripts/predict_test_rna_per_protein_best_ckpt_from_metrics_csv_ema_v2.py \
    --metrics-csv ${LOG_DIR}/checkpoints/lightning_logs/version_0/metrics.csv \
    --checkpoints-dir ${LOG_DIR}/checkpoints \
    --log-dir ${LOG_DIR} \
    --test-rna-path ./input/test_rna.h5ad \
    --he-features-path he_patch_features_test_224/uni_v2_identity_features.pt \
    --batch-size 256 \
    --num-workers 16 \
    --scconcept-num-neighbors 8 \
    --lstm-num-neighbors 143 \
    --spatial-row-col pxl_row_in_fullres \
    --spatial-col-col pxl_col_in_fullres \
    --max-tokens 1024 \
    --model-name Corpus-30M \
    --cache-dir ./cache \
    --output-csv lightning_logs/8o6czp1h/per_protein_best_test_predictions_ema-v2.csv \
    --verbose

