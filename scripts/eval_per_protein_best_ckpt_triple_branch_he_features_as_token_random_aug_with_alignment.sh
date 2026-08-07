#!/bin/bash
#SBATCH --account=wanglab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/eval_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment-%j.log
#SBATCH --error=logs/eval_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment-%j.error

source ~/.bashrc
conda activate scconcept

python scripts/eval_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment.py \
    --log-dir lightning_logs/pq2eehh2 \
    --valid-rna-path ./input/valid_rna.h5ad \
    --he-features-paths he_patch_features/uni_v2_features_identity.pt \
    --batch-size 16 \
    --num-workers 16 \
    --lstm-num-neighbors 143 \
    --scconcept-num-neighbors 8 \
    --spatial-row-col pxl_row_in_fullres \
    --spatial-col-col pxl_col_in_fullres \
    --meta-columns barcode pxl_row_in_fullres pxl_col_in_fullres \
    --use-ema-weights \
    --verbose


CUDA_VISIBLE_DEVICES=1, python scripts/eval_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment.py \
    --log-dir lightning_logs/eohx8a75 \
    --valid-rna-path "./Extensive Evaluation Dataset/rcc_rna_test.h5ad" \
    --he-features-paths "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_identity.pt" \
    --batch-size 16 \
    --num-workers 16 \
    --lstm-num-neighbors 143 \
    --scconcept-num-neighbors 8 \
    --spatial-row-col x_centroid \
    --spatial-col-col y_centroid \
    --meta-columns cell_id x_centroid y_centroid \
    --use-ema-weights \
    --verbose
