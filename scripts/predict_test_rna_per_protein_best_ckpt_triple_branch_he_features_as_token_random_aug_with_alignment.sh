#!/bin/bash
#SBATCH --account=wanglab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/predict_test_rna_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment-%j.log
#SBATCH --error=logs/predict_test_rna_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment-%J.error


source ~/.bashrc
conda activate scconcept

python scripts/predict_test_rna_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment.py \
    --log-dir lightning_logs/pq2eehh2 \
    --test-rna-path ./input/test_rna.h5ad \
    --he-features-path he_patch_features_test_224/uni_v2_identity_features.pt \
    --batch-size 64 \
    --num-workers 16 \
    --lstm-num-neighbors 143 \
    --scconcept-num-neighbors 8 \
    --spatial-row-col pxl_row_in_fullres \
    --spatial-col-col pxl_col_in_fullres \
    --meta-columns barcode pxl_row_in_fullres pxl_col_in_fullres \
    --device cuda \
    --use-ema-weights \
    --verbose

python scripts/predict_test_rna_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment.py \
    --log-dir lightning_logs/eohx8a75 \
    --test-rna-path "./Extensive Evaluation Dataset/rcc_rna_test.h5ad" \
    --he-features-path "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_identity.pt" \
    --batch-size 64 \
    --num-workers 16 \
    --lstm-num-neighbors 143 \
    --scconcept-num-neighbors 8 \
    --spatial-row-col x_centroid \
    --spatial-col-col y_centroid \
    --meta-columns barcode x_centroid y_centroid \
    --device cuda \
    --use-ema-weights \
    --verbose
