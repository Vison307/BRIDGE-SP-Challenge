#!/bin/bash
#SBATCH --account=wanglab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=72:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment_unsupervised_external_val-v2.log
#SBATCH --error=logs/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment_unsupervised_external_val-v2.error


source ~/.bashrc
conda activate scconcept
python scripts/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment_unsupervised_external_val-v2.py \
    --he-features-paths he_patch_features/uni_v2_features_identity.pt \
        he_patch_features/uni_v2_features_flip_lr.pt \
        he_patch_features/uni_v2_features_flip_ud.pt \
        he_patch_features/uni_v2_features_rot90.pt \
        he_patch_features/uni_v2_features_gaussian_blur.pt \
        he_patch_features/uni_v2_features_he_jitter.pt \
    --rna-path /project/wanglab/zfangay/data/STP-Challenge/Datasets/train_rna.h5ad \
    --protein-csv /project/wanglab/zfangay/data/STP-Challenge/Datasets/../spot_protein_expression.csv \
    --unsupervised-rna-path /project/wanglab/zfangay/data/STP-Challenge/test_rna.h5ad \
    --unsupervised-he-features-paths \
        he_patch_features_test_224/uni_v2_identity_features.pt \
        he_patch_features_test_224/uni_v2_features_flip_lr.pt \
        he_patch_features_test_224/uni_v2_features_flip_ud.pt \
        he_patch_features_test_224/uni_v2_features_rot90.pt \
        he_patch_features_test_224/uni_v2_features_gaussian_blur.pt \
        he_patch_features_test_224/uni_v2_features_he_jitter.pt \
    --val-ratio 0.1 \
    --split-random-seed 42 \
    --batch-size 16 \
    --max-steps 15000 \
    --lstm-num-neighbors 143 \
    --scconcept-num-neighbors 8 \
    --learning-rate 5e-5 \
    --val-check-interval 1500 \
    --spatial-row-col pxl_row_in_fullres \
    --spatial-col-col pxl_col_in_fullres \
    --lstm-num-layers 2 \
    --lstm-dropout 0.2 \
    --lstm-type LSTM \
    --n-hvg 4200 \
    --use-ema \
    --use-ema-for-inference \
    --ema-decay 0.999 \
    --verbose \
    --wandb \
    --model-name Corpus-30M \
    --aggregation-method attention \
    --accumulate-grad-batches 8 \
    --use-triple-alignment \
    --alignment-loss-type infonce \
    --alignment-loss-weight 0.1 \
    --alignment-temperature 0.07