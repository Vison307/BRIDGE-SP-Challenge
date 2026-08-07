#!/bin/bash
#SBATCH --account=wanglab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=72:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment.log
#SBATCH --error=logs/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment.error


# source ~/.bashrc
# conda activate scconcept
python scripts/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment.py \
    --he-features-paths \
        "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_identity.pt" \
        "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_flip_lr.pt" \
        "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_flip_ud.pt" \
        "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_rot90.pt" \
        "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_gaussian_blur.pt" \
        "Extensive Evaluation Dataset/he_patches_xenium_224_features/uni_v2_features_he_jitter.pt" \
    --rna-path "./Extensive Evaluation Dataset/rcc_rna_train.h5ad" \
    --protein-csv ./input/spot_protein_expression_extended.csv \
    --batch-size 16 \
    --max-steps 15000 \
    --lstm-num-neighbors 143 \
    --scconcept-num-neighbors 8 \
    --learning-rate 1e-4 \
    --val-check-interval 1500 \
    --spatial-row-col x_centroid \
    --spatial-col-col y_centroid \
    --lstm-num-layers 2 \
    --lstm-dropout 0.2 \
    --lstm-type LSTM \
    --n-hvg 4200 \
    --use-ema \
    --use-ema-for-inference \
    --ema-decay 0.999 \
    --corr-loss-weight 0.0 \
    --val-ratio 0.1 \
    --split-random-seed 1 \
    --verbose \
    --wandb \
    --model-name Corpus-30M \
    --aggregation-method attention \
    --accumulate-grad-batches 8 \
    --use-triple-alignment \
    --alignment-loss-type infonce \
    --alignment-loss-weight 0.1 \
    --alignment-temperature 0.07 \
    --wandb-run-name "stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment-extended" \
    --valid-rna-path "./Extensive Evaluation Dataset/rcc_rna_test.h5ad"