# STP-Challenge Solution

## Environment

Tested on

* Ubuntu 22.04 LTS

* Nvidia RTX 5880 Ada 

* Pytorch 2.6.0

* CUDA 12.4

## Environment Preparation

```bash
conda create -n scconcept python=3.10
pip install -r requirements.txt
```

## Data preprocessing

1. Use `split_he_patch.ipynb` to split H&E WSI into `224x224` patches

2. Use the `trident` package (has been copied to `./TRIDENT`) to extract patch-level features by UNI-V2

```bash
cd TRIDENT

python run_folder_with_augmentations.py --patch_folder ./he_patches --output_folder ./he_patch_features --patch_encoder uni_v2 --batch_size 512 --save_augmented

python run_folder_with_augmentations.py --patch_folder ./he_patches_test_224 --output_folder ./he_patch_features_test_224 --patch_encoder uni_v2 --batch_size 512 
```

Or you can download the pre-extracted freatures from 

3. Normalize `train_pro.h5ad` by `norm_protein.py`

## Train

1. Train the model using 

```bash
bash scripts/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment.sh

bash scripts/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment_unsupervised_external_val.sh

bash scripts/stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment_unsupervised_external_val-v2.sh
```

You may need to rename the paths in the bash files.

# Test model

If you train from scratch, please first find the protein-wise best checkpoint on validation set using

```bash
bash scripts/eval_per_protein_best_ckpt_triple_branch_he_features_as_token_random_aug_with_alignment.sh
```

If you use the trained checkpoints, you can ignore this step.

Then, run

```bash
bash test_model.sh
```

Or you can use the Docker `.tar.gz` file (recommended for fully reproduce the results)
