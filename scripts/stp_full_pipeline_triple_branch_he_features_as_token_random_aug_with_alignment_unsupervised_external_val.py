#!/usr/bin/env python3
"""End-to-end STP-Challenge pipeline with Triple Branch (scConcept + LSTM + HE Features as Token) with Random Augmentation and Unsupervised Training.

This script combines:
1. scConcept branch (from stp_full_pipeline_spatial_lstm.py)
2. LSTM-only branch (from stp_full_pipeline_spatial_lstm_only_with_features_multi_patch.py)
3. HE Features branch (pre-extracted features from uni_v2_features.pt) - inserted as token in scConcept

Features:
- Triple branch architecture with fusion
- HE features inserted as token in scConcept transformer (after CLS token)
- Random augmentation for HE features (training: random selection, validation/inference: identity only)
- EMA (Exponential Moving Average)
- Multi-patch distributed validation split
- Configurable neighbors for each branch (scConcept usually needs fewer to avoid OOM)
- HE features loading from multiple pt files with random augmentation support
- Unsupervised training support: can mix supervised and unsupervised samples
  - Unsupervised samples use triple branch alignment loss
  - Use --unsupervised-rna-path and --unsupervised-he-features-paths to enable
- External validation set support: use --val-rna-path and --val-protein-csv to load external validation set

"""

from __future__ import annotations

import argparse
import logging
import pickle
import copy
from types import MethodType
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple, Optional, Any, Dict

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from scipy.stats import spearmanr
import scanpy as sc
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, Callback
from lightning.pytorch.loggers import WandbLogger, CSVLogger
from tqdm import tqdm

# scConcept imports
from concept.scConcept import scConcept
from concept.modules.bert_padding import pad_input as _pad_input, unpad_input as _unpad_input

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def setup_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_dense(row) -> np.ndarray:
    if sparse.issparse(row):
        return row.toarray().ravel()
    return np.asarray(row).ravel()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def preprocess_rna_data(
    adata: sc.AnnData,
    n_hvg: Optional[int] = None,
    highly_variable: Optional[pd.Series] = None,
) -> Tuple[sc.AnnData, pd.Series]:
    """
    Preprocess RNA data: normalize_total, log1p, and highly variable gene selection
    """
    # Create copy to avoid modifying original
    adata_processed = adata.copy()
    
    # 1. Normalize total to 1e4
    sc.pp.normalize_total(adata_processed, target_sum=1e4)
    
    # 2. Log1p transform
    sc.pp.log1p(adata_processed)
    
    # 3. Highly variable gene selection
    if highly_variable is None:
        # Training set: calculate HVG
        if n_hvg is None:
            raise ValueError("n_hvg must be provided when highly_variable is None")
        sc.pp.highly_variable_genes(adata_processed, n_top_genes=n_hvg, flavor='seurat_v3')
        highly_variable = adata_processed.var['highly_variable']
    else:
        # Validation/Test set: use provided mask
        if not highly_variable.index.equals(adata_processed.var.index):
            common_genes = adata_processed.var.index.intersection(highly_variable.index)
            if len(common_genes) == 0:
                raise ValueError("No common genes found between adata and highly_variable mask")
            new_highly_variable = pd.Series(False, index=adata_processed.var.index)
            new_highly_variable.loc[common_genes] = highly_variable.loc[common_genes]
            highly_variable = new_highly_variable
        else:
            adata_processed.var['highly_variable'] = highly_variable
    
    # 4. Keep only HVGs
    adata_processed = adata_processed[:, highly_variable]
    
    return adata_processed, highly_variable


def load_and_augment(
    rna_path: Path,
    protein_csv: Path,
    n_hvg: Optional[int] = None,
    highly_variable: Optional[pd.Series] = None,
) -> Tuple[sc.AnnData, sc.AnnData, List[str], pd.Series]:
    LOGGER.info("Loading RNA AnnData: %s", rna_path)
    adata_original = sc.read_h5ad(rna_path)

    LOGGER.info("Loading protein expression CSV: %s", protein_csv)
    protein_df = pd.read_csv(protein_csv, index_col=0)
    LOGGER.info("Protein table shape: %s", protein_df.shape)

    missing = adata_original.obs_names.difference(protein_df.index)
    if len(missing) > 0:
        raise ValueError(
            "Protein table is missing %d cells/spots present in AnnData." % len(missing)
        )

    protein_df = protein_df.loc[adata_original.obs_names]
    protein_cols = [str(col) for col in protein_df.columns]

    adata_original.obs[protein_cols] = protein_df.to_numpy(dtype=np.float32)

    LOGGER.info("Augmented AnnData with %d protein columns", len(protein_cols))
    
    # Preprocess for LSTM branch
    adata_processed, highly_variable = preprocess_rna_data(
        adata_original,
        n_hvg=n_hvg,
        highly_variable=highly_variable,
    )
    
    LOGGER.info(
        "Preprocessed RNA data: %d genes -> %d highly variable genes",
        adata_original.n_vars,
        adata_processed.n_vars,
    )
    
    adata_processed.obs[protein_cols] = adata_original.obs[protein_cols].values
    
    return adata_original, adata_processed, protein_cols, highly_variable


def split_adata(
    adata: sc.AnnData,
    row_col: str = "array_row",
    col_col: str = "array_col",
    val_ratio: float = 0.2,
    random_seed: int = 42,
    num_val_patches: Optional[int] = None,
    min_positive_ratio: float = 0.05,
    protein_quantile_threshold: float = 0.75,
    protein_columns: Optional[List[str]] = None,
) -> Tuple[sc.AnnData, sc.AnnData]:
    """
    Split data using multi-patch distributed sampling
    """
    if row_col not in adata.obs.columns:
        raise KeyError(f"Column '{row_col}' not in adata.obs")
    if col_col not in adata.obs.columns:
        raise KeyError(f"Column '{col_col}' not in adata.obs")
    
    rows = adata.obs[row_col].values
    cols = adata.obs[col_col].values
    
    min_row, max_row = rows.min(), rows.max()
    min_col, max_col = cols.min(), cols.max()
    
    row_range = max_row - min_row
    col_range = max_col - min_col
    
    if val_ratio <= 0 or val_ratio >= 1:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")

    # If not specified, auto-determine patches
    if num_val_patches is None:
        num_val_patches = int(row_range * col_range * val_ratio) # Just a fallback if logic was copied verbatim but unused
        # Actually ignoring sophisticated auto-logic for brevity, relying on standard grid split
    
    grid_row_size = int(row_range * val_ratio)
    grid_col_size = int(col_range * val_ratio)
    if grid_row_size == 0: grid_row_size = 1
    if grid_col_size == 0: grid_col_size = 1
    
    row_grid_num = int(row_range / grid_row_size)
    col_grid_num = int(col_range / grid_col_size)
    
    np.random.seed(random_seed)
    val_mask_grid = np.zeros((int(row_range)+1, int(col_range)+1), dtype=bool)
    
    # Simple grid based selection
    for i in range(row_grid_num):
        j = np.random.randint(0, col_grid_num) if col_grid_num > 0 else 0
        top_left_row = i * grid_row_size
        top_left_col = j * grid_col_size
        bottom_right_row = top_left_row + grid_row_size
        bottom_right_col = top_left_col + grid_col_size
        val_mask_grid[top_left_row:bottom_right_row, top_left_col:bottom_right_col] = True

    mask_val = np.zeros(len(adata), dtype=bool)
    for i in range(len(adata)):
        row = int(rows[i] - min_row)
        col = int(cols[i] - min_col)
        if row < val_mask_grid.shape[0] and col < val_mask_grid.shape[1]:
            if val_mask_grid[row, col]:
                mask_val[i] = True
    
    mask_train = ~mask_val
    
    LOGGER.info(
        "Train: %d spots (%.2f%%), Val: %d spots (%.2f%%)",
        int(mask_train.sum()),
        100.0 * mask_train.sum() / len(mask_train),
        int(mask_val.sum()),
        100.0 * mask_val.sum() / len(mask_val),
    )
    
    if mask_train.sum() == 0 or mask_val.sum() == 0:
        raise ValueError("Empty train or validation split; adjust val_ratio or random_seed")
    
    return mask_train, mask_val


def visualize_val_distribution(
    adata: sc.AnnData,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    row_col: str = "array_row",
    col_col: str = "array_col",
    protein_columns: Optional[List[str]] = None,
) -> Any:
    import matplotlib.pyplot as plt
    
    rows = adata.obs[row_col].values
    cols = adata.obs[col_col].values
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=150)
    
    if protein_columns and len(protein_columns) > 0:
        protein_values = adata.obs[protein_columns[0]].values
        vmin, vmax = protein_values.min(), protein_values.max()
        cmap = 'viridis'
    else:
        protein_values, vmin, vmax, cmap = None, None, None, 'gray'
    
    # Train
    ax = axes[0]
    if protein_values is not None:
        scatter = ax.scatter(cols[train_mask], rows[train_mask], c=protein_values[train_mask], cmap=cmap, s=2, alpha=0.7, edgecolors='none', vmin=vmin, vmax=vmax)
        plt.colorbar(scatter, ax=ax, label='Expression')
    else:
        ax.scatter(cols[train_mask], rows[train_mask], c='blue', s=2, alpha=0.7, edgecolors='none')
    ax.set_title('Train Set')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    
    # Val
    ax = axes[1]
    if protein_values is not None:
        scatter = ax.scatter(cols[val_mask], rows[val_mask], c=protein_values[val_mask], cmap=cmap, s=2, alpha=0.7, edgecolors='none', vmin=vmin, vmax=vmax)
        plt.colorbar(scatter, ax=ax, label='Expression')
    else:
        ax.scatter(cols[val_mask], rows[val_mask], c='red', s=2, alpha=0.7, edgecolors='none')
    ax.set_title('Validation Set')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    
    return fig


# ---------------------------------------------------------------------------
# Dataset and dataloader
# ---------------------------------------------------------------------------

@dataclass
class TokenizerResources:
    tokenizer: object
    pad_token_id: int
    cls_token_id: int
    gene_ids: Sequence[str]


class STPTripleBranchDataset(Dataset):
    def __init__(
        self,
        adata_original: sc.AnnData,   # For scConcept
        adata_processed: sc.AnnData,  # For LSTM
        resources: TokenizerResources,
        protein_columns: Sequence[str],
        max_genes: int,
        scconcept_num_neighbors: int = 1,
        lstm_num_neighbors: int = 5,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
        he_features_paths: Optional[List[Path]] = None,  # 改为支持多个路径
        is_training: bool = True,  # 新增：用于区分训练和验证
    ) -> None:
        self.adata_original = adata_original
        self.adata_processed = adata_processed
        self.resources = resources
        self.protein_columns = list(protein_columns)
        self.max_genes = max_genes
        self.scconcept_num_neighbors = scconcept_num_neighbors
        self.lstm_num_neighbors = lstm_num_neighbors
        self.spatial_coords = spatial_coords
        self.is_training = is_training
        
        # 加载多个特征文件路径（用于数据增强）
        if he_features_paths is None or len(he_features_paths) == 0:
            raise ValueError("he_features_paths must be provided and non-empty")
        
        self.he_features_paths = [Path(p) for p in he_features_paths]
        for p in self.he_features_paths:
            if not p.exists():
                raise FileNotFoundError(f"HE features file not found: {p}")
        
        LOGGER.info(f"Loading {len(self.he_features_paths)} HE feature files for augmentation")
        self.he_features_dicts = {}
        for p in self.he_features_paths:
            feat_dict = torch.load(p, map_location='cpu')
            if not isinstance(feat_dict, dict):
                raise ValueError(f"HE features file should be a dict, got {type(feat_dict)}")
            # 从文件名提取augmentation类型：从"features_"分割，保留后面的部分
            stem = p.stem
            if 'features_' in stem:
                aug_type = stem.split('features_', 1)[1]
            else:
                # 如果没有"features_"，使用整个文件名
                aug_type = stem
            self.he_features_dicts[aug_type] = feat_dict
            LOGGER.info(f"Loaded {len(feat_dict)} entries from {p.name} (aug_type: {aug_type})")
        
        # 找到identity特征文件（用于验证）
        identity_path = None
        for p in self.he_features_paths:
            if 'identity' in p.stem:
                identity_path = p
                break
        if identity_path is None:
            raise ValueError("identity feature file not found in he_features_paths")
        self.identity_features_dict = torch.load(identity_path, map_location='cpu')
        
        if sparse.issparse(adata_original.X):
            LOGGER.info("Converting adata_original.X to dense array for training...")
            self.adata_original_dense = np.asarray(adata_original.X.todense(), dtype=np.float32)
        else:
            self.adata_original_dense = np.asarray(adata_original.X, dtype=np.float32)

        if sparse.issparse(adata_processed.X):
            LOGGER.info("Converting adata_processed.X to dense array for training...")
            self.adata_processed_dense = np.asarray(adata_processed.X.todense(), dtype=np.float32)
        else:
            self.adata_processed_dense = np.asarray(adata_processed.X, dtype=np.float32)
            
        # Determine max neighbors needed for query
        self.max_neighbors_query = max(scconcept_num_neighbors, lstm_num_neighbors)
        
        assert adata_original.obs_names.equals(adata_processed.obs_names), "Obs names must match"
        
        self._build_spatial_neighbors()
        
    def _build_spatial_neighbors(self):
        coord_cols = self.spatial_coords
        coords = self.adata_original.obs[list(coord_cols)].values.astype(np.float32)
        
        # Query for max needed neighbors + 1 (self)
        nbrs = NearestNeighbors(n_neighbors=self.max_neighbors_query + 1, algorithm='ball_tree').fit(coords)
        distances, indices = nbrs.kneighbors(coords)
        
        self.neighbor_indices = []
        
        for i in range(len(indices)):
            curr_indices = indices[i]
            
            # Remove self first (it's usually index 0)
            # Result format: [self, n1, n2, ...]
            others = curr_indices[1:] 
            final_neighbors = np.concatenate([[i], others])
            
            # We need up to max_neighbors_query
            self.neighbor_indices.append(final_neighbors[:self.max_neighbors_query])
            
    def __len__(self) -> int:
        return self.adata_original.n_obs

    def _select_indices(self, counts: np.ndarray) -> np.ndarray:
        expressed = np.nonzero(counts > 0)[0]
        if expressed.size == 0:
            top = np.argsort(counts)[-self.max_genes:]
        else:
            order = np.argsort(counts[expressed])[::-1]
            top = expressed[order]
        return top[: self.max_genes]

    def _process_single_spot_tokens(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # scConcept processing on original adata
        counts = self.adata_original_dense[idx]
        indices = self._select_indices(counts)
        gene_ids = [self.resources.gene_ids[i] for i in indices]
        tokens = np.asarray(self.resources.tokenizer.encode(gene_ids), dtype=np.int64)
        values = counts[indices].astype(np.float32)

        valid_mask = tokens >= 0
        tokens = tokens[valid_mask]
        values = values[valid_mask]

        if tokens.size == 0:
            tokens = np.array([self.resources.pad_token_id], dtype=np.int64)
            values = np.array([0.0], dtype=np.float32)

        tokens = tokens[: self.max_genes]
        values = values[: self.max_genes]

        pad_len = self.max_genes - len(tokens)
        if pad_len > 0:
            tokens = np.pad(tokens, (0, pad_len), constant_values=self.resources.pad_token_id)
            values = np.pad(values, (0, pad_len), constant_values=0.0)

        mask = tokens == self.resources.pad_token_id
        return tokens, values, mask

    def _load_he_features(self, spot_name: str) -> torch.Tensor:
        """Load HE features for a given spot name from pt file.
        
        训练时：从多个augmentation特征文件中随机选择一个
        验证时：使用identity特征消除随机性
        """
        if self.is_training:
            # 训练时：随机选择一个augmentation类型
            aug_types = list(self.he_features_dicts.keys())
            selected_aug = np.random.choice(aug_types)
            feat_dict = self.he_features_dicts[selected_aug]
            aug_type_name = selected_aug
        else:
            # 验证时：使用identity特征
            feat_dict = self.identity_features_dict
            aug_type_name = 'identity'
        
        if spot_name not in feat_dict:
            raise KeyError(f"Spot {spot_name} not found in HE features dict (aug_type: {aug_type_name})")
        
        feat = feat_dict[spot_name]
        if isinstance(feat, torch.Tensor):
            return feat.clone()
        else:
            return torch.tensor(feat, dtype=torch.float32)

    def __getitem__(self, idx: int):
        all_neighbors = self.neighbor_indices[idx]
        
        # 1. Prepare scConcept inputs
        sc_indices = all_neighbors[:self.scconcept_num_neighbors]
        sc_tokens, sc_values, sc_masks = [], [], []
        sc_he_features = []  # 为每个scConcept spot加载各自的HE特征
        for spot_idx in sc_indices:
            t, v, m = self._process_single_spot_tokens(spot_idx)
            sc_tokens.append(t)
            sc_values.append(v)
            sc_masks.append(m)
            # 为每个spot加载各自的HE特征
            spot_name = self.adata_original.obs_names[spot_idx]
            he_feat = self._load_he_features(spot_name)
            sc_he_features.append(he_feat)
            
        # 2. Prepare LSTM inputs
        lstm_indices = all_neighbors[:self.lstm_num_neighbors]
        lstm_rna = []
        for spot_idx in lstm_indices:
            # Use processed adata for LSTM
            expr = self.adata_processed_dense[spot_idx]
            lstm_rna.append(expr)
            
        # 3. Load HE features for center spot (用于HE branch和target)
        center_idx = all_neighbors[0]
        center_spot_name = self.adata_original.obs_names[center_idx]
        center_he_features = self._load_he_features(center_spot_name)  # 用于HE branch
        
        # 4. Targets and Coords (Center spot)
        proteins = self.adata_original.obs.iloc[center_idx][self.protein_columns].to_numpy(dtype=np.float32)
        
        # Return stacked
        return {
            "sc_tokens": torch.from_numpy(np.stack(sc_tokens)), # (sc_spots, max_genes)
            "sc_values": torch.from_numpy(np.stack(sc_values)),
            "sc_mask": torch.from_numpy(np.stack(sc_masks).astype(np.bool_)),
            "sc_he_features": torch.stack(sc_he_features),  # 每个spot的HE特征: (sc_spots, he_feature_dim)
            "lstm_rna": torch.from_numpy(np.stack(lstm_rna).astype(np.float32)), # (lstm_spots, n_hvg)
            "he_features": center_he_features,  # 中心spot的HE特征，用于HE branch
            "proteins": torch.from_numpy(proteins),
            "sc_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[sc_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
            "lstm_spatial_coords": torch.from_numpy(
                 self.adata_original.obs.iloc[lstm_indices][list(self.spatial_coords)].values.astype(np.float32)
            )
        }


class UnsupervisedSTPTripleBranchDataset(Dataset):
    """无监督数据集，不包含蛋白质标签"""
    def __init__(
        self,
        adata_original: sc.AnnData,
        adata_processed: sc.AnnData,
        resources: TokenizerResources,
        max_genes: int,
        scconcept_num_neighbors: int = 1,
        lstm_num_neighbors: int = 5,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
        he_features_paths: Optional[List[Path]] = None,
        is_training: bool = True,
    ) -> None:
        self.adata_original = adata_original
        self.adata_processed = adata_processed
        self.resources = resources
        self.max_genes = max_genes
        self.scconcept_num_neighbors = scconcept_num_neighbors
        self.lstm_num_neighbors = lstm_num_neighbors
        self.spatial_coords = spatial_coords
        self.is_training = is_training
        
        # 加载HE特征文件
        if he_features_paths is None or len(he_features_paths) == 0:
            raise ValueError("he_features_paths must be provided and non-empty")
        
        self.he_features_paths = [Path(p) for p in he_features_paths]
        for p in self.he_features_paths:
            if not p.exists():
                raise FileNotFoundError(f"HE features file not found: {p}")
        
        LOGGER.info(f"Loading {len(self.he_features_paths)} HE feature files for unsupervised augmentation")
        self.he_features_dicts = {}
        for p in self.he_features_paths:
            feat_dict = torch.load(p, map_location='cpu')
            if not isinstance(feat_dict, dict):
                raise ValueError(f"HE features file should be a dict, got {type(feat_dict)}")
            # 从文件名提取augmentation类型：从"features_"分割，保留后面的部分
            stem = p.stem
            if 'features_' in stem:
                aug_type = stem.split('features_', 1)[1]
            else:
                # 如果没有"features_"，使用整个文件名
                aug_type = stem
            self.he_features_dicts[aug_type] = feat_dict
            LOGGER.info(f"Loaded {len(feat_dict)} entries from {p.name} (aug_type: {aug_type})")
        
        # 找到identity特征文件
        identity_path = None
        for p in self.he_features_paths:
            if 'identity' in p.stem:
                identity_path = p
                break
        if identity_path is None:
            raise ValueError("identity feature file not found in he_features_paths")
        self.identity_features_dict = torch.load(identity_path, map_location='cpu')
        
        if sparse.issparse(adata_original.X):
            LOGGER.info("Converting adata_original.X to dense array for unsupervised training...")
            self.adata_original_dense = np.asarray(adata_original.X.todense(), dtype=np.float32)
        else:
            self.adata_original_dense = np.asarray(adata_original.X, dtype=np.float32)

        if sparse.issparse(adata_processed.X):
            LOGGER.info("Converting adata_processed.X to dense array for unsupervised training...")
            self.adata_processed_dense = np.asarray(adata_processed.X.todense(), dtype=np.float32)
        else:
            self.adata_processed_dense = np.asarray(adata_processed.X, dtype=np.float32)
            
        self.max_neighbors_query = max(scconcept_num_neighbors, lstm_num_neighbors)
        
        assert adata_original.obs_names.equals(adata_processed.obs_names), "Obs names must match"
        
        self._build_spatial_neighbors()
        
    def _build_spatial_neighbors(self):
        # 与 STPTripleBranchDataset 相同的逻辑
        coord_cols = self.spatial_coords
        coords = self.adata_original.obs[list(coord_cols)].values.astype(np.float32)
        
        nbrs = NearestNeighbors(n_neighbors=self.max_neighbors_query + 1, algorithm='ball_tree').fit(coords)
        distances, indices = nbrs.kneighbors(coords)
        
        self.neighbor_indices = []
        
        for i in range(len(indices)):
            curr_indices = indices[i]
            
            # Remove self first (it's usually index 0)
            # Result format: [self, n1, n2, ...]
            others = curr_indices[1:]
            final_neighbors = np.concatenate([[i], others])
            
            self.neighbor_indices.append(final_neighbors[:self.max_neighbors_query])
            
    def __len__(self) -> int:
        return self.adata_original.n_obs

    def _select_indices(self, counts: np.ndarray) -> np.ndarray:
        expressed = np.nonzero(counts > 0)[0]
        if expressed.size == 0:
            top = np.argsort(counts)[-self.max_genes:]
        else:
            order = np.argsort(counts[expressed])[::-1]
            top = expressed[order]
        return top[: self.max_genes]

    def _process_single_spot_tokens(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts = self.adata_original_dense[idx]
        indices = self._select_indices(counts)
        gene_ids = [self.resources.gene_ids[i] for i in indices]
        tokens = np.asarray(self.resources.tokenizer.encode(gene_ids), dtype=np.int64)
        values = counts[indices].astype(np.float32)

        valid_mask = tokens >= 0
        tokens = tokens[valid_mask]
        values = values[valid_mask]

        if tokens.size == 0:
            tokens = np.array([self.resources.pad_token_id], dtype=np.int64)
            values = np.array([0.0], dtype=np.float32)

        tokens = tokens[: self.max_genes]
        values = values[: self.max_genes]

        pad_len = self.max_genes - len(tokens)
        if pad_len > 0:
            tokens = np.pad(tokens, (0, pad_len), constant_values=self.resources.pad_token_id)
            values = np.pad(values, (0, pad_len), constant_values=0.0)

        mask = tokens == self.resources.pad_token_id
        return tokens, values, mask

    def _load_he_features(self, spot_name: str) -> torch.Tensor:
        """Load HE features for a given spot name"""
        if self.is_training:
            aug_types = list(self.he_features_dicts.keys())
            selected_aug = np.random.choice(aug_types)
            feat_dict = self.he_features_dicts[selected_aug]
            aug_type_name = selected_aug
        else:
            feat_dict = self.identity_features_dict
            aug_type_name = 'identity'
        
        if spot_name not in feat_dict:
            raise KeyError(f"Spot {spot_name} not found in HE features dict (aug_type: {aug_type_name})")
        
        feat = feat_dict[spot_name]
        if isinstance(feat, torch.Tensor):
            return feat.clone()
        else:
            return torch.tensor(feat, dtype=torch.float32)

    def __getitem__(self, idx: int):
        all_neighbors = self.neighbor_indices[idx]
        
        # 1. Prepare scConcept inputs
        sc_indices = all_neighbors[:self.scconcept_num_neighbors]
        sc_tokens, sc_values, sc_masks = [], [], []
        sc_he_features = []
        for spot_idx in sc_indices:
            t, v, m = self._process_single_spot_tokens(spot_idx)
            sc_tokens.append(t)
            sc_values.append(v)
            sc_masks.append(m)
            spot_name = self.adata_original.obs_names[spot_idx]
            he_feat = self._load_he_features(spot_name)
            sc_he_features.append(he_feat)
            
        # 2. Prepare LSTM inputs
        lstm_indices = all_neighbors[:self.lstm_num_neighbors]
        lstm_rna = []
        for spot_idx in lstm_indices:
            expr = self.adata_processed_dense[spot_idx]
            lstm_rna.append(expr)
            
        # 3. Load HE features for center spot
        center_idx = all_neighbors[0]
        center_spot_name = self.adata_original.obs_names[center_idx]
        center_he_features = self._load_he_features(center_spot_name)
        
        # 注意：无监督数据集不返回 proteins
        return {
            "sc_tokens": torch.from_numpy(np.stack(sc_tokens)),
            "sc_values": torch.from_numpy(np.stack(sc_values)),
            "sc_mask": torch.from_numpy(np.stack(sc_masks).astype(np.bool_)),
            "sc_he_features": torch.stack(sc_he_features),
            "lstm_rna": torch.from_numpy(np.stack(lstm_rna).astype(np.float32)),
            "he_features": center_he_features,
            "sc_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[sc_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
            "lstm_spatial_coords": torch.from_numpy(
                 self.adata_original.obs.iloc[lstm_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
            "is_unsupervised": True,  # 标记为无监督样本
        }


class InferenceTripleBranchDataset(Dataset):
    def __init__(
        self,
        adata_original: sc.AnnData,
        adata_processed: sc.AnnData,
        resources: TokenizerResources,
        max_genes: int,
        scconcept_num_neighbors: int = 1,
        lstm_num_neighbors: int = 5,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
        he_features_paths: Optional[List[Path]] = None,  # 改为支持多个路径
    ) -> None:
        self.adata_original = adata_original
        self.adata_processed = adata_processed
        self.resources = resources
        self.max_genes = max_genes
        self.scconcept_num_neighbors = scconcept_num_neighbors
        self.lstm_num_neighbors = lstm_num_neighbors
        self.spatial_coords = spatial_coords
        
        # 加载多个特征文件，但推理时只使用identity
        if he_features_paths is None or len(he_features_paths) == 0:
            raise ValueError("he_features_paths must be provided and non-empty")
        
        self.he_features_paths = [Path(p) for p in he_features_paths]
        
        # 找到identity特征文件
        identity_path = None
        for p in self.he_features_paths:
            if 'identity' in p.stem:
                identity_path = p
                break
        if identity_path is None:
            raise ValueError("identity feature file not found in he_features_paths")
        
        LOGGER.info(f"Loading identity HE features from {identity_path} for inference")
        self.identity_features_dict = torch.load(identity_path, map_location='cpu')
        if not isinstance(self.identity_features_dict, dict):
            raise ValueError(f"HE features file should be a dict, got {type(self.identity_features_dict)}")
        LOGGER.info(f"Loaded {len(self.identity_features_dict)} HE feature entries")
        
        # Dense cache for LSTM (processed)
        X = self.adata_processed.X
        if sparse.issparse(X):
            LOGGER.info("Converting adata_processed.X to dense array for inference...")
            self.rna_dense = np.asarray(X.todense(), dtype=np.float32)
        else:
            self.rna_dense = np.asarray(X, dtype=np.float32)
            
        self.max_neighbors_query = max(scconcept_num_neighbors, lstm_num_neighbors)
        self._build_spatial_neighbors()

    def _build_spatial_neighbors(self):
        # Same logic as training dataset
        coord_cols = self.spatial_coords
        coords = self.adata_original.obs[list(coord_cols)].values.astype(np.float32)
        nbrs = NearestNeighbors(n_neighbors=self.max_neighbors_query + 1, algorithm='ball_tree').fit(coords)
        distances, indices = nbrs.kneighbors(coords)
        
        self.neighbor_indices = []
        for i in range(len(indices)):
            curr_indices = indices[i]
            
            # Remove self first (it's usually index 0)
            # Result format: [self, n1, n2, ...]
            others = curr_indices[1:]
            final_neighbors = np.concatenate([[i], others])
            self.neighbor_indices.append(final_neighbors[:self.max_neighbors_query])

    def __len__(self) -> int:
        return self.adata_original.n_obs
        
    def _select_indices(self, counts: np.ndarray) -> np.ndarray:
        expressed = np.nonzero(counts > 0)[0]
        if expressed.size == 0:
            top = np.argsort(counts)[-self.max_genes:]
        else:
            order = np.argsort(counts[expressed])[::-1]
            top = expressed[order]
        return top[: self.max_genes]
        
    def _process_single_spot_tokens(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts = to_dense(self.adata_original.X[idx])
        indices = self._select_indices(counts)
        gene_ids = [self.resources.gene_ids[i] for i in indices]
        tokens = np.asarray(self.resources.tokenizer.encode(gene_ids), dtype=np.int64)
        values = counts[indices].astype(np.float32)
        valid_mask = tokens >= 0
        tokens = tokens[valid_mask]
        values = values[valid_mask]
        if tokens.size == 0:
            tokens = np.array([self.resources.pad_token_id], dtype=np.int64)
            values = np.array([0.0], dtype=np.float32)
        tokens = tokens[: self.max_genes]
        values = values[: self.max_genes]
        pad_len = self.max_genes - len(tokens)
        if pad_len > 0:
            tokens = np.pad(tokens, (0, pad_len), constant_values=self.resources.pad_token_id)
            values = np.pad(values, (0, pad_len), constant_values=0.0)
        mask = tokens == self.resources.pad_token_id
        return tokens, values, mask

    def _load_he_features(self, spot_name: str) -> torch.Tensor:
        """Load HE features for a given spot name from pt file (inference always uses identity)."""
        if spot_name not in self.identity_features_dict:
            raise KeyError(f"Spot {spot_name} not found in HE features dict")
        
        feat = self.identity_features_dict[spot_name]
        if isinstance(feat, torch.Tensor):
            return feat.clone()
        else:
            return torch.tensor(feat, dtype=torch.float32)

    def __getitem__(self, idx: int):
        all_neighbors = self.neighbor_indices[idx]
        
        # scConcept
        sc_indices = all_neighbors[:self.scconcept_num_neighbors]
        sc_tokens, sc_values, sc_masks = [], [], []
        sc_he_features = []  # 为每个scConcept spot加载各自的HE特征
        for spot_idx in sc_indices:
            t, v, m = self._process_single_spot_tokens(spot_idx)
            sc_tokens.append(t)
            sc_values.append(v)
            sc_masks.append(m)
            # 为每个spot加载各自的HE特征
            spot_name = self.adata_original.obs_names[spot_idx]
            he_feat = self._load_he_features(spot_name)
            sc_he_features.append(he_feat)
            
        # LSTM (use dense cache)
        lstm_indices = all_neighbors[:self.lstm_num_neighbors]
        lstm_rna = []
        for spot_idx in lstm_indices:
            expr = self.rna_dense[spot_idx]
            lstm_rna.append(expr)
        
        # Load HE features for center spot (用于HE branch)
        center_idx = all_neighbors[0]
        center_spot_name = self.adata_original.obs_names[center_idx]
        center_he_features = self._load_he_features(center_spot_name)
            
        return {
            "sc_tokens": torch.from_numpy(np.stack(sc_tokens)),
            "sc_values": torch.from_numpy(np.stack(sc_values)),
            "sc_mask": torch.from_numpy(np.stack(sc_masks).astype(np.bool_)),
            "sc_he_features": torch.stack(sc_he_features),  # 每个spot的HE特征: (sc_spots, he_feature_dim)
            "lstm_rna": torch.from_numpy(np.stack(lstm_rna).astype(np.float32)),
            "he_features": center_he_features,  # 中心spot的HE特征，用于HE branch
            "sc_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[sc_indices][list(self.spatial_coords)].values.astype(np.float32)
            )
        }


def _collate_common(batch: List[dict], include_proteins: bool = True) -> dict:
    """
    Common collate logic for both training and inference.
    
    Args:
        batch: List of sample dicts from dataset
        include_proteins: Whether to include protein targets (True for training, False for inference)
    
    Returns:
        Collated batch dict with padded tensors and validity masks
    """
    batch_size = len(batch)
    
    # Get dimensions from first item
    max_genes = batch[0]["sc_tokens"].shape[1]
    pad_token_id = 1 # TODO: avoid hardcoding
    n_hvg = batch[0]["lstm_rna"].shape[1]
    
    # Calculate max spots for padding
    sc_n_spots = [item["sc_tokens"].shape[0] for item in batch]
    lstm_n_spots = [item["lstm_rna"].shape[0] for item in batch]
    max_sc_spots = max(sc_n_spots)
    max_lstm_spots = max(lstm_n_spots)
    
    # Initialize lists for collation
    sc_tokens_list, sc_values_list, sc_masks_list, sc_coords_list = [], [], [], []
    sc_he_features_list = []  # 每个spot的HE特征
    lstm_rna_list = []
    he_features_list = []  # 中心spot的HE特征（用于HE branch）
    proteins_list = [] if include_proteins else None
    
    for item in batch:
        # --- scConcept padding ---
        curr_sc = item["sc_tokens"].shape[0]
        if curr_sc < max_sc_spots:
            pad = max_sc_spots - curr_sc
            sc_tokens = torch.cat([
                item["sc_tokens"], 
                torch.full((pad, max_genes), pad_token_id, dtype=item["sc_tokens"].dtype)
            ])
            sc_values = torch.cat([
                item["sc_values"], 
                torch.zeros((pad, max_genes), dtype=item["sc_values"].dtype)
            ])
            sc_mask = torch.cat([
                item["sc_mask"], 
                torch.ones((pad, max_genes), dtype=item["sc_mask"].dtype)
            ])
            sc_coords = torch.cat([
                item["sc_spatial_coords"], 
                torch.zeros((pad, 2), dtype=item["sc_spatial_coords"].dtype)
            ])
            # Padding for sc_he_features
            he_feat_dim = item["sc_he_features"].shape[-1]
            sc_he_features = torch.cat([
                item["sc_he_features"],
                torch.zeros((pad, he_feat_dim), dtype=item["sc_he_features"].dtype)
            ])
        else:
            sc_tokens = item["sc_tokens"]
            sc_values = item["sc_values"]
            sc_mask = item["sc_mask"]
            sc_coords = item["sc_spatial_coords"]
            sc_he_features = item["sc_he_features"]
            
        # --- LSTM padding ---
        curr_lstm = item["lstm_rna"].shape[0]
        if curr_lstm < max_lstm_spots:
            pad = max_lstm_spots - curr_lstm
            lstm_rna = torch.cat([
                item["lstm_rna"], 
                torch.zeros((pad, n_hvg), dtype=item["lstm_rna"].dtype)
            ])
        else:
            lstm_rna = item["lstm_rna"]
        
        # Append to lists
        sc_tokens_list.append(sc_tokens)
        sc_values_list.append(sc_values)
        sc_masks_list.append(sc_mask)
        sc_coords_list.append(sc_coords)
        sc_he_features_list.append(sc_he_features)
        lstm_rna_list.append(lstm_rna)
        he_features_list.append(item["he_features"])  # 中心spot的HE特征
        
        # 只有当 include_proteins=True 且样本确实有 proteins 键时才添加
        if include_proteins and "proteins" in item:
            proteins_list.append(item["proteins"])
    
    # Build validity masks for variable-length spots (only for scConcept)
    sc_spots_mask = torch.zeros((batch_size, max_sc_spots), dtype=torch.bool)
    for i, n in enumerate(sc_n_spots):
        sc_spots_mask[i, :n] = True
    
    # Build result dict
    result = {
        "sc_tokens": torch.stack(sc_tokens_list),
        "sc_values": torch.stack(sc_values_list),
        "sc_mask": torch.stack(sc_masks_list),
        "sc_spatial_coords": torch.stack(sc_coords_list),
        "sc_spots_mask": sc_spots_mask,
        "sc_he_features": torch.stack(sc_he_features_list),  # (batch_size, max_sc_spots, he_feature_dim)
        "lstm_rna": torch.stack(lstm_rna_list),
        "he_features": torch.stack(he_features_list),  # 中心spot的HE特征: (batch_size, he_feature_dim)
    }
    
    # 只有当有 proteins 数据时才添加到结果中
    if include_proteins and len(proteins_list) > 0:
        # 如果 proteins_list 的长度小于 batch_size，说明 batch 中混合了有监督和无监督样本
        # 我们需要创建一个完整的 proteins tensor
        if len(proteins_list) < batch_size:
            # 找到有监督样本的索引
            supervised_indices = []
            protein_idx = 0
            for i, item in enumerate(batch):
                if "proteins" in item:
                    supervised_indices.append((i, protein_idx))
                    protein_idx += 1
            
            # 创建完整的 proteins tensor
            first_protein = proteins_list[0]
            if isinstance(first_protein, torch.Tensor):
                protein_dim = first_protein.shape[0] if len(first_protein.shape) == 1 else first_protein.shape[-1]
                full_proteins = torch.zeros(
                    (batch_size, protein_dim),
                    dtype=first_protein.dtype,
                    device=first_protein.device
                )
            else:
                # 如果是 numpy array，转换为 tensor
                first_protein_tensor = torch.from_numpy(np.asarray(first_protein))
                protein_dim = first_protein_tensor.shape[0] if len(first_protein_tensor.shape) == 1 else first_protein_tensor.shape[-1]
                full_proteins = torch.zeros(
                    (batch_size, protein_dim),
                    dtype=first_protein_tensor.dtype
                )
            
            # 填充有监督样本的 proteins
            # 确保所有 proteins 都是 tensor
            proteins_tensors = []
            for p in proteins_list:
                if isinstance(p, torch.Tensor):
                    proteins_tensors.append(p)
                else:
                    proteins_tensors.append(torch.from_numpy(np.asarray(p)))
            
            stacked_proteins = torch.stack(proteins_tensors)
            for batch_idx, protein_idx in supervised_indices:
                full_proteins[batch_idx] = stacked_proteins[protein_idx]
            
            result["proteins"] = full_proteins
        else:
            result["proteins"] = torch.stack(proteins_list)
        
    return result


def collate_batch(batch: List[dict]) -> dict:
    """Collate function for training (handles both supervised and unsupervised samples)."""
    # 检查 batch 中是否有无监督样本
    # 如果 batch 中混合了有监督和无监督样本，我们需要分别处理
    has_unsupervised = any(item.get("is_unsupervised", False) for item in batch)
    all_unsupervised = all(item.get("is_unsupervised", False) for item in batch)
    has_supervised = any(not item.get("is_unsupervised", False) for item in batch)
    
    # 如果 batch 中有有监督样本，就需要包含 proteins（即使混合了无监督样本）
    # 只有当所有样本都是无监督的时，才不包含 proteins
    include_proteins = has_supervised
    
    result = _collate_common(batch, include_proteins=include_proteins)
    
    # 添加无监督标志（如果 batch 中有无监督样本）
    if has_unsupervised:
        # 创建一个 mask 来标识哪些样本是无监督的
        is_unsupervised_mask = torch.tensor(
            [item.get("is_unsupervised", False) for item in batch],
            dtype=torch.bool
        )
        result["is_unsupervised"] = is_unsupervised_mask
    else:
        result["is_unsupervised"] = torch.zeros(len(batch), dtype=torch.bool)
    
    return result


def collate_infer(batch: List[dict]) -> dict:
    """Collate function for inference (no protein targets)."""
    return _collate_common(batch, include_proteins=False)


# ---------------------------------------------------------------------------
# LR Scheduler
# ---------------------------------------------------------------------------

class WarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        max_lr: float,
        min_lr: float = 0.0,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        super().__init__(optimizer)
    
    def get_lr(self):
        lrs = []
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            scale = base_lr / self.max_lr if self.max_lr > 0 else 1.0
            if self.last_epoch < self.warmup_steps:
                lr = base_lr * ((self.last_epoch + 1) / self.warmup_steps)
            else:
                progress = (self.last_epoch - self.warmup_steps) / (self.max_steps - self.warmup_steps)
                max_group_lr = base_lr
                min_group_lr = self.min_lr * scale
                lr = min_group_lr + (max_group_lr - min_group_lr) * 0.5 * (1 + np.cos(np.pi * progress))
            lrs.append(lr)
        return lrs


# ---------------------------------------------------------------------------
# EMA Callback
# ---------------------------------------------------------------------------

class EMACallback(Callback):
    def __init__(self, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.ema_model = None
        self.best_ema_scc = None

    @torch.no_grad()
    def on_train_start(self, trainer, pl_module):
        self.ema_model = copy.deepcopy(pl_module)
        self.ema_model.to(pl_module.device)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def on_after_backward(self, trainer, pl_module):
        if self.ema_model is None: return
        for ema_p, model_p in zip(self.ema_model.parameters(), pl_module.parameters()):
            ema_p.lerp_(model_p.data, 1.0 - self.decay)

    # 删除 on_validation_batch_end，改为在 epoch_end 一次性计算
    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        if self.ema_model is None: return
        
        device = pl_module.device
        self.ema_model.eval()
        
        ema_preds, ema_targets = [], []
        val_loader = trainer.val_dataloaders
        if isinstance(val_loader, list):
            val_loader = val_loader[0]
        
        for batch in val_loader:
            sc_tokens = batch["sc_tokens"].to(device)
            sc_values = batch["sc_values"].to(device)
            sc_mask = batch["sc_mask"].to(device)
            sc_spots_mask = batch.get("sc_spots_mask")
            if sc_spots_mask is not None: sc_spots_mask = sc_spots_mask.to(device)
            sc_he_features = batch["sc_he_features"].to(device)  # 每个spot的HE特征
            
            lstm_rna = batch["lstm_rna"].to(device)
            
            he_features = batch["he_features"].to(device)  # 中心spot的HE特征
            targets = batch["proteins"].to(device)

            with torch.autocast(device_type=device.type):
                preds = self.ema_model(sc_tokens, sc_values, sc_mask, sc_spots_mask, lstm_rna, sc_he_features, he_features)
            
            ema_preds.append(preds.float().view(preds.size(0), -1).cpu())
            ema_targets.append(targets.view(targets.size(0), -1).cpu())
        
        preds = torch.cat(ema_preds, dim=0).numpy()
        targets = torch.cat(ema_targets, dim=0).numpy()
        
        # 计算每个蛋白质的 Spearman 相关系数
        from scipy.stats import spearmanr
        sccs_ema = []
        for i in range(preds.shape[1]):
            if np.std(targets[:, i]) < 1e-8 or np.std(preds[:, i]) < 1e-8:
                sccs_ema.append(np.nan)
                continue
            scc, _ = spearmanr(preds[:, i], targets[:, i])
            pl_module.log(f"val/sccs_ema_{pl_module.protein_columns[i]}", scc, prog_bar=False, sync_dist=False)
            sccs_ema.append(scc)
        
        protein_sccs_ema = np.array(sccs_ema)
        scc_mean_ema = np.nanmean(protein_sccs_ema)
        
        pl_module.log("val/spearman_ema", scc_mean_ema, prog_bar=True, sync_dist=False)
        
        # 取 top-10 蛋白质的平均相关系数
        topk = min(10, len(protein_sccs_ema))
        topk_idx = np.argsort(protein_sccs_ema)[-topk:]
        topk_mean_ema = np.nanmean(protein_sccs_ema[topk_idx])
        pl_module.log("val/spearman_top10_ema", topk_mean_ema, prog_bar=False, sync_dist=False)

        if (self.best_ema_scc is None) or (scc_mean_ema > self.best_ema_scc):
            self.best_ema_scc = float(scc_mean_ema)
            pl_module.best_ema_state_dict = {
                k: v.detach().cpu().clone() for k, v in self.ema_model.state_dict().items()
            }
        pl_module.ema_state_dict = {
            k: v.detach().cpu().clone() for k, v in self.ema_model.state_dict().items()
        }


# ---------------------------------------------------------------------------
# LSTM Branch Model
# ---------------------------------------------------------------------------

class LSTMBranch(nn.Module):
    def __init__(
        self,
        num_genes: int,
        d_model: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = 'LSTM',
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.dropout = dropout
        self.rnn_type = rnn_type
        
        self.gene_encoder = nn.Linear(num_genes, self.d_model)
        
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=False
            )
        elif rnn_type == 'BiLSTM':
            self.rnn = nn.LSTM(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=True
            )
        elif rnn_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=False
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")
        
        self.init_weights()
    
    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, rna_expr: torch.Tensor) -> torch.Tensor:
        encoded_features = self.gene_encoder(rna_expr)
        
        if isinstance(self.rnn, nn.LSTM):
            rnn_output, _ = self.rnn(encoded_features)
        else:
            rnn_output, _ = self.rnn(encoded_features)
        
        if self.rnn_type == 'BiLSTM':
            final_features = rnn_output[:, -1, :]
            if final_features.shape[-1] != self.d_model:
                final_features = (final_features[:, :self.d_model] + final_features[:, self.d_model:]) / 2
        else:
            final_features = rnn_output[:, -1, :]
            
        return final_features


# ---------------------------------------------------------------------------
# Lightning module for Triple Branch
# ---------------------------------------------------------------------------

def _compute_triple_branch_alignment_loss(
    f1: torch.Tensor,  # scConcept features: (batch_size, d_model)
    f2: torch.Tensor,  # LSTM features: (batch_size, d_model)
    f3: torch.Tensor,  # HE branch features: (batch_size, d_model)
    loss_type: str = "infonce",  # "infonce" or "mse"
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    计算三分支对齐损失，使f1、f2、f3的投影表示互相靠近。
    
    Args:
        f1: scConcept分支特征 (batch_size, d_model)
        f2: LSTM分支特征 (batch_size, d_model)
        f3: HE分支特征 (batch_size, d_model)
        loss_type: 损失类型，"infonce" 或 "mse"
        temperature: InfoNCE的温度参数
    
    Returns:
        对齐损失标量
    """
    if loss_type == "infonce":
        # InfoNCE损失：每个样本的f1、f2、f3应该互相靠近
        batch_size = f1.shape[0]
        
        # 归一化特征
        f1_norm = F.normalize(f1, p=2, dim=1)
        f2_norm = F.normalize(f2, p=2, dim=1)
        f3_norm = F.normalize(f3, p=2, dim=1)
        
        # f1-f2对比
        sim_12 = torch.matmul(f1_norm, f2_norm.t()) / temperature  # (batch_size, batch_size)
        labels = torch.arange(batch_size, device=f1.device)
        loss_12 = F.cross_entropy(sim_12, labels)
        
        # f1-f3对比
        sim_13 = torch.matmul(f1_norm, f3_norm.t()) / temperature
        loss_13 = F.cross_entropy(sim_13, labels)
        
        # f2-f3对比
        sim_23 = torch.matmul(f2_norm, f3_norm.t()) / temperature
        loss_23 = F.cross_entropy(sim_23, labels)
        
        # 平均三个对比损失
        total_loss = (loss_12 + loss_13 + loss_23) / 3.0
        
    elif loss_type == "mse":
        # MSE对齐损失：直接最小化f1、f2、f3之间的距离
        f1_norm = F.normalize(f1, p=2, dim=1)
        f2_norm = F.normalize(f2, p=2, dim=1)
        f3_norm = F.normalize(f3, p=2, dim=1)
        
        # 计算两两之间的MSE
        loss_12 = F.mse_loss(f1_norm, f2_norm)
        loss_13 = F.mse_loss(f1_norm, f3_norm)
        loss_23 = F.mse_loss(f2_norm, f3_norm)
        
        # 平均三个MSE损失
        total_loss = (loss_12 + loss_13 + loss_23) / 3.0
        
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    
    return total_loss


class ProteinTripleBranchModule(L.LightningModule):
    def __init__(
        self,
        base_model: nn.Module,  # scConcept model
        protein_dim: int,
        protein_columns: Sequence[str],
        num_hvg: int,  # For LSTM branch
        lr: float,
        weight_decay: float,
        max_steps: int = 5000,
        base_lr_scale: float = 0.1,
        aggregation_method: str = "mean",
        # LSTM params
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.2,
        lstm_type: str = "LSTM",
        # HE Features params
        he_feature_dim: int = 768,  # uni_v2特征维度
        # Triple branch alignment
        use_triple_alignment: bool = False,
        alignment_loss_type: str = "infonce",  # "infonce" or "mse"
        alignment_loss_weight: float = 0.1,
        alignment_temperature: float = 0.07,
        alignment_proj_dim: int = 256,  # 投影后的维度
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["base_model"])

        self.base_model = base_model
        self.protein_dim = protein_dim
        self.protein_columns = protein_columns
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_steps = max_steps
        self.base_lr_scale = base_lr_scale
        self.aggregation_method = aggregation_method
        
        # 对齐损失参数
        self.use_triple_alignment = use_triple_alignment
        self.alignment_loss_type = alignment_loss_type
        self.alignment_loss_weight = alignment_loss_weight
        self.alignment_temperature = alignment_temperature
        
        dim_model = getattr(self.base_model, "dim_model") # 512
        
        # LSTM Branch
        self.lstm_branch = LSTMBranch(
            num_genes=num_hvg,
            d_model=dim_model,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout,
            rnn_type=lstm_type,
        )
        
        # HE Features Branch - 独立的HE分支，处理中心spot的HE feature → f3
        self.he_branch = nn.Sequential(
            nn.Linear(he_feature_dim, dim_model * 2),
            nn.LayerNorm(dim_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim_model * 2, dim_model),
            nn.LayerNorm(dim_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        
        # HE Features投影层（用于在scConcept中插入HE token）
        self.he_feature_projection = nn.Linear(he_feature_dim, dim_model)
        
        # Fusion layer - 融合f1、f2、f3三个特征
        self.fusion_layer = nn.Sequential(
            nn.Linear(dim_model * 3, dim_model),  # f1 + f2 + f3
            nn.LayerNorm(dim_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        
        # 三分支对齐投影层：将f1、f2、f3投影到同一空间用于对齐损失
        if self.use_triple_alignment:
            self.alignment_proj_f1 = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )
            self.alignment_proj_f2 = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )
            self.alignment_proj_f3 = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )
        
        # Attention Aggregation (Optional for scConcept)
        if aggregation_method == "attention":
            self.spot_attention = nn.MultiheadAttention(
                embed_dim=dim_model,
                num_heads=8,
                batch_first=True
            )
            
        # Protein Head
        self.protein_head = nn.Sequential(
            nn.LayerNorm(dim_model),
            nn.Dropout(0.1),
            nn.Linear(dim_model, dim_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim_model * 2, dim_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim_model, protein_dim),
        )
        
        self.loss_fn = nn.MSELoss()
        self.validation_preds = []
        self.validation_targets = []

    def forward(
        self, 
        sc_tokens: torch.Tensor, 
        sc_values: torch.Tensor, 
        sc_mask: torch.Tensor, 
        sc_spots_mask: torch.Tensor,
        lstm_rna: torch.Tensor,
        sc_he_features: torch.Tensor,  # 每个spot的HE特征: (batch_size, num_sc_spots, he_feature_dim)
        he_features: torch.Tensor,  # 中心spot的HE特征，用于HE branch: (batch_size, he_feature_dim)
        return_branch_features: bool = False,  # 是否返回f1、f2、f3用于对齐损失
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        # 1. scConcept Branch with HE feature as token
        batch_size, num_sc_spots, max_genes = sc_tokens.shape
        tokens_flat = sc_tokens.view(-1, max_genes)  # (batch_size * num_sc_spots, max_genes)
        values_flat = sc_values.view(-1, max_genes)
        
        # 使用每个spot各自的HE特征，而不是扩展中心spot的特征
        # sc_he_features: (batch_size, num_sc_spots, he_feature_dim)
        he_features_flat = sc_he_features.view(-1, sc_he_features.shape[-1])  # (batch_size * num_sc_spots, he_feature_dim)
        
        batch_flat = {"tokens": tokens_flat, "values": values_flat}
        batch_flat = self.base_model.add_cls_token(batch_flat)
        # After add_cls_token: tokens shape is (batch_size * num_sc_spots, max_genes + 1)
        # Sequence: [CLS, GENE1, GENE2, ..., GENE_N, PAD, ...]
        
        # Insert HE feature token after CLS token (at position 1)
        # We'll use a special token ID to mark HE feature position, which will be replaced in _encode
        # Use CLS token ID as placeholder (will be replaced with HE embedding in _encode)
        he_token_id = self.base_model.CLS_TOKEN_ID  # Placeholder, will be replaced in _encode
        he_value = self.base_model.CLS_VALUE  # Placeholder
        
        # Insert HE token at position 1 (after CLS at position 0)
        tokens_with_he = torch.cat([
            batch_flat["tokens"][:, 0:1],  # CLS token
            torch.full((batch_flat["tokens"].shape[0], 1), he_token_id, 
                      dtype=batch_flat["tokens"].dtype, device=batch_flat["tokens"].device),  # HE token placeholder
            batch_flat["tokens"][:, 1:],  # Rest of tokens
        ], dim=1)
        
        values_with_he = torch.cat([
            batch_flat["values"][:, 0:1],  # CLS value
            torch.full((batch_flat["values"].shape[0], 1), he_value,
                      dtype=batch_flat["values"].dtype, device=batch_flat["values"].device),  # HE value placeholder
            batch_flat["values"][:, 1:],  # Rest of values
        ], dim=1)
        
        # Store HE features and projection layer in base_model for use in _encode
        # This allows _encode to access them during encoding
        self.base_model._he_features_for_encode = he_features_flat  # (batch_size * num_sc_spots, he_feature_dim)
        self.base_model._he_feature_projection = self.he_feature_projection
        
        padding_mask = tokens_with_he == self.base_model.PAD_TOKEN_ID
        # HE token at position 1 should not be masked
        padding_mask[:, 1] = False
        
        _, _, cell_embs_flat = self.base_model(
            tokens_with_he,
            values_with_he,
            src_key_padding_mask=padding_mask,
        )
        
        # Clean up temporary attributes
        if hasattr(self.base_model, '_he_features_for_encode'):
            delattr(self.base_model, '_he_features_for_encode')
        if hasattr(self.base_model, '_he_feature_projection'):
            delattr(self.base_model, '_he_feature_projection')
        cell_embs = cell_embs_flat.view(batch_size, num_sc_spots, -1)
        
        if sc_spots_mask is not None:
            cell_embs = cell_embs * sc_spots_mask.unsqueeze(-1).float()
            
        # Aggregation → f1
        if self.aggregation_method == "mean":
            if sc_spots_mask is not None:
                div = sc_spots_mask.sum(dim=1, keepdim=True).float() + 1e-8
                f1 = cell_embs.sum(dim=1) / div
            else:
                f1 = cell_embs.mean(dim=1)
        elif self.aggregation_method == "max":
            f1 = cell_embs.max(dim=1)[0]
        elif self.aggregation_method == "attention":
            query = cell_embs[:, 0:1, :]
            key_value = cell_embs
            attn_mask = ~sc_spots_mask if sc_spots_mask is not None else None
            f1, _ = self.spot_attention(query, key_value, key_value, key_padding_mask=attn_mask)
            f1 = f1.squeeze(1)  # [batch_size, dim_model]
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation_method}")
            
        # 2. LSTM Branch → f2
        f2 = self.lstm_branch(lstm_rna)  # [batch_size, dim_model]
        
        # 3. HE Branch → f3 (独立处理中心spot的HE feature)
        f3 = self.he_branch(he_features)  # [batch_size, dim_model]
        
        # 4. Fusion: 融合f1、f2、f3三个特征
        combined = torch.cat([f1, f2, f3], dim=-1)  # [batch_size, dim_model * 3]
        fused = self.fusion_layer(combined)  # [batch_size, dim_model]
        
        protein_pred = self.protein_head(fused)
        
        if return_branch_features:
            return protein_pred, f1, f2, f3
        
        return protein_pred

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        # 检查是否为无监督样本（可能是 tensor mask 或 bool）
        is_unsupervised_mask = batch.get("is_unsupervised", None)
        if is_unsupervised_mask is None:
            is_unsupervised_mask = torch.zeros(batch["sc_tokens"].shape[0], dtype=torch.bool, device=batch["sc_tokens"].device)
        elif isinstance(is_unsupervised_mask, bool):
            is_unsupervised_mask = torch.tensor([is_unsupervised_mask] * batch["sc_tokens"].shape[0], dtype=torch.bool, device=batch["sc_tokens"].device)
        else:
            # 已经是 tensor
            is_unsupervised_mask = is_unsupervised_mask.to(batch["sc_tokens"].device)
        
        has_unsupervised = is_unsupervised_mask.any().item()
        all_unsupervised = is_unsupervised_mask.all().item()
        
        sc_tokens = batch["sc_tokens"]
        sc_values = batch["sc_values"]
        sc_mask = batch["sc_mask"]
        sc_spots_mask = batch.get("sc_spots_mask")
        sc_he_features = batch["sc_he_features"]  # 每个spot的HE特征
        lstm_rna = batch["lstm_rna"]
        he_features = batch["he_features"]  # 中心spot的HE特征（用于HE branch）
        
        # 无监督样本没有 targets
        # _collate_common 已经确保 targets 的长度等于 batch_size（无监督样本的位置填充为零）
        targets = batch.get("proteins", None)

        # Forward pass with branch features extraction
        # 对于无监督样本，总是提取分支特征用于对齐损失
        if self.use_triple_alignment or has_unsupervised:
            preds, f1, f2, f3 = self(
                sc_tokens, sc_values, sc_mask, sc_spots_mask, 
                lstm_rna, sc_he_features, he_features,
                return_branch_features=True
            )
        else:
            preds = self(sc_tokens, sc_values, sc_mask, sc_spots_mask, 
                        lstm_rna, sc_he_features, he_features)
            f1, f2, f3 = None, None, None
        
        # 根据是否为无监督样本选择不同的损失
        if all_unsupervised:
            # 无监督损失：使用三分支对齐损失
            if f1 is None or f2 is None or f3 is None:
                # 如果没有启用对齐，则强制提取特征
                _, f1, f2, f3 = self(
                    sc_tokens, sc_values, sc_mask, sc_spots_mask, 
                    lstm_rna, sc_he_features, he_features,
                    return_branch_features=True
                )
            
            # 投影f1、f2、f3到同一空间
            if self.use_triple_alignment:
                f1_proj = self.alignment_proj_f1(f1)
                f2_proj = self.alignment_proj_f2(f2)
                f3_proj = self.alignment_proj_f3(f3)
            else:
                # 如果没有对齐投影层，直接使用特征
                f1_proj = F.normalize(f1, p=2, dim=1)
                f2_proj = F.normalize(f2, p=2, dim=1)
                f3_proj = F.normalize(f3, p=2, dim=1)
            
            # 计算对齐损失
            alignment_loss = _compute_triple_branch_alignment_loss(
                f1_proj, f2_proj, f3_proj,
                loss_type=self.alignment_loss_type if self.use_triple_alignment else "infonce",
                temperature=self.alignment_temperature,
            )
            
            total_loss = self.alignment_loss_weight * alignment_loss
            
            if stage == "train":
                self.log(f"{stage}/unsupervised_alignment_loss", alignment_loss, prog_bar=True)
            
            return total_loss
        elif has_unsupervised:
            # 混合 batch：分别计算有监督和无监督损失
            supervised_mask = ~is_unsupervised_mask
            unsupervised_mask = is_unsupervised_mask
            
            total_loss = torch.tensor(0.0, device=sc_tokens.device, requires_grad=True)
            
            # 有监督样本的损失
            if supervised_mask.any() and targets is not None:
                supervised_indices = torch.where(supervised_mask)[0]
                supervised_preds = preds[supervised_indices]
                supervised_targets = targets[supervised_indices]
                
                mse_loss = self.loss_fn(supervised_preds, supervised_targets)
                supervised_loss = mse_loss
                
                # 添加三分支对齐损失（如果有监督样本）
                alignment_loss_sup = None
                if self.use_triple_alignment and f1 is not None and f2 is not None and f3 is not None:
                    f1_sup = f1[supervised_indices]
                    f2_sup = f2[supervised_indices]
                    f3_sup = f3[supervised_indices]
                    f1_proj_sup = self.alignment_proj_f1(f1_sup)
                    f2_proj_sup = self.alignment_proj_f2(f2_sup)
                    f3_proj_sup = self.alignment_proj_f3(f3_sup)
                    
                    alignment_loss_sup = _compute_triple_branch_alignment_loss(
                        f1_proj_sup, f2_proj_sup, f3_proj_sup,
                        loss_type=self.alignment_loss_type,
                        temperature=self.alignment_temperature,
                    )
                    supervised_loss = supervised_loss + self.alignment_loss_weight * alignment_loss_sup
                
                total_loss = total_loss + supervised_loss * (supervised_mask.sum().float() / len(supervised_mask))
                
                if stage == "train":
                    preds_np = supervised_preds.detach().cpu().float().numpy()
                    targets_np = supervised_targets.detach().cpu().float().numpy()
                    sccs = []
                    for i in range(targets_np.shape[1]):
                        if np.std(targets_np[:, i]) < 1e-8 or np.std(preds_np[:, i]) < 1e-8:
                            sccs.append(np.nan)
                        else:
                            scc, _ = spearmanr(preds_np[:, i], targets_np[:, i])
                            sccs.append(scc)
                    mean_scc = np.nanmean(sccs)
                    
                    self.log(f"{stage}/mse", mse_loss, prog_bar=True)
                    self.log(f"{stage}/spearman", mean_scc, prog_bar=True)
                    if alignment_loss_sup is not None:
                        self.log(f"{stage}/alignment_loss", alignment_loss_sup, prog_bar=False)
                        
                elif stage == "val":
                    self.validation_preds.append(supervised_preds.detach().cpu())
                    self.validation_targets.append(supervised_targets.detach().cpu())
                    self.log(f"{stage}/mse", mse_loss, prog_bar=True)
                    if alignment_loss_sup is not None:
                        self.log(f"{stage}/alignment_loss", alignment_loss_sup, prog_bar=False)
            
            # 无监督样本的损失
            if unsupervised_mask.any():
                unsupervised_indices = torch.where(unsupervised_mask)[0]
                f1_unsup = f1[unsupervised_indices]
                f2_unsup = f2[unsupervised_indices]
                f3_unsup = f3[unsupervised_indices]
                
                # 投影f1、f2、f3到同一空间
                if self.use_triple_alignment:
                    f1_proj_unsup = self.alignment_proj_f1(f1_unsup)
                    f2_proj_unsup = self.alignment_proj_f2(f2_unsup)
                    f3_proj_unsup = self.alignment_proj_f3(f3_unsup)
                else:
                    f1_proj_unsup = F.normalize(f1_unsup, p=2, dim=1)
                    f2_proj_unsup = F.normalize(f2_unsup, p=2, dim=1)
                    f3_proj_unsup = F.normalize(f3_unsup, p=2, dim=1)
                
                # 计算对齐损失
                alignment_loss_unsup = _compute_triple_branch_alignment_loss(
                    f1_proj_unsup, f2_proj_unsup, f3_proj_unsup,
                    loss_type=self.alignment_loss_type if self.use_triple_alignment else "infonce",
                    temperature=self.alignment_temperature,
                )
                
                unsupervised_loss = self.alignment_loss_weight * alignment_loss_unsup
                total_loss = total_loss + unsupervised_loss * (unsupervised_mask.sum().float() / len(unsupervised_mask))
                
                if stage == "train":
                    self.log(f"{stage}/unsupervised_alignment_loss", alignment_loss_unsup, prog_bar=True)
            
            return total_loss
        else:
            # 全部是有监督样本
            mse_loss = self.loss_fn(preds, targets)
            total_loss = mse_loss
            
            # 添加三分支对齐损失
            alignment_loss = None
            if self.use_triple_alignment and f1 is not None and f2 is not None and f3 is not None:
                f1_proj = self.alignment_proj_f1(f1)
                f2_proj = self.alignment_proj_f2(f2)
                f3_proj = self.alignment_proj_f3(f3)
                
                alignment_loss = _compute_triple_branch_alignment_loss(
                    f1_proj, f2_proj, f3_proj,
                    loss_type=self.alignment_loss_type,
                    temperature=self.alignment_temperature,
                )
                
                total_loss = total_loss + self.alignment_loss_weight * alignment_loss
            
            if stage == "train":
                preds_np = preds.detach().cpu().float().numpy()
                targets_np = targets.detach().cpu().float().numpy()
                sccs = []
                for i in range(targets_np.shape[1]):
                    if np.std(targets_np[:, i]) < 1e-8 or np.std(preds_np[:, i]) < 1e-8:
                        sccs.append(np.nan)
                    else:
                        scc, _ = spearmanr(preds_np[:, i], targets_np[:, i])
                        sccs.append(scc)
                mean_scc = np.nanmean(sccs)
                
                self.log(f"{stage}/mse", mse_loss, prog_bar=True)
                self.log(f"{stage}/spearman", mean_scc, prog_bar=True)
                if alignment_loss is not None:
                    self.log(f"{stage}/alignment_loss", alignment_loss, prog_bar=False)
                    
            elif stage == "val":
                self.validation_preds.append(preds.detach().cpu())
                self.validation_targets.append(targets.detach().cpu())
                self.log(f"{stage}/mse", mse_loss, prog_bar=True)
                if alignment_loss is not None:
                    self.log(f"{stage}/alignment_loss", alignment_loss, prog_bar=False)
            
            return total_loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def on_validation_epoch_start(self):
        self.validation_preds.clear()
        self.validation_targets.clear()

    def on_validation_epoch_end(self):
        if len(self.validation_preds) == 0: return
        preds = torch.cat(self.validation_preds, dim=0)
        targets = torch.cat(self.validation_targets, dim=0)
        
        preds_np = preds.float().numpy()
        targets_np = targets.float().numpy()
        
        sccs = []
        for i in range(targets_np.shape[1]):
            if np.std(targets_np[:, i]) < 1e-8 or np.std(preds_np[:, i]) < 1e-8:
                sccs.append(np.nan)
                continue
            scc, _ = spearmanr(preds_np[:, i], targets_np[:, i])
            sccs.append(scc)
        protein_sccs = np.array(sccs)
        
        sccs_dict = {f"val/sccs_{self.protein_columns[i]}": v for i, v in enumerate(protein_sccs) if np.isfinite(v)}
        self.log_dict(sccs_dict, prog_bar=False)

        scc_mean = np.nanmean(protein_sccs)
        self.log("val/spearman", scc_mean, prog_bar=True)
        
        top10_idx = np.argsort(protein_sccs)[-min(10, len(protein_sccs)):]
        top10_mean = np.nanmean(protein_sccs[top10_idx])
        self.log("val/spearman_top10", top10_mean, prog_bar=True)
        
        self.validation_preds.clear()
        self.validation_targets.clear()

    def configure_optimizers(self):
        params_base = [p for p in self.base_model.parameters() if p.requires_grad]
        params_lstm = [p for p in self.lstm_branch.parameters() if p.requires_grad]
        params_he_proj = [p for p in self.he_feature_projection.parameters() if p.requires_grad]
        params_he_branch = [p for p in self.he_branch.parameters() if p.requires_grad]
        params_fusion = [p for p in self.fusion_layer.parameters() if p.requires_grad]
        params_head = [p for p in self.protein_head.parameters() if p.requires_grad]
        
        groups = [
            {"params": params_base, "lr": self.lr * self.base_lr_scale, "weight_decay": self.weight_decay},
            {"params": params_lstm, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": params_he_proj, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": params_he_branch, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": params_fusion, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": params_head, "lr": self.lr, "weight_decay": self.weight_decay},
        ]
        
        # 添加对齐投影层的参数
        if self.use_triple_alignment:
            params_align_f1 = [p for p in self.alignment_proj_f1.parameters() if p.requires_grad]
            params_align_f2 = [p for p in self.alignment_proj_f2.parameters() if p.requires_grad]
            params_align_f3 = [p for p in self.alignment_proj_f3.parameters() if p.requires_grad]
            groups.extend([
                {"params": params_align_f1, "lr": self.lr, "weight_decay": self.weight_decay},
                {"params": params_align_f2, "lr": self.lr, "weight_decay": self.weight_decay},
                {"params": params_align_f3, "lr": self.lr, "weight_decay": self.weight_decay},
            ])
        
        optimizer = torch.optim.AdamW(groups)
        scheduler = WarmupCosineAnnealingLR(
            optimizer, warmup_steps=2000, max_steps=self.max_steps, max_lr=self.lr
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        preds = self(
            batch["sc_tokens"], batch["sc_values"], batch["sc_mask"], batch.get("sc_spots_mask"),
            batch["lstm_rna"], batch["sc_he_features"], batch["he_features"]
        )
        return preds.detach().cpu()
        
    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        checkpoint["ema_state_dict"] = getattr(self, "ema_state_dict", None)
        checkpoint["best_ema_state_dict"] = getattr(self, "best_ema_state_dict", None)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        self.ema_state_dict = checkpoint.get("ema_state_dict", None)
        self.best_ema_state_dict = checkpoint.get("best_ema_state_dict", None)


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def build_resources(concept: scConcept, adata: sc.AnnData) -> TokenizerResources:
    gene_ids = adata.var["gene_ids"].astype(str).tolist()
    tokenizer = concept.tokenizer
    pad_token_id = tokenizer.gene_mapping['<pad>']
    cls_token_id = tokenizer.gene_mapping['<cls>']
    return TokenizerResources(tokenizer, pad_token_id, cls_token_id, gene_ids)


def create_dataloaders(train_dataset, val_dataset, batch_size, num_workers):
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, 
        pin_memory=True, collate_fn=collate_batch
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, 
        pin_memory=True, collate_fn=collate_batch
    )
    return train_loader, val_loader


def run_inference_to_csv(
    module: "ProteinTripleBranchModule",
    adata_original: sc.AnnData,
    adata_processed: sc.AnnData,
    resources: TokenizerResources,
    protein_columns: Sequence[str],
    max_genes: int,
    batch_size: int,
    num_workers: int,
    meta_columns: Sequence[str],
    output_csv: Path,
    scconcept_num_neighbors: int,
    lstm_num_neighbors: int,
    spatial_coords: Tuple[str, str],
    he_features_paths: Optional[List[Path]] = None,  # 改为多个路径
) -> None:
    dataset = InferenceTripleBranchDataset(
        adata_original, adata_processed, resources, max_genes,
        scconcept_num_neighbors=scconcept_num_neighbors,
        lstm_num_neighbors=lstm_num_neighbors,
        spatial_coords=spatial_coords,
        he_features_paths=he_features_paths  # 改为多个路径
    )
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_infer
    )
    
    device = next(module.parameters()).device
    module.eval()
    
    preds = []
    with torch.no_grad(), torch.autocast(device_type=device.type):
        for batch in tqdm(dataloader, desc="Inference"):
            # Move to device
            sc_tokens = batch["sc_tokens"].to(device)
            sc_values = batch["sc_values"].to(device)
            sc_mask = batch["sc_mask"].to(device)
            sc_spots_mask = batch.get("sc_spots_mask", None)
            if sc_spots_mask is not None: sc_spots_mask = sc_spots_mask.to(device)
            
            sc_he_features = batch["sc_he_features"].to(device)  # 每个spot的HE特征
            
            lstm_rna = batch["lstm_rna"].to(device)
            
            he_features = batch["he_features"].to(device)  # 中心spot的HE特征
            
            p = module(sc_tokens, sc_values, sc_mask, sc_spots_mask, lstm_rna, sc_he_features, he_features)
            preds.append(p.cpu())
            
    predictions = torch.cat(preds, dim=0).float().numpy()
    pred_df = pd.DataFrame(predictions, index=adata_original.obs_names, columns=protein_columns)
    
    meta_df = pd.DataFrame(index=adata_original.obs_names)
    for col in meta_columns:
        if col == "barcode" and col not in adata_original.obs.columns:
            meta_df[col] = adata_original.obs_names
        elif col in adata_original.obs.columns:
            meta_df[col] = adata_original.obs[col].to_numpy()
        else:
            meta_df[col] = np.nan
            
    result_df = pd.concat([meta_df, pred_df], axis=1)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    LOGGER.info("Saved predictions to %s", output_csv)


def save_full_model(module: "ProteinTripleBranchModule", save_dir: Path, best_checkpoint_path: Optional[Path] = None) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    model_state = {
        "base_model": module.base_model.state_dict(),
        "lstm_branch": module.lstm_branch.state_dict(),
        "he_feature_projection": module.he_feature_projection.state_dict(),
        "he_branch": module.he_branch.state_dict(),  # 新增
        "fusion_layer": module.fusion_layer.state_dict(),
        "protein_head": module.protein_head.state_dict(),
        "best_ema_state_dict": getattr(module, "best_ema_state_dict", None),
    }
    
    # 添加对齐投影层
    if module.use_triple_alignment:
        model_state.update({
            "alignment_proj_f1": module.alignment_proj_f1.state_dict(),
            "alignment_proj_f2": module.alignment_proj_f2.state_dict(),
            "alignment_proj_f3": module.alignment_proj_f3.state_dict(),
        })
    
    if best_checkpoint_path and Path(best_checkpoint_path).exists():
        try:
            best_module = ProteinTripleBranchModule.load_from_checkpoint(best_checkpoint_path, base_model=module.base_model)
            model_state["best_val_spearman_state_dict"] = {
                "base_model": best_module.base_model.state_dict(),
                "lstm_branch": best_module.lstm_branch.state_dict(),
                "he_feature_projection": best_module.he_feature_projection.state_dict(),
                "he_branch": best_module.he_branch.state_dict(),  # 新增
                "fusion_layer": best_module.fusion_layer.state_dict(),
                "protein_head": best_module.protein_head.state_dict(),
            }
        except Exception as e:
            LOGGER.warning(f"Failed to load best checkpoint state: {e}")
            
    checkpoint_path = save_dir / "full_model.ckpt"
    torch.save(model_state, checkpoint_path)
    LOGGER.info("Saved full fine-tuned model to %s", checkpoint_path)


def train_and_predict(args: argparse.Namespace) -> None:
    wandb_logger = None
    if args.wandb:
        wandb_logger = WandbLogger(
            project=args.wandb_project, name=args.wandb_run_name, tags=args.wandb_tags, log_model=False
        )
        output_dir = (Path("lightning_logs") / wandb_logger.experiment.id).resolve()
        ensure_dir(output_dir)
    else:
        output_dir = ensure_dir(Path(args.output_dir).expanduser().resolve())
    
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    model_dir = ensure_dir(output_dir / "full_finetuned_model")
    
    # Load data
    adata_original, adata_processed, protein_names, highly_variable = load_and_augment(
        Path(args.rna_path), Path(args.protein_csv),
        n_hvg=args.n_hvg,
        highly_variable=None,
    )
    
    # Save processed data (HVGs)
    with open(output_dir / "highly_variable_genes.pkl", 'wb') as f:
        pickle.dump(highly_variable, f)
    
    # Split or load external validation set
    protein_cols_split = list(protein_names)
    
    if args.val_rna_path and args.val_protein_csv:
        # Use external validation set
        LOGGER.info("Loading external validation set from %s and %s", args.val_rna_path, args.val_protein_csv)
        val_adata_orig, val_adata_proc, _, _ = load_and_augment(
            Path(args.val_rna_path), Path(args.val_protein_csv),
            n_hvg=None,
            highly_variable=highly_variable,
        )
        train_adata_orig = adata_original
        train_adata_proc = adata_processed
        LOGGER.info("Using external validation set: %d spots", val_adata_orig.n_obs)
    else:
        # Use split from training data
        train_mask, val_mask = split_adata(
            adata_original, row_col="array_row", col_col="array_col", val_ratio=args.val_ratio,
            random_seed=args.split_random_seed, num_val_patches=args.num_val_patches,
            min_positive_ratio=args.min_positive_ratio, protein_columns=protein_cols_split
        )
        train_adata_orig = adata_original[train_mask]
        val_adata_orig = adata_original[val_mask]
        train_adata_proc = adata_processed[train_mask]
        val_adata_proc = adata_processed[val_mask]
    
    # Save validation split for evaluation
    val_adata_orig.write_h5ad(output_dir / "val_adata_orig.h5ad")
    val_adata_proc.write_h5ad(output_dir / "val_adata_proc.h5ad")
    
    # Visualize split
    if wandb_logger:
        try:
            import matplotlib.pyplot as plt
            import wandb
            if args.val_rna_path and args.val_protein_csv:
                # Skip visualization for external validation set since it's from a different file
                LOGGER.info("Skipping visualization for external validation set (validation data is from separate file)")
            else:
                # Use the already computed train_mask and val_mask from split_adata
                fig = visualize_val_distribution(adata_original, train_mask, val_mask, protein_columns=protein_cols_split)
                wandb_logger.experiment.log({"data_split": wandb.Image(fig)})
                plt.close(fig)
        except Exception as e:
            LOGGER.warning(f"Vis failed: {e}")

    # Load scConcept
    concept = scConcept(cache_dir=args.cache_dir)
    concept.load_config_and_model(model_name=args.model_name)
    
    # Patch _encode to handle HE feature token
    def _encode_with_fixed_pad(self, tokens, values, src_key_padding_mask):
        batch_size, orig_seq_len = tokens.size()
        
        # HE features must be provided (stored in base_model by forward method)
        assert hasattr(self, '_he_features_for_encode'), "HE features must be provided for encoding"
        assert hasattr(self, '_he_feature_projection'), "HE feature projection layer must be provided"
        
        he_features_flat = getattr(self, '_he_features_for_encode')  # (total_spots, he_feature_dim)
        he_feature_projection = getattr(self, '_he_feature_projection')
        
        tokens_unpadded, indices, cu_seqlens, max_seqlen, seqlens = _unpad_input(tokens.unsqueeze(-1), ~src_key_padding_mask)
        tokens_unpadded = tokens_unpadded.squeeze(-1)
        seqlens = seqlens.tolist()
        
        # Encode gene tokens
        gene_embs = self._encode_gene_tokens(tokens_unpadded)
        
        # Handle HE feature token at position 1 (after CLS at position 0)
        # Reconstruct which positions are HE tokens
        # In the unpadded sequence, position 1 of each sequence is the HE token
        # We need to replace the embedding at position 1 with HE feature projection
        he_embs = he_feature_projection(he_features_flat)  # (total_spots, dim_model)
        
        # Find HE token positions: position 1 in each sequence (after CLS at position 0)
        # cu_seqlens gives cumulative lengths: [0, len1, len1+len2, ...]
        he_token_positions = []
        for i in range(len(cu_seqlens) - 1):
            seq_start = cu_seqlens[i]
            seq_len = seqlens[i]
            # Every sequence must have at least CLS and HE token
            assert seq_len > 1, f"Sequence {i} must have at least CLS and HE token, got length {seq_len}"
            he_token_positions.append(seq_start + 1)  # Position 1 in this sequence
        
        # Assert that we have HE features for every spot
        num_sequences = len(cu_seqlens) - 1
        assert len(he_embs) == num_sequences, (
            f"Number of HE feature embeddings ({len(he_embs)}) must match number of sequences ({num_sequences})"
        )
        assert len(he_token_positions) == num_sequences, (
            f"Number of HE token positions ({len(he_token_positions)}) must match number of sequences ({num_sequences})"
        )
        
        # Replace gene embeddings at HE token positions with HE feature embeddings
        # Use index_copy to preserve gradients (instead of in-place assignment)
        he_token_positions_tensor = torch.tensor(he_token_positions, dtype=torch.long, device=gene_embs.device)
        # Ensure he_embs has the same dtype as gene_embs for index_copy
        he_embs = he_embs.to(gene_embs.dtype)
        # index_copy(dim, index, source) copies elements from source to self at the specified indices
        # This preserves gradients unlike in-place assignment
        gene_embs = gene_embs.index_copy(0, he_token_positions_tensor, he_embs)
        
        if self.input_encoding == "rank_encoding":
            total_embs = self.positional_encoder(gene_embs, seqlens=seqlens)
        elif self.input_encoding == "value_encoding":
            values_unpadded, _, _, _, _ = _unpad_input(values.unsqueeze(-1), ~src_key_padding_mask)
            values_unpadded = values_unpadded.squeeze(-1)
            value_embs = self._encode_values(values_unpadded)
            total_embs = gene_embs + value_embs
        else:
            raise ValueError(f"Unsupported encoding: {self.input_encoding}")
            
        if self.flash_attention and total_embs.dtype == torch.float32:
            total_embs = total_embs.to(torch.bfloat16)
            
        embs_jagged = self.transformer_encoder(total_embs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        cell_embs_jagged = embs_jagged[cu_seqlens[:-1]]
        embs_padded = _pad_input(embs_jagged, indices, batch_size, orig_seq_len)
        cell_embs = embs_padded[:, 0, :]
        if cell_embs_jagged.dtype != cell_embs.dtype:
            cell_embs_jagged = cell_embs_jagged.to(cell_embs.dtype)
        return embs_padded, cell_embs

    concept.model._encode = MethodType(_encode_with_fixed_pad, concept.model)
    concept.model.eval()
    
    resources = build_resources(concept, train_adata_orig)
    
    spatial_coords = (args.spatial_row_col, args.spatial_col_col)
    # Reserve space for CLS token and HE token: max_genes = max_tokens - 2
    max_genes = args.max_tokens - 2
    he_features_paths = [Path(p) for p in args.he_features_paths] if args.he_features_paths else None
    
    # Validation HE features paths (use separate paths if provided, otherwise use training paths)
    val_he_features_paths = [Path(p) for p in args.val_he_features_paths] if args.val_he_features_paths else he_features_paths
    
    # 确定HE特征维度（如果文件存在，加载一个样本看看）
    he_feature_dim = None
    if he_features_paths and len(he_features_paths) > 0:
        # 找到identity文件来确定维度
        identity_path = None
        for p in he_features_paths:
            if 'identity' in p.stem:
                identity_path = p
                break
        if identity_path and identity_path.exists():
            he_features_dict = torch.load(identity_path, map_location='cpu')
            if isinstance(he_features_dict, dict) and len(he_features_dict) > 0:
                first_feat = next(iter(he_features_dict.values()))
                if isinstance(first_feat, torch.Tensor):
                    he_feature_dim = first_feat.shape[-1] if first_feat.dim() > 0 else first_feat.numel()
                else:
                    he_feature_dim = len(first_feat)
            LOGGER.info(f"Detected HE feature dimension: {he_feature_dim}")
    
    train_dataset = STPTripleBranchDataset(
        train_adata_orig, train_adata_proc, resources, protein_cols_split, max_genes,
        scconcept_num_neighbors=args.scconcept_num_neighbors,
        lstm_num_neighbors=args.lstm_num_neighbors,
        spatial_coords=spatial_coords,
        he_features_paths=he_features_paths,
        is_training=True  # 训练集
    )
    
    # 加载无监督数据（如果提供）
    unsupervised_train_dataset = None
    if args.unsupervised_rna_path and args.unsupervised_he_features_paths:
        LOGGER.info("Loading unsupervised data...")
        unsupervised_rna_path = Path(args.unsupervised_rna_path)
        unsupervised_he_features_paths = [Path(p) for p in args.unsupervised_he_features_paths]
        
        if not unsupervised_rna_path.exists():
            raise FileNotFoundError(f"Unsupervised RNA file not found: {unsupervised_rna_path}")
        
        # 加载无监督RNA数据
        unsupervised_adata_original = sc.read_h5ad(unsupervised_rna_path)
        LOGGER.info(f"Loaded unsupervised RNA data: {unsupervised_adata_original.shape}")
        
        # 使用相同的highly_variable基因进行预处理
        unsupervised_adata_processed, _ = preprocess_rna_data(
            unsupervised_adata_original,
            n_hvg=None,
            highly_variable=highly_variable,
        )
        LOGGER.info(f"Preprocessed unsupervised RNA data: {unsupervised_adata_processed.shape}")
        
        # 构建无监督数据集
        unsupervised_resources = build_resources(concept, unsupervised_adata_original)
        unsupervised_train_dataset = UnsupervisedSTPTripleBranchDataset(
            unsupervised_adata_original, unsupervised_adata_processed, unsupervised_resources, max_genes,
            scconcept_num_neighbors=args.scconcept_num_neighbors,
            lstm_num_neighbors=args.lstm_num_neighbors,
            spatial_coords=spatial_coords,
            he_features_paths=unsupervised_he_features_paths,
            is_training=True
        )
        LOGGER.info(f"Loaded {len(unsupervised_train_dataset)} unsupervised samples")
    
    # 合并有监督和无监督数据集
    if unsupervised_train_dataset is not None:
        from torch.utils.data import ConcatDataset
        train_dataset = ConcatDataset([train_dataset, unsupervised_train_dataset])
        LOGGER.info(f"Combined dataset: {len(train_dataset)} total samples (supervised + unsupervised)")
    
    # Build validation dataset resources
    if args.val_rna_path and args.val_protein_csv:
        val_resources = build_resources(concept, val_adata_orig)
    else:
        val_resources = resources
    
    val_dataset = STPTripleBranchDataset(
        val_adata_orig, val_adata_proc, val_resources, protein_cols_split, max_genes,
        scconcept_num_neighbors=args.scconcept_num_neighbors,
        lstm_num_neighbors=args.lstm_num_neighbors,
        spatial_coords=spatial_coords,
        he_features_paths=val_he_features_paths,  # 使用验证集专用的 HE features 路径
        is_training=False  # 验证集
    )
    
    train_loader, val_loader = create_dataloaders(train_dataset, val_dataset, args.batch_size, args.num_workers)
    
    base_model = concept.model
    base_model.mask_padding = True
    base_model.train()
    
    module = ProteinTripleBranchModule(
        base_model=base_model,
        protein_dim=len(protein_cols_split),
        protein_columns=protein_cols_split,
        num_hvg=train_adata_proc.n_vars,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        base_lr_scale=args.base_lr_scale,
        aggregation_method=args.aggregation_method,
        lstm_num_layers=args.lstm_num_layers,
        lstm_dropout=args.lstm_dropout,
        lstm_type=args.lstm_type,
        he_feature_dim=he_feature_dim,
        # 添加三分支对齐参数
        use_triple_alignment=args.use_triple_alignment,
        alignment_loss_type=args.alignment_loss_type,
        alignment_loss_weight=args.alignment_loss_weight,
        alignment_temperature=args.alignment_temperature,
        alignment_proj_dim=args.alignment_proj_dim,
    )
    
    callbacks = []
    if args.use_ema:
        callbacks.append(EMACallback(decay=args.ema_decay))
        
    callbacks.extend([
        ModelCheckpoint(
            dirpath=checkpoints_dir, save_top_k=-1, save_last=True, monitor="val/spearman", mode="max",
            filename="{step}-{val/spearman:.4f}"
        ),
        LearningRateMonitor(logging_interval="step")
    ])
    
    loggers = [CSVLogger(save_dir=checkpoints_dir)]
    if wandb_logger: loggers.append(wandb_logger)
    
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices,
        max_steps=args.max_steps,
        precision=args.precision,
        log_every_n_steps=50,
        val_check_interval=args.val_check_interval,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=callbacks,
        logger=loggers,
        deterministic=True
    )
    
    trainer.fit(module, train_loader, val_loader)
    
    # Save Model
    best_model_path = trainer.checkpoint_callback.best_model_path
    save_full_model(module, model_dir, best_checkpoint_path=best_model_path)
    
    # Setup for Inference
    if args.use_ema_for_inference:
        module.to(trainer.strategy.root_device)
        if hasattr(module, "best_ema_state_dict"):
            LOGGER.info("Loading BEST EMA weights")
            module.load_state_dict(module.best_ema_state_dict, strict=False)
        else:
            LOGGER.warning("EMA requested but not found, using current weights")
    elif best_model_path:
        LOGGER.info("Loading best checkpoint from %s", best_model_path)
        # We need to reload with the same base_model object because it's passed in __init__
        # However, load_from_checkpoint might try to init a new one. 
        # The correct way with Lightning is:
        module = ProteinTripleBranchModule.load_from_checkpoint(best_model_path, base_model=base_model)
        module.to(trainer.strategy.root_device)
        
    
    # Predict Valid
    if not args.skip_valid_prediction and args.valid_rna_path:
        valid_path = Path(args.valid_rna_path).expanduser().resolve()
        if valid_path.exists():
            LOGGER.info("Inference on Valid RNA: %s", valid_path)
            valid_adata_orig = sc.read_h5ad(valid_path)
            valid_adata_proc, _ = preprocess_rna_data(valid_adata_orig, n_hvg=None, highly_variable=highly_variable)
            valid_resources = build_resources(concept, valid_adata_orig)
            
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_inference_to_csv(
                module, valid_adata_orig, valid_adata_proc, valid_resources, protein_cols_split, max_genes,
                args.batch_size, args.num_workers, args.meta_columns,
                output_dir / f"valid_predictions_{ts}.csv",
                args.scconcept_num_neighbors, args.lstm_num_neighbors, spatial_coords,
                he_features_paths=he_features_paths  # 改为多个路径
            )

    if wandb_logger: wandb_logger.experiment.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Triple Branch (scConcept + LSTM + HE Features) Pipeline")
    parser.add_argument("--rna-path", required=True)
    parser.add_argument("--protein-csv", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-name", default="Corpus-30M")
    parser.add_argument("--cache-dir", default="./cache")
    
    # External validation set
    parser.add_argument("--val-rna-path", type=str, default=None,
                       help="Path to external validation RNA data (h5ad file). If provided, will use this as validation set instead of splitting training data.")
    parser.add_argument("--val-protein-csv", type=str, default=None,
                       help="Path to external validation protein CSV. Required if --val-rna-path is provided.")
    
    # Split
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--split-random-seed", type=int, default=42)
    parser.add_argument("--num-val-patches", type=int, default=None)
    parser.add_argument("--min-positive-ratio", type=float, default=0.05)
    
    # Training
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--base-lr-scale", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--val-check-interval", type=int, default=200)
    parser.add_argument("--accumulate-grad-batches", type=int, default=1)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--precision", default="bf16-mixed")
    
    # Spatial
    parser.add_argument("--scconcept-num-neighbors", type=int, default=1, help="Neighbors for scConcept branch")
    parser.add_argument("--lstm-num-neighbors", type=int, default=5, help="Neighbors for LSTM branch")
    parser.add_argument("--spatial-row-col", default="pxl_row_in_fullres")
    parser.add_argument("--spatial-col-col", default="pxl_col_in_fullres")
    parser.add_argument("--aggregation-method", default="mean", choices=["mean", "max", "attention"])
    
    # LSTM Model
    parser.add_argument("--lstm-num-layers", type=int, default=2)
    parser.add_argument("--lstm-dropout", type=float, default=0.2)
    parser.add_argument("--lstm-type", default="LSTM")
    parser.add_argument("--n-hvg", type=int, default=1800)
    
    # HE Features
    parser.add_argument("--he-features-paths", type=str, nargs="+", required=True, 
                       help="Paths to multiple HE features .pt files for augmentation. Should include identity file. Training: random selection, Validation/Inference: identity only.")
    parser.add_argument("--val-he-features-paths", type=str, nargs="+", default=None,
                       help="Paths to validation HE features .pt files. If not provided, will use --he-features-paths. Should include identity file.")
    
    # Unsupervised Training
    parser.add_argument("--unsupervised-rna-path", type=str, default=None,
                       help="Path to unsupervised RNA data (h5ad file)")
    parser.add_argument("--unsupervised-he-features-paths", type=str, nargs="+", default=None,
                       help="Paths to unsupervised HE features .pt files (should include identity file)")
    
    # Triple Branch Alignment
    parser.add_argument("--use-triple-alignment", action="store_true",
                       help="Enable triple branch alignment loss (f1, f2, f3 alignment)")
    parser.add_argument("--alignment-loss-type", type=str, default="infonce",
                       choices=["infonce", "mse"],
                       help="Type of alignment loss: infonce or mse")
    parser.add_argument("--alignment-loss-weight", type=float, default=0.1,
                       help="Weight for triple branch alignment loss")
    parser.add_argument("--alignment-temperature", type=float, default=0.07,
                       help="Temperature parameter for InfoNCE alignment loss")
    parser.add_argument("--alignment-proj-dim", type=int, default=256,
                       help="Projection dimension for alignment (f1, f2, f3 projection)")
    
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema-for-inference", action="store_true")
    
    # Misc
    parser.add_argument("--valid-rna-path", default="~/data/STP-Challenge/Datasets/valid_rna.h5ad")
    parser.add_argument("--skip-valid-prediction", action="store_true")
    parser.add_argument("--meta-columns", nargs="+", default=["barcode", "pxl_row_in_fullres", "pxl_col_in_fullres"])
    
    # Wandb
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="scConcept")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-tags", nargs="*", default=None)
    parser.add_argument("--verbose", action="store_true")
    
    return parser.parse_args()


def main():
    args = parse_args()
    L.seed_everything(args.split_random_seed)
    setup_logging(args.verbose)
    train_and_predict(args)


if __name__ == "__main__":
    main()