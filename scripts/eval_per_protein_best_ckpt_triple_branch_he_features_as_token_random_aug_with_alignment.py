#!/usr/bin/env python3
"""val_split.h5ad 上逐蛋白挑选最佳 checkpoint（三分支模型 + HE Features as Token + Random Aug + Alignment），valid_rna.h5ad 推断时按蛋白使用其最优权重。支持 TTA (Test-Time Augmentation)。"""
from __future__ import annotations

import argparse
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment import (  # noqa: E402
    InferenceTripleBranchDataset,
    ProteinTripleBranchModule,
    TokenizerResources,
    build_resources,
    collate_infer,
    normalize_he_feature_dict,
    preprocess_rna_data,
    setup_logging,
)
from concept.scConcept import scConcept
from concept.modules.bert_padding import pad_input as _pad_input, unpad_input as _unpad_input


@dataclass
class ProteinBestRecord:
    scc: float = -np.inf
    ckpt: Optional[Path] = None
    preds_valid: Optional[np.ndarray] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "在 val_split 上逐蛋白选最优 checkpoint（三分支模型 + HE Features as Token + Random Aug + Alignment），再在 valid_rna 上输出蛋白预测"
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        help="训练日志目录（需包含 checkpoints、val_split.h5ad、highly_variable_genes.pkl）",
    )
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="可选：自定义 checkpoint 目录")

    parser.add_argument("--val-orig-h5ad", type=Path, default=None, help="验证集 h5ad（默认 log_dir/val_adata_orig.h5ad）")
    parser.add_argument("--val-proc-h5ad", type=Path, default=None, help="验证集 h5ad（默认 log_dir/val_adata_proc.h5ad）")

    parser.add_argument("--hvg-pkl", type=Path, default=None, help="高变基因 mask（默认 log_dir/highly_variable_genes.pkl）")
    parser.add_argument(
        "--valid-rna-path",
        type=Path,
        default=Path("/mnt/lab/home/zfangay/data/STP-Challenge/Datasets/valid_rna.h5ad"),
        help="需要推断的 valid_rna.h5ad",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="最终 valid_rna 预测 CSV（默认 log_dir/per_protein_best_valid_predictions.csv）",
    )
    parser.add_argument(
        "--per-ckpt-metrics-csv",
        type=Path,
        default=None,
        help="保存每个 checkpoint 指标的 CSV（默认 log_dir/per_checkpoint_metrics.csv）",
    )
    parser.add_argument(
        "--best-protein-map-csv",
        type=Path,
        default=None,
        help="蛋白→最佳 checkpoint 映射 CSV（默认 log_dir/best_protein_checkpoint.csv）",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument(
        "--scconcept-num-neighbors",
        type=int,
        default=1,
        help="scConcept 分支的邻居数量",
    )
    parser.add_argument(
        "--lstm-num-neighbors",
        type=int,
        default=5,
        help="LSTM 分支的邻居数量",
    )
    parser.add_argument("--spatial-row-col", type=str, default="pxl_row_in_fullres")
    parser.add_argument("--spatial-col-col", type=str, default="pxl_col_in_fullres")
    parser.add_argument("--max-spatial-distance", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024, help="最大 token 数量（用于 scConcept）")
    parser.add_argument(
        "--he-features-paths",
        type=Path,
        nargs="+",
        required=True,
        help="HE 特征文件路径列表（.pt 文件，dict with spot names as keys）。应包含 identity 文件。推理时只使用 identity。",
    )
    parser.add_argument(
        "--valid-he-features-paths",
        type=Path,
        nargs="+",
        default=None,
        help="valid_rna 的 HE 特征文件路径列表（默认与 --he-features-paths 相同）",
    )
    # TTA 相关参数
    parser.add_argument(
        "--use-tta",
        action="store_true",
        help="启用 Test-Time Augmentation：使用多个 HE feature augmentations 进行预测并聚合结果",
    )
    parser.add_argument(
        "--tta-augmentations",
        type=str,
        nargs="+",
        default=None,
        help="用于 TTA 的 augmentation 类型列表（从文件名中提取，如 'identity', 'aug1' 等）。默认使用所有可用的 augmentations。",
    )
    parser.add_argument(
        "--tta-aggregation",
        type=str,
        default="mean",
        choices=["mean", "median", "max", "min"],
        help="TTA 预测结果的聚合方式：mean（平均）、median（中位数）、max（最大值）、min（最小值）",
    )
    parser.add_argument(
        "--meta-columns",
        nargs="+",
        default=["barcode", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        help="写入预测 CSV 的元数据列",
    )
    parser.add_argument(
        "--use-ema-weights",
        action="store_true",
        help="若指定，则优先使用 checkpoint 中的 ema_state_dict",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--topk", type=int, default=10, help="记录 per-checkpoint top-K 平均 SCC")
    parser.add_argument("--model-name", type=str, default="Corpus-30M", help="scConcept 模型名称")
    parser.add_argument("--cache-dir", type=str, default="./cache", help="scConcept 模型缓存目录")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def discover_checkpoints(ckpt_dir: Path) -> List[Path]:
    ckpts = sorted(p for p in ckpt_dir.glob("**/*.ckpt") if p.is_file())
    if not ckpts:
        raise FileNotFoundError(f"未在 {ckpt_dir} 下找到任何 .ckpt 文件")
    return ckpts


def load_adata_with_hvg(
    ann_path: Path,
    hvg_path: Path,
    protein_columns: Sequence[str],
) -> Tuple[sc.AnnData, sc.AnnData]:
    """加载 adata 并应用 HVG mask，返回原始和预处理后的 adata"""
    adata_orig = sc.read_h5ad(ann_path)
    with open(hvg_path, "rb") as f:
        hvg = pickle.load(f)
    adata_proc, _ = preprocess_rna_data(
        adata_orig,
        n_hvg=None,
        highly_variable=hvg,
    )
    for col in protein_columns:
        if col not in adata_orig.obs.columns:
            raise KeyError(f"{ann_path} 中缺少蛋白列 {col}")
        adata_proc.obs[col] = adata_orig.obs[col].values
    return adata_orig, adata_proc


def extract_aug_type_from_path(path: Path) -> str:
    """从文件路径中提取 augmentation 类型"""
    stem = path.stem
    # 假设文件名格式为 uni_v2_features_identity.pt 或 uni_v2_features_aug1.pt
    if 'identity' in stem:
        return 'identity'
    # 尝试提取 aug 后的部分
    parts = stem.split('_')
    for i, part in enumerate(parts):
        if part == 'features' and i + 1 < len(parts):
            return '_'.join(parts[i+1:])
    # 如果无法提取，返回文件名（不含扩展名）
    return stem


def build_tta_loaders(
    adata_original: sc.AnnData,
    adata_processed: sc.AnnData,
    resources: TokenizerResources,
    max_genes: int,
    args: argparse.Namespace,
    he_features_paths: List[Path],
    aug_types: List[str],
) -> Dict[str, DataLoader]:
    """为每个 augmentation 类型创建单独的 DataLoader（用于 TTA）"""
    loaders = {}
    
    # 找到 identity 文件（所有数据集都需要它来初始化）
    identity_path = None
    for p in he_features_paths:
        if 'identity' in p.stem or extract_aug_type_from_path(p) == 'identity':
            identity_path = p
            break
    
    if identity_path is None:
        raise ValueError("identity feature file not found in he_features_paths (required for TTA)")
    
    # 为每个 augmentation 类型创建数据集
    for aug_type in aug_types:
        # 找到对应的 HE feature 文件
        aug_path = None
        for p in he_features_paths:
            extracted_aug = extract_aug_type_from_path(p)
            if extracted_aug == aug_type:
                aug_path = p
                break
        
        if aug_path is None:
            logging.warning(f"未找到 augmentation 类型 '{aug_type}' 对应的文件，跳过")
            continue
        
        # 创建数据集：必须包含 identity 文件（用于初始化），但实际会使用当前 augmentation 的文件
        # 注意：InferenceTripleBranchDataset 总是使用 identity，所以我们需要传入包含 identity 和当前 aug 的列表
        # 但由于 InferenceTripleBranchDataset 只使用 identity，我们需要创建一个自定义的数据集类
        # 或者修改数据集使其使用指定的 augmentation
        
        # 临时方案：传入包含 identity 和当前 augmentation 的文件列表
        # 但这样数据集仍然只会使用 identity，不符合 TTA 的需求
        # 我们需要创建一个支持指定 augmentation 的数据集
        
        # 由于 InferenceTripleBranchDataset 总是使用 identity，我们需要创建一个包装类
        # 或者修改数据集来支持指定 augmentation
        
        # 简单方案：创建一个自定义数据集类，继承并修改 _load_he_features 方法
        class TTADataset(InferenceTripleBranchDataset):
            def __init__(self, *args, tta_aug_path: Path, **kwargs):
                # 确保 he_features_paths 包含 identity
                he_features_paths = kwargs.get('he_features_paths', [])
                if identity_path not in he_features_paths:
                    he_features_paths = [identity_path] + he_features_paths
                kwargs['he_features_paths'] = he_features_paths
                super().__init__(*args, **kwargs)
                self.tta_aug_path = tta_aug_path
                # 加载当前 augmentation 的特征
                tta_aug_dict = torch.load(tta_aug_path, map_location='cpu')
                if not isinstance(tta_aug_dict, dict):
                    raise ValueError(f"HE features file should be a dict, got {type(tta_aug_dict)}")
                self.tta_aug_dict = normalize_he_feature_dict(tta_aug_dict, tta_aug_path.name)
            
            def _load_he_features(self, spot_name: str) -> torch.Tensor:
                """重写方法：使用 TTA augmentation 的特征而不是 identity"""
                if spot_name not in self.tta_aug_dict:
                    raise KeyError(f"Spot {spot_name} not found in TTA augmentation features")
                feat = self.tta_aug_dict[spot_name]
                if isinstance(feat, torch.Tensor):
                    return feat.clone()
                else:
                    return torch.tensor(feat, dtype=torch.float32)
        
        # 创建使用当前 augmentation 的数据集
        dataset = TTADataset(
            adata_original,
            adata_processed,
            resources,
            max_genes,
            scconcept_num_neighbors=args.scconcept_num_neighbors,
            lstm_num_neighbors=args.lstm_num_neighbors,
            spatial_coords=(args.spatial_row_col, args.spatial_col_col),
            max_distance=args.max_spatial_distance,
            he_features_paths=[identity_path, aug_path],  # 包含 identity（用于初始化）和当前 aug
            tta_aug_path=aug_path,  # 指定实际使用的 augmentation
        )
        
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.device.startswith("cuda"),
            collate_fn=collate_infer,
        )
        loaders[aug_type] = loader
    
    return loaders


def build_loader(
    adata_original: sc.AnnData,
    adata_processed: sc.AnnData,
    resources: TokenizerResources,
    max_genes: int,
    args: argparse.Namespace,
    he_features_paths: List[Path],
) -> DataLoader:
    dataset = InferenceTripleBranchDataset(
        adata_original,
        adata_processed,
        resources,
        max_genes,
        scconcept_num_neighbors=args.scconcept_num_neighbors,
        lstm_num_neighbors=args.lstm_num_neighbors,
        spatial_coords=(args.spatial_row_col, args.spatial_col_col),
        max_distance=args.max_spatial_distance,
        he_features_paths=he_features_paths,  # 使用列表
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        collate_fn=collate_infer,
    )


def run_inference(
    module: ProteinTripleBranchModule,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    module.eval()
    preds = []
    with torch.no_grad(), torch.autocast(device_type=device.type):
        for batch in tqdm(loader, desc="Inference", leave=False):
            sc_tokens = batch["sc_tokens"].to(device)
            sc_values = batch["sc_values"].to(device)
            sc_mask = batch["sc_mask"].to(device)
            sc_spots_mask = batch.get("sc_spots_mask")
            if sc_spots_mask is not None:
                sc_spots_mask = sc_spots_mask.to(device)
            
            # 新增：sc_he_features（每个spot的HE特征）
            sc_he_features = batch["sc_he_features"].to(device)
            
            lstm_rna = batch["lstm_rna"].to(device)
            lstm_spots_mask = batch.get("lstm_spots_mask")
            if lstm_spots_mask is not None:
                lstm_spots_mask = lstm_spots_mask.to(device)
            
            he_features = batch["he_features"].to(device)  # 中心spot的HE特征
            
            # 新版forward需要8个参数，包括sc_he_features
            preds.append(
                module(
                    sc_tokens, sc_values, sc_mask, sc_spots_mask,
                    lstm_rna, lstm_spots_mask,
                    sc_he_features,  # 新增参数
                    he_features
                ).cpu()
            )
    return torch.cat(preds, dim=0).numpy()


def run_tta_inference(
    module: ProteinTripleBranchModule,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    aggregation: str = "mean",
) -> np.ndarray:
    """使用 TTA 进行推理：对每个 augmentation 分别预测，然后聚合结果"""
    module.eval()
    
    all_preds = {}  # {aug_type: predictions}
    
    # 对每个 augmentation 分别进行预测
    for aug_type, loader in loaders.items():
        logging.info(f"TTA: 使用 augmentation '{aug_type}' 进行预测...")
        preds = run_inference(module, loader, device)
        all_preds[aug_type] = preds
    
    if not all_preds:
        raise RuntimeError("TTA: 没有生成任何预测结果")
    
    # 聚合所有预测结果
    preds_list = list(all_preds.values())
    preds_stack = np.stack(preds_list, axis=0)  # (n_augs, n_samples, n_proteins)
    
    if aggregation == "mean":
        aggregated = np.mean(preds_stack, axis=0)
    elif aggregation == "median":
        aggregated = np.median(preds_stack, axis=0)
    elif aggregation == "max":
        aggregated = np.max(preds_stack, axis=0)
    elif aggregation == "min":
        aggregated = np.min(preds_stack, axis=0)
    else:
        raise ValueError(f"未知的聚合方式: {aggregation}")
    
    logging.info(f"TTA: 使用 {len(preds_list)} 个 augmentations，聚合方式: {aggregation}")
    
    return aggregated


def compute_scc(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    scc = np.full(targets.shape[1], np.nan, dtype=np.float32)
    for i in range(targets.shape[1]):
        if np.std(targets[:, i]) < 1e-8:
            continue
        corr, _ = spearmanr(preds[:, i], targets[:, i])
        if np.isfinite(corr):
            scc[i] = float(corr)
    return scc


def load_module(
    ckpt: Path,
    base_model: torch.nn.Module,
    device: torch.device,
    use_ema: bool,
) -> ProteinTripleBranchModule:
    """加载三分支模块，需要传入 base_model"""
    module = ProteinTripleBranchModule.load_from_checkpoint(
        ckpt,
        base_model=base_model,
        map_location="cpu",
        strict=False,
    )
    if use_ema:
        ema_state = getattr(module, "ema_state_dict", None)
        if ema_state is None:
            logging.warning("%s 没有 EMA 权重，退回普通权重", ckpt.name)
        else:
            logging.info("使用 EMA 权重")
            module.load_state_dict(ema_state, strict=False)
    module.to(device)
    return module


def ensure_meta_df(adata: sc.AnnData, obs_names: Sequence[str], columns: Sequence[str]) -> pd.DataFrame:
    meta = pd.DataFrame(index=obs_names)
    for col in columns:
        if col == "barcode" and col not in adata.obs.columns:
            meta[col] = obs_names
        elif col in adata.obs.columns:
            meta[col] = adata.obs.loc[obs_names, col].values
        else:
            logging.warning("元数据列 %s 不存在，填充 NaN", col)
            meta[col] = np.nan
    return meta.reset_index(drop=True)


def setup_scConcept_model(model_name: str, cache_dir: str) -> Tuple[scConcept, torch.nn.Module]:
    """加载 scConcept 模型并设置必要的 patch（HE Features as Token + Random Aug + Alignment 版本）"""
    concept = scConcept(cache_dir=cache_dir)
    concept.load_config_and_model(model_name=model_name)
    
    # Patch _encode 方法（与训练脚本保持一致，支持 HE feature as token）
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
    base_model = concept.model
    base_model.mask_padding = True
    
    return concept, base_model


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    log_dir = args.log_dir.resolve()
    ckpt_dir = (args.ckpt_dir or (log_dir / "checkpoints")).resolve()
    val_path = (args.val_orig_h5ad or (log_dir / "val_adata_orig.h5ad")).resolve()
    val_proc_path = (args.val_proc_h5ad or (log_dir / "val_adata_proc.h5ad")).resolve()
    hvg_path = (args.hvg_pkl or (log_dir / "highly_variable_genes.pkl")).resolve()
    output_csv = (
        args.output_csv
        or (log_dir / "per_protein_best_valid_predictions.csv")
    ).resolve()
    per_ckpt_csv = (
        args.per_ckpt_metrics_csv
        or (log_dir / "per_checkpoint_metrics.csv")
    ).resolve()
    protein_map_csv = (
        args.best_protein_map_csv
        or (log_dir / "best_protein_checkpoint.csv")
    ).resolve()

    # 如果使用 TTA，在输出文件名中添加 TTA 后缀
    if args.use_tta:
        tta_suffix = f"_tta_{args.tta_aggregation}"
        # 修改 output_csv
        if args.output_csv is None:
            # 如果使用默认路径，添加后缀
            output_csv = log_dir / f"per_protein_best_valid_predictions{tta_suffix}.csv"
        else:
            # 如果用户指定了路径，在文件名中添加后缀
            output_csv = output_csv.parent / f"{output_csv.stem}{tta_suffix}{output_csv.suffix}"
        
        # 修改 per_ckpt_csv
        if args.per_ckpt_metrics_csv is None:
            per_ckpt_csv = log_dir / f"per_checkpoint_metrics{tta_suffix}.csv"
        else:
            per_ckpt_csv = per_ckpt_csv.parent / f"{per_ckpt_csv.stem}{tta_suffix}{per_ckpt_csv.suffix}"
        
        # 修改 protein_map_csv
        if args.best_protein_map_csv is None:
            protein_map_csv = log_dir / f"best_protein_checkpoint{tta_suffix}.csv"
        else:
            protein_map_csv = protein_map_csv.parent / f"{protein_map_csv.stem}{tta_suffix}{protein_map_csv.suffix}"
        
        output_csv = output_csv.resolve()
        per_ckpt_csv = per_ckpt_csv.resolve()
        protein_map_csv = protein_map_csv.resolve()

    # 验证 HE features 文件存在
    he_features_paths = [Path(p).resolve() for p in args.he_features_paths]
    for p in he_features_paths:
        if not p.exists():
            raise FileNotFoundError(f"HE features 文件不存在: {p}")
    
    # 检查是否包含 identity 文件
    has_identity = any('identity' in p.stem for p in he_features_paths)
    if not has_identity:
        logging.warning("警告：he_features_paths 中未找到包含 'identity' 的文件名，推理时可能失败")
    
    # 确定用于 TTA 的 augmentation 类型
    if args.use_tta:
        if args.tta_augmentations:
            tta_aug_types = args.tta_augmentations
        else:
            # 默认使用所有可用的 augmentations
            tta_aug_types = [extract_aug_type_from_path(p) for p in he_features_paths]
        logging.info(f"TTA: 将使用以下 augmentations: {tta_aug_types}")
    else:
        tta_aug_types = None
    
    # valid_rna 的 HE features 路径（默认与 val 相同）
    valid_he_features_paths = (
        [Path(p).resolve() for p in args.valid_he_features_paths]
        if args.valid_he_features_paths
        else he_features_paths
    )
    for p in valid_he_features_paths:
        if not p.exists():
            raise FileNotFoundError(f"valid_rna HE features 文件不存在: {p}")

    ckpts = discover_checkpoints(ckpt_dir)
    logging.info("共发现 %d 个 checkpoint", len(ckpts))

    # 加载 scConcept 模型
    logging.info("加载 scConcept 模型: %s", args.model_name)
    concept, base_model = setup_scConcept_model(args.model_name, args.cache_dir)

    # 从第一个 checkpoint 获取蛋白列信息
    probe_module = ProteinTripleBranchModule.load_from_checkpoint(
        ckpts[0],
        base_model=base_model,
        map_location="cpu",
        strict=False,
    )
    protein_columns: Sequence[str] = probe_module.hparams["protein_columns"]
    logging.info("检测到 %d 个蛋白", len(protein_columns))

    # 加载 val_split
    logging.info("加载验证集: %s", val_path)
    adata_val_orig = sc.read_h5ad(val_path)
    adata_val_proc = sc.read_h5ad(val_proc_path)
    val_resources = build_resources(concept, adata_val_orig)
    # Reserve space for CLS token and HE token: max_genes = max_tokens - 2
    max_genes = args.max_tokens - 2
    
    # 根据是否使用 TTA 创建不同的 loader
    if args.use_tta:
        val_tta_loaders = build_tta_loaders(
            adata_val_orig, adata_val_proc, val_resources, max_genes, args, he_features_paths, tta_aug_types
        )
        val_loader = None  # TTA 模式下不使用单个 loader
    else:
        val_loader = build_loader(adata_val_orig, adata_val_proc, val_resources, max_genes, args, he_features_paths)
        val_tta_loaders = None
    
    val_targets = adata_val_proc.obs[protein_columns].to_numpy(dtype=np.float32)

    # 加载 valid_rna
    logging.info("加载 valid_rna: %s", args.valid_rna_path)
    valid_adata_orig = sc.read_h5ad(args.valid_rna_path)
    with open(hvg_path, "rb") as f:
        hvg_mask = pickle.load(f)
    valid_adata_proc, _ = preprocess_rna_data(valid_adata_orig, n_hvg=None, highly_variable=hvg_mask)
    valid_resources = build_resources(concept, valid_adata_orig)
    
    if args.use_tta:
        valid_tta_loaders = build_tta_loaders(
            valid_adata_orig, valid_adata_proc, valid_resources, max_genes, args, valid_he_features_paths, tta_aug_types
        )
        valid_loader = None
    else:
        valid_loader = build_loader(valid_adata_orig, valid_adata_proc, valid_resources, max_genes, args, valid_he_features_paths)
        valid_tta_loaders = None

    device = torch.device(args.device)
    best_records = [ProteinBestRecord() for _ in protein_columns]
    checkpoint_metrics: List[Dict[str, float]] = []
    global_best = {"mean_scc": -np.inf, "ckpt": None, "preds_valid": None}

    for ckpt in ckpts:
        logging.info("评估 %s", ckpt.name)
        module = load_module(ckpt, base_model, device, args.use_ema_weights)

        # 根据是否使用 TTA 选择不同的推理方式
        if args.use_tta:
            preds_val = run_tta_inference(module, val_tta_loaders, device, args.tta_aggregation)
            preds_valid = run_tta_inference(module, valid_tta_loaders, device, args.tta_aggregation)
        else:
            preds_val = run_inference(module, val_loader, device)
            preds_valid = run_inference(module, valid_loader, device)

        scc = compute_scc(preds_val, val_targets)
        mean_scc = float(np.nanmean(scc))
        topk = min(args.topk, len(scc))
        topk_mean = float(np.nanmean(np.sort(scc)[-topk:]))

        checkpoint_metrics.append(
            {
                "checkpoint": ckpt.name,
                "path": str(ckpt),
                "mean_scc": mean_scc,
                f"top{topk}_mean_scc": topk_mean,
            }
        )

        if mean_scc > global_best["mean_scc"]:
            global_best.update({"mean_scc": mean_scc, "ckpt": ckpt, "preds_valid": preds_valid})

        for idx, value in enumerate(scc):
            if np.isnan(value):
                continue
            if value > best_records[idx].scc:
                best_records[idx].scc = float(value)
                best_records[idx].ckpt = ckpt
                best_records[idx].preds_valid = preds_valid[:, idx].copy()

    if global_best["preds_valid"] is None:
        raise RuntimeError("未生成任何有效预测，请检查输入数据/参数")

    final_preds = []
    protein_rows = []
    for idx, record in enumerate(best_records):
        if record.preds_valid is None:
            logging.warning(
                "蛋白 %s 没有有效 checkpoint，回退到全局最佳 %s",
                protein_columns[idx],
                global_best["ckpt"],
            )
            record.preds_valid = global_best["preds_valid"][:, idx].copy()
            record.ckpt = global_best["ckpt"]
            record.scc = float("nan")
        final_preds.append(record.preds_valid)
        protein_rows.append(
            {
                "protein": protein_columns[idx],
                "best_checkpoint": record.ckpt.name if record.ckpt else None,
                "checkpoint_path": str(record.ckpt) if record.ckpt else None,
                "val_scc": record.scc,
            }
        )

    predictions = np.stack(final_preds, axis=1)
    pred_df = pd.DataFrame(
        predictions,
        index=valid_adata_proc.obs_names,
        columns=protein_columns,
    ).reset_index(drop=True)
    meta_df = ensure_meta_df(valid_adata_orig, valid_adata_proc.obs_names, args.meta_columns)
    result_df = pd.concat([meta_df, pred_df], axis=1)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    logging.info("已保存 valid_rna 预测至 %s", output_csv)

    pd.DataFrame(checkpoint_metrics).to_csv(per_ckpt_csv, index=False)
    logging.info("checkpoint 统计写入 %s", per_ckpt_csv)

    pd.DataFrame(protein_rows).to_csv(protein_map_csv, index=False)
    logging.info("蛋白→最佳 checkpoint 映射写入 %s", protein_map_csv)


if __name__ == "__main__":
    main()

