#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from types import MethodType
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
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
    preprocess_rna_data,
    setup_logging,
)
from concept.scConcept import scConcept
from concept.modules.bert_padding import pad_input as _pad_input, unpad_input as _unpad_input


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "使用每个protein的最佳checkpoint对test_rna进行推理"
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        help="训练日志目录（需包含 best_protein_checkpoint.csv、highly_variable_genes.pkl）",
    )
    parser.add_argument(
        "--test-rna-path",
        type=Path,
        default=Path("/mnt/lab/home/zfangay/data/STP-Challenge/Datasets/test_rna.h5ad"),
        help="test_rna.h5ad路径",
    )
    parser.add_argument(
        "--he-features-path",
        type=Path,
        default=Path("he_patch_features_test_224/uni_v2_identity_features.pt"),
        help="test_rna的HE特征文件路径",
    )
    parser.add_argument(
        "--best-protein-map-csv",
        type=Path,
        default=None,
        help="蛋白→最佳 checkpoint 映射 CSV（默认 log_dir/best_protein_checkpoint.csv）",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="预测结果CSV（默认 log_dir/per_protein_best_test_predictions.csv）",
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
    parser.add_argument("--model-name", type=str, default="Corpus-30M", help="scConcept 模型名称")
    parser.add_argument("--cache-dir", type=str, default="./cache", help="scConcept 模型缓存目录")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def build_loader(
    adata_original: sc.AnnData,
    adata_processed: sc.AnnData,
    resources: TokenizerResources,
    max_genes: int,
    args: argparse.Namespace,
    he_features_path: Path,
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
        he_features_paths=[he_features_path],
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
            
            sc_he_features = batch["sc_he_features"].to(device)
            
            lstm_rna = batch["lstm_rna"].to(device)
            lstm_spots_mask = batch.get("lstm_spots_mask")
            if lstm_spots_mask is not None:
                lstm_spots_mask = lstm_spots_mask.to(device)
            
            he_features = batch["he_features"].to(device)
            
            preds.append(
                module(
                    sc_tokens, sc_values, sc_mask, sc_spots_mask,
                    lstm_rna, lstm_spots_mask,
                    sc_he_features,
                    he_features
                ).cpu()
            )
    return torch.cat(preds, dim=0).numpy()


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
    best_protein_map_csv = (
        args.best_protein_map_csv
        or (log_dir / "best_protein_checkpoint.csv")
    ).resolve()
    hvg_path = (log_dir / "highly_variable_genes.pkl").resolve()
    output_csv = (
        args.output_csv
        or (log_dir / "per_protein_best_test_predictions.csv")
    ).resolve()
    
    test_rna_path = args.test_rna_path.resolve()
    he_features_path = args.he_features_path.resolve()

    # 验证文件存在
    if not best_protein_map_csv.exists():
        raise FileNotFoundError(f"最佳checkpoint映射文件不存在: {best_protein_map_csv}")
    if not test_rna_path.exists():
        raise FileNotFoundError(f"test_rna文件不存在: {test_rna_path}")
    if not he_features_path.exists():
        raise FileNotFoundError(f"HE特征文件不存在: {he_features_path}")
    if not hvg_path.exists():
        raise FileNotFoundError(f"HVG文件不存在: {hvg_path}")

    # 加载最佳checkpoint映射
    logging.info("加载最佳checkpoint映射: %s", best_protein_map_csv)
    protein_map_df = pd.read_csv(best_protein_map_csv)
    logging.info("找到 %d 个protein的最佳checkpoint", len(protein_map_df))
    
    # 加载 scConcept 模型
    logging.info("加载 scConcept 模型: %s", args.model_name)
    concept, base_model = setup_scConcept_model(args.model_name, args.cache_dir)

    # 从第一个checkpoint获取protein列信息
    first_ckpt_path = Path(protein_map_df.iloc[0]["checkpoint_path"])
    if not first_ckpt_path.exists():
        raise FileNotFoundError(f"第一个checkpoint不存在: {first_ckpt_path}")
    
    probe_module = ProteinTripleBranchModule.load_from_checkpoint(
        first_ckpt_path,
        base_model=base_model,
        map_location="cpu",
        strict=False,
    )
    protein_columns: Sequence[str] = probe_module.hparams["protein_columns"]
    logging.info("检测到 %d 个蛋白", len(protein_columns))

    # 加载test_rna
    logging.info("加载test_rna: %s", test_rna_path)
    test_adata_orig = sc.read_h5ad(test_rna_path)
    with open(hvg_path, "rb") as f:
        hvg_mask = pickle.load(f)
    test_adata_proc, _ = preprocess_rna_data(test_adata_orig, n_hvg=None, highly_variable=hvg_mask)
    test_resources = build_resources(concept, test_adata_orig)
    max_genes = args.max_tokens - 2
    
    # 创建loader
    test_loader = build_loader(
        test_adata_orig, test_adata_proc, test_resources, max_genes, args, he_features_path
    )

    device = torch.device(args.device)
    
    # 优化：收集所有唯一的checkpoint，避免重复推理
    unique_ckpts = {}
    protein_to_ckpt = {}
    for _, row in protein_map_df.iterrows():
        protein = row["protein"]
        ckpt_path = Path(row["checkpoint_path"])
        if ckpt_path not in unique_ckpts:
            unique_ckpts[ckpt_path] = []
        unique_ckpts[ckpt_path].append(protein)
        protein_to_ckpt[protein] = ckpt_path
    
    logging.info("发现 %d 个唯一的checkpoint", len(unique_ckpts))
    
    # 为每个唯一的checkpoint运行推理
    ckpt_predictions = {}
    for ckpt_path, proteins in unique_ckpts.items():
        if not ckpt_path.exists():
            logging.warning("Checkpoint不存在: %s，跳过相关protein: %s", ckpt_path, proteins)
            continue
        
        logging.info("使用checkpoint %s 推理 %d 个protein: %s", 
                    ckpt_path.name, len(proteins), ", ".join(proteins[:3]) + ("..." if len(proteins) > 3 else ""))
        
        # 加载模块
        module = load_module(ckpt_path, base_model, device, args.use_ema_weights)
        
        # 推理（会得到所有protein的预测）
        preds = run_inference(module, test_loader, device)
        ckpt_predictions[ckpt_path] = preds
    
    # 组合每个protein的预测
    logging.info("组合每个protein的预测...")
    all_preds = []
    protein_ckpt_info = []
    
    for idx, protein in enumerate(protein_columns):
        ckpt_path = protein_to_ckpt.get(protein)
        if ckpt_path is None or ckpt_path not in ckpt_predictions:
            logging.warning("蛋白 %s 没有有效的checkpoint预测，填充NaN", protein)
            all_preds.append(np.full(len(test_adata_proc), np.nan))
            protein_ckpt_info.append({
                "protein": protein,
                "checkpoint": None,
                "checkpoint_path": None,
            })
            continue
        
        # 从checkpoint的预测中提取当前protein的预测
        preds = ckpt_predictions[ckpt_path]
        # 需要找到当前protein在protein_columns中的索引
        # 由于所有checkpoint使用相同的protein_columns顺序，可以直接使用idx
        protein_preds = preds[:, idx]
        all_preds.append(protein_preds)
        
        protein_ckpt_info.append({
            "protein": protein,
            "checkpoint": ckpt_path.name,
            "checkpoint_path": str(ckpt_path),
        })
    
    # 组合所有预测
    predictions = np.stack(all_preds, axis=1)  # [n_samples, n_proteins]
    
    # 保存预测结果
    pred_df = pd.DataFrame(
        predictions,
        index=test_adata_proc.obs_names,
        columns=protein_columns,
    ).reset_index(drop=True)
    meta_df = ensure_meta_df(test_adata_orig, test_adata_proc.obs_names, args.meta_columns)
    result_df = pd.concat([meta_df, pred_df], axis=1)
    
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    logging.info("已保存test_rna预测至 %s", output_csv)


if __name__ == "__main__":
    main()

