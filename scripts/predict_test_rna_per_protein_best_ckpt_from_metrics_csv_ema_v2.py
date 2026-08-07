#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import pickle
import re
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
import importlib.util

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# 导入 v2 版本（文件名包含连字符，需要使用 importlib）
_v2_module_path = REPO_ROOT / "scripts" / "stp_full_pipeline_triple_branch_he_features_as_token_random_aug_with_alignment_unsupervised_external_val-v2.py"
_module_name = "stp_v2_module"
_spec = importlib.util.spec_from_file_location(_module_name, _v2_module_path)
_stp_v2 = importlib.util.module_from_spec(_spec)
# 设置模块的 __name__ 和 __file__ 属性，确保 dataclass 装饰器能正常工作
_stp_v2.__name__ = _module_name
_stp_v2.__file__ = str(_v2_module_path)
# 将模块添加到 sys.modules，确保模块引用正确（必须在 exec_module 之前）
sys.modules[_module_name] = _stp_v2
# 执行模块
_spec.loader.exec_module(_stp_v2)

InferenceTripleBranchDataset = _stp_v2.InferenceTripleBranchDataset
ProteinTripleBranchModule = _stp_v2.ProteinTripleBranchModule
TokenizerResources = _stp_v2.TokenizerResources
build_resources = _stp_v2.build_resources
collate_infer = _stp_v2.collate_infer
preprocess_rna_data = _stp_v2.preprocess_rna_data
setup_logging = _stp_v2.setup_logging

from concept.scConcept import scConcept
from concept.modules.bert_padding import pad_input as _pad_input, unpad_input as _unpad_input


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 metrics.csv 读取每个蛋白最优 EMA SCC 对应的 checkpoint，使用 EMA 权重对 test_rna 进行推理"
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        required=True,
        help="训练过程中生成的 metrics.csv 路径",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        required=True,
        help="存放 checkpoint 的目录",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        help="训练日志目录（需包含 highly_variable_genes.pkl）",
    )
    parser.add_argument(
        "--test-rna-path",
        type=Path,
        default=Path("/project/wanglab/zfangay/data/STP-Challenge/test_rna.h5ad"),
        help="test_rna.h5ad 路径",
    )
    parser.add_argument(
        "--he-features-path",
        type=Path,
        default=Path("he_patch_features_test_224/uni_v2_identity_features.pt"),
        help="test_rna 的 HE 特征文件路径",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="预测结果 CSV（默认 log_dir/per_protein_best_ema_test_predictions.csv）",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument(
        "--scconcept-num-neighbors",
        type=int,
        default=8,
        help="scConcept 分支的邻居数量",
    )
    parser.add_argument(
        "--lstm-num-neighbors",
        type=int,
        default=143,
        help="LSTM 分支的邻居数量",
    )
    parser.add_argument("--spatial-row-col", type=str, default="pxl_row_in_fullres")
    parser.add_argument("--spatial-col-col", type=str, default="pxl_col_in_fullres")
    parser.add_argument("--max-tokens", type=int, default=1024, help="最大 token 数量（用于 scConcept）")
    parser.add_argument(
        "--meta-columns",
        nargs="+",
        default=["barcode", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        help="写入预测 CSV 的元数据列",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", type=str, default="Corpus-30M", help="scConcept 模型名称")
    parser.add_argument("--cache-dir", type=str, default="./cache", help="scConcept 模型缓存目录")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--use-ema",
        action="store_true",
        default=True,
        help="使用 EMA 权重进行推理（默认开启）",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="不使用 EMA 权重，使用普通权重进行推理",
    )
    return parser.parse_args()


def find_best_step_for_each_protein(metrics_csv: Path, use_ema: bool = True) -> Dict[str, Tuple[int, float]]:
    """
    从 metrics.csv 读取每个蛋白的最优 SCC 对应的 step。
    
    参数:
        metrics_csv: metrics.csv 文件路径
        use_ema: 是否使用 EMA 版本的 SCC 列（val/sccs_ema_*），否则使用普通列（val/sccs_*）
    
    返回:
        Dict[str, Tuple[int, float]]: {protein_name: (best_step, best_ema_scc)}
    """
    LOGGER.info("读取 metrics.csv: %s", metrics_csv)
    df = pd.read_csv(metrics_csv)
    
    # 清理列名中的空格
    df.columns = df.columns.str.strip()
    
    if use_ema:
        # 找到所有 val/sccs_ema_* 列（EMA 版本的 SCC）
        scc_columns = [col for col in df.columns if col.startswith("val/sccs_ema_")]
        LOGGER.info("找到 %d 个蛋白的 EMA SCC 列", len(scc_columns))
        
        if len(scc_columns) == 0:
            # 如果没有 EMA 列，尝试使用普通的 sccs 列
            LOGGER.warning("未找到 val/sccs_ema_* 列，回退使用 val/sccs_* 列")
            scc_columns = [col for col in df.columns if col.startswith("val/sccs_") and "_ema_" not in col]
            LOGGER.info("找到 %d 个蛋白的 SCC 列", len(scc_columns))
            prefix = "val/sccs_"
        else:
            prefix = "val/sccs_ema_"
    else:
        # 使用普通的 sccs 列
        scc_columns = [col for col in df.columns if col.startswith("val/sccs_") and "_ema_" not in col]
        LOGGER.info("找到 %d 个蛋白的 SCC 列（非 EMA）", len(scc_columns))
        prefix = "val/sccs_"
    
    # 将 SCC 列转换为数值类型（原始数据可能是带空格的字符串）
    for col in scc_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['step'] = pd.to_numeric(df['step'], errors='coerce')
    
    scc_type = "EMA" if use_ema and prefix == "val/sccs_ema_" else "普通"
    
    best_steps = {}
    for col in scc_columns:
        protein_name = col.replace(prefix, "")
        
        # 过滤掉空值（现在可以正确过滤 NaN）
        valid_df = df[["step", col]].dropna()
        if len(valid_df) == 0:
            LOGGER.warning("蛋白 %s 没有有效的 %s SCC 值", protein_name, scc_type)
            continue
        
        # 找到最大 SCC 对应的 step
        max_idx = valid_df[col].idxmax()
        best_step = int(valid_df.loc[max_idx, "step"])
        best_scc = float(valid_df.loc[max_idx, col])
        
        best_steps[protein_name] = (best_step, best_scc)
        LOGGER.debug("蛋白 %s 最优 %s step=%d, scc=%.4f", protein_name, scc_type, best_step, best_scc)
    
    return best_steps


def find_checkpoint_for_step(checkpoints_dir: Path, step: int) -> Optional[Path]:
    """
    根据 step 找到对应的 checkpoint 文件。
    
    checkpoint 命名格式: step={step}-val/spearman={spearman}.ckpt
    
    注意: metrics.csv 中记录的 step 和 checkpoint 的 step 有两种情况：
    1. 精确匹配 (如 step=187 -> step=187-val)
    2. 差 1 (如 step=374 -> step=375-val)
    所以需要同时尝试 step 和 step+1
    """
    # 尝试两种可能的 step 值
    candidate_steps = [step, step + 1]
    
    for ckpt_step in candidate_steps:
        # 构造目录名模式
        step_dir_pattern = f"step={ckpt_step}-val"
        
        for item in checkpoints_dir.iterdir():
            if item.is_dir() and item.name.startswith(step_dir_pattern):
                # 查找目录中的 .ckpt 文件
                for ckpt in item.iterdir():
                    if ckpt.suffix == ".ckpt":
                        return ckpt
        
        # 尝试直接作为文件名查找
        for item in checkpoints_dir.iterdir():
            if item.is_file() and item.suffix == ".ckpt":
                match = re.match(r"step=(\d+)", item.stem)
                if match and int(match.group(1)) == ckpt_step:
                    return item
    
    return None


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
            
            he_features = batch["he_features"].to(device)
            
            preds.append(
                module(
                    sc_tokens, sc_values, sc_mask, sc_spots_mask,
                    lstm_rna,
                    sc_he_features,
                    he_features
                ).cpu()
            )
    return torch.cat(preds, dim=0).numpy()


def load_module(
    ckpt: Path,
    base_model: torch.nn.Module,
    device: torch.device,
    use_ema: bool = True,
) -> ProteinTripleBranchModule:
    """
    加载三分支模块。
    
    参数:
        ckpt: checkpoint 路径
        base_model: 基础模型
        device: 设备
        use_ema: 是否使用 EMA 权重
    """
    module = ProteinTripleBranchModule.load_from_checkpoint(
        ckpt,
        base_model=base_model,
        map_location="cpu",
        strict=False,
    )
    
    if use_ema:
        # 优先尝试 best_ema_state_dict，其次 ema_state_dict
        best_ema_state = getattr(module, "best_ema_state_dict", None)
        ema_state = getattr(module, "ema_state_dict", None)
        
        if best_ema_state is not None:
            LOGGER.info("使用 best_ema_state_dict 权重")
            module.load_state_dict(best_ema_state, strict=False)
        elif ema_state is not None:
            LOGGER.info("使用 ema_state_dict 权重")
            module.load_state_dict(ema_state, strict=False)
        else:
            LOGGER.warning("%s 没有 EMA 权重，使用普通权重", ckpt.name)
    else:
        LOGGER.info("使用普通权重（非 EMA）")
    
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
            LOGGER.warning("元数据列 %s 不存在，填充 NaN", col)
            meta[col] = np.nan
    return meta.reset_index(drop=True)


def setup_scConcept_model(model_name: str, cache_dir: str) -> Tuple[scConcept, torch.nn.Module]:
    """加载 scConcept 模型并设置必要的 patch"""
    concept = scConcept(cache_dir=cache_dir)
    concept.load_config_and_model(model_name=model_name)
    
    # Patch _encode 方法
    def _encode_with_fixed_pad(self, tokens, values, src_key_padding_mask):
        batch_size, orig_seq_len = tokens.size()
        
        assert hasattr(self, '_he_features_for_encode'), "HE features must be provided for encoding"
        assert hasattr(self, '_he_feature_projection'), "HE feature projection layer must be provided"
        
        he_features_flat = getattr(self, '_he_features_for_encode')
        he_feature_projection = getattr(self, '_he_feature_projection')
        
        tokens_unpadded, indices, cu_seqlens, max_seqlen, seqlens = _unpad_input(tokens.unsqueeze(-1), ~src_key_padding_mask)
        tokens_unpadded = tokens_unpadded.squeeze(-1)
        seqlens = seqlens.tolist()
        
        gene_embs = self._encode_gene_tokens(tokens_unpadded)
        he_embs = he_feature_projection(he_features_flat)
        
        he_token_positions = []
        for i in range(len(cu_seqlens) - 1):
            seq_start = cu_seqlens[i]
            seq_len = seqlens[i]
            assert seq_len > 1, f"Sequence {i} must have at least CLS and HE token, got length {seq_len}"
            he_token_positions.append(seq_start + 1)
        
        num_sequences = len(cu_seqlens) - 1
        assert len(he_embs) == num_sequences
        assert len(he_token_positions) == num_sequences
        
        he_token_positions_tensor = torch.tensor(he_token_positions, dtype=torch.long, device=gene_embs.device)
        he_embs = he_embs.to(gene_embs.dtype)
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
    
    # 处理 use_ema 参数（--no-ema 优先级更高）
    use_ema = not args.no_ema
    weight_type = "EMA" if use_ema else "普通"
    LOGGER.info("使用 %s 权重进行推理", weight_type)

    metrics_csv = args.metrics_csv.resolve()
    checkpoints_dir = args.checkpoints_dir.resolve()
    log_dir = args.log_dir.resolve()
    hvg_path = (log_dir / "highly_variable_genes.pkl").resolve()
    
    # 根据是否使用 EMA 设置默认输出文件名
    default_output_name = "per_protein_best_ema_test_predictions.csv" if use_ema else "per_protein_best_test_predictions.csv"
    output_csv = (
        args.output_csv
        or (log_dir / default_output_name)
    ).resolve()
    
    test_rna_path = args.test_rna_path.resolve()
    he_features_path = args.he_features_path.resolve()

    # 验证文件存在
    if not metrics_csv.exists():
        raise FileNotFoundError(f"metrics.csv 不存在: {metrics_csv}")
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"checkpoints 目录不存在: {checkpoints_dir}")
    if not test_rna_path.exists():
        raise FileNotFoundError(f"test_rna 文件不存在: {test_rna_path}")
    if not he_features_path.exists():
        raise FileNotFoundError(f"HE 特征文件不存在: {he_features_path}")
    if not hvg_path.exists():
        raise FileNotFoundError(f"HVG 文件不存在: {hvg_path}")

    # 1. 从 metrics.csv 读取每个蛋白的最佳 step
    best_steps = find_best_step_for_each_protein(metrics_csv, use_ema=use_ema)
    LOGGER.info("找到 %d 个蛋白的最优 %s step 信息", len(best_steps), weight_type)
    
    # 2. 找到每个 step 对应的 checkpoint
    step_to_ckpt = {}
    protein_to_ckpt = {}
    for protein, (step, scc) in best_steps.items():
        if step not in step_to_ckpt:
            ckpt = find_checkpoint_for_step(checkpoints_dir, step)
            step_to_ckpt[step] = ckpt
        protein_to_ckpt[protein] = (step_to_ckpt[step], step, scc)
        
        if step_to_ckpt[step] is None:
            LOGGER.warning("未找到 step=%d 对应的 checkpoint (蛋白: %s)", step, protein)
        else:
            LOGGER.debug("蛋白 %s -> step=%d, ckpt=%s", protein, step, step_to_ckpt[step])
    
    # 生成 best_protein_checkpoint.csv
    protein_checkpoint_info = []
    for protein, (ckpt, step, scc) in protein_to_ckpt.items():
        protein_checkpoint_info.append({
            "protein": protein,
            "best_step": step,
            "val_scc": scc,
            "use_ema": use_ema,
            "checkpoint_path": str(ckpt) if ckpt else None,
        })
    best_protein_csv = log_dir / "best_protein_checkpoint.csv"
    pd.DataFrame(protein_checkpoint_info).to_csv(best_protein_csv, index=False)
    LOGGER.info("已保存 best_protein_checkpoint.csv: %s", best_protein_csv)
    
    # 3. 加载 scConcept 模型
    LOGGER.info("加载 scConcept 模型: %s", args.model_name)
    concept, base_model = setup_scConcept_model(args.model_name, args.cache_dir)

    # 4. 从第一个有效 checkpoint 获取 protein 列信息
    first_ckpt = None
    for ckpt, _, _ in protein_to_ckpt.values():
        if ckpt is not None and ckpt.exists():
            first_ckpt = ckpt
            break
    
    if first_ckpt is None:
        raise FileNotFoundError("没有找到有效的 checkpoint 文件")
    
    probe_module = ProteinTripleBranchModule.load_from_checkpoint(
        first_ckpt,
        base_model=base_model,
        map_location="cpu",
        strict=False,
    )
    protein_columns: Sequence[str] = probe_module.hparams["protein_columns"]
    LOGGER.info("检测到 %d 个蛋白", len(protein_columns))

    # 5. 加载 test_rna
    LOGGER.info("加载 test_rna: %s", test_rna_path)
    test_adata_orig = sc.read_h5ad(test_rna_path)
    with open(hvg_path, "rb") as f:
        hvg_mask = pickle.load(f)
    test_adata_proc, _ = preprocess_rna_data(test_adata_orig, n_hvg=None, highly_variable=hvg_mask)
    test_resources = build_resources(concept, test_adata_orig)
    max_genes = args.max_tokens - 2
    
    # 6. 创建 loader
    test_loader = build_loader(
        test_adata_orig, test_adata_proc, test_resources, max_genes, args, he_features_path
    )

    device = torch.device(args.device)
    
    # 7. 收集所有唯一的 checkpoint，避免重复推理
    unique_ckpts = {}
    for protein, (ckpt, step, scc) in protein_to_ckpt.items():
        if ckpt is None:
            continue
        if ckpt not in unique_ckpts:
            unique_ckpts[ckpt] = []
        unique_ckpts[ckpt].append(protein)
    
    LOGGER.info("发现 %d 个唯一的 checkpoint", len(unique_ckpts))
    
    # 8. 为每个唯一的 checkpoint 运行推理
    ckpt_predictions = {}
    for ckpt_path, proteins in unique_ckpts.items():
        if not ckpt_path.exists():
            LOGGER.warning("Checkpoint 不存在: %s，跳过相关 protein: %s", ckpt_path, proteins)
            continue
        
        LOGGER.info("使用 %s checkpoint %s 推理 %d 个 protein: %s", 
                    weight_type, ckpt_path.name, len(proteins), ", ".join(proteins[:3]) + ("..." if len(proteins) > 3 else ""))
        
        # 加载模块（根据 use_ema 决定是否使用 EMA 权重）
        module = load_module(ckpt_path, base_model, device, use_ema=use_ema)
        preds = run_inference(module, test_loader, device)
        ckpt_predictions[ckpt_path] = preds
    
    # 9. 组合每个 protein 的预测
    LOGGER.info("组合每个 protein 的预测...")
    all_preds = []
    protein_ckpt_info = []
    
    for idx, protein in enumerate(protein_columns):
        ckpt_info = protein_to_ckpt.get(protein, (None, None, None))
        ckpt_path, step, val_ema_scc = ckpt_info
        
        if ckpt_path is None or ckpt_path not in ckpt_predictions:
            LOGGER.warning("蛋白 %s 没有有效的 checkpoint 预测，填充 NaN", protein)
            all_preds.append(np.full(len(test_adata_proc), np.nan))
            protein_ckpt_info.append({
                "protein": protein,
                "best_step": step,
                "val_scc": val_ema_scc,
                "use_ema": use_ema,
                "checkpoint": None,
                "checkpoint_path": None,
            })
            continue
        
        preds = ckpt_predictions[ckpt_path]
        protein_preds = preds[:, idx]
        all_preds.append(protein_preds)
        
        protein_ckpt_info.append({
            "protein": protein,
            "best_step": step,
            "val_scc": val_ema_scc,
            "use_ema": use_ema,
            "checkpoint": ckpt_path.name if ckpt_path else None,
            "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        })
    
    # 10. 组合所有预测
    predictions = np.stack(all_preds, axis=1)
    
    # 11. 保存预测结果
    pred_df = pd.DataFrame(
        predictions,
        index=test_adata_proc.obs_names,
        columns=protein_columns,
    ).reset_index(drop=True)
    meta_df = ensure_meta_df(test_adata_orig, test_adata_proc.obs_names, args.meta_columns)
    result_df = pd.concat([meta_df, pred_df], axis=1)
    
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    LOGGER.info("已保存 test_rna %s 预测至 %s", weight_type, output_csv)
    
    # 12. 保存 protein 信息
    protein_info_df = pd.DataFrame(protein_ckpt_info)
    info_output_csv = output_csv.parent / f"{output_csv.stem}_info.csv"
    protein_info_df.to_csv(info_output_csv, index=False)
    LOGGER.info("已保存 protein 信息至 %s", info_output_csv)


if __name__ == "__main__":
    main()

